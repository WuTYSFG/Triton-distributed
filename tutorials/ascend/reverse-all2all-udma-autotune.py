# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Reverse All-to-All HCCL kernel autotune and correctness check (UDMA).

This is the UDMA sibling of ``reverse-all2all.py``.  The kernel is a
pipelined wait/notify double-buffered reverse all-to-all.  For every swept
shape the Torch Golden reference runs first, followed by autotuning and an
accuracy check with the fastest configuration. Autotune timing includes signal
reset and barriers. Standalone benchmarking lives in
``python/triton_dist/test/ascend/reverse-all2all-udma.py``.

Both UDMA and the local self-copy cycle through buffer_num S-block slots per
sender (two by default). Ready/consumed generations prevent a put from
overwriting data until every consumer has finished reading the previous
occupant. Peer staging and synchronization storage therefore do not grow with S.
UDMA transfers COMM_BLOCK_S rows at a time; the self-copy and consumers move
each communication block in LOCAL_BLOCK_S-row tiles through UB. Increasing
COMM_BLOCK_S therefore reduces put/quiet calls without increasing UB usage.

Multi-QP routing across the three interconnect tiers:
- Intra-node (机内): full mesh, every QP sees the same bandwidth, so blocks
  round-robin over this tier's active QPs (one by default).
- Intra-frame inter-node (框内机间): CLOS fabric with two routes of different
  bandwidths; QP_NET_LAYERS selects the requested network layer per QP.
- Inter-frame (框间机间): a second CLOS fabric, again with two routes of
  different (fabric-specific) bandwidths.

Tile sizes accepted by _prepare_reverse_launch:
  COMM_BLOCK_S           Rows per UDMA transfer / staging slot for standalone
                         launches (default 512). The tutorial autotunes this.
  LOCAL_BLOCK_S          Autotuned rows per local MTE load/store tile.
                         Only LOCAL_BLOCK_S must be a power of two; the final
                         local tile is masked at both the block and S bounds.

Env knobs (resolved once per launch):
  QP_NUM                 UDMA queue pairs to create before init (default 2).
                         This is the allocation count for every peer, not
                         the number each tier must use.
  QP_NET_LAYERS          Comma-separated network layers in QP index order.
                         Supply one 0 or 1 per allocated QP on all ranks;
                         e.g. QP_NUM=4 QP_NET_LAYERS=0,1,1,0. If unset,
                         every QP uses LAYER_0.
  INTRA_NODE_QP_NUM       Active QPs for tier 0 (default QP_NUM).
  INTER_NODE_QP_NUM       Active QPs for tier 1 (default QP_NUM).
  INTER_FRAME_QP_NUM      Active QPs for tier 2 (default QP_NUM).
                         Each tier uses QP IDs [0, its active count), with
                         1 <= active count <= QP_NUM. For example, QP_NUM=2
                         creates two QPs while intra-node uses only QP 0
                         and inter-node uses QPs 0 and 1 by default.
  LOCAL_WORLD_SIZE       Ranks per node (torchrun sets it; default: the whole
                         job lives in one node).
  NODES_PER_FRAME        Nodes per frame (框) for tier classification (default:
                         the whole job is one frame).
  INTRA_NODE_UDMA_CORES / INTER_NODE_UDMA_CORES / INTER_FRAME_UDMA_CORES
                         Sender lanes per interconnect tier, straight from
                         the command line (defaults 16 / 16 / 16 on 64
                         vector cores, scaled on other devices).
  MTE_CORES / CONSUMER_CORES
                         Self-copy producer and consumer lanes (default 8
                         each).  The three roles must fill the vector cores
                         exactly (UDMA + MTE + CONSUMER == vector cores);
                         defaults scale to the available vector cores.
  INTER_NODE_QP_CHUNK0 / INTER_NODE_QP_CHUNK1
  INTER_FRAME_QP_CHUNK0 / INTER_FRAME_QP_CHUNK1
                         S-block count ratio for the two QPs selected in each
                         scheduling window (default 3:1). QP_NET_LAYERS
                         determines which layer each selected QP requests.
"""

import collections
import json
import math
import os

import shmem as ash
import torch
import torch_npu  # noqa: F401  # Register the torch.npu backend.
import torch.distributed as dist
import triton
import triton.language as tl
import triton_dist.language as dl
import triton_dist.tune
from triton_dist import utils as _td_utils
from triton_dist.language.extra import libshmem_device
from triton.runtime import driver
from triton.language.extra.cann.extension import sub_vec_id, sub_vec_num
from utils import (
    ACLSHMEM_MAX_LOCAL_SIZE,
    SHMEM_PAGE_SIZE,
    configure_udma_qps,
    init_aclshmem,
)

# Default sweeps match reverse-alltoall-wait-notify.py.
S_RANGES = (
    list(range(2040, 2049))  # 2040 to 2048 (9 values)
    + list(range(4088, 4097))  # 4088 to 4096 (9 values)
    + list(range(8184, 8193))  # 8184 to 8192 (9 values)
    + list(range(32760, 32769))  # 32760 to 32769 (9 values)
)
H_LIST = [3, 6, 8, 12, 16, 24, 28, 32, 40, 48, 56]
D = 128
COMM_BLOCK_S = int(os.environ.get("COMM_BLOCK_S", "512"))
COMM_BLOCK_D = D
BUFFER_NUM = 8
MAX_UDMA_PUT_BYTES = 256 * 1024 * 1024
TUNE_CONFIG_SPACE = [
    {"COMM_BLOCK_S": bs, "COMM_BLOCK_D": bd, "buffer_num": bn, "LOCAL_BLOCK_S": local_bs}
    for bs in (512, 1024, 2048)
    for bd in (128,)
    for bn in (2, 3, 4, 8)
    for local_bs in (32, 64, 128, 256, 512)
]
TUNE_SPACE_VERSION = "reverse-a2a-udma-pipelined-v2"
ELEM_SIZE = 2
UB_LIMIT = 248 * 1024


def workspace_sizes(
    rank_size,
    heads,
    head_dim=D,
    comm_block_s=COMM_BLOCK_S,
    comm_block_d=COMM_BLOCK_D,
    buffer_num=BUFFER_NUM,
):
    """Return peer/signal element counts, independent of sequence length.

    Signals contain block-ready generations, local self-copy flags, and
    consumed generations per (buffer, target rank, consumer lane group).
    The consumed region reserves tasks_per_block entries per peer; only
    the first min(tasks_per_block, CONSUMER_CORES / gcd(rank_size,
    CONSUMER_CORES)) entries are used. Each signal occupies a separate
    64-byte cache line.
    """
    tasks_per_block = -(-head_dim // comm_block_d) * heads
    peer_elements = rank_size * buffer_num * comm_block_s * heads * head_dim
    signal_elements = (
        buffer_num * (rank_size + tasks_per_block + rank_size * tasks_per_block) * 8
    )
    return peer_elements, signal_elements


def symmetric_memory_size(
    rank_size: int,
    s_values=None,
    h_values=None,
    *,
    head_dim=D,
    comm_block_s=COMM_BLOCK_S,
    comm_block_d=COMM_BLOCK_D,
    buffer_num=BUFFER_NUM,
) -> int:
    """Return the aligned ACLSHMEM heap capacity a sweep needs.

    Each rank has buffer_num S-block staging slots. Both peer staging and
    the signal arena are bounded independently of S. The heap uses the
    caller's buffer count and block dimensions at the sweep's largest H.
    ``s_values`` is retained for compatibility with the event-timing caller.
    """
    h_max = max(h_values if h_values is not None else H_LIST)
    peer_elements, signal_elements = workspace_sizes(
        rank_size, h_max, head_dim, comm_block_s, comm_block_d, buffer_num
    )
    required = peer_elements * 2 + signal_elements * 8
    return -(-required // SHMEM_PAGE_SIZE) * SHMEM_PAGE_SIZE


def ash_pool_bytes(
    rank_size: int,
    s_values=None,
    h_values=None,
    *,
    head_dim=D,
    comm_block_s=COMM_BLOCK_S,
    comm_block_d=COMM_BLOCK_D,
    buffer_num=BUFFER_NUM,
) -> int:
    """Symmetric heap: A2A_ASH_SIZE_GB override, else the sweep requirement."""
    override = os.environ.get("A2A_ASH_SIZE_GB")
    pool_bytes = (
        int(override) * 1024 * 1024 * 1024
        if override is not None
        else symmetric_memory_size(
            rank_size,
            s_values,
            h_values,
            head_dim=head_dim,
            comm_block_s=comm_block_s,
            comm_block_d=comm_block_d,
            buffer_num=buffer_num,
        )
    )
    if pool_bytes > ACLSHMEM_MAX_LOCAL_SIZE:
        raise ValueError(
            f"symmetric heap of {pool_bytes / 2**30:.2f} GB exceeds the "
            "40 GB ACLSHMEM_MAX_LOCAL_SIZE cap; shrink the sweep or lower "
            "the A2A_ASH_SIZE_GB override"
        )
    return pool_bytes


RED = "\033[91m"
RESET = "\033[0m"
BOLD = "\033[1m"


@triton.jit
def _udma_send_tier(
    a_ptr,
    peer_mem_ptr,
    signal_mem_ptr,
    rank,
    rank_size,
    ranks_per_node,
    nodes_per_frame,
    buffer_num,
    S,
    H,
    D,
    stride_as,
    tier_lane,
    COMM_BLOCK_S: tl.constexpr,
    COMM_BLOCK_D: tl.constexpr,
    SIG_STRIDE: tl.constexpr,
    QP_NUM: tl.constexpr,
    TIER_ID: tl.constexpr,
    TIER_LANES: tl.constexpr,
    QP_CHUNK0: tl.constexpr,
    QP_CHUNK1: tl.constexpr,
    CONSUMER_ACK_GROUPS: tl.constexpr,
):
    """UDMA-put every (S-block, peer) pair that belongs to one interconnect tier.

    Ranks are laid out node-major, so each tier's peers are a fixed band of
    the rank space: tier 0 is my node minus self, tier 1 is my frame minus
    my node, tier 2 is everything outside my frame.  Each (peer, QP) has
    exactly one sender lane for all its S-blocks: UDMA submission and
    completion polling share mutable SQ/CQ state per (peer, QP), so those
    operations must not run concurrently on different cores.  The lanes
    stride the compact tier_peers x QP_NUM ownership space, processing
    all S-blocks routed to an owned QP before advancing to the next owner.
    A tier with no peers runs zero iterations, and every (S-block, peer)
    pair is still put exactly once.

    QP_NUM here is this tier's active count; SHMEM retains the globally
    allocated count internally when locating each peer's queue state.

    Each window sends its first QP_CHUNK0 S-blocks over the first QP of
    the pair and its remaining QP_CHUNK1 blocks over the second. The host
    configures each QP's network layer before initialization. Successive
    windows rotate through the QP pairs so all queues are used. QP_CHUNK0 ==
    QP_CHUNK1 == 1 (the intra-node full-mesh case, where every QP sees the
    same bandwidth) degenerates to a plain round-robin over all QPs.
    """
    QP_CHUNK = QP_CHUNK0 + QP_CHUNK1
    elem_bytes = 2
    stride_ps = H * D
    num_blocks_s = tl.cdiv(S, COMM_BLOCK_S)
    tasks_per_block = tl.cdiv(D, COMM_BLOCK_D) * H
    consumed_base = buffer_num * (rank_size + tasks_per_block) * SIG_STRIDE
    num_nodes = rank_size // ranks_per_node
    my_node = rank // ranks_per_node
    my_frame = my_node // nodes_per_frame
    frame_first_node = my_frame * nodes_per_frame
    nodes_in_frame = tl.minimum(nodes_per_frame, num_nodes - frame_first_node)

    # Per-tier peer count plus the invariants of the peer_idx -> rank map;
    # TIER_ID is constexpr, so only the matching branch is compiled in.
    if TIER_ID == 0:
        tier_peers = ranks_per_node - 1
        node_lo = my_node * ranks_per_node
        my_local = rank - node_lo
    elif TIER_ID == 1:
        tier_peers = (nodes_in_frame - 1) * ranks_per_node
        my_node_in_frame = my_node - frame_first_node
    else:
        tier_peers = rank_size - nodes_in_frame * ranks_per_node
        frame_lo = frame_first_node * ranks_per_node
        frame_span = nodes_in_frame * ranks_per_node

    # Keep all submissions and completion polling for a (peer, QP) on
    # one lane: UDMA's SQ/CQ state is shared per (peer, QP), not per block.
    for global_id_s in range(0, num_blocks_s):
        buffer_id = global_id_s % buffer_num
        generation = global_id_s // buffer_num
        qp_id = (
            (global_id_s // QP_CHUNK) * 2 + ((global_id_s % QP_CHUNK) >= QP_CHUNK0)
        ) % QP_NUM
        for owner_id in range(tier_lane, tier_peers * QP_NUM, TIER_LANES):
            peer_idx = owner_id // QP_NUM
            owned_qp = owner_id % QP_NUM
            if qp_id == owned_qp:
                if TIER_ID == 0:
                    # My node's ranks with self skipped.
                    udma_target_rank = node_lo + peer_idx + (peer_idx >= my_local)
                elif TIER_ID == 1:
                    # The frame's other nodes, skipping my own node.
                    node_off = peer_idx // ranks_per_node
                    node_off = node_off + (node_off >= my_node_in_frame)
                    udma_target_rank = (
                        frame_first_node + node_off
                    ) * ranks_per_node + peer_idx % ranks_per_node
                else:
                    udma_target_rank = peer_idx + (peer_idx >= frame_lo) * frame_span

                # Each consumer lane acknowledges all its tasks for this
                # peer with one generation. Wait for ALL participating
                # lanes before reusing a slot, even when its
                # previous occupant was sent through a different QP.
                # Carry an integer dependency through the loop; carrying
                # a pointer here is unsupported by TritonToUnstructure.
                put_offset = tl.full((), 0, tl.int64)
                for ack_idx in range(
                    0, tl.minimum(tasks_per_block, CONSUMER_ACK_GROUPS)
                ):
                    consumed_ptr = (
                        signal_mem_ptr
                        + consumed_base
                        + (
                            (buffer_id * rank_size + udma_target_rank) * tasks_per_block
                            + ack_idx
                        )
                        * SIG_STRIDE
                    )
                    token = dl.wait(
                        consumed_ptr, 1, "gpu", "acquire", waitValue=generation
                    )
                    put_offset = dl.consume_token(put_offset, token)
                cur_block_s = tl.minimum(COMM_BLOCK_S, S - global_id_s * COMM_BLOCK_S)
                libshmem_device.putmem_nbi_lowlevel(
                    peer_mem_ptr
                    + put_offset
                    + (rank * buffer_num + buffer_id) * COMM_BLOCK_S * stride_ps,
                    a_ptr
                    + udma_target_rank * S * H * D
                    + global_id_s * COMM_BLOCK_S * stride_as,
                    cur_block_s * H * D * elem_bytes,
                    udma_target_rank,
                    qp_id,
                    transport=libshmem_device.ACLSHMEM_TRANSPORT_UDMA,
                )
        for owner_id in range(tier_lane, tier_peers * QP_NUM, TIER_LANES):
            peer_idx = owner_id // QP_NUM
            owned_qp = owner_id % QP_NUM
            if qp_id == owned_qp:
                if TIER_ID == 0:
                    # My node's ranks with self skipped.
                    udma_target_rank = node_lo + peer_idx + (peer_idx >= my_local)
                elif TIER_ID == 1:
                    # The frame's other nodes, skipping my own node.
                    node_off = peer_idx // ranks_per_node
                    node_off = node_off + (node_off >= my_node_in_frame)
                    udma_target_rank = (
                        frame_first_node + node_off
                    ) * ranks_per_node + peer_idx % ranks_per_node
                else:
                    udma_target_rank = peer_idx + (peer_idx >= frame_lo) * frame_span
                libshmem_device.quiet_lowlevel(
                    udma_target_rank,
                    transport=libshmem_device.ACLSHMEM_TRANSPORT_UDMA,
                    qp_id=qp_id,
                )
                dl.notify(
                    signal_mem_ptr + (buffer_id * rank_size + rank) * SIG_STRIDE,
                    udma_target_rank.to(tl.int32),
                    generation + 1,
                )


@triton.jit
def kernel_hccl_reverse_a2a_pipelined(
    a_ptr,
    c_ptr,
    peer_mem_ptr,
    signal_mem_ptr,
    rank,
    rank_size,
    ranks_per_node,
    nodes_per_frame,
    buffer_num,
    S,
    H,
    D,
    stride_as,
    stride_ah,
    stride_ad,
    stride_cs,
    stride_ch,
    stride_cd,
    COMM_BLOCK_S: tl.constexpr,
    COMM_BLOCK_D: tl.constexpr,
    LOCAL_BLOCK_S: tl.constexpr,
    INTRA_NODE_QP_NUM: tl.constexpr,
    INTER_NODE_QP_NUM: tl.constexpr,
    INTER_FRAME_QP_NUM: tl.constexpr,
    INTRA_NODE_UDMA_CORES: tl.constexpr,
    INTER_NODE_UDMA_CORES: tl.constexpr,
    INTER_FRAME_UDMA_CORES: tl.constexpr,
    INTER_NODE_QP_CHUNK0: tl.constexpr,
    INTER_NODE_QP_CHUNK1: tl.constexpr,
    INTER_FRAME_QP_CHUNK0: tl.constexpr,
    INTER_FRAME_QP_CHUNK1: tl.constexpr,
    MTE_CORES: tl.constexpr,
    CONSUMER_CORES: tl.constexpr,
    CONSUMER_ACK_GROUPS: tl.constexpr,
):
    """
    Optimized HCCL Reverse All-to-All Triton kernel on Ascend AICore.
    - Uses Vector Core level launching (double buffering pipelining via program ID).
    - Cross-rank UDMA sends and the local self-copy are each synchronized with
      point-to-point wait/notify semaphores (signal_mem_ptr) instead of a
      global libshmem_device.barrier_all(), so a task only stalls on the
      exact (block, rank) or (block, task) it actually depends on.
    - Includes dynamic masks for non-aligned S and D dimensions.
    - UDMA and staging use COMM_BLOCK_S rows, while local loads/stores use
      LOCAL_BLOCK_S rows. Ready/consumed signals cover the entire communication
      block, so a staging slot is reused only after all local tiles finish.
    - The vector cores split into three role pools that fill the grid
      exactly (UDMA_CORES + MTE_CORES + CONSUMER_CORES == vector cores):
      UDMA senders, MTE self-copy producers, and consumers.  Sender lanes
      are further partitioned into one pool per interconnect tier
      (intra-node full mesh, intra-frame CLOS, inter-frame CLOS); the
      per-tier lane counts resolve from the environment (defaults scale
      to the available vector cores). Inside a node every QP sees
      the same bandwidth, so blocks round-robin over INTRA_NODE_QP_NUM
      queues; on the two CLOS fabrics each tier's QP_CHUNK0 : QP_CHUNK1
      ratio weights the QPs in each pair (see ``_udma_send_tier``). Each tier uses its own
      active QP count, independently of the number created before init.
    """
    n_vec = 1
    global_vec_id = tl.program_id(axis=0) * n_vec + sub_vec_id()
    S = tl.cast(S, tl.int64)
    H = tl.cast(H, tl.int64)
    D = tl.cast(D, tl.int64)

    # Three role pools partition the vector cores exactly: UDMA senders on
    # [0, UDMA_CORES), MTE self-copy producers on
    # [UDMA_CORES, UDMA_CORES + MTE_CORES), and consumers on the rest.  The
    # host guarantees UDMA_CORES + MTE_CORES + CONSUMER_CORES equals the
    # launch grid, i.e. the full vector core count.
    UDMA_CORES = INTRA_NODE_UDMA_CORES + INTER_NODE_UDMA_CORES + INTER_FRAME_UDMA_CORES

    num_blocks_s = tl.cdiv(S, COMM_BLOCK_S)
    num_blocks_d = tl.cdiv(D, COMM_BLOCK_D)
    tasks_per_block = num_blocks_d * H

    # Physical buffer stride configuration
    # Layout of symmetric memory: [rank_size, buffer_num, COMM_BLOCK_S, H, D]
    stride_ps = H * D
    stride_ph = D

    # signal_mem_ptr is a flat int64 array of three regions, each flag padded to
    # SIG_STRIDE elements (one cache line) so concurrently-touched flags don't
    # false-share:
    #   Region A [buffer_num, rank_size]       UDMA block-ready generation,
    #                                            written by the sender.
    #   Region B [buffer_num, tasks_per_block]  local self-copy double-buffer
    #                                            flags, cycled every buffer_num
    #                                            iterations (ready -> consumed ->
    #                                            free -> ready ...).
    #   Region C [buffer_num, rank_size, tasks_per_block]
    #                                         consumed generations on the sender.
    #                                            Only the first min(tasks_per_block,
    #                                            CONSUMER_ACK_GROUPS) entries per
    #                                            peer are used, one per consumer
    #                                            lane that reads from that peer.
    # Generation 0 means initially free. Block i waits for consumed i //
    # buffer_num on every participating lane, then publishes ready
    # i // buffer_num + 1.
    SIG_STRIDE = 8
    region_b_base = buffer_num * rank_size * SIG_STRIDE
    region_c_base = region_b_base + buffer_num * tasks_per_block * SIG_STRIDE

    # Sender Stage (vector cores [0, UDMA_CORES), one lane pool per
    # interconnect tier): each pool assigns a single owner lane to each
    # (peer, QP) in its tier's rank band (see _udma_send_tier).  All blocks
    # for that queue are issued and completed serially by its owner, and
    # every (S-block, peer) pair is put exactly once.  Each
    # put is followed by a per-QP quiet and a notify of only the target
    # rank's own (buffer_id, rank) ready generation. Before reusing a slot,
    # the sender waits for each remote consumer lane's acknowledgement on
    # its local region C. The two slots allow the next block's transfer to
    # overlap consumption of the current block without a global barrier.
    if global_vec_id < INTRA_NODE_UDMA_CORES:
        _udma_send_tier(
            a_ptr,
            peer_mem_ptr,
            signal_mem_ptr,
            rank,
            rank_size,
            ranks_per_node,
            nodes_per_frame,
            buffer_num,
            S,
            H,
            D,
            stride_as,
            global_vec_id,
            COMM_BLOCK_S=COMM_BLOCK_S,
            COMM_BLOCK_D=COMM_BLOCK_D,
            SIG_STRIDE=SIG_STRIDE,
            QP_NUM=INTRA_NODE_QP_NUM,
            TIER_ID=0,
            TIER_LANES=INTRA_NODE_UDMA_CORES,
            QP_CHUNK0=1,
            QP_CHUNK1=1,
            CONSUMER_ACK_GROUPS=CONSUMER_ACK_GROUPS,
        )
    elif global_vec_id < INTRA_NODE_UDMA_CORES + INTER_NODE_UDMA_CORES:
        _udma_send_tier(
            a_ptr,
            peer_mem_ptr,
            signal_mem_ptr,
            rank,
            rank_size,
            ranks_per_node,
            nodes_per_frame,
            buffer_num,
            S,
            H,
            D,
            stride_as,
            global_vec_id - INTRA_NODE_UDMA_CORES,
            COMM_BLOCK_S=COMM_BLOCK_S,
            COMM_BLOCK_D=COMM_BLOCK_D,
            SIG_STRIDE=SIG_STRIDE,
            QP_NUM=INTER_NODE_QP_NUM,
            TIER_ID=1,
            TIER_LANES=INTER_NODE_UDMA_CORES,
            QP_CHUNK0=INTER_NODE_QP_CHUNK0,
            QP_CHUNK1=INTER_NODE_QP_CHUNK1,
            CONSUMER_ACK_GROUPS=CONSUMER_ACK_GROUPS,
        )
    elif global_vec_id < UDMA_CORES:
        _udma_send_tier(
            a_ptr,
            peer_mem_ptr,
            signal_mem_ptr,
            rank,
            rank_size,
            ranks_per_node,
            nodes_per_frame,
            buffer_num,
            S,
            H,
            D,
            stride_as,
            global_vec_id - INTRA_NODE_UDMA_CORES - INTER_NODE_UDMA_CORES,
            COMM_BLOCK_S=COMM_BLOCK_S,
            COMM_BLOCK_D=COMM_BLOCK_D,
            SIG_STRIDE=SIG_STRIDE,
            QP_NUM=INTER_FRAME_QP_NUM,
            TIER_ID=2,
            TIER_LANES=INTER_FRAME_UDMA_CORES,
            QP_CHUNK0=INTER_FRAME_QP_CHUNK0,
            QP_CHUNK1=INTER_FRAME_QP_CHUNK1,
            CONSUMER_ACK_GROUPS=CONSUMER_ACK_GROUPS,
        )
    # Producer Stage (self data, no cross-card comm needed; vector cores
    # [UDMA_CORES, UDMA_CORES + MTE_CORES)): write to local symmetric memory
    # by MTE.  Each (h, block_d) task owns its own double-buffer flag, so
    # overwriting a slot only waits on the specific consumer task that last
    # drained it.
    elif global_vec_id < UDMA_CORES + MTE_CORES:
        mte_pid = global_vec_id - UDMA_CORES
        # Outer loop: iterate over blocks of dimension S
        for global_id_s in range(0, num_blocks_s):
            buffer_id = global_id_s % buffer_num
            for task_idx in range(mte_pid, tasks_per_block, MTE_CORES):
                h_id = task_idx % H
                block_id_d = task_idx // H

                # Wait until the previous occupant of this double-buffer slot
                # has been fully consumed (freed) before overwriting it.
                self_sig_ptr = (
                    signal_mem_ptr
                    + region_b_base
                    + (buffer_id * tasks_per_block + task_idx) * SIG_STRIDE
                )
                token = dl.wait(self_sig_ptr, 1, "gpu", "acquire", waitValue=0)
                store_ptr = dl.consume_token(peer_mem_ptr, token)

                # A staging slot can be much larger than UB. Keep ownership
                # for the whole communication block, copying one local tile
                # at a time before publishing the ready flag below.
                cur_block_s = tl.minimum(COMM_BLOCK_S, S - global_id_s * COMM_BLOCK_S)
                for local_start_s in range(0, cur_block_s, LOCAL_BLOCK_S):
                    block_offs_s = local_start_s + tl.arange(0, LOCAL_BLOCK_S)
                    offs_s = global_id_s * COMM_BLOCK_S + block_offs_s
                    offs_d = block_id_d * COMM_BLOCK_D + tl.arange(0, COMM_BLOCK_D)
                    mask = (block_offs_s < cur_block_s)[:, None] & (offs_d < D)[None, :]
                    a_s = rank * S + offs_s
                    a_offs = (
                        a_s[:, None] * stride_as
                        + h_id * stride_ah
                        + offs_d[None, :] * stride_ad
                    )
                    a_data = tl.load(a_ptr + a_offs, mask=mask, other=0.0)
                    peer_offs_write = (
                        (rank * buffer_num + buffer_id) * COMM_BLOCK_S * stride_ps
                        + block_offs_s[:, None] * stride_ps
                        + h_id * stride_ph
                        + offs_d[None, :]
                    )
                    tl.store(store_ptr + peer_offs_write, a_data, mask=mask)
            libshmem_device.quiet_lowlevel(
                transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
            )
            for task_idx in range(mte_pid, tasks_per_block, MTE_CORES):
                self_sig_ptr = (
                    signal_mem_ptr
                    + region_b_base
                    + (buffer_id * tasks_per_block + task_idx) * SIG_STRIDE
                )
                dl.notify(self_sig_ptr, rank)

    # Consumer Stage (vector cores [UDMA_CORES + MTE_CORES, UDMA_CORES +
    # MTE_CORES + CONSUMER_CORES)): read from local Shmem and store to C.
    # Each task waits only on the exact (block, sender) or (buffer, task)
    # flag it needs, so one slow sender/task no longer stalls unrelated
    # ranks or blocks the way a global barrier would.
    elif global_vec_id < UDMA_CORES + MTE_CORES + CONSUMER_CORES:
        consumer_pid = global_vec_id - UDMA_CORES - MTE_CORES
        # Outer loop: iterate over blocks of dimension S
        for global_id_s in range(0, num_blocks_s):
            buffer_id = global_id_s % buffer_num
            total_cons_tasks = tasks_per_block * rank_size
            for task_idx in range(consumer_pid, total_cons_tasks, CONSUMER_CORES):
                tmp = task_idx
                r = tmp % rank_size
                tmp //= rank_size
                h_id = tmp % H
                block_id_d = tmp // H

                if r == rank:
                    self_sig_ptr = (
                        signal_mem_ptr
                        + region_b_base
                        + (buffer_id * tasks_per_block + tmp) * SIG_STRIDE
                    )
                    token = dl.wait(self_sig_ptr, 1, "gpu", "acquire")
                else:
                    remote_sig_ptr = (
                        signal_mem_ptr + (buffer_id * rank_size + r) * SIG_STRIDE
                    )
                    token = dl.wait(
                        remote_sig_ptr,
                        1,
                        "gpu",
                        "acquire",
                        waitValue=global_id_s // buffer_num + 1,
                    )
                load_ptr = dl.consume_token(peer_mem_ptr, token)
                # Wait once per communication block, then drain it in tiles
                # whose UB footprint is independent of COMM_BLOCK_S.
                cur_block_s = tl.minimum(COMM_BLOCK_S, S - global_id_s * COMM_BLOCK_S)
                for local_start_s in range(0, cur_block_s, LOCAL_BLOCK_S):
                    block_offs_s = local_start_s + tl.arange(0, LOCAL_BLOCK_S)
                    offs_s = global_id_s * COMM_BLOCK_S + block_offs_s
                    offs_d = block_id_d * COMM_BLOCK_D + tl.arange(0, COMM_BLOCK_D)
                    mask = (block_offs_s < cur_block_s)[:, None] & (offs_d < D)[None, :]
                    peer_offs_read = (
                        (r * buffer_num + buffer_id) * COMM_BLOCK_S * stride_ps
                        + block_offs_s[:, None] * stride_ps
                        + h_id * stride_ph
                        + offs_d[None, :]
                    )
                    peer_data = tl.load(load_ptr + peer_offs_read, mask=mask, other=0.0)

                    # Transpose and write to local C tensor.
                    c_h_idx = r * H + h_id
                    c_offs = (
                        offs_s[:, None] * stride_cs
                        + c_h_idx * stride_ch
                        + offs_d[None, :] * stride_cd
                    )
                    tl.store(c_ptr + c_offs, peer_data, mask=mask)
            libshmem_device.quiet_lowlevel(
                transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
            )
            # All loads/stores above must complete before acknowledging.
            # A peer's tasks visit lanes as (tmp * rank_size + r) %
            # CONSUMER_CORES, repeating after CONSUMER_ACK_GROUPS tasks.
            # Those first tasks identify every participating lane exactly
            # once. The quiet above completed ALL this lane's tasks, so
            # one acknowledgement per peer/lane covers its later tasks too.
            ack_tasks = tl.minimum(tasks_per_block, CONSUMER_ACK_GROUPS) * rank_size
            for task_idx in range(consumer_pid, ack_tasks, CONSUMER_CORES):
                r = task_idx % rank_size
                ack_idx = task_idx // rank_size
                if r == rank:
                    # Self-copy flags still belong to individual tasks;
                    # subsequent tasks on this lane recur every group.
                    for tmp in range(ack_idx, tasks_per_block, CONSUMER_ACK_GROUPS):
                        self_sig_ptr = (
                            signal_mem_ptr
                            + region_b_base
                            + (buffer_id * tasks_per_block + tmp) * SIG_STRIDE
                        )
                        dl.notify(self_sig_ptr, rank, 0)
                else:
                    consumed_ptr = (
                        signal_mem_ptr
                        + region_c_base
                        + ((buffer_id * rank_size + rank) * tasks_per_block + ack_idx)
                        * SIG_STRIDE
                    )
                    dl.notify(
                        consumed_ptr, r.to(tl.int32), global_id_s // buffer_num + 1
                    )


def torch_reverse_a2a(tensor, dsp_size, group=None):
    """Reference implementation using PyTorch native communication"""
    send = torch.cat(torch.chunk(tensor, dsp_size, dim=0), dim=1).contiguous()
    send = send.transpose(1, 0).contiguous()
    recv = torch.empty(send.shape, dtype=send.dtype, device=send.device)
    dist.all_to_all_single(recv, send, group=group)
    del send
    return recv.transpose(0, 1).contiguous()

UDMAConfig = collections.namedtuple(
    "UDMAConfig",
    "qp_num intra_node_qp_num inter_node_qp_num inter_frame_qp_num "
    "ranks_per_node nodes_per_frame "
    "intra_node_lanes inter_node_lanes inter_frame_lanes "
    "mte_cores consumer_cores "
    "inter_node_chunk0 inter_node_chunk1 "
    "inter_frame_chunk0 inter_frame_chunk1",
)


def _env_int(name, default=None):
    """Parse an optional non-negative integer env var."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} must be an integer") from None
    if value < 0:
        raise ValueError(f"{name}={raw!r} must be non-negative")
    return value


def _resolve_udma_qp_nums():
    """Resolve the allocated QP count and active counts in tier order."""
    qp_num = _env_int("QP_NUM", 2)
    if qp_num < 1:
        raise ValueError(f"QP_NUM={qp_num} must be >= 1")
    tier_qp_nums = []
    for tier, default in (
        ("INTRA_NODE", qp_num),
        ("INTER_NODE", qp_num),
        ("INTER_FRAME", qp_num),
    ):
        name = f"{tier}_QP_NUM"
        count = _env_int(name, default)
        if not 1 <= count <= qp_num:
            raise ValueError(
                f"{name}={count} must satisfy 1 <= {name} <= QP_NUM={qp_num}"
            )
        tier_qp_nums.append(count)
    return qp_num, tuple(tier_qp_nums)


def set_udma_qp_num():
    """Create QP_NUM UDMA queues per peer before init_aclshmem.

    Tier-specific active counts select a prefix of these queues at launch;
    they do not change the allocation count passed to SHMEM.
    """
    qp_num, _ = _resolve_udma_qp_nums()
    configure_udma_qps(qp_num)
    return qp_num


def _udma_tier_peers(rank, rank_size, ranks_per_node, nodes_per_frame):
    """Count this rank's remote peers per interconnect tier.

    Tier 0 (intra-node): full-mesh peers inside this rank's node.
    Tier 1 (inter-node): peers in other nodes of the same frame, reached
    over the intra-frame CLOS fabric.
    Tier 2 (inter-frame): peers in other frames, over the inter-frame CLOS.
    """
    num_nodes = rank_size // ranks_per_node
    my_frame = (rank // ranks_per_node) // nodes_per_frame
    nodes_in_frame = min(nodes_per_frame, num_nodes - my_frame * nodes_per_frame)
    intra_node = ranks_per_node - 1
    inter_node = (nodes_in_frame - 1) * ranks_per_node
    inter_frame = rank_size - ranks_per_node - inter_node
    return intra_node, inter_node, inter_frame


def _resolve_udma_config(rank, rank_size, vec_num):
    """Resolve every multi-QP launch constant from the environment."""
    qp_num, tier_qp_nums = _resolve_udma_qp_nums()
    ranks_per_node = _env_int("LOCAL_WORLD_SIZE", rank_size)
    if ranks_per_node < 1 or rank_size % ranks_per_node:
        raise ValueError(
            f"LOCAL_WORLD_SIZE={ranks_per_node} must divide " f"rank_size={rank_size}"
        )
    num_nodes = rank_size // ranks_per_node
    # Default assumption: the whole job lives in a single frame, so every
    # remote peer rides the intra-frame CLOS until told otherwise.
    nodes_per_frame = _env_int("NODES_PER_FRAME", num_nodes)
    if nodes_per_frame < 1:
        raise ValueError(f"NODES_PER_FRAME={nodes_per_frame} must be >= 1")

    peers = _udma_tier_peers(rank, rank_size, ranks_per_node, nodes_per_frame)

    # --- Role budget: UDMA + MTE + CONSUMER fills the vector cores exactly.
    lanes = [
        _env_int(name, 8)
        for tier, name in enumerate(
            ("INTRA_NODE_UDMA_CORES", "INTER_NODE_UDMA_CORES", "INTER_FRAME_UDMA_CORES")
        )
    ]
    mte_cores = _env_int("MTE_CORES", 8)
    consumer_cores = _env_int("CONSUMER_CORES", vec_num - mte_cores - sum(lanes))
    role_sum = sum(lanes) + mte_cores + consumer_cores
    if role_sum != vec_num:
        raise ValueError(
            f"UDMA cores {lanes} + MTE_CORES={mte_cores} + "
            f"CONSUMER_CORES={consumer_cores} fill {role_sum} cores, but "
            f"the launch grid has {vec_num} vector cores; the three roles "
            "must fill it exactly, so scale the values down together on "
            "smaller machines"
        )
    if mte_cores < 1:
        raise ValueError(
            f"MTE_CORES={mte_cores}; the self-copy producer needs at least " "one lane"
        )
    if consumer_cores < 1:
        raise ValueError(
            f"CONSUMER_CORES={consumer_cores}; consumers need at least one " "lane"
        )

    for tier_name, tier_peers, tier_lanes in zip(
        ("INTRA_NODE", "INTER_NODE", "INTER_FRAME"), peers, lanes
    ):
        if tier_peers > 0 and tier_lanes < 1:
            raise ValueError(
                f"{tier_name}_UDMA_CORES={tier_lanes} but rank {rank} has "
                f"{tier_peers} {tier_name} peers to serve; give the tier at "
                "least one sender lane"
            )

    chunks = {}
    for tier in ("INTER_NODE", "INTER_FRAME"):
        chunk0 = _env_int(f"{tier}_QP_CHUNK0", 3)
        chunk1 = _env_int(f"{tier}_QP_CHUNK1", 1)
        if chunk0 + chunk1 < 1:
            raise ValueError(
                f"{tier}_QP_CHUNK0 + {tier}_QP_CHUNK1 must be >= 1 "
                f"(got {chunk0} + {chunk1})"
            )
        chunks[tier] = (chunk0, chunk1)

    return UDMAConfig(
        qp_num=qp_num,
        intra_node_qp_num=tier_qp_nums[0],
        inter_node_qp_num=tier_qp_nums[1],
        inter_frame_qp_num=tier_qp_nums[2],
        ranks_per_node=ranks_per_node,
        nodes_per_frame=nodes_per_frame,
        intra_node_lanes=lanes[0],
        inter_node_lanes=lanes[1],
        inter_frame_lanes=lanes[2],
        mte_cores=mte_cores,
        consumer_cores=consumer_cores,
        inter_node_chunk0=chunks["INTER_NODE"][0],
        inter_node_chunk1=chunks["INTER_NODE"][1],
        inter_frame_chunk0=chunks["INTER_FRAME"][0],
        inter_frame_chunk1=chunks["INTER_FRAME"][1],
    )


def _prepare_reverse_launch(
    A,
    C,
    peer_mem,
    signal_mem,
    rank,
    rank_size,
    buffer_num,
    S,
    H,
    D,
    COMM_BLOCK_S,
    COMM_BLOCK_D,
    LOCAL_BLOCK_S,
):
    """Validate once and return a low-overhead timed launcher.

    The caller zeroes ``signal_mem`` before each launch; this launcher only
    issues the kernel launch.  The multi-QP constants (topology, per-tier
    active QPs, sender lanes, route chunk ratios) resolve from the environment
    here, so the tutorial runner and the event-timing test share one config path;
    ``set_udma_qp_num`` must have run before ``init_aclshmem``.
    ``COMM_BLOCK_S`` controls UDMA transfer and staging sizes; ``LOCAL_BLOCK_S``
    independently bounds each producer/consumer tile's UB footprint. Allocate
    workspaces with the same ``COMM_BLOCK_S`` passed to this launcher.
    """
    put_bytes = min(COMM_BLOCK_S, S) * H * D * torch.bfloat16.itemsize
    if rank_size > 1 and put_bytes > MAX_UDMA_PUT_BYTES:
        raise ValueError(
            f"UDMA put of {put_bytes} bytes exceeds the 256 MiB limit; reduce COMM_BLOCK_S"
        )
    for name, value in (
        ("LOCAL_BLOCK_S", LOCAL_BLOCK_S),
        ("COMM_BLOCK_D", COMM_BLOCK_D),
    ):
        if value < 1 or value & (value - 1):
            raise ValueError(f"{name}={value} must be a positive power of two")
    aivectorcore_num = driver.active.utils.get_aivector_core_num()
    cfg = _resolve_udma_config(rank, rank_size, aivectorcore_num)
    consumer_ack_groups = cfg.consumer_cores // math.gcd(rank_size, cfg.consumer_cores)
    peer_elements, signal_elements = workspace_sizes(
        rank_size, H, D, COMM_BLOCK_S, COMM_BLOCK_D, buffer_num
    )
    if peer_mem.numel() < peer_elements or signal_mem.numel() < signal_elements:
        raise ValueError(
            f"workspace needs at least {peer_elements} peer elements and "
            f"{signal_elements} signal elements"
        )

    def launch():
        kernel_hccl_reverse_a2a_pipelined[aivectorcore_num, 1, 1](
            A,
            C,
            peer_mem,
            signal_mem,
            rank,
            rank_size,
            cfg.ranks_per_node,
            cfg.nodes_per_frame,
            buffer_num,
            S,
            H,
            D,
            A.stride(0),
            A.stride(1),
            A.stride(2),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            COMM_BLOCK_S=COMM_BLOCK_S,
            COMM_BLOCK_D=COMM_BLOCK_D,
            LOCAL_BLOCK_S=LOCAL_BLOCK_S,
            INTRA_NODE_QP_NUM=cfg.intra_node_qp_num,
            INTER_NODE_QP_NUM=cfg.inter_node_qp_num,
            INTER_FRAME_QP_NUM=cfg.inter_frame_qp_num,
            INTRA_NODE_UDMA_CORES=cfg.intra_node_lanes,
            INTER_NODE_UDMA_CORES=cfg.inter_node_lanes,
            INTER_FRAME_UDMA_CORES=cfg.inter_frame_lanes,
            INTER_NODE_QP_CHUNK0=cfg.inter_node_chunk0,
            INTER_NODE_QP_CHUNK1=cfg.inter_node_chunk1,
            INTER_FRAME_QP_CHUNK0=cfg.inter_frame_chunk0,
            INTER_FRAME_QP_CHUNK1=cfg.inter_frame_chunk1,
            MTE_CORES=cfg.mte_cores,
            CONSUMER_CORES=cfg.consumer_cores,
            CONSUMER_ACK_GROUPS=consumer_ack_groups,
            multibuffer=LOCAL_BLOCK_S * COMM_BLOCK_D * ELEM_SIZE * 2 <= UB_LIMIT,  # 2 for double buffer
        )

    return launch


def _check_accuracy(C_golden, C_local, rank, rank_size, S, H):
    """Compare the final benchmark outputs collectively on every rank."""
    passed = torch.tensor([1], dtype=torch.int32, device=C_local.device)
    error_message = ""
    try:
        torch.testing.assert_close(C_golden, C_local, rtol=5e-3, atol=5e-3)
    except AssertionError as error:
        passed[0] = 0
        error_message = str(error)
    all_passed = [torch.zeros_like(passed) for _ in range(rank_size)]
    dist.all_gather(all_passed, passed)
    dist.barrier()
    for rank_id in range(rank_size):
        if rank == rank_id and passed.item() == 0:
            print(
                f"  {RED}[FAIL]{RESET} Rank {rank}: S={S}, H={H} failed. "
                f"Details:\n{error_message}",
                flush=True,
            )
        dist.barrier()
    if any(value.item() == 0 for value in all_passed):
        raise AssertionError(
            f"Reverse A2A kernel output does not match Torch Golden " f"at S={S}, H={H}"
        )


def _autotune_key(A, C, peer_mem, signal_mem, rank, rank_size):
    vec_num = driver.active.utils.get_aivector_core_num()
    cfg = _resolve_udma_config(rank, rank_size, vec_num)
    return (
        TUNE_SPACE_VERSION,
        tuple(A.shape),
        tuple(C.shape),
        rank_size,
        cfg,
        os.environ.get("QP_NET_LAYERS"),
    )


def _prune(config_record, A, *args, **kwargs):
    rank_size = args[4]
    S = A.shape[0] // rank_size
    D = A.shape[2]
    bs = config_record["COMM_BLOCK_S"]
    bd = config_record["COMM_BLOCK_D"]
    bn = config_record["buffer_num"]
    local_bs = config_record["LOCAL_BLOCK_S"]
    num_blocks_s = math.ceil(S / bs)
    if bn > num_blocks_s:
        return False
    if local_bs > bs:
        return False
    if bs == 128 and local_bs == 128 and bd == 128:
        return True
    if bs > S or local_bs > S or bd > D:
        return False
    if local_bs * bd * ELEM_SIZE > UB_LIMIT:
        return False
    if S / (num_blocks_s * bs) < 0.75:
        return False
    if D / (math.ceil(D / bd) * bd) < 0.75:
        return False
    if bs * bd * A.element_size() > 128 * 1024:
        return False
    return True


@triton_dist.tune.autotune(
    config_space=TUNE_CONFIG_SPACE,
    key_fn=_autotune_key,
    prune_fn=_prune,
)
def _autotuned_reverse_a2a(
    A, C, peer_mem, signal_mem, rank, rank_size,
    buffer_num, COMM_BLOCK_S, COMM_BLOCK_D, LOCAL_BLOCK_S,
):
    S_total, H, D = A.shape
    launch = _prepare_reverse_launch(
        A, C, peer_mem, signal_mem, rank, rank_size, buffer_num,
        S_total // rank_size, H, D, COMM_BLOCK_S, COMM_BLOCK_D, LOCAL_BLOCK_S,
    )
    dist.barrier()
    signal_mem.zero_()
    torch.npu.synchronize()
    dist.barrier()
    launch()
    torch.npu.synchronize()


def run_reverse_benchmark():
    """Tune each shape across all ranks and verify the winning configuration."""
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    rank_size = dist.get_world_size()
    device = torch.device(f"npu:{local_rank}")

    # Peer staging grows with block S, and the signal arena grows as block D shrinks.
    workspace_config = dict(
        comm_block_s=max(config["COMM_BLOCK_S"] for config in TUNE_CONFIG_SPACE),
        comm_block_d=min(config["COMM_BLOCK_D"] for config in TUNE_CONFIG_SPACE),
        buffer_num=max(config["buffer_num"] for config in TUNE_CONFIG_SPACE),
    )
    pool_bytes = ash_pool_bytes(rank_size, S_RANGES, H_LIST, head_dim=D, **workspace_config)
    vec_num = driver.active.utils.get_aivector_core_num()
    set_udma_qp_num()
    cfg = _resolve_udma_config(rank, rank_size, vec_num)
    _td_utils._TRITON_DIST_LOCAL_WORLD_SIZE = cfg.ranks_per_node
    test_cases = [(S, H) for S in S_RANGES for H in H_LIST]
    manifest_path = os.environ.get(
        "REVERSE_A2A_MANIFEST", "reverse_a2a_udma_autotune_manifest.json"
    )
    manifest = []

    dist.barrier()
    init_aclshmem(rank, rank_size, pool_bytes, ash.OpEngineType.UDMA)

    try:
        for case_idx, (S, H) in enumerate(test_cases, start=1):
            S_total = S * rank_size
            peer_mem_size, signal_mem_size = workspace_sizes(
                rank_size, H, D, **workspace_config
            )
            peer_mem = ash.aclshmem_create_tensor(
                [peer_mem_size], dtype=torch.bfloat16, device_id=local_rank
            )
            signal_mem = ash.aclshmem_create_tensor(
                [signal_mem_size], dtype=torch.int64, device_id=local_rank
            )
            torch.npu.synchronize()
            dist.barrier()

            torch.manual_seed(42 + rank)
            A_local = torch.randn(
                [S_total, H, D], dtype=torch.bfloat16, device=device
            )
            C_local = torch.zeros(
                [S, H * rank_size, D], dtype=torch.bfloat16, device=device
            )

            # Run the Torch Golden reference first.
            C_golden = torch_reverse_a2a(A_local, rank_size)

            try:
                args = (A_local, C_local, peer_mem, signal_mem, rank, rank_size)
                _autotuned_reverse_a2a(*args, autotune=True, autotune_pg=dist.group.WORLD)
                # Verify that the winning launch writes every output element.
                C_local.fill_(float("nan"))
                _autotuned_reverse_a2a(*args, autotune=True, autotune_pg=dist.group.WORLD)
                _check_accuracy(C_golden, C_local, rank, rank_size, S, H)
                if rank == 0:
                    best = _autotuned_reverse_a2a.best_configs[_autotune_key(*args)]
                    record = {"S": S, "H_local": H, "D": D, **best}
                    manifest.append(record)
                    print(f"[{case_idx}/{len(test_cases)}] S={S} H={H} {record}", flush=True)
            finally:
                ash.aclshmem_free_tensor(peer_mem)
                ash.aclshmem_free_tensor(signal_mem)
                dist.barrier()

        if rank == 0 and manifest_path:
            with open(manifest_path, "w", encoding="utf-8") as file:
                json.dump({"configs": manifest}, file, indent=2)
            print(f"[MANIFEST] wrote {manifest_path}", flush=True)
    finally:
        ash.aclshmem_finalize()
        dist.destroy_process_group()


if __name__ == "__main__":
    run_reverse_benchmark()
