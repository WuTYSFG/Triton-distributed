# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Fused Ulysses output All2All and GEMM for Ascend950.

The kernel overlaps multi-QP UDMA communication on AIV1 with source-major GEMM
on AIC.  The output-M dimension is divided into fixed-size pipeline stages.
Two symmetric staging buffers are alternated across stages using wait/notify
generations (``putmem_signal`` for data + ``ready`` and AIV0 ``consumed`` acks).

All ranks accumulate source/K partitions in the canonical global order
``0 .. RANK_SIZE-1``, matching the source order in Golden's logical K axis.

Multi-QP routing across the three interconnect tiers:
- Intra-node (tier 0): full mesh (or multilink LAYER_0/LAYER_1 when bound via
  ``QP_NET_LAYERS``).
- Intra-frame inter-node (tier 1): CLOS fabric across full-mesh groups.
- Inter-frame (tier 2): inter-frame CLOS fabric.

Env knobs (resolved once per launch):
  QP_NUM                 UDMA queue pairs to create before init (default 2).
                         This is the allocation count for every peer, not
                         the number each tier must use.
  QP_NET_LAYERS          Optional comma-separated 0/1 layer IDs per QP (e.g.
                         ``0,1`` for 4-rank multilink).  Unset skips explicit
                         layer binding.
  QP_SET_NET_LAYER       Explicitly force ``1`` (enable) or ``0`` (skip)
                         per-QP network layer binding.
  INTRA_NODE_QP_NUM      Active QPs for tier 0 (default 1).
  INTER_NODE_QP_NUM      Active QPs for tier 1 (default QP_NUM).
  INTER_FRAME_QP_NUM     Active QPs for tier 2 (default QP_NUM).
  ULYSSES_FULLMESH_SIZE  Ranks per intra-group full-mesh domain (overrides
                         ``LOCAL_WORLD_SIZE`` when set; e.g. 4 on 4+4 / 4x4).
  LOCAL_WORLD_SIZE       Ranks per node (torchrun sets it; default: whole job).
  NODES_PER_FRAME        Nodes per frame for tier classification (default:
                         whole job is one frame).
  INTRA_NODE_UDMA_CORES / INTER_NODE_UDMA_CORES / INTER_FRAME_UDMA_CORES
                         AIV1 sender lanes per interconnect tier.
  INTRA_NODE_QP_CHUNK0 / INTRA_NODE_QP_CHUNK1
  INTER_NODE_QP_CHUNK0 / INTER_NODE_QP_CHUNK1
  INTER_FRAME_QP_CHUNK0 / INTER_FRAME_QP_CHUNK1
                         Per-route stage-count ratio per tier (default 1:1 for
                         tier 0, 3:1 for tiers 1 and 2).

Input and output layouts for ``P`` ranks are:

* ``attn_out``: ``[S_total, H_local, D]``;
* ``weight``: ``[N, P * H_local * D]``;
* ``output``: ``[S_total / P, N]``.

The local All2All source is read directly from ``attn_out``.  Only remote
sources are copied into symmetric staging memory, avoiding a local self-copy.

The caller calls ``configure_qps()`` before ``init_aclshmem`` with the UDMA
engine and owns the symmetric workspace and output tensors. Reuse the operator
and its workspace across calls; synchronize all ranks before releasing the
workspace.
"""

import math
import os

import shmem as ash
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import triton
import triton.language as tl
import triton_dist.language as dl
from triton.runtime import driver
from triton.language.extra.cann import extension as ext

from triton_dist.language.extra import libshmem_device
from triton_dist.language.extra.ascend.algorithm import gemm_swizzle2d

BLOCK_M = 128
BLOCK_N = 256
BLOCK_K = 128
STAGE_M_TILES_PER_RANK = 4

BUFFER_COUNT = 2
SIGNAL_STRIDE_I64 = 8  # int64 elements (64 bytes) per signal slot

ELEMENT_BYTES = tl.constexpr(2)


def _qp_count():
    count = int(os.environ.get("QP_NUM", 2))
    if not 1 <= count <= 31:
        raise ValueError(f"QP_NUM must be between 1 and 31, got {count}")
    return count


def _qp_net_layers(qp_count):
    raw_layers = os.environ.get("QP_NET_LAYERS")
    default_enable = "1" if raw_layers else "0"
    set_net_layer = os.environ.get("QP_SET_NET_LAYER", default_enable).strip()
    if set_net_layer not in ("0", "1"):
        raise ValueError(f"QP_SET_NET_LAYER={set_net_layer!r} must be 0 or 1")
    if set_net_layer == "0":
        return []
    layers = (
        ["0"] * qp_count
        if not raw_layers
        else [value.strip() for value in raw_layers.split(",")]
    )
    if len(layers) != qp_count or any(layer not in ("0", "1") for layer in layers):
        raise ValueError(
            f"QP_NET_LAYERS={raw_layers!r} must contain {qp_count} "
            "comma-separated values (0 or 1)"
        )
    return layers


def configure_qps():
    """Configure UDMA QP count and optional per-QP network layers before SHMEM init."""
    qp_count = _qp_count()
    layers = _qp_net_layers(qp_count)
    if ash.aclshmemx_set_qp_num(ash.OpEngineType.UDMA, qp_count) != 0:
        raise RuntimeError(f"Failed to allocate {qp_count} UDMA QP(s) per peer")
    for qp_idx, layer in enumerate(layers):
        net_layer = ash.NetLayer.LAYER_0 if layer == "0" else ash.NetLayer.LAYER_1
        status = ash.aclshmemx_set_qp_net_layer(
            ash.OpEngineType.UDMA, qp_idx, net_layer
        )
        if status != 0:
            raise RuntimeError(
                f"aclshmemx_set_qp_net_layer(UDMA, qp_idx={qp_idx}, layer={layer}) "
                f"failed: {status}"
            )
    return qp_count, layers


def _tier_config(rank, ranks, cores):
    """Resolve 3-tier UDMA QP count, route ratio, and AIV1 lane allocation."""
    local_raw = os.environ.get("ULYSSES_FULLMESH_SIZE")
    if local_raw:
        local = min(ranks, int(local_raw))
    else:
        local = int(os.environ.get("LOCAL_WORLD_SIZE", ranks))
    if local < 1 or ranks % local:
        raise ValueError(
            "ULYSSES_FULLMESH_SIZE / LOCAL_WORLD_SIZE must divide the world size"
        )
    nodes = int(os.environ.get("NODES_PER_FRAME", ranks // local))
    if nodes < 1:
        raise ValueError("NODES_PER_FRAME must be positive")
    node_start = rank // local * local
    frame_start = rank // (local * nodes) * local * nodes
    frame_end = min(ranks, frame_start + local * nodes)
    starts = (node_start, frame_start, 0)
    skips = (rank, node_start, frame_start)
    widths = (1, local, frame_end - frame_start)
    peers = (local - 1, frame_end - frame_start - local, ranks - widths[2])
    qp_num = _qp_count()
    qps, first, second, raw_demand = [], [], [], []
    for tier, name in enumerate(("INTRA_NODE", "INTER_NODE", "INTER_FRAME")):
        default_qps = 1 if tier == 0 else qp_num
        count = int(os.environ.get(name + "_QP_NUM", default_qps))
        if not 1 <= count <= qp_num:
            raise ValueError(f"{name}_QP_NUM must be in [1, {qp_num}]")
        qps.append(count)
        raw_demand.append(peers[tier] * count)
        default_a = 1 if tier == 0 else 3
        a = int(os.environ.get(name + "_QP_CHUNK0", default_a))
        b = int(os.environ.get(name + "_QP_CHUNK1", 1))
        if min(a, b) < 0 or a + b == 0:
            raise ValueError(f"Invalid {name} QP chunk ratio")
        first.append(a)
        second.append(b)
    # Allocate AIV1 lanes: prefer 1 lane per (peer, qp) when total demand fits
    # in core_count; otherwise share evenly across active tiers.
    active_tiers = max(1, sum(p > 0 for p in peers))
    even_budget = max(1, cores // active_tiers)
    lanes = []
    for tier, name in enumerate(("INTRA_NODE", "INTER_NODE", "INTER_FRAME")):
        if sum(raw_demand) <= cores:
            default_lanes = raw_demand[tier]
        else:
            default_lanes = min(even_budget, raw_demand[tier])
        lane_count = int(os.environ.get(name + "_UDMA_CORES", default_lanes))
        if lane_count < int(peers[tier] > 0):
            raise ValueError(f"Insufficient {name}_UDMA_CORES")
        lanes.append(lane_count)
    if sum(lanes) > cores:
        raise ValueError(
            f"Total UDMA lanes {sum(lanes)} exceed available AIV1 cores {cores}"
        )
    return dict(
        STARTS=starts,
        SKIPS=skips,
        WIDTHS=widths,
        PEERS=peers,
        LANES=tuple(lanes),
        QPS=tuple(qps),
        FIRST=tuple(first),
        SECOND=tuple(second),
    )


@triton.jit
def _udma_send_tier(
    attn_ptr,
    staging_ptr,
    signals_ptr,
    rank,
    stage_offset,
    M,
    lane,
    START: tl.constexpr,
    SKIP: tl.constexpr,
    WIDTH: tl.constexpr,
    PEERS: tl.constexpr,
    LANES: tl.constexpr,
    QPS: tl.constexpr,
    FIRST: tl.constexpr,
    SECOND: tl.constexpr,
    RANK_SIZE: tl.constexpr,
    LOCAL_CHUNK: tl.constexpr,
    PEER_ELEMS: tl.constexpr,
    PIPE_M: tl.constexpr,
    PIPE_ELEMS: tl.constexpr,
    BUFFER_ELEMS: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    NUM_BUFFERS: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
):
    """UDMA putmem_signal for every (stage, peer) belonging to one tier.

    Each (peer, QP) has a single owner AIV1 lane across all stages so SQ/CQ
    submission and quiet never race across cores.
    """
    for send_stage_id in range(0, NUM_STAGES):
        send_global = stage_offset + send_stage_id
        if QPS == 1 or (FIRST == 1 and SECOND == 1):
            qp = send_global % QPS
        else:
            window: tl.constexpr = FIRST + SECOND
            qp = (
                (send_global // window) * 2
                + ((send_global % window) >= FIRST).to(tl.int32)
            ) % QPS
        send_buf = send_global % NUM_BUFFERS
        send_epoch = send_global + 1
        send_m_begin = send_stage_id * PIPE_M
        send_rows = tl.minimum(M - send_m_begin, PIPE_M)
        send_buf_base = send_buf * BUFFER_ELEMS
        for idx in range(lane, PEERS * QPS, max(1, LANES)):
            if idx % QPS == qp:
                target_rank = START + idx // QPS
                target_rank += (target_rank >= SKIP).to(tl.int32) * WIDTH
                writable_staging = staging_ptr
                if send_global >= NUM_BUFFERS:
                    consumed_tok = dl.wait(
                        signals_ptr
                        + (
                            1
                            + (NUM_BUFFERS + send_buf) * RANK_SIZE
                            + target_rank
                        )
                        * SIGNAL_STRIDE,
                        1,
                        "sys",
                        "acquire",
                        waitValue=send_epoch - NUM_BUFFERS,
                    )
                    writable_staging = dl.consume_token(
                        writable_staging, consumed_tok
                    )
                libshmem_device.putmem_signal_nbi_lowlevel(
                    writable_staging + send_buf_base + rank * PIPE_ELEMS,
                    attn_ptr
                    + target_rank * PEER_ELEMS
                    + send_m_begin * LOCAL_CHUNK,
                    send_rows * LOCAL_CHUNK * ELEMENT_BYTES,
                    (
                        signals_ptr
                        + (1 + send_buf * RANK_SIZE + rank) * SIGNAL_STRIDE
                    ).to(tl.pointer_type(tl.uint64)),
                    send_epoch.to(tl.uint64),
                    libshmem_device.ACLSHMEM_SIGNAL_SET,
                    target_rank,
                    qp_id=qp,
                    transport=libshmem_device.ACLSHMEM_TRANSPORT_UDMA,
                )
    for idx in range(lane, PEERS * QPS, max(1, LANES)):
        my_qp = idx % QPS
        target_rank = START + idx // QPS
        target_rank += (target_rank >= SKIP).to(tl.int32) * WIDTH
        libshmem_device.quiet_lowlevel(
            target_rank,
            qp_id=my_qp,
            transport=libshmem_device.ACLSHMEM_TRANSPORT_UDMA,
        )


@triton.jit(do_not_specialize=["rank", "stage_offset"])
def kernel_sp_ulysses_o_all2all_gemm(
    attn_ptr,
    staging_ptr,
    signals_ptr,
    weight_ptr,
    output_ptr,
    rank,
    stage_offset,
    M,
    N,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    RANK_SIZE: tl.constexpr,
    LOCAL_CHUNK: tl.constexpr,
    PEER_ELEMS: tl.constexpr,
    PIPE_M: tl.constexpr,
    PIPE_ELEMS: tl.constexpr,
    BUFFER_ELEMS: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    NUM_BUFFERS: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    STARTS: tl.constexpr,
    SKIPS: tl.constexpr,
    WIDTHS: tl.constexpr,
    PEERS: tl.constexpr,
    LANES: tl.constexpr,
    QPS: tl.constexpr,
    FIRST: tl.constexpr,
    SECOND: tl.constexpr,
):
    """Execute a putmem_signal All2All and source-major GEMM pipeline with explicit CV scopes.

    * ``scope("vector")`` AIV1 (``pid < RANK_SIZE``): waits for ``consumed``
      before reusing a staging slot, issues UDMA ``putmem_signal`` for data +
      ``ready``, and advances immediately to the next stage (overlapping with
      AIC GEMM).
    * ``scope("cube")`` AIC: waits directly on all remote ``ready`` signals via
      ``dl.wait``, runs the stage GEMM, and hands off completion to its paired
      AIV0 via ``sync_block_set("cube", "vector", 15, PIPE_FIX, PIPE_MTE2)``.
    * ``scope("vector")`` AIV0: waits on ``sync_block_wait``, publishes this
      core's local completion flag, and ``pid < RANK_SIZE`` waits for all local
      AICs before sending ``consumed`` back to the remote sender.
    """
    pid = tl.program_id(0)
    core_count = tl.num_programs(0)

    n_tiles = tl.cdiv(N, BLOCK_SIZE_N)
    stage_m_tiles = tl.cdiv(PIPE_M, BLOCK_SIZE_M)
    stage_tiles = stage_m_tiles * n_tiles
    local_k_tiles = tl.cdiv(LOCAL_CHUNK, BLOCK_SIZE_K)
    local_done_base: tl.constexpr = 1 + (2 * NUM_BUFFERS + 1) * RANK_SIZE

    with ext.scope(core_mode="cube"):
        for stage_id in range(0, NUM_STAGES):
            global_stage = stage_offset + stage_id
            buffer_id = global_stage % NUM_BUFFERS
            epoch = global_stage + 1
            stage_m_begin = stage_id * PIPE_M
            buffer_base = buffer_id * BUFFER_ELEMS

            waited = tl.full((), 0, tl.int32)
            staging_off = tl.full((), 0, tl.int64)

            for stage_tile_id in range(pid, stage_tiles, core_count):
                tile_m, tile_n = gemm_swizzle2d(
                    stage_tile_id,
                    PIPE_M,
                    N,
                    BLOCK_SIZE_M,
                    BLOCK_SIZE_N,
                    swizzle_direction=1,
                )
                stage_m_offsets = (
                    tile_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
                )
                m_offsets = stage_m_begin + stage_m_offsets
                n_offsets = (
                    tile_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
                )
                if not EVEN_M:
                    m_mask = m_offsets[:, None] < M
                if not EVEN_N:
                    n_mask = n_offsets[None, :] < N
                accumulator = tl.zeros(
                    (BLOCK_SIZE_M, BLOCK_SIZE_N),
                    dtype=tl.float32,
                )

                # Match Golden's canonical global source order 0 .. RANK_SIZE-1
                # on every rank so FP32 accumulation matches Golden's K axis.
                # On the first tile of each stage, wait per remote source right
                # before consuming it to overlap arrival with earlier sources.
                # Staging is always PIPE_M-aligned (a multiple of BLOCK_SIZE_M),
                # so remote loads never cross buffer bounds; rows >= M in the
                # tail tile are masked out at tl.store.
                for source_rank in range(0, RANK_SIZE):
                    if source_rank != rank:
                        if waited == 0:
                            rtok = dl.wait(
                                signals_ptr
                                + (1 + buffer_id * RANK_SIZE + source_rank)
                                * SIGNAL_STRIDE,
                                1,
                                "sys",
                                "acquire",
                                waitValue=epoch,
                            )
                            staging_off = dl.consume_token(staging_off, rtok)
                    for local_k_tile in range(0, local_k_tiles):
                        local_k_offsets = (
                            local_k_tile * BLOCK_SIZE_K
                            + tl.arange(0, BLOCK_SIZE_K)
                        )
                        global_k_offsets = (
                            source_rank * LOCAL_CHUNK + local_k_offsets
                        )
                        if not EVEN_K:
                            k_mask = local_k_offsets < LOCAL_CHUNK
                        local_a_offsets = (
                            source_rank * PEER_ELEMS
                            + m_offsets[:, None] * LOCAL_CHUNK
                            + local_k_offsets[None, :]
                        )
                        remote_a_offsets = (
                            buffer_base
                            + source_rank * PIPE_ELEMS
                            + stage_m_offsets[:, None] * LOCAL_CHUNK
                            + local_k_offsets[None, :]
                        )
                        b_offsets = (
                            n_offsets[None, :] * stride_wn
                            + global_k_offsets[:, None] * stride_wk
                        )
                        if source_rank == rank:
                            if EVEN_M and EVEN_K:
                                a = tl.load(attn_ptr + local_a_offsets)
                            elif EVEN_K:
                                a = tl.load(
                                    attn_ptr + local_a_offsets,
                                    mask=m_mask,
                                    other=0.0,
                                )
                            elif EVEN_M:
                                a = tl.load(
                                    attn_ptr + local_a_offsets,
                                    mask=k_mask[None, :],
                                    other=0.0,
                                )
                            else:
                                a = tl.load(
                                    attn_ptr + local_a_offsets,
                                    mask=m_mask & k_mask[None, :],
                                    other=0.0,
                                )
                        else:
                            if EVEN_K:
                                a = tl.load(
                                    staging_ptr + staging_off + remote_a_offsets
                                )
                            else:
                                a = tl.load(
                                    staging_ptr + staging_off + remote_a_offsets,
                                    mask=k_mask[None, :],
                                    other=0.0,
                                )
                        if EVEN_K and EVEN_N:
                            b = tl.load(weight_ptr + b_offsets)
                        elif EVEN_K:
                            b = tl.load(
                                weight_ptr + b_offsets,
                                mask=n_mask,
                                other=0.0,
                            )
                        elif EVEN_N:
                            b = tl.load(
                                weight_ptr + b_offsets,
                                mask=k_mask[:, None],
                                other=0.0,
                            )
                        else:
                            b = tl.load(
                                weight_ptr + b_offsets,
                                mask=k_mask[:, None] & n_mask,
                                other=0.0,
                            )
                        accumulator += tl.dot(a, b)

                waited = tl.full((), 1, tl.int32)
                ext.compile_hint(accumulator, "matmul_at_least_once")
                output_offsets = (
                    m_offsets[:, None] * stride_om
                    + n_offsets[None, :] * stride_on
                )
                if EVEN_M and EVEN_N:
                    tl.store(
                        output_ptr + output_offsets,
                        accumulator.to(output_ptr.dtype.element_ty),
                    )
                elif EVEN_N:
                    tl.store(
                        output_ptr + output_offsets,
                        accumulator.to(output_ptr.dtype.element_ty),
                        mask=m_mask,
                    )
                elif EVEN_M:
                    tl.store(
                        output_ptr + output_offsets,
                        accumulator.to(output_ptr.dtype.element_ty),
                        mask=n_mask,
                    )
                else:
                    tl.store(
                        output_ptr + output_offsets,
                        accumulator.to(output_ptr.dtype.element_ty),
                        mask=m_mask & n_mask,
                    )

            ext.sync_block_set(
                "cube", "vector", 15, ext.PIPE.PIPE_FIX, ext.PIPE.PIPE_MTE2
            )

    with ext.scope(core_mode="vector"):
        subblock_idx = ext.sub_vec_id()
        if subblock_idx == 1:
            if LANES[0] > 0:
                if pid < LANES[0]:
                    _udma_send_tier(
                        attn_ptr, staging_ptr, signals_ptr, rank, stage_offset, M,
                        pid, STARTS[0], SKIPS[0], WIDTHS[0], PEERS[0], LANES[0],
                        QPS[0], FIRST[0], SECOND[0], RANK_SIZE, LOCAL_CHUNK,
                        PEER_ELEMS, PIPE_M, PIPE_ELEMS, BUFFER_ELEMS, NUM_STAGES,
                        NUM_BUFFERS, SIGNAL_STRIDE,
                    )
            if LANES[1] > 0:
                if pid >= LANES[0] and pid < LANES[0] + LANES[1]:
                    _udma_send_tier(
                        attn_ptr, staging_ptr, signals_ptr, rank, stage_offset, M,
                        pid - LANES[0], STARTS[1], SKIPS[1], WIDTHS[1], PEERS[1],
                        LANES[1], QPS[1], FIRST[1], SECOND[1], RANK_SIZE,
                        LOCAL_CHUNK, PEER_ELEMS, PIPE_M, PIPE_ELEMS, BUFFER_ELEMS,
                        NUM_STAGES, NUM_BUFFERS, SIGNAL_STRIDE,
                    )
            if LANES[2] > 0:
                if pid >= LANES[0] + LANES[1] and pid < LANES[0] + LANES[1] + LANES[2]:
                    _udma_send_tier(
                        attn_ptr, staging_ptr, signals_ptr, rank, stage_offset, M,
                        pid - LANES[0] - LANES[1], STARTS[2], SKIPS[2], WIDTHS[2],
                        PEERS[2], LANES[2], QPS[2], FIRST[2], SECOND[2], RANK_SIZE,
                        LOCAL_CHUNK, PEER_ELEMS, PIPE_M, PIPE_ELEMS, BUFFER_ELEMS,
                        NUM_STAGES, NUM_BUFFERS, SIGNAL_STRIDE,
                    )

        if subblock_idx == 0:
            for ack_stage_id in range(0, NUM_STAGES):
                ack_global = stage_offset + ack_stage_id
                ack_buf = ack_global % NUM_BUFFERS
                ack_epoch = ack_global + 1
                ext.sync_block_wait(
                    "cube", "vector", 15, ext.PIPE.PIPE_FIX, ext.PIPE.PIPE_MTE2
                )
                libshmem_device.quiet_lowlevel(
                    transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
                )
                dl.notify(
                    signals_ptr
                    + (local_done_base + ack_buf * core_count + pid) * SIGNAL_STRIDE,
                    rank,
                    ack_epoch,
                )
                if pid == 0:
                    done_off = tl.full((), 0, tl.int64)
                    for core_idx in range(0, core_count):
                        dtok = dl.wait(
                            signals_ptr
                            + (local_done_base + ack_buf * core_count + core_idx)
                            * SIGNAL_STRIDE,
                            1,
                            "sys",
                            "acquire",
                            waitValue=ack_epoch,
                        )
                        done_off = dl.consume_token(done_off, dtok)
                    consumed_sig = (
                        1 + (NUM_BUFFERS + ack_buf) * RANK_SIZE + rank
                    ) * SIGNAL_STRIDE
                    for ack_target in range(0, RANK_SIZE):
                        if ack_target != rank:
                            dl.notify(
                                signals_ptr + consumed_sig + done_off,
                                ack_target,
                                ack_epoch,
                            )


def _signal_words(rank_size, core_count):
    """Number of int64 elements in the dedicated symmetric signal buffer."""
    # Slot 0: immutable dummy source;
    # [1 .. 2*BUFFER_COUNT*R]: ready + consumed signals;
    # [1 + 2*BUFFER_COUNT*R .. +R]: per-sender dummy payload destinations;
    # [1 + (2*BUFFER_COUNT+1)*R .. +BUFFER_COUNT*core_count]: local AIC done flags.
    return (
        1 + (2 * BUFFER_COUNT + 1) * rank_size + BUFFER_COUNT * core_count
    ) * SIGNAL_STRIDE_I64


def _pipeline_layout(local_sequence_length, local_chunk, rank_size, pipe_m):
    """Return element counts for the fixed two-buffer M pipeline."""
    pipe_elems = pipe_m * local_chunk
    buffer_elems = rank_size * pipe_elems
    staging_elems = BUFFER_COUNT * buffer_elems
    stage_count = (local_sequence_length + pipe_m - 1) // pipe_m
    return pipe_m, pipe_elems, buffer_elems, staging_elems, stage_count


def _default_pipe_m(sequence_length, ranks, local_heads, head_dim, out_features):
    override = os.environ.get("ULYSSES_PIPE_M")
    if override:
        pipe_m = int(override)
        if pipe_m < BLOCK_M or pipe_m % BLOCK_M != 0:
            raise ValueError(f"ULYSSES_PIPE_M must be a positive multiple of {BLOCK_M}, got {pipe_m}")
        return pipe_m
    if ranks == 4 and head_dim == 128 and out_features == 4096:
        total_heads = ranks * local_heads
        if 2040 <= sequence_length <= 2048 and total_heads in (16, 32, 56):
            return 512
        if 2040 <= sequence_length <= 2048 and total_heads == 8:
            return 1024
        if 2048 < sequence_length <= 4096 and total_heads in (32, 56):
            return 512
        if 2048 < sequence_length <= 4096 and total_heads in (8, 16):
            return 1024
        if 4096 < sequence_length <= 8192 and total_heads in (32, 56):
            return 1024
        if sequence_length > 8192 and total_heads == 8:
            return 4096
    if ranks >= 8:
        if sequence_length <= 2048:
            return 512
        if sequence_length <= 8192:
            return 1024
        return 2048
    return BLOCK_M * STAGE_M_TILES_PER_RANK * ranks


class SpUlyssesOAll2AllGemmKernel:
    """Launch the fused operator using a caller-owned symmetric workspace.

    All ranks must use matching shapes and enter calls in the same order.
    Inputs, weights, output, and workspace use matching BF16 or FP16. The workspace must not
    be shared by concurrent launches.
    """

    def __init__(self, rank, world_size, staging):
        self.core_count = self._validate_world_size(world_size)
        if not 0 <= rank < world_size:
            raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
        if staging.dtype not in (torch.bfloat16, torch.float16) or not staging.is_contiguous():
            raise ValueError("staging must be a contiguous BF16/FP16 symmetric tensor")
        self.rank = rank
        self.world_size = world_size
        self.staging = staging
        self.signals = ash.aclshmem_create_tensor(
            [_signal_words(world_size, self.core_count)],
            dtype=torch.int64,
            device_id=staging.device.index,
        )
        self.signals.zero_()
        self.stage_offset = 0
        self.tier_cfg = _tier_config(rank, world_size, self.core_count)
        self._launcher = kernel_sp_ulysses_o_all2all_gemm[self.core_count, 1, 1]

    @staticmethod
    def _validate_world_size(world_size):
        core_count = driver.active.utils.get_aicore_num()
        if core_count <= 0:
            raise RuntimeError(f"Invalid AI core count: {core_count}")
        # At least one AIV1 core must be available.
        if world_size < 1:
            raise ValueError(f"world_size must be positive, got {world_size}")
        return core_count

    @staticmethod
    def workspace_size(world_size, local_heads, head_dim):
        """Return the required symmetric workspace size in BF16/FP16 elements.

        The fixed pipeline workspace does not depend on sequence length.
        """
        SpUlyssesOAll2AllGemmKernel._validate_world_size(world_size)
        if local_heads <= 0 or head_dim <= 0:
            raise ValueError("local_heads and head_dim must be positive")
        pipe_m = BLOCK_M * STAGE_M_TILES_PER_RANK * world_size
        if world_size == 4 and local_heads == 2 and head_dim == 128:
            pipe_m = 4096
        return _pipeline_layout(1, local_heads * head_dim, world_size, pipe_m)[3]

    def forward(self, attn_out, weight, output):
        """Write and return output with shape [S_total / world_size, N]."""
        if attn_out.ndim != 3 or weight.ndim != 2 or output.ndim != 2:
            raise ValueError("attn_out, weight, and output must be 3D, 2D, and 2D")
        total_sequence_length, local_heads, head_dim = attn_out.shape
        if min(total_sequence_length, local_heads, head_dim, weight.shape[0]) <= 0:
            raise ValueError("input dimensions must be positive")
        if total_sequence_length % self.world_size:
            raise ValueError("S_total must be divisible by world_size")
        local_sequence_length = total_sequence_length // self.world_size
        local_chunk = local_heads * head_dim
        out_features = weight.shape[0]
        if weight.shape[1] != self.world_size * local_chunk:
            raise ValueError("weight must have shape [N, world_size * H_local * D]")
        if tuple(output.shape) != (local_sequence_length, out_features):
            raise ValueError("output must have shape [S_total / world_size, N]")
        for name, tensor in (
            ("attn_out", attn_out),
            ("weight", weight),
            ("output", output),
        ):
            if tensor.dtype != self.staging.dtype:
                raise ValueError(f"{name} must match the staging dtype (BF16 or FP16)")
            if tensor.device != self.staging.device:
                raise ValueError(f"{name} and staging must be on the same device")
        if not attn_out.is_contiguous():
            raise ValueError("attn_out must be contiguous")
        pipe_m = _default_pipe_m(
            local_sequence_length, self.world_size, local_heads, head_dim, out_features
        )
        aligned_m = max(
            BLOCK_M,
            ((local_sequence_length + BLOCK_M - 1) // BLOCK_M) * BLOCK_M,
        )
        pipe_m = min(pipe_m, aligned_m)
        default_pipe_m = BLOCK_M * STAGE_M_TILES_PER_RANK * self.world_size
        if pipe_m > default_pipe_m:
            req = _pipeline_layout(local_sequence_length, local_chunk, self.world_size, pipe_m)[3]
            if self.staging.numel() < req:
                pipe_m = default_pipe_m
        (
            pipe_m,
            pipe_elems,
            buffer_elems,
            staging_elems,
            stage_count,
        ) = _pipeline_layout(local_sequence_length, local_chunk, self.world_size, pipe_m)
        if self.staging.numel() < staging_elems:
            raise ValueError(
                f"staging requires {staging_elems} elements, "
                f"got {self.staging.numel()}"
            )

        block_k = 256 if (local_chunk >= 512 and local_chunk % 256 == 0) else BLOCK_K
        stage_offset = self.stage_offset
        self.stage_offset += stage_count
        self._launcher(
            attn_out,
            self.staging,
            self.signals,
            weight,
            output,
            self.rank,
            stage_offset,
            local_sequence_length,
            out_features,
            weight.stride(0),
            weight.stride(1),
            output.stride(0),
            output.stride(1),
            RANK_SIZE=self.world_size,
            LOCAL_CHUNK=local_chunk,
            PEER_ELEMS=local_sequence_length * local_chunk,
            PIPE_M=pipe_m,
            PIPE_ELEMS=pipe_elems,
            BUFFER_ELEMS=buffer_elems,
            NUM_STAGES=stage_count,
            NUM_BUFFERS=BUFFER_COUNT,
            SIGNAL_STRIDE=SIGNAL_STRIDE_I64,
            BLOCK_SIZE_M=BLOCK_M,
            BLOCK_SIZE_N=BLOCK_N,
            BLOCK_SIZE_K=block_k,
            EVEN_M=(local_sequence_length % pipe_m == 0),
            EVEN_N=(out_features % BLOCK_N == 0),
            EVEN_K=(local_chunk % block_k == 0),
            **self.tier_cfg,
            enable_dynamic_cv_pipeline=False,
            enable_mixed_cv=True,
            compile_mode="simd",
            enable_preload=True,
            multibuffer=True,
            disable_auto_inject_block_sync=True,
        )
        return output


def reference_gemm_input(attn_out, weight):
    """Reference HCCL All2All and layout conversion."""
    world_size = dist.get_world_size()
    total_sequence_length, local_heads, head_dim = attn_out.shape
    if total_sequence_length % world_size:
        raise ValueError("S_total must be divisible by world_size")
    local_sequence_length = total_sequence_length // world_size
    hidden_size = world_size * local_heads * head_dim
    if weight.ndim != 2 or weight.shape[1] != hidden_size:
        raise ValueError("weight must have shape [N, world_size * H_local * D]")
    recv = torch.empty_like(attn_out)
    dist.all_to_all_single(recv, attn_out.contiguous())
    gemm_input = (
        recv.reshape(world_size, local_sequence_length, local_heads, head_dim)
        .permute(1, 0, 2, 3)
        .reshape(local_sequence_length, hidden_size)
        .contiguous()
    )
    return gemm_input



def _cpu_reference(attn_out, weight):
    """Complete the collective on every rank before returning lazy CPU chunks."""
    gemm_input = reference_gemm_input(attn_out, weight)

    def chunks():
        weight_fp64 = weight.detach().cpu().double().T
        for start in range(0, gemm_input.shape[0], 64):
            rows = gemm_input[start:start + 64].detach().cpu().double()
            yield start, torch.matmul(rows, weight_fp64)

    return chunks()



def _check_cpu_reference(actual, expected, chunks):
    """
    Chunks must cover every output row in order. Aggregate metrics over the
    complete output, rather than checking only direct-comparison mismatches.
    """
    statistics = [
        {"max_relative": 0.0, "sum_relative": 0.0, "sum_squared": 0.0, "small_errors": 0}
        for _ in range(2)
    ]
    normal_count = small_count = next_row = 0
    for start, truth in chunks:
        truth = truth.detach().cpu().double()
        if (truth.ndim != 2 or start != next_row or truth.shape[0] == 0
                or truth.shape[1] != actual.shape[1]
                or start + truth.shape[0] > actual.shape[0]):
            raise ValueError("CPU reference chunks must cover output rows in order")
        next_row = start + truth.shape[0]
        if not torch.isfinite(truth).all():
            raise ValueError("CPU FP64 reference contains NaN or Inf")
        small_threshold = 2 ** (-8) if actual.dtype == torch.bfloat16 else 2 ** (-11)
        small = truth.abs() < small_threshold
        normal = ~small
        normal_count += int(normal.sum())
        small_count += int(small.sum())
        for result, stats in zip((actual, expected), statistics):
            values = result[start:next_row].detach().cpu().double()
            if not torch.isfinite(values).all():
                raise ValueError("result contains NaN or Inf")
            difference = values - truth
            relative = difference[normal].abs() / (truth[normal].abs() + 1e-7)
            if relative.numel():
                stats["max_relative"] = max(stats["max_relative"], float(relative.max()))
                stats["sum_relative"] += float(relative.sum())
                stats["sum_squared"] += float(difference[normal].square().sum())
            stats["small_errors"] += int((difference[small].abs() > 2 ** (-16)).sum())
    if next_row != actual.shape[0] or actual.shape != expected.shape:
        raise ValueError("CPU reference must cover the complete output")

    def ratio(custom, reference):
        return custom / reference if reference else (1.0 if custom == 0 else float("inf"))

    def within(value, limit):
        return value <= limit or math.isclose(value, limit, rel_tol=1e-12, abs_tol=1e-12)

    metrics = []
    for stats in statistics:
        metrics.append({
            "mare": stats["max_relative"],
            "mere": stats["sum_relative"] / max(normal_count, 1),
            "rmse": math.sqrt(stats["sum_squared"] / max(normal_count, 1)),
        })
    ratios = {name: ratio(metrics[0][name], metrics[1][name]) for name in metrics[0]}
    normal_pass = all(within(ratios[name], limit)
                      for name, limit in (("mare", 2.0), ("mere", 1.2), ("rmse", 1.2)))
    small_ratio = statistics[0]["small_errors"] / max(statistics[1]["small_errors"], 1)
    passed = normal_pass and within(small_ratio, 2.0)
    return passed, (
        f"CPU FP64: normal_count={normal_count}, small_count={small_count}, "
        f"kernel_metrics={metrics[0]}, torch_metrics={metrics[1]}, ratios={ratios} "
        f"(limits: mare=2.0, mere=1.2, rmse=1.2), "
        f"small_errors={statistics[0]['small_errors']}/{statistics[1]['small_errors']}, "
        f"small_count_ratio={small_ratio} (limit=2.0)"
    )


def check_accuracy(actual, expected, attn_out, weight, rtol=None, atol=None, context="result"):
    """Collectively check Ulysses output, falling back to full CPU FP64 metrics.

    All ranks must call this function. Direct comparison is tried first; only
    failing ranks compute CPU GEMMs, after all ranks exchange reference inputs.
    This diagnostic is separate from forward() and is never run implicitly.
    Unset tolerances follow the output dtype: FP16 keeps more mantissa bits
    than BF16 and tolerates a tighter bound.
    """
    if rtol is None:
        rtol = 5e-3 if actual.dtype == torch.bfloat16 else 1e-3
    if atol is None:
        atol = rtol
    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    passed = torch.tensor([1], dtype=torch.int32, device=actual.device)
    error_msg = ""
    try:
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    except AssertionError as err:
        passed[0] = 0
        error_msg = str(err)
    if world_size == 1:
        all_passed = [passed]
    else:
        all_passed = [
            torch.zeros(1, dtype=torch.int32, device=actual.device) for _ in range(world_size)
        ]
        dist.all_gather(all_passed, passed)
    cpu_details = ""
    if any(r.item() == 0 for r in all_passed):
        try:
            chunks = _cpu_reference(attn_out, weight)
            if passed.item() == 0:
                cpu_passed, cpu_details = _check_cpu_reference(actual, expected, chunks)
                passed[0] = int(cpu_passed)
                if not cpu_passed:
                    error_msg += "\n" + cpu_details
        except Exception as err:
            passed[0] = 0
            error_msg += f"\nCPU reference failed: {type(err).__name__}: {err}"
        if world_size > 1:
            dist.all_gather(all_passed, passed)
    for rank_id in range(world_size):
        if rank == rank_id:
            if all_passed[rank_id].item() == 1:
                print(
                    f"[PASS] Rank {rank}: {context} "
                    + (f"passed CPU fallback after direct comparison failed. {cpu_details}"
                       if cpu_details else
                       f"matches golden within tolerances (rtol={rtol}, atol={atol})."),
                    flush=True,
                )
            else:
                print(
                    f"[FAIL] Rank {rank}: {context} does NOT match "
                    f"golden. Details:\n{error_msg}",
                    flush=True,
                )
        if distributed:
            dist.barrier()
    if any(r.item() == 0 for r in all_passed):
        raise AssertionError(error_msg or f"{context} correctness check failed")
