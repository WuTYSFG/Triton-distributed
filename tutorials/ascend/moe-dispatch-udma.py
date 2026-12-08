# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Ascend UDMA MoE dispatch using one resident single kernel.

The candidate starts from ``mlp_input + scatter_index`` and local send/receive
counts, matching the Torch/HCCL reference. The single kernel builds metadata,
gathers tokens into bounded sender rings, sends peer tiles with readiness
signals, and restores expert-major/source-major output. Self traffic copies
straight to output. Reusable workspace belongs to one ordered stream.

The kernel, workspace lifecycle and task helpers are defined in this file.
MOE_STAGE_DEPTH bounds receive tiles per source independently of each
sender ring. MOE_SEND_WINDOW bounds in-flight puts per sender. By default,
use two slots when senders share routes and the ring allows it, otherwise one.
Senders quiet each used (peer, QP) once per window before releasing
its ring slots. Ready/free signals carry epochs and tile sequence numbers;
receive consumers interleave sources when stage slots are not reused.
MOE_COMM_TILE_ROWS (formerly MOE_TILE_ROWS) sizes each GM-to-GM put. Local
gather and restore use MOE_LOCAL_TILE_ROWS x MOE_LOCAL_TILE_COLS blocks.
Set QP_NUM before calling init_dispatch_shmem. Ranks are node-major, with
MOE_RANKS_PER_NODE defaulting to LOCAL_WORLD_SIZE and NODES_PER_FRAME to
the entire job. INTRA_NODE, INTER_NODE and INTER_FRAME each accept _QP_NUM
and _UDMA_CORES overrides. MOE_PACKER_CORES sets the number of packer cores
(default 16). CONSUMER_CORES defaults to the remaining vector cores.
Intra-node tiles round-robin. The two
other tiers use _QP_CHUNK0 and _QP_CHUNK1 tiles per route window (default 3:1).
Within each weighted window the two groups use even and odd QPs respectively;
successive windows rotate within each group. Peers start at different phases
so short MoE flows do not all use QP 0. A tile is one put on one QP.
As in reverse-all2all, every QP requests layer 0 by default. Set QP_NET_LAYERS
to one layer per QP (e.g. 0,1 for two QPs), or set QP_SET_NET_LAYER=0 to
leave layer selection to SHMEM. Cross-domain traffic always
uses reachable CLOS links; a QP group is not a guarantee of a physical link.
As in reverse-all2all-udma, the epoch/slot acknowledgements use remote scalar
stores, so participating peers need SHMEM peer-addressable signal memory.
Use identical settings on all ranks.
Each dispatch builds its (peer, QP) sender table inside the timed kernel.
Only launch configuration and reusable workspace allocation precede timing.
Run the standalone Torch/HCCL accuracy check with the default QP configuration:
    torchrun --standalone --nproc-per-node=4 tutorials/ascend/moe-dispatch-udma.py
For input sweeps and NPU event timing, use
``python/triton_dist/test/ascend/moe-dispatch-udma.py``.
"""

import os

import shmem as ash
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import triton
import triton.language as tl
import triton_dist.language as dl
from triton.runtime import driver
from triton.language.extra.cann.extension import sync_block_all
from triton_dist.language.extra import libshmem_device as sh

from utils import SHMEM_PAGE_SIZE, configure_udma_qps, init_aclshmem


# 256-byte spacing covers the cache-line size of the target Ascend950.
SLOT = tl.constexpr(32)  # int64 words
TILE = int(os.environ.get("MOE_COMM_TILE_ROWS", os.environ.get("MOE_TILE_ROWS", "128")))
LOCAL_ROWS = int(os.environ.get("MOE_LOCAL_TILE_ROWS", "16"))
LOCAL_COLS = int(os.environ.get("MOE_LOCAL_TILE_COLS", "2048"))
DEPTH = int(os.environ.get("MOE_RING_DEPTH", "2"))
STAGE_DEPTH = int(os.environ.get("MOE_STAGE_DEPTH", "64"))
if min(TILE, DEPTH, STAGE_DEPTH) < 1:
    raise ValueError("communication tile, ring depth and stage depth must be positive")


TIERS = ("INTRA_NODE", "INTER_NODE", "INTER_FRAME")
_allocated_qps = 1


def _tier_qps(allocated):
    active = tuple(
        int(os.environ.get(f"{tier}_QP_NUM", default))
        for tier, default in zip(TIERS, (min(2, allocated), allocated, allocated))
    )
    if not all(1 <= count <= allocated for count in active):
        raise ValueError("each tier needs 1 <= active QPs <= QP_NUM")
    return active


def init_dispatch_shmem(rank, world_size, heap_bytes):
    """Allocate QP_NUM queues per peer before the collective SHMEM initialization."""
    global _allocated_qps
    allocated = int(os.environ.get("QP_NUM", 2))
    active = _tier_qps(allocated)
    layer_mode = configure_udma_qps(allocated)
    init_aclshmem(rank, world_size, heap_bytes, ash.OpEngineType.UDMA)
    _allocated_qps = allocated
    if rank == 0:
        print(
            f"UDMA QP_NUM={allocated} active_qps(intra,node,frame)={active} "
            f"net_layer={layer_mode}",
            flush=True,
        )


def _sender_config(world_size, cores):
    """Size the grid and workspace using rank-independent bounds, including partial frames."""
    qps = _tier_qps(_allocated_qps)
    local = int(
        os.environ.get(
            "MOE_RANKS_PER_NODE", os.environ.get("LOCAL_WORLD_SIZE", world_size)
        )
    )
    if world_size % local:
        raise ValueError("ranks per node must divide world size")
    nodes_per_frame = int(os.environ.get("NODES_PER_FRAME", world_size // local))
    frame = min(world_size, local * nodes_per_frame)
    peers = (local - 1, frame - local, world_size - (world_size % frame or frame))
    pairs = [count * queues for count, queues in zip(peers, qps)]
    lanes = tuple(int(os.environ.get(f"{tier}_UDMA_CORES", 8)) for tier in TIERS)
    for tier, count, workers in zip(TIERS, peers, lanes):
        if workers < 0 or (count and workers == 0):
            raise ValueError(f"{tier}_UDMA_CORES={workers} cannot serve {count} peers")
    packers = int(os.environ.get("MOE_PACKER_CORES", 16))
    owners = sum(lanes)
    receivers = int(os.environ.get("CONSUMER_CORES", cores - owners - packers))
    if min(owners, packers, receivers) < 1 or owners + packers + receivers != cores:
        raise ValueError(
            f"tier senders {lanes}, MOE_PACKER_CORES={packers}, CONSUMER_CORES={receivers} "
            f"must leave each role a core and sum to {cores} vector cores"
        )
    chunks = [(1, 1)]
    for tier in TIERS[1:]:
        weights = tuple(
            int(os.environ.get(f"{tier}_QP_CHUNK{route}", default))
            for route, default in enumerate((3, 1))
        )
        if min(weights) < 0 or sum(weights) == 0:
            raise ValueError(
                f"{tier} QP chunk weights must be nonnegative with positive sum"
            )
        chunks.append(weights)
    width = max(
        1, *(triton.cdiv(pairs[tier], lanes[tier]) for tier in range(3) if lanes[tier])
    )
    return lanes, packers, local, frame, qps, tuple(chunks), width


def prepare_context(n, k, d, r, e, cap, local_rank, device):
    """Allocate the reusable workspace for the single resident kernel."""
    if TILE * d * 2 > 256 * 1024 * 1024:
        raise ValueError("communication tile exceeds UDMA request limit")
    block_d = min(LOCAL_COLS, triton.next_power_of_2(d))
    # if LOCAL_ROWS > 128 or LOCAL_ROWS * block_d > 32768:
    #     raise ValueError('local tile exceeds the dispatch UB budget (max 128 rows and 32768 elements)')
    cores = driver.active.utils.get_aivector_core_num()
    lanes, producers, local, frame, qps, chunks, width = _sender_config(r, cores)
    owners = sum(lanes)
    send_window = int(
        os.environ.get("MOE_SEND_WINDOW", min(2, DEPTH) if width > 1 else 1)
    )
    if not 1 <= send_window <= DEPTH:
        raise ValueError("MOE_SEND_WINDOW must be between 1 and MOE_RING_DEPTH")
    c = dict(
        cap=cap,
        cores=cores,
        owners=owners,
        producers=producers,
        send_window=send_window,
        epoch=0,
        symmetric=[],
        routes=torch.empty((owners, width, 5), dtype=torch.int32, device=device),
        lanes=lanes,
        qps=qps,
        chunks=chunks,
        block_d=block_d,
        ranks_per_node=local,
        ranks_per_frame=frame,
    )

    def sym(shape, dtype):
        t = ash.aclshmem_create_tensor(shape, dtype=dtype, device_id=local_rank)
        c["symmetric"].append(t)
        return t

    tiles = triton.cdiv(cap, TILE)
    c["stage_depth"] = min(STAGE_DEPTH, tiles)
    c["stage"] = sym([r * c["stage_depth"] * TILE * d], torch.bfloat16)
    signals = r + 2 * r * c["stage_depth"] + (max(producers, owners) + owners) * DEPTH
    c["flags"] = sym([signals * SLOT.value], torch.int64)
    c["flags"].zero_()
    c["send"] = torch.empty(r * e, dtype=torch.int64, device=device)
    c["final"] = torch.empty_like(c["send"])
    c["totals"] = torch.empty(2 * r + e, dtype=torch.int64, device=device)
    c["prefix"] = torch.empty(r * (e + 1), dtype=torch.int64, device=device)
    c["inverse"] = torch.empty(n * k, dtype=torch.int32, device=device)
    c["ring"] = torch.empty(
        (owners * DEPTH * TILE * d,), dtype=torch.bfloat16, device=device
    )
    c["receive_tile_offsets"] = torch.empty(
        r * (tiles + 1), dtype=torch.int32, device=device
    )
    # At most ceil(source_rows/T) + E - 1 expert/tile intersections.
    c["receive_tasks"] = torch.empty(
        (r * (tiles + e) * 3,), dtype=torch.int64, device=device
    )
    c["receive_task_counts"] = torch.empty((r,), dtype=torch.int32, device=device)
    torch.npu.synchronize()
    return c


def free_context(c):
    torch.npu.synchronize()
    for t in reversed(c["symmetric"]):
        ash.aclshmem_free_tensor(t)


@triton.jit
def _segment_plan(
    counts,
    incoming,
    send,
    final,
    prefix,
    totals,
    worker,
    WORKERS: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    RB: tl.constexpr,
    EB: tl.constexpr,
):
    es = tl.arange(0, EB)
    rs = tl.arange(0, RB)
    for peer in range(worker, R, WORKERS):
        values = tl.load(counts + peer * E + es, es < E, 0).to(tl.int64)
        inclusive = tl.cumsum(values, 0)
        tl.store(send + peer * E + es, inclusive - values, es < E)
        tl.store(totals + peer, tl.sum(values, 0))
        values = tl.load(incoming + peer * E + es, es < E, 0).to(tl.int64)
        inclusive = tl.cumsum(values, 0)
        tl.store(prefix + peer * (E + 1) + es, inclusive - values, es < E)
        tl.store(prefix + peer * (E + 1) + E, tl.sum(values, 0))
        tl.store(totals + R + peer, tl.sum(values, 0))
    for expert in range(worker, E, WORKERS):
        values = tl.load(incoming + rs * E + expert, rs < R, 0).to(tl.int64)
        inclusive = tl.cumsum(values, 0)
        tl.store(final + rs * E + expert, inclusive - values, rs < R)
        tl.store(totals + 2 * R + expert, tl.sum(values, 0))


@triton.jit
def _finish_plan(
    send,
    final,
    totals,
    worker,
    WORKERS: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    RB: tl.constexpr,
    EB: tl.constexpr,
):
    rs = tl.arange(0, RB)
    es = tl.arange(0, EB)
    sv = tl.load(totals + rs, rs < R, 0)
    ev = tl.load(totals + 2 * R + es, es < E, 0)
    for peer in range(worker, R, WORKERS):
        base = tl.sum(tl.where(rs < peer, sv, 0), 0)
        ptr = send + peer * E + es
        tl.store(ptr, tl.load(ptr, es < E, 0) + base, es < E)
    for expert in range(worker, E, WORKERS):
        base = tl.sum(tl.where(es < expert, ev, 0), 0)
        ptr = final + rs * E + expert
        tl.store(ptr, tl.load(ptr, rs < R, 0) + base, rs < R)


def advance_epoch(c):
    c["epoch"] += 1
    if c["epoch"] >= 2**31:
        raise OverflowError("recreate dispatch workspace before epoch overflow")
    return c["epoch"]


@triton.jit
def build_receive_tasks(
    prefix,
    tasks,
    task_counts,
    tile_offsets,
    worker,
    W: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    MT: tl.constexpr,
    T: tl.constexpr,
    EB: tl.constexpr,
):
    experts = tl.arange(0, EB)
    for source in range(worker, R, W):
        begin = tl.load(prefix + source * (E + 1) + experts, experts < E, 0)
        end = tl.load(prefix + source * (E + 1) + experts + 1, experts < E, 0)
        parts = tl.where(
            (experts < E) & (end > begin), tl.cdiv(begin % T + end - begin, T), 0
        )
        offsets = tl.cumsum(parts, 0) - parts
        tl.store(task_counts + source, tl.sum(parts, 0).to(tl.int32))
        for part in range(tl.max(parts, 0)):
            active = part < parts
            q = tl.maximum(begin, (begin // T + part) * T)
            qend = tl.minimum(end, (begin // T + part + 1) * T)
            entry = tasks + (source * (MT + E) + offsets + part) * 3
            tl.store(entry, q, active)
            tl.store(entry + 1, qend - q, active)
            tl.store(entry + 2, experts, active)
            # Tasks are ordered by q. Exactly one task begins each nonempty tile.
            tl.store(
                tile_offsets + source * (MT + 1) + q // T,
                (offsets + part).to(tl.int32),
                active & (q % T == 0),
            )
        rows = tl.load(prefix + source * (E + 1) + E)
        tl.store(
            tile_offsets + source * (MT + 1) + tl.cdiv(rows, T),
            tl.sum(parts, 0).to(tl.int32),
        )


@triton.jit
def copy_receive_task(
    stage,
    output,
    prefix,
    final,
    source,
    q,
    rows,
    expert,
    E: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
):
    dst = (
        tl.load(final + source * E + expert)
        + q
        - tl.load(prefix + source * (E + 1) + expert)
    )
    for begin in range(0, rows, BM):
        rr = begin + tl.arange(0, BM)
        for db in range(tl.cdiv(D, BD)):
            cols = db * BD + tl.arange(0, BD)
            mask = (rr[:, None] < rows) & (cols[None, :] < D)
            # Widen before the D stride, including source-major stage offsets.
            stage_row = (source.to(tl.int64) * B + q // T % B) * T + q % T
            data = tl.load(
                stage + (stage_row + rr[:, None]) * D + cols[None, :], mask, 0
            )
            tl.store(output + (dst + rr[:, None]) * D + cols[None, :], data, mask)


@triton.jit
def copy_self_tasks(
    x,
    inverse,
    send,
    prefix,
    final,
    output,
    tasks,
    task_counts,
    worker,
    rank,
    W: tl.constexpr,
    E: tl.constexpr,
    MT: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
):
    count = tl.load(task_counts + rank)
    base = tl.load(send + rank * E)
    for task in range(worker, count, W):
        entry = tasks + (rank * (MT + E) + task) * 3
        q = tl.load(entry)
        rows = tl.load(entry + 1).to(tl.int32)
        expert = tl.load(entry + 2)
        dst = (
            tl.load(final + rank * E + expert)
            + q
            - tl.load(prefix + rank * (E + 1) + expert)
        )
        for begin in range(0, rows, BM):
            rr = begin + tl.arange(0, BM)
            tokens = tl.load(inverse + base + q + rr, rr < rows, 0).to(tl.int64)
            for db in range(tl.cdiv(D, BD)):
                cols = db * BD + tl.arange(0, BD)
                mask = (rr[:, None] < rows) & (cols[None, :] < D)
                data = tl.load(x + tokens[:, None] * D + cols[None, :], mask, 0)
                tl.store(output + (dst + rr[:, None]) * D + cols[None, :], data, mask)


@triton.jit
def _build_tier_routes(
    routes,
    rank,
    worker,
    WORKERS: tl.constexpr,
    R: tl.constexpr,
    LOCAL: tl.constexpr,
    FRAME: tl.constexpr,
    WIDTH: tl.constexpr,
    TIER: tl.constexpr,
    FIRST_OWNER: tl.constexpr,
    LANES: tl.constexpr,
    QPS: tl.constexpr,
    CHUNK0: tl.constexpr,
    CHUNK1: tl.constexpr,
):
    """Invert round-robin (peer, QP) ownership and write one tier in cyclic peer order."""
    if LANES > 0:
        node_start = rank // LOCAL * LOCAL
        frame_start = rank // FRAME * FRAME
        frame_end = tl.minimum(frame_start + FRAME, R)
        for entry in range(worker, LANES * WIDTH, WORKERS):
            pair = (entry % WIDTH) * LANES + entry // WIDTH
            peer_idx = pair // QPS
            queue = pair % QPS
            if TIER == 0:
                peers = LOCAL - 1
                peer = node_start + (rank - node_start + 1 + peer_idx) % LOCAL
            elif TIER == 1:
                peers = frame_end - frame_start - LOCAL
                peer = frame_start + (node_start + LOCAL - frame_start + peer_idx) % (
                    frame_end - frame_start
                )
            else:
                peers = R - (frame_end - frame_start)
                peer = (frame_end + peer_idx) % R
            peer = tl.where(peer_idx < peers, peer, rank)
            phase = rank + peer - (peer > rank).to(tl.int32)
            if TIER == 0 or QPS == 1:
                cycle = QPS
                start = queue
                length = 1
            else:
                group = queue % 2
                cycle = (CHUNK0 + CHUNK1) * ((QPS + 1 - group) // 2)
                start = (queue // 2) * (CHUNK0 + CHUNK1) + group * CHUNK0
                length = tl.where(group == 0, CHUNK0, CHUNK1)
            route = routes + (FIRST_OWNER * WIDTH + entry) * 5
            tl.store(route, peer)
            tl.store(route + 1, queue)
            tl.store(route + 2, (phase % cycle + cycle - start) % cycle)
            tl.store(route + 3, cycle)
            tl.store(route + 4, tl.where(peer_idx < peers, length, 0))


@triton.jit
def _tile_route(routes, entry, tile):
    route = routes + entry * 5
    peer = tl.load(route)
    queue = tl.load(route + 1)
    offset = tl.load(route + 2)
    cycle = tl.load(route + 3)
    length = tl.load(route + 4)
    return peer, queue, (tile + offset) % cycle < length


@triton.jit
def _drain_send_window(
    routes,
    used,
    free,
    owner,
    rank,
    epoch_base,
    ticket,
    count,
    Q: tl.constexpr,
    ROUTES: tl.constexpr,
):
    route_ids = tl.arange(0, triton.next_power_of_2(ROUTES))
    for entry in range(ROUTES):
        if ROUTES == 1 or tl.sum(tl.where(route_ids == entry, used, 0), 0) != 0:
            route = routes + (owner * ROUTES + entry) * 5
            sh.quiet_lowlevel(
                tl.load(route),
                transport=sh.ACLSHMEM_TRANSPORT_UDMA,
                qp_id=tl.load(route + 1),
            )
    for completed in range(ticket - count, ticket):
        slot = owner * Q + completed % Q
        dl.notify(free + slot * SLOT, rank, epoch_base + completed + 1)


@triton.jit
def _packer_lanes(owner, PACKERS: tl.constexpr, OWNERS: tl.constexpr):
    if PACKERS <= OWNERS:
        return 1
    elif PACKERS % OWNERS == 0:
        return PACKERS // OWNERS
    else:
        return PACKERS // OWNERS + (owner < PACKERS % OWNERS).to(tl.int32)


@triton.jit(do_not_specialize=["rank", "epoch"])
def kernel_dispatch_tile_pipeline(
    x,
    scatter,
    counts,
    incoming,
    send,
    final,
    prefix,
    totals,
    inverse,
    ring,
    stage,
    output,
    flags,
    routes,
    receive_tasks,
    receive_task_counts,
    receive_tile_offsets,
    rank,
    epoch,
    N: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    CAP: tl.constexpr,
    T: tl.constexpr,
    Q: tl.constexpr,
    WINDOW: tl.constexpr,
    B: tl.constexpr,
    OWNERS: tl.constexpr,
    ROUTES: tl.constexpr,
    LOCAL: tl.constexpr,
    FRAME: tl.constexpr,
    TIER_LANES: tl.constexpr,
    TIER_QPS: tl.constexpr,
    CHUNKS: tl.constexpr,
    PACKERS: tl.constexpr,
    WORKERS: tl.constexpr,
    RB: tl.constexpr,
    EB: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
):
    """Packers stripe BM-row blocks across one sender's contiguous GM tile.

    Each group enumerates the same nonempty (tile, route) tickets as its
    sender. Each packer signals completion. Quiet on the submitting QP frees
    the shared source slot. Reusing a destination slot waits for the consumer
    of tile-B regardless of the QP that sent it.
    """
    worker = tl.program_id(0)
    MT: tl.constexpr = (CAP + T - 1) // T
    # Prepare the inverse map and segmented prefixes cooperatively.
    for inv_begin in range(worker * 256, N * K, WORKERS * 256):
        branch = inv_begin + tl.arange(0, 256)
        dst = tl.load(scatter + branch, branch < N * K, 0)
        tl.store(inverse + dst, branch // K, branch < N * K)
    _segment_plan(
        counts, incoming, send, final, prefix, totals, worker, WORKERS, R, E, RB, EB
    )
    for tier in tl.static_range(3):
        _build_tier_routes(
            routes,
            rank,
            worker,
            WORKERS,
            R,
            LOCAL,
            FRAME,
            ROUTES,
            tier,
            (0, TIER_LANES[0], TIER_LANES[0] + TIER_LANES[1])[tier],
            TIER_LANES[tier],
            TIER_QPS[tier],
            CHUNKS[tier][0],
            CHUNKS[tier][1],
        )
    sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
    sync_block_all("all_vector", 0)
    _finish_plan(send, final, totals, worker, WORKERS, R, E, RB, EB)
    build_receive_tasks(
        prefix,
        receive_tasks,
        receive_task_counts,
        receive_tile_offsets,
        worker,
        WORKERS,
        R,
        E,
        MT,
        T,
        EB,
    )
    sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
    sync_block_all("all_vector", 1)
    # All roles fit in the resident vector-core budget.
    PRODUCERS: tl.constexpr = PACKERS
    RECEIVERS: tl.constexpr = WORKERS - PRODUCERS - OWNERS
    epoch_base = tl.cast(epoch, tl.int64) * 4294967296
    ready = flags + (R + 2 * R * B) * SLOT
    free = ready + max(PACKERS, OWNERS) * Q * SLOT
    for peer in range(worker, R, WORKERS):
        if peer != rank and tl.load(totals + R + peer) > 0:
            dl.notify(flags + rank * SLOT, peer, epoch)
    if worker < PRODUCERS:
        producer_lane = worker // OWNERS
        GROUP: tl.constexpr = triton.cdiv(OWNERS, PACKERS)
        if GROUP == 1:
            ticket = 0
        else:
            tickets = tl.full((triton.next_power_of_2(GROUP),), 0, tl.int32)
            groups = tl.arange(0, triton.next_power_of_2(GROUP))
        for tile in range(MT):
            for item in range(ROUTES * GROUP):
                group = item // ROUTES
                entry = item % ROUTES
                candidate = worker % OWNERS + group * PACKERS
                owner = (
                    worker % OWNERS if GROUP == 1 else tl.minimum(candidate, OWNERS - 1)
                )
                peer, _, selected = _tile_route(routes, owner * ROUTES + entry, tile)
                base = tl.load(send + peer * E)
                rows = tl.load(totals + peer).to(tl.int32)
                q = tile * T
                if (GROUP == 1 or candidate < OWNERS) and q < rows and selected:
                    if GROUP > 1:
                        ticket = tl.sum(tl.where(groups == group, tickets, 0), 0)
                    slot = owner * Q + ticket % Q
                    free_token = tl.full((), 0, tl.int32)
                    if ticket >= Q:
                        free_token = dl.wait(
                            free + slot * SLOT,
                            1,
                            "sys",
                            "acquire",
                            waitValue=epoch_base + ticket - Q + 1,
                        )
                    writable_ring = dl.consume_token(ring, free_token)
                    stride = _packer_lanes(owner, PACKERS, OWNERS) * BM
                    for begin in range(
                        producer_lane * BM, tl.minimum(T, rows - q), stride
                    ):
                        qs = q + begin + tl.arange(0, BM)
                        valid = (qs < rows) & (qs < q + T)
                        tokens = tl.load(inverse + base + qs, valid, 0).to(tl.int64)
                        ring_rows = slot.to(tl.int64) * T + begin + tl.arange(0, BM)
                        for db in range(tl.cdiv(D, BD)):
                            cols = db * BD + tl.arange(0, BD)
                            mask = valid[:, None] & (cols[None, :] < D)
                            data = tl.load(
                                x + tokens[:, None] * D + cols[None, :], mask, 0
                            )
                            tl.store(
                                writable_ring + ring_rows[:, None] * D + cols[None, :],
                                data,
                                mask,
                            )
                    sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
                    ready_lane = owner if PACKERS < OWNERS else worker
                    dl.notify(
                        ready + (ready_lane * Q + ticket % Q) * SLOT,
                        rank,
                        epoch_base + ticket + 1,
                    )
                    if GROUP == 1:
                        ticket += 1
                    else:
                        tickets = tl.where(groups == group, ticket + 1, tickets)
        copy_self_tasks(
            x,
            inverse,
            send,
            prefix,
            final,
            output,
            receive_tasks,
            receive_task_counts,
            worker,
            rank,
            PACKERS,
            E,
            MT,
            T,
            D,
            BM,
            BD,
        )
    elif (worker >= PRODUCERS) & (worker < PRODUCERS + OWNERS):
        owner = worker - PRODUCERS
        ticket = 0
        active = 0
        route_ids = tl.arange(0, triton.next_power_of_2(ROUTES))
        used = tl.full((triton.next_power_of_2(ROUTES),), 0, tl.int32)
        for tile in range(MT):
            for entry in range(ROUTES):
                peer, queue, selected = _tile_route(
                    routes, owner * ROUTES + entry, tile
                )
                rows = tl.load(totals + peer).to(tl.int32)
                q = tile * T
                if selected and q < rows:
                    slot = owner * Q + ticket % Q
                    if tile < B:
                        flag = flags + peer * SLOT
                        expected = tl.cast(epoch, tl.int64)
                    else:
                        flag = flags + (R + R * B + peer * B + tile % B) * SLOT
                        expected = epoch_base + tile - B + 1
                    token = dl.wait(flag, 1, "sys", "acquire", waitValue=expected)
                    target = dl.consume_token(stage, token)
                    offset = slot.to(tl.int64) * T * D
                    for lane in range(_packer_lanes(owner, PACKERS, OWNERS)):
                        producer = owner + lane * OWNERS
                        token = dl.wait(
                            ready + (producer * Q + ticket % Q) * SLOT,
                            1,
                            "sys",
                            "acquire",
                            waitValue=epoch_base + ticket + 1,
                        )
                        offset = dl.consume_token(offset, token)
                    src = ring + offset
                    stage_slot = rank.to(tl.int64) * B + tile % B
                    sh.putmem_signal_nbi_lowlevel(
                        target + stage_slot * T * D,
                        src,
                        (tl.minimum(T, rows - q) * D * 2).to(tl.uint32),
                        (flags + (R + rank * B + tile % B) * SLOT).to(
                            tl.pointer_type(tl.uint64)
                        ),
                        (tl.cast(epoch, tl.uint64) * 4294967296 + tile + 1),
                        sh.ACLSHMEM_SIGNAL_SET,
                        peer,
                        qp_id=queue,
                        transport=sh.ACLSHMEM_TRANSPORT_UDMA,
                    )
                    ticket += 1
                    if WINDOW == 1:
                        sh.quiet_lowlevel(
                            peer, transport=sh.ACLSHMEM_TRANSPORT_UDMA, qp_id=queue
                        )
                        dl.notify(free + slot * SLOT, rank, epoch_base + ticket)
                    else:
                        if ROUTES > 1:
                            used = tl.where(route_ids == entry, 1, used)
                        active += 1
                        if active == WINDOW:
                            _drain_send_window(
                                routes,
                                used,
                                free,
                                owner,
                                rank,
                                epoch_base,
                                ticket,
                                WINDOW,
                                Q,
                                ROUTES,
                            )
                            used = tl.full(
                                (triton.next_power_of_2(ROUTES),), 0, tl.int32
                            )
                            active = 0
        if WINDOW > 1 and active > 0:
            _drain_send_window(
                routes, used, free, owner, rank, epoch_base, ticket, active, Q, ROUTES
            )
    else:
        consumer = worker - PRODUCERS - OWNERS
        if MT <= B:
            # No slot is overwritten: retain fragment parallelism, but visit
            # every remote source before advancing to the next task round.
            if R > 1:
                sources = tl.arange(0, RB)
                source_counts = tl.load(receive_task_counts + sources, sources < R, 0)
                count = tl.max(tl.where(sources != rank, source_counts, 0), 0)
                for task in range(consumer, count, RECEIVERS):
                    for peer_slot in range(R - 1):
                        # Different consumers begin at different remote sources.
                        source = ((peer_slot + consumer) % (R - 1) + rank + 1) % R
                        source_count = tl.load(receive_task_counts + source)
                        if task < source_count:
                            entry = receive_tasks + (source * (MT + E) + task) * 3
                            q = tl.load(entry).to(tl.int32)
                            rows = tl.load(entry + 1).to(tl.int32)
                            expert = tl.load(entry + 2).to(tl.int32)
                            token = dl.wait(
                                flags + (R + source * B + q // T) * SLOT,
                                1,
                                "sys",
                                "acquire",
                                waitValue=tl.cast(epoch, tl.int64) * 4294967296
                                + q // T
                                + 1,
                            )
                            acquired = dl.consume_token(stage, token)
                            copy_receive_task(
                                acquired,
                                output,
                                prefix,
                                final,
                                source,
                                q,
                                rows,
                                expert,
                                E,
                                B,
                                T,
                                D,
                                BM,
                                BD,
                            )
        elif R > 1:
            # Tile-major order guarantees progress under receive backpressure.
            # One worker owns every expert fragment of a tile and releases it once.
            for item in range(consumer, (R - 1) * MT, RECEIVERS):
                tile = item // (R - 1)
                source = (item % (R - 1) + rank + 1) % R
                count = tl.load(totals + R + source).to(tl.int32)
                if tile * T < count:
                    token = dl.wait(
                        flags + (R + source * B + tile % B) * SLOT,
                        1,
                        "sys",
                        "acquire",
                        waitValue=tl.cast(epoch, tl.int64) * 4294967296 + tile + 1,
                    )
                    acquired = dl.consume_token(stage, token)
                    begin = tl.load(receive_tile_offsets + source * (MT + 1) + tile)
                    end = tl.load(receive_tile_offsets + source * (MT + 1) + tile + 1)
                    for task in range(begin, end):
                        entry = receive_tasks + (source * (MT + E) + task) * 3
                        q = tl.load(entry).to(tl.int32)
                        rows = tl.load(entry + 1).to(tl.int32)
                        expert = tl.load(entry + 2).to(tl.int32)
                        copy_receive_task(
                            acquired,
                            output,
                            prefix,
                            final,
                            source,
                            q,
                            rows,
                            expert,
                            E,
                            B,
                            T,
                            D,
                            BM,
                            BD,
                        )
                    if (tile + B) * T < count:
                        # Complete reads before the sender overwrites this slot.
                        sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
                        dl.notify(
                            flags + (R + R * B + rank * B + tile % B) * SLOT,
                            source,
                            tl.cast(epoch, tl.int64) * 4294967296 + tile + 1,
                        )


def launch_dispatch(c, x, scatter, splits, incoming, output, rank, r, e):
    """Dispatch contiguous, no-drop inputs using one resident kernel.

    ``splits`` and ``incoming`` contain counts in peer-major/expert-major order.
    The workspace is reused on one ordered stream; output is expert-major, then
    source-major, with stable token order within each segment.
    """
    if not x.is_contiguous() or not scatter.is_contiguous():
        raise ValueError("single dispatch requires contiguous no-drop inputs")
    epoch = advance_epoch(c)
    d = x.shape[1]
    cores = c["cores"]
    kernel_dispatch_tile_pipeline[(cores,)](
        x,
        scatter,
        splits,
        incoming,
        c["send"],
        c["final"],
        c["prefix"],
        c["totals"],
        c["inverse"],
        c["ring"],
        c["stage"],
        output,
        c["flags"],
        c["routes"],
        c["receive_tasks"],
        c["receive_task_counts"],
        c["receive_tile_offsets"],
        rank,
        epoch,
        x.shape[0],
        scatter.shape[1],
        d,
        r,
        e,
        c["cap"],
        TILE,
        DEPTH,
        c["send_window"],
        c["stage_depth"],
        c["owners"],
        c["routes"].shape[1],
        c["ranks_per_node"],
        c["ranks_per_frame"],
        c["lanes"],
        c["qps"],
        c["chunks"],
        c["producers"],
        cores,
        triton.next_power_of_2(r),
        triton.next_power_of_2(e),
        LOCAL_ROWS,
        c["block_d"],
        disable_auto_inject_block_sync=True,
        multibuffer=False,
    )


def prepare_dispatch_routing(routing, num_local_experts, device):
    """Prepare common inputs for the kernel and golden from CPU [token, choice] global expert IDs.

    Scatter maps each choice to its stable packed position. Send counts are flat
    [destination, local expert] on CPU and device; receive counts are flat
    [source, local expert] on device. All ranks in the default group participate.
    """
    num_experts = dist.get_world_size() * num_local_experts
    choices = routing.flatten()
    splits_cpu = torch.bincount(choices, minlength=num_experts).to(torch.int32)
    if splits_cpu.numel() != num_experts:
        raise ValueError(
            "routing contains a global expert ID outside the dispatch group"
        )
    scatter = torch.empty(choices.numel(), dtype=torch.int64)
    scatter[choices.argsort(stable=True)] = torch.arange(choices.numel())
    splits = splits_cpu.to(device)
    incoming = torch.empty_like(splits)
    dist.all_to_all_single(incoming, splits)
    return scatter.reshape(routing.shape).to(device), splits_cpu, splits, incoming


def torch_golden_dispatch(
    splits_cpu,
    a2a_splits_cpu,
    mlp_input,
    scatter_index,
    ep_size,
    ep_group,
    num_local_experts,
):
    """Dispatch with Torch/HCCL and return rows in expert-major, then source-major order.

    Both split tensors are flat CPU counts in peer-major, then expert-major order.
    """
    repeated_input = (
        mlp_input.unsqueeze(1)
        .repeat(1, scatter_index.shape[1], 1)
        .view(-1, mlp_input.shape[-1])
    )
    dispatched_input = torch.empty_like(repeated_input)
    dispatched_input[scatter_index.flatten()] = repeated_input
    a2a_expert_input = torch.empty(
        (int(a2a_splits_cpu.sum()), dispatched_input.shape[-1]),
        device=dispatched_input.device,
        dtype=dispatched_input.dtype,
    )
    handle = dist.all_to_all_single(
        a2a_expert_input,
        dispatched_input,
        output_split_sizes=a2a_splits_cpu.reshape(ep_size, -1).sum(dim=-1).tolist(),
        input_split_sizes=splits_cpu.reshape(ep_size, -1).sum(dim=-1).tolist(),
        group=ep_group,
        async_op=True,
    )
    handle.wait()
    segments = torch.split(a2a_expert_input, a2a_splits_cpu.tolist())
    return torch.cat(
        [
            segments[source * num_local_experts + expert]
            for expert in range(num_local_experts)
            for source in range(ep_size)
        ]
    )


def assert_dispatch_matches_golden(expected, actual):
    """Check exact equality and propagate a mismatch to every rank before teardown."""
    passed = torch.ones(1, dtype=torch.int32, device=actual.device)
    detail = ""
    try:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    except AssertionError as error:
        passed.zero_()
        detail = f"\nRank {dist.get_rank()}: {error}"
    statuses = [torch.empty_like(passed) for _ in range(dist.get_world_size())]
    dist.all_gather(statuses, passed)
    failed = [
        rank for rank, status in enumerate(torch.cat(statuses).tolist()) if not status
    ]
    if failed:
        raise AssertionError(
            f"MoE dispatch differs from Torch/HCCL golden on ranks {failed}.{detail}"
        )
    if dist.get_rank() == 0:
        print(
            f"[PASS] MoE dispatch matches Torch/HCCL golden exactly on all {len(statuses)} ranks.",
            flush=True,
        )


def main():
    """Verify a small dispatch to local and neighboring experts against Torch/HCCL."""
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl")
    context = output = None
    initialized = False
    try:
        rank, r = dist.get_rank(), dist.get_world_size()
        n, k, d, e = 4096, 8, 4096, 32
        device = torch.device("npu", local_rank)
        branch = torch.arange(n * k)
        routing = (rank + branch % k) % r * e + (branch // k + branch % k) % e
        torch.manual_seed(2026 + rank)
        x = torch.randn(n, d, dtype=torch.bfloat16, device=device)
        depth = min(STAGE_DEPTH, triton.cdiv(n * k, TILE))
        cores = driver.active.utils.get_aivector_core_num()
        signal_bytes = (r + 2 * r * depth + 2 * cores * DEPTH) * SLOT.value * 8
        required = (
            r * (n * k + depth * TILE) * d * 2 + signal_bytes + 4 * SHMEM_PAGE_SIZE
        )
        heap_bytes = triton.cdiv(required, SHMEM_PAGE_SIZE) * SHMEM_PAGE_SIZE
        dist.barrier()
        init_dispatch_shmem(rank, r, heap_bytes)
        initialized = True
        scatter, splits_cpu, splits, incoming = prepare_dispatch_routing(
            routing.reshape(n, k), e, device
        )
        golden = torch_golden_dispatch(
            splits_cpu, incoming.cpu(), x, scatter, r, None, e
        )
        context = prepare_context(n, k, d, r, e, n * k, local_rank, device)
        output = ash.aclshmem_create_tensor(
            [r * n * k * d], dtype=torch.bfloat16, device_id=local_rank
        )
        output.fill_(float("nan"))
        torch.npu.synchronize()
        dist.barrier()
        launch_dispatch(context, x, scatter, splits, incoming, output, rank, r, e)
        assert_dispatch_matches_golden(golden, output[: golden.numel()].view_as(golden))
    finally:
        if initialized:
            torch.npu.synchronize()
            if output is not None:
                ash.aclshmem_free_tensor(output)
            if context is not None:
                free_context(context)
            ash.aclshmem_finialize()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
