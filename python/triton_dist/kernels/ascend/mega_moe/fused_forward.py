# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
'Single-launch Mega-MoE forward with optional UDMA MoonEP for Ascend.'

import triton
import triton.language as tl
import triton_dist.language as dl
import triton.extension.buffer.language as bl
from triton.language.extra.cann.extension import sub_vec_id
import triton.language.extra.cann.extension as al
from triton.language.extra.cann.extension import semantic as _cann_semantic
from triton.language.extra.cann.extension.core import builtin as _tl_builtin
from triton_dist.language.extra import libshmem_device

from .local_fence import local_fence as _local_fence

from .common import _sys_cnt_tick
from .forward_udma import (
    _dispatch_one_source_tile_udma,
    _pack_dispatch_rows,
    _return_dynamic_wave_udma,
    _wait_dynamic_wave_returns_udma,
)
from .moonep_planning import (
    _moonep_b2_home, _kernel_moonep_alloc_cumsum, _moonep_b3_destination,
)
from .fused_moonep import (
    _balanced_count_cube_destination,
    _single_moonep_b0, _single_moonep_scatter, _single_moonep_push,
    _single_moonep_source_prefix, _udma_quiet,
)

_ROUTE_BLOCK = tl.constexpr(256)
_SCATTER_BLOCK = tl.constexpr(128)
_REDUCE_BLOCK_N = tl.constexpr(4096)


@_tl_builtin
def _fixpipe_f322bf16(
        src, dst, dual_dst_mode=al.FixpipeDualDstMode.NO_DUAL,
        dma_mode=al.FixpipeDMAMode.NZ2ND, _semantic=None):
    '``al.fixpipe`` with the F322BF16 pre-quant mode.'
    return _cann_semantic.fixpipe(
        src, dst, dma_mode, dual_dst_mode,
        al.FixpipePreQuantMode.F322BF16, al.FixpipePreReluMode.NO_RELU,
        _semantic)

FWD_TS_SLOTS = 10
FWD_ACC_SLOTS = 8
FWD_RING_COLS = tl.constexpr(4)
FWD_RING_CUBE = tl.constexpr(0)
FWD_RING_VACT = tl.constexpr(1)
FWD_RING_SAVE = tl.constexpr(2)
FWD_RING_VACT_RAW = tl.constexpr(3)


@triton.jit
def _fwd_stamp_lane0(ts_row_ptr, slot: tl.constexpr, dummy):
    'Single-writer forward stamp: lane 0 only.'
    with al.scope(core_mode='vector', disable_auto_sync=True):
        if sub_vec_id() == 0:
            t = _sys_cnt_tick(dummy)
            tl.store(ts_row_ptr + slot + dummy, t)


def fwd_ring_slots(max_pipeline_groups, physical_experts_per_rank):
    'Per-program FC1 group-call ring capacity (host-side sizing).'
    bound = 2 * max_pipeline_groups * physical_experts_per_rank
    return max(64, 1 << (bound - 1).bit_length())


@triton.jit
def _mixed_forward_barrier(WORLD_SIZE: tl.constexpr):
    """Synchronize Cube and Vector lanes across pipeline stages."""
    al.sync_block_all('all', 15)
    if WORLD_SIZE > 1:
        with al.scope(core_mode='vector', disable_auto_sync=True):
            libshmem_device.barrier_all_vec()
    al.sync_block_all('all', 15)


@triton.jit
def _zero_pipeline_counters(pid, pipeline_signal_ptr,
                            NUM_PROGRAM_CORES: tl.constexpr,
                            NUM_COUNTERS: tl.constexpr):
    """Clear per-core wave and return pipeline counters."""
    block: tl.constexpr = min(256, triton.next_power_of_2(
        max(1, triton.cdiv(NUM_COUNTERS, NUM_PROGRAM_CORES))))
    offsets = tl.arange(0, block)
    for start in range(pid * block, NUM_COUNTERS, NUM_PROGRAM_CORES * block):
        counters = start + offsets
        safe_counters = tl.minimum(counters, NUM_COUNTERS - 1)
        tl.store(pipeline_signal_ptr + safe_counters * 16, 0,
                 mask=counters < NUM_COUNTERS)


@triton.jit
def _count_routes_by_core(pid, selected_experts_ptr, core_bucket_cursor_ptr,
                          num_routes, NUM_PROGRAM_CORES: tl.constexpr,
                          NUM_EXPERTS: tl.constexpr,
                          NUM_BINS_PAD: tl.constexpr,
                          BLOCK_SIZE: tl.constexpr):
    'Build one private histogram row per physical AICore.'
    routes_per_core = tl.cdiv(num_routes, NUM_PROGRAM_CORES)
    route_start = pid * routes_per_core
    route_end = tl.minimum(route_start + routes_per_core, num_routes)
    block_offsets = tl.arange(0, BLOCK_SIZE)
    bin_offsets = tl.arange(0, NUM_BINS_PAD)
    counts = tl.zeros((NUM_BINS_PAD, ), dtype=tl.int32)
    for block_start in range(route_start, route_end, BLOCK_SIZE):
        route_ids = block_start + block_offsets
        mask = route_ids < route_end
        safe_routes = tl.minimum(route_ids, num_routes - 1)
        experts = tl.load(selected_experts_ptr + safe_routes,
                          mask=mask,
                          other=-1)
        valid = mask & (experts >= 0) & (experts < NUM_EXPERTS)
        safe_experts = tl.where(valid, experts, 0)
        block_counts = tl.histogram(safe_experts, NUM_BINS_PAD)
        invalid_count = tl.sum((~valid).to(tl.int32), axis=0)
        block_counts = tl.where(bin_offsets == 0, block_counts - invalid_count,
                                block_counts)
        counts += block_counts
    tl.store(core_bucket_cursor_ptr + pid * NUM_BINS_PAD + bin_offsets, counts)


@triton.jit
def _fwd_wait_bounded(sig_ptr, want, site, slot_id, expert_id, pid, dbg_ptr):
    'Bounded replica-ready spin; record diagnostic state on timeout.'
    cur = tl.load(sig_ptr)
    spins = 0
    while (cur < want) & (spins < 1000000):
        cur = tl.load(sig_ptr)
        spins += 1
    ok = cur >= want
    if not ok:
        tl.store(dbg_ptr + pid * 8 + 0, site)
        tl.store(dbg_ptr + pid * 8 + 1, slot_id)
        tl.store(dbg_ptr + pid * 8 + 2, want)
        tl.store(dbg_ptr + pid * 8 + 3, cur)
        tl.store(dbg_ptr + pid * 8 + 4, expert_id)
        tl.store(dbg_ptr + pid * 8 + 5, spins)
    return ok


@triton.jit
def _publish_count_row(
    core_bucket_cursor_ptr,
    counts_mem_ptr,
    LOCAL_RANK,
    WORLD_SIZE: tl.constexpr,
    NUM_PROGRAM_CORES: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_BINS_PAD: tl.constexpr,
    num_routes=0,
    MOONEP: tl.constexpr = False,
    CURSOR_STRIDE: tl.constexpr = 0,
    COUNTS_GATE: tl.constexpr = 0,
):
    """Publish local route counts to peer ranks with arrival gating."""
    cursor_stride: tl.constexpr = CURSOR_STRIDE if CURSOR_STRIDE else NUM_BINS_PAD
    local_row_ptr = counts_mem_ptr + LOCAL_RANK * NUM_BINS_PAD
    bin_offsets = tl.arange(0, NUM_BINS_PAD)
    counts = tl.zeros((NUM_BINS_PAD,), dtype=tl.int32)
    for core_id in range(0, NUM_PROGRAM_CORES):
        counts += tl.load(
            core_bucket_cursor_ptr
            + core_id * cursor_stride
            + bin_offsets
        )
    counts = tl.where(bin_offsets < NUM_EXPERTS, counts, 0)
    if MOONEP:
        counts = tl.where(bin_offsets == NUM_EXPERTS, num_routes, counts)
    tl.store(local_row_ptr + bin_offsets, counts)

    _local_fence()
    for peer_rank in range(0, WORLD_SIZE):
        if peer_rank != LOCAL_RANK:
            remote = dl.symm_at(counts_mem_ptr, peer_rank)
            bins = tl.arange(0, NUM_BINS_PAD)
            values = tl.load(local_row_ptr + bins)
            tl.store(remote + LOCAL_RANK * NUM_BINS_PAD + bins, values)
    _local_fence()
    if COUNTS_GATE > 0 and WORLD_SIZE > 1:
        gate_bins = tl.arange(0, NUM_BINS_PAD)
        spins = 0
        ready = 0
        while (ready == 0) & (spins < COUNTS_GATE):
            acc = tl.zeros((NUM_BINS_PAD,), dtype=tl.int32)
            for peer_rank in range(0, WORLD_SIZE):
                if peer_rank != LOCAL_RANK:
                    acc += tl.load(
                        counts_mem_ptr +
                        peer_rank * NUM_BINS_PAD + gate_bins)
            ready = tl.sum(
                tl.where(gate_bins < NUM_EXPERTS, acc, 0), axis=0)
            spins += 1


@triton.jit
def _build_destination_metadata(
        dst_rank, counts_mem_ptr, send_bucket_starts_ptr,
        send_bucket_dst_starts_ptr, recv_counts_re_ptr, recv_per_expert_ptr,
        recv_expert_offs_ptr, stats_ptr, wave_expert_offsets_ptr, LOCAL_RANK,
        WORLD_SIZE: tl.constexpr, EXPERTS_PER_RANK: tl.constexpr,
        NUM_BINS_PAD: tl.constexpr, BLOCK_M: tl.constexpr):
    """Build per-destination dispatch and receive metadata."""
    local_row_ptr = counts_mem_ptr + LOCAL_RANK * NUM_BINS_PAD
    first_bucket = dst_rank * EXPERTS_PER_RANK
    bins = tl.arange(0, NUM_BINS_PAD)
    send_running = tl.sum(tl.load(local_row_ptr + bins,
                                  mask=bins < first_bucket, other=0), 0)
    block_e: tl.constexpr = min(32, triton.next_power_of_2(EXPERTS_PER_RANK))
    sources = tl.arange(0, triton.next_power_of_2(WORLD_SIZE))
    safe_sources = tl.minimum(sources, WORLD_SIZE - 1)
    expert_offsets = tl.arange(0, block_e)
    expert_base = 0
    block_base = 0
    wave_table = wave_expert_offsets_ptr + dst_rank * (EXPERTS_PER_RANK + 1) * 2
    for e0 in range(0, EXPERTS_PER_RANK, block_e):
        experts = e0 + expert_offsets
        valid = experts < EXPERTS_PER_RANK
        safe_experts = tl.minimum(experts, EXPERTS_PER_RANK - 1)
        buckets = first_bucket + safe_experts
        counts = tl.load(
            counts_mem_ptr + safe_sources[:, None] * NUM_BINS_PAD + buckets[None, :],
            mask=(sources[:, None] < WORLD_SIZE) & valid[None, :], other=0)
        totals = tl.sum(counts, 0)
        source_prefix = tl.zeros((block_e,), dtype=tl.int32)
        for source_rank in range(0, WORLD_SIZE):
            if source_rank < LOCAL_RANK:
                source_prefix += tl.load(
                    counts_mem_ptr + source_rank * NUM_BINS_PAD + buckets,
                    mask=valid, other=0)
        local_counts = tl.load(local_row_ptr + buckets, mask=valid, other=0)
        send_starts = send_running + tl.cumsum(local_counts, 0) - local_counts
        expert_starts = expert_base + tl.cumsum(totals, 0) - totals
        tiles = tl.cdiv(totals, BLOCK_M)
        block_starts = block_base + tl.cumsum(tiles, 0) - tiles
        tl.store(send_bucket_starts_ptr + buckets, send_starts, mask=valid)
        tl.store(send_bucket_dst_starts_ptr + buckets,
                 expert_starts + source_prefix, mask=valid)
        if EXPERTS_PER_RANK > 1:
            tl.store(wave_table + safe_experts * 2, block_starts, mask=valid)
            tl.store(wave_table + safe_experts * 2 + 1, expert_starts, mask=valid)
        if dst_rank == LOCAL_RANK:
            tl.store(recv_counts_re_ptr + safe_sources[:, None] * EXPERTS_PER_RANK
                     + safe_experts[None, :], counts,
                     mask=(sources[:, None] < WORLD_SIZE) & valid[None, :])
            tl.store(recv_per_expert_ptr + safe_experts, totals, mask=valid)
            if EXPERTS_PER_RANK > 1:
                tl.store(recv_expert_offs_ptr + safe_experts, expert_starts, mask=valid)
        send_running += tl.sum(local_counts, 0)
        expert_base += tl.sum(totals, 0)
        block_base += tl.sum(tiles, 0)
    tl.store(wave_table + EXPERTS_PER_RANK * 2, block_base)
    tl.store(wave_table + EXPERTS_PER_RANK * 2 + 1, expert_base)
    if dst_rank == LOCAL_RANK:
        tl.store(recv_expert_offs_ptr + EXPERTS_PER_RANK, expert_base)
        tl.store(stats_ptr, expert_base)
    tl.store(stats_ptr + 2 + dst_rank, expert_base)


@triton.jit
def _convert_counts_to_stable_cursors(
    pid,
    core_bucket_cursor_ptr,
    send_bucket_starts_ptr,
    NUM_PROGRAM_CORES: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_BINS_PAD: tl.constexpr,
    MOONEP: tl.constexpr = False,
):
    """Convert route counts into stable per-core scatter cursors."""
    block_e: tl.constexpr = min(32, triton.next_power_of_2(
        triton.cdiv(NUM_EXPERTS, NUM_PROGRAM_CORES)))
    cores = tl.arange(0, triton.next_power_of_2(NUM_PROGRAM_CORES))
    safe_cores = tl.minimum(cores, NUM_PROGRAM_CORES - 1)
    expert_offsets = tl.arange(0, block_e)
    for e0 in range(pid * block_e, NUM_EXPERTS, NUM_PROGRAM_CORES * block_e):
        experts = e0 + expert_offsets
        safe_experts = tl.minimum(experts, NUM_EXPERTS - 1)
        valid = (cores[:, None] < NUM_PROGRAM_CORES) & (experts[None, :] < NUM_EXPERTS)
        pointers = (core_bucket_cursor_ptr + safe_cores[:, None] * NUM_BINS_PAD
                    + safe_experts[None, :])
        counts = tl.load(pointers, mask=valid, other=0)
        starts = tl.zeros((block_e,), tl.int32)
        if not MOONEP:
            starts = tl.load(send_bucket_starts_ptr + safe_experts,
                             mask=experts < NUM_EXPERTS, other=0)
        cursors = starts[None, :] + tl.cumsum(counts, 0) - counts
        tl.store(pointers, cursors, mask=valid)


@triton.jit
def _build_pull_destination_starts(
    source_rank,
    counts_mem_ptr,
    pull_tile_dst_start_ptr,
    LOCAL_RANK,
    WORLD_SIZE: tl.constexpr,
    EXPERTS_PER_RANK: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_BINS_PAD: tl.constexpr,
):
    """Build destination offsets for returned token rows."""
    first_bucket = LOCAL_RANK * EXPERTS_PER_RANK
    bins = tl.arange(0, NUM_BINS_PAD)
    row = counts_mem_ptr + source_rank * NUM_BINS_PAD
    prefix = tl.sum(tl.load(row + bins, mask=bins < first_bucket, other=0), 0)
    experts = tl.arange(0, triton.next_power_of_2(EXPERTS_PER_RANK))
    safe_experts = tl.minimum(experts, EXPERTS_PER_RANK - 1)
    counts = tl.load(row + first_bucket + safe_experts,
                     mask=experts < EXPERTS_PER_RANK, other=0)
    starts = prefix + tl.cumsum(counts, 0) - counts
    tl.store(pull_tile_dst_start_ptr + safe_experts * WORLD_SIZE + source_rank,
             starts, mask=experts < EXPERTS_PER_RANK)


@triton.jit
def _scatter_routes_by_ordinal(
        pid, selected_experts_ptr, core_bucket_cursor_ptr,
        send_token_indices_ptr, send_route_indices_ptr, route_to_send_ptr,
        num_routes, NUM_PROGRAM_CORES: tl.constexpr, NUM_EXPERTS: tl.constexpr,
        NUM_BINS_PAD: tl.constexpr, TOPK: tl.constexpr):
    """Scatter routes in stable ordinal order."""
    block: tl.constexpr = 32
    lane_bins: tl.constexpr = NUM_BINS_PAD // 2
    first_bin = sub_vec_id() * lane_bins
    bins = tl.arange(0, lane_bins)
    cursors = tl.load(core_bucket_cursor_ptr + pid * NUM_BINS_PAD + first_bin + bins)
    per_core = tl.cdiv(num_routes, NUM_PROGRAM_CORES)
    begin = pid * per_core
    end = tl.minimum(begin + per_core, num_routes)
    offsets = tl.arange(0, block)
    earlier = offsets[None, :] < offsets[:, None]
    for start in range(begin, end, block):
        routes = start + offsets
        safe_routes = tl.minimum(routes, num_routes - 1)
        experts = tl.load(selected_experts_ptr + safe_routes,
                          mask=routes < end, other=-1)
        valid = ((routes < end) & (experts >= first_bin)
                 & (experts < tl.minimum(first_bin + lane_bins, NUM_EXPERTS)))
        local_experts = tl.where(valid, experts - first_bin, 0).to(tl.int32)
        matches = (experts[:, None] == experts[None, :]) & earlier & valid[None, :]
        ordinal = tl.sum(matches.to(tl.int32), 1)
        rows = tl.gather(cursors, local_experts, 0) + ordinal
        safe_rows = tl.where(valid, rows, 0)
        tl.store(send_token_indices_ptr + safe_rows, routes // TOPK, mask=valid)
        tl.store(send_route_indices_ptr + safe_rows, routes, mask=valid)
        tl.store(route_to_send_ptr + safe_routes, rows, mask=valid)
        counts = tl.histogram(local_experts, lane_bins)
        invalid = tl.sum((~valid).to(tl.int32), 0)
        counts = tl.where(bins == 0, counts - invalid, counts)
        cursors += counts
    tl.store(core_bucket_cursor_ptr + pid * NUM_BINS_PAD + first_bin + bins, cursors)


@triton.jit
def _scatter_stable_routes(pid, selected_experts_ptr, core_bucket_cursor_ptr,
                           send_token_indices_ptr, send_route_indices_ptr,
                           route_to_send_ptr, num_routes,
                           NUM_PROGRAM_CORES: tl.constexpr,
                           NUM_EXPERTS: tl.constexpr,
                           NUM_BINS_PAD: tl.constexpr, TOPK: tl.constexpr,
                           BLOCK_SIZE: tl.constexpr):
    """Stable expert-major scatter; each lane owns disjoint expert bins."""
    if NUM_EXPERTS > 32:
        _scatter_routes_by_ordinal(
            pid, selected_experts_ptr, core_bucket_cursor_ptr,
            send_token_indices_ptr, send_route_indices_ptr, route_to_send_ptr,
            num_routes, NUM_PROGRAM_CORES, NUM_EXPERTS, NUM_BINS_PAD, TOPK)
    else:
        routes_per_core = tl.cdiv(num_routes, NUM_PROGRAM_CORES)
        route_start = pid * routes_per_core
        route_end = tl.minimum(route_start + routes_per_core, num_routes)
        route_offsets = tl.arange(0, BLOCK_SIZE)
        bin_block: tl.constexpr = min(32, NUM_BINS_PAD)
        bin_sweep = ((NUM_EXPERTS + bin_block - 1) // bin_block) * bin_block
        lane = sub_vec_id()
        for bin_start in range(lane * bin_block, bin_sweep, 2 * bin_block):
            bin_offsets = bin_start + tl.arange(0, bin_block)
            cursors = tl.load(core_bucket_cursor_ptr + pid * NUM_BINS_PAD + bin_offsets)
            for block_start in range(route_start, route_end, BLOCK_SIZE):
                route_ids = block_start + route_offsets
                safe_routes = tl.minimum(route_ids, num_routes - 1)
                route_mask = route_ids < route_end
                experts = tl.load(selected_experts_ptr + safe_routes,
                                  mask=route_mask, other=-1)
                valid = route_mask & (experts >= 0) & (experts < NUM_EXPERTS)
                if NUM_BINS_PAD > bin_block:
                    valid &= (experts >= bin_start) & (experts < bin_start + bin_block)
                matches = (experts[None, :] == bin_offsets[:, None]) & valid[None, :]
                matches_i32 = matches.to(tl.int32)
                within_block = tl.cumsum(matches_i32, axis=1) - matches_i32
                send_rows = tl.sum((cursors[:, None] + within_block) * matches_i32,
                                   axis=0)
                tl.store(send_token_indices_ptr + send_rows, route_ids // TOPK, mask=valid)
                tl.store(send_route_indices_ptr + send_rows, route_ids, mask=valid)
                tl.store(route_to_send_ptr + safe_routes, send_rows, mask=valid)
                cursors += tl.sum(matches_i32, axis=1)
            tl.store(core_bucket_cursor_ptr + pid * NUM_BINS_PAD + bin_offsets, cursors)


@triton.jit
def _build_recv_segment_starts(
        pid, recv_counts_re_ptr, recv_seg_starts_ptr, NUM_CORES: tl.constexpr,
        EXPERTS_PER_RANK: tl.constexpr, WORLD_SIZE: tl.constexpr,
        BLOCK_W: tl.constexpr):
    'Per-expert source segment starts, layout [EPR, W + 1] with sentinel.'
    lanes = tl.arange(0, BLOCK_W)
    safe_lanes = tl.minimum(lanes, WORLD_SIZE - 1)
    for expert in range(pid, EXPERTS_PER_RANK, NUM_CORES):
        counts = tl.load(
            recv_counts_re_ptr + safe_lanes * EXPERTS_PER_RANK + expert,
            mask=lanes < WORLD_SIZE,
            other=0,
        )
        tl.store(
            recv_seg_starts_ptr + expert * (WORLD_SIZE + 1) + safe_lanes,
            tl.cumsum(counts, 0) - counts,
            mask=lanes < WORLD_SIZE,
        )
        tl.store(
            recv_seg_starts_ptr + expert * (WORLD_SIZE + 1) + WORLD_SIZE,
            tl.sum(counts, 0),
        )


@triton.jit
def _wait_dispatch_row_range(
        signal_mem_ptr, recv_seg_starts_ptr, expert_id, row_start, row_end,
        signal_epoch, WORLD_SIZE: tl.constexpr, EXPERTS_PER_RANK: tl.constexpr,
        MAX_SOURCE_TILES: tl.constexpr, DISPATCH_BLOCK_M: tl.constexpr,
        SEARCH_STEPS: tl.constexpr):
    'Wait for every source tile overlapping [row_start, row_end) of an expert.'
    seg_row = recv_seg_starts_ptr + expert_id * (WORLD_SIZE + 1)
    lo_a = 0
    hi_a = WORLD_SIZE
    lo_b = 0
    hi_b = WORLD_SIZE
    for _ in range(SEARCH_STEPS):
        active_a = lo_a < hi_a
        mid_a = tl.where(active_a, (lo_a + hi_a) // 2, 0)
        safe_a = tl.minimum(mid_a, WORLD_SIZE - 1)
        seg_end = tl.load(seg_row + safe_a + 1)
        take_a = active_a & (seg_end <= row_start)
        lo_a = tl.where(take_a, mid_a + 1, lo_a)
        hi_a = tl.where(take_a, hi_a, tl.where(active_a, mid_a, hi_a))
        active_b = lo_b < hi_b
        mid_b = tl.where(active_b, (lo_b + hi_b) // 2, 0)
        safe_b = tl.minimum(mid_b, WORLD_SIZE - 1)
        seg_begin = tl.load(seg_row + safe_b)
        take_b = active_b & (seg_begin < row_end)
        lo_b = tl.where(take_b, mid_b + 1, lo_b)
        hi_b = tl.where(take_b, hi_b, tl.where(active_b, mid_b, hi_b))
    first_source = lo_a
    last_source = lo_b
    ready_token = 0
    for source_id in range(first_source, last_source):
        source_start = tl.load(seg_row + source_id)
        source_end = tl.load(seg_row + source_id + 1)
        overlap_start = tl.maximum(row_start, source_start)
        overlap_end = tl.minimum(row_end, source_end)
        if overlap_start < overlap_end:
            first_tile = (overlap_start - source_start) // DISPATCH_BLOCK_M
            last_tile = (overlap_end - source_start - 1) // DISPATCH_BLOCK_M
            signal_slot = ((source_id * EXPERTS_PER_RANK + expert_id)
                           * MAX_SOURCE_TILES + first_tile)
            ready_token += dl.wait(
                signal_mem_ptr + signal_slot * 32, (last_tile - first_tile + 1) * 2,
                'gpu', 'acquire', waitValue=signal_epoch)
    return ready_token


@triton.jit
def _wait_fc1_vector_ack(SLOT: tl.constexpr):
    """Wait until the Vector side releases an FC1 tile buffer."""
    al.sync_block_wait('vector', 'cube', 10 + SLOT,
                       al.PIPE.PIPE_MTE3, al.PIPE.PIPE_FIX)


@triton.jit
def _advance_fc1_tile(row_part, n_tile, row_parts, row_step, n_step):
    """Advance an FC1 tile coordinate within the expert row range."""
    row = row_part + row_step
    carry = row >= row_parts
    return tl.where(carry, row - row_parts, row), n_tile + n_step + carry.to(tl.int32)


@triton.jit
def _partition_pipeline_fc1_activation_group_ub(
        pid, input_ptr, signal_mem_ptr, weight_ptr, routing_weight_ptr, output_ptr,
        fc1_output_ptr, fc1_scale_ptr, wave_expert_offset, recv_seg_starts_ptr, signal_epoch, situ_beta, situ_linear_beta, clamp_limit,
        stride_input_m, stride_input_k, stride_weight_e, stride_weight_n, stride_weight_k: tl.constexpr,
        WORLD_SIZE: tl.constexpr, EXPERTS_PER_RANK: tl.constexpr, MAX_SOURCE_TILES: tl.constexpr,
        FFN: tl.constexpr, K: tl.constexpr, DISPATCH_BLOCK_M: tl.constexpr, BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_WINDOWS: tl.constexpr,
        FC1_CORES: tl.constexpr, ACTIVATION: tl.constexpr, HAS_LINEAR_BETA: tl.constexpr,
        FULL_GROUP: tl.constexpr, SAVE_FC1: tl.constexpr, wave_expert, wave_row_start, wave_rows,
        replica_ready_ptr, WEIGHT_EXPERT_BASE: tl.constexpr,
        WAIT_REPLICA: tl.constexpr, FC1_FP8: tl.constexpr,
        FC1_SAVE_FP16: tl.constexpr, SEARCH_STEPS: tl.constexpr,
        ring_base=None, ring_slot=0,
        TIMING: tl.constexpr = False, RING_SLOTS: tl.constexpr = 0,
        DYNAMIC_ACTIVATION_STORE: tl.constexpr = True,
        wait_dbg_ptr=None, WAIT_DEBUG: tl.constexpr = 0):
    'Pipeline FC1 gate/up tiles through UB directly into activation output.'
    pair_block_m: tl.constexpr = BLOCK_M
    pair_block_n: tl.constexpr = BLOCK_N // 2
    vector_block_m: tl.constexpr = pair_block_m // 2
    activation_block_m: tl.constexpr = 32 if vector_block_m >= 32 else vector_block_m
    num_n_tiles: tl.constexpr = (FFN + pair_block_n - 1) // pair_block_n
    gate_buffer_0 = bl.alloc(tl.bfloat16, [vector_block_m, pair_block_n],
                             al.ascend_address_space.UB)
    up_buffer_0 = bl.alloc(tl.bfloat16, [vector_block_m, pair_block_n],
                           al.ascend_address_space.UB)
    gate_buffer_1 = bl.alloc(tl.bfloat16, [vector_block_m, pair_block_n],
                             al.ascend_address_space.UB)
    up_buffer_1 = bl.alloc(tl.bfloat16, [vector_block_m, pair_block_n],
                           al.ascend_address_space.UB)
    group_ready_token = 0
    if TIMING:
        dummy_ts = tl.arange(0, 1)
        cube_wall = tl.zeros((1,), dtype=tl.int64)
        _ub_ack_1 = tl.zeros((1,), dtype=tl.int64)
        _ub_ack_2 = tl.zeros((1,), dtype=tl.int64)
    cube_expert_id = wave_expert
    cube_expert_off = wave_expert_offset
    cube_group_start = wave_row_start
    cube_group_size = wave_rows
    if FULL_GROUP:
        cube_group_row_parts = GROUP_WINDOWS
        core_power_two: tl.constexpr = FC1_CORES & -FC1_CORES
        first_sweep_steps = max(1, GROUP_WINDOWS // core_power_two)
    else:
        cube_group_row_parts = tl.cdiv(wave_rows, pair_block_m)
        row_power_two = cube_group_row_parts & -cube_group_row_parts
        shared_factor = tl.minimum(row_power_two, FC1_CORES & -FC1_CORES)
        first_sweep_steps = cube_group_row_parts // shared_factor
    input_group_offset = (cube_expert_off.to(tl.int64)
                          + cube_group_start.to(tl.int64)) * stride_input_m
    cube_lane_tiles = tl.cdiv(
        cube_group_row_parts * num_n_tiles - pid, FC1_CORES)
    vector_expert_off = cube_expert_off
    vector_group_start = cube_group_start
    vector_group_size = cube_group_size
    vector_group_row_parts = cube_group_row_parts
    vector_lane_tiles = cube_lane_tiles
    with al.scope(core_mode='vector', disable_auto_sync=True):
        if vector_lane_tiles > 0:
            al.sync_block_set('vector', 'cube', 7, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_FIX)
    pipeline_tiles = cube_lane_tiles
    row_step = FC1_CORES % cube_group_row_parts
    n_step = FC1_CORES // cube_group_row_parts
    cube_row_part = pid % cube_group_row_parts
    cube_n_tile = pid // cube_group_row_parts
    vector_row_part = cube_row_part
    vector_n_tile = cube_n_tile
    for pipeline_step in range(0, pipeline_tiles + 1):
        with al.scope(core_mode='cube', disable_auto_sync=True):
            row_part = cube_row_part
            n_tile = cube_n_tile
            if pipeline_step < cube_lane_tiles:
                local_row_start = row_part * pair_block_m
                row_count = pair_block_m if FULL_GROUP else tl.minimum(
                    pair_block_m, cube_group_size - local_row_start)
                full_row_tile = FULL_GROUP or (row_count == pair_block_m)
                if pipeline_step < first_sweep_steps:
                    group_ready_token += _wait_dispatch_row_range(
                        signal_mem_ptr, recv_seg_starts_ptr, cube_expert_id,
                        cube_group_start + local_row_start,
                        cube_group_start + local_row_start + row_count,
                        signal_epoch, WORLD_SIZE, EXPERTS_PER_RANK,
                        MAX_SOURCE_TILES, DISPATCH_BLOCK_M, SEARCH_STEPS)
                ready_input_ptr = dl.consume_token(
                    input_ptr, group_ready_token) + input_group_offset
                offs_m = tl.arange(0, pair_block_m)
                offs_n = tl.arange(0, pair_block_n)
                offs_k = tl.arange(0, BLOCK_K)
                rows = local_row_start + offs_m
                gate_cols = n_tile * pair_block_n + offs_n
                up_cols = FFN + gate_cols
                mask_m = offs_m < row_count
                mask_n = gate_cols < FFN
                if WAIT_REPLICA:
                    replica = cube_expert_id - WEIGHT_EXPERT_BASE
                    if WAIT_DEBUG and not _fwd_wait_bounded(
                            replica_ready_ptr + replica * 16,
                            signal_epoch, 1, replica, cube_expert_id,
                            pid, wait_dbg_ptr):
                        ready = 0
                    else:
                        ready = dl.wait(
                            replica_ready_ptr + replica * 16, 1,
                            'gpu', 'acquire', waitValue=signal_epoch)
                    weight_base = dl.consume_token(weight_ptr, ready)
                    weight_base += replica.to(tl.int64) * stride_weight_e
                else:
                    weight_base = weight_ptr + cube_expert_id.to(
                        tl.int64) * stride_weight_e
                gate_acc = tl.zeros((pair_block_m, pair_block_n),
                                    dtype=tl.float32)
                up_acc = tl.zeros((pair_block_m, pair_block_n),
                                  dtype=tl.float32)
                for k_start in range(0, K, BLOCK_K):
                    red = k_start + offs_k
                    if K % BLOCK_K == 0:
                        if full_row_tile & (FFN % pair_block_n == 0):
                            a = tl.load(ready_input_ptr +
                                        rows[:, None] * stride_input_m +
                                        red[None, :] * stride_input_k)
                            if stride_weight_k == 1:
                                gate_weight = tl.load(
                                    weight_base +
                                    gate_cols[:, None] * stride_weight_n +
                                    red[None, :] * stride_weight_k)
                            else:
                                gate_weight = tl.load(
                                    weight_base +
                                    gate_cols[None, :] * stride_weight_n +
                                    red[:, None] * stride_weight_k)
                            if stride_weight_k == 1:
                                up_weight = tl.load(
                                    weight_base +
                                    up_cols[:, None] * stride_weight_n +
                                    red[None, :] * stride_weight_k)
                            else:
                                up_weight = tl.load(
                                    weight_base +
                                    up_cols[None, :] * stride_weight_n +
                                    red[:, None] * stride_weight_k)
                        else:
                            a = tl.load(ready_input_ptr +
                                        rows[:, None] * stride_input_m +
                                        red[None, :] * stride_input_k,
                                        mask=mask_m[:, None],
                                        other=0.0)
                            if stride_weight_k == 1:
                                gate_weight = tl.load(
                                    weight_base +
                                    gate_cols[:, None] * stride_weight_n +
                                    red[None, :] * stride_weight_k,
                                    mask=mask_n[:, None],
                                    other=0.0)
                            else:
                                gate_weight = tl.load(
                                    weight_base +
                                    gate_cols[None, :] * stride_weight_n +
                                    red[:, None] * stride_weight_k,
                                    mask=mask_n[None, :],
                                    other=0.0)
                            if stride_weight_k == 1:
                                up_weight = tl.load(
                                    weight_base +
                                    up_cols[:, None] * stride_weight_n +
                                    red[None, :] * stride_weight_k,
                                    mask=mask_n[:, None],
                                    other=0.0)
                            else:
                                up_weight = tl.load(
                                    weight_base +
                                    up_cols[None, :] * stride_weight_n +
                                    red[:, None] * stride_weight_k,
                                    mask=mask_n[None, :],
                                    other=0.0)
                    else:
                        mask_k = red < K
                        a = tl.load(ready_input_ptr +
                                    rows[:, None] * stride_input_m +
                                    red[None, :] * stride_input_k,
                                    mask=mask_m[:, None] & mask_k[None, :],
                                    other=0.0)
                        if stride_weight_k == 1:
                            gate_weight = tl.load(
                                weight_base +
                                gate_cols[:, None] * stride_weight_n +
                                red[None, :] * stride_weight_k,
                                mask=mask_k[None, :] & mask_n[:, None],
                                other=0.0)
                        else:
                            gate_weight = tl.load(
                                weight_base +
                                gate_cols[None, :] * stride_weight_n +
                                red[:, None] * stride_weight_k,
                                mask=mask_k[:, None] & mask_n[None, :],
                                other=0.0)
                        if stride_weight_k == 1:
                            up_weight = tl.load(
                                weight_base +
                                up_cols[:, None] * stride_weight_n +
                                red[None, :] * stride_weight_k,
                                mask=mask_k[None, :] & mask_n[:, None],
                                other=0.0)
                        else:
                            up_weight = tl.load(
                                weight_base +
                                up_cols[None, :] * stride_weight_n +
                                red[:, None] * stride_weight_k,
                                mask=mask_k[:, None] & mask_n[None, :],
                                other=0.0)
                    if stride_weight_k == 1:
                        gate_weight = tl.trans(gate_weight)
                        up_weight = tl.trans(up_weight)
                    gate_acc += tl.dot(a, gate_weight)
                    up_acc += tl.dot(a, up_weight)
                if pipeline_step == 0:
                    al.sync_block_wait('vector', 'cube', 7, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_FIX)
                if pipeline_step >= 2:
                    if pipeline_step % 2 == 0:
                        _wait_fc1_vector_ack(0)
                    else:
                        _wait_fc1_vector_ack(1)
                if pipeline_step % 2 == 0:
                    _fixpipe_f322bf16(gate_acc, gate_buffer_0, dual_dst_mode=al.FixpipeDualDstMode.ROW_SPLIT)
                    _fixpipe_f322bf16(up_acc, up_buffer_0, dual_dst_mode=al.FixpipeDualDstMode.ROW_SPLIT)
                    al.sync_block_set('cube', 'vector', 8, al.PIPE.PIPE_FIX,
                                      al.PIPE.PIPE_V)
                else:
                    _fixpipe_f322bf16(gate_acc, gate_buffer_1, dual_dst_mode=al.FixpipeDualDstMode.ROW_SPLIT)
                    _fixpipe_f322bf16(up_acc, up_buffer_1, dual_dst_mode=al.FixpipeDualDstMode.ROW_SPLIT)
                    al.sync_block_set('cube', 'vector', 9, al.PIPE.PIPE_FIX,
                                      al.PIPE.PIPE_V)
            if pipeline_step == pipeline_tiles:
                if cube_lane_tiles > 0:
                    if (cube_lane_tiles - 1) % 2 == 0:
                        _wait_fc1_vector_ack(0)
                    else:
                        _wait_fc1_vector_ack(1)
                    if cube_lane_tiles > 1:
                        if (cube_lane_tiles - 2) % 2 == 0:
                            _wait_fc1_vector_ack(0)
                        else:
                            _wait_fc1_vector_ack(1)
        with al.scope(core_mode='vector', disable_auto_sync=True):
            previous_step = pipeline_step - 1
            row_part = vector_row_part
            n_tile = vector_n_tile
            previous_valid = (pipeline_step >= 1) & (
                previous_step < vector_lane_tiles)
            if previous_valid:
                local_row_start = row_part * pair_block_m
                row_count = pair_block_m if FULL_GROUP else tl.minimum(
                    pair_block_m, vector_group_size - local_row_start)
                full_row_tile = FULL_GROUP or (row_count == pair_block_m)
                output_group_row = vector_expert_off.to(
                    tl.int64) + vector_group_start.to(tl.int64)
                output_group_ptr = output_ptr + output_group_row * FFN
                routing_group_ptr = routing_weight_ptr + output_group_row
                col_start = n_tile * pair_block_n
                vector_row_base = (sub_vec_id() * vector_block_m)
                if previous_step % 2 == 0:
                    al.sync_block_wait('cube', 'vector', 8, al.PIPE.PIPE_FIX,
                                       al.PIPE.PIPE_V)
                else:
                    al.sync_block_wait('cube', 'vector', 9, al.PIPE.PIPE_FIX,
                                       al.PIPE.PIPE_V)
                if TIMING:
                    if sub_vec_id() == 0:
                        if _ub_ack_2 > 0:
                            cube_wall += _sys_cnt_tick(dummy_ts) - _ub_ack_2
                        _ub_ack_2 = _ub_ack_1
                    _v0 = _sys_cnt_tick(dummy_ts)
                    save_ticks = tl.zeros((1,), dtype=tl.int64)
                activation_rows = vector_block_m
                for row_chunk in range(0, activation_rows, activation_block_m):
                    gate_view_0 = gate_buffer_0.subview([row_chunk, 0],
                                                        [activation_block_m, pair_block_n],
                                                        [1, 1])
                    up_view_0 = up_buffer_0.subview([row_chunk, 0],
                                                    [activation_block_m, pair_block_n], [1, 1])
                    gate_view_1 = gate_buffer_1.subview([row_chunk, 0],
                                                        [activation_block_m, pair_block_n],
                                                        [1, 1])
                    up_view_1 = up_buffer_1.subview([row_chunk, 0],
                                                    [activation_block_m, pair_block_n], [1, 1])
                    if previous_step % 2 == 0:
                        gate_raw = bl.to_tensor(gate_view_0,
                                                writable=False)
                        up_raw = bl.to_tensor(up_view_0,
                                              writable=False)
                    else:
                        gate_raw = bl.to_tensor(gate_view_1,
                                                writable=False)
                        up_raw = bl.to_tensor(up_view_1,
                                              writable=False)
                    gate = gate_raw.to(tl.float32)
                    up = up_raw.to(tl.float32)
                    if ACTIVATION == 0:
                        activated = gate * tl.sigmoid(gate) * up
                    elif ACTIVATION == 2:
                        gate = tl.where(gate > clamp_limit, clamp_limit, gate)
                        up = tl.where(up < -clamp_limit, -clamp_limit, up)
                        up = tl.where(up > clamp_limit, clamp_limit, up)
                        activated = gate * tl.sigmoid(gate) * up
                    else:
                        situ_a = situ_beta * tl.math.tanh(
                            gate / situ_beta) * tl.sigmoid(gate)
                        if HAS_LINEAR_BETA:
                            up = situ_linear_beta * tl.math.tanh(
                                up / situ_linear_beta)
                        activated = situ_a * up
                    local_rows = vector_row_base + row_chunk + tl.arange(0, activation_block_m)
                    cols = col_start + tl.arange(0, pair_block_n)
                    mask_m = local_rows < row_count
                    mask_n = cols < FFN
                    if full_row_tile:
                        routing_weight = tl.load(routing_group_ptr +
                                                 local_row_start +
                                                 local_rows).to(tl.float32)
                    else:
                        routing_weight = tl.load(routing_group_ptr +
                                                 local_row_start + local_rows,
                                                 mask=mask_m,
                                                 other=0.0).to(tl.float32)
                    activated *= routing_weight[:, None]
                    full_store_tile = FULL_GROUP or (
                        DYNAMIC_ACTIVATION_STORE and full_row_tile)
                    if full_store_tile & (FFN % pair_block_n == 0):
                        tl.store(
                            output_group_ptr +
                            (local_row_start + local_rows)[:, None] * FFN +
                            cols[None, :], activated)
                    else:
                        tl.store(
                            output_group_ptr +
                            (local_row_start + local_rows)[:, None] * FFN +
                            cols[None, :],
                            activated,
                            mask=mask_m[:, None] & mask_n[None, :])
                    if SAVE_FC1:
                        if TIMING:
                            _s0 = _sys_cnt_tick(dummy_ts)
                        fc1_group_ptr = (
                            fc1_output_ptr + output_group_row * (2 * FFN))
                        fc1_row_ptr = (
                            fc1_group_ptr
                            + (local_row_start + local_rows)[:, None]
                            * (2 * FFN)
                            + cols[None, :])
                        fc1_store_mask = mask_m[:, None] & mask_n[None, :]
                        if FC1_SAVE_FP16:
                            tl.store(
                                fc1_row_ptr,
                                gate_raw.to(tl.float16),
                                mask=fc1_store_mask)
                            tl.store(
                                fc1_row_ptr + FFN,
                                up_raw.to(tl.float16),
                                mask=fc1_store_mask)
                        elif FC1_FP8:
                            gate_f = gate_raw.to(tl.float32)
                            up_f = up_raw.to(tl.float32)
                            gate_amax = tl.max(
                                tl.where(mask_n[None, :], tl.abs(gate_f), 0.0),
                                axis=1)
                            up_amax = tl.max(
                                tl.where(mask_n[None, :], tl.abs(up_f), 0.0),
                                axis=1)
                            fp8_max: tl.constexpr = 448.0
                            gate_safe = tl.where(gate_amax > 0.0, gate_amax, 1.0)
                            up_safe = tl.where(up_amax > 0.0, up_amax, 1.0)
                            tl.store(
                                fc1_row_ptr,
                                (gate_f * (fp8_max / gate_safe)[:, None]).to(
                                    tl.float8e4nv),
                                mask=fc1_store_mask)
                            tl.store(
                                fc1_row_ptr + FFN,
                                (up_f * (fp8_max / up_safe)[:, None]).to(
                                    tl.float8e4nv),
                                mask=fc1_store_mask)
                            fc1_scale_row_ptr = (
                                fc1_scale_ptr
                                + output_group_row * (2 * FFN // pair_block_n)
                                + (local_row_start + local_rows)
                                * (2 * FFN // pair_block_n)
                                + col_start // pair_block_n)
                            tl.store(fc1_scale_row_ptr, gate_safe / fp8_max,
                                     mask=mask_m)
                            tl.store(fc1_scale_row_ptr + FFN // pair_block_n,
                                     up_safe / fp8_max, mask=mask_m)
                        else:
                            tl.store(fc1_row_ptr, gate_raw,
                                     mask=fc1_store_mask)
                            tl.store(fc1_row_ptr + FFN, up_raw,
                                     mask=fc1_store_mask)
                        if TIMING:
                            save_ticks += (
                                _sys_cnt_tick(dummy_ts) - _s0)
                if TIMING:
                    _v1 = _sys_cnt_tick(dummy_ts)
                    if ring_slot < RING_SLOTS:
                        _lane_slot = sub_vec_id() * RING_SLOTS + ring_slot
                        tl.store(
                            ring_base + _lane_slot * FWD_RING_COLS
                            + FWD_RING_VACT + tl.arange(0, 1),
                            _v1 - _v0)
                        tl.store(
                            ring_base + _lane_slot * FWD_RING_COLS
                            + FWD_RING_VACT_RAW + tl.arange(0, 1),
                            _v0)
                        if SAVE_FC1:
                            tl.store(
                                ring_base + _lane_slot * FWD_RING_COLS
                                + FWD_RING_SAVE + tl.arange(0, 1),
                                save_ticks)
                if previous_step % 2 == 0:
                    al.sync_block_set('vector', 'cube', 10,
                                      al.PIPE.PIPE_MTE3, al.PIPE.PIPE_FIX)
                else:
                    al.sync_block_set('vector', 'cube', 11,
                                      al.PIPE.PIPE_MTE3, al.PIPE.PIPE_FIX)
                if TIMING:
                    if sub_vec_id() == 0:
                        _ub_ack_1 = _sys_cnt_tick(dummy_ts)
                        if pipeline_step == pipeline_tiles:
                            if ring_slot < RING_SLOTS:
                                tl.store(
                                    ring_base
                                    + (2 * RING_SLOTS + ring_slot)
                                    * FWD_RING_COLS + FWD_RING_CUBE
                                    + tl.arange(0, 1),
                                    cube_wall)
        cube_row_part, cube_n_tile = _advance_fc1_tile(
            cube_row_part, cube_n_tile, cube_group_row_parts, row_step, n_step)
        if pipeline_step >= 1:
            vector_row_part, vector_n_tile = _advance_fc1_tile(
                vector_row_part, vector_n_tile, vector_group_row_parts, row_step, n_step)


@triton.jit
def _build_wave_tasks(
        rank, wave_expert_offsets_ptr, wave_task_offsets_ptr, wave_tasks_ptr,
        EXPERTS_PER_RANK: tl.constexpr, MAX_WAVES: tl.constexpr,
        BLOCK_M: tl.constexpr, WAVE_WINDOWS: tl.constexpr,
        MAX_RECEIVED_ROUTES: tl.constexpr):
    """Partition expert rows into wave-sized work tasks."""
    table = wave_expert_offsets_ptr + rank * (EXPERTS_PER_RANK + 1) * 2
    total_rows = tl.load(table + EXPERTS_PER_RANK * 2 + 1)
    if total_rows <= MAX_RECEIVED_ROUTES:
        experts = tl.arange(0, triton.next_power_of_2(EXPERTS_PER_RANK))
        safe_experts = tl.minimum(experts, EXPERTS_PER_RANK - 1)
        valid = experts < EXPERTS_PER_RANK
        first_block = tl.load(table + safe_experts * 2, mask=valid, other=0)
        end_block = tl.load(table + (safe_experts + 1) * 2, mask=valid, other=0)
        row_base = tl.load(table + safe_experts * 2 + 1, mask=valid, other=0)
        row_end = tl.load(table + (safe_experts + 1) * 2 + 1, mask=valid, other=0)
        first_wave = first_block // WAVE_WINDOWS
        task_counts = tl.where(valid & (row_end > row_base),
                               tl.cdiv(end_block, WAVE_WINDOWS) - first_wave, 0)
        task_starts = tl.cumsum(task_counts, 0) - task_counts
        max_tasks: tl.constexpr = MAX_WAVES + EXPERTS_PER_RANK
        task_base = wave_tasks_ptr + rank * max_tasks * 5
        offset_base = wave_task_offsets_ptr + rank * (MAX_WAVES + 1)
        for part in range(tl.max(task_counts, 0)):
            active = part < task_counts
            wave = first_wave + part
            task = task_starts + part
            safe_task = tl.minimum(task, max_tasks - 1)
            begin = tl.maximum(wave * WAVE_WINDOWS - first_block, 0) * BLOCK_M
            end = tl.minimum(row_end - row_base,
                             ((wave + 1) * WAVE_WINDOWS - first_block) * BLOCK_M)
            tl.store(task_base + safe_task * 5, experts, mask=active)
            tl.store(task_base + safe_task * 5 + 1, row_base, mask=active)
            tl.store(task_base + safe_task * 5 + 2, begin, mask=active)
            tl.store(task_base + safe_task * 5 + 3, end, mask=active)
            tl.store(task_base + safe_task * 5 + 4, first_block, mask=active)
            first_in_wave = active & (first_block <= wave * WAVE_WINDOWS)
            tl.store(offset_base + tl.minimum(wave, MAX_WAVES), task,
                     mask=first_in_wave)
        blocks = tl.load(table + EXPERTS_PER_RANK * 2)
        waves = tl.cdiv(blocks, WAVE_WINDOWS)
        tail = tl.arange(0, triton.next_power_of_2(MAX_WAVES + 1))
        tl.store(offset_base + tl.minimum(tail, MAX_WAVES), tl.sum(task_counts, 0),
                 mask=(tail >= waves) & (tail <= MAX_WAVES))


@triton.jit
def _wave_task_range(wave_task_offsets_ptr, rank, wave, MAX_WAVES: tl.constexpr):
    """Return the task range assigned to one wave."""
    table = wave_task_offsets_ptr + rank * (MAX_WAVES + 1)
    return tl.load(table + wave), tl.load(table + wave + 1)


@triton.jit
def _load_wave_task(wave_tasks_ptr, rank, task,
                    EXPERTS_PER_RANK: tl.constexpr, MAX_WAVES: tl.constexpr):
    """Load one wave task's expert and row bounds."""
    entry = wave_tasks_ptr + (rank * (MAX_WAVES + EXPERTS_PER_RANK) + task) * 5
    return (tl.load(entry), tl.load(entry + 2), tl.load(entry + 3),
            tl.load(entry + 1), tl.load(entry + 4))


@triton.jit
def _dynamic_wave_expert_range(
        wave_expert_offsets_ptr, rank, expert, wave,
        EXPERTS_PER_RANK: tl.constexpr, BLOCK_M: tl.constexpr,
        WAVE_WINDOWS: tl.constexpr):
    """Resolve the active expert range for a dynamic wave."""
    entry = wave_expert_offsets_ptr + (rank * (EXPERTS_PER_RANK + 1) + expert) * 2
    first_block = tl.load(entry)
    expert_offset = tl.load(entry + 1)
    expert_rows = tl.load(entry + 3) - expert_offset
    begin = tl.minimum(expert_rows, tl.maximum(
        wave * WAVE_WINDOWS - first_block, 0) * BLOCK_M)
    end = tl.minimum(expert_rows, tl.maximum(
        (wave + 1) * WAVE_WINDOWS - first_block, 0) * BLOCK_M)
    return begin, end, expert_offset, first_block


@triton.jit
def _dispatch_dynamic_wave(
        pid, wave, hidden_states_ptr, peer_mem_ptr, routing_weights_ptr,
        routing_weight_recv_ptr, signal_mem_ptr, send_token_indices_ptr,
        send_route_indices_ptr, send_bucket_dst_starts_ptr,
        send_bucket_starts_ptr, local_counts_ptr, wave_task_offsets_ptr, wave_tasks_ptr,
        signal_epoch, stride_hidden_m,
        NUM_CORES: tl.constexpr, LOCAL_RANK,
        WORLD_SIZE: tl.constexpr, EXPERTS_PER_RANK: tl.constexpr,
        HIDDEN: tl.constexpr, BLOCK_M: tl.constexpr,
        WAVE_WINDOWS: tl.constexpr, MAX_SOURCE_TILES: tl.constexpr,
        DISPATCH_BLOCK_M: tl.constexpr, MAX_WAVES: tl.constexpr,
        UDMA_ONLY: tl.constexpr = True,
        signal_mem_u64_ptr=None, packed_hidden_ptr=None, packed_weight_ptr=None):
    """Dispatch one wave's source rows to destination experts."""
    TOTAL_UNITS: tl.constexpr = WORLD_SIZE if UDMA_ONLY else max(NUM_CORES, WORLD_SIZE)
    for unit in range(pid, TOTAL_UNITS, NUM_CORES):
        destination = unit % WORLD_SIZE
        lane = unit // WORLD_SIZE
        lanes = tl.cdiv(TOTAL_UNITS - destination, WORLD_SIZE)
        task_begin, task_end = _wave_task_range(
            wave_task_offsets_ptr, destination, wave, MAX_WAVES)
        for task in range(task_begin, task_end):
            expert, begin, end, expert_offset, _ = _load_wave_task(
                wave_tasks_ptr, destination, task, EXPERTS_PER_RANK, MAX_WAVES)
            if begin < end:
                bucket = destination * EXPERTS_PER_RANK + expert
                source_begin = tl.load(send_bucket_dst_starts_ptr + bucket) - expert_offset
                source_rows = tl.load(local_counts_ptr + bucket)
                first_tile = tl.cdiv(tl.maximum(begin - source_begin, 0), DISPATCH_BLOCK_M)
                last_tile = tl.cdiv(tl.minimum(tl.maximum(end - source_begin, 0),
                                               source_rows), DISPATCH_BLOCK_M)
                if first_tile < last_tile:
                    task_lane = lane
                    if source_rows <= DISPATCH_BLOCK_M:
                        task_lane = (lane + lanes - expert % lanes) % lanes
                    _dispatch_one_source_tile_udma(
                        bucket, task_lane, lanes, hidden_states_ptr, peer_mem_ptr,
                        routing_weights_ptr, routing_weight_recv_ptr, signal_mem_ptr,
                        signal_mem_u64_ptr,
                        packed_hidden_ptr, packed_weight_ptr,
                        send_token_indices_ptr, send_route_indices_ptr,
                        send_bucket_dst_starts_ptr, send_bucket_starts_ptr,
                        local_counts_ptr, signal_epoch, HIDDEN, stride_hidden_m,
                        LOCAL_RANK, EXPERTS_PER_RANK, MAX_SOURCE_TILES,
                        DISPATCH_BLOCK_M, UDMA_ONLY, first_tile, last_tile)


@triton.jit
def _fc2_dynamic_wave(
        pid, wave, input_ptr, weight_ptr, output_ptr, pipeline_signal_ptr,
        wave_task_offsets_ptr, wave_tasks_ptr,
        signal_epoch, stride_weight_e, stride_weight_n, stride_weight_k, NUM_CORES: tl.constexpr,
        LOCAL_RANK, EXPERTS_PER_RANK: tl.constexpr, MAX_WAVES: tl.constexpr,
        HIDDEN: tl.constexpr, FFN: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr, WAVE_WINDOWS: tl.constexpr,
        replica_weight_ptr, replica_ready_ptr,
        HOME_EXPERTS: tl.constexpr, MOONEP: tl.constexpr,
        wait_dbg_ptr=None, WAIT_DEBUG: tl.constexpr = 0):
    """Compute FC2 for one wave and publish completion."""
    completion_base: tl.constexpr = MAX_WAVES * NUM_CORES
    n_tiles: tl.constexpr = (HIDDEN + BLOCK_N - 1) // BLOCK_N
    task_begin, task_end = _wave_task_range(
        wave_task_offsets_ptr, LOCAL_RANK, wave, MAX_WAVES)
    activation_ready = dl.wait(
        pipeline_signal_ptr + wave * NUM_CORES * 16,
        NUM_CORES, 'gpu', 'acquire', waitValue=2)
    wave_input = dl.consume_token(input_ptr, activation_ready)
    for task in range(task_begin, task_end):
        expert, begin, end, expert_offset, first_block = _load_wave_task(
            wave_tasks_ptr, LOCAL_RANK, task, EXPERTS_PER_RANK, MAX_WAVES)
        if begin < end:
            row_tiles = tl.cdiv(end - begin, BLOCK_M)
            tile_base = (first_block + begin // BLOCK_M) * n_tiles
            first_tile = (pid + NUM_CORES - tile_base % NUM_CORES) % NUM_CORES
            for tile in range(first_tile, row_tiles * n_tiles, NUM_CORES):
                row_start = begin + tile // n_tiles * BLOCK_M
                if MOONEP and expert >= HOME_EXPERTS:
                    weight_expert = expert - HOME_EXPERTS
                    n_start = tile % n_tiles * BLOCK_N
                    first_panel = n_start // (HIDDEN // 2)
                    last_panel = tl.minimum(n_start + BLOCK_N - 1, HIDDEN - 1) // (HIDDEN // 2)
                    if WAIT_DEBUG and not _fwd_wait_bounded(
                            replica_ready_ptr
                            + (2 * weight_expert + first_panel) * 16,
                            signal_epoch, 2, 2 * weight_expert + first_panel,
                            expert, pid, wait_dbg_ptr):
                        ready = 0
                    else:
                        ready = dl.wait(
                            replica_ready_ptr
                            + (2 * weight_expert + first_panel) * 16,
                            last_panel - first_panel + 1, 'gpu', 'acquire',
                            waitValue=signal_epoch)
                    ready_weight = dl.consume_token(replica_weight_ptr, ready)
                    _fc2_gemm_one_mn_tile(
                        wave_input, ready_weight, output_ptr, weight_expert,
                        expert_offset + row_start, tl.minimum(BLOCK_M, end - row_start),
                        tile % n_tiles, HIDDEN, FFN, FFN, 1, stride_weight_e,
                        stride_weight_n, stride_weight_k, HIDDEN, 1,
                        BLOCK_M, BLOCK_N, BLOCK_K, 0, True)
                else:
                    _fc2_gemm_one_mn_tile(
                        wave_input, weight_ptr, output_ptr, expert,
                        expert_offset + row_start, tl.minimum(BLOCK_M, end - row_start),
                        tile % n_tiles, HIDDEN, FFN, FFN, 1, stride_weight_e,
                        stride_weight_n, stride_weight_k, HIDDEN, 1,
                        BLOCK_M, BLOCK_N, BLOCK_K, 0)
    _local_fence()
    libshmem_device.signal_op(
        pipeline_signal_ptr + (completion_base + wave * NUM_CORES + pid) * 16,
        signal_epoch, libshmem_device.ACLSHMEM_SIGNAL_SET, LOCAL_RANK)


@triton.jit
def _reduce_topk_rows(pid, combine_buf_ptr, route_to_send_ptr, output_ptr,
                      num_tokens, capacity_ok, NUM_PROGRAM_CORES: tl.constexpr,
                      HIDDEN: tl.constexpr, TOPK: tl.constexpr,
                      BLOCK_N: tl.constexpr,
                      INTERLEAVE_ACCUMULATORS: tl.constexpr = True):
    """Reduce returned rows into the original top-k outputs."""
    cols_in_block = tl.arange(0, BLOCK_N)
    for token_id in range(pid, num_tokens, NUM_PROGRAM_CORES):
        route_base = token_id * TOPK
        for col_start in range(0, HIDDEN, BLOCK_N):
            cols = col_start + cols_in_block
            mask_n = cols < HIDDEN
            if INTERLEAVE_ACCUMULATORS:
                acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
                acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
                acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
                acc3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
                if capacity_ok:
                    for base in tl.static_range(0, TOPK, 4):
                        if base + 0 < TOPK:
                            send0 = tl.load(route_to_send_ptr + route_base + base + 0)
                            safe0 = tl.maximum(send0, 0).to(tl.int64)
                            value0 = tl.load(
                                combine_buf_ptr + safe0 * HIDDEN + cols,
                                mask=mask_n & (send0 >= 0), other=0.0)
                        if base + 1 < TOPK:
                            send1 = tl.load(route_to_send_ptr + route_base + base + 1)
                            safe1 = tl.maximum(send1, 0).to(tl.int64)
                            value1 = tl.load(
                                combine_buf_ptr + safe1 * HIDDEN + cols,
                                mask=mask_n & (send1 >= 0), other=0.0)
                        if base + 2 < TOPK:
                            send2 = tl.load(route_to_send_ptr + route_base + base + 2)
                            safe2 = tl.maximum(send2, 0).to(tl.int64)
                            value2 = tl.load(
                                combine_buf_ptr + safe2 * HIDDEN + cols,
                                mask=mask_n & (send2 >= 0), other=0.0)
                        if base + 3 < TOPK:
                            send3 = tl.load(route_to_send_ptr + route_base + base + 3)
                            safe3 = tl.maximum(send3, 0).to(tl.int64)
                            value3 = tl.load(
                                combine_buf_ptr + safe3 * HIDDEN + cols,
                                mask=mask_n & (send3 >= 0), other=0.0)
                        if base + 0 < TOPK:
                            acc0 += value0.to(tl.float32)
                        if base + 1 < TOPK:
                            acc1 += value1.to(tl.float32)
                        if base + 2 < TOPK:
                            acc2 += value2.to(tl.float32)
                        if base + 3 < TOPK:
                            acc3 += value3.to(tl.float32)
                acc = (acc0 + acc1) + (acc2 + acc3)
            else:
                acc = tl.zeros((BLOCK_N, ), dtype=tl.float32)
                if capacity_ok:
                    for topk_slot in tl.static_range(0, TOPK):
                        send_row = tl.load(route_to_send_ptr + route_base +
                                           topk_slot)
                        valid = send_row >= 0
                        safe_row = tl.where(valid, send_row, 0).to(tl.int64)
                        value = tl.load(combine_buf_ptr + safe_row * HIDDEN + cols,
                                        mask=mask_n & valid,
                                        other=0.0).to(tl.float32)
                        acc += value
            tl.store(output_ptr + token_id.to(tl.int64) * HIDDEN + cols,
                     acc.to(tl.bfloat16),
                     mask=mask_n)



@triton.jit
def _fc2_gemm_one_mn_tile(
    input_ptr,
    weight_ptr,
    fc2_buf_ptr,
    expert_id,
    row_start,
    row_count,
    n_tile,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_input_m,
    stride_input_k,
    stride_weight_e,
    stride_weight_n,
    stride_weight_k,
    stride_fc2_m,
    stride_fc2_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    WEIGHT_EXPERT_BASE: tl.constexpr,
    WEIGHT_NK_LOAD: tl.constexpr = False,
):
    """Compute one FC2 M/N tile for the coarse expert-group schedule."""
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    row_start64 = row_start.to(tl.int64)
    rows = row_start64 + offs_m.to(tl.int64)
    cols = n_tile * BLOCK_N + offs_n
    mask_m = offs_m < row_count
    mask_n = cols < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    weight_expert = expert_id.to(tl.int64) - WEIGHT_EXPERT_BASE
    weight_base = weight_ptr + weight_expert * stride_weight_e
    for k_start in range(0, K, BLOCK_K):
        red = k_start + offs_k
        mask_k = red < K
        a_ptrs = (
            input_ptr
            + rows[:, None] * stride_input_m
            + red[None, :] * stride_input_k
        )
        a = tl.load(
            a_ptrs,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        if WEIGHT_NK_LOAD:
            b_nk = tl.load(
                weight_base + cols[:, None] * stride_weight_n
                + red[None, :] * stride_weight_k,
                mask=mask_n[:, None] & mask_k[None, :], other=0.0)
            b = tl.trans(b_nk)
        else:
            b = tl.load(
                weight_base + cols[None, :] * stride_weight_n
                + red[:, None] * stride_weight_k,
                mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
    out_ptrs = (
        fc2_buf_ptr
        + rows[:, None] * stride_fc2_m
        + cols[None, :] * stride_fc2_n
    )
    tl.store(
        out_ptrs,
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )

@triton.jit
def _run_dynamic_wave_pipeline(
        pid, hidden_states_ptr, gate_up_weight_ptr, down_weight_ptr, routing_weights_ptr,
        peer_mem_ptr, routing_weight_recv_ptr, signal_mem_ptr, pipeline_signal_ptr,
        signal_mem_u64_ptr, pipeline_signal_u64_ptr, packed_hidden_ptr, packed_weight_ptr,
        weighted_activation_ptr, fc1_output_ptr, fc1_scale_ptr, fc2_output_ptr, combine_buf_ptr, output_ptr, local_counts_ptr,
        send_bucket_starts_ptr, send_bucket_dst_starts_ptr, send_token_indices_ptr,
        send_route_indices_ptr, route_to_send_ptr, recv_expert_offs_ptr,
        recv_seg_starts_ptr,
        pull_tile_dst_start_ptr, wave_expert_offsets_ptr, wave_task_offsets_ptr, wave_tasks_ptr,
        num_routes, signal_epoch, capacity_ok,
        situ_beta, situ_linear_beta, clamp_limit, stride_hidden_m, stride_hidden_k, stride_gate_up_e,
        stride_gate_up_n, stride_gate_up_k, stride_down_e, stride_down_n, stride_down_k,
        NUM_CORES: tl.constexpr, LOCAL_RANK, WORLD_SIZE: tl.constexpr,
        EXPERTS_PER_RANK: tl.constexpr, HIDDEN: tl.constexpr, FFN: tl.constexpr, TOPK: tl.constexpr,
        MAX_SOURCE_TILES: tl.constexpr, MAX_WAVES: tl.constexpr, DISPATCH_BLOCK_M: tl.constexpr,
        BLOCK_M: tl.constexpr, FC1_BLOCK_N: tl.constexpr, FC1_BLOCK_K: tl.constexpr,
        FC2_BLOCK_N: tl.constexpr, FC2_BLOCK_K: tl.constexpr, WAVE_WINDOWS: tl.constexpr,
        ACTIVATION: tl.constexpr, HAS_LINEAR_BETA: tl.constexpr, SAVE_FC1: tl.constexpr,
        FC1_FP8: tl.constexpr, FC1_SAVE_FP16: tl.constexpr,
        replica_gate_ptr, replica_down_ptr, gate_ready_ptr, down_ready_ptr,
        HOME_EXPERTS: tl.constexpr, MOONEP: tl.constexpr,
        SEARCH_STEPS: tl.constexpr,
        acc_ptr=None, ring_ptr=None, fc2w_ptr=None,
        TIMING: tl.constexpr = False, ACC_SLOTS: tl.constexpr = 0,
        RING_SLOTS: tl.constexpr = 0,
        fc1_progress_ptr=None, FC1_PROGRESS: tl.constexpr = 0,
        wait_dbg_ptr=None, WAIT_DEBUG: tl.constexpr = 0):
    """Run dispatch, FC1, FC2 and return as a wave pipeline."""
    global_waves = 0
    for rank in range(WORLD_SIZE):
        blocks = tl.load(wave_expert_offsets_ptr
                         + (rank * (EXPERTS_PER_RANK + 1) + EXPERTS_PER_RANK) * 2)
        global_waves = tl.maximum(global_waves, tl.cdiv(blocks, WAVE_WINDOWS))
    local_blocks = tl.load(wave_expert_offsets_ptr
                           + (LOCAL_RANK * (EXPERTS_PER_RANK + 1) + EXPERTS_PER_RANK) * 2)
    local_waves = tl.where(capacity_ok, tl.cdiv(local_blocks, WAVE_WINDOWS), 0)
    global_waves = tl.where(capacity_ok, global_waves, 0)
    fc1_n_tiles: tl.constexpr = (FFN + FC1_BLOCK_N // 2 - 1) // (FC1_BLOCK_N // 2)
    dummy_ts = tl.arange(0, 1)
    _fc2_s1 = tl.zeros((1,), dtype=tl.int64)
    _fc2_s2 = tl.zeros((1,), dtype=tl.int64)
    if TIMING:
        acc_row_ptr = acc_ptr + pid * 3 * ACC_SLOTS
        busy = tl.zeros((8,), dtype=tl.int64)
        busy_offs = tl.arange(0, 8)
        fc2_wall = tl.zeros((1,), dtype=tl.int64)
    fc1_ring_call = 0
    with al.scope(core_mode='vector', disable_auto_sync=True):
        if sub_vec_id() == 1:
            for prepared_wave in range(2):
                if prepared_wave < global_waves:
                    if TIMING:
                        _d0 = _sys_cnt_tick(dummy_ts)
                    _dispatch_dynamic_wave(
                        pid, prepared_wave, hidden_states_ptr, peer_mem_ptr,
                        routing_weights_ptr, routing_weight_recv_ptr, signal_mem_ptr,
                        send_token_indices_ptr, send_route_indices_ptr,
                        send_bucket_dst_starts_ptr, send_bucket_starts_ptr,
                        local_counts_ptr, wave_task_offsets_ptr, wave_tasks_ptr, signal_epoch,
                        stride_hidden_m, NUM_CORES, LOCAL_RANK, WORLD_SIZE,
                        EXPERTS_PER_RANK, HIDDEN, BLOCK_M, WAVE_WINDOWS,
                        MAX_SOURCE_TILES, DISPATCH_BLOCK_M, MAX_WAVES,
                        signal_mem_u64_ptr=signal_mem_u64_ptr,
                        packed_hidden_ptr=packed_hidden_ptr,
                        packed_weight_ptr=packed_weight_ptr)
                    if TIMING:
                        busy = tl.where(busy_offs == 0, _d0, busy)
                        busy = tl.where(busy_offs == 1,
                                        _sys_cnt_tick(dummy_ts), busy)
    for step in range(global_waves + 2):
        if TIMING:
            _fc2_s_new = tl.zeros((1,), dtype=tl.int64)
        with al.scope(core_mode='vector', disable_auto_sync=True):
            if (sub_vec_id() == 1) & (step > 0) & (step + 1 < global_waves):
                if TIMING:
                    _d0 = _sys_cnt_tick(dummy_ts)
                _dispatch_dynamic_wave(
                    pid, step + 1, hidden_states_ptr, peer_mem_ptr,
                    routing_weights_ptr, routing_weight_recv_ptr, signal_mem_ptr,
                    send_token_indices_ptr, send_route_indices_ptr,
                    send_bucket_dst_starts_ptr, send_bucket_starts_ptr,
                    local_counts_ptr, wave_task_offsets_ptr, wave_tasks_ptr, signal_epoch,
                    stride_hidden_m, NUM_CORES, LOCAL_RANK, WORLD_SIZE,
                    EXPERTS_PER_RANK, HIDDEN, BLOCK_M, WAVE_WINDOWS,
                    MAX_SOURCE_TILES, DISPATCH_BLOCK_M, MAX_WAVES,
                        signal_mem_u64_ptr=signal_mem_u64_ptr,
                        packed_hidden_ptr=packed_hidden_ptr,
                        packed_weight_ptr=packed_weight_ptr)
                if TIMING:
                    busy = tl.where(busy_offs == 0, _d0, busy)
                    busy = tl.where(busy_offs == 1,
                                    _sys_cnt_tick(dummy_ts), busy)
        if step < local_waves:
            task_begin, task_end = _wave_task_range(
                wave_task_offsets_ptr, LOCAL_RANK, step, MAX_WAVES)
            for task in range(task_begin, task_end):
                expert, begin, end, expert_offset, first_block = _load_wave_task(
                    wave_tasks_ptr, LOCAL_RANK, task, EXPERTS_PER_RANK, MAX_WAVES)
                if begin < end:
                    tile_base = (first_block + begin // BLOCK_M) * fc1_n_tiles
                    lane = (pid + NUM_CORES - tile_base % NUM_CORES) % NUM_CORES
                    fc1_tile_count = tl.cdiv(end - begin, BLOCK_M) * fc1_n_tiles
                    if lane < fc1_tile_count:
                        full_rows = (end - begin == WAVE_WINDOWS * BLOCK_M) & (not MOONEP)
                        for replica_kind in tl.static_range(2 if MOONEP else 1):
                            if (not MOONEP) or ((expert >= HOME_EXPERTS) == (replica_kind == 1)):
                                ring_slot = fc1_ring_call
                                fc1_ring_call += 1
                                ring_base = (ring_ptr
                                             + pid * 3 * RING_SLOTS
                                             * FWD_RING_COLS)
                                if full_rows:
                                    _partition_pipeline_fc1_activation_group_ub(
                                        lane, peer_mem_ptr, signal_mem_ptr,
                                        replica_gate_ptr if replica_kind else gate_up_weight_ptr,
                                        routing_weight_recv_ptr, weighted_activation_ptr, fc1_output_ptr, fc1_scale_ptr, expert_offset,
                                        recv_seg_starts_ptr, signal_epoch, situ_beta, situ_linear_beta, clamp_limit,
                                        stride_hidden_m, stride_hidden_k, stride_gate_up_e, stride_gate_up_n,
                                        stride_gate_up_k, WORLD_SIZE, EXPERTS_PER_RANK, MAX_SOURCE_TILES, FFN,
                                        HIDDEN, DISPATCH_BLOCK_M, BLOCK_M, FC1_BLOCK_N, FC1_BLOCK_K,
                                        WAVE_WINDOWS, NUM_CORES, ACTIVATION, HAS_LINEAR_BETA, True, SAVE_FC1, expert,
                                        begin, end - begin, gate_ready_ptr,
                                        HOME_EXPERTS if replica_kind else 0, replica_kind == 1,
                                        FC1_FP8=FC1_FP8,
                                        FC1_SAVE_FP16=FC1_SAVE_FP16,
                                        SEARCH_STEPS=SEARCH_STEPS,
                                        ring_base=ring_base, ring_slot=ring_slot,
                                        TIMING=TIMING, RING_SLOTS=RING_SLOTS,
                                        DYNAMIC_ACTIVATION_STORE=not MOONEP,
                                        wait_dbg_ptr=wait_dbg_ptr,
                                        WAIT_DEBUG=WAIT_DEBUG)
                                else:
                                    _partition_pipeline_fc1_activation_group_ub(
                                        lane, peer_mem_ptr, signal_mem_ptr,
                                        replica_gate_ptr if replica_kind else gate_up_weight_ptr,
                                        routing_weight_recv_ptr, weighted_activation_ptr, fc1_output_ptr, fc1_scale_ptr, expert_offset,
                                        recv_seg_starts_ptr, signal_epoch, situ_beta, situ_linear_beta, clamp_limit,
                                        stride_hidden_m, stride_hidden_k, stride_gate_up_e, stride_gate_up_n,
                                        stride_gate_up_k, WORLD_SIZE, EXPERTS_PER_RANK, MAX_SOURCE_TILES, FFN,
                                        HIDDEN, DISPATCH_BLOCK_M, BLOCK_M, FC1_BLOCK_N, FC1_BLOCK_K,
                                        WAVE_WINDOWS, NUM_CORES, ACTIVATION, HAS_LINEAR_BETA, False, SAVE_FC1, expert,
                                        begin, end - begin, gate_ready_ptr,
                                        HOME_EXPERTS if replica_kind else 0, replica_kind == 1,
                                        FC1_FP8=FC1_FP8,
                                        FC1_SAVE_FP16=FC1_SAVE_FP16,
                                        SEARCH_STEPS=SEARCH_STEPS,
                                        ring_base=ring_base, ring_slot=ring_slot,
                                        TIMING=TIMING, RING_SLOTS=RING_SLOTS,
                                        DYNAMIC_ACTIVATION_STORE=not MOONEP,
                                        wait_dbg_ptr=wait_dbg_ptr,
                                        WAIT_DEBUG=WAIT_DEBUG)
            with al.scope(core_mode='vector', disable_auto_sync=True):
                _local_fence()
                libshmem_device.signal_op(
                    pipeline_signal_ptr + (step * NUM_CORES + pid) * 16,
                    1, libshmem_device.ACLSHMEM_SIGNAL_ADD, LOCAL_RANK)
                if FC1_PROGRESS and (step == local_waves - 1):
                    libshmem_device.signal_op(
                        fc1_progress_ptr, 1,
                        libshmem_device.ACLSHMEM_SIGNAL_ADD, LOCAL_RANK)
                if TIMING:
                    _fc2_s_new = _sys_cnt_tick(dummy_ts)
        if FC1_PROGRESS and (local_waves == 0) and (step == 0):
            with al.scope(core_mode='vector', disable_auto_sync=True):
                libshmem_device.signal_op(
                    fc1_progress_ptr, 1,
                    libshmem_device.ACLSHMEM_SIGNAL_ADD, LOCAL_RANK)
        with al.scope(core_mode='cube', disable_auto_sync=True):
            if (step > 0) & (step - 1 < local_waves):
                _fc2_dynamic_wave(
                    pid, step - 1, weighted_activation_ptr, down_weight_ptr, fc2_output_ptr,
                    pipeline_signal_ptr, wave_task_offsets_ptr, wave_tasks_ptr, signal_epoch, stride_down_e,
                    stride_down_n, stride_down_k, NUM_CORES, LOCAL_RANK, EXPERTS_PER_RANK, MAX_WAVES,
                    HIDDEN, FFN, BLOCK_M, FC2_BLOCK_N, FC2_BLOCK_K, WAVE_WINDOWS,
                    replica_down_ptr, down_ready_ptr, HOME_EXPERTS, MOONEP,
                    wait_dbg_ptr=wait_dbg_ptr, WAIT_DEBUG=WAIT_DEBUG)
        with al.scope(core_mode='vector', disable_auto_sync=True):
            if (step >= 2) & (step - 2 < local_waves):
                if TIMING:
                    _r0 = _sys_cnt_tick(dummy_ts)
                _fc2_end = _return_dynamic_wave_udma(
                    pid * 2 + sub_vec_id(), step - 2, combine_buf_ptr,
                    fc2_output_ptr, recv_seg_starts_ptr, pull_tile_dst_start_ptr, pipeline_signal_ptr,
                    wave_task_offsets_ptr, wave_tasks_ptr, signal_epoch,
                    NUM_CORES, LOCAL_RANK, WORLD_SIZE,
                    EXPERTS_PER_RANK, MAX_WAVES, HIDDEN, BLOCK_M, WAVE_WINDOWS,
                    pipeline_signal_u64_ptr=pipeline_signal_u64_ptr,
                    fc2_wave_start=_fc2_s2, TIMING=TIMING, dummy=dummy_ts)
                if TIMING:
                    busy += tl.where(busy_offs == 2 + sub_vec_id(),
                                     _sys_cnt_tick(dummy_ts) - _r0, 0)
                    if _fc2_s2 > 0:
                        fc2_wall += _fc2_end - _fc2_s2
                        if sub_vec_id() == 0:
                            tl.store(
                                fc2w_ptr + pid * MAX_WAVES + (step - 2)
                                + dummy_ts,
                                _fc2_end - _fc2_s2)
        if TIMING:
            _fc2_s2 = _fc2_s1
            _fc2_s1 = _fc2_s_new
    with al.scope(core_mode='vector', disable_auto_sync=True):
        return_ready = 0
        if capacity_ok:
            if TIMING:
                _w0 = _sys_cnt_tick(dummy_ts)
            return_ready = _wait_dynamic_wave_returns_udma(
                pid * 2 + sub_vec_id(), local_counts_ptr, send_bucket_dst_starts_ptr,
                pipeline_signal_ptr, wave_task_offsets_ptr, wave_tasks_ptr, signal_epoch,
                NUM_CORES, LOCAL_RANK, WORLD_SIZE, EXPERTS_PER_RANK, MAX_WAVES,
                HIDDEN, BLOCK_M, WAVE_WINDOWS)
            if TIMING:
                busy += tl.where(busy_offs == 4,
                                 _sys_cnt_tick(dummy_ts) - _w0, 0)
        ready_combine = dl.consume_token(combine_buf_ptr, return_ready)
        reduce_block_n: tl.constexpr = _REDUCE_BLOCK_N if HIDDEN >= 2048 else 1024
        if TIMING:
            _e0 = _sys_cnt_tick(dummy_ts)
        _reduce_topk_rows(
            pid * 2 + sub_vec_id(), ready_combine, route_to_send_ptr, output_ptr,
            num_routes // TOPK, capacity_ok, 2 * NUM_CORES, HIDDEN, TOPK,
            reduce_block_n, INTERLEAVE_ACCUMULATORS=not (SAVE_FC1 or MOONEP))
        if TIMING:
            busy += tl.where(busy_offs == 5 + sub_vec_id(),
                             _sys_cnt_tick(dummy_ts) - _e0, 0)
            busy = tl.where(busy_offs == 7, fc2_wall, busy)
            tl.store(acc_row_ptr + sub_vec_id() * ACC_SLOTS + busy_offs,
                     busy)


@triton.jit(do_not_specialize=['num_routes', 'signal_epoch', 'LOCAL_RANK'])
def _kernel_fused_forward(
        hidden_states_ptr, selected_experts_ptr, routing_weights_ptr, gate_up_weight_ptr,
        down_weight_ptr, peer_mem_ptr, routing_weight_recv_ptr, signal_mem_ptr, pipeline_signal_ptr,
        signal_mem_u64_ptr, pipeline_signal_u64_ptr, packed_hidden_ptr, packed_weight_ptr,
        combine_buf_ptr, fc2_output_ptr, weighted_activation_ptr, fc1_output_ptr,
        fc1_scale_ptr, output_ptr, counts_mem_ptr,
        send_bucket_starts_ptr, send_bucket_dst_starts_ptr, recv_counts_re_ptr,
        recv_seg_starts_ptr, recv_per_expert_ptr,
        recv_expert_offs_ptr, stats_ptr, core_bucket_cursor_ptr, send_token_indices_ptr,
        send_route_indices_ptr, route_to_send_ptr, pull_tile_dst_start_ptr, wave_expert_offsets_ptr,
        wave_task_offsets_ptr, wave_tasks_ptr, raw_counts_ptr, expert_count_ptr, transfers_ptr, allocation_ptr, alloc_cumsum_ptr,
        experts_to_copy_ptr, inverse_ptr, replica_counts_ptr, source_prefix_ptr,
        replica_gate_ptr, replica_down_ptr, gate_ready_ptr, down_ready_ptr,
        gate_notify_ptr, down_notify_ptr,
num_routes, signal_epoch, situ_beta, situ_linear_beta, clamp_limit,
        ts_ptr, acc_ptr, ring_ptr, fc2w_ptr,
        stride_hidden_m: tl.constexpr,
        stride_hidden_k: tl.constexpr, stride_gate_up_e: tl.constexpr,
        stride_gate_up_n: tl.constexpr, stride_gate_up_k: tl.constexpr, stride_down_e: tl.constexpr,
        stride_down_n: tl.constexpr, stride_down_k: tl.constexpr, NUM_PROGRAM_CORES: tl.constexpr,
        LOCAL_RANK, WORLD_SIZE: tl.constexpr, NUM_EXPERTS: tl.constexpr,
        EXPERTS_PER_RANK: tl.constexpr, TOPK: tl.constexpr, HIDDEN: tl.constexpr, FFN: tl.constexpr,
        MAX_RECEIVED_ROUTES: tl.constexpr, NUM_BINS_PAD: tl.constexpr,
        COUNTS_GATE: tl.constexpr,
        MAX_SOURCE_TILES: tl.constexpr, MAX_PIPELINE_GROUPS: tl.constexpr,
        DISPATCH_BLOCK_M: tl.constexpr, FC1_BLOCK_M: tl.constexpr, FC1_BLOCK_N: tl.constexpr,
        FC1_BLOCK_K: tl.constexpr, FC2_BLOCK_N: tl.constexpr,
        FC2_BLOCK_K: tl.constexpr, ACTIVATION: tl.constexpr, HAS_LINEAR_BETA: tl.constexpr,
        SAVE_FC1: tl.constexpr, FC1_FP8: tl.constexpr,
        FC1_SAVE_FP16: tl.constexpr, PIPELINE_GROUP_WINDOWS: tl.constexpr, MOONEP: tl.constexpr,
        RAW_NUM_BINS: tl.constexpr, UDMA_CHUNK_ELEMENTS: tl.constexpr,
        TS_SLOTS: tl.constexpr, ACC_SLOTS: tl.constexpr,
        RING_SLOTS: tl.constexpr, TIMING: tl.constexpr,
        WORLD_SEARCH_STEPS: tl.constexpr,
        fc1_progress_ptr=None, FC1_PROGRESS: tl.constexpr = 0,
        wait_dbg_ptr=None, WAIT_DEBUG: tl.constexpr = 0,
        OVERLAP_PREFETCH: tl.constexpr = True):
    """Production routing-to-reduction pipeline for the single-kernel path."""
    pid = tl.program_id(axis=0)
    if TIMING:
        ts_dummy = tl.arange(0, 1)
        ts_row = ts_ptr + pid * TS_SLOTS
        _fwd_stamp_lane0(ts_row, 0, ts_dummy)   # entry
    physical_experts: tl.constexpr = EXPERTS_PER_RANK * (2 if MOONEP else 1)
    return_rows_per_chunk: tl.constexpr = max(1, (32 * 1024 * 1024) // HIDDEN)
    return_chunks: tl.constexpr = triton.cdiv(PIPELINE_GROUP_WINDOWS * FC1_BLOCK_M, return_rows_per_chunk)
    pipeline_counter_count: tl.constexpr = (MAX_PIPELINE_GROUPS * (
        2 * NUM_PROGRAM_CORES + WORLD_SIZE) + min(2 * NUM_PROGRAM_CORES, WORLD_SIZE)
        + WORLD_SIZE * physical_experts * MAX_PIPELINE_GROUPS * return_chunks
        + physical_experts * MAX_PIPELINE_GROUPS * return_chunks
          * triton.cdiv(max(2 * NUM_PROGRAM_CORES, WORLD_SIZE), WORLD_SIZE))
    with al.scope(core_mode='vector', disable_auto_sync=True):
        if sub_vec_id() == 0:
            _zero_pipeline_counters(
                pid, pipeline_signal_ptr, NUM_PROGRAM_CORES,
                pipeline_counter_count)
    with al.scope(core_mode='vector', disable_auto_sync=True):
        if sub_vec_id() == 0:
            _count_routes_by_core(pid, selected_experts_ptr,
                                  core_bucket_cursor_ptr, num_routes,
                                  NUM_PROGRAM_CORES, NUM_EXPERTS, NUM_BINS_PAD,
                                  _ROUTE_BLOCK)
    _mixed_forward_barrier(WORLD_SIZE)
    if TIMING:
        _fwd_stamp_lane0(ts_row, 1, ts_dummy)   # zero + histogram done
    with al.scope(core_mode='vector', disable_auto_sync=True):
        if (sub_vec_id() == 0) & (pid == 0):
            if MOONEP:
                _publish_count_row(core_bucket_cursor_ptr, raw_counts_ptr,
                                   LOCAL_RANK, WORLD_SIZE, NUM_PROGRAM_CORES,
                                   NUM_EXPERTS, RAW_NUM_BINS, num_routes, True, NUM_BINS_PAD,
                                   COUNTS_GATE=COUNTS_GATE)
            else:
                _publish_count_row(core_bucket_cursor_ptr, counts_mem_ptr,
                                   LOCAL_RANK, WORLD_SIZE, NUM_PROGRAM_CORES,
                                   NUM_EXPERTS, NUM_BINS_PAD,
                                   COUNTS_GATE=COUNTS_GATE)
    _mixed_forward_barrier(WORLD_SIZE)
    if TIMING:
        _fwd_stamp_lane0(ts_row, 2, ts_dummy)   # counts published
    if MOONEP:
        with al.scope(core_mode='vector', disable_auto_sync=True):
            if (sub_vec_id() == 0) & (pid == 0):
                _single_moonep_b0(raw_counts_ptr, expert_count_ptr, transfers_ptr,
                                  allocation_ptr,
                                  WORLD_SIZE, NUM_EXPERTS, EXPERTS_PER_RANK,
                                  RAW_NUM_BINS, min(32, NUM_EXPERTS & -NUM_EXPERTS))
            _local_fence()
        al.sync_block_all('all', 15)
        with al.scope(core_mode='vector', disable_auto_sync=True):
            if sub_vec_id() == 0:
                for home in range(pid, WORLD_SIZE, NUM_PROGRAM_CORES):
                    _moonep_b2_home(home, expert_count_ptr, transfers_ptr, allocation_ptr,
                                    WORLD_SIZE, NUM_EXPERTS, EXPERTS_PER_RANK,
                                    triton.next_power_of_2(EXPERTS_PER_RANK))
            _local_fence()
        al.sync_block_all('all', 15)
        with al.scope(core_mode='vector', disable_auto_sync=True):
            if sub_vec_id() == 0:
                for destination in range(pid, WORLD_SIZE, NUM_PROGRAM_CORES):
                    _moonep_b3_destination(destination, allocation_ptr, experts_to_copy_ptr,
                                           inverse_ptr, replica_counts_ptr, WORLD_SIZE,
                                           NUM_EXPERTS,
                                           triton.next_power_of_2(NUM_EXPERTS),
                                           EXPERTS_PER_RANK, EXPERTS_PER_RANK)
                alloc_block: tl.constexpr = max(32, triton.next_power_of_2(
                    triton.cdiv(NUM_EXPERTS, NUM_PROGRAM_CORES)))
                if pid < triton.cdiv(NUM_EXPERTS, alloc_block):
                    _kernel_moonep_alloc_cumsum(allocation_ptr, alloc_cumsum_ptr,
                                               WORLD_SIZE, NUM_EXPERTS, alloc_block)
            _local_fence()
        al.sync_block_all('all', 15)
        with al.scope(core_mode='vector', disable_auto_sync=True):
            if sub_vec_id() == 0:
                for destination in range(pid, WORLD_SIZE, NUM_PROGRAM_CORES):
                    _balanced_count_cube_destination(
                        destination, raw_counts_ptr, alloc_cumsum_ptr,
                        experts_to_copy_ptr, counts_mem_ptr, expert_count_ptr,
                        WORLD_SIZE, NUM_EXPERTS, EXPERTS_PER_RANK, LOCAL_RANK,
                        RAW_NUM_BINS, NUM_BINS_PAD, 32,
                        triton.next_power_of_2(physical_experts), False)
            else:
                for peer in range(pid, WORLD_SIZE, NUM_PROGRAM_CORES):
                    if peer != LOCAL_RANK:
                        _single_moonep_push(
                            peer, gate_up_weight_ptr, down_weight_ptr,
                            replica_gate_ptr, replica_down_ptr, gate_notify_ptr,
                            down_notify_ptr, experts_to_copy_ptr, signal_epoch,
                            LOCAL_RANK, EXPERTS_PER_RANK, HIDDEN, FFN,
                            UDMA_CHUNK_ELEMENTS)
                if not OVERLAP_PREFETCH:
                    for peer in range(pid, WORLD_SIZE, NUM_PROGRAM_CORES):
                        if peer != LOCAL_RANK:
                            _udma_quiet(peer)
            _local_fence()
        if OVERLAP_PREFETCH:
            al.sync_block_all('all', 15)
        else:
            _mixed_forward_barrier(WORLD_SIZE)
    if TIMING:
        _fwd_stamp_lane0(ts_row, 3, ts_dummy)   # MoonEP planning/prefetch done
    with al.scope(core_mode='vector', disable_auto_sync=True):
        if sub_vec_id() == 0:
            for dst_rank in range(pid, WORLD_SIZE, NUM_PROGRAM_CORES):
                _build_destination_metadata(
                    dst_rank, counts_mem_ptr, send_bucket_starts_ptr,
                    send_bucket_dst_starts_ptr, recv_counts_re_ptr,
                    recv_per_expert_ptr, recv_expert_offs_ptr, stats_ptr,
                    wave_expert_offsets_ptr, LOCAL_RANK, WORLD_SIZE,
                    physical_experts, NUM_BINS_PAD, FC1_BLOCK_M)
    _mixed_forward_barrier(WORLD_SIZE)
    if TIMING:
        _fwd_stamp_lane0(ts_row, 4, ts_dummy)   # destination metadata done
    with al.scope(core_mode='vector', disable_auto_sync=True):
        if sub_vec_id() == 0:
            _convert_counts_to_stable_cursors(pid, core_bucket_cursor_ptr,
                                              send_bucket_starts_ptr,
                                              NUM_PROGRAM_CORES, NUM_EXPERTS,
                                              NUM_BINS_PAD, MOONEP)
            if MOONEP:
                _single_moonep_source_prefix(
                    pid, raw_counts_ptr, source_prefix_ptr, LOCAL_RANK,
                    WORLD_SIZE, NUM_EXPERTS, RAW_NUM_BINS, NUM_PROGRAM_CORES,
                    min(32, triton.next_power_of_2(NUM_EXPERTS)))
            _build_recv_segment_starts(
                pid, recv_counts_re_ptr, recv_seg_starts_ptr, NUM_PROGRAM_CORES,
                physical_experts, WORLD_SIZE,
                triton.next_power_of_2(WORLD_SIZE))
            for destination in range(pid, WORLD_SIZE, NUM_PROGRAM_CORES):
                _build_wave_tasks(
                    destination, wave_expert_offsets_ptr, wave_task_offsets_ptr,
                    wave_tasks_ptr, physical_experts, MAX_PIPELINE_GROUPS,
                    FC1_BLOCK_M, PIPELINE_GROUP_WINDOWS, MAX_RECEIVED_ROUTES)
            for source_rank in range(pid, WORLD_SIZE, NUM_PROGRAM_CORES):
                _build_pull_destination_starts(
                    source_rank, counts_mem_ptr, pull_tile_dst_start_ptr,
                    LOCAL_RANK, WORLD_SIZE, physical_experts,
                    WORLD_SIZE * physical_experts, NUM_BINS_PAD)
            if pid == 0:
                max_received = 0
                for dst_rank in range(0, WORLD_SIZE):
                    max_received = tl.maximum(
                        max_received, tl.load(stats_ptr + 2 + dst_rank))
                tl.store(stats_ptr + 1, max_received)
    _mixed_forward_barrier(WORLD_SIZE)
    if TIMING:
        _fwd_stamp_lane0(ts_row, 5, ts_dummy)   # stable cursors done
    with al.scope(core_mode='vector', disable_auto_sync=True):
        if MOONEP:
            if sub_vec_id() == 0:
                _single_moonep_scatter(
                    pid, selected_experts_ptr, core_bucket_cursor_ptr,
                    source_prefix_ptr, alloc_cumsum_ptr, inverse_ptr,
                    send_bucket_starts_ptr,
                    send_token_indices_ptr, send_route_indices_ptr, route_to_send_ptr,
                    num_routes, NUM_PROGRAM_CORES, WORLD_SIZE, NUM_EXPERTS,
                    EXPERTS_PER_RANK, NUM_BINS_PAD, TOPK,
                    WORLD_SEARCH_STEPS, _SCATTER_BLOCK)
        else:
            _scatter_stable_routes(pid, selected_experts_ptr,
                                   core_bucket_cursor_ptr,
                                   send_token_indices_ptr,
                                   send_route_indices_ptr, route_to_send_ptr,
                                   num_routes, NUM_PROGRAM_CORES, NUM_EXPERTS,
                                   NUM_BINS_PAD, TOPK, _SCATTER_BLOCK)
    _mixed_forward_barrier(WORLD_SIZE)
    if TIMING:
        _fwd_stamp_lane0(ts_row, 6, ts_dummy)   # routing metadata complete
    capacity_ok = tl.load(stats_ptr + 1) <= MAX_RECEIVED_ROUTES
    local_counts_ptr = counts_mem_ptr + LOCAL_RANK * NUM_BINS_PAD
    with al.scope(core_mode='vector', disable_auto_sync=True):
        if capacity_ok:
            final_bucket: tl.constexpr = WORLD_SIZE * physical_experts - 1
            send_rows = (tl.load(send_bucket_starts_ptr + final_bucket)
                         + tl.load(local_counts_ptr + final_bucket))
            _pack_dispatch_rows(
                pid * 2 + sub_vec_id(), hidden_states_ptr, routing_weights_ptr,
                send_token_indices_ptr, send_route_indices_ptr,
                packed_hidden_ptr, packed_weight_ptr, send_rows, stride_hidden_m,
                2 * NUM_PROGRAM_CORES, HIDDEN)
    _mixed_forward_barrier(WORLD_SIZE)
    if TIMING:
        _fwd_stamp_lane0(ts_row, 7, ts_dummy)   # wave pipeline entry
    _run_dynamic_wave_pipeline(
        pid, hidden_states_ptr, gate_up_weight_ptr, down_weight_ptr, routing_weights_ptr,
        peer_mem_ptr, routing_weight_recv_ptr, signal_mem_ptr, pipeline_signal_ptr,
        signal_mem_u64_ptr, pipeline_signal_u64_ptr, packed_hidden_ptr, packed_weight_ptr,
        weighted_activation_ptr, fc1_output_ptr, fc1_scale_ptr, fc2_output_ptr, combine_buf_ptr, output_ptr, local_counts_ptr,
        send_bucket_starts_ptr, send_bucket_dst_starts_ptr, send_token_indices_ptr,
        send_route_indices_ptr, route_to_send_ptr, recv_expert_offs_ptr,
        recv_seg_starts_ptr,
        pull_tile_dst_start_ptr, wave_expert_offsets_ptr, wave_task_offsets_ptr, wave_tasks_ptr,
        num_routes, signal_epoch, capacity_ok,
        situ_beta, situ_linear_beta, clamp_limit, stride_hidden_m, stride_hidden_k, stride_gate_up_e,
        stride_gate_up_n, stride_gate_up_k, stride_down_e, stride_down_n, stride_down_k,
        NUM_PROGRAM_CORES, LOCAL_RANK, WORLD_SIZE, physical_experts, HIDDEN, FFN, TOPK,
        MAX_SOURCE_TILES, MAX_PIPELINE_GROUPS, DISPATCH_BLOCK_M, FC1_BLOCK_M, FC1_BLOCK_N,
        FC1_BLOCK_K, FC2_BLOCK_N, FC2_BLOCK_K, PIPELINE_GROUP_WINDOWS, ACTIVATION, HAS_LINEAR_BETA,
        SAVE_FC1, FC1_FP8, FC1_SAVE_FP16,
        replica_gate_ptr, replica_down_ptr, gate_ready_ptr, down_ready_ptr,
        EXPERTS_PER_RANK, MOONEP, WORLD_SEARCH_STEPS,
        acc_ptr=acc_ptr, ring_ptr=ring_ptr, fc2w_ptr=fc2w_ptr,
        TIMING=TIMING, ACC_SLOTS=ACC_SLOTS, RING_SLOTS=RING_SLOTS,
        fc1_progress_ptr=fc1_progress_ptr, FC1_PROGRESS=FC1_PROGRESS,
        wait_dbg_ptr=wait_dbg_ptr, WAIT_DEBUG=WAIT_DEBUG)
    if TIMING:
        _fwd_stamp_lane0(ts_row, 8, ts_dummy)   # pipeline + reduce done
    if True:
        al.sync_block_all('all', 15)
        with al.scope(core_mode='vector', disable_auto_sync=True):
            if sub_vec_id() == 1:
                for peer in range(pid, WORLD_SIZE, NUM_PROGRAM_CORES):
                    if peer != LOCAL_RANK:
                        _udma_quiet(peer)
    if TIMING:
        _fwd_stamp_lane0(ts_row, 9, ts_dummy)   # exit
