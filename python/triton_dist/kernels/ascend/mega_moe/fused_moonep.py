# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Device planning and PIPE_S owner pushes in the single forward launch."""

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton_dist.language.extra import libshmem_device

from .moonep_planning import _kernel_moonep_b0_b1
from .udma import (
    udma_put_nbi as _udma_put_nbi,
    udma_put_signal_nbi as _udma_put_signal_nbi,
    udma_quiet as _udma_quiet,
)


@triton.jit
def _single_moonep_b0(counts_ptr, expert_count_ptr, transfers_ptr,
                      allocation_ptr,
                      R: tl.constexpr, E: tl.constexpr, EPN: tl.constexpr,
                      ROW_STRIDE: tl.constexpr, BLOCK_E: tl.constexpr):
    _kernel_moonep_b0_b1(counts_ptr, expert_count_ptr, transfers_ptr,
                         allocation_ptr,
                         R, E, EPN, ROW_STRIDE, BLOCK_E)
    total = tl.load(counts_ptr + E)
    balanced_input = True
    for source in range(R):
        valid = 0
        for e0 in range(0, E, BLOCK_E):
            e = e0 + tl.arange(0, BLOCK_E)
            valid += tl.sum(tl.load(counts_ptr + source * ROW_STRIDE + e,
                                   mask=e < E, other=0), 0)
        declared = tl.load(counts_ptr + source * ROW_STRIDE + E)
        balanced_input &= (valid == declared) & (declared == total)
    if not balanced_input:
        r = tl.arange(0, R)
        row_tile: tl.constexpr = min(32, triton.next_power_of_2(R))
        for r0 in range(0, R, row_tile):
            rows = r0 + tl.arange(0, row_tile)
            tl.store(transfers_ptr + rows[:, None] * R + r[None, :],
                     tl.zeros((row_tile, R), tl.int64))


@triton.jit
def _single_moonep_source_prefix(
        pid, raw_counts_ptr, source_prefix_ptr, LOCAL_RANK,
        R: tl.constexpr, E: tl.constexpr, RAW_STRIDE: tl.constexpr,
        NUM_CORES: tl.constexpr, BLOCK_E: tl.constexpr):
    'Summarize prior-source route counts per expert for the scatter.'
    experts = tl.arange(0, BLOCK_E)
    source_lanes = tl.arange(0, triton.next_power_of_2(R))
    safe_sources = tl.minimum(source_lanes, R - 1)
    prior = source_lanes[:, None] < LOCAL_RANK
    for e0 in range(pid * BLOCK_E, E, NUM_CORES * BLOCK_E):
        expert = e0 + experts
        valid = expert < E
        safe_expert = tl.minimum(expert, E - 1)
        counts = tl.load(
            raw_counts_ptr
            + safe_sources[:, None] * RAW_STRIDE
            + safe_expert[None, :],
            mask=prior & valid[None, :],
            other=0,
        )
        tl.store(source_prefix_ptr + expert, tl.sum(counts, 0), mask=valid)


@triton.jit
def _single_moonep_scatter(
        pid, selected_ptr, cursors_ptr, source_prefix_ptr, alloc_cumsum_ptr,
        inverse_ptr, send_starts_ptr, send_tokens_ptr, send_routes_ptr,
        route_to_send_ptr, num_routes, NUM_CORES: tl.constexpr,
        R: tl.constexpr, E: tl.constexpr, EPN: tl.constexpr,
        CURSOR_STRIDE: tl.constexpr, TOPK: tl.constexpr,
        SEARCH_STEPS: tl.constexpr, BLOCK: tl.constexpr):
    "Scatter this core's route chunk; the traversal shape follows E."
    if E >= 128:
        _single_moonep_scatter_ordinal(
            pid, selected_ptr, cursors_ptr, source_prefix_ptr,
            alloc_cumsum_ptr, inverse_ptr, send_starts_ptr, send_tokens_ptr,
            send_routes_ptr, route_to_send_ptr, num_routes, NUM_CORES, R, E,
            EPN, CURSOR_STRIDE, TOPK, SEARCH_STEPS)
    else:
        _single_moonep_scatter_dense(
            pid, selected_ptr, cursors_ptr, source_prefix_ptr,
            alloc_cumsum_ptr, inverse_ptr, send_starts_ptr, send_tokens_ptr,
            send_routes_ptr, route_to_send_ptr, num_routes, NUM_CORES, R, E,
            EPN, CURSOR_STRIDE, TOPK, SEARCH_STEPS, BLOCK)


@triton.jit
def _single_moonep_scatter_dense(
        pid, selected_ptr, cursors_ptr, source_prefix_ptr, alloc_cumsum_ptr,
        inverse_ptr, send_starts_ptr, send_tokens_ptr, send_routes_ptr,
        route_to_send_ptr, num_routes, NUM_CORES: tl.constexpr,
        R: tl.constexpr, E: tl.constexpr, EPN: tl.constexpr,
        CURSOR_STRIDE: tl.constexpr, TOPK: tl.constexpr,
        SEARCH_STEPS: tl.constexpr, BLOCK: tl.constexpr):
    'Reference form: one 32-bin expert window per outer step.'
    per_core = tl.cdiv(num_routes, NUM_CORES)
    begin = pid * per_core
    end = tl.minimum(begin + per_core, num_routes)
    lanes = tl.arange(0, BLOCK)
    BIN_BLOCK: tl.constexpr = min(32, triton.next_power_of_2(E))
    for e0 in range(0, E, BIN_BLOCK):
        bins = e0 + tl.arange(0, BIN_BLOCK)
        cursors = tl.load(cursors_ptr + pid * CURSOR_STRIDE + bins,
                          mask=bins < E, other=0)
        for block_start in range(begin, end, BLOCK):
            route = block_start + lanes
            expert = tl.load(selected_ptr + route, mask=route < end, other=-1)
            valid = ((route < end) & (expert >= e0)
                     & (expert < tl.minimum(e0 + BIN_BLOCK, E)))
            safe_expert = tl.minimum(tl.maximum(expert, 0), E - 1)
            matches = ((expert[None, :] == bins[:, None]) & valid[None, :]).to(tl.int32)
            within = tl.cumsum(matches, 1) - matches
            ordinal = tl.sum((cursors[:, None] + within) * matches, 0)
            source_lo = tl.load(source_prefix_ptr + safe_expert)
            global_ordinal = ordinal + source_lo
            lo = tl.zeros((BLOCK,), dtype=tl.int32)
            hi = tl.full((BLOCK,), R, dtype=tl.int32)
            for _ in range(SEARCH_STEPS):
                active = lo < hi
                mid = tl.where(active, (lo + hi) // 2, 0)
                bound = tl.load(alloc_cumsum_ptr
                                + safe_expert * R + tl.minimum(mid, R - 1))
                take = active & (bound <= global_ordinal)
                lo = tl.where(take, mid + 1, lo)
                hi = tl.where(take, hi, tl.where(active, mid, hi))
            destination = tl.minimum(lo, R - 1)
            previous = tl.maximum(destination - 1, 0)
            allocation_lo = tl.load(alloc_cumsum_ptr + safe_expert * R + previous)
            allocation_lo = tl.where(destination > 0, allocation_lo, 0)
            replica = tl.load(inverse_ptr + destination * E + safe_expert)
            slot = tl.where(destination == safe_expert // EPN,
                            safe_expert % EPN, EPN + replica)
            bucket = destination * (2 * EPN) + slot
            start = tl.load(send_starts_ptr + bucket)
            row = start + global_ordinal - tl.maximum(source_lo, allocation_lo)
            tl.store(send_tokens_ptr + row, route // TOPK, mask=valid)
            tl.store(send_routes_ptr + row, route, mask=valid)
            tl.store(route_to_send_ptr + route, row, mask=valid)
            cursors += tl.sum(matches, 1)


@triton.jit
def _single_moonep_scatter_ordinal(
        pid, selected_ptr, cursors_ptr, source_prefix_ptr, alloc_cumsum_ptr,
        inverse_ptr, send_starts_ptr, send_tokens_ptr, send_routes_ptr,
        route_to_send_ptr, num_routes, NUM_CORES: tl.constexpr,
        R: tl.constexpr, E: tl.constexpr, EPN: tl.constexpr,
        CURSOR_STRIDE: tl.constexpr, TOPK: tl.constexpr,
        SEARCH_STEPS: tl.constexpr):
    'Single-pass scatter: the route chunk is read exactly once.'
    per_core = tl.cdiv(num_routes, NUM_CORES)
    begin = pid * per_core
    end = tl.minimum(begin + per_core, num_routes)
    SCAN_BINS: tl.constexpr = triton.next_power_of_2(E)
    bins = tl.arange(0, SCAN_BINS)
    in_range = bins < E
    cursors = tl.load(cursors_ptr + pid * CURSOR_STRIDE + bins,
                      mask=in_range, other=0)
    block: tl.constexpr = 32
    lanes = tl.arange(0, block)
    earlier = lanes[None, :] < lanes[:, None]
    for block_start in range(begin, end, block):
        route = block_start + lanes
        safe_route = tl.minimum(route, num_routes - 1)
        expert = tl.load(selected_ptr + safe_route, mask=route < end, other=-1)
        valid = (route < end) & (expert >= 0) & (expert < E)
        safe_expert = tl.where(valid, expert, 0).to(tl.int32)
        matches = ((expert[:, None] == expert[None, :]) & earlier
                   & valid[None, :]).to(tl.int32)
        ordinal = tl.gather(cursors, safe_expert, 0) + tl.sum(matches, 1)
        source_lo = tl.load(source_prefix_ptr + safe_expert)
        global_ordinal = ordinal + source_lo
        lo = tl.zeros((block,), dtype=tl.int32)
        hi = tl.full((block,), R, dtype=tl.int32)
        for _ in range(SEARCH_STEPS):
            active = lo < hi
            mid = tl.where(active, (lo + hi) // 2, 0)
            bound = tl.load(alloc_cumsum_ptr
                            + safe_expert * R + tl.minimum(mid, R - 1))
            take = active & (bound <= global_ordinal)
            lo = tl.where(take, mid + 1, lo)
            hi = tl.where(take, hi, tl.where(active, mid, hi))
        destination = tl.minimum(lo, R - 1)
        previous = tl.maximum(destination - 1, 0)
        allocation_lo = tl.load(alloc_cumsum_ptr + safe_expert * R + previous)
        allocation_lo = tl.where(destination > 0, allocation_lo, 0)
        replica = tl.load(inverse_ptr + destination * E + safe_expert)
        slot = tl.where(destination == safe_expert // EPN,
                        safe_expert % EPN, EPN + replica)
        bucket = destination * (2 * EPN) + slot
        start = tl.load(send_starts_ptr + bucket)
        row = start + global_ordinal - tl.maximum(source_lo, allocation_lo)
        safe_rows = tl.where(valid, row, 0)
        tl.store(send_tokens_ptr + safe_rows, route // TOPK, mask=valid)
        tl.store(send_routes_ptr + safe_rows, route, mask=valid)
        tl.store(route_to_send_ptr + safe_route, row, mask=valid)
        counts = tl.histogram(safe_expert, SCAN_BINS)
        invalid = tl.sum((~valid).to(tl.int32), 0)
        cursors += tl.where(bins == 0, counts - invalid, counts)


@triton.jit
def _udma_panel(destination, source, ready, epoch, peer,
                ELEMENTS: tl.constexpr, CHUNK_ELEMENTS: tl.constexpr):
    CHUNKS: tl.constexpr = triton.cdiv(ELEMENTS, CHUNK_ELEMENTS)
    for chunk in range(CHUNKS - 1):
        offset = chunk * CHUNK_ELEMENTS
        _udma_put_nbi(destination + offset, source + offset,
                                     CHUNK_ELEMENTS, peer)
    if CHUNKS > 1:
        _udma_quiet(peer)
    tail_offset: tl.constexpr = (CHUNKS - 1) * CHUNK_ELEMENTS
    _udma_put_signal_nbi(
        destination + tail_offset, source + tail_offset, ELEMENTS - tail_offset,
        ready, epoch.to(tl.uint64), peer)


@triton.jit
def _single_moonep_push(
        peer, gate_up_ptr, down_ptr, replica_gate_ptr, replica_down_ptr,
        gate_ready_ptr, down_ready_ptr, experts_to_copy_ptr, signal_epoch,
        LOCAL_RANK, EPN: tl.constexpr, HIDDEN: tl.constexpr,
        FFN: tl.constexpr, CHUNK_ELEMENTS: tl.constexpr):
    for panel in tl.static_range(3):
        for slot in range(EPN):
            expert = tl.load(experts_to_copy_ptr + peer * EPN + slot)
            if (expert >= 0) & (expert // EPN == LOCAL_RANK):
                local = (expert % EPN).to(tl.int64)
                slot_offset = slot.to(tl.int64)
                if panel == 0:
                    elements: tl.constexpr = 2 * HIDDEN * FFN
                    _udma_panel(replica_gate_ptr + slot_offset * elements,
                                gate_up_ptr + local * elements,
                                gate_ready_ptr + slot * 8, signal_epoch,
                                peer, elements, CHUNK_ELEMENTS)
                else:
                    elements: tl.constexpr = HIDDEN * FFN // 2
                    _udma_panel(replica_down_ptr + (2 * slot_offset + panel - 1) * elements,
                                down_ptr + (2 * local + panel - 1) * elements,
                                down_ready_ptr + (2 * slot + panel - 1) * 8,
                                signal_epoch, peer, elements, CHUNK_ELEMENTS)



@triton.jit
def _balanced_count_cube_destination(
    destination,
    tpe_all_ptr,
    alloc_cumsum_ptr,
    experts_to_copy_ptr,
    counts_ptr,
    local_expert_starts_ptr,
    R: tl.constexpr,
    E: tl.constexpr,
    EPN: tl.constexpr,
    LOCAL_RANK,
    TPE_ROW_STRIDE: tl.constexpr,
    COUNT_ROW_STRIDE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    STORE_LOCAL_STARTS: tl.constexpr,
):
    "Write one destination's disjoint count-cube slice."
    physical_slots: tl.constexpr = 2 * EPN

    with al.scope(core_mode="vector", disable_auto_sync=True):
        slot_offsets = tl.arange(0, BLOCK_SLOTS)
        valid_slot = slot_offsets < physical_slots
        safe_slot_offsets = tl.minimum(slot_offsets, physical_slots - 1)
        destination_base = destination * physical_slots
        for source in range(0, R):
            tl.store(
                counts_ptr
                + source * COUNT_ROW_STRIDE
                + destination_base
                + safe_slot_offsets,
                tl.zeros((BLOCK_SLOTS,), dtype=tl.int32),
                mask=valid_slot,
            )

        lane = tl.arange(0, BLOCK_SLOTS)
        off = lane - ((lane >= 2 * EPN).to(tl.int32)) * (
            BLOCK_SLOTS - 2 * EPN
        )
        home_sel = (off < EPN).to(tl.int32)
        rep_sel = ((off >= EPN) & (off < 2 * EPN)).to(tl.int32)
        home_expert = destination * EPN + tl.minimum(off, EPN - 1)
        copied_idx = tl.maximum(tl.minimum(off - EPN, EPN - 1), 0)
        copied = tl.load(
            experts_to_copy_ptr + destination * EPN + copied_idx
        )
        safe_copied = tl.maximum(copied, 0)
        sel_expert = home_sel * home_expert + rep_sel * safe_copied
        keep = home_sel + rep_sel * (copied >= 0).to(tl.int32)
        previous_destination = tl.maximum(destination - 1, 0)
        allocation_hi = tl.load(
            alloc_cumsum_ptr + sel_expert * R + destination
        )
        allocation_lo = tl.load(
            alloc_cumsum_ptr + sel_expert * R + previous_destination,
            mask=(destination > 0) & (lane >= 0),
            other=0,
        )
        source_lo = tl.zeros((BLOCK_SLOTS,), dtype=tl.int32)
        for source in range(0, R):
            source_count = tl.load(
                tpe_all_ptr + source * TPE_ROW_STRIDE + sel_expert
            )
            source_hi = source_lo + source_count
            overlap = tl.maximum(
                tl.minimum(source_hi, allocation_hi)
                - tl.maximum(source_lo, allocation_lo),
                0,
            )
            tl.store(
                counts_ptr
                + source * COUNT_ROW_STRIDE
                + destination_base
                + off,
                overlap * keep,
            )
            source_lo = source_hi

        if STORE_LOCAL_STARTS:
            running = 0
            for expert_base in tl.static_range(0, E, BLOCK_E):
                expert = expert_base + tl.arange(0, BLOCK_E)
                valid_expert = expert < E
                safe_expert = tl.minimum(expert, E - 1)
                local_count = tl.load(
                    tpe_all_ptr + LOCAL_RANK * TPE_ROW_STRIDE + safe_expert,
                    mask=valid_expert,
                    other=0,
                )
                local_start = (
                    running
                    + tl.cumsum(local_count, axis=0)
                    - local_count
                )
                tl.store(
                    local_expert_starts_ptr + safe_expert,
                    local_start,
                    mask=valid_expert & (destination == 0),
                )
                running += tl.sum(local_count, axis=0)
