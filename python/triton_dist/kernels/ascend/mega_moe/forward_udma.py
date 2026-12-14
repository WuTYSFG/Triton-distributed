# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""UDMA dispatch and return helpers for the single-kernel forward."""
import triton
import triton.language as tl
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device

from .local_fence import local_fence as _local_fence
from .common import _sys_cnt_tick
from .fused_moonep import _udma_put_signal_nbi

_DIRECT_STORE_BLOCK_M = tl.constexpr(64)
_DIRECT_STORE_BLOCK_N = tl.constexpr(1024)


@triton.jit
def _dispatch_one_source_tile_udma(
    task_id, task_lane, task_cores,
    input_ptr, peer_mem_ptr,
    routing_weight_ptr, routing_weight_recv_ptr,
    signal_mem_ptr,
    signal_mem_u64_ptr,
    packed_hidden_ptr, packed_weight_ptr,
    send_src_idx_ptr, send_route_idx_ptr, send_bucket_dst_starts_ptr,
    send_bucket_starts_ptr, send_counts_re_ptr,
    signal_epoch,
    hidden: tl.constexpr,
    stride_input_m,
    LOCAL_RANK,
    EXPERTS_PER_RANK: tl.constexpr,
    MAX_SOURCE_TILES: tl.constexpr,
    DISPATCH_BLOCK_SIZE_M: tl.constexpr,
    UDMA_ONLY: tl.constexpr,
    source_tile_begin=0,
    source_tile_end=None,
):
    'Dispatch the source-local tiles assigned to one lane of a nonempty bucket.'
    task_start = tl.load(send_bucket_starts_ptr + task_id)
    task_count = tl.load(send_counts_re_ptr + task_id)
    task_dst_start = tl.load(send_bucket_dst_starts_ptr + task_id)
    dst_rank = task_id // EXPERTS_PER_RANK
    expert_id = task_id % EXPERTS_PER_RANK
    num_source_tiles = tl.cdiv(task_count, DISPATCH_BLOCK_SIZE_M)
    if source_tile_end is not None:
        num_source_tiles = tl.minimum(num_source_tiles, source_tile_end)

    for source_tile in range(source_tile_begin + task_lane, num_source_tiles, task_cores):
        tile_start = source_tile * DISPATCH_BLOCK_SIZE_M
        tile_count = tl.minimum(
            DISPATCH_BLOCK_SIZE_M,
            task_count - tile_start,
        )
        signal_slot = (
            (LOCAL_RANK * EXPERTS_PER_RANK + expert_id) * MAX_SOURCE_TILES
            + source_tile
        )
        if UDMA_ONLY:
            if dst_rank == LOCAL_RANK:
                row_offsets = tl.arange(0, _DIRECT_STORE_BLOCK_M)
                col_offsets = tl.arange(0, _DIRECT_STORE_BLOCK_N)
                for row_start in range(0, tile_count, _DIRECT_STORE_BLOCK_M):
                    tile_rows = row_start + row_offsets
                    valid = tile_rows < tile_count
                    send_rows = task_start + tile_start + tile_rows
                    src_idx = tl.load(send_src_idx_ptr + send_rows, mask=valid, other=0).to(tl.int64)
                    dst_off = (task_dst_start + tile_start + tile_rows).to(tl.int64)
                    for col_start in range(0, hidden, _DIRECT_STORE_BLOCK_N):
                        cols = col_start + col_offsets
                        mask = valid[:, None] & (cols[None, :] < hidden)
                        value = tl.load(
                            packed_hidden_ptr + send_rows[:, None].to(tl.int64) * hidden + cols[None, :],
                            mask=mask,
                            other=0.0,
                        )
                        tl.store(
                            peer_mem_ptr + dst_off[:, None] * stride_input_m + cols[None, :],
                            value,
                            mask=mask,
                        )
                    route_idx = tl.load(send_route_idx_ptr + send_rows, mask=valid, other=0)
                    tl.store(
                        routing_weight_recv_ptr + dst_off,
                        tl.load(packed_weight_ptr + send_rows, mask=valid, other=0),
                        mask=valid,
                    )
                _local_fence()
                libshmem_device.signal_op(
                    signal_mem_ptr + signal_slot * 32,
                    signal_epoch,
                    libshmem_device.ACLSHMEM_SIGNAL_SET,
                    dst_rank,
                )
                libshmem_device.signal_op(
                    signal_mem_ptr + signal_slot * 32 + 16,
                    signal_epoch,
                    libshmem_device.ACLSHMEM_SIGNAL_SET,
                    dst_rank,
                )
            else:
                send_start = (task_start + tile_start).to(tl.int64)
                dst_start = (task_dst_start + tile_start).to(tl.int64)
                _udma_put_signal_nbi(
                    routing_weight_recv_ptr + dst_start,
                    packed_weight_ptr + send_start,
                    tile_count,
                    signal_mem_u64_ptr + signal_slot * 16 + 8,
                    signal_epoch.to(tl.uint64),
                    dst_rank,
                )
                _udma_put_signal_nbi(
                    peer_mem_ptr + dst_start * stride_input_m,
                    packed_hidden_ptr + send_start * hidden,
                    tile_count * hidden,
                    signal_mem_u64_ptr + signal_slot * 16,
                    signal_epoch.to(tl.uint64),
                    dst_rank,
                )
@triton.jit
def _pack_dispatch_rows(
        worker, hidden_ptr, routing_weights_ptr, send_tokens_ptr, send_routes_ptr,
        packed_hidden_ptr, packed_weight_ptr, send_rows, stride_hidden_m,
        NUM_WORKERS: tl.constexpr, HIDDEN: tl.constexpr):
    """Gather disjoint send-order chunks before the per-peer UDMA issuers run."""
    rows = tl.arange(0, _DIRECT_STORE_BLOCK_M)
    cols = tl.arange(0, _DIRECT_STORE_BLOCK_N)
    for begin in range(worker * _DIRECT_STORE_BLOCK_M, send_rows,
                       NUM_WORKERS * _DIRECT_STORE_BLOCK_M):
        send = (begin + rows).to(tl.int64)
        valid = send < send_rows
        source = tl.load(send_tokens_ptr + send, mask=valid, other=0).to(tl.int64)
        route = tl.load(send_routes_ptr + send, mask=valid, other=0)
        weight = tl.load(routing_weights_ptr + route, mask=valid, other=0)
        tl.store(packed_weight_ptr + send, weight, mask=valid)
        for col in range(0, HIDDEN, _DIRECT_STORE_BLOCK_N):
            column = col + cols
            mask = valid[:, None] & (column[None, :] < HIDDEN)
            value = tl.load(
                hidden_ptr + source[:, None] * stride_hidden_m + column[None, :],
                mask=mask, other=0)
            tl.store(packed_hidden_ptr + send[:, None] * HIDDEN + column[None, :],
                     value, mask=mask)
    _local_fence()



@triton.jit
def _return_task_range(offsets_ptr, rank, wave, MAX_WAVES: tl.constexpr):
    table = offsets_ptr + rank * (MAX_WAVES + 1)
    return tl.load(table + wave), tl.load(table + wave + 1)


@triton.jit
def _return_load_task(tasks_ptr, rank, task,
                      EXPERTS_PER_RANK: tl.constexpr, MAX_WAVES: tl.constexpr):
    entry = tasks_ptr + (rank * (MAX_WAVES + EXPERTS_PER_RANK) + task) * 5
    return (tl.load(entry), tl.load(entry + 2), tl.load(entry + 3),
            tl.load(entry + 1), tl.load(entry + 4))


@triton.jit
def _return_rows_local(combine_ptr, output_ptr, source_row, destination_row,
                       rows, HIDDEN: tl.constexpr):
    offsets = tl.arange(0, 8192)
    source_start = source_row.to(tl.int64) * HIDDEN
    destination_start = destination_row.to(tl.int64) * HIDDEN
    for begin in range(0, rows * HIDDEN, 8192):
        elements = begin + offsets
        valid = elements < rows * HIDDEN
        values = tl.load(output_ptr + source_start + elements, mask=valid, other=0)
        tl.store(combine_ptr + destination_start + elements, values, mask=valid)


@triton.jit
def _return_dynamic_wave_udma(
        worker, wave, combine_buf_ptr, fc2_output_ptr, recv_seg_starts_ptr,
        pull_tile_dst_start_ptr, pipeline_signal_ptr, wave_task_offsets_ptr, wave_tasks_ptr,
        signal_epoch, NUM_CORES: tl.constexpr, LOCAL_RANK, WORLD_SIZE: tl.constexpr,
        EXPERTS_PER_RANK: tl.constexpr, MAX_WAVES: tl.constexpr, HIDDEN: tl.constexpr,
        BLOCK_M: tl.constexpr, WAVE_WINDOWS: tl.constexpr,
        pipeline_signal_u64_ptr=None, fc2_wave_start=None,
        TIMING: tl.constexpr = False, dummy=None,
        RETURN_CHUNK_ELEMENTS: tl.constexpr = 32 * 1024 * 1024):
    completion_base: tl.constexpr = MAX_WAVES * NUM_CORES
    checked_base: tl.constexpr = MAX_WAVES * (2 * NUM_CORES + WORLD_SIZE)
    payload_base: tl.constexpr = checked_base + min(2 * NUM_CORES, WORLD_SIZE)
    rows_per_chunk: tl.constexpr = max(1, RETURN_CHUNK_ELEMENTS // HIDDEN)
    max_chunks: tl.constexpr = triton.cdiv(WAVE_WINDOWS * BLOCK_M, rows_per_chunk)
    worker = worker.to(tl.int32)
    ready = dl.wait(
        pipeline_signal_ptr + (completion_base + wave * NUM_CORES) * 16,
        NUM_CORES, 'gpu', 'acquire', waitValue=signal_epoch)
    fc2_wave_end = None
    if TIMING:
        fc2_wave_end = _sys_cnt_tick(dummy)
    wave_fc2 = dl.consume_token(fc2_output_ptr, ready)
    task_begin, task_end = _return_task_range(
        wave_task_offsets_ptr, LOCAL_RANK, wave, MAX_WAVES)
    local_lanes_max: tl.constexpr = triton.cdiv(max(2 * NUM_CORES, WORLD_SIZE), WORLD_SIZE)
    local_base: tl.constexpr = payload_base + WORLD_SIZE * EXPERTS_PER_RANK * MAX_WAVES * max_chunks
    total_return_units: tl.constexpr = max(2 * NUM_CORES, WORLD_SIZE)
    for unit in range(worker, total_return_units, 2 * NUM_CORES):
        if unit % WORLD_SIZE == LOCAL_RANK:
            lane = unit // WORLD_SIZE
            lanes = tl.cdiv(total_return_units - LOCAL_RANK, WORLD_SIZE)
            for task in range(task_begin, task_end):
                expert, begin, end, expert_offset, _ = _return_load_task(
                    wave_tasks_ptr, LOCAL_RANK, task, EXPERTS_PER_RANK, MAX_WAVES)
                if begin < end:
                    seg_row = recv_seg_starts_ptr + expert * (WORLD_SIZE + 1)
                    source_begin = tl.load(seg_row + LOCAL_RANK)
                    source_end = tl.load(seg_row + LOCAL_RANK + 1)
                    overlap_begin = tl.maximum(begin, source_begin)
                    overlap_rows = tl.maximum(tl.minimum(end, source_end) - overlap_begin, 0)
                    if overlap_rows > 0:
                        destination_start = tl.load(
                            pull_tile_dst_start_ptr + expert * WORLD_SIZE + LOCAL_RANK)
                        source_row = expert_offset.to(tl.int64) + overlap_begin
                        destination_row = destination_start.to(tl.int64) + overlap_begin - source_begin
                        for chunk in range(tl.cdiv(overlap_rows, rows_per_chunk)):
                            row_offset = chunk * rows_per_chunk
                            chunk_rows = tl.minimum(rows_per_chunk, overlap_rows - row_offset)
                            part_begin = chunk_rows * lane // lanes
                            part_end = chunk_rows * (lane + 1) // lanes
                            if part_begin < part_end:
                                _return_rows_local(combine_buf_ptr, wave_fc2,
                                    source_row + row_offset + part_begin,
                                    destination_row + row_offset + part_begin,
                                    part_end - part_begin, HIDDEN)
                            slot = (local_base + ((expert * MAX_WAVES + wave)
                                    * max_chunks + chunk) * local_lanes_max + lane)
                            _local_fence()
                            libshmem_device.signal_op(
                                pipeline_signal_ptr + slot * 16, signal_epoch,
                                libshmem_device.ACLSHMEM_SIGNAL_SET, LOCAL_RANK)
    if worker % 2 == 1:
        for source in range(worker // 2, WORLD_SIZE, NUM_CORES):
            if source != LOCAL_RANK:
                for task in range(task_begin, task_end):
                    expert, begin, end, expert_offset, _ = _return_load_task(
                        wave_tasks_ptr, LOCAL_RANK, task, EXPERTS_PER_RANK, MAX_WAVES)
                    if begin < end:
                        seg_row = recv_seg_starts_ptr + expert * (WORLD_SIZE + 1)
                        source_begin = tl.load(seg_row + source)
                        source_end = tl.load(seg_row + source + 1)
                        overlap_begin = tl.maximum(begin, source_begin)
                        overlap_rows = tl.maximum(tl.minimum(end, source_end) - overlap_begin, 0)
                        if overlap_rows > 0:
                            destination_start = tl.load(
                                pull_tile_dst_start_ptr + expert * WORLD_SIZE + source)
                            source_row = expert_offset.to(tl.int64) + overlap_begin
                            destination_row = destination_start.to(tl.int64) + overlap_begin - source_begin
                            for chunk in range(tl.cdiv(overlap_rows, rows_per_chunk)):
                                row_offset = chunk * rows_per_chunk
                                chunk_rows = tl.minimum(rows_per_chunk, overlap_rows - row_offset)
                                slot = (payload_base
                                        + ((LOCAL_RANK * EXPERTS_PER_RANK + expert) * MAX_WAVES
                                           + wave) * max_chunks + chunk)
                                _udma_put_signal_nbi(
                                    combine_buf_ptr + (destination_row + row_offset) * HIDDEN,
                                    wave_fc2 + (source_row + row_offset) * HIDDEN,
                                    chunk_rows * HIDDEN, pipeline_signal_u64_ptr + slot * 8,
                                    signal_epoch.to(tl.uint64), source)
    if TIMING:
        return fc2_wave_end


@triton.jit
def _wait_dynamic_wave_returns_udma(
        worker, local_counts_ptr, send_bucket_dst_starts_ptr, pipeline_signal_ptr,
        wave_task_offsets_ptr, wave_tasks_ptr, signal_epoch,
        NUM_CORES: tl.constexpr, LOCAL_RANK, WORLD_SIZE: tl.constexpr,
        EXPERTS_PER_RANK: tl.constexpr, MAX_WAVES: tl.constexpr,
        HIDDEN: tl.constexpr, BLOCK_M: tl.constexpr, WAVE_WINDOWS: tl.constexpr,
        RETURN_CHUNK_ELEMENTS: tl.constexpr = 32 * 1024 * 1024):
    checked_base: tl.constexpr = MAX_WAVES * (2 * NUM_CORES + WORLD_SIZE)
    CHECKERS: tl.constexpr = min(2 * NUM_CORES, WORLD_SIZE)
    payload_base: tl.constexpr = checked_base + CHECKERS
    rows_per_chunk: tl.constexpr = max(1, RETURN_CHUNK_ELEMENTS // HIDDEN)
    max_chunks: tl.constexpr = triton.cdiv(WAVE_WINDOWS * BLOCK_M, rows_per_chunk)
    local_lanes_max: tl.constexpr = triton.cdiv(max(2 * NUM_CORES, WORLD_SIZE), WORLD_SIZE)
    local_base: tl.constexpr = payload_base + WORLD_SIZE * EXPERTS_PER_RANK * MAX_WAVES * max_chunks
    if worker < CHECKERS:
        ready = 0
        for destination in range(worker, WORLD_SIZE, CHECKERS):
            for wave in range(MAX_WAVES):
                task_begin, task_end = _return_task_range(
                    wave_task_offsets_ptr, destination, wave, MAX_WAVES)
                for task in range(task_begin, task_end):
                    expert, begin, end, expert_offset, _ = _return_load_task(
                        wave_tasks_ptr, destination, task, EXPERTS_PER_RANK, MAX_WAVES)
                    if begin < end:
                        bucket = destination * EXPERTS_PER_RANK + expert
                        source_begin = tl.load(send_bucket_dst_starts_ptr + bucket) - expert_offset
                        source_rows = tl.load(local_counts_ptr + bucket)
                        overlap_rows = tl.maximum(
                            tl.minimum(end, source_begin + source_rows)
                            - tl.maximum(begin, source_begin), 0)
                        if overlap_rows > 0:
                            if destination == LOCAL_RANK:
                                lanes = tl.cdiv(max(2 * NUM_CORES, WORLD_SIZE) - LOCAL_RANK, WORLD_SIZE)
                                for chunk in range(tl.cdiv(overlap_rows, rows_per_chunk)):
                                    slot = (local_base + ((expert * MAX_WAVES + wave)
                                            * max_chunks + chunk) * local_lanes_max)
                                    ready += dl.wait(pipeline_signal_ptr + slot * 16, lanes,
                                        'gpu', 'acquire', waitValue=signal_epoch)
                            else:
                                slot = (payload_base
                                        + ((destination * EXPERTS_PER_RANK + expert) * MAX_WAVES
                                           + wave) * max_chunks)
                                ready += dl.wait(pipeline_signal_ptr + slot * 16,
                                    tl.cdiv(overlap_rows, rows_per_chunk),
                                    'gpu', 'acquire', waitValue=signal_epoch)
        checked_signals = dl.consume_token(pipeline_signal_ptr, ready)
        _local_fence()
        libshmem_device.signal_op(checked_signals + (checked_base + worker) * 16,
            signal_epoch, libshmem_device.ACLSHMEM_SIGNAL_SET, LOCAL_RANK)
    return dl.wait(pipeline_signal_ptr + checked_base * 16, CHECKERS,
                   'gpu', 'acquire', waitValue=signal_epoch)
