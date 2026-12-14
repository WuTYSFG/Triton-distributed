# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Packed token, return and gate-gradient transport for fused backward."""

import triton
import triton.language as tl
from triton.language.extra.cann.extension import sub_vec_id
from triton_dist.language.extra import libshmem_device

from .local_fence import local_fence as _local_fence

from .udma import (
    udma_put_nbi as _put,
    udma_put_signal_nbi as _put_signal,
    udma_quiet as _quiet,
)


def require_backward_token_udma():
    missing = [name for name in ("putmem_nbi_lowlevel", "putmem_signal_nbi_lowlevel",
                                "quiet_lowlevel")
               if not callable(getattr(libshmem_device, name, None))]
    if missing:
        raise RuntimeError(
            "backward token UDMA requires Triton/SHMEM bindings: "
            + ", ".join(missing))


@triton.jit
def _pack_backward_routes(
    worker, workers, input_ptr, stride_m, stride_n, route_ptr, topk,
    packed_ptr, send_starts_ptr, send_counts_ptr,
    H: tl.constexpr, WORLD_SIZE: tl.constexpr, EPR: tl.constexpr,
    BLOCK_M: tl.constexpr = 64, BLOCK_N: tl.constexpr = 1024,
):
    'Materialize send order from unexpanded [tokens,H], including strided dy.'
    last: tl.constexpr = WORLD_SIZE * EPR - 1
    send_rows = tl.load(send_starts_ptr + last) + tl.load(send_counts_ptr + last)
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    for begin in range(worker * BLOCK_M, send_rows, workers * BLOCK_M):
        send = (begin + rows).to(tl.int64)
        valid = send < send_rows
        route = tl.load(route_ptr + send, mask=valid, other=0).to(tl.int64)
        source = route // topk
        for column in range(0, H, BLOCK_N):
            cc = column + cols
            mask = valid[:, None] & (cc[None, :] < H)
            values = tl.load(
                input_ptr + source[:, None] * stride_m + cc[None, :] * stride_n,
                mask=mask, other=0.0)
            tl.store(packed_ptr + send[:, None] * H + cc[None, :], values, mask=mask)
    _local_fence()


@triton.jit
def _copy_backward_self_tiles(
    worker, workers, packed_ptr, receive_ptr, signal_ptr,
    send_starts_ptr, send_counts_ptr, send_dst_starts_ptr, epoch,
    H: tl.constexpr, EPR: tl.constexpr, LOCAL_RANK: tl.constexpr,
    MAX_TILES: tl.constexpr, SIGNAL_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr = 64, BLOCK_N: tl.constexpr = 1024,
):
    'Local delivery uses all workers even when the remote QP has one issuer.'
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    for expert in range(EPR):
        task = LOCAL_RANK * EPR + expert
        start = tl.load(send_starts_ptr + task).to(tl.int64)
        count = tl.load(send_counts_ptr + task)
        destination = tl.load(send_dst_starts_ptr + task).to(tl.int64)
        for tile in range(worker, tl.cdiv(count, BLOCK_M), workers):
            offsets = tile * BLOCK_M + rows
            valid = offsets < count
            for column in range(0, H, BLOCK_N):
                cc = column + cols
                mask = valid[:, None] & (cc[None, :] < H)
                values = tl.load(
                    packed_ptr + (start + offsets[:, None]) * H + cc[None, :],
                    mask=mask, other=0.0)
                tl.store(
                    receive_ptr + (destination + offsets[:, None]) * H + cc[None, :],
                    values, mask=mask)
            _local_fence()
            if SIGNAL_TILES:
                slot = (LOCAL_RANK * EPR + expert) * MAX_TILES + tile
                libshmem_device.signal_op(
                    signal_ptr + slot * 16, epoch,
                    libshmem_device.ACLSHMEM_SIGNAL_SET, LOCAL_RANK)


@triton.jit
def _push_backward_packed_tiles(
    pid, ncores, packed_ptr, receive_ptr, signal_u64_ptr,
    send_starts_ptr, send_counts_ptr, send_dst_starts_ptr, epoch,
    H: tl.constexpr, WORLD_SIZE: tl.constexpr, EPR: tl.constexpr,
    LOCAL_RANK: tl.constexpr, MAX_TILES: tl.constexpr,
    SIGNAL_TILES: tl.constexpr, DRAIN: tl.constexpr,
    BLOCK_M: tl.constexpr = 64,
):
    'Call only from Vector subcore 1, also the P1 weight/quiet owner.'
    if SIGNAL_TILES:
        if isinstance(epoch, int):
            epoch_u64 = tl.full([], epoch, tl.uint64)
        else:
            epoch_u64 = epoch.to(tl.uint64)
    for peer in range(pid, WORLD_SIZE, ncores):
        if peer != LOCAL_RANK:
            for expert in range(EPR):
                task = peer * EPR + expert
                start = tl.load(send_starts_ptr + task).to(tl.int64)
                count = tl.load(send_counts_ptr + task)
                destination = tl.load(send_dst_starts_ptr + task).to(tl.int64)
                for tile in range(tl.cdiv(count, BLOCK_M)):
                    offset = tile * BLOCK_M
                    rows = tl.minimum(BLOCK_M, count - offset)
                    source = packed_ptr + (start + offset) * H
                    target = receive_ptr + (destination + offset) * H
                    if SIGNAL_TILES:
                        slot = (LOCAL_RANK * EPR + expert) * MAX_TILES + tile
                        _put_signal(target, source, rows * H,
                                    signal_u64_ptr + slot * 8, epoch_u64, peer)
                    else:
                        _put(target, source, rows * H, peer)
            if DRAIN:
                _quiet(peer)


@triton.jit
def _deliver_backward_packed_tiles(
    pid, ncores, packed_ptr, receive_ptr, signal_ptr, signal_u64_ptr,
    send_starts_ptr, send_counts_ptr, send_dst_starts_ptr, epoch,
    H: tl.constexpr, WORLD_SIZE: tl.constexpr, EPR: tl.constexpr,
    LOCAL_RANK: tl.constexpr, MAX_TILES: tl.constexpr,
    SIGNAL_TILES: tl.constexpr, DRAIN: tl.constexpr,
    BLOCK_M: tl.constexpr = 64, BLOCK_N: tl.constexpr = 1024,
):
    _copy_backward_self_tiles(
        pid * 2 + sub_vec_id(), ncores * 2,
        packed_ptr, receive_ptr, signal_ptr,
        send_starts_ptr, send_counts_ptr, send_dst_starts_ptr, epoch,
        H, EPR, LOCAL_RANK, MAX_TILES, SIGNAL_TILES, BLOCK_M, BLOCK_N)
    if sub_vec_id() == 1:
        _push_backward_packed_tiles(
            pid, ncores, packed_ptr, receive_ptr, signal_u64_ptr,
            send_starts_ptr, send_counts_ptr, send_dst_starts_ptr, epoch,
            H, WORLD_SIZE, EPR, LOCAL_RANK, MAX_TILES,
            SIGNAL_TILES, DRAIN, BLOCK_M)



GATE_PAD = 8


@triton.jit
def _store_gate_grad(padded_gate_ptr, value):
    """Pack all FP32 bits into two BF16 storage slots, without rounding."""
    bits = value.to(tl.float32).to(tl.uint32, bitcast=True)
    low = (bits & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    high = (bits >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    tl.store(padded_gate_ptr, low)
    tl.store(padded_gate_ptr + 1, high)


@triton.jit
def _load_gate_grad(padded_gate_ptr):
    """Unpack a BF16 slot pair into the original FP32 value."""
    low = tl.load(padded_gate_ptr).to(tl.uint16, bitcast=True).to(tl.uint32)
    high = tl.load(padded_gate_ptr + 1).to(tl.uint16, bitcast=True).to(tl.uint32)
    return ((high << 16) | low).to(tl.float32, bitcast=True)


@triton.jit
def _backward_return_segment(expert, peer, counts_ptr, expert_offsets_ptr,
                             WORLD: tl.constexpr, EPR: tl.constexpr,
                             seg_starts_ptr=None, COMPACT: tl.constexpr = False):
    if COMPACT:
        begin = tl.load(seg_starts_ptr + expert * (WORLD + 1) + peer)
        end = tl.load(seg_starts_ptr + expert * (WORLD + 1) + peer + 1)
        return tl.load(expert_offsets_ptr + expert) + begin, end - begin
    prefix = 0
    for source in range(peer):
        prefix += tl.load(counts_ptr + source * EPR + expert)
    start = tl.load(expert_offsets_ptr + expert) + prefix
    rows = tl.load(counts_ptr + peer * EPR + expert)
    return start, rows


@triton.jit
def _pack_backward_return_gates(worker, workers, packet_ptr, gate_ptr, rows,
                                HIDDEN: tl.constexpr, GATE_PAD: tl.constexpr):
    for row in range(worker, rows, workers):
        destination = packet_ptr + row.to(tl.int64) * (HIDDEN + GATE_PAD) + HIDDEN
        _store_gate_grad(destination, tl.load(gate_ptr + row))


@triton.jit
def _copy_backward_return_self(worker, workers, packet_ptr, combine_ptr,
                               counts_ptr, expert_offsets_ptr, write_offsets_ptr,
                               LOCAL_RANK: tl.constexpr, WORLD: tl.constexpr,
                               EPR: tl.constexpr, ROW_STRIDE: tl.constexpr,
                               COPY_ELEMENTS: tl.constexpr = 8192,
                               seg_starts_ptr=None, COMPACT: tl.constexpr = False):
    lanes = tl.arange(0, COPY_ELEMENTS)
    for expert in range(EPR):
        start, rows = _backward_return_segment(
            expert, LOCAL_RANK, counts_ptr, expert_offsets_ptr, WORLD, EPR,
            seg_starts_ptr, COMPACT)
        if rows > 0:
            destination_index = expert * WORLD + LOCAL_RANK if COMPACT else start
            destination = tl.load(write_offsets_ptr + destination_index).to(tl.int64)
            elements = rows * ROW_STRIDE
            for begin in range(worker * COPY_ELEMENTS, elements, workers * COPY_ELEMENTS):
                offsets = begin + lanes
                valid = offsets < elements
                values = tl.load(packet_ptr + start.to(tl.int64) * ROW_STRIDE + offsets,
                                 mask=valid, other=0)
                tl.store(combine_ptr + destination * ROW_STRIDE + offsets, values, mask=valid)


@triton.jit
def _put_backward_return_peers(pid, cores, packet_ptr, combine_ptr,
                               counts_ptr, expert_offsets_ptr, write_offsets_ptr,
                               LOCAL_RANK: tl.constexpr, WORLD: tl.constexpr,
                               EPR: tl.constexpr, ROW_STRIDE: tl.constexpr,
                               CHUNK_ELEMENTS: tl.constexpr = 32 * 1024 * 1024,
                               seg_starts_ptr=None, COMPACT: tl.constexpr = False):
    rows_per_chunk: tl.constexpr = max(1, CHUNK_ELEMENTS // ROW_STRIDE)
    for peer in range(pid, WORLD, cores):
        if peer != LOCAL_RANK:
            for expert in range(EPR):
                start, rows = _backward_return_segment(
                    expert, peer, counts_ptr, expert_offsets_ptr, WORLD, EPR,
                    seg_starts_ptr, COMPACT)
                if rows > 0:
                    destination_index = expert * WORLD + peer if COMPACT else start
                    destination = tl.load(write_offsets_ptr + destination_index).to(tl.int64)
                    for offset in range(0, rows, rows_per_chunk):
                        count = tl.minimum(rows_per_chunk, rows - offset)
                        _put(combine_ptr + (destination + offset) * ROW_STRIDE,
                             packet_ptr + (start.to(tl.int64) + offset) * ROW_STRIDE,
                             count * ROW_STRIDE, peer)
            _quiet(peer)
