# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
'Owner-pull ACLSHMEM reduction of MoonEP replica expert weight gradients.'

import triton
import triton.language as tl
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device

from .local_fence import local_fence as _local_fence
from .udma import udma_quiet as _udma_quiet


@triton.jit
def _kernel_replica_grad_barrier():
    'Fence replica-gradient RMA with the backend-required barrier-sized grid.'
    libshmem_device.barrier_all_vec()


@triton.jit
def _fused_accumulate_chunk(
    acc_ptr,
    source_ptr,
    home_expert,
    chunk_start,
    count,
    elements_per_expert,
    ACC_BLOCK: tl.constexpr,
):
    'acc[home_expert, chunk_start:] += source[0:count] in fp32, contiguous walk.'
    offsets = tl.arange(0, ACC_BLOCK)
    acc_base = (
        home_expert.to(tl.int64) * elements_per_expert + chunk_start
    )
    for start in range(0, count, ACC_BLOCK):
        local = start + offsets
        mask = local < count
        value = tl.load(source_ptr + local, mask=mask, other=0.0).to(tl.float32)
        acc_offsets = acc_base + local.to(tl.int64)
        accumulated = tl.load(acc_ptr + acc_offsets, mask=mask, other=0.0)
        tl.store(acc_ptr + acc_offsets, accumulated + value, mask=mask)


def launch_replica_grad_barrier(num_programs: int) -> None:
    """Queue one AICore-sized collective fence for the replica grad transport."""
    _kernel_replica_grad_barrier[(num_programs, 1, 1)]()


def zero_consumed_replica_slots(buffers, consumed_slots) -> None:
    'Zero the replica slots this rank sank a gradient into, in both tables.'
    for slot in consumed_slots:
        buffers.gate_up_partial_grad_slots[slot].zero_()
        buffers.down_partial_grad_slots[slot].zero_()


@triton.jit
def _copy_local_grad_chunk(destination, source, count):
    offsets = tl.arange(0, 4096)
    for start in range(0, count, 4096):
        local = start + offsets
        mask = local < count
        values = tl.load(source + local, mask=mask, other=0.0)
        tl.store(destination + local, values, mask=mask)


@triton.jit
def reset_grad_pull_ring(pid, ready_ptr, consumed_ptr, BUFFER_DEPTH: tl.constexpr):
    slots = pid * BUFFER_DEPTH + tl.arange(0, BUFFER_DEPTH)
    tl.store(ready_ptr + 16 * slots, 0)
    tl.store(consumed_ptr + 16 * slots, 0)


@triton.jit
def consume_grad_pull_ring(
    pid, ncores, acc_ptr, staging_ptr, ready_ptr, consumed_ptr,
    home_offsets_ptr, elems,
    HOME_EXPERTS: tl.constexpr, CHUNK: tl.constexpr, BUFFER_DEPTH: tl.constexpr,
    ACC_BLOCK: tl.constexpr, LOCAL_RANK: tl.constexpr,
    PARTS: tl.constexpr = 1, PART: tl.constexpr = 0,
):
    tl.static_assert(PARTS >= 1 and PART >= 0 and PART < PARTS)
    part_elems = elems // PARTS
    chunks = tl.cdiv(part_elems, CHUNK)
    my_chunks = tl.cdiv(tl.maximum(chunks - pid, 0), ncores)
    for home in range(HOME_EXPERTS):
        begin = tl.load(home_offsets_ptr + home)
        end = tl.load(home_offsets_ptr + home + 1)
        descriptors = end - begin
        for wave in range(my_chunks):
            chunk = wave * ncores + pid
            part_offset = chunk * CHUNK
            offset = PART * part_elems + part_offset
            count = tl.minimum(CHUNK, part_elems - part_offset)
            for ordinal in range(descriptors):
                seq = begin * my_chunks + wave * descriptors + ordinal + 1
                cell = pid * BUFFER_DEPTH + (seq - 1) % BUFFER_DEPTH
                token = dl.wait(ready_ptr + 16 * cell, 1, "gpu", "acquire", waitValue=seq)
                row = dl.consume_token(staging_ptr, token) + cell.to(tl.int64) * CHUNK
                _fused_accumulate_chunk(
                    acc_ptr, row, home, offset, count, elems, ACC_BLOCK)
                _local_fence()
                dl.notify(consumed_ptr + 16 * cell, LOCAL_RANK,
                          signal=seq, comm_scope="gpu")


@triton.jit
def produce_grad_pull_ring(
    pid, ncores, source_ptr, staging_ptr, ready_ptr, consumed_ptr,
    desc_peer_ptr, desc_slot_ptr, home_offsets_ptr, elems,
    HOME_EXPERTS: tl.constexpr, CHUNK: tl.constexpr, BUFFER_DEPTH: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
    PARTS: tl.constexpr = 1, PART: tl.constexpr = 0,
):
    tl.static_assert(PARTS >= 1 and PART >= 0 and PART < PARTS)
    part_elems = elems // PARTS
    chunks = tl.cdiv(part_elems, CHUNK)
    for home in range(HOME_EXPERTS):
        begin = tl.load(home_offsets_ptr + home)
        end = tl.load(home_offsets_ptr + home + 1)
        descriptors = end - begin
        for wave in range(tl.cdiv(chunks, ncores)):
            consumers = tl.minimum(ncores, chunks - wave * ncores)
            for descriptor in range(begin, end):
                peer = tl.load(desc_peer_ptr + descriptor)
                if peer % ncores == pid:
                    slot = tl.load(desc_slot_ptr + descriptor)
                    for consumer in range(consumers):
                        my_chunks = tl.cdiv(chunks - consumer, ncores)
                        seq = (begin * my_chunks + wave * descriptors
                               + descriptor - begin + 1)
                        cell = consumer * BUFFER_DEPTH + (seq - 1) % BUFFER_DEPTH
                        row = staging_ptr + cell.to(tl.int64) * CHUNK
                        if seq > BUFFER_DEPTH:
                            token = dl.wait(consumed_ptr + 16 * cell, 1, "gpu", "acquire",
                                            waitValue=seq - BUFFER_DEPTH)
                            row = (dl.consume_token(staging_ptr, token)
                                   + cell.to(tl.int64) * CHUNK)
                        part_offset = (wave * ncores + consumer) * CHUNK
                        offset = PART * part_elems + part_offset
                        count = tl.minimum(CHUNK, part_elems - part_offset)
                        source = source_ptr + slot.to(tl.int64) * elems + offset
                        if peer == LOCAL_RANK:
                            _copy_local_grad_chunk(row, source, count)
                        else:
                            element_bytes: tl.constexpr = source_ptr.dtype.element_ty.primitive_bitwidth // 8
                            libshmem_device.getmem_nbi(row, source, count * element_bytes, peer)
                    if peer != LOCAL_RANK:
                        _udma_quiet(peer)
                    _local_fence()
                    for consumer in range(consumers):
                        my_chunks = tl.cdiv(chunks - consumer, ncores)
                        seq = (begin * my_chunks + wave * descriptors
                               + descriptor - begin + 1)
                        cell = consumer * BUFFER_DEPTH + (seq - 1) % BUFFER_DEPTH
                        dl.notify(ready_ptr + 16 * cell, LOCAL_RANK,
                                  signal=seq, comm_scope="gpu")


__all__ = [
    "launch_replica_grad_barrier",
    "zero_consumed_replica_slots",
]
