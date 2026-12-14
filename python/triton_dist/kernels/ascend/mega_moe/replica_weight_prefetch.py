# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
'Owner-push ACLSHMEM transport for MoonEP replica expert weights.'

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device

from .local_fence import local_fence as _local_fence

from .udma import (
    udma_put_nbi as _udma_put_nbi,
    udma_put_signal_nbi as _udma_put_signal_nbi,
    udma_quiet as _udma_quiet,
)


@triton.jit
def _kernel_compact_local_replica_descriptors(
    experts_to_copy_ptr,
    descriptor_ids_ptr,
    LOCAL_RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    EXPERTS_PER_RANK: tl.constexpr,
):
    """Build the owner-local remote descriptor list in slot-major order."""
    destination_rank = tl.arange(0, WORLD_SIZE)
    write_count = 0
    with al.scope(core_mode="vector", disable_auto_sync=True):
        for replica_slot in range(0, EXPERTS_PER_RANK):
            descriptor = destination_rank * EXPERTS_PER_RANK + replica_slot
            global_expert = tl.load(experts_to_copy_ptr + descriptor)
            valid = (
                (global_expert >= 0)
                & (global_expert < WORLD_SIZE * EXPERTS_PER_RANK)
                & (global_expert // EXPERTS_PER_RANK == LOCAL_RANK)
                & (destination_rank != LOCAL_RANK)
            )
            prefix = tl.cumsum(valid.to(tl.int32), axis=0) - valid.to(tl.int32)
            tl.store(
                descriptor_ids_ptr + write_count + prefix,
                descriptor,
                mask=valid,
            )
            write_count += tl.sum(valid.to(tl.int32), axis=0)


@triton.jit
def _push_one_replica_weight_chunk(
    local_weight_ptr,
    replica_weight_ptr,
    source_base,
    destination_base,
    destination_rank,
    chunk_id,
    WEIGHT_ELEMENTS_PER_EXPERT: tl.constexpr,
    CHUNK_ELEMENTS: tl.constexpr,
):
    """Issue one independently schedulable RMA chunk."""
    chunk_start = chunk_id * CHUNK_ELEMENTS
    chunk_elements = tl.minimum(
        CHUNK_ELEMENTS,
        WEIGHT_ELEMENTS_PER_EXPERT - chunk_start,
    )
    destination = replica_weight_ptr + destination_base + chunk_start
    source = local_weight_ptr + source_base + chunk_start
    libshmem_device.putmem(
        destination,
        source,
        chunk_elements * 2,
        destination_rank,
    )


@triton.jit
def _push_one_replica_weight(
    local_weight_ptr,
    replica_weight_ptr,
    source_base,
    destination_base,
    destination_rank,
    WEIGHT_ELEMENTS_PER_EXPERT: tl.constexpr,
    CHUNK_ELEMENTS: tl.constexpr,
    NUM_WEIGHT_CHUNKS: tl.constexpr,
):
    """Issue every RMA chunk for one replica descriptor."""
    for chunk_id in tl.static_range(0, NUM_WEIGHT_CHUNKS):
        _push_one_replica_weight_chunk(
            local_weight_ptr,
            replica_weight_ptr,
            source_base,
            destination_base,
            destination_rank,
            chunk_id,
            WEIGHT_ELEMENTS_PER_EXPERT,
            CHUNK_ELEMENTS,
        )


@triton.jit
def _push_compact_replica_weight_descriptor(
    descriptor_ordinal,
    local_weight_ptr,
    replica_weight_ptr,
    experts_to_copy_ptr,
    descriptor_ids_ptr,
    ready_mem_ptr,
    signal_epoch,
    LOCAL_RANK: tl.constexpr,
    EXPERTS_PER_RANK: tl.constexpr,
    WEIGHT_ELEMENTS_PER_EXPERT: tl.constexpr,
    CHUNK_ELEMENTS: tl.constexpr,
    NUM_WEIGHT_CHUNKS: tl.constexpr,
):
    """Push one complete compact descriptor and publish remote readiness."""
    descriptor = tl.load(descriptor_ids_ptr + descriptor_ordinal)
    destination_rank = descriptor // EXPERTS_PER_RANK
    replica_slot = descriptor % EXPERTS_PER_RANK
    global_expert = tl.load(experts_to_copy_ptr + descriptor)
    home_slot = global_expert % EXPERTS_PER_RANK
    source_base = home_slot.to(tl.int64) * WEIGHT_ELEMENTS_PER_EXPERT
    destination_base = replica_slot.to(tl.int64) * WEIGHT_ELEMENTS_PER_EXPERT
    _push_one_replica_weight(
        local_weight_ptr,
        replica_weight_ptr,
        source_base,
        destination_base,
        destination_rank,
        WEIGHT_ELEMENTS_PER_EXPERT,
        CHUNK_ELEMENTS,
        NUM_WEIGHT_CHUNKS,
    )
    _local_fence()
    libshmem_device.signal_op(
        ready_mem_ptr + replica_slot * 16,
        signal_epoch,
        libshmem_device.ACLSHMEM_SIGNAL_SET,
        destination_rank,
    )


@triton.jit
def _push_compact_replica_weight_descriptors(
    pid,
    num_programs: tl.constexpr,
    local_weight_ptr,
    replica_weight_ptr,
    experts_to_copy_ptr,
    descriptor_ids_ptr,
    descriptor_count,
    ready_mem_ptr,
    signal_epoch,
    LOCAL_RANK: tl.constexpr,
    EXPERTS_PER_RANK: tl.constexpr,
    WEIGHT_ELEMENTS_PER_EXPERT: tl.constexpr,
    CHUNK_ELEMENTS: tl.constexpr,
    NUM_WEIGHT_CHUNKS: tl.constexpr,
):
    """Statically stripe a compact owner-local descriptor list."""
    descriptor_ordinal = pid
    while descriptor_ordinal < descriptor_count:
        _push_compact_replica_weight_descriptor(
            descriptor_ordinal,
            local_weight_ptr,
            replica_weight_ptr,
            experts_to_copy_ptr,
            descriptor_ids_ptr,
            ready_mem_ptr,
            signal_epoch,
            LOCAL_RANK,
            EXPERTS_PER_RANK,
            WEIGHT_ELEMENTS_PER_EXPERT,
            CHUNK_ELEMENTS,
            NUM_WEIGHT_CHUNKS,
        )
        descriptor_ordinal += num_programs


@triton.jit
def _push_compact_replica_weight_descriptors_mte(
        pid,
        num_programs: tl.constexpr,
        local_weight_ptr,
        replica_weight_ptr,
        experts_to_copy_ptr,
        descriptor_ids_ptr,
        descriptor_count,
        ready_mem_ptr,
        signal_epoch,
        LOCAL_RANK: tl.constexpr,
        EXPERTS_PER_RANK: tl.constexpr,
        WEIGHT_ELEMENTS_PER_EXPERT: tl.constexpr,
        CHUNK_ELEMENTS: tl.constexpr,
        NUM_WEIGHT_CHUNKS: tl.constexpr,
):
    'MTE put-with-notify variant (2026-09-20, user direction): prefix'
    descriptor_ordinal = pid
    while descriptor_ordinal < descriptor_count:
        descriptor = tl.load(descriptor_ids_ptr + descriptor_ordinal)
        destination_rank = descriptor // EXPERTS_PER_RANK
        replica_slot = descriptor % EXPERTS_PER_RANK
        global_expert = tl.load(experts_to_copy_ptr + descriptor)
        home_slot = global_expert % EXPERTS_PER_RANK
        source_base = home_slot.to(tl.int64) * WEIGHT_ELEMENTS_PER_EXPERT
        destination_base = replica_slot.to(tl.int64) * WEIGHT_ELEMENTS_PER_EXPERT
        dst = replica_weight_ptr + destination_base
        src = local_weight_ptr + source_base
        for chunk_id in tl.static_range(0, NUM_WEIGHT_CHUNKS - 1):
            offset = chunk_id * CHUNK_ELEMENTS
            libshmem_device.putmem_nbi(
                dst + offset, src + offset, CHUNK_ELEMENTS * 2,
                destination_rank)
        if NUM_WEIGHT_CHUNKS > 1:
            libshmem_device.quiet()
        tail: tl.constexpr = (NUM_WEIGHT_CHUNKS - 1) * CHUNK_ELEMENTS
        libshmem_device.putmem_signal_nbi(
            dst + tail, src + tail,
            (WEIGHT_ELEMENTS_PER_EXPERT - tail) * 2,
            ready_mem_ptr + replica_slot * 16,
            signal_epoch,
            libshmem_device.ACLSHMEM_SIGNAL_SET,
            destination_rank,
        )
        descriptor_ordinal += num_programs


@triton.jit
def _store_remote_panel(dst_ptr, src_ptr, peer,
                        ELEMS: tl.constexpr, BLK: tl.constexpr = 8192):
    'Direct remote stores via dl.symm_at + tl.store (the forward'
    offs = tl.arange(0, BLK)
    remote = dl.symm_at(dst_ptr, peer)
    for c in range(0, ELEMS, BLK):
        v = tl.load(src_ptr + c + offs)
        tl.store(remote + c + offs, v)


@triton.jit
def _push_compact_replica_weight_descriptors_store(
        pid,
        num_programs: tl.constexpr,
        local_weight_ptr,
        replica_weight_ptr,
        experts_to_copy_ptr,
        descriptor_ids_ptr,
        descriptor_count,
        ready_mem_ptr,
        signal_epoch,
        LOCAL_RANK: tl.constexpr,
        EXPERTS_PER_RANK: tl.constexpr,
        WEIGHT_ELEMENTS_PER_EXPERT: tl.constexpr,
        rb_ptr=None,
):
    'Store-path variant of _push_compact_replica_weight_descriptors'
    descriptor_ordinal = pid
    while descriptor_ordinal < descriptor_count:
        descriptor = tl.load(descriptor_ids_ptr + descriptor_ordinal)
        destination_rank = descriptor // EXPERTS_PER_RANK
        replica_slot = descriptor % EXPERTS_PER_RANK
        global_expert = tl.load(experts_to_copy_ptr + descriptor)
        home_slot = global_expert % EXPERTS_PER_RANK
        source_base = home_slot.to(tl.int64) * WEIGHT_ELEMENTS_PER_EXPERT
        destination_base = replica_slot.to(tl.int64) * WEIGHT_ELEMENTS_PER_EXPERT
        _store_remote_panel(replica_weight_ptr + destination_base,
                            local_weight_ptr + source_base,
                            destination_rank, WEIGHT_ELEMENTS_PER_EXPERT)
        _local_fence()
        libshmem_device.signal_op(
            ready_mem_ptr + replica_slot * 16,
            signal_epoch,
            libshmem_device.ACLSHMEM_SIGNAL_SET,
            destination_rank,
        )
        descriptor_ordinal += num_programs


@triton.jit
def _kernel_replica_repush_store(
        gu_src_ptr, dn_src_ptr,
        replica_gu_ptr, replica_dn_ptr,
        gate_ready_ptr, down_ready_ptr,
        experts_to_copy_ptr, descriptor_ids_ptr, descriptor_count,
        signal_epoch,
        LOCAL_RANK: tl.constexpr,
        EPR: tl.constexpr,
        GU_ELEMS: tl.constexpr, DN_ELEMS: tl.constexpr,
        rb_ptr,
):
    'Standalone re-push kernel (2026-09-20): the plan-A backward re-push'
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    _push_compact_replica_weight_descriptors_store(
        pid, num_programs,
        dn_src_ptr, replica_dn_ptr,
        experts_to_copy_ptr, descriptor_ids_ptr, descriptor_count,
        down_ready_ptr, signal_epoch,
        LOCAL_RANK, EPR, DN_ELEMS, rb_ptr=rb_ptr)
    _push_compact_replica_weight_descriptors_store(
        pid, num_programs,
        gu_src_ptr, replica_gu_ptr,
        experts_to_copy_ptr, descriptor_ids_ptr, descriptor_count,
        gate_ready_ptr, signal_epoch,
        LOCAL_RANK, EPR, GU_ELEMS, rb_ptr=rb_ptr)


@triton.jit(do_not_specialize=["signal_epoch", "submit"])
def _kernel_replica_repush_udma(
        gu_src_ptr, dn_src_ptr,
        replica_gu_ptr, replica_dn_ptr,
        gate_ready_u64_ptr, down_ready_u64_ptr,
        experts_to_copy_ptr, signal_epoch,
        LOCAL_RANK: tl.constexpr, WORLD_SIZE: tl.constexpr,
        EPR: tl.constexpr,
        GU_ELEMS: tl.constexpr, GU_CHUNK: tl.constexpr,
        DN_ELEMS: tl.constexpr, DN_CHUNK: tl.constexpr,
        WAIT_COMPLETION: tl.constexpr = True,
        PANEL_MASK: tl.constexpr = 3,
        DOWN_FIRST_ALL_SLOTS: tl.constexpr = False,
        submit=1):
    'UDMA-panel twin of ``_kernel_replica_repush_store`` (2026-09-22, the'
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    with al.scope(core_mode="vector", disable_auto_sync=True):
        for peer in range(pid, WORLD_SIZE, nprogs):
            if (peer != LOCAL_RANK) & (submit != 0):
                _push_replica_weights_udma_peer(
                    peer, gu_src_ptr, dn_src_ptr,
                    replica_gu_ptr, replica_dn_ptr,
                    gate_ready_u64_ptr, down_ready_u64_ptr,
                    experts_to_copy_ptr, signal_epoch,
                    LOCAL_RANK, EPR, GU_ELEMS, GU_CHUNK, DN_ELEMS, DN_CHUNK,
                    PANEL_MASK=PANEL_MASK, DOWN_FIRST_ALL_SLOTS=DOWN_FIRST_ALL_SLOTS)
                if WAIT_COMPLETION:
                    _udma_quiet(peer)


@triton.jit
def _kernel_replica_weight_prefetch_barrier():
    """Fence all weight puts with the backend-required barrier-sized grid."""
    libshmem_device.barrier_all_vec()


@triton.jit
def _udma_push_panel(destination, source, ready_u64_ptr, epoch, peer,
                     ELEMENTS: tl.constexpr, CHUNK_ELEMENTS: tl.constexpr):
    "One table panel over the peer's QP (fused_moonep.py's _udma_panel):"
    CHUNKS: tl.constexpr = triton.cdiv(ELEMENTS, CHUNK_ELEMENTS)
    for chunk in range(CHUNKS - 1):
        offset = chunk * CHUNK_ELEMENTS
        _udma_put_nbi(destination + offset, source + offset,
                      CHUNK_ELEMENTS, peer)
    if CHUNKS > 1:
        _udma_quiet(peer)
    tail_offset: tl.constexpr = (CHUNKS - 1) * CHUNK_ELEMENTS
    if isinstance(epoch, int):
        epoch_u64 = tl.full([], epoch, tl.uint64)
    else:
        epoch_u64 = epoch.to(tl.uint64)
    _udma_put_signal_nbi(
        destination + tail_offset, source + tail_offset,
        ELEMENTS - tail_offset, ready_u64_ptr, epoch_u64, peer)


@triton.jit
def _push_replica_weights_udma_peer(
        peer,
        gu_src_ptr, dn_src_ptr,
        replica_gu_ptr, replica_dn_ptr,
        gate_ready_u64_ptr, down_ready_u64_ptr,
        experts_to_copy_ptr, signal_epoch,
        LOCAL_RANK: tl.constexpr, EPN: tl.constexpr,
        GU_ELEMS: tl.constexpr, GU_CHUNK: tl.constexpr,
        DN_ELEMS: tl.constexpr, DN_CHUNK: tl.constexpr,
        DOWN_FIRST_ALL_SLOTS: tl.constexpr = False,
        PANEL_MASK: tl.constexpr = 3):
    'Push every expert of mine that `peer` replica-cached (ETC row scan —'
    for panel in tl.static_range(2 if DOWN_FIRST_ALL_SLOTS else 1):
        for slot in range(EPN):
            expert = tl.load(experts_to_copy_ptr + peer * EPN + slot)
            if (expert >= 0) & (expert // EPN == LOCAL_RANK):
                local = (expert % EPN).to(tl.int64)
                if (PANEL_MASK & 1) and (not DOWN_FIRST_ALL_SLOTS or panel == 0):
                    _udma_push_panel(replica_dn_ptr + slot * DN_ELEMS,
                                     dn_src_ptr + local * DN_ELEMS,
                                     down_ready_u64_ptr + slot * 8,
                                     signal_epoch, peer, DN_ELEMS, DN_CHUNK)
                if (PANEL_MASK & 2) and (not DOWN_FIRST_ALL_SLOTS or panel == 1):
                    _udma_push_panel(replica_gu_ptr + slot * GU_ELEMS,
                                     gu_src_ptr + local * GU_ELEMS,
                                     gate_ready_u64_ptr + slot * 8,
                                     signal_epoch, peer, GU_ELEMS, GU_CHUNK)


__all__ = [
    "_kernel_replica_repush_store",
    "_kernel_replica_weight_prefetch_barrier",
]
