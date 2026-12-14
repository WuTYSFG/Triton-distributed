# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
'Device-side MoonEP B.0-B.3 planning for Mega-MoE routing.'

import triton
import triton.language as tl


@triton.jit
def _kernel_moonep_b0_b1(
    tpe_all_ptr,
    expert_count_ptr,
    transfers_ptr,
    allocation_ptr,
    R: tl.constexpr,
    E: tl.constexpr,
    EPN: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Build MoonEP global counts and the B.1 transfer matrix."""
    offs_r = tl.arange(0, R)
    source_lanes = tl.arange(0, triton.next_power_of_2(R))
    safe_sources = tl.minimum(source_lanes, R - 1)
    prior_mask = source_lanes[:, None] < R

    group_tokens = tl.zeros((R,), dtype=tl.int64)
    for e0 in tl.static_range(0, E, BLOCK_E):
        offs_e = e0 + tl.arange(0, BLOCK_E)
        counts = tl.load(
            tpe_all_ptr
            + safe_sources[:, None] * ROW_STRIDE
            + offs_e[None, :],
            mask=prior_mask,
            other=0,
        )
        expert_count = tl.sum(counts, 0).to(tl.int64)
        tl.store(expert_count_ptr + offs_e, expert_count)
        home = offs_e // EPN
        group_tokens += tl.sum(
            (offs_r[:, None] == home[None, :]).to(tl.int64) * expert_count[None, :],
            axis=1,
        )
    capacity = tl.load(tpe_all_ptr + E).to(tl.int64)

    balance = group_tokens - capacity
    donor = tl.full((R,), -1, tl.int32)
    incoming = tl.zeros((R,), tl.int64)
    for _ in tl.static_range(R - 1):
        largest = tl.max(balance, axis=0)
        smallest = tl.min(balance, axis=0)
        step = (largest > 0) & (smallest < 0)
        source = tl.argmax(balance, axis=0, tie_break_left=True)
        destination = tl.argmin(balance, axis=0, tie_break_left=True)
        moved = step.to(tl.int64) * (-smallest)
        is_source = (offs_r == source).to(tl.int32)
        is_destination = (offs_r == destination).to(tl.int32)
        balance = balance - is_source * moved + is_destination * moved
        hit = (step & (offs_r == destination)).to(tl.int32)
        donor = donor + hit * (source - donor)
        incoming = incoming + hit * moved
    row_tile: tl.constexpr = min(32, triton.next_power_of_2(R))
    for r0 in range(0, R, row_tile):
        rows = r0 + tl.arange(0, row_tile)
        values = (rows[:, None] == donor[None, :]).to(tl.int64) * incoming[None, :]
        tl.store(transfers_ptr + rows[:, None] * R + offs_r[None, :], values)


@triton.jit
def _moonep_b2_home(
        home,
        expert_count_ptr,
        transfers_ptr,
        allocation_ptr,
        R: tl.constexpr,
        E: tl.constexpr,
        EPN: tl.constexpr,
        BLE: tl.constexpr,
):
    'Cut one home group for ``home`` according to MoonEP B.2.'
    offs_r = tl.arange(0, R)
    offs_le = tl.arange(0, BLE)
    valid_le = offs_le < EPN
    expert_ids = home * EPN + offs_le
    initial_counts = tl.load(
        expert_count_ptr + expert_ids,
        mask=valid_le & (expert_ids < E),
        other=0,
    )
    per_dest = (offs_r[:, None] == home).to(tl.int64) * initial_counts[None, :]
    if R > 1:
        quotas = tl.load(transfers_ptr + home * R + offs_r)
        remaining = initial_counts
        for _ in tl.static_range(R + EPN):
            largest_quota = tl.max(quotas, axis=0)
            largest_remaining = tl.max(remaining, axis=0)
            step = (largest_quota > 0) & (largest_remaining > 0)
            destination = tl.min(
                tl.where(quotas == largest_quota, offs_r, R), axis=0
            )
            local_expert = tl.min(
                tl.where(remaining == largest_remaining, offs_le, BLE),
                axis=0,
            )
            moved = step.to(tl.int64) * tl.minimum(largest_quota, largest_remaining)
            dst_mask = (offs_r == destination).to(tl.int64)
            expert_mask = (offs_le == local_expert).to(tl.int64)
            quotas = quotas - dst_mask * moved
            per_dest = per_dest + dst_mask[:, None] * expert_mask[None, :] * moved
            remaining = remaining - expert_mask * moved
            per_dest = per_dest + (offs_r[:, None] == home).to(tl.int64) * (
                remaining[None, :] - per_dest
            )
    tl.store(
        allocation_ptr
        + offs_r[:, None] * E
        + expert_ids[None, :],
        per_dest,
        mask=valid_le[None, :] & (expert_ids[None, :] < E),
    )


@triton.jit
def _kernel_moonep_b2(
        expert_count_ptr,
        transfers_ptr,
        allocation_ptr,
        R: tl.constexpr,
        E: tl.constexpr,
        EPN: tl.constexpr,
        BLE: tl.constexpr,
):
    """Grid entry: one home group per program (multi-kernel launch)."""
    _moonep_b2_home(
        tl.program_id(axis=0),
        expert_count_ptr,
        transfers_ptr,
        allocation_ptr,
        R,
        E,
        EPN,
        BLE,
    )


@triton.jit
def _kernel_moonep_alloc_cumsum(
    allocation_ptr,
    alloc_cumsum_ptr,
    R: tl.constexpr,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Transpose the inclusive destination prefix into Mega's [E,R]."""
    offs_e = tl.program_id(axis=0) * BLOCK_E + tl.arange(0, BLOCK_E)
    valid_e = offs_e < E
    BLOCK_R: tl.constexpr = triton.next_power_of_2(R)
    destinations = tl.arange(0, BLOCK_R)
    valid_destinations = destinations < R
    safe_destinations = tl.minimum(destinations, R - 1)
    valid = valid_destinations[:, None] & valid_e[None, :]
    allocation = tl.load(
        allocation_ptr + safe_destinations[:, None] * E + offs_e[None, :],
        mask=valid,
        other=0,
    )
    prefix = tl.cumsum(allocation, axis=0)
    tl.store(
        alloc_cumsum_ptr + offs_e[None, :] * R + destinations[:, None],
        prefix.to(tl.int32),
        mask=valid,
    )


@triton.jit
def _moonep_b3_destination(
        destination,
        allocation_ptr,
        experts_to_copy_ptr,
        inverse_ptr,
        replica_counts_ptr,
        R: tl.constexpr,
        E: tl.constexpr,
        BE: tl.constexpr,
        EPN: tl.constexpr,
        B: tl.constexpr,
):
    'Select remote experts and build ETC plus its inverse in one pass.'
    offs_e = tl.arange(0, BE)
    valid_e = offs_e < E
    is_home = (offs_e >= destination * EPN) & (
        offs_e < (destination + 1) * EPN
    )
    remote_counts = tl.load(
        allocation_ptr + destination * E + offs_e,
        mask=valid_e & ~is_home,
        other=0,
    )
    replica_count = tl.sum((remote_counts > 0).to(tl.int32), axis=0)
    tl.store(replica_counts_ptr + destination, replica_count)

    key_base: tl.constexpr = E + 1
    keys = (remote_counts > 0).to(tl.int64) * (remote_counts * key_base + offs_e + 1) - 1
    slot_of = tl.full((BE,), -1, tl.int32)
    for slot in range(B):
        best = tl.max(keys, axis=0)
        top = tl.argmax(keys, axis=0)
        expert = tl.where(best >= 0, top, -1)
        tl.store(
            experts_to_copy_ptr + destination * B + slot,
            expert.to(tl.int32),
        )
        hit = ((offs_e == top) & (best >= 0)).to(tl.int64)
        slot_of = slot_of + hit.to(tl.int32) * (slot - slot_of)
        keys = keys - hit * (keys + 1)
    tl.store(
        inverse_ptr + destination * E + offs_e,
        slot_of,
        mask=valid_e,
    )


@triton.jit
def _kernel_moonep_b3(
        allocation_ptr,
        experts_to_copy_ptr,
        inverse_ptr,
        replica_counts_ptr,
        R: tl.constexpr,
        E: tl.constexpr,
        BE: tl.constexpr,
        EPN: tl.constexpr,
        B: tl.constexpr,
):
    """Grid entry: one destination per program (multi-kernel launch)."""
    _moonep_b3_destination(
        tl.program_id(axis=0),
        allocation_ptr,
        experts_to_copy_ptr,
        inverse_ptr,
        replica_counts_ptr,
        R,
        E,
        BE,
        EPN,
        B,
    )
