# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Improved Single-Kernel BF16 MoE Dispatch (CCU v2 — Expert-Chunked All-Peer Pipeline):
  1. Splits remote packing & unpacking into CHUNKS expert-range waves across ALL R-1 peers:
     Chunk 0 finishes packing in 1/CHUNKS of total pack time and immediately saturates ALL R-1 UB links
     in parallel (~159 GB/s on 4-card 950DT) while AIVs pack remaining chunks and local self tokens.
  2. Unpacks Chunk 0..CHUNKS-2 while later chunks are still transferring on the UB wire.
  3. stages_per_launch=CHUNKS fuses all CHUNKS sub-stages into ONE single pre-launched CCU kernel
     with 2x ping-pong recv_ring (sync_on_start=False, sync_on_complete=False — zero CCU barriers).
  4. Stripes each logical CCU put across two UBC_CTP lanes, balances AIV expert tasks over all
     vector cores, and uses an unmasked path for full BM x BD row tiles.
  5. Auto-enables direct-to-output mode for eligible shapes: a tiny metadata mailbox
     exchanges receiver expert offsets, then CCU writes each expert row segment directly into the
     final output (zero receiver AIV copy and no recv_ring). Oversized expert buckets are split
     into <=256 MiB descriptors; MOE_CCU_DIRECT=0/1 can force either path for A/B tests. Direct
     mailbox slots are bucketed by CHUNKS so a full shape sweep reuses the same registered sidecar.
"""

from __future__ import annotations

import os

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
import triton.language.extra.ccu as ccu
from triton.language.extra.cann.extension import sync_block_all
from triton.language.extra.ccu import READY_STRIDE, CcuContext, CcuPipelinedMailbox
from triton.runtime import driver

import triton_dist.language as dl

FIRST_CHUNK_TARGET_BYTES = 64 * 1024 * 1024
HEAVY_SHAPE_BYTES = 4 * 1024 * 1024 * 1024
DEFAULT_DIRECT_MIN_BYTES = 64 * 1024 * 1024


def _env_int(name, default):
    value = os.environ.get(name)
    return default if value is None or value == "" else int(value)


def _env_flag(name, default):
    value = os.environ.get(name)
    if value is None or value == "":
        return bool(default)
    return value.strip().lower() in ("1", "true", "yes", "on")


def _choose_lanes(expert_count, blocks_per_expert, cores, max_lanes, task_cost=4):
    """Pick lanes by minimizing the slowest core's block plus per-task overhead."""
    expert_count = max(1, int(expert_count))
    blocks_per_expert = max(1, int(blocks_per_expert))
    cores = max(1, int(cores))
    upper = max(1, min(int(max_lanes), blocks_per_expert))
    best = None
    for lanes in range(1, upper + 1):
        loads = [0] * cores
        tasks = [0] * cores
        for expert in range(expert_count):
            for lane in range(lanes):
                blocks = max(0, (blocks_per_expert - 1 - lane) // lanes + 1) if lane < blocks_per_expert else 0
                core = (expert * lanes + lane) % cores
                loads[core] += blocks
                tasks[core] += 1
        score = (max(loads) * task_cost + max(tasks), expert_count * lanes, lanes)
        if best is None or score < best[0]:
            best = (score, lanes)
    return best[1] if best is not None else 1


def _bucket_direct_slots(required_slots, chunks):
    """Keep the common sweep on three registered sidecars to bound CCU microcode use."""
    if chunks == 10 and required_slots <= 8:
        return 8
    if chunks == 10 and required_slots <= 19:
        return 19
    if chunks == 8 and required_slots <= 46:
        return 46
    return required_slots


class MoeDispatchV2Context:
    def __init__(self, n, k, d, e, *, group=None, num_channels=None):
        ctx = CcuContext.get(group)
        self.rank, self.r = ctx.rank, ctx.world_size
        self.n_peers = self.r - 1
        self.group = group
        self.n, self.k, self.d, self.e = n, k, d, e
        self.cores = driver.active.utils.get_aivector_core_num()
        self.stream = torch.npu.current_stream()
        self.call_idx = 0
        cap = n * k
        self.cap = cap
        total_bytes = cap * d * 2

        if total_bytes <= 1024 * 1024 * 1024:
            default_chunks = 10
        else:
            default_chunks = 8
        chunks_env = os.environ.get("MOE_CCU_CHUNKS")
        self.chunks = int(chunks_env) if chunks_env else min(default_chunks, self.e)
        if not 1 <= self.chunks <= max(1, self.e):
            raise ValueError(f"MOE_CCU_CHUNKS must be in [1, {self.e}], got {self.chunks}")
        self.ec = triton.cdiv(self.e, self.chunks)

        self.bm = _env_int("MOE_CCU_BM", 16)
        default_bd = min(2048, triton.next_power_of_2(d))
        self.bd = _env_int("MOE_CCU_BD", default_bd)
        if self.bm <= 0 or (self.bm & (self.bm - 1)) != 0:
            raise ValueError(f"MOE_CCU_BM must be a positive power of two, got {self.bm}")
        if self.bd <= 0 or (self.bd & (self.bd - 1)) != 0:
            raise ValueError(f"MOE_CCU_BD must be a positive power of two, got {self.bd}")
        if self.bm * self.bd > 32768:
            raise ValueError(
                f"MOE_CCU_BM * MOE_CCU_BD must be <= 32768 elements, got {self.bm * self.bd}"
            )

        remote_rows_per_expert = triton.cdiv(cap, self.r * self.e)
        local_rows_per_expert = triton.cdiv(cap, self.e)
        remote_blocks = triton.cdiv(remote_rows_per_expert, self.bm)
        local_blocks = triton.cdiv(local_rows_per_expert, self.bm)
        max_lanes = _env_int("MOE_CCU_MAX_LANES", 64)
        lanes = _env_int("MOE_CCU_LANES", -1)
        local_lanes = _env_int("MOE_CCU_LOCAL_LANES", -1)
        self.lanes = (_choose_lanes(self.ec, remote_blocks, self.cores, max_lanes) if lanes < 0 else lanes)
        self.local_lanes = (_choose_lanes(self.e, local_blocks, self.cores, max_lanes)
                            if local_lanes < 0 else local_lanes)
        if min(self.lanes, self.local_lanes) < 1:
            raise ValueError("MOE_CCU_LANES and MOE_CCU_LOCAL_LANES must be positive")

        self.ubc_links = {}
        if hasattr(ctx.ext, "count_ubc_links"):
            try:
                for peer in ctx.ordered_peers:
                    self.ubc_links[peer] = ctx.ext.count_ubc_links(ctx.hccl_comm, ctx.rank, peer)
            except (AttributeError, RuntimeError, TypeError):
                self.ubc_links = {}
        detected_channels = 2 if not self.ubc_links or min(v[1] for v in self.ubc_links.values()) >= 2 else 1
        channels_env = os.environ.get("MOE_CCU_CHANNELS")
        self.channels = int(channels_env) if channels_env else detected_channels
        if num_channels is not None:
            self.channels = int(num_channels)
        if self.channels not in (1, 2):
            raise ValueError(f"num_channels must be 1 or 2, got {self.channels}")
        self.channels = max(1, min(2, self.channels))
        self.stripe2 = _env_flag("MOE_CCU_STRIPE2", self.channels == 2)
        if self.stripe2:
            if not hasattr(ccu, "ccu_publish_slice_desc"):
                raise RuntimeError("MOE_CCU_STRIPE2 requires triton.language.extra.ccu.ccu_publish_slice_desc")
            self.channels = 2
        self.fast_blocks = _env_flag("MOE_CCU_FAST_BLOCKS", True)
        self.compile_mode = os.environ.get("MOE_CCU_COMPILE_MODE") or None
        self.local_token = _env_flag("MOE_CCU_LOCAL_TOKEN", self.r <= 2)
        default_local_bd = min(2048, triton.next_power_of_2(d))
        self.local_bd = _env_int("MOE_CCU_LOCAL_BD", default_local_bd)
        if self.local_bd <= 0 or (self.local_bd & (self.local_bd - 1)) != 0:
            raise ValueError(f"MOE_CCU_LOCAL_BD must be a positive power of two, got {self.local_bd}")
        if triton.next_power_of_2(k) * self.local_bd > 16384:
            raise ValueError(
                "next_power_of_2(K) * MOE_CCU_LOCAL_BD must be <= 16384 elements, "
                f"got {triton.next_power_of_2(k) * self.local_bd}"
            )
        default_workers = min(self.cores, 16) if total_bytes >= HEAVY_SHAPE_BYTES else self.cores
        self.rest_pack_workers = _env_int("MOE_CCU_REST_PACK_WORKERS", default_workers)
        self.gather_workers = _env_int("MOE_CCU_GATHER_WORKERS", default_workers)
        self.full_pack_chunks = _env_int("MOE_CCU_FULL_PACK_CHUNKS", 0)
        self.gather_full_d = _env_flag("MOE_CCU_GATHER_FULL_D", self.d % self.local_bd == 0)
        if self.gather_full_d and self.d % self.local_bd != 0:
            raise ValueError("MOE_CCU_GATHER_FULL_D requires D to be divisible by MOE_CCU_LOCAL_BD")
        if not 1 <= self.rest_pack_workers <= self.cores:
            raise ValueError(
                f"MOE_CCU_REST_PACK_WORKERS must be in [1, {self.cores}], "
                f"got {self.rest_pack_workers}"
            )
        if not 1 <= self.gather_workers <= self.cores:
            raise ValueError(
                f"MOE_CCU_GATHER_WORKERS must be in [1, {self.cores}], "
                f"got {self.gather_workers}"
            )
        if not 0 <= self.full_pack_chunks <= self.chunks:
            raise ValueError(
                f"MOE_CCU_FULL_PACK_CHUNKS must be in [0, {self.chunks}], "
                f"got {self.full_pack_chunks}"
            )

        expert_bytes = (self.r - 1) * total_bytes / (self.r * self.e)
        default_first_ec = max(1, round(FIRST_CHUNK_TARGET_BYTES / expert_bytes)) if expert_bytes else 0
        if not (
            self.chunks >= 2
            and default_first_ec < self.ec
            and self.e - default_first_ec >= self.chunks - 1
        ):
            default_first_ec = 0
        self.first_ec = _env_int("MOE_CCU_FIRST_EC", default_first_ec)
        if self.first_ec < 0 or self.first_ec >= self.e:
            raise ValueError(f"MOE_CCU_FIRST_EC must be in [0, {self.e - 1}], got {self.first_ec}")
        if self.first_ec and (self.chunks < 2 or self.e - self.first_ec < self.chunks - 1):
            raise ValueError(
                "MOE_CCU_FIRST_EC requires chunks >= 2 and at least one expert per remaining chunk"
            )
        if self.first_ec:
            self.direct_ec = max(self.first_ec, triton.cdiv(self.e - self.first_ec, self.chunks - 1))
        else:
            self.direct_ec = self.ec

        self.meta_cols = max(16, triton.next_power_of_2(self.r * self.e + 1))
        required_direct_slots = max(
            1, triton.cdiv(total_bytes, 256 * 1024 * 1024) + self.direct_ec - 1
        )
        self.direct_slots_required = required_direct_slots
        direct_slot_override = os.environ.get("MOE_CCU_DIRECT_SLOTS")
        direct_slot_override = (
            int(direct_slot_override)
            if direct_slot_override
            else _bucket_direct_slots(required_direct_slots, self.chunks)
        )
        if direct_slot_override < 1:
            raise ValueError(f"MOE_CCU_DIRECT_SLOTS must be positive, got {direct_slot_override}")
        self.direct_slots = max(required_direct_slots, direct_slot_override)
        direct_min_bytes = _env_int("MOE_CCU_DIRECT_MIN_BYTES", DEFAULT_DIRECT_MIN_BYTES)
        direct_setting = os.environ.get("MOE_CCU_DIRECT", "auto").strip().lower()
        self.direct_setting = direct_setting
        if direct_setting in ("auto", ""):
            direct_slices = self.direct_slots * self.n_peers
            direct_wave_cap = ctx._wave_params(direct_slices)[1]
            self.use_direct = direct_slices <= direct_wave_cap and total_bytes >= direct_min_bytes
        elif direct_setting in ("1", "true", "yes", "on", "force"):
            self.use_direct = True
        elif direct_setting in ("0", "false", "no", "off"):
            self.use_direct = False
        else:
            raise ValueError(f"Unsupported MOE_CCU_DIRECT={direct_setting!r}")

        if self.stripe2:
            required_slots = triton.cdiv(total_bytes, 2 * 256 * 1024 * 1024)
        else:
            required_slots = triton.cdiv(total_bytes, 256 * 1024 * 1024)
        required_slots = max(1, required_slots)
        slot_override = _env_int("MOE_CCU_SLOTS", required_slots)
        if slot_override < 1:
            raise ValueError(f"MOE_CCU_SLOTS must be positive, got {slot_override}")
        logical_slots = max(required_slots, slot_override)
        self.slots = 2 * logical_slots if self.stripe2 else logical_slots

        self.send_buf = torch.empty((cap, d), dtype=torch.bfloat16, device=ctx.device)
        self.index = torch.empty(cap, dtype=torch.int64, device=ctx.device)
        self.local_dest = torch.empty(cap, dtype=torch.int64, device=ctx.device)
        self.prefix = torch.empty((3, self.r * e + 1), dtype=torch.int32, device=ctx.device)
        self.meta_send = torch.empty((2, self.meta_cols), dtype=torch.int32, device=ctx.device)
        self.meta_recv = torch.empty((2, self.r, self.meta_cols), dtype=torch.int32, device=ctx.device)

        self.ctx = ctx
        self.num_stages = 2 * self.chunks
        self.meta_mailbox = None
        self.meta_ctrl = torch.empty((2, 8), dtype=torch.int64, device=ctx.device)
        self.meta_ready = torch.empty((2, self.r, 1, 8), dtype=torch.int64, device=ctx.device)
        self.meta_ctrl_stride0 = self.meta_ctrl.stride(0)
        self.meta_ready_stride0 = self.meta_ready.stride(0)
        self.meta_ready_base_word = 72

        self.recv_ring = None
        self.mailbox = None
        self.output_key = None
        if self.use_direct:
            self._init_meta_mailbox()
        self.fast_runner = None

    def _init_meta_mailbox(self):
        if self.meta_mailbox is not None:
            return
        self.meta_mailbox = CcuPipelinedMailbox(
            self.ctx,
            self.meta_send,
            self.meta_recv,
            num_local_slots=1,
            num_stages=2,
            stages_per_launch=1,
            sync_on_start=False,
            sync_on_complete=False,
            num_channels=1,
            publish_ready=True,
        )
        self.meta_ctrl = self.meta_mailbox.ctrl_tensor
        self.meta_ready = self.meta_mailbox.ready_tensor
        self.meta_ctrl_stride0 = self.meta_ctrl.stride(0)
        self.meta_ready_stride0 = self.meta_ready.stride(0)
        self.meta_ready_base_word = self.meta_mailbox.ready_base_word

    def _init_data_mailbox(self, output=None, *, replace=False):
        if self.mailbox is not None and not replace:
            return
        if self.use_direct:
            if output is None:
                raise ValueError("direct-output mailbox requires the output tensor")
            data = output
            local_slots = self.direct_slots
            sync_on_complete = True
            publish_ready = False
        else:
            self.recv_ring = torch.empty(
                (2, self.n_peers * self.cap, self.d), dtype=torch.bfloat16, device=self.ctx.device
            )
            data = self.recv_ring
            local_slots = self.slots
            sync_on_complete = False
            publish_ready = True

        self.mailbox = CcuPipelinedMailbox(
            self.ctx,
            self.send_buf,
            data,
            num_local_slots=local_slots,
            num_stages=self.num_stages,
            stages_per_launch=self.chunks,
            sync_on_start=False,
            sync_on_complete=sync_on_complete,
            num_channels=self.channels,
            publish_ready=publish_ready,
        )
        self.ready_base_word = self.mailbox.ready_base_word
        self.ctrl = self.mailbox.ctrl_tensor
        self.ready = self.mailbox.ready_tensor
        self.ctrl_stride0 = self.ctrl.stride(0)
        self.ready_stride0 = self.ready.stride(0)


@triton.jit
def _make_prefix_v2(
    splits,
    incoming,
    prefix,
    meta_send,
    META_OFF,
    R: tl.constexpr,
    E: tl.constexpr,
    B: tl.constexpr,
    DIRECT: tl.constexpr,
):
    worker = tl.program_id(0)
    if worker < 3:
        i = tl.arange(0, B)
        valid = i < R * E
        if worker == 0:
            counts = tl.load(splits + i, valid, 0)
        elif worker == 1:
            counts = tl.load(incoming + i, valid, 0)
        else:
            j = (i % R) * E + i // R
            counts = tl.load(incoming + j, valid, 0)
        base = prefix + worker * (R * E + 1)
        offsets = tl.cumsum(counts, 0) - counts
        total = tl.sum(counts, 0)
        tl.store(base + i, offsets, valid)
        tl.store(base + R * E, total)
        if DIRECT and worker == 2:
            meta_vals = tl.where(i == R * E, total, offsets)
            tl.store(meta_send + META_OFF + i, meta_vals, i <= R * E)


@triton.jit
def _copy_expert_tile(
    data,
    expert_rows,
    inverse,
    expert_row,
    rank_row,
    start,
    count,
    BM: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    FULL: tl.constexpr,
):
    m = start + tl.arange(0, BM)
    rows = rank_row + m
    if inverse is not None:
        if FULL:
            rows = tl.load(inverse + rows)
        else:
            rows = tl.load(inverse + rows, m < count, 0)
    for col in range(0, D, BD):
        d = col + tl.arange(0, BD)
        src = data + rows[:, None] * D + d[None, :]
        dst = expert_rows + (expert_row + m[:, None]) * D + d[None, :]
        if FULL and D % BD == 0:
            tl.store(dst, tl.load(src))
        elif FULL:
            mask = (m[:, None] < count) & (d[None, :] < D)
            tl.store(dst, tl.load(src, mask, 0), mask)
        else:
            mask = (m[:, None] < count) & (d[None, :] < D)
            tl.store(dst, tl.load(src, mask, 0), mask)


@triton.jit
def _make_local_dest(
    prefix,
    local_dest,
    RANK: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    MAP_BLOCK: tl.constexpr,
    LANES: tl.constexpr,
):
    worker = tl.program_id(0)
    workers = tl.num_programs(0)
    row_stride: tl.constexpr = R * E + 1
    local_base = tl.load(prefix + RANK * E).to(tl.int64)
    expert_starts = prefix + 2 * row_stride
    for task in range(worker, E * LANES, workers):
        expert = task // LANES
        lane = task % LANES
        bucket = RANK * E + expert
        start = tl.load(prefix + bucket).to(tl.int64)
        end = tl.load(prefix + bucket + 1).to(tl.int64)
        out_base = tl.load(expert_starts + expert * R + RANK).to(tl.int64)
        count = end - start
        for off0 in range(lane * MAP_BLOCK, count, LANES * MAP_BLOCK):
            offs = off0 + tl.arange(0, MAP_BLOCK)
            valid = offs < count
            tl.store(local_dest + (start - local_base) + offs, out_base + offs, valid)


@triton.jit
def _gather_local_tokens(
    x,
    scatter,
    output,
    prefix,
    local_dest,
    N: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    RANK: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    KB: tl.constexpr,
    BD: tl.constexpr,
    GATHER_WORKERS: tl.constexpr,
    FULL_D: tl.constexpr,
):
    worker = tl.program_id(0)
    local_base = tl.load(prefix + RANK * E)
    local_end = tl.load(prefix + (RANK + 1) * E)
    if worker < GATHER_WORKERS:
        if local_base < local_end:
            k_idx = tl.arange(0, KB)
            k_valid = k_idx < K
            for token in range(worker, N, GATHER_WORKERS):
                m = tl.load(scatter + token * K + k_idx, k_valid, 0)
                is_local = k_valid & (m >= local_base) & (m < local_end)
                local_idx = tl.where(is_local, m - local_base, 0)
                dst_row = tl.load(local_dest + local_idx, is_local, 0).to(tl.int64)
                src_row = x + token.to(tl.int64) * D
                dst_rows = output + dst_row * D
                if FULL_D:
                    for col in range(0, D, BD):
                        d = col + tl.arange(0, BD)
                        values = tl.load(src_row + d)
                        out_ptrs = dst_rows[:, None] + d[None, :]
                        tl.store(out_ptrs, values[None, :], is_local[:, None])
                else:
                    for col in range(0, D, BD):
                        d = col + tl.arange(0, BD)
                        d_valid = d < D
                        values = tl.load(src_row + d, d_valid, 0)
                        out_ptrs = dst_rows[:, None] + d[None, :]
                        out_mask = is_local[:, None] & d_valid[None, :]
                        tl.store(out_ptrs, values[None, :], out_mask)


@triton.jit
def _copy_experts_range_v2(
    data,
    expert_rows,
    incoming,
    prefix,
    peer,
    offset,
    e0,
    e1,
    LANES: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
    FAST_BLOCKS: tl.constexpr,
    inverse=None,
):
    worker = tl.program_id(0)
    workers = tl.num_programs(0)
    rank_starts = prefix + R * E + 1
    expert_starts = rank_starts + R * E + 1
    for task in range(worker, (e1 - e0) * LANES, workers):
        expert = e0 + (task // LANES)
        if expert < e1:
            bucket = peer * E + expert
            count = tl.load(incoming + bucket)
            rank_row = tl.load(rank_starts + bucket).to(tl.int64) + offset
            expert_row = tl.load(expert_starts + expert * R + peer).to(tl.int64)
            for start in range((task % LANES) * BM, count, BM * LANES):
                if FAST_BLOCKS:
                    if start + BM <= count:
                        _copy_expert_tile(
                            data, expert_rows, inverse, expert_row, rank_row,
                            start, count, BM, D, BD, FULL=True,
                        )
                    else:
                        _copy_expert_tile(
                            data, expert_rows, inverse, expert_row, rank_row,
                            start, count, BM, D, BD, FULL=False,
                        )
                else:
                    _copy_expert_tile(
                        data, expert_rows, inverse, expert_row, rank_row,
                        start, count, BM, D, BD, FULL=False,
                    )


@triton.jit
def _putmem_nbi_striped2(
    ctrl,
    dst_byte_off,
    src_byte_off,
    nbytes,
    pe,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    base_slot,
):
    """Publish one logical put as two descriptors on consecutive UBC_CTP lanes."""
    tl.static_assert(WORLD_SIZE >= 2)
    tl.static_assert(RANK >= 0 and RANK < WORLD_SIZE)
    peer_idx = (pe - RANK + WORLD_SIZE) % WORLD_SIZE - 1
    nb = nbytes + tl.zeros((), dtype=tl.int64)
    half0 = tl.where(nb >= 65536, ((nb + 127) >> 7) << 6, nb)
    half1 = nb - half0
    n_peers = WORLD_SIZE - 1
    ccu.ccu_publish_slice_desc(ctrl, base_slot * n_peers + peer_idx, src_byte_off, dst_byte_off, half0)
    ccu.ccu_publish_slice_desc(
        ctrl,
        (base_slot + 1) * n_peers + peer_idx,
        src_byte_off + half0,
        dst_byte_off + half0,
        half1,
    )


@triton.jit
def _putmem_nbi_slot(
    ctrl,
    dst_byte_off,
    src_byte_off,
    nbytes,
    pe,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    slot,
):
    """Publish one descriptor whose slot index is runtime-computed to avoid loop unrolling."""
    tl.static_assert(WORLD_SIZE >= 2)
    tl.static_assert(RANK >= 0 and RANK < WORLD_SIZE)
    peer_idx = (pe - RANK + WORLD_SIZE) % WORLD_SIZE - 1
    ccu.ccu_publish_slice_desc(ctrl, slot * (WORLD_SIZE - 1) + peer_idx, src_byte_off, dst_byte_off, nbytes)


@triton.jit
def _clear_stage_descriptors(stage_ctrl, NUM_SLICES: tl.constexpr):
    rows = tl.arange(0, 32)
    lanes = tl.arange(0, 4)
    zeros = tl.zeros((32, 4), dtype=tl.int64)
    for base in range(0, NUM_SLICES, 32):
        idx = base + rows
        ptrs = stage_ctrl + 8 + idx[:, None] * 4 + lanes[None, :]
        tl.store(ptrs, zeros, idx[:, None] < NUM_SLICES)


@triton.jit(do_not_specialize=["epoch", "parity"])
def kernel_dispatch_v2(
    x,
    scatter,
    splits,
    incoming,
    output,
    send_buf,
    recv_ring,
    inverse,
    prefix,
    local_dest,
    ctrl,
    ready,
    meta_send,
    meta_recv,
    meta_ctrl,
    meta_ready,
    epoch: tl.int64,
    parity: tl.int64,
    N: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    RANK: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    CHUNKS: tl.constexpr,
    EC: tl.constexpr,
    LANES: tl.constexpr,
    FIRST_EC: tl.constexpr,
    LOCAL_LANES: tl.constexpr,
    LOCAL_TOKEN: tl.constexpr,
    LOCAL_BD: tl.constexpr,
    GATHER_WORKERS: tl.constexpr,
    GATHER_FULL_D: tl.constexpr,
    REST_PACK_WORKERS: tl.constexpr,
    FULL_PACK_CHUNKS: tl.constexpr,
    KB: tl.constexpr,
    SLOTS: tl.constexpr,
    CTRL_STRIDE: tl.constexpr,
    READY_STAGE_STRIDE: tl.constexpr,
    READY_BASE_WORD: tl.constexpr,
    B: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
    STRIPED2: tl.constexpr,
    FAST_BLOCKS: tl.constexpr,
    DIRECT: tl.constexpr,
    META_COLS: tl.constexpr,
    META_CTRL_STRIDE: tl.constexpr,
    META_READY_STAGE_STRIDE: tl.constexpr,
    META_READY_BASE_WORD: tl.constexpr,
):
    worker = tl.program_id(0)
    workers = tl.num_programs(0)
    CAP: tl.constexpr = N * K
    n_peers: tl.constexpr = R - 1

    meta_off = parity * META_COLS
    _make_prefix_v2(splits, incoming, prefix, meta_send, meta_off, R, E, B, DIRECT)
    if DIRECT:
        if worker == 2:
            meta_stage_ctrl = meta_ctrl + parity * META_CTRL_STRIDE
            meta_src_off = parity * META_COLS * 4
            meta_dst_off = (parity * R + RANK) * META_COLS * 4
            for step in tl.static_range(1, R):
                peer = (RANK + step) % R
                ccu.putmem_nbi(
                    meta_stage_ctrl, meta_dst_off, meta_src_off, META_COLS * 4,
                    peer, RANK, R, SLOT=0,
                )
            ccu.commit(meta_stage_ctrl, epoch, READY_BASE_WORD=META_READY_BASE_WORD)
    for start in range(worker * 256, CAP, workers * 256):
        branch = start + tl.arange(0, 256)
        dst = tl.load(scatter + branch, branch < CAP, 0)
        tl.store(inverse + dst, branch // K, branch < CAP)
    tl.debug_barrier()
    sync_block_all("all_vector", 0)

    cap64 = tl.full((), CAP, tl.int64)
    d64 = tl.full((), D, tl.int64)
    zero64 = tl.full((), 0, tl.int64)
    recv_parity_rows = parity * n_peers * cap64
    recv_parity_bytes = recv_parity_rows * d64 * 2

    # Expert-chunked all-peer pipeline: pack chunk c across all R-1 peers -> immediately launch all R-1 UB links!
    for c in tl.static_range(CHUNKS):
        if DIRECT and FIRST_EC > 0:
            if c == 0:
                e0 = 0
                e1 = FIRST_EC
            else:
                e0 = FIRST_EC + ((c - 1) * (E - FIRST_EC)) // (CHUNKS - 1)
                e1 = FIRST_EC + (c * (E - FIRST_EC)) // (CHUNKS - 1)
        else:
            e0 = (c * E) // CHUNKS
            e1 = ((c + 1) * E) // CHUNKS
        for step in tl.static_range(1, R):
            peer = (RANK + step) % R
            begin = tl.load(prefix + peer * E + e0)
            end = tl.load(prefix + peer * E + e1)
            if c < FULL_PACK_CHUNKS:
                for start in range(begin + worker * BM, end, workers * BM):
                    if FAST_BLOCKS:
                        if start + BM <= end:
                            _copy_expert_tile(
                                x, send_buf, inverse, zero64, zero64,
                                start, end, BM, D, BD, FULL=True,
                            )
                        else:
                            _copy_expert_tile(
                                x, send_buf, inverse, zero64, zero64,
                                start, end, BM, D, BD, FULL=False,
                            )
                    else:
                        _copy_expert_tile(
                            x, send_buf, inverse, zero64, zero64,
                            start, end, BM, D, BD, FULL=False,
                        )
            else:
                if worker < REST_PACK_WORKERS:
                    for start in range(begin + worker * BM, end, REST_PACK_WORKERS * BM):
                        if FAST_BLOCKS:
                            if start + BM <= end:
                                _copy_expert_tile(
                                    x, send_buf, inverse, zero64, zero64,
                                    start, end, BM, D, BD, FULL=True,
                                )
                            else:
                                _copy_expert_tile(
                                    x, send_buf, inverse, zero64, zero64,
                                    start, end, BM, D, BD, FULL=False,
                                )
                        else:
                            _copy_expert_tile(
                                x, send_buf, inverse, zero64, zero64,
                                start, end, BM, D, BD, FULL=False,
                            )
        tl.debug_barrier()
        sync_block_all("all_vector", (c & 3) + 1)
        if worker == 0:
            stage_ctrl = ctrl + (parity * CHUNKS + c) * CTRL_STRIDE
            _clear_stage_descriptors(stage_ctrl, SLOTS * n_peers)
            if DIRECT:
                meta_stage_ready = meta_ready + parity * META_READY_STAGE_STRIDE
                for step in tl.static_range(1, R):
                    peer = (RANK + step) % R
                    token = dl.wait(
                        meta_stage_ready + peer * READY_STRIDE, 1,
                        "sys", "acquire", waitValue=epoch,
                    )
                    peer_meta = dl.consume_token(meta_recv, token) + (parity * R + peer) * META_COLS
                    next_slot = tl.full((), 0, tl.int32)
                    for expert_offset in range(0, e1 - e0):
                        expert = e0 + expert_offset
                        begin_row = tl.load(prefix + peer * E + expert).to(tl.int64)
                        end_row = tl.load(prefix + peer * E + expert + 1).to(tl.int64)
                        dst_row = tl.load(peer_meta + expert * R + RANK).to(tl.int64)
                        nbytes = (end_row - begin_row) * d64 * 2
                        write_bytes: tl.constexpr = 256 * 1024 * 1024
                        n_parts = (nbytes + write_bytes - 1) // write_bytes
                        for part in range(0, n_parts):
                            part_off = part.to(tl.int64) * write_bytes
                            part_bytes = tl.minimum(nbytes - part_off, write_bytes)
                            _putmem_nbi_slot(
                                stage_ctrl,
                                dst_row * d64 * 2 + part_off,
                                begin_row * d64 * 2 + part_off,
                                part_bytes, peer, RANK, R, next_slot,
                            )
                            next_slot += 1
                ccu.commit(
                    stage_ctrl, epoch,
                    READY_BASE_WORD=READY_BASE_WORD, PUBLISH_READY=False,
                )
            else:
                for step in tl.static_range(1, R):
                    peer = (RANK + step) % R
                    peer_base = tl.load(prefix + peer * E).to(tl.int64)
                    b64 = tl.load(prefix + peer * E + e0).to(tl.int64)
                    e64 = tl.load(prefix + peer * E + e1).to(tl.int64)
                    src_off = b64 * d64 * 2
                    rel_off = (b64 - peer_base) * d64 * 2
                    total_bytes = (e64 - b64) * d64 * 2
                    dst_region = ((RANK - peer + R) % R - 1) * cap64 * d64 * 2
                    dst_off = recv_parity_bytes + dst_region + rel_off
                    if STRIPED2:
                        write_bytes: tl.constexpr = 2 * 256 * 1024 * 1024
                        n_writes = (total_bytes + write_bytes - 1) // write_bytes
                        for slot in range(0, n_writes):
                            off = slot.to(tl.int64) * write_bytes
                            sz = tl.minimum(tl.maximum(total_bytes - off, 0), write_bytes)
                            _putmem_nbi_striped2(
                                stage_ctrl, dst_off + off, src_off + off, sz,
                                peer, RANK, R, base_slot=slot * 2,
                            )
                    else:
                        write_bytes: tl.constexpr = 256 * 1024 * 1024
                        n_writes = (total_bytes + write_bytes - 1) // write_bytes
                        for slot in range(0, n_writes):
                            off = slot.to(tl.int64) * write_bytes
                            sz = tl.minimum(tl.maximum(total_bytes - off, 0), write_bytes)
                            _putmem_nbi_slot(
                                stage_ctrl, dst_off + off, src_off + off, sz,
                                peer, RANK, R, slot,
                            )
                ccu.commit(stage_ctrl, epoch, READY_BASE_WORD=READY_BASE_WORD)

    # Gather local tokens straight to output while UB links stream chunks!
    starts = prefix + R * E + 1
    local_offset = tl.load(prefix + RANK * E) - tl.load(starts + RANK * E)
    if LOCAL_TOKEN:
        _make_local_dest(prefix, local_dest, RANK, R, E, 256, LOCAL_LANES)
        tl.debug_barrier()
        sync_block_all("all_vector", 5)
        _gather_local_tokens(
            x, scatter, output, prefix, local_dest, N, K, D, RANK, R, E,
            KB, LOCAL_BD, GATHER_WORKERS, GATHER_FULL_D,
        )
    else:
        _copy_experts_range_v2(
            x, output, incoming, prefix, RANK, local_offset, 0,
            E, LOCAL_LANES, R, E, D, BM, BD, FAST_BLOCKS, inverse,
        )

    # Unpack remote chunks 0 .. CHUNKS-1 as each chunk arrives in ring mode.
    if not DIRECT:
        recv_base = recv_ring + recv_parity_rows * d64
        for c in tl.static_range(CHUNKS):
            e0 = (c * E) // CHUNKS
            e1 = ((c + 1) * E) // CHUNKS
            stage_ready = ready + (parity * CHUNKS + c) * READY_STAGE_STRIDE
            for step in tl.static_range(1, R):
                peer = (RANK + step) % R
                region_idx = step - 1
                token = dl.wait(
                    stage_ready + peer * SLOTS * READY_STRIDE, 1,
                    "sys", "acquire", waitValue=epoch,
                )
                remote_ready = dl.consume_token(recv_base, token)
                offset = region_idx * cap64 - tl.load(starts + peer * E).to(tl.int64)
                _copy_experts_range_v2(
                    remote_ready, output, incoming, prefix, peer, offset, e0,
                    e1, LANES, R, E, D, BM, BD, FAST_BLOCKS,
                )


def launch_dispatch_v2(c: MoeDispatchV2Context, x, scatter, splits, incoming, output):
    if c.mailbox is None:
        if c.use_direct:
            if not output.is_contiguous():
                raise RuntimeError("direct-output mailbox requires a contiguous output tensor")
            output_key = (int(output.data_ptr()), tuple(output.shape), output.stride(), output.dtype)
            c.output_key = output_key
            c._init_data_mailbox(output)
        else:
            c._init_data_mailbox()

    if c.use_direct:
        if not output.is_contiguous():
            raise RuntimeError("direct-output mailbox requires a contiguous output tensor")
        output_key = (int(output.data_ptr()), tuple(output.shape), output.stride(), output.dtype)
        if c.output_key != output_key:
            c.output_key = output_key
            c._init_data_mailbox(output, replace=True)

    parity = c.call_idx & 1
    epoch = (c.call_idx // 2) + 1
    base_stage = parity * c.chunks

    def _compile_and_run():
        args = (
            x,
            scatter,
            splits,
            incoming,
            output,
            c.send_buf,
            c.recv_ring if c.recv_ring is not None else c.send_buf,
            c.index,
            c.prefix,
            c.local_dest,
            c.ctrl,
            c.ready,
            c.meta_send,
            c.meta_recv,
            c.meta_ctrl,
            c.meta_ready,
            epoch,
            parity,
            c.n,
            c.k,
            c.d,
            c.rank,
            c.r,
            c.e,
            c.chunks,
            c.ec,
            c.lanes,
            c.first_ec,
            c.local_lanes,
            c.local_token,
            c.local_bd,
            c.gather_workers,
            c.gather_full_d,
            c.rest_pack_workers,
            c.full_pack_chunks,
            triton.next_power_of_2(c.k),
            c.direct_slots if c.use_direct else c.slots,
            c.ctrl_stride0,
            c.ready_stride0,
            c.ready_base_word,
            triton.next_power_of_2(c.r * c.e + 1),
            c.bm,
            c.bd,
            c.stripe2,
            c.fast_blocks,
            c.use_direct,
            c.meta_cols,
            c.meta_ctrl_stride0,
            c.meta_ready_stride0,
            c.meta_ready_base_word,
        )
        kwargs = {"disable_auto_inject_block_sync": True, "multibuffer": False}
        if c.compile_mode is not None:
            kwargs["compile_mode"] = c.compile_mode
        return kernel_dispatch_v2[(c.cores,)](*args, **kwargs)

    def _prelaunch():
        if c.meta_mailbox is not None:
            c.meta_mailbox.prelaunch(parity, flush_host_queue=False, record_event=False)
        work = c.mailbox.prelaunch(base_stage, flush_host_queue=False)
        return work

    if c.call_idx == 0:
        ck = _compile_and_run()
        work = _prelaunch()
        work.wait(c.stream)
        if ck is not None:
            c.fast_runner = ck[(c.cores, 1, 1)]
    else:
        if c.fast_runner is not None:
            try:
                c.fast_runner(
                    x, scatter, splits, incoming, output,
                    c.send_buf,
                    c.recv_ring if c.recv_ring is not None else c.send_buf,
                    c.index, c.prefix, c.local_dest, c.ctrl, c.ready,
                    c.meta_send, c.meta_recv, c.meta_ctrl, c.meta_ready,
                    epoch, parity,
                )
            except TypeError:
                c.fast_runner = None
                _compile_and_run()
        else:
            _compile_and_run()
        work = _prelaunch()
        work.wait(c.stream)

    c.call_idx += 1
    return output


# Drop-in aliases compatible with python/triton_dist/test/ascend/moe-dispatch-ccu.py
MoeContext = MoeDispatchV2Context
launch_dispatch = launch_dispatch_v2


def run_example():
    import torch.distributed as dist

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        rank, r = dist.get_rank(), dist.get_world_size()
        n, k, d, e = 513, 8, 1536, 40
        torch.manual_seed(2026)
        routes = torch.rand(r * n, r * e).topk(k, dim=1).indices.view(r, n, k)
        counts = torch.stack([torch.bincount(t.flatten(), minlength=r * e) for t in routes])
        splits = counts[rank].int().npu()
        incoming = counts.view(r, r, e)[:, rank, :].flatten().int().npu()
        scatter = routes[rank].flatten().argsort(stable=True).argsort().view(n, k).npu()
        ids = routes.flatten()
        order = ids.argsort(stable=True)
        owned = order[ids[order] // e == rank]
        values = torch.randn(r * n, d, dtype=torch.bfloat16)
        x = values.view(r, n, d)[rank]
        expected = values[owned // k]
        c = MoeContext(n, k, d, e)
        if rank == 0:
            print(
                f"[CONFIG] channels={c.channels} stripe2={c.stripe2} chunks={c.chunks} "
                f"ec={c.ec} lanes={c.lanes} local_lanes={c.local_lanes} bm={c.bm} bd={c.bd} "
                f"local_bd={c.local_bd} slots={c.direct_slots if c.use_direct else c.slots} "
                f"ubc_links={c.ubc_links} direct={c.use_direct} direct_setting={c.direct_setting} "
                f"direct_slots={c.direct_slots} direct_slots_required={c.direct_slots_required} "
                f"local_token={c.local_token} "
                f"first_ec={c.first_ec} rest_pack_workers={c.rest_pack_workers} "
                f"full_pack_chunks={c.full_pack_chunks} gather_workers={c.gather_workers} "
                f"gather_full_d={c.gather_full_d} fast_blocks={c.fast_blocks} "
                f"compile_mode={c.compile_mode}",
                flush=True,
            )
        output = torch.empty_like(expected, device="npu")
        launch_dispatch(c, x.npu(), scatter, splits, incoming, output)
        torch.npu.synchronize()
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        dist.barrier()
        if rank == 0:
            print(f"[PASS] launch_dispatch (v2) on {r} ranks", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    run_example()
