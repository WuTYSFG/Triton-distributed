# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Improved Reverse All-to-All (CCU v2):
  1. Pre-launched IO-Die CCU sidecar + 2-stage ping-pong inbox_ring (sync_on_start=False,
     sync_on_complete=False: zero startup/completion CCU barriers, zero ~80-120 us post-launch delay).
  2. Adaptive chunking & grid sizing: uses num_chunks=1 across all 64 AIVs for <= 8 MiB/peer shards
     (avoiding 4x chunk barriers and the 16-AIV cap on 4-card small shapes), and chunked pipelining
     (2 or 4 chunks, 48 AIVs) for larger multi-megabyte shards.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.runtime import driver

import triton_dist.language as dl
from triton_dist.ccu import READY_STRIDE, CcuContext, CcuPipelinedMailbox, plan_chunk_rows
from triton_dist.language.extra.ascend import libccu_device as ccu

D = 128


@triton.jit
def _copy_shard_v2(
    src,
    out,
    sender,
    S: tl.constexpr,
    WIDTH: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    first_row,
    ROWS: tl.constexpr,
):
    ncols = WIDTH // BLOCK_HD
    tiles = tl.cdiv(ROWS, BLOCK_S) * ncols
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        rows = first_row + (tile // ncols) * BLOCK_S + tl.arange(0, BLOCK_S)
        cols = (tile % ncols) * BLOCK_HD + tl.arange(0, BLOCK_HD)
        if S * WORLD_SIZE * WIDTH >= 2**31:
            rows = rows.to(tl.int64)
        src_idx = rows[:, None] * WIDTH + cols[None, :]
        dst_idx = (rows * WORLD_SIZE + sender)[:, None] * WIDTH + cols[None, :]
        if S % ROWS == 0 and ROWS % BLOCK_S == 0:
            values = tl.load(src + src_idx)
            tl.store(out + dst_idx, values)
        else:
            values = tl.load(src + src_idx, mask=rows[:, None] < S, other=0)
            tl.store(out + dst_idx, values, mask=rows[:, None] < S)


@triton.jit(do_not_specialize=["epoch", "parity"])
def reverse_a2a_v2_kernel(
    x,
    inbox_ring,
    out,
    ctrl,
    ready,
    epoch: tl.int64,
    parity: tl.int64,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    S: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    CHUNK_S: tl.constexpr,
):
    shard = S * WIDTH
    if S * WIDTH * WORLD_SIZE * 2 >= 2**31:
        shard = tl.full((), S * WIDTH, tl.int64)
    nbytes = shard * 2
    n_peers = WORLD_SIZE - 1
    inbox_parity_elems = parity * n_peers * shard
    inbox_parity_bytes = inbox_parity_elems * 2

    if tl.program_id(0) == 0:
        for pe in tl.static_range(WORLD_SIZE):
            if pe != RANK:
                slot = (RANK - pe + WORLD_SIZE) % WORLD_SIZE - 1
                ccu.putmem_nbi(ctrl, inbox_parity_bytes + slot * nbytes, pe * nbytes, nbytes, pe, RANK, WORLD_SIZE)
        ccu.commit(ctrl, epoch)

    _copy_shard_v2(x + RANK * shard, out, RANK, S, WIDTH, WORLD_SIZE, BLOCK_S, BLOCK_HD, 0, S)

    inbox = inbox_ring + inbox_parity_elems
    for chunk in range(tl.cdiv(S, CHUNK_S)):
        remote = inbox
        if CHUNK_S < S:
            token = dl.wait(ready + chunk * READY_STRIDE, 1, "sys", "acquire", waitValue=epoch)
            remote = dl.consume_token(inbox, token)
        for slot_idx in range(WORLD_SIZE - 1):
            sender = (RANK + 1 + slot_idx) % WORLD_SIZE
            if CHUNK_S == S:
                token = dl.wait(ready + sender * READY_STRIDE, 1, "sys", "acquire", waitValue=epoch)
                remote = dl.consume_token(inbox, token)
            _copy_shard_v2(
                remote + slot_idx * shard,
                out,
                sender,
                S,
                WIDTH,
                WORLD_SIZE,
                BLOCK_S,
                BLOCK_HD,
                chunk * CHUNK_S,
                CHUNK_S,
            )


def prepare_reverse_a2a_v2(tensor, dsp_size, group=None, *, num_chunks=None):
    total_s, h, d = tensor.shape
    s, width = total_s // dsp_size, h * d
    row_bytes = width * tensor.element_size()
    shard_bytes = s * row_bytes

    block_hd = min(1024, width & -width)
    block_s = min(128, 16384 // block_hd)

    if num_chunks is None:
        if shard_bytes <= 8 * 1024 * 1024:
            num_chunks = 1
        elif shard_bytes <= 32 * 1024 * 1024:
            num_chunks = 2
        else:
            num_chunks = 4
    chunk_s, chunks = plan_chunk_rows(s, row_bytes, block_s, num_chunks)

    ctx = CcuContext.get(group)
    stream = torch.npu.current_stream()
    inbox_ring = tensor.new_empty((2, dsp_size - 1, s, h, d))
    out = torch.empty((s, dsp_size * h, d), dtype=tensor.dtype, device=tensor.device)
    mailbox = CcuPipelinedMailbox(
        ctx,
        tensor,
        inbox_ring,
        num_local_slots=1,
        num_stages=2,
        sync_on_start=False,
        sync_on_complete=False,
        num_chunks=chunks,
        chunk_bytes=chunk_s * row_bytes if chunks > 1 else None,
        num_channels=1,
    )
    cores = driver.active.utils.get_aivector_core_num()
    if shard_bytes <= 8 * 1024 * 1024:
        active_cores = min(cores, 24 if dsp_size == 2 else 32)
    else:
        active_cores = min(cores, 48) if chunks > 1 else cores
    grid = (active_cores, 1, 1)
    args = (ctx.rank, dsp_size, s, width, block_s, block_hd, chunk_s)

    ctrls = (mailbox.stage_ctrl(0), mailbox.stage_ctrl(1))
    readys = (mailbox.stage_ready(0), mailbox.stage_ready(1))
    dist.barrier(group=group)
    call_idx = 0
    fast_runner = None

    def launch():
        nonlocal call_idx, fast_runner
        stage = call_idx & 1
        epoch = (call_idx // 2) + 1
        ctrl = ctrls[stage]
        ready = readys[stage]
        if call_idx == 0:
            ck = reverse_a2a_v2_kernel[grid](tensor, inbox_ring, out, ctrl, ready, epoch, stage, *args)
            mailbox.prelaunch(stage, flush_host_queue=False).wait(stream)
            if ck is not None:
                fast_runner = ck[grid]
        else:
            work = mailbox.prelaunch(stage, flush_host_queue=False)
            if fast_runner is not None:
                try:
                    fast_runner(tensor, inbox_ring, out, ctrl, ready, epoch, stage)
                except TypeError:
                    fast_runner = None
                    reverse_a2a_v2_kernel[grid](tensor, inbox_ring, out, ctrl, ready, epoch, stage, *args)
            else:
                reverse_a2a_v2_kernel[grid](tensor, inbox_ring, out, ctrl, ready, epoch, stage, *args)
            work.wait(stream)
        call_idx += 1
        return out

    launch.num_chunks = chunks
    return launch


S_RANGES = (
    list(range(2040, 2049))
    + list(range(4088, 4097))
    + list(range(8184, 8193))
    + list(range(32760, 32769))
)
H_LIST = [3, 6, 8, 12, 16, 24, 28, 32, 40, 48, 56]


def torch_reverse_a2a(tensor, dsp_size, group=None):
    total_s, h, d = tensor.shape
    s = total_s // dsp_size
    recv = torch.empty_like(tensor)
    dist.all_to_all_single(recv, tensor, group=group)
    return recv.view(dsp_size, s, h, d).permute(1, 0, 2, 3).contiguous().view(s, dsp_size * h, d)


prepare_reverse_a2a = prepare_reverse_a2a_v2


def triton_reverse_a2a(tensor, dsp_size, group=None, *, num_chunks=None):
    return prepare_reverse_a2a_v2(tensor, dsp_size, group=group, num_chunks=num_chunks)()


def run_example():
    import os

    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        for s, h in ((2047, 8), (4096, 24)):
            torch.manual_seed(42 + rank)
            a = torch.randn([s * world, h, D], dtype=torch.bfloat16, device="npu")
            golden = torch_reverse_a2a(a, world)
            actual = triton_reverse_a2a(a, world)
            torch.npu.synchronize()
            torch.testing.assert_close(actual, golden, rtol=5e-3, atol=5e-3)
        dist.barrier()
        if rank == 0:
            print(f"[PASS] reverse_a2a (v2) on {world} ranks", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    run_example()
