# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Baseline Transpose All-to-All (CCU) matching WuTYSFG's Issue #1 specification:
  Input [S, P*H, 128] -> Output [P*S, H, 128], using CcuPipelinedMailbox with 1, 2, or 4 chunks by payload size,
  post-Triton mailbox.prelaunch(0).wait(), sync_on_start=True.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.language.extra.cann.extension import sync_block_all
from triton.runtime import driver

import triton_dist.language as dl
from triton_dist.ccu import READY_STRIDE, CcuContext, CcuPipelinedMailbox, plan_chunk_rows
from triton_dist.language.extra.ascend import libccu_device as ccu

HEAD_DIM = 128


def torch_transpose_a2a(tensor, dsp_size, group=None):
    transposed = torch.cat(torch.chunk(tensor, dsp_size, dim=1), dim=0).contiguous()
    recv = torch.empty_like(transposed)
    dist.all_to_all_single(recv, transposed, group=group)
    return recv


@triton.jit
def _pack_peer_slice(
    x,
    dst,
    target_rank,
    S: tl.constexpr,
    P: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    total_h = P * H
    tiles = tl.cdiv(S, BLOCK_S) * H
    cols = tl.arange(0, D)
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        s_blk = tile // H
        h_idx = tile % H
        rows = s_blk * BLOCK_S + tl.arange(0, BLOCK_S)
        if S * P * H * D >= 2**31:
            rows = rows.to(tl.int64)
        mask = rows[:, None] < S
        src_offs = rows[:, None] * (total_h * D) + (target_rank * H + h_idx) * D + cols[None, :]
        dst_offs = rows[:, None] * (H * D) + h_idx * D + cols[None, :]
        vals = tl.load(x + src_offs, mask=mask, other=0)
        tl.store(dst + dst_offs, vals, mask=mask)


@triton.jit
def _copy_recv_chunk(
    src,
    dst,
    S: tl.constexpr,
    WIDTH: tl.constexpr,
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
        if S * WIDTH >= 2**31:
            rows = rows.to(tl.int64)
        offs = rows[:, None] * WIDTH + cols[None, :]
        mask = rows[:, None] < S
        tl.store(dst + offs, tl.load(src + offs, mask=mask, other=0), mask=mask)


@triton.jit(do_not_specialize=["epoch"])
def transpose_a2a_baseline_kernel(
    x,
    send_buf,
    inbox,
    out,
    ctrl,
    ready,
    epoch: tl.int64,
    RANK: tl.constexpr,
    P: tl.constexpr,
    S: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    CHUNK_S: tl.constexpr,
):
    shard = tl.full((), S * WIDTH, tl.int64)
    nbytes = shard * 2
    for step in tl.static_range(1, P):
        pe = (RANK + step) % P
        _pack_peer_slice(x, send_buf + (step - 1) * shard, pe, S, P, H, D, BLOCK_S)
    tl.debug_barrier()
    sync_block_all("all_vector", 0)

    if tl.program_id(0) == 0:
        for step in tl.static_range(1, P):
            pe = (RANK + step) % P
            dst_slot = (RANK - pe + P) % P - 1
            ccu.putmem_nbi(ctrl, dst_slot * nbytes, (step - 1) * nbytes, nbytes, pe, RANK, P)
        ccu.commit(ctrl, epoch)

    # Local self transpose straight into out[RANK * S : (RANK + 1) * S]
    _pack_peer_slice(x, out + RANK * shard, RANK, S, P, H, D, BLOCK_S)

    for chunk in range(tl.cdiv(S, CHUNK_S)):
        remote = inbox
        if CHUNK_S < S:
            token = dl.wait(ready + chunk * READY_STRIDE, 1, "sys", "acquire", waitValue=epoch)
            remote = dl.consume_token(inbox, token)
        for slot_idx in range(P - 1):
            sender = (RANK + 1 + slot_idx) % P
            if CHUNK_S == S:
                token = dl.wait(ready + sender * READY_STRIDE, 1, "sys", "acquire", waitValue=epoch)
                remote = dl.consume_token(inbox, token)
            _copy_recv_chunk(
                remote + slot_idx * shard,
                out + sender * shard,
                S,
                WIDTH,
                BLOCK_S,
                BLOCK_HD,
                chunk * CHUNK_S,
                CHUNK_S,
            )


def prepare_transpose_a2a_baseline(tensor, dsp_size, group=None):
    s, total_h, d = tensor.shape
    h = total_h // dsp_size
    width = h * d
    row_bytes = width * tensor.element_size()
    shard_bytes = s * row_bytes
    if shard_bytes < 2 * 1024 * 1024:
        req_chunks = 1
    elif shard_bytes < 16 * 1024 * 1024:
        req_chunks = 2
    else:
        req_chunks = 4
    block_hd = min(1024, width & -width)
    block_s = min(64, max(16, 16384 // max(128, block_hd)))
    chunk_s, chunks = plan_chunk_rows(s, row_bytes, block_s, req_chunks)

    ctx = CcuContext.get(group)
    stream = torch.npu.current_stream()
    send_buf = tensor.new_empty((dsp_size - 1, s, h, d))
    inbox = tensor.new_empty((dsp_size - 1, s, h, d))
    out = tensor.new_empty((dsp_size * s, h, d))
    mailbox = CcuPipelinedMailbox(
        ctx,
        send_buf,
        inbox,
        num_local_slots=1,
        num_stages=1,
        sync_on_start=True,
        sync_on_complete=False,
        num_chunks=chunks,
        chunk_bytes=chunk_s * row_bytes if chunks > 1 else None,
        num_channels=1,
    )
    ctrl, ready = mailbox.stage_ctrl(0), mailbox.stage_ready(0)
    cores = driver.active.utils.get_aivector_core_num()
    grid = (min(cores, 16) if chunks > 1 else cores, 1, 1)
    args = (ctx.rank, dsp_size, s, h, d, width, block_s, block_hd, chunk_s)
    dist.barrier(group=group)
    epoch = 0

    def launch():
        nonlocal epoch
        epoch += 1
        transpose_a2a_baseline_kernel[grid](
            tensor, send_buf, inbox, out, ctrl, ready, epoch, *args,
            disable_auto_inject_block_sync=True, multibuffer=False,
        )
        mailbox.prelaunch(0).wait(stream)
        return out

    return launch
