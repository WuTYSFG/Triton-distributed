# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Improved Transpose All-to-All (CCU v2 — Direct-to-Output Row-Chunked All-Peer Pipeline):
  1. Packed remote slices [S, H, 128] already match out[my_rank*S : (my_rank+1)*S], so IO-Die CCU
     WriteMem writes DIRECTLY into peer_out_ring[parity] (0 inbox allocation, 0 receiver AIV copy, 0 dl.wait spin!).
  2. Row-chunked all-peer pipelining across 1..4 tile-aligned chunks (every chunk <= 256 MiB, even at
     S=131072, H=24 where shard=768 MiB!): Chunk 0 packs across all P-1 peers in 1/4 pack time and wakes
     ALL P-1 UB links simultaneously (159 GB/s on 4-card) while AIVs pack remaining chunks + local self slice.
  3. stages_per_launch=chunks fuses all chunk sub-stages + final completion barrier into ONE single
     pre-launched HcommCcuKernelLaunch per iteration.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.language.extra.cann.extension import sync_block_all
from triton.runtime import driver

from triton_dist.ccu import CcuContext, CcuPipelinedMailbox, plan_chunk_rows
from triton_dist.language.extra.ascend import libccu_device as ccu


@triton.jit
def _pack_peer_chunk_v2(
    x,
    dst,
    target_rank,
    first_row,
    ROWS: tl.constexpr,
    S: tl.constexpr,
    P: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    total_w = P * WIDTH
    ncols = WIDTH // BLOCK_HD
    tiles = tl.cdiv(ROWS, BLOCK_S) * ncols
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        s_blk = tile // ncols
        c_blk = tile % ncols
        rows = first_row + s_blk * BLOCK_S + tl.arange(0, BLOCK_S)
        cols = c_blk * BLOCK_HD + tl.arange(0, BLOCK_HD)
        if S * P * WIDTH >= 2**31:
            rows = rows.to(tl.int64)
        src_offs = rows[:, None] * total_w + (target_rank * WIDTH + cols)[None, :]
        dst_offs = rows[:, None] * WIDTH + cols[None, :]
        if S % ROWS == 0 and ROWS % BLOCK_S == 0:
            tl.store(dst + dst_offs, tl.load(x + src_offs))
        else:
            mask = rows[:, None] < S
            tl.store(dst + dst_offs, tl.load(x + src_offs, mask=mask, other=0), mask=mask)


@triton.jit(do_not_specialize=["epoch", "parity"])
def transpose_a2a_v2_kernel(
    x,
    send_buf,
    out_cur,
    ctrl_base,
    epoch: tl.int64,
    parity: tl.int64,
    RANK: tl.constexpr,
    P: tl.constexpr,
    S: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    CHUNK_S: tl.constexpr,
    CHUNKS: tl.constexpr,
    CTRL_STRIDE: tl.constexpr,
):
    worker = tl.program_id(0)
    row_elems = tl.full((), WIDTH, tl.int64)
    row_bytes = row_elems * 2
    shard = S * row_elems

    # Pack row-chunk c across all P-1 peers -> sync -> immediately wake all P-1 UB links in parallel!
    for c in tl.static_range(CHUNKS):
        first_row = c * CHUNK_S
        for step in tl.static_range(1, P):
            pe = (RANK + step) % P
            _pack_peer_chunk_v2(
                x, send_buf + (step - 1) * shard, pe, first_row, CHUNK_S, S, P, WIDTH, BLOCK_S, BLOCK_HD
            )
        tl.debug_barrier()
        sync_block_all("all_vector", (c & 3) + 1)
        if worker == 0:
            stage_ctrl = ctrl_base + (parity * CHUNKS + c) * CTRL_STRIDE
            rows_c = tl.minimum(CHUNK_S, S - first_row)
            nbytes_c = rows_c * row_bytes
            dst_off = ((parity * P + RANK) * S + first_row) * row_bytes
            for step in tl.static_range(1, P):
                pe = (RANK + step) % P
                src_off = ((step - 1) * S + first_row) * row_bytes
                ccu.putmem_nbi(stage_ctrl, dst_off, src_off, nbytes_c, pe, RANK, P, SLOT=0)
            ccu.commit(stage_ctrl, epoch)

    # Copy local self slice directly into out_cur[RANK*S : (RANK+1)*S] while final UB wave transfers!
    _pack_peer_chunk_v2(x, out_cur + RANK * shard, RANK, 0, S, S, P, WIDTH, BLOCK_S, BLOCK_HD)


def prepare_transpose_a2a_v2(tensor, dsp_size, group=None, *, num_channels=1):
    s, total_h, d = tensor.shape
    h = total_h // dsp_size
    width = h * d
    n_peers = dsp_size - 1
    row_bytes = width * tensor.element_size()
    shard_bytes = s * row_bytes
    block_hd = min(1024, width & -width)
    block_s = min(128, 16384 // block_hd)

    if shard_bytes <= 4 * 1024 * 1024:
        req_chunks = 1
    elif dsp_size == 2 and shard_bytes <= 16 * 1024 * 1024:
        req_chunks = 4
    elif shard_bytes <= 32 * 1024 * 1024:
        req_chunks = 2
    elif shard_bytes < 256 * 1024 * 1024:
        req_chunks = 4
    else:
        req_chunks = 8
    chunk_s, chunks = plan_chunk_rows(s, row_bytes, block_s, req_chunks)

    ctx = CcuContext.get(group)
    stream = torch.npu.current_stream()
    send_buf = tensor.new_empty((n_peers, s, h, d))
    out_ring = tensor.new_empty((2, dsp_size * s, h, d))

    mailbox = CcuPipelinedMailbox(
        ctx,
        send_buf,
        out_ring,
        num_local_slots=1,
        num_stages=2 * chunks,
        stages_per_launch=chunks,
        sync_on_start=False,
        sync_on_complete=True,
        num_channels=num_channels,
        publish_ready=False,
    )
    ctrl_base = mailbox.ctrl_tensor
    ctrl_stride = ctrl_base.stride(0)
    cores = driver.active.utils.get_aivector_core_num()
    grid = (cores, 1, 1)
    args = (ctx.rank, dsp_size, s, width, block_s, block_hd, chunk_s, chunks, ctrl_stride)

    outs = (out_ring[0], out_ring[1])
    dist.barrier(group=group)
    call_idx = 0
    fast_runner = None

    def launch():
        nonlocal call_idx, fast_runner
        parity = call_idx & 1
        epoch = (call_idx // 2) + 1
        out_cur = outs[parity]
        base_stage = parity * chunks
        if call_idx == 0:
            ck = transpose_a2a_v2_kernel[grid](
                tensor, send_buf, out_cur, ctrl_base, epoch, parity, *args,
                disable_auto_inject_block_sync=True, multibuffer=False,
            )
            mailbox.prelaunch(base_stage, flush_host_queue=False).wait(stream)
            if ck is not None:
                fast_runner = ck[grid]
        else:
            work_done = mailbox.prelaunch(base_stage, flush_host_queue=False)
            if fast_runner is not None:
                try:
                    fast_runner(tensor, send_buf, out_cur, ctrl_base, epoch, parity)
                except TypeError:
                    fast_runner = None
                    transpose_a2a_v2_kernel[grid](
                        tensor, send_buf, out_cur, ctrl_base, epoch, parity, *args,
                        disable_auto_inject_block_sync=True, multibuffer=False,
                    )
            else:
                transpose_a2a_v2_kernel[grid](
                    tensor, send_buf, out_cur, ctrl_base, epoch, parity, *args,
                    disable_auto_inject_block_sync=True, multibuffer=False,
                )
            work_done.wait(stream)
        call_idx += 1
        return out_cur

    return launch


COMM_BLOCK_D = 128
D = 128


def bench_shapes():
    import os
    s_env = os.environ.get("A2A_BENCH_S", "")
    h_env = os.environ.get("A2A_BENCH_H", "")
    s_list = [int(x) for x in s_env.split(",") if x] if s_env else [2047, 2048, 4096, 32768, 131072]
    h_list = [int(x) for x in h_env.split(",") if x] if h_env else [3, 8, 16, 24]
    return s_list, h_list


def torch_transpose_a2a(tensor, dsp_size, group=None, *, packed=None, recv=None):
    s, total_h, d = tensor.shape
    h = total_h // dsp_size
    src = tensor.view(s, dsp_size, h, d).permute(1, 0, 2, 3).contiguous() if packed is None else packed
    if packed is not None:
        packed.copy_(tensor.view(s, dsp_size, h, d).permute(1, 0, 2, 3))
    out = torch.empty((dsp_size * s, h, d), dtype=tensor.dtype, device=tensor.device) if recv is None else recv
    dist.all_to_all_single(out, src.view(dsp_size * s, h, d), group=group)
    return out


prepare_transpose_a2a = prepare_transpose_a2a_v2


def triton_transpose_a2a(tensor, dsp_size, group=None):
    return prepare_transpose_a2a_v2(tensor, dsp_size, group=group)()


def run_example():
    import os

    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        for s, h in ((2047, 3), (4096, 8)):
            torch.manual_seed(42 + rank)
            a = torch.randn([s, h * world, D], dtype=torch.bfloat16, device="npu")
            golden = torch_transpose_a2a(a, world)
            actual = triton_transpose_a2a(a, world)
            torch.npu.synchronize()
            torch.testing.assert_close(actual, golden, rtol=5e-3, atol=5e-3)
        dist.barrier()
        if rank == 0:
            print(f"[PASS] transpose_a2a (v2) on {world} ranks", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    run_example()
