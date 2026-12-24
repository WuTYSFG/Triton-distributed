# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Improved Single-Kernel BF16 MoE Combine (CCU v2 — Expert-Chunked All-Peer Pipeline):
  1. Splits remote expert packing into CHUNKS (2 or 4) waves across ALL R-1 destination peers:
     Chunk 0 packs in 1/CHUNKS of pack time and immediately saturates ALL R-1 UB links in parallel
     (~159 GB/s on 4-card 950DT) while AIVs pack remaining chunks, local bucket, and scatter-index remap.
  2. stages_per_launch=CHUNKS fuses all CHUNKS sub-stages into ONE single pre-launched CCU kernel
     with 2x ping-pong receive region (sync_on_start=False, sync_on_complete=False — zero CCU barriers).
  3. Channel-ordered final-chunk ready wait: waits only on sub-stage CHUNKS-1 per peer before Top-K reduction.
"""

from __future__ import annotations

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.language.extra.cann.extension import sync_block_all
from triton.runtime import driver

import triton_dist.language as dl
from triton_dist.ccu import READY_STRIDE, CcuContext, CcuPipelinedMailbox, compute_ready_base_word
from triton_dist.language.extra.ascend import libccu_device as ccu

MAX_WRITE_BYTES = tl.constexpr(256 * 1024 * 1024)


class MoeCombineV2Context:
    def __init__(self, n, k, d, e, *, send_rows, group=None, num_channels=1):
        ctx = CcuContext.get(group)
        self.rank, self.r = ctx.rank, ctx.world_size
        self.n_peers = self.r - 1
        self.n, self.k, self.d, self.e = n, k, d, e
        self.cores = driver.active.utils.get_aivector_core_num()
        self.stream = torch.npu.current_stream()
        self.call_idx = 0
        cap = n * k
        self.cap = cap
        self.rows = send_rows
        total_bytes = cap * d * 2

        if total_bytes <= 128 * 1024 * 1024:
            self.chunks = 2
        elif total_bytes < 512 * 1024 * 1024:
            self.chunks = 4
        else:
            self.chunks = 8
        if self.e < self.chunks:
            self.chunks = max(1, self.e)
        self.ec = triton.cdiv(self.e, self.chunks)
        self.lanes = 16 if self.ec <= 8 else (8 if self.ec <= 16 else 4)

        max_chunk_bytes = min(total_bytes, max(256 * 1024 * 1024, triton.cdiv(total_bytes * 3, self.r * self.chunks)))
        self.slots = max(1, triton.cdiv(max_chunk_bytes, 256 * 1024 * 1024))
        self.ready_base_word = compute_ready_base_word(self.slots * self.n_peers)

        self.data = torch.empty((self.rows + 2 * self.n_peers * cap, d), dtype=torch.bfloat16, device=ctx.device)
        self.index = torch.empty(cap, dtype=torch.int64, device=ctx.device)
        self.prefix = torch.empty((3, self.r * e + 1), dtype=torch.int32, device=ctx.device)

        self.ctx = ctx
        self.num_stages = 2 * self.chunks
        self.mailbox = CcuPipelinedMailbox(
            ctx,
            self.data,
            self.data[self.rows:],
            num_local_slots=self.slots,
            num_stages=self.num_stages,
            stages_per_launch=self.chunks,
            sync_on_start=False,
            sync_on_complete=False,
            num_channels=num_channels,
        )
        self.ctrl = self.mailbox.ctrl_tensor
        self.ready = self.mailbox.ready_tensor
        self.ctrl_stride0 = self.ctrl.stride(0)
        self.ready_stride0 = self.ready.stride(0)
        self.fast_runner = None


@triton.jit
def _make_prefix_c2(splits, incoming, prefix, R: tl.constexpr, E: tl.constexpr, B: tl.constexpr):
    worker = tl.program_id(0)
    if worker < 3:
        i = tl.arange(0, B)
        valid = i < R * E
        if worker == 0:
            counts = tl.load(splits + i, valid, 0)
        else:
            j = tl.where(worker == 1, i, (i % R) * E + i // R)
            counts = tl.load(incoming + j, valid, 0)
        base = prefix + worker * (R * E + 1)
        tl.store(base + i, tl.cumsum(counts, 0) - counts, valid)
        tl.store(base + R * E, tl.sum(counts, 0))


@triton.jit
def _copy_experts_range_c2(
    data,
    expert_rows,
    incoming,
    prefix,
    peer,
    e0,
    EC: tl.constexpr,
    LANES: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
):
    worker = tl.program_id(0)
    workers = tl.num_programs(0)
    rank_starts = prefix + R * E + 1
    expert_starts = rank_starts + R * E + 1
    for task in range(worker, EC * LANES, workers):
        expert = e0 + (task // LANES)
        if expert < E:
            bucket = peer * E + expert
            count = tl.load(incoming + bucket)
            rank_row = tl.load(rank_starts + bucket).to(tl.int64)
            expert_row = tl.load(expert_starts + expert * R + peer).to(tl.int64)
            for start in range((task % LANES) * BM, count, BM * LANES):
                m = start + tl.arange(0, BM)
                rows = rank_row + m
                for col in range(0, D, BD):
                    d = col + tl.arange(0, BD)
                    mask = (m[:, None] < count) & (d[None, :] < D)
                    src = expert_rows + (expert_row + m[:, None]) * D + d[None, :]
                    dst = data + rows[:, None] * D + d[None, :]
                    tl.store(dst, tl.load(src, mask, 0), mask)


@triton.jit(do_not_specialize=["epoch", "parity", "send_rows"])
def kernel_combine_v2(
    send,
    scatter,
    splits,
    incoming,
    output,
    data,
    index,
    prefix,
    ctrl,
    ready,
    epoch: tl.int64,
    parity: tl.int64,
    send_rows,
    N: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    RANK: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    CHUNKS: tl.constexpr,
    EC: tl.constexpr,
    LANES: tl.constexpr,
    SLOTS: tl.constexpr,
    CTRL_STRIDE: tl.constexpr,
    READY_STAGE_STRIDE: tl.constexpr,
    READY_BASE_WORD: tl.constexpr,
    B: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
):
    worker = tl.program_id(0)
    workers = tl.num_programs(0)
    CAP: tl.constexpr = N * K
    n_peers: tl.constexpr = R - 1

    _make_prefix_c2(splits, incoming, prefix, R, E, B)
    tl.debug_barrier()
    sync_block_all("all_vector", 0)

    starts = prefix + R * E + 1
    cap64 = tl.full((), CAP, tl.int64)
    d64 = tl.full((), D, tl.int64)
    recv_parity_rows = parity * n_peers * cap64
    recv_parity_bytes = recv_parity_rows * d64 * 2

    # Pack chunk c across all R-1 remote destinations -> immediately fire all R-1 UB links in parallel!
    for c in tl.static_range(CHUNKS):
        e0 = c * EC
        e1 = tl.minimum(E, (c + 1) * EC)
        for dest in tl.static_range(1, R):
            target = (RANK + dest) % R
            _copy_experts_range_c2(data, send, incoming, prefix, target, e0, EC, LANES, R, E, D, BM, BD)
        tl.debug_barrier()
        sync_block_all("all_vector", (c & 3) + 1)
        if worker == 0:
            stage_ctrl = ctrl + (parity * CHUNKS + c) * CTRL_STRIDE
            for dest in tl.static_range(1, R):
                target = (RANK + dest) % R
                peer_base = tl.load(starts + target * E).to(tl.int64)
                b64 = tl.load(starts + target * E + e0).to(tl.int64)
                e64 = tl.load(starts + target * E + e1).to(tl.int64)
                src_off = b64 * d64 * 2
                rel_off = (b64 - peer_base) * d64 * 2
                total_bytes = (e64 - b64) * d64 * 2
                dst_region = ((RANK - target + R) % R - 1) * cap64 * d64 * 2
                dst_off = recv_parity_bytes + dst_region + rel_off
                for slot in tl.static_range(SLOTS):
                    off = tl.full((), slot, tl.int64) * MAX_WRITE_BYTES
                    sz = tl.minimum(tl.maximum(total_bytes - off, 0), MAX_WRITE_BYTES)
                    ccu.putmem_nbi(stage_ctrl, dst_off + off, src_off + off, sz, target, RANK, R, SLOT=slot)
            ccu.commit(stage_ctrl, epoch, READY_BASE_WORD=READY_BASE_WORD)

    # Local bucket + scatter-index remapping run concurrently with in-flight UB DMA!
    _copy_experts_range_c2(data, send, incoming, prefix, RANK, 0, E, 4, R, E, D, BM, BD)
    for start in range(worker * 256, CAP, workers * 256):
        branch = start + tl.arange(0, 256)
        pos = tl.load(scatter + branch, branch < CAP, 0)
        local = tl.load(starts + RANK * E)
        row = pos - tl.load(prefix + RANK * E) + local
        for step in tl.static_range(1, R):
            peer = (RANK + step) % R
            begin = tl.load(prefix + peer * E)
            end = tl.load(prefix + (peer + 1) * E)
            base = send_rows + recv_parity_rows + (step - 1) * cap64
            row = tl.where((pos >= begin) & (pos < end), base + pos - begin, row)
        tl.store(index + branch, row, branch < CAP)
    tl.debug_barrier()
    sync_block_all("all_vector", 5)

    # Wait on final chunk sub-stage (CHUNKS - 1) per peer (earlier chunks retired before it on each UB channel)!
    remote = data
    last_ready = ready + (parity * CHUNKS + (CHUNKS - 1)) * READY_STAGE_STRIDE
    for step in tl.static_range(1, R):
        peer = (RANK + step) % R
        token = dl.wait(last_ready + peer * SLOTS * READY_STRIDE, 1, "sys", "acquire", waitValue=epoch)
        remote = dl.consume_token(remote, token)

    for task in range(worker, tl.cdiv(N, BM) * tl.cdiv(D, BD), workers):
        m = task // tl.cdiv(D, BD) * BM + tl.arange(0, BM)
        d = task % tl.cdiv(D, BD) * BD + tl.arange(0, BD)
        mask = (m[:, None] < N) & (d[None, :] < D)
        acc = tl.zeros((BM, BD), tl.float32)
        for k in range(K):
            row = tl.load(index + m * K + k, m < N, 0)
            acc += tl.load(remote + row[:, None] * D + d[None, :], mask, 0)
        tl.store(output + m[:, None].to(tl.int64) * D + d[None, :], acc.to(tl.bfloat16), mask)


def launch_combine_v2(c: MoeCombineV2Context, send, scatter, splits, incoming, output):
    parity = c.call_idx & 1
    epoch = (c.call_idx // 2) + 1
    base_stage = parity * c.chunks

    def _compile_and_run():
        return kernel_combine_v2[(c.cores,)](
            send,
            scatter,
            splits,
            incoming,
            output,
            c.data,
            c.index,
            c.prefix,
            c.ctrl,
            c.ready,
            epoch,
            parity,
            c.rows,
            c.n,
            c.k,
            c.d,
            c.rank,
            c.r,
            c.e,
            c.chunks,
            c.ec,
            c.lanes,
            c.slots,
            c.ctrl_stride0,
            c.ready_stride0,
            c.ready_base_word,
            triton.next_power_of_2(c.r * c.e),
            16,
            512,
            disable_auto_inject_block_sync=True,
            multibuffer=False,
        )

    if c.call_idx == 0:
        ck = _compile_and_run()
        c.mailbox.prelaunch(base_stage, flush_host_queue=False).wait(c.stream)
        if ck is not None:
            c.fast_runner = ck[(c.cores, 1, 1)]
    else:
        work_done = c.mailbox.prelaunch(base_stage, flush_host_queue=False)
        if c.fast_runner is not None:
            try:
                c.fast_runner(
                    send, scatter, splits, incoming, output,
                    c.data, c.index, c.prefix, c.ctrl, c.ready,
                    epoch, parity, c.rows,
                )
            except TypeError:
                c.fast_runner = None
                _compile_and_run()
        else:
            _compile_and_run()
        work_done.wait(c.stream)

    c.call_idx += 1
    return output


# Drop-in aliases compatible with python/triton_dist/test/ascend/moe-combine-ccu.py
MoeContext = MoeCombineV2Context
launch_combine = launch_combine_v2


def run_example():
    import os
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
        values = torch.randn(r * n * k, d, dtype=torch.bfloat16)
        send = values[owned]
        expected = values.view(r * n, k, d).view(r, n, k, d)[rank].float().sum(1).bfloat16()
        c = MoeContext(n, k, d, e, send_rows=send.shape[0])
        output = torch.empty_like(expected, device="npu")
        launch_combine(c, send.npu(), scatter, splits, incoming, output)
        torch.npu.synchronize()
        torch.testing.assert_close(output.cpu(), expected, rtol=1e-3, atol=1e-3)
        dist.barrier()
        if rank == 0:
            print(f"[PASS] launch_combine (v2) on {r} ranks", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    run_example()
