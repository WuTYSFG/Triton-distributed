# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Single-kernel BF16 MoE combine on Ascend 950.

torchrun --standalone --nproc-per-node=2 moe-combine-ccu.py
"""

import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.language.extra.cann.extension import sync_block_all
from triton.runtime import driver

import triton_dist.language as dl
from triton_dist.ccu import READY_STRIDE, CcuContext, CcuPipelinedMailbox
from triton_dist.language.extra.ascend import libccu_device as ccu

MAX_WRITE_BYTES = tl.constexpr(256 * 1024 * 1024)


class MoeContext:
    """Create collectively, then reuse on one stream with matching epochs on all ranks.

    The first region holds a compact local send buffer. Each remote source owns
    a fixed-capacity region after it. No peer needs the destination's routing
    table to address its region, even when a peer sends zero rows.
    """

    def __init__(self, n, k, d, e, *, send_rows, group=None):
        ctx = CcuContext.get(group)
        self.rank, self.r = ctx.rank, ctx.world_size
        self.n, self.k, self.d, self.e = n, k, d, e
        self.cores = driver.active.utils.get_aivector_core_num()
        self.stream = torch.npu.current_stream()
        self.epoch = 0
        cap = n * k
        self.rows = send_rows
        if min(n, k, d, e) <= 0 or not 0 <= self.rows <= self.r * cap:
            raise ValueError("invalid MoE shape or number of expert rows")
        if self.stream == ctx.ccu_stream:
            raise ValueError("CCU and Triton require separate streams")
        # All ranks plan the same number of stages, including peers with no payload.
        writes = triton.cdiv(cap * d * 2, MAX_WRITE_BYTES.value)
        self.slots = min(writes, 8, 15 // (self.r - 1))
        self.stages = triton.cdiv(writes, self.slots)
        self.data = torch.empty((self.rows + (self.r - 1) * cap, d), dtype=torch.bfloat16, device=ctx.device)
        self.index = torch.empty(cap, dtype=torch.int64, device=ctx.device)
        self.prefix = torch.empty((3, self.r * e + 1), dtype=torch.int32, device=ctx.device)
        self.mailbox = CcuPipelinedMailbox(
            ctx,
            self.data,
            self.data[self.rows :],
            num_local_slots=self.slots,
            num_stages=self.stages,
            sync_on_start=True,
            sync_on_complete=False,
        )
        self.ctrl = self.mailbox.ctrl_tensor
        # Each sender publishes its final ready only after all earlier stages on its CCU stream.
        self.ready = self.mailbox.stage_ready(self.stages - 1)

    def check_inputs(self, send, scatter, splits, incoming, output):
        """Check the expert row count and token output shape without a device sync."""
        if send.shape != (self.rows, self.d):
            raise ValueError("expected Combine input with shape [send_rows, D]")
        if output.shape != (self.n, self.d):
            raise ValueError("expected Combine output with shape [N, D]")
        if send.dtype != torch.bfloat16 or output.dtype != send.dtype:
            raise ValueError("expected BF16 input and output")
        if scatter.shape != (self.n, self.k) or scatter.dtype != torch.int64:
            raise ValueError("expected an int64 no-drop scatter permutation [N, K]")
        if any(t.numel() != self.r * self.e or t.dtype != torch.int32 for t in (splits, incoming)):
            raise ValueError("expected R * E int32 counts for splits and incoming")
        if any(
            t.device != self.data.device or not t.is_contiguous()
            for t in (send, scatter, splits, incoming, output)
        ):
            raise ValueError("expected contiguous tensors on the context's NPU")
        if torch.npu.current_stream() != self.stream:
            raise RuntimeError("reuse the MoE context on its original stream")

    def next_epoch(self):
        self.epoch += 1
        return self.epoch

    def launch_ccu(self):
        # Enqueue after the asynchronous Triton launch so cold JIT compilation
        # cannot time out the CCU poll. The flag remains set until consumed.
        for stage in range(self.stages - 1):
            self.mailbox.prelaunch(stage)
        self.mailbox.prelaunch(self.stages - 1).wait()


@triton.jit
def make_prefix(splits, incoming, prefix, R: tl.constexpr, E: tl.constexpr, B: tl.constexpr):
    """Exclusive starts for rank-major splits, rank-major and expert-major incoming."""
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
def exchange(
    ctrl,
    starts,
    epoch,
    RANK: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    CAP: tl.constexpr,
    D: tl.constexpr,
    SLOTS: tl.constexpr,
    STAGES: tl.constexpr,
    CTRL_STRIDE: tl.constexpr,
):
    """Publish consecutive 256 MiB slices, committing each mailbox stage once."""
    if tl.program_id(0) == 0:
        for stage in range(STAGES):
            stage_ctrl = ctrl + stage * CTRL_STRIDE
            for peer in tl.static_range(R):
                if peer != RANK:
                    begin = tl.load(starts + peer * E).to(tl.int64)
                    end = tl.load(starts + (peer + 1) * E).to(tl.int64)
                    dst = tl.full((), ((RANK - peer + R) % R - 1) * CAP * D * 2, tl.int64)
                    for slot in tl.static_range(SLOTS):
                        off = (stage.to(tl.int64) * SLOTS + slot) * MAX_WRITE_BYTES
                        size = tl.minimum(tl.maximum((end - begin) * D * 2 - off, 0), MAX_WRITE_BYTES)
                        ccu.putmem_nbi(stage_ctrl, dst + off, begin * D * 2 + off, size, peer, RANK, R, slot)
            ccu.commit(stage_ctrl, epoch)


@triton.jit
def copy_experts(
    data,
    expert_rows,
    incoming,
    prefix,
    peer,
    R: tl.constexpr,
    E: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
):
    """Pack expert outputs into a contiguous segment for one destination rank."""
    worker = tl.program_id(0)
    workers = tl.num_programs(0)
    rank_starts = prefix + R * E + 1
    expert_starts = rank_starts + R * E + 1
    # Stripe a bucket across multiple workers to spread hot experts.
    LANES: tl.constexpr = 4
    for task in range(worker, E * LANES, workers):
        expert = task // LANES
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


@triton.jit(do_not_specialize=["epoch", "send_rows"])
def kernel_combine(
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
    send_rows,
    N: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    RANK: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    SLOTS: tl.constexpr,
    STAGES: tl.constexpr,
    CTRL_STRIDE: tl.constexpr,
    B: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
):
    worker = tl.program_id(0)
    workers = tl.num_programs(0)
    make_prefix(splits, incoming, prefix, R, E, B)
    tl.debug_barrier()
    sync_block_all("all_vector", 0)
    for dest in range(1, R):
        target = (RANK + dest) % R
        copy_experts(data, send, incoming, prefix, target, R, E, D, BM, BD)
    tl.debug_barrier()
    sync_block_all("all_vector", 1)
    exchange(ctrl, prefix + R * E + 1, epoch, RANK, R, E, N * K, D, SLOTS, STAGES, CTRL_STRIDE)
    # The local bucket is disjoint from all remote sends. Finish it in flight.
    copy_experts(data, send, incoming, prefix, RANK, R, E, D, BM, BD)

    # Remap scatter into the local send buffer or one of the fixed receive
    # regions during communication. No cross-rank prefix exchange is needed.
    for start in range(worker * 256, N * K, workers * 256):
        branch = start + tl.arange(0, 256)
        pos = tl.load(scatter + branch, branch < N * K, 0)
        local = tl.load(prefix + R * E + 1 + RANK * E)
        row = pos - tl.load(prefix + RANK * E) + local
        for step in tl.static_range(1, R):
            peer = (RANK + step) % R
            begin = tl.load(prefix + peer * E)
            end = tl.load(prefix + (peer + 1) * E)
            base = send_rows + (step - 1) * N * K
            row = tl.where((pos >= begin) & (pos < end), base + pos - begin, row)
        tl.store(index + branch, row, branch < N * K)
    tl.debug_barrier()
    sync_block_all("all_vector", 2)
    # One output row can depend on several senders. Chain all their waits.
    remote = data
    for step in tl.static_range(1, R):
        peer = (RANK + step) % R
        token = dl.wait(ready + peer * SLOTS * READY_STRIDE, 1, "sys", "acquire", waitValue=epoch)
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


def launch_combine(c: MoeContext, send, scatter, splits, incoming, output):
    """Return unweighted Top-K sums in the original [token, hidden] order."""
    if not isinstance(c, MoeContext):
        raise TypeError("expected a Combine MoeContext")
    c.check_inputs(send, scatter, splits, incoming, output)
    kernel_combine[(c.cores,)](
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
        c.next_epoch(),
        c.rows,
        c.n,
        c.k,
        c.d,
        c.rank,
        c.r,
        c.e,
        c.slots,
        c.stages,
        c.ctrl.stride(0),
        triton.next_power_of_2(c.r * c.e),
        16,
        512,
        disable_auto_inject_block_sync=True,
        multibuffer=False,
    )
    c.launch_ccu()
    return output


def run_example():
    """Check the kernel against an independently constructed global routing table."""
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
        # Sorting all choices together preserves source order within each expert.
        ids = routes.flatten()
        order = ids.argsort(stable=True)
        owned = order[ids[order] // e == rank]
        values = torch.randn(r * n * k, d, dtype=torch.bfloat16)
        send = values[owned]
        expected = values.view(r, n, k, d)[rank].float().sum(1).bfloat16()
        c = MoeContext(n, k, d, e, send_rows=send.shape[0])
        output = torch.empty_like(expected, device="npu")
        launch_combine(c, send.npu(), scatter, splits, incoming, output)
        torch.testing.assert_close(output.cpu(), expected, rtol=1e-3, atol=1e-3)
        dist.barrier()
        if rank == 0:
            print(f"[PASS] launch_combine on {r} ranks")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    run_example()
