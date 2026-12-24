# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Single-kernel BF16 MoE dispatch on Ascend 950.

torchrun --standalone --nproc-per-node=2 moe-dispatch-ccu.py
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

    def __init__(self, n, k, d, e, *, group=None):
        ctx = CcuContext.get(group)
        self.rank, self.r = ctx.rank, ctx.world_size
        self.n, self.k, self.d, self.e = n, k, d, e
        self.cores = driver.active.utils.get_aivector_core_num()
        self.stream = torch.npu.current_stream()
        self.epoch = 0
        cap = n * k
        if min(n, k, d, e) <= 0:
            raise ValueError("invalid MoE shape")
        if self.stream == ctx.ccu_stream:
            raise ValueError("CCU and Triton require separate streams")
        # All ranks plan the same number of stages, including peers with no payload.
        writes = triton.cdiv(cap * d * 2, MAX_WRITE_BYTES.value)
        self.slots = min(writes, 8, 15 // (self.r - 1))
        self.stages = triton.cdiv(writes, self.slots)
        self.data = torch.empty((self.r * cap, d), dtype=torch.bfloat16, device=ctx.device)
        self.index = torch.empty(cap, dtype=torch.int64, device=ctx.device)
        self.prefix = torch.empty((3, self.r * e + 1), dtype=torch.int32, device=ctx.device)
        self.mailbox = CcuPipelinedMailbox(
            ctx,
            self.data,
            self.data[cap:],
            num_local_slots=self.slots,
            num_stages=self.stages,
            sync_on_start=True,
            sync_on_complete=False,
        )
        self.ctrl = self.mailbox.ctrl_tensor
        # Each sender publishes its final ready only after all earlier stages on its CCU stream.
        self.ready = self.mailbox.stage_ready(self.stages - 1)

    def check_inputs(self, x, scatter, splits, incoming, output):
        """The caller sizes the output from the incoming counts without a device sync here."""
        if x.shape != (self.n, self.d):
            raise ValueError("expected Dispatch input with shape [N, D]")
        if output.ndim != 2 or output.size(1) != self.d:
            raise ValueError("expected Dispatch output with shape [sum(incoming), D]")
        if x.dtype != torch.bfloat16 or output.dtype != x.dtype:
            raise ValueError("expected BF16 input and output")
        if scatter.shape != (self.n, self.k) or scatter.dtype != torch.int64:
            raise ValueError("expected an int64 no-drop scatter permutation [N, K]")
        if any(t.numel() != self.r * self.e or t.dtype != torch.int32 for t in (splits, incoming)):
            raise ValueError("expected R * E int32 counts for splits and incoming")
        if any(
            t.device != self.data.device or not t.is_contiguous()
            for t in (x, scatter, splits, incoming, output)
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
    offset,
    R: tl.constexpr,
    E: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
    inverse=None,
):
    """Gather a source rank's rows into expert order, using original token IDs for self."""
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
        rank_row = tl.load(rank_starts + bucket).to(tl.int64) + offset
        expert_row = tl.load(expert_starts + expert * R + peer).to(tl.int64)
        for start in range((task % LANES) * BM, count, BM * LANES):
            m = start + tl.arange(0, BM)
            rows = rank_row + m
            if inverse is not None:
                rows = tl.load(inverse + rows, m < count, 0)
            for col in range(0, D, BD):
                d = col + tl.arange(0, BD)
                mask = (m[:, None] < count) & (d[None, :] < D)
                src = data + rows[:, None] * D + d[None, :]
                dst = expert_rows + (expert_row + m[:, None]) * D + d[None, :]
                tl.store(dst, tl.load(src, mask, 0), mask)


@triton.jit(do_not_specialize=["epoch"])
def kernel_dispatch(
    x,
    scatter,
    splits,
    incoming,
    output,
    data,
    inverse,
    prefix,
    ctrl,
    ready,
    epoch: tl.int64,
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
    for start in range(worker * 256, N * K, workers * 256):
        branch = start + tl.arange(0, 256)
        dst = tl.load(scatter + branch, branch < N * K, 0)
        tl.store(inverse + dst, branch // K, branch < N * K)
    tl.debug_barrier()
    sync_block_all("all_vector", 0)

    # Pack only remote destinations. Self dispatch bypasses the send buffer.
    for step in range(1, R):
        peer = (RANK + step) % R
        begin = tl.load(prefix + peer * E)
        end = tl.load(prefix + (peer + 1) * E)
        for start in range(begin + worker * BM, end, workers * BM):
            m = start + tl.arange(0, BM)
            token = tl.load(inverse + m, m < end, 0)
            for col in range(0, D, BD):
                d = col + tl.arange(0, BD)
                mask = (m[:, None] < end) & (d[None, :] < D)
                values = tl.load(x + token[:, None] * D + d[None, :], mask, 0)
                tl.store(data + m[:, None].to(tl.int64) * D + d[None, :], values, mask)
    tl.debug_barrier()
    sync_block_all("all_vector", 1)
    exchange(ctrl, prefix, epoch, RANK, R, E, N * K, D, SLOTS, STAGES, CTRL_STRIDE)
    # Gather local tokens directly into the output while the CCU sends.
    starts = prefix + R * E + 1
    offset = tl.load(prefix + RANK * E) - tl.load(starts + RANK * E)
    copy_experts(x, output, incoming, prefix, RANK, offset, R, E, D, BM, BD, inverse)
    for step in tl.static_range(1, R):
        peer = (RANK + step) % R
        offset = step * N * K - tl.load(starts + peer * E)
        token = dl.wait(ready + peer * SLOTS * READY_STRIDE, 1, "sys", "acquire", waitValue=epoch)
        remote = dl.consume_token(data, token)
        copy_experts(remote, output, incoming, prefix, peer, offset, R, E, D, BM, BD)


def launch_dispatch(c: MoeContext, x, scatter, splits, incoming, output):
    """Same no-drop inputs as UDMA. Output is [expert, source, token] in packed rows."""
    if not isinstance(c, MoeContext):
        raise TypeError("expected a Dispatch MoeContext")
    c.check_inputs(x, scatter, splits, incoming, output)
    kernel_dispatch[(c.cores,)](
        x,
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
        min(2048, triton.next_power_of_2(c.d)),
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
        values = torch.randn(r * n, d, dtype=torch.bfloat16)
        x = values.view(r, n, d)[rank]
        expected = values[owned // k]
        c = MoeContext(n, k, d, e)
        output = torch.empty_like(expected, device="npu")
        launch_dispatch(c, x.npu(), scatter, splits, incoming, output)
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        dist.barrier()
        if rank == 0:
            print(f"[PASS] launch_dispatch on {r} ranks")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    run_example()
