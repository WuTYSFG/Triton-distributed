# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Reverse All-to-All HCCL kernel correctness check (CCU).

For each shape in the UDMA tutorial sweep, run Torch Golden first, then
the Triton kernel with IO-Die CCU puts, and check the result on every rank.

On rank r, out[s, p*H+h, d] = input_on_rank_p[r*S+s, h, d].

    PYTHONPATH=python torchrun --standalone --nproc_per_node=2 tutorials/ascend/reverse-all2all-ccu.py

Use python/triton_dist/test/ascend/reverse-all2all-ccu.py for event timing.
See reverse-all2all-ccu_zh.md for the measurements and reproduction commands.
"""

import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.runtime import driver

import triton_dist.language as dl
from triton_dist.ccu import READY_STRIDE, CcuContext, CcuPipelinedMailbox, plan_chunk_rows
from triton_dist.language.extra.ascend import libccu_device as ccu

# Match the correctness sweep in reverse-all2all-udma.py.
S_RANGES = (
    list(range(2040, 2049))
    + list(range(4088, 4097))
    + list(range(8184, 8193))
    + list(range(32760, 32769))
)
H_LIST = [3, 6, 8, 12, 16, 24, 28, 32, 40, 48, 56]
D = 128


@triton.jit
def _copy_shard(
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
    # [sender, s, h*d] -> [s, sender, h*d]. Each tile spans full contiguous
    # runs of elements in both tensors. BLOCK_HD divides WIDTH.
    ncols = WIDTH // BLOCK_HD
    tiles = tl.cdiv(ROWS, BLOCK_S) * ncols
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        rows = first_row + (tile // ncols) * BLOCK_S + tl.arange(0, BLOCK_S)
        cols = (tile % ncols) * BLOCK_HD + tl.arange(0, BLOCK_HD)
        # The interleaved output can exceed 2**31 elements on long sequences.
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


@triton.jit(do_not_specialize=["epoch"])
def reverse_a2a_kernel(
    x,
    inbox,
    out,
    ctrl,
    ready,
    epoch: tl.int64,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    S: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    CHUNK_S: tl.constexpr,
):
    # Publish one logical put per destination. The mailbox handles splitting.
    shard = S * WIDTH
    # Widen before multiplying by the peer index or converting to byte offsets.
    if S * WIDTH * WORLD_SIZE * (x.dtype.element_ty.primitive_bitwidth // 8) >= 2**31:
        shard = tl.full((), S * WIDTH, tl.int64)
    if tl.program_id(0) == 0:
        nbytes = shard * (x.dtype.element_ty.primitive_bitwidth // 8)
        for pe in tl.static_range(WORLD_SIZE):
            if pe != RANK:
                slot = (RANK - pe + WORLD_SIZE) % WORLD_SIZE - 1
                ccu.putmem_nbi(ctrl, slot * nbytes, pe * nbytes, nbytes, pe, RANK, WORLD_SIZE)
        ccu.commit(ctrl, epoch)

    # Bypass the inbox for self while the CCU transfers the remote shards.
    _copy_shard(x + RANK * shard, out, RANK, S, WIDTH, WORLD_SIZE, BLOCK_S, BLOCK_HD, 0, S)
    for chunk in range(tl.cdiv(S, CHUNK_S)):
        remote = inbox
        if CHUNK_S < S:
            # One completion line covers this chunk from all senders.
            token = dl.wait(ready + chunk * READY_STRIDE, 1, "sys", "acquire", waitValue=epoch)
            remote = dl.consume_token(inbox, token)
        for slot_idx in range(WORLD_SIZE - 1):
            sender = (RANK + 1 + slot_idx) % WORLD_SIZE
            if CHUNK_S == S:
                token = dl.wait(ready + sender * READY_STRIDE, 1, "sys", "acquire", waitValue=epoch)
                remote = dl.consume_token(inbox, token)
            _copy_shard(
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


def torch_reverse_a2a(tensor, dsp_size, group=None):
    """Reference implementation using PyTorch native communication"""
    send = torch.cat(torch.chunk(tensor, dsp_size, dim=0), dim=1).contiguous()
    send = send.transpose(1, 0).contiguous()
    recv = torch.empty(send.shape, dtype=send.dtype, device=send.device)
    dist.all_to_all_single(recv, send, group=group)
    del send
    return recv.transpose(0, 1).contiguous()


def prepare_reverse_a2a(tensor, dsp_size, group=None, *, num_chunks=None):
    """Collectively bind a contiguous [W*S,H,D] input and return launch().

    All ranks must use the same shape and dtype. The first launch compiles
    the Triton kernel on demand. Call launch on the same asynchronous NPU
    stream, updating the input in place. Its contiguous [S,W*H,D] result is
    reused on the next call. Keep the bound storage and shape unchanged.
    The default pipelines four chunks on four ranks. Large puts split
    automatically so every physical write fits in 256 MiB.
    """
    if dsp_size != dist.get_world_size(group) or not 2 <= dsp_size <= 16:
        raise ValueError("dsp_size must match the process group size in [2, 16]")
    if not tensor.is_contiguous():
        raise ValueError("expected a contiguous input tensor")
    if tensor.ndim != 3 or tensor.shape[0] % dsp_size or not tensor.numel():
        raise ValueError("expected nonempty [dsp_size * S, H, D] input")

    total_s, h, d = tensor.shape
    s, width = total_s // dsp_size, h * d
    if num_chunks is None:
        num_chunks = 4 if dsp_size == 4 else 1
    # Largest power-of-two divisor up to 1024, so only the S tail needs a mask.
    block_hd = min(1024, width & -width)
    block_s = min(128, 16384 // block_hd)
    row_bytes = width * tensor.element_size()
    chunk_s, chunks = plan_chunk_rows(s, row_bytes, block_s, num_chunks)

    ctx = CcuContext.get(group)
    stream = torch.npu.current_stream()
    if stream == ctx.ccu_stream:
        raise ValueError("the Triton kernel and the CCU need separate streams")
    inbox = tensor.new_empty((dsp_size - 1, s, h, d))
    out = torch.empty((s, dsp_size * h, d), dtype=tensor.dtype, device=tensor.device)
    mailbox = CcuPipelinedMailbox(
        ctx,
        tensor,
        inbox,
        num_local_slots=1,
        num_stages=1,
        sync_on_start=True,
        sync_on_complete=False,
        num_chunks=chunks,
        chunk_bytes=chunk_s * row_bytes if chunks > 1 else None,
    )
    ctrl, ready = mailbox.stage_ctrl(0), mailbox.stage_ready(0)
    cores = driver.active.utils.get_aivector_core_num()
    # Sixteen AIVs sustained the four-rank copy rate while reducing the
    # number of cores polling each ready cache line.
    grid = (min(cores, 16) if chunks > 1 else cores, 1, 1)
    args = (ctx.rank, dsp_size, s, width, block_s, block_hd, chunk_s)

    dist.barrier(group=group)
    epoch = 0

    def launch():
        nonlocal epoch
        if torch.npu.current_stream() != stream:
            raise RuntimeError("launch must use the NPU stream bound by prepare_reverse_a2a")
        # Submit Triton first so a JIT cache miss cannot leave the CCU polling
        # during compilation. The request stays set until the independent CCU
        # stream consumes it. Do not synchronize the caller stream in between.
        epoch += 1
        reverse_a2a_kernel[grid](tensor, inbox, out, ctrl, ready, epoch, *args)
        mailbox.prelaunch(0).wait()
        return out

    launch.num_chunks = chunks
    return launch


def triton_reverse_a2a(tensor, dsp_size, group=None, *, num_chunks=None):
    """Run one reverse exchange, returning a fresh output tensor."""
    launch = prepare_reverse_a2a(tensor, dsp_size, group, num_chunks=num_chunks)
    return launch()


def _check_accuracy(C_golden, C_local, rank, rank_size, S, H):
    """Report in rank order and fail together before the next collective."""
    passed = torch.ones(1, dtype=torch.int32, device=C_local.device)
    try:
        torch.testing.assert_close(C_golden, C_local, rtol=5e-3, atol=5e-3)
        message = f"[PASS] Rank {rank}: S={S}, H={H} matches golden."
    except AssertionError as error:
        passed.zero_()
        message = f"[FAIL] Rank {rank}: S={S}, H={H} failed. Details:\n{error}"
    dist.all_reduce(passed, op=dist.ReduceOp.MIN)
    for rank_id in range(rank_size):
        if rank == rank_id:
            print(message, flush=True)
        dist.barrier()
    if not passed.item():
        raise AssertionError(f"Reverse A2A kernel output does not match Torch Golden at S={S}, H={H}")


def run_reverse_benchmark():
    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    if "950" not in torch.npu.get_device_name(local_rank):
        if local_rank == 0:
            print("[SKIP] CCU requires Ascend 950")
        return
    dist.init_process_group(backend="hccl")
    try:
        rank = dist.get_rank()
        rank_size = dist.get_world_size()
        device = torch.device(f"npu:{local_rank}")
        if rank == 0:
            print(
                f"CONFIG engine=reverse-a2a-ccu ranks={rank_size} "
                f"vector_cores={driver.active.utils.get_aivector_core_num()} "
                f"cases={len(S_RANGES) * len(H_LIST)}",
                flush=True,
            )

        dist.barrier()
        for S in S_RANGES:
            for H in H_LIST:
                S_total = S * rank_size
                torch.manual_seed(42 + rank)
                A_local = torch.randn([S_total, H, D], dtype=torch.bfloat16, device=device)
                C_golden = torch_reverse_a2a(A_local, rank_size)

                C_local = triton_reverse_a2a(A_local, rank_size)
                torch.npu.synchronize()
                _check_accuracy(C_golden, C_local, rank, rank_size, S, H)
                del A_local, C_local, C_golden
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    run_reverse_benchmark()
