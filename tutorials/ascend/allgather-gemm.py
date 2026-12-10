# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import os
import torch
import torch_npu
import shmem as ash
import torch.distributed as dist
import triton
import triton.language as tl
from triton.runtime import driver
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device
from triton_dist.language.extra.ascend.algorithm import (
    dist_swizzle2d,
    gemm_swizzle2d,
)
import triton.language.extra.cann.extension as ext
from triton.language.extra.cann.extension import sub_vec_id
from utils import ACLSHMEM_MAX_LOCAL_SIZE, SHMEM_PAGE_SIZE, init_aclshmem


SIGNAL_DTYPE = torch.int32
SIGNAL_STRIDE = 16  # 16 int32 elements = 64-byte cacheline aligned signal slot


def _align_page(nbytes: int) -> int:
    return -(-nbytes // SHMEM_PAGE_SIZE) * SHMEM_PAGE_SIZE


def signal_mem_elems(
    world_size: int,
    buffer_num: int,
    ncore=None,
    *,
    stages: int = 512,
) -> int:
    """Return int32 elements for per-stage ready, consumed, and local-done slots."""
    if ncore is None:
        ncore = driver.active.utils.get_aicore_num()
    release_stages = max(stages - buffer_num, 0)
    return (
        (stages + release_stages) * world_size + release_stages
    ) * ncore * SIGNAL_STRIDE


def _ash_pool_bytes(required: int) -> int:
    """Symmetric heap: ALLGATHER_GEMM_ASH_SIZE_GB override, else the requirement, page-aligned."""
    override = os.environ.get("ALLGATHER_GEMM_ASH_SIZE_GB")
    pool_bytes = (
        int(override) * 1024 * 1024 * 1024
        if override is not None
        else -(-required // SHMEM_PAGE_SIZE) * SHMEM_PAGE_SIZE
    )
    if pool_bytes > ACLSHMEM_MAX_LOCAL_SIZE:
        raise ValueError(
            f"symmetric heap of {pool_bytes / 2**30:.2f} GB exceeds the "
            "40 GB ACLSHMEM_MAX_LOCAL_SIZE cap; shrink the sweep or lower "
            "the ALLGATHER_GEMM_ASH_SIZE_GB override"
        )
    return pool_bytes


# ANSI color codes
GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"
BOLD = "\033[1m"


@triton.jit(do_not_specialize=["rank"])
def kernel_allgather_gemm(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    c_ptr,
    peer_mem_ptr,
    signal_mem_ptr,
    # Distributed parameters
    rank,
    rank_size,
    buffer_num,
    # Matrix dimensions
    M,
    N,
    K,
    # The stride variables represent how much to increase the ptr by when moving by 1
    # element in a particular dimension. E.g. `stride_am` is how much to increase `a_ptr`
    # by to get the element one row down (A has M rows).
    stride_am,
    stride_ak,  #
    stride_bk,
    stride_bn,  #
    stride_cm,
    stride_cn,
    # Meta-parameters
    pvalue: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    COMM_BLOCK_SIZE_M: tl.constexpr,
    COMM_BLOCK_SIZE_K: tl.constexpr,
    SIG_STRIDE: tl.constexpr,
):
    """Kernel for computing the matmul C = A x B.
    A has shape (M, K), B has shape (K, N) and C has shape (M, N)
    """
    dtype = tl.float16
    ncore = tl.num_programs(axis=0)
    pid = tl.program_id(axis=0)
    num_loops_m = tl.cdiv(M, BLOCK_SIZE_M * pvalue)
    num_loops_n = tl.cdiv(N, BLOCK_SIZE_N)
    buffer_row_size = BLOCK_SIZE_M * pvalue * rank_size
    active_cores = tl.minimum(pvalue * num_loops_n * rank_size, ncore)
    release_stages = tl.maximum(num_loops_m - buffer_num, 0)
    consumed_offset = num_loops_m * rank_size * ncore
    local_done_offset = consumed_offset + release_stages * rank_size * ncore

    with ext.scope(core_mode="vector"):
        subblock_idx = sub_vec_id()
        if subblock_idx == 1:
            for global_id_m in range(0, num_loops_m):
                buffer_id = global_id_m % buffer_num
                actual_block_size_m = BLOCK_SIZE_M * pvalue
                if global_id_m == num_loops_m - 1:
                    actual_block_size_m = M - global_id_m * BLOCK_SIZE_M * pvalue
                comm_num_m_blocks = tl.cdiv(actual_block_size_m, COMM_BLOCK_SIZE_M)
                comm_num_k_blocks = tl.cdiv(K, COMM_BLOCK_SIZE_K)
                peer_mem_send_ptr = peer_mem_ptr
                if global_id_m >= buffer_num:
                    prev_stage = global_id_m - buffer_num
                    consumed_token = dl.wait(
                        signal_mem_ptr
                        + (consumed_offset + prev_stage * rank_size * active_cores)
                        * SIG_STRIDE,
                        rank_size * active_cores,
                        "sys",
                        "acquire",
                        waitValue=1,
                    )
                    peer_mem_send_ptr = dl.consume_token(peer_mem_ptr, consumed_token)
                for k in range(
                    pid, comm_num_m_blocks * comm_num_k_blocks * rank_size, ncore
                ):
                    block_id_m, block_id_k, target_rank, comm_row_shape, comm_col_shape = (
                        dist_swizzle2d(
                            k,
                            rank_size,
                            actual_block_size_m,
                            K,
                            COMM_BLOCK_SIZE_M,
                            COMM_BLOCK_SIZE_K,
                        )
                    )
                    remote_ptr = dl.symm_at(peer_mem_send_ptr, target_rank)
                    comm_offs_m = (
                        tl.arange(0, COMM_BLOCK_SIZE_M)
                        + block_id_m * COMM_BLOCK_SIZE_M
                        + global_id_m * BLOCK_SIZE_M * pvalue
                    ).to(tl.int64)
                    comm_offs_k = (
                        tl.arange(0, COMM_BLOCK_SIZE_K) + block_id_k * COMM_BLOCK_SIZE_K
                    ).to(tl.int64)
                    a_ptrs = a_ptr + (
                        comm_offs_m[:, None] * stride_am
                        + comm_offs_k[None, :] * stride_ak
                    )
                    peermem_comm_offs_m = (
                        buffer_id * buffer_row_size
                        + rank * BLOCK_SIZE_M * pvalue
                        + block_id_m * COMM_BLOCK_SIZE_M
                        + tl.arange(0, COMM_BLOCK_SIZE_M)
                    ).to(tl.int64)
                    remote_ptrs = remote_ptr + (
                        peermem_comm_offs_m[:, None] * stride_am
                        + comm_offs_k[None, :] * stride_ak
                    )
                    comm_msk_m = comm_offs_m[:, None] < M
                    peermem_comm_msk_m = (
                        peermem_comm_offs_m[:, None]
                        < buffer_id * buffer_row_size
                        + BLOCK_SIZE_M * rank * pvalue
                        + block_id_m * COMM_BLOCK_SIZE_M
                        + comm_row_shape
                    )
                    a = tl.load(
                        a_ptrs, mask=(comm_offs_k[None, :] < K) & comm_msk_m, other=0.0
                    )
                    tl.store(
                        remote_ptrs,
                        a,
                        mask=(comm_offs_k[None, :] < K) & peermem_comm_msk_m,
                    )
                libshmem_device.quiet_lowlevel(
                    transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
                )
                for target_rank in range(rank_size):
                    dl.notify(
                        signal_mem_ptr
                        + ((global_id_m * rank_size + rank) * ncore + pid) * SIG_STRIDE,
                        target_rank,
                        signal=1,
                        sig_op="set",
                    )
        elif subblock_idx == 0 and pid < active_cores:
            for global_id_m in range(0, num_loops_m):
                if global_id_m + buffer_num < num_loops_m:
                    done_ptr = (
                        signal_mem_ptr
                        + (local_done_offset + global_id_m * ncore + pid) * SIG_STRIDE
                    )
                    done_token = dl.wait(done_ptr, 1, "sys", "acquire", waitValue=1)
                    credit_ptr = dl.consume_token(signal_mem_ptr, done_token)
                    libshmem_device.quiet_lowlevel(
                        transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
                    )
                    for target_rank in range(rank_size):
                        dl.notify(
                            credit_ptr
                            + (
                                consumed_offset
                                + (global_id_m * rank_size + rank) * active_cores
                                + pid
                            )
                            * SIG_STRIDE,
                            target_rank,
                            signal=1,
                            sig_op="set",
                        )

    with ext.scope(core_mode="cube"):
        num_k_blocks = tl.cdiv(K, BLOCK_SIZE_K)
        for global_id_m in range(0, num_loops_m):
            buffer_id = global_id_m % buffer_num
            actual_block_size_m = BLOCK_SIZE_M * pvalue
            # process tail block
            if global_id_m == num_loops_m - 1:
                actual_block_size_m = M - global_id_m * BLOCK_SIZE_M * pvalue
            ready_token = dl.wait(
                signal_mem_ptr + (global_id_m * rank_size * ncore) * SIG_STRIDE,
                rank_size * ncore,
                "sys",
                "acquire",
                waitValue=1,
            )
            peer_mem_ready_ptr = dl.consume_token(peer_mem_ptr, ready_token)
            weights = dl.consume_token(b_ptr, ready_token)
            num_tiles_m = tl.cdiv(actual_block_size_m, BLOCK_SIZE_M)
            total_tiles = num_tiles_m * num_loops_n * rank_size
            for block_id in range(pid, total_tiles, ncore):
                block_id_m, block_id_n = gemm_swizzle2d(
                    block_id,
                    rank_size * BLOCK_SIZE_M * num_tiles_m,
                    N,
                    BLOCK_SIZE_M,
                    BLOCK_SIZE_N,
                )
                rank_idx = block_id_m // num_tiles_m
                block_id_m = rank_idx * pvalue + (block_id_m % num_tiles_m)
                accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                matmul_offs_am = (
                    buffer_id * buffer_row_size
                    + block_id_m * BLOCK_SIZE_M
                    + tl.arange(0, BLOCK_SIZE_M)
                ).to(tl.int64)
                matmul_msk_am = matmul_offs_am[:, None] < (
                    buffer_id * buffer_row_size
                    + BLOCK_SIZE_M * rank_idx * pvalue
                    + actual_block_size_m
                )
                offs_bn = (
                    block_id_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
                ).to(tl.int64)
                msk_n = offs_bn[None, :] < N
                for block_id_k in range(0, num_k_blocks):
                    offs_k = (
                        tl.arange(0, BLOCK_SIZE_K) + block_id_k * BLOCK_SIZE_K
                    ).to(tl.int64)
                    a_ptrs = peer_mem_ready_ptr + (
                        matmul_offs_am[:, None] * stride_am
                        + offs_k[None, :] * stride_ak
                    )
                    b_ptrs = weights + (
                        offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
                    )
                    a = tl.load(
                        a_ptrs,
                        mask=(offs_k[None, :] < K) & matmul_msk_am,
                        other=0.0,
                    )
                    b = tl.load(
                        b_ptrs, mask=(offs_k[:, None] < K) & msk_n, other=0.0
                    )
                    # We accumulate along the K dimension.
                    accumulator += tl.dot(a, b)
                tl.extra.cann.extension.compile_hint(
                    accumulator, "matmul_at_least_once"
                )
                c = accumulator.to(dtype)
                # -----------------------------------------------------------
                # Write back the block of the output matrix C with masks.
                first_row = (
                    (block_id_m // pvalue).to(tl.int64) * M
                    + global_id_m * BLOCK_SIZE_M * pvalue
                    + (block_id_m % pvalue) * BLOCK_SIZE_M
                )
                first_col = block_id_n.to(tl.int64) * BLOCK_SIZE_N
                tile_ptr = c_ptr + first_row * stride_cm + first_col * stride_cn
                rows = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
                cols = tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
                offs_cm = first_row + rows
                offs_cn = first_col + cols
                c_ptrs = (
                    tile_ptr + stride_cm * rows[:, None] + stride_cn * cols[None, :]
                )
                c_mask = (offs_cm[:, None] < M * (block_id_m // pvalue + 1)) & (
                    offs_cn[None, :] < N
                )
                tl.store(c_ptrs, c, mask=c_mask)
                if (
                    global_id_m + buffer_num < num_loops_m
                    and block_id + ncore >= total_tiles
                ):
                    completed = tl.load(
                        tile_ptr.to(tl.pointer_type(tl.int16)), volatile=True
                    ).to(tl.int32)
                    done_ptr = (
                        signal_mem_ptr
                        + (local_done_offset + global_id_m * ncore + pid) * SIG_STRIDE
                    )
                    dl.notify(
                        dl.consume_token(done_ptr, completed),
                        rank,
                        signal=1,
                        sig_op="set",
                    )


def allgather_gemm(
    A,
    B,
    C,
    peer_mem,
    signal_mem,
    rank,
    rank_size,
    buffer_num,
    pvalue,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    BLOCK_SIZE_K,
    COMM_BLOCK_SIZE_M,
    COMM_BLOCK_SIZE_K,
):
    """consume gemm"""
    M, K = A.shape
    _, N = B.shape
    ncore = 20
    assert ncore <= 20, "block num should less than or equal physical aicore num"
    stages = triton.cdiv(M, BLOCK_SIZE_M * pvalue)
    required = signal_mem_elems(rank_size, buffer_num, ncore, stages=stages)
    if signal_mem.numel() < required:
        raise ValueError(
            f"allgather_gemm needs {required} signal elements for {stages} stages, "
            f"got {signal_mem.numel()}"
        )
    kernel_allgather_gemm[ncore, 1, 1](
        A,
        B,
        C,
        peer_mem,
        signal_mem,
        rank,
        rank_size,
        buffer_num,
        M,
        N,
        K,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        C.stride(0),
        C.stride(1),
        pvalue,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        COMM_BLOCK_SIZE_M,
        COMM_BLOCK_SIZE_K,
        SIGNAL_STRIDE,
        disable_auto_inject_block_sync=True,
    )


def torch_allgather_gemm(A_local, B, world_size):
    """
    torch allgather gemm using torch.distributed.all_gather
    - A_local: local A tensor on this rank
    - B: B tensor (same across all ranks)
    - world_size: number of ranks
    Returns: C_golden computed from all-gathered A tensors
    """
    # Create a list to hold gathered A tensors from all ranks
    A_list = [torch.empty_like(A_local) for _ in range(world_size)]

    # Gather all A tensors from all ranks
    dist.all_gather(A_list, A_local)

    # Concatenate all A tensors along the first dimension
    A_golden = torch.cat(A_list, dim=0)

    # Compute golden reference: C = A_golden @ B

    C_golden = torch.matmul(A_golden, B)
    return C_golden


def run_test_distributed():
    BLOCK_SIZE_M = 128
    BLOCK_SIZE_N = 256
    BLOCK_SIZE_K = 256
    COMM_BLOCK_SIZE_M = 20
    COMM_BLOCK_SIZE_K = 256
    buffer_num = 2
    pvalue = 4
    pe = dist.get_rank()
    local_pe = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    # Size the symmetric heap from both peer staging and signal allocations,
    # each page-aligned independently.
    peer_mem_size = (
        BLOCK_SIZE_M * pvalue * world_size * buffer_num * max(K, BLOCK_SIZE_K)
    )
    stages = triton.cdiv(M, BLOCK_SIZE_M * pvalue)
    signal_size = signal_mem_elems(world_size, buffer_num, stages=stages)
    pool_bytes = _ash_pool_bytes(
        _align_page(peer_mem_size * dtype.itemsize)
        + _align_page(signal_size * SIGNAL_DTYPE.itemsize)
    )

    init_aclshmem(pe, world_size, pool_bytes, ash.OpEngineType.MTE)

    peer_mem = ash.aclshmem_create_tensor(
        [peer_mem_size],
        dtype=dtype,
        device_id=local_pe,
    )
    signal_mem = ash.aclshmem_create_tensor(
        [signal_size],
        dtype=SIGNAL_DTYPE,
        device_id=local_pe,
    )

    # Each rank creates its own local A and B tensors
    torch.manual_seed(42 + pe)
    A_local = torch.randn([M, K], dtype=dtype).npu()
    torch.manual_seed(1234)
    B = torch.randn([K, N], dtype=dtype).npu()
    C = torch.zeros([M * world_size, N], dtype=dtype).npu()

    C_golden = torch_allgather_gemm(A_local, B, world_size)
    signal_mem.zero_()
    torch.npu.synchronize()
    dist.barrier()
    allgather_gemm(
        A_local,
        B,
        C,
        peer_mem,
        signal_mem,
        pe,
        world_size,
        buffer_num,
        pvalue,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        COMM_BLOCK_SIZE_M,
        COMM_BLOCK_SIZE_K,
    )
    torch.npu.synchronize()

    passed = torch.tensor([1], dtype=torch.int32).npu()
    error_msg = ""
    try:
        torch.testing.assert_close(C_golden, C, rtol=1e-3, atol=1e-3)
    except AssertionError as e:
        passed[0] = 0
        error_msg = str(e)

    # Gather all ranks' pass/fail status
    all_passed = [torch.zeros(1, dtype=torch.int32).npu() for _ in range(world_size)]
    dist.all_gather(all_passed, passed)

    # Print sequentially, one rank at a time
    dist.barrier()
    for rank_id in range(world_size):
        if pe == rank_id:
            if all_passed[rank_id].item() == 1:
                print(
                    f"{GREEN}[PASS]{RESET} Rank {pe}: C_golden and C match within tolerances (rtol=1e-3, atol=1e-3).",
                    flush=True,
                )
            else:
                print(
                    f"{RED}[FAIL]{RESET} Rank {pe}: C_golden and C do NOT match. Details:\n{error_msg}",
                    flush=True,
                )
        dist.barrier()
    # Raise if any rank failed
    if any(r.item() == 0 for r in all_passed):
        raise AssertionError(error_msg or "allgather_gemm correctness check failed")

    ash.aclshmem_free_tensor(signal_mem)
    ash.aclshmem_free_tensor(peer_mem)
    _ = ash.aclshmem_finalize()


if __name__ == "__main__":
    local_pe = int(os.environ["LOCAL_RANK"])
    pe = int(os.environ["RANK"])
    torch.npu.set_device(local_pe)
    dist.init_process_group(backend="hccl", rank=pe)
    dtype, M, N, K = [torch.float16, 4096, 4096, 4096]
    world_size = dist.get_world_size()

    print(f"[INFO] Rank {local_pe} of {world_size} initialized")
    dist.barrier()
    run_test_distributed()
    if local_pe == 0:
        print(f"[INFO] Test passed successfully for {world_size} ranks!")
