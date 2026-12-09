# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""UDMA allgather-gemm with triton_dist autotune.

Sibling of ``allgather-gemm-udma.py``. The kernel is unchanged; this
entry point searches GEMM tiles, comm tiles, and buffer_num.
"""

import json
import math
import os

import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import shmem as ash
import triton
import triton.language as tl
import triton_dist.language as dl
import triton_dist.tune
import triton_dist.utils as _td_utils
from triton.runtime import driver
import triton.language.extra.cann.extension as ext
from triton.language.extra.cann.extension import sub_vec_id
from triton_dist.language.extra import libshmem_device
from triton_dist.language.extra.ascend.algorithm import gemm_swizzle2d_Nz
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
    """Size stage ready flags, remote credits and local completion flags."""
    if ncore is None:
        ncore = driver.active.utils.get_aicore_num()
    release_slots = min(buffer_num, max(stages - buffer_num, 0))
    local_done_slots = release_slots * ncore if world_size > 1 else 0
    return ((stages + release_slots) * world_size + local_done_slots) * SIGNAL_STRIDE


GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"
BOLD = "\033[1m"

TUNE_CONFIG_SPACE = [
    {
        "BLOCK_SIZE_M": bm,
        "BLOCK_SIZE_N": bn,
        "BLOCK_SIZE_K": bk,
        "COMM_BLOCK_SIZE_M": cm,
        "COMM_BLOCK_SIZE_K": bk,
        "buffer_num": bn_buf,
        "pvalue": 4,
    }
    for bm in [64, 128]
    for bn in [128, 256]
    for bk in [128, 256]
    for cm in [16, 20, 32]
    for bn_buf in [2, 4]
]
TUNE_SPACE_VERSION = "allgather-gemm-udma-autotune-v1"

# Tutorial defaults from allgather-gemm-udma.py (M=N=K=4096).
_TUTORIAL_CONFIG = {
    "BLOCK_SIZE_M": 128,
    "BLOCK_SIZE_N": 256,
    "BLOCK_SIZE_K": 256,
    "COMM_BLOCK_SIZE_M": 20,
    "COMM_BLOCK_SIZE_K": 256,
    "buffer_num": 2,
    "pvalue": 4,
}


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
    stride_ak,
    stride_bk,
    stride_bn,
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
    # Each stage publishes ready once per launch. A late EQ waiter can still
    # observe its stage after the circular data buffer advances.
    remote_consumed_offset = num_loops_m * rank_size
    release_slots = tl.minimum(buffer_num, tl.maximum(num_loops_m - buffer_num, 0))
    local_done_offset = remote_consumed_offset + release_slots * rank_size

    with ext.scope(core_mode="vector"):
        lane = sub_vec_id()
        if lane == 1 and pid < rank_size:
            max_put_bytes = 8192 * 12544 * dtype.primitive_bitwidth // 8
            rows_per_put = max(max_put_bytes // (K * dtype.primitive_bitwidth // 8), 1)
            for global_id_m in range(num_loops_m):
                buffer_id = global_id_m % buffer_num
                gen = global_id_m // buffer_num + 1
                actual_block_size_m = BLOCK_SIZE_M * pvalue
                if global_id_m == num_loops_m - 1:
                    actual_block_size_m = M - global_id_m * BLOCK_SIZE_M * pvalue
                for target_rank in range(pid, rank_size, ncore):
                    if target_rank != rank:
                        peer_mem_put_ptr = peer_mem_ptr
                        if global_id_m >= buffer_num:
                            # Every earlier use of this slot was a full stage.
                            remote_tok = dl.wait(
                                signal_mem_ptr
                                + (remote_consumed_offset + buffer_id * rank_size + target_rank) * SIG_STRIDE,
                                1,
                                "sys",
                                "acquire",
                                waitValue=(gen - 1) * active_cores,
                            )
                            peer_mem_put_ptr = dl.consume_token(peer_mem_ptr, remote_tok)
                        # int64: buffer_row_size * K grows with rank_size and can
                        # exceed int32 for many cards (e.g. 128) and large K.
                        dst_base = (
                            buffer_id * buffer_row_size + rank * BLOCK_SIZE_M * pvalue
                        ).to(tl.int64) * K
                        src_base = (global_id_m * BLOCK_SIZE_M * pvalue).to(tl.int64) * K
                        for m_off in range(0, actual_block_size_m, rows_per_put):
                            chunk_rows = tl.minimum(
                                rows_per_put, actual_block_size_m - m_off
                            )
                            libshmem_device.putmem_nbi_lowlevel(
                                peer_mem_put_ptr + dst_base + m_off * K,
                                a_ptr + src_base + m_off * K,
                                chunk_rows * K * dtype.primitive_bitwidth // 8,
                                target_rank,
                                transport=libshmem_device.ACLSHMEM_TRANSPORT_UDMA,
                            )
                        libshmem_device.quiet_lowlevel(
                            target_rank, transport=libshmem_device.ACLSHMEM_TRANSPORT_UDMA
                        )
                        # Pack remote senders consecutively, omitting the receiver itself.
                        ready_slot = rank - (rank > target_rank).to(tl.int32)
                        dl.notify(
                            signal_mem_ptr + (global_id_m * rank_size + ready_slot) * SIG_STRIDE,
                            target_rank,
                            signal=gen,
                            sig_op="set",
                        )
        elif lane == 0 and pid < active_cores and rank_size > 1:
            for global_id_m in range(num_loops_m):
                if global_id_m + buffer_num < num_loops_m:
                    buffer_id = global_id_m % buffer_num
                    gen = global_id_m // buffer_num + 1
                    done_ptr = signal_mem_ptr + (local_done_offset + buffer_id * ncore + pid) * SIG_STRIDE
                    token = dl.wait(done_ptr, 1, "sys", "acquire", waitValue=gen)
                    credit_ptr = dl.consume_token(signal_mem_ptr, token)
                    libshmem_device.quiet_lowlevel(
                        transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
                    )
                    for sender_rank in range(rank_size):
                        if sender_rank != rank:
                            dl.notify(
                                credit_ptr
                                + (remote_consumed_offset + buffer_id * rank_size + rank) * SIG_STRIDE,
                                sender_rank,
                                signal=1,
                                sig_op="add",
                            )

    with ext.scope(core_mode="cube"):
        num_k_blocks = tl.cdiv(K, BLOCK_SIZE_K)
        for global_id_m in range(num_loops_m):
            buffer_id = global_id_m % buffer_num
            gen = global_id_m // buffer_num + 1
            actual_block_size_m = BLOCK_SIZE_M * pvalue
            # process tail block
            if global_id_m == num_loops_m - 1:
                actual_block_size_m = M - global_id_m * BLOCK_SIZE_M * pvalue
            peer_mem_ready_ptr = peer_mem_ptr
            weights = b_ptr
            if rank_size > 1:
                ready_token = dl.wait(
                    signal_mem_ptr + global_id_m * rank_size * SIG_STRIDE,
                    rank_size - 1,
                    "sys",
                    "acquire",
                    waitValue=gen,
                )
                peer_mem_ready_ptr = dl.consume_token(peer_mem_ptr, ready_token)
                # Every PID must observe ready before releasing, including self-only tiles.
                weights = dl.consume_token(b_ptr, ready_token)
            num_tiles_m = tl.cdiv(actual_block_size_m, BLOCK_SIZE_M)
            total_tiles = num_tiles_m * num_loops_n * rank_size
            for block_id in range(pid, total_tiles, ncore):
                block_id_m, block_id_n = gemm_swizzle2d_Nz(
                    block_id,
                    rank_size * BLOCK_SIZE_M * num_tiles_m,
                    N,
                    BLOCK_SIZE_M,
                    BLOCK_SIZE_N,
                )
                rank_idx = block_id_m // num_tiles_m
                tile_m = block_id_m % num_tiles_m
                block_id_m = rank_idx * pvalue + tile_m
                accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                self_offs_am = (
                    global_id_m * BLOCK_SIZE_M * pvalue
                    + tile_m * BLOCK_SIZE_M
                    + tl.arange(0, BLOCK_SIZE_M)
                ).to(tl.int64)
                self_msk_am = self_offs_am[:, None] < M
                peer_offs_am = (
                    buffer_id * buffer_row_size
                    + block_id_m * BLOCK_SIZE_M
                    + tl.arange(0, BLOCK_SIZE_M)
                ).to(tl.int64)
                peer_msk_am = peer_offs_am[:, None] < (
                    buffer_id * buffer_row_size
                    + BLOCK_SIZE_M * rank_idx * pvalue
                    + actual_block_size_m
                )
                offs_bn = block_id_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
                b_col_offs = offs_bn[None, :] * stride_bn
                msk_n = offs_bn[None, :] < N
                for block_id_k in range(num_k_blocks):
                    offs_k = (tl.arange(0, BLOCK_SIZE_K) + block_id_k * BLOCK_SIZE_K).to(
                        tl.int64
                    )
                    if rank_idx == rank:
                        a = tl.load(
                            a_ptr + self_offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak,
                            mask=(offs_k[None, :] < K) & self_msk_am,
                            other=0.0,
                        )
                    else:
                        a = tl.load(
                            peer_mem_ready_ptr + peer_offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak,
                            mask=(offs_k[None, :] < K) & peer_msk_am,
                            other=0.0,
                        )
                    b_ptrs = weights + (
                        offs_k[:, None] * stride_bk + b_col_offs
                    )
                    b = tl.load(b_ptrs, mask=(offs_k[:, None] < K) & msk_n, other=0.0)
                    # We accumulate along the K dimension.
                    accumulator += tl.dot(a, b)
                tl.extra.cann.extension.compile_hint(accumulator, "matmul_at_least_once")
                # -----------------------------------------------------------
                # Write back the block of the output matrix C with masks.
                first_row = (
                    rank_idx.to(tl.int64) * M + global_id_m * BLOCK_SIZE_M * pvalue
                    + tile_m * BLOCK_SIZE_M
                )
                first_col = block_id_n.to(tl.int64) * BLOCK_SIZE_N
                tile_ptr = c_ptr + first_row * stride_cm + first_col * stride_cn
                rows = tl.arange(0, BLOCK_SIZE_M)
                cols = tl.arange(0, BLOCK_SIZE_N)
                offs_cm = first_row + rows
                offs_cn = first_col + cols
                c_ptrs = tile_ptr + stride_cm * rows[:, None] + stride_cn * cols[None, :]
                c_mask = (offs_cm[:, None] < M * (block_id_m // pvalue + 1)) & (
                    offs_cn[None, :] < N
                )
                tl.store(c_ptrs, accumulator, mask=c_mask)
                if global_id_m + buffer_num < num_loops_m and block_id + ncore >= total_tiles and rank_size > 1:
                    # Use the first stored element of the last tile for the release
                    # dependency, without gathering from the full FP32 accumulator.
                    sample = tl.load(tile_ptr, volatile=True).to(tl.float32)
                    completed = sample.to(tl.int32, bitcast=True)
                    done_ptr = signal_mem_ptr + (local_done_offset + buffer_id * ncore + pid) * SIG_STRIDE
                    dl.notify(dl.consume_token(done_ptr, completed), rank, signal=gen, sig_op="set")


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
    ncore = driver.active.utils.get_aicore_num()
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


def _autotune_key(A, B, C, peer_mem, signal_mem, rank, rank_size):
    return (TUNE_SPACE_VERSION, tuple(A.shape), tuple(B.shape), rank_size)


def _prune(config, A, B, *args, **kwargs):
    M, K = A.shape
    N = B.shape[1]
    bm = config["BLOCK_SIZE_M"]
    bn = config["BLOCK_SIZE_N"]
    bk = config["BLOCK_SIZE_K"]
    cm = config["COMM_BLOCK_SIZE_M"]
    ck = config["COMM_BLOCK_SIZE_K"]
    bn_buf = config["buffer_num"]
    pv = config["pvalue"]
    # Keep the tutorial's working 128x256x256 / comm 20x256 tile.
    if config == _TUTORIAL_CONFIG:
        return True
    num_loops_m = math.ceil(M / (bm * pv))
    if bn_buf > num_loops_m:
        return False
    if cm > bm * pv or ck > bk:
        return False
    if bm > M or bn > N or bk > K:
        return False
    # Ascend950 vector UB is 2031616 bits. BiShengIR double-buffers the tile
    # (hivm.multi_buffer = 2).
    ub_bytes = 2031616 // 8
    if cm * ck * A.element_size() * 2 > ub_bytes:
        return False
    return True


@triton_dist.tune.autotune(
    config_space=TUNE_CONFIG_SPACE,
    key_fn=_autotune_key,
    prune_fn=_prune,
)
def _function_autotuned_allgather_gemm(
    A,
    B,
    C,
    peer_mem,
    signal_mem,
    rank,
    rank_size,
    buffer_num=2,
    pvalue=4,
    BLOCK_SIZE_M=128,
    BLOCK_SIZE_N=256,
    BLOCK_SIZE_K=256,
    COMM_BLOCK_SIZE_M=20,
    COMM_BLOCK_SIZE_K=256,
):
    torch.npu.synchronize()
    dist.barrier()
    signal_mem.zero_()
    torch.npu.synchronize()
    dist.barrier()
    allgather_gemm(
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


def allgather_gemm_check_accuracy(C_golden, C_local, rank, rank_size, M, K, N):
    """Compare the final benchmark outputs collectively on every rank."""
    passed = torch.tensor([1], dtype=torch.int32, device=C_local.device)
    error_message = ""
    try:
        torch.testing.assert_close(
            C_golden, C_local.to(torch.float16), rtol=1e-3, atol=1e-3
        )
    except AssertionError as error:
        passed[0] = 0
        error_message = str(error)
    all_passed = [torch.zeros_like(passed) for _ in range(rank_size)]
    dist.all_gather(all_passed, passed)
    dist.barrier()
    for rank_id in range(rank_size):
        if rank == rank_id:
            if passed.item() == 1:
                print(
                    f"  {GREEN}[PASS]{RESET} Rank {rank}: M={M}, K={K}, N={N} "
                    "matches golden.",
                    flush=True,
                )
            else:
                print(
                    f"  {RED}[FAIL]{RESET} Rank {rank}: M={M}, K={K}, N={N} failed. "
                    f"Details:\n{error_message}",
                    flush=True,
                )
        dist.barrier()
    if any(value.item() == 0 for value in all_passed):
        raise AssertionError(
            f"Allgather gemm kernel output does not match Torch Golden "
            f"at M={M}, K={K}, N={N}"
        )


def shmem_init(pe, world_size, pool_bytes):
    """Initialize SHMEM once."""
    init_aclshmem(pe, world_size, pool_bytes, ash.OpEngineType.UDMA)


def _peer_mem_elems(config, world_size, K):
    return (
        config["BLOCK_SIZE_M"]
        * config["pvalue"]
        * world_size
        * config["buffer_num"]
        * max(K, config["BLOCK_SIZE_K"])
    )


def symmetric_memory_size(world_size, int_k_max) -> int:
    """Return the aligned ACLSHMEM heap capacity the tuned cases need.

    Both fp16 peer staging and int32 signal slots are worst-cased over every
    candidate config and page-aligned independently.
    """
    peer_elems = max(
        _peer_mem_elems(config, world_size, int_k_max) for config in TUNE_CONFIG_SPACE
    )
    max_buffer_num = max(config["buffer_num"] for config in TUNE_CONFIG_SPACE)
    signal_elems = signal_mem_elems(world_size, max_buffer_num)
    return _align_page(peer_elems * 2) + _align_page(
        signal_elems * SIGNAL_DTYPE.itemsize
    )


def ash_pool_bytes(world_size, int_k_max) -> int:
    """Symmetric heap: ALLGATHER_GEMM_ASH_SIZE_GB override, else the requirement."""
    override = os.environ.get("ALLGATHER_GEMM_ASH_SIZE_GB")
    pool_bytes = (
        int(override) * 1024 * 1024 * 1024
        if override is not None
        else symmetric_memory_size(world_size, int_k_max)
    )
    if pool_bytes > ACLSHMEM_MAX_LOCAL_SIZE:
        raise ValueError(
            f"symmetric heap of {pool_bytes / 2**30:.2f} GB exceeds the "
            "40 GB ACLSHMEM_MAX_LOCAL_SIZE cap; shrink the sweep or lower "
            "the ALLGATHER_GEMM_ASH_SIZE_GB override"
        )
    return pool_bytes


def _precompile_configs(A, B, C, peer_mem, signal_mem, rank, rank_size):
    """Compile unique specializations on local rank 0 first to avoid cache races."""
    M, K = A.shape
    _, N = B.shape
    ncore = driver.active.utils.get_aicore_num()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    pruned = _function_autotuned_allgather_gemm.get_pruned_config(
        A, B, C, peer_mem, signal_mem, rank, rank_size
    )
    seen = set()
    unique_configs = []
    for cfg in pruned:
        spec_key = (
            cfg["pvalue"],
            cfg["BLOCK_SIZE_M"],
            cfg["BLOCK_SIZE_N"],
            cfg["BLOCK_SIZE_K"],
            cfg["COMM_BLOCK_SIZE_M"],
            cfg["COMM_BLOCK_SIZE_K"],
        )
        if spec_key not in seen:
            seen.add(spec_key)
            unique_configs.append(cfg)

    def _compile_all():
        for cfg in unique_configs:
            kernel_allgather_gemm.warmup(
                A,
                B,
                C,
                peer_mem,
                signal_mem,
                rank,
                rank_size,
                cfg["buffer_num"],
                M,
                N,
                K,
                A.stride(0),
                A.stride(1),
                B.stride(0),
                B.stride(1),
                C.stride(0),
                C.stride(1),
                cfg["pvalue"],
                cfg["BLOCK_SIZE_M"],
                cfg["BLOCK_SIZE_N"],
                cfg["BLOCK_SIZE_K"],
                cfg["COMM_BLOCK_SIZE_M"],
                cfg["COMM_BLOCK_SIZE_K"],
                SIGNAL_STRIDE,
                disable_auto_inject_block_sync=True,
                grid=(ncore, 1, 1),
            )

    if local_rank == 0:
        _compile_all()
    dist.barrier()
    if local_rank != 0:
        _compile_all()
    dist.barrier()


def run_test_case(M, N, K, pe, world_size, dtype, process_group, manifest):
    local_pe = int(os.environ["LOCAL_RANK"])
    peer_mem_size = max(
        _peer_mem_elems(config, world_size, K) for config in TUNE_CONFIG_SPACE
    )
    max_buffer_num = max(config["buffer_num"] for config in TUNE_CONFIG_SPACE)
    max_stages = max(
        math.ceil(M / (config["BLOCK_SIZE_M"] * config["pvalue"]))
        for config in TUNE_CONFIG_SPACE
    )
    signal_size = signal_mem_elems(
        world_size, max_buffer_num, stages=max_stages
    )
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
    A_local = torch.randn([M, K], dtype=dtype).npu()
    B = torch.randn([K, N], dtype=dtype).npu()
    C = torch.zeros([M * world_size, N], dtype=torch.float32).npu()

    # Compute golden reference using torch.distributed.all_gather
    C_golden = torch_allgather_gemm(A_local, B, world_size)
    _precompile_configs(A_local, B, C, peer_mem, signal_mem, pe, world_size)
    _function_autotuned_allgather_gemm(
        A_local,
        B,
        C,
        peer_mem,
        signal_mem,
        pe,
        world_size,
        autotune=True,
        autotune_pg=process_group,
    )
    torch.npu.synchronize()
    allgather_gemm_check_accuracy(C_golden, C, pe, world_size, M, K, N)

    key = _autotune_key(A_local, B, C, peer_mem, signal_mem, pe, world_size)
    best = _function_autotuned_allgather_gemm.best_configs.get(key)
    if pe == 0 and best is not None:
        record = {
            "M": M,
            "K": K,
            "N": N,
            "BLOCK_SIZE_M": best["BLOCK_SIZE_M"],
            "BLOCK_SIZE_N": best["BLOCK_SIZE_N"],
            "BLOCK_SIZE_K": best["BLOCK_SIZE_K"],
            "COMM_BLOCK_SIZE_M": best["COMM_BLOCK_SIZE_M"],
            "COMM_BLOCK_SIZE_K": best["COMM_BLOCK_SIZE_K"],
            "buffer_num": best["buffer_num"],
            "pvalue": best["pvalue"],
        }
        manifest.append(record)
        print(f"  [TUNE] {record}", flush=True)

    ash.aclshmem_free_tensor(signal_mem)
    ash.aclshmem_free_tensor(peer_mem)
    dist.barrier()


def run_test_distributed():
    pe = dist.get_rank()
    local_pe = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    process_group = dist.new_group(ranks=list(range(world_size)))
    dtype = torch.float16
    test_cases = [(4096, 4096, 4096)]
    manifest_path = os.environ.get(
        "ALLGATHER_GEMM_MANIFEST",
        "allgather_gemm_udma_autotune_manifest.json",
    )
    manifest = []

    k_max = max(K for _, _, K in test_cases)
    _td_utils._TRITON_DIST_LOCAL_WORLD_SIZE = int(
        os.environ.get("LOCAL_WORLD_SIZE", world_size)
    )
    shmem_init(pe, world_size, ash_pool_bytes(world_size, k_max))
    if pe == 0:
        print(
            f"{BOLD}[START]{RESET} Autotune allgather-gemm UDMA "
            f"({len(test_cases)} cases) on world_size={world_size}...",
            flush=True,
        )
    try:
        for case_idx, (M, N, K) in enumerate(test_cases):
            dist.barrier()
            if pe == 0:
                print(
                    f"\n{BOLD}Test Case {case_idx + 1}/{len(test_cases)}:{RESET} "
                    f"M={M}, N={N}, K={K}",
                    flush=True,
                )
            run_test_case(M, N, K, pe, world_size, dtype, process_group, manifest)
        if pe == 0 and manifest_path:
            with open(manifest_path, "w") as file:
                json.dump({"configs": manifest}, file, indent=2)
            print(f"[MANIFEST] wrote {manifest_path}")
    finally:
        _ = ash.aclshmem_finalize()


if __name__ == "__main__":
    local_pe = int(os.environ["LOCAL_RANK"])
    pe = int(os.environ["RANK"])
    torch.npu.set_device(local_pe)
    dist.init_process_group(backend="hccl", rank=pe)
    world_size = dist.get_world_size()
    print(f"[INFO] Rank {local_pe} of {world_size} initialized")
    dist.barrier()
    run_test_distributed()
    if local_pe == 0:
        print(f"\n{GREEN}[SUCCESS]{RESET} Allgather-gemm UDMA autotune verified.")
