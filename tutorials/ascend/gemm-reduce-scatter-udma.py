# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
import math
import os

import shmem as ash
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import triton
import triton.language as tl
import triton_dist.language as dl
from triton.runtime import driver
from triton.language.extra.cann.extension import sub_vec_id
from triton_dist.language.extra import libshmem_device
from triton_dist.language.extra.ascend.algorithm import gemm_swizzle2d_Nz
from utils import ACLSHMEM_MAX_LOCAL_SIZE, SHMEM_PAGE_SIZE, init_aclshmem


def _ash_pool_bytes(required: int) -> int:
    """Symmetric heap: GEMM_REDUCE_SCATTER_ASH_SIZE_GB override, else the requirement, page-aligned."""
    override = os.environ.get("GEMM_REDUCE_SCATTER_ASH_SIZE_GB")
    pool_bytes = (
        int(override) * 1024 * 1024 * 1024
        if override is not None
        else -(-required // SHMEM_PAGE_SIZE) * SHMEM_PAGE_SIZE
    )
    if pool_bytes > ACLSHMEM_MAX_LOCAL_SIZE:
        raise ValueError(
            f"symmetric heap of {pool_bytes / 2**30:.2f} GB exceeds the "
            "40 GB ACLSHMEM_MAX_LOCAL_SIZE cap; shrink the sweep or lower "
            "the GEMM_REDUCE_SCATTER_ASH_SIZE_GB override"
        )
    return pool_bytes

# ANSI color codes
GREEN = "\033[92m"
RED = "\033[91m"
CYAN = "\033[96m"
RESET = "\033[0m"
BOLD = "\033[1m"
@triton.jit
def kernel_gemm_reduce_scatter(
    a_ptr,
    b_ptr,
    c_ptr,
    C_local_ptr,
    recv_mem_ptr,
    signal_mem_ptr,
    rank,
    rank_size,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    pvalue: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    ELEM_BYTES: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
):
    subblock_idx = sub_vec_id()
    ncore = tl.num_programs(axis=0)
    pid = tl.program_id(axis=0)
    elem_bytes = ELEM_BYTES  # C_local / recv_mem element size (fp16 or fp32)
    m_per_rank = M // rank_size
    blocks_per_rank = tl.cdiv(m_per_rank, BLOCK_SIZE_M)
    num_loops_n = tl.cdiv(N, BLOCK_SIZE_N)
    per_rank_tiles = blocks_per_rank * num_loops_n
    total_loops = per_rank_tiles * rank_size
    num_k_blocks = tl.cdiv(K, BLOCK_SIZE_K)
    # Round the per-round batch up to a rank_size multiple so the last round's
    # tile count stays divisible by rank_size for every world size (2..128).
    loop_num_per_comm = tl.cdiv(ncore * pvalue, rank_size) * rank_size
    num_loops_comm = tl.cdiv(total_loops, loop_num_per_comm)
    # Fixed per-(round, rank) stride of the per-block ready-flag region.
    max_blocks_per_rank = loop_num_per_comm // rank_size
    N_SPLIT: tl.constexpr = 4
    COLS: tl.constexpr = BLOCK_SIZE_N // N_SPLIT
    offs_rm = tl.arange(0, BLOCK_SIZE_M)

    for global_id in range(num_loops_comm):
        actual_loop_num = loop_num_per_comm
        if global_id == num_loops_comm - 1:
            actual_loop_num = total_loops - global_id * loop_num_per_comm
        num_blocks_per_rank = actual_loop_num // rank_size
        for block_id in range(pid, actual_loop_num, ncore):
            rank_idx = block_id // num_blocks_per_rank
            block_id_local = block_id % num_blocks_per_rank
            tile_in_rank = (
                global_id * loop_num_per_comm // rank_size + block_id_local
            )
            block_id_m, block_id_n = gemm_swizzle2d_Nz(
                tile_in_rank,
                m_per_rank,
                N,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
            )
            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            matmul_offs_am = (
                m_per_rank * rank_idx
                + block_id_m * BLOCK_SIZE_M
                + tl.arange(0, BLOCK_SIZE_M)
            )
            matmul_msk_am = matmul_offs_am[:, None] < (m_per_rank * (rank_idx + 1))
            offs_bn = block_id_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            msk_n = offs_bn[None, :] < N
            for block_id_k in range(num_k_blocks):
                offs_k = tl.arange(0, BLOCK_SIZE_K) + block_id_k * BLOCK_SIZE_K
                a_ptrs = a_ptr + (
                    matmul_offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
                )
                b_ptrs = b_ptr + (
                    offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
                )
                a = tl.load(
                    a_ptrs, mask=(offs_k[None, :] < K) & matmul_msk_am, other=0.0
                )
                b = tl.load(b_ptrs, mask=(offs_k[:, None] < K) & msk_n, other=0.0)
                accumulator += tl.dot(a, b)
            tl.extra.cann.extension.compile_hint(accumulator, "matmul_at_least_once")
            c = accumulator
            offs_c_local_mem_m = (
                global_id * loop_num_per_comm * BLOCK_SIZE_M
                + block_id * BLOCK_SIZE_M
                + tl.arange(0, BLOCK_SIZE_M)
            )
            offs_c_local_mem_n = tl.arange(0, BLOCK_SIZE_N)
            C_local_ptrs = (
                C_local_ptr
                + BLOCK_SIZE_N * offs_c_local_mem_m[:, None]
                + offs_c_local_mem_n[None, :]
            )
            tl.store(C_local_ptrs, c)
            # This block belongs to rank_idx's reduce slice, so only that card
            # needs it: publish a per-block ready flag (SET, idempotent) to the
            # slice owner instead of a mix-core barrier_all. The owner waits for
            # all of its slice's block flags, so no add-counting is needed.
            libshmem_device.quiet_lowlevel(
                transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
            )
            # The self slice is covered by barrier_all_vec(), so a rank does not
            # notify itself; only peers need the ready flag.
            if rank_idx != rank:
                dl.notify(
                    signal_mem_ptr
                    + (
                        (global_id * rank_size + rank) * max_blocks_per_rank
                        + block_id_local
                    )
                    * SIGNAL_STRIDE,
                    tl.cast(rank_idx, tl.int32),
                    signal=1,
                    sig_op="set",
                )
        if subblock_idx == 0 :
            for src_rank in range(pid, rank_size, ncore):
                if src_rank != rank:
                    token = dl.wait(
                        signal_mem_ptr
                        + (
                            (global_id * rank_size + src_rank)
                            * max_blocks_per_rank
                        )
                        * SIGNAL_STRIDE,
                        num_blocks_per_rank,
                        "sys",
                        "acquire",
                        waitValue=1,
                    )
                    src_ptr = dl.consume_token(
                        C_local_ptr
                        + (
                            global_id * loop_num_per_comm
                            + rank * num_blocks_per_rank
                        )
                        * BLOCK_SIZE_M
                        * BLOCK_SIZE_N,
                        token,
                    )
                    dst_ptr = recv_mem_ptr + (
                        global_id * loop_num_per_comm
                        + src_rank * num_blocks_per_rank
                    ) * BLOCK_SIZE_M * BLOCK_SIZE_N
                    cur_nbytes = (
                        num_blocks_per_rank * BLOCK_SIZE_M * BLOCK_SIZE_N * elem_bytes
                    )
                    libshmem_device.getmem(
                        dst_ptr,
                        src_ptr,
                        cur_nbytes,
                        src_rank,
                    )
        libshmem_device.barrier_all_vec()
        if subblock_idx==1:
            # barrier_all_vec() above already orders every core's C_local write
            # (flushed by quiet_lowlevel) before this reduce, so the local slice
            # is ready without a separate self-slot wait.
            total_work = num_blocks_per_rank * N_SPLIT
            for work_id in range(pid, total_work, ncore):
                block_id_local = work_id // N_SPLIT
                n_part = work_id % N_SPLIT
                tile_in_rank = (
                    global_id * loop_num_per_comm // rank_size + block_id_local
                )
                block_id_m, block_id_n = gemm_swizzle2d_Nz(
                    tile_in_rank,
                    m_per_rank,
                    N,
                    BLOCK_SIZE_M,
                    BLOCK_SIZE_N,
                )
                offs_rn = n_part * COLS + tl.arange(0, COLS)
                offs_cm = block_id_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
                offs_cn = block_id_n * BLOCK_SIZE_N + offs_rn
                c_offs = stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
                c_mask = (offs_cm[:, None] < m_per_rank) & (offs_cn[None, :] < N)
                accum = tl.zeros((BLOCK_SIZE_M, COLS), dtype=tl. float16)
                for src_rank in range(rank_size):
                    slot_row = (
                        global_id * loop_num_per_comm
                        + src_rank * num_blocks_per_rank
                        + block_id_local
                    ) * BLOCK_SIZE_M
                    slot_mask = (offs_rm[:, None] < BLOCK_SIZE_M) & (offs_rn[None, :] < BLOCK_SIZE_N)
                    if src_rank != rank:
                        peer_slot_ptrs = recv_mem_ptr + (
                            (slot_row + offs_rm[:, None]) * BLOCK_SIZE_N
                            + offs_rn[None, :]
                        )
                        c_temp = tl.load(peer_slot_ptrs, mask=slot_mask, other=0.0)
                    else:
                        local_slot_ptrs = C_local_ptr + (
                            (slot_row + offs_rm[:, None]) * BLOCK_SIZE_N
                            + offs_rn[None, :]
                        )
                        c_temp = tl.load(local_slot_ptrs, mask=slot_mask, other=0.0)
                    accum += c_temp
                tl.store(c_ptr + c_offs, accum, mask=c_mask)


@triton.jit
def kernel_gemm_reduce_scatter_streamk(
    a_ptr,
    b_ptr,
    c_ptr,
    C_local_ptr,
    recv_mem_ptr,
    signal_mem_ptr,
    rank,
    rank_size,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    pvalue: tl.constexpr,
    DP_TILES: tl.constexpr,
    K_SPLIT: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    ELEM_BYTES: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
):
    """StreamK GEMM + reduce-scatter: DP head tiles, K-split tail tiles."""
    subblock_idx = sub_vec_id()
    ncore = tl.num_programs(axis=0)
    pid = tl.program_id(axis=0)
    elem_bytes = ELEM_BYTES  # fp32 for streamk: K-split partials accumulate exactly

    m_per_rank = M // rank_size
    blocks_per_rank = tl.cdiv(m_per_rank, BLOCK_SIZE_M)
    num_loops_n = tl.cdiv(N, BLOCK_SIZE_N)
    per_rank_tiles = blocks_per_rank * num_loops_n
    total_loops = per_rank_tiles * rank_size  # 标准区总 tile 数（全局）

    # Round up to a rank_size multiple so the last round's tile count stays
    # divisible by rank_size for every world size (2..128).
    per_comm_batch_tiles = tl.cdiv(ncore * pvalue, rank_size) * rank_size
    num_comm_round = tl.cdiv(total_loops, per_comm_batch_tiles)
    per_rank_per_round = per_comm_batch_tiles // rank_size  # 每轮每 rank 标称 tile 数
    # Per-(round, rank) tile stride; each tile owns K_SPLIT ready sub-slots.
    max_tiles_per_rank = per_rank_per_round

    N_SPLIT: tl.constexpr = 4
    COLS: tl.constexpr = BLOCK_SIZE_N // N_SPLIT
    offs_rm = tl.arange(0, BLOCK_SIZE_M)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    # K 分片参数
    slice_k = tl.cdiv(K, K_SPLIT)
    max_k_tiles = tl.cdiv(slice_k, BLOCK_SIZE_K)

    for global_id in range(num_comm_round):
        batch_start_tile = global_id * per_comm_batch_tiles
        batch_end_tile = tl.minimum(batch_start_tile + per_comm_batch_tiles, total_loops)
        batch_std_tiles = batch_end_tile - batch_start_tile  # 本轮标准区实际 tile 数
        num_tile_per_rank = batch_std_tiles // rank_size  # 本轮每 rank 实际 tile 数

        # 本轮 DP / tail tile 数量
        batch_dp = tl.maximum(0, tl.minimum(batch_std_tiles, DP_TILES - batch_start_tile))
        batch_tail = batch_std_tiles - batch_dp
        batch_total_work = batch_dp + batch_tail * K_SPLIT  # 本轮总工作单元数

        # ---------------- Stage 1: GEMM 全量写入 C_local ----------------
        for work_idx in range(pid, batch_total_work, ncore):
            # 计算当前 tile 在本轮标准区中的位置 pos，以及对应全局 tile ID
            if work_idx < batch_dp:
                # DP tile
                pos = work_idx
                global_tile_id = batch_start_tile + pos
                slot_elem = global_tile_id  # 标准区槽位

                rank_idx = pos // num_tile_per_rank
                block_id_local = pos % num_tile_per_rank
                tile_in_rank = global_id * per_rank_per_round + block_id_local

                block_id_m, block_id_n = gemm_swizzle2d_Nz(
                    tile_in_rank, m_per_rank, N,
                    BLOCK_SIZE_M, BLOCK_SIZE_N,
                )

                matmul_offs_am = (
                    m_per_rank * rank_idx
                    + block_id_m * BLOCK_SIZE_M
                    + tl.arange(0, BLOCK_SIZE_M)
                )
                matmul_msk_am = matmul_offs_am[:, None] < (m_per_rank * (rank_idx + 1))
                offs_bn = block_id_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
                msk_n = offs_bn[None, :] < N

                accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                num_k_blocks = tl.cdiv(K, BLOCK_SIZE_K)
                for block_id_k in range(num_k_blocks):
                    offs_kk = block_id_k * BLOCK_SIZE_K + offs_k
                    a_ptrs = a_ptr + matmul_offs_am[:, None] * stride_am + offs_kk[None, :] * stride_ak
                    b_ptrs = b_ptr + offs_kk[:, None] * stride_bk + offs_bn[None, :] * stride_bn
                    a = tl.load(a_ptrs, mask=(offs_kk[None, :] < K) & matmul_msk_am, other=0.0)
                    b = tl.load(b_ptrs, mask=(offs_kk[:, None] < K) & msk_n, other=0.0)
                    accumulator += tl.dot(a, b)
                tl.extra.cann.extension.compile_hint(accumulator, "matmul_at_least_once")
                c_part = accumulator
                offs_c_local_mem_m = (
                    slot_elem * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
                )
                offs_cl_n = tl.arange(0, BLOCK_SIZE_N)
                cl_ptr = (C_local_ptr + offs_c_local_mem_m[:, None] * BLOCK_SIZE_N + offs_cl_n[None, :])
                tl.store(cl_ptr, c_part)
                # DP tile is written once; mark all K_SPLIT sub-slots ready so
                # the owner's uniform `num_tile_per_rank * K_SPLIT` wait passes.
                libshmem_device.quiet_lowlevel(
                    transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
                )
                # The self slice is covered by barrier_all_vec(), so a rank does
                # not notify itself; only peers need the ready flag.
                if rank_idx != rank:
                    for dp_ks in range(K_SPLIT):
                        dl.notify(
                            signal_mem_ptr
                            + (
                                (global_id * rank_size + rank)
                                * max_tiles_per_rank
                                * K_SPLIT
                                + block_id_local * K_SPLIT
                                + dp_ks
                            )
                            * SIGNAL_STRIDE,
                            tl.cast(rank_idx, tl.int32),
                            signal=1,
                            sig_op="set",
                        )

            else:
                # Tail tile（K 分片）
                sk_idx = work_idx - batch_dp
                tail_in_batch = sk_idx // K_SPLIT
                ks = sk_idx % K_SPLIT
                pos = batch_dp + tail_in_batch
                global_tile_id = batch_start_tile + pos
                # 原子累加：K 分片 partial 直接 atomic_add 到标准区槽位

                k_begin = ks * slice_k
                k_end = tl.minimum(k_begin + slice_k, K)

                rank_idx = pos // num_tile_per_rank
                block_id_local = pos % num_tile_per_rank
                tile_in_rank = global_id * per_rank_per_round + block_id_local

                block_id_m, block_id_n = gemm_swizzle2d_Nz(
                    tile_in_rank, m_per_rank, N,
                    BLOCK_SIZE_M, BLOCK_SIZE_N,
                )

                matmul_offs_am = (
                    m_per_rank * rank_idx
                    + block_id_m * BLOCK_SIZE_M
                    + tl.arange(0, BLOCK_SIZE_M)
                )
                matmul_msk_am = matmul_offs_am[:, None] < (m_per_rank * (rank_idx + 1))
                offs_bn = block_id_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
                msk_n = offs_bn[None, :] < N

                accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                for kt in range(max_k_tiles):
                    offs_kk = k_begin + kt * BLOCK_SIZE_K + offs_k
                    a_ptrs = a_ptr + matmul_offs_am[:, None] * stride_am + offs_kk[None, :] * stride_ak
                    b_ptrs = b_ptr + offs_kk[:, None] * stride_bk + offs_bn[None, :] * stride_bn
                    a = tl.load(a_ptrs, mask=(offs_kk[None, :] < k_end) & matmul_msk_am, other=0.0)
                    b = tl.load(b_ptrs, mask=(offs_kk[:, None] < k_end) & msk_n, other=0.0)
                    accumulator += tl.dot(a, b)

                tl.extra.cann.extension.compile_hint(accumulator, "matmul_at_least_once")
                c_part = accumulator

                # K 分片乘法结果：原子累加到标准区槽位（global_tile_id）
                offs_c_local_mem_m = (
                    global_tile_id * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
                )
                offs_cl_n = tl.arange(0, BLOCK_SIZE_N)
                cl_ptr = (C_local_ptr + offs_c_local_mem_m[:, None] * BLOCK_SIZE_N + offs_cl_n[None, :])
                tl.atomic_add(cl_ptr, c_part)
                # A tail tile is accumulated by K_SPLIT partials.  Each partial
                # publishes its own (tile, ks) sub-slot once its atomic_add is
                # visible; the owner waits for all K_SPLIT sub-slots, so no
                # atomic counter / conditional notify is needed.
                libshmem_device.quiet_lowlevel(
                    transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
                )
                # The self slice is covered by barrier_all_vec(), so a rank does
                # not notify itself; only peers need the ready flag.
                if rank_idx != rank:
                    dl.notify(
                        signal_mem_ptr
                        + (
                            (global_id * rank_size + rank)
                            * max_tiles_per_rank
                            * K_SPLIT
                            + block_id_local * K_SPLIT
                            + ks
                        )
                        * SIGNAL_STRIDE,
                        tl.cast(rank_idx, tl.int32),
                        signal=1,
                        sig_op="set",
                    )

        # ---------------- Stage 3: Reduce-Scatter ----------------
        if subblock_idx == 0:
            # 3.1 getmem 拉取对端标准区数据
            for src_rank in range(pid, rank_size, ncore):
                if src_rank != rank:
                    token = dl.wait(
                        signal_mem_ptr
                        + (
                            (global_id * rank_size + src_rank)
                            * max_tiles_per_rank
                            * K_SPLIT
                        )
                        * SIGNAL_STRIDE,
                        num_tile_per_rank * K_SPLIT,
                        "sys",
                        "acquire",
                        waitValue=1,
                    )
                    src_ptr = dl.consume_token(
                        C_local_ptr
                        + (
                            global_id * per_comm_batch_tiles
                            + rank * num_tile_per_rank
                        )
                        * BLOCK_SIZE_M
                        * BLOCK_SIZE_N,
                        token,
                    )
                    dst_ptr = recv_mem_ptr + (
                        global_id * per_comm_batch_tiles
                        + src_rank * num_tile_per_rank
                    ) * BLOCK_SIZE_M * BLOCK_SIZE_N
                    cur_nbytes = num_tile_per_rank * BLOCK_SIZE_M * BLOCK_SIZE_N * elem_bytes
                    libshmem_device.getmem(
                        dst_ptr, src_ptr, cur_nbytes, src_rank,
                    )

        libshmem_device.barrier_all_vec()
        if subblock_idx == 0:
            # barrier_all_vec() above already orders every core's C_local write
            # (flushed by quiet_lowlevel) before this reduce, so the local slice
            # is ready without a separate self-slot wait.
            total_work = num_tile_per_rank * N_SPLIT
            for work_id in range(pid, total_work, ncore):
                block_id_local = work_id // N_SPLIT
                n_part = work_id % N_SPLIT
                tile_in_rank = (
                    global_id * per_rank_per_round + block_id_local
                )
                block_id_m, block_id_n = gemm_swizzle2d_Nz(
                    tile_in_rank, m_per_rank, N,
                    BLOCK_SIZE_M, BLOCK_SIZE_N,
                )

                offs_rn = n_part * COLS + tl.arange(0, COLS)
                offs_cm = block_id_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
                offs_cn = block_id_n * BLOCK_SIZE_N + offs_rn
                c_offs = stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
                c_mask = (offs_cm[:, None] < m_per_rank) & (offs_cn[None, :] < N)

                accum = tl.zeros((BLOCK_SIZE_M, COLS), dtype=tl.float32)
                for src_rank in range(rank_size):
                    slot_row = (
                        global_id * per_comm_batch_tiles
                        + src_rank * num_tile_per_rank
                        + block_id_local
                    ) * BLOCK_SIZE_M
                    slot_mask = (offs_rm[:, None] < BLOCK_SIZE_M) & (offs_rn[None, :] < BLOCK_SIZE_N)

                    if src_rank != rank:
                        peer_slot_ptrs = recv_mem_ptr + (
                            (slot_row + offs_rm[:, None]) * BLOCK_SIZE_N
                            + offs_rn[None, :]
                        )
                        c_temp = tl.load(peer_slot_ptrs, mask=slot_mask, other=0.0)
                    else:
                        local_slot_ptrs = C_local_ptr + (
                            (slot_row + offs_rm[:, None]) * BLOCK_SIZE_N
                            + offs_rn[None, :]
                        )
                        c_temp = tl.load(local_slot_ptrs, mask=slot_mask, other=0.0)
                    accum += c_temp

                tl.store(c_ptr + c_offs, accum, mask=c_mask)


@triton.jit
def kernel_gemm_reduce_scatter_b_full_load(
    a_ptr,
    b_ptr,
    c_ptr,
    C_local_ptr,
    recv_mem_ptr,
    signal_mem_ptr,
    rank,
    rank_size,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    pvalue: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    ELEM_BYTES: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
):
    """B_FULL_LOAD GEMM + reduce-scatter (whole B resident, A streamed over M)."""
    subblock_idx = sub_vec_id()
    ncore = tl.num_programs(axis=0)
    pid = tl.program_id(axis=0)
    elem_bytes = ELEM_BYTES  # C_local / recv_mem element size (fp16 or fp32)
    m_per_rank = M // rank_size
    blocks_per_rank = tl.cdiv(m_per_rank, BLOCK_SIZE_M)
    num_loops_n = tl.cdiv(N, BLOCK_SIZE_N)
    per_rank_tiles = blocks_per_rank * num_loops_n
    total_loops = per_rank_tiles * rank_size
    # Round the per-round batch up to a rank_size multiple so the last round's
    # tile count stays divisible by rank_size for every world size (2..128).
    loop_num_per_comm = tl.cdiv(ncore * pvalue, rank_size) * rank_size
    num_loops_comm = tl.cdiv(total_loops, loop_num_per_comm)
    # Fixed per-(round, rank) stride of the per-block ready-flag region.
    max_blocks_per_rank = loop_num_per_comm // rank_size
    N_SPLIT: tl.constexpr = 4
    COLS: tl.constexpr = BLOCK_SIZE_N // N_SPLIT
    offs_rm = tl.arange(0, BLOCK_SIZE_M)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_n = tl.arange(0, BLOCK_SIZE_N)
    k_mask = offs_k[:, None] < K
    n_mask = offs_n[None, :] < N

    # whole B resident: [BLOCK_SIZE_K, BLOCK_SIZE_N] mask-truncated to [K, N]
    b = tl.load(
        b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
        mask=k_mask & n_mask, other=0.0,
    )

    for global_id in range(num_loops_comm):
        actual_loop_num = loop_num_per_comm
        if global_id == num_loops_comm - 1:
            actual_loop_num = total_loops - global_id * loop_num_per_comm
        num_blocks_per_rank = actual_loop_num // rank_size
        for block_id in range(pid, actual_loop_num, ncore):
            rank_idx = block_id // num_blocks_per_rank
            block_id_local = block_id % num_blocks_per_rank
            tile_in_rank = (
                global_id * loop_num_per_comm // rank_size + block_id_local
            )
            block_id_m, block_id_n = gemm_swizzle2d_Nz(
                tile_in_rank,
                m_per_rank,
                N,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
            )
            matmul_offs_am = (
                m_per_rank * rank_idx
                + block_id_m * BLOCK_SIZE_M
                + tl.arange(0, BLOCK_SIZE_M)
            )
            matmul_msk_am = matmul_offs_am[:, None] < (m_per_rank * (rank_idx + 1))
            offs_bn = block_id_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            msk_n = offs_bn[None, :] < N
            # single full-K dot against resident B (b_full_load body)
            a = tl.load(
                a_ptr + matmul_offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak,
                mask=(offs_k[None, :] < K) & matmul_msk_am, other=0.0,
            )
            accumulator = tl.dot(a, b)
            tl.extra.cann.extension.compile_hint(accumulator, "matmul_at_least_once")
            c = accumulator
            offs_c_local_mem_m = (
                global_id * loop_num_per_comm * BLOCK_SIZE_M
                + block_id * BLOCK_SIZE_M
                + tl.arange(0, BLOCK_SIZE_M)
            )
            offs_c_local_mem_n = tl.arange(0, BLOCK_SIZE_N)
            C_local_ptrs = (
                C_local_ptr
                + BLOCK_SIZE_N * offs_c_local_mem_m[:, None]
                + offs_c_local_mem_n[None, :]
            )
            tl.store(C_local_ptrs, c)
            # Per-block ready flag to the reduce-slice owner (see basic kernel).
            libshmem_device.quiet_lowlevel(
                transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
            )
            # The self slice is covered by barrier_all_vec(), so a rank does not
            # notify itself; only peers need the ready flag.
            if rank_idx != rank:
                dl.notify(
                    signal_mem_ptr
                    + (
                        (global_id * rank_size + rank) * max_blocks_per_rank
                        + block_id_local
                    )
                    * SIGNAL_STRIDE,
                    tl.cast(rank_idx, tl.int32),
                    signal=1,
                    sig_op="set",
                )
        if subblock_idx == 0:
            for src_rank in range(pid, rank_size, ncore):
                if src_rank != rank:
                    token = dl.wait(
                        signal_mem_ptr
                        + (
                            (global_id * rank_size + src_rank)
                            * max_blocks_per_rank
                        )
                        * SIGNAL_STRIDE,
                        num_blocks_per_rank,
                        "sys",
                        "acquire",
                        waitValue=1,
                    )
                    src_ptr = dl.consume_token(
                        C_local_ptr
                        + (
                            global_id * loop_num_per_comm
                            + rank * num_blocks_per_rank
                        )
                        * BLOCK_SIZE_M
                        * BLOCK_SIZE_N,
                        token,
                    )
                    dst_ptr = recv_mem_ptr + (
                        global_id * loop_num_per_comm
                        + src_rank * num_blocks_per_rank
                    ) * BLOCK_SIZE_M * BLOCK_SIZE_N
                    cur_nbytes = (
                        num_blocks_per_rank * BLOCK_SIZE_M * BLOCK_SIZE_N * elem_bytes
                    )
                    libshmem_device.getmem(
                        dst_ptr,
                        src_ptr,
                        cur_nbytes,
                        src_rank,
                    )
        libshmem_device.barrier_all_vec()
        if subblock_idx == 0:
            # barrier_all_vec() above already orders every core's C_local write
            # (flushed by quiet_lowlevel) before this reduce, so the local slice
            # is ready without a separate self-slot wait.
            total_work = num_blocks_per_rank * N_SPLIT
            for work_id in range(pid, total_work, ncore):
                block_id_local = work_id // N_SPLIT
                n_part = work_id % N_SPLIT
                tile_in_rank = (
                    global_id * loop_num_per_comm // rank_size + block_id_local
                )
                block_id_m, block_id_n = gemm_swizzle2d_Nz(
                    tile_in_rank,
                    m_per_rank,
                    N,
                    BLOCK_SIZE_M,
                    BLOCK_SIZE_N,
                )
                offs_rn = n_part * COLS + tl.arange(0, COLS)
                offs_cm = block_id_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
                offs_cn = block_id_n * BLOCK_SIZE_N + offs_rn
                c_offs = stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
                c_mask = (offs_cm[:, None] < m_per_rank) & (offs_cn[None, :] < N)
                accum = tl.zeros((BLOCK_SIZE_M, COLS), dtype=tl.float32)
                for src_rank in range(rank_size):
                    slot_row = (
                        global_id * loop_num_per_comm
                        + src_rank * num_blocks_per_rank
                        + block_id_local
                    ) * BLOCK_SIZE_M
                    slot_mask = (offs_rm[:, None] < BLOCK_SIZE_M) & (offs_rn[None, :] < BLOCK_SIZE_N)
                    if src_rank != rank:
                        peer_slot_ptrs = recv_mem_ptr + (
                            (slot_row + offs_rm[:, None]) * BLOCK_SIZE_N
                            + offs_rn[None, :]
                        )
                        c_temp = tl.load(peer_slot_ptrs, mask=slot_mask, other=0.0)
                    else:
                        local_slot_ptrs = C_local_ptr + (
                            (slot_row + offs_rm[:, None]) * BLOCK_SIZE_N
                            + offs_rn[None, :]
                        )
                        c_temp = tl.load(local_slot_ptrs, mask=slot_mask, other=0.0)
                    accum += c_temp
                tl.store(c_ptr + c_offs, accum, mask=c_mask)


_RS_KERNELS = {
    "basic": kernel_gemm_reduce_scatter,
    "streamk": kernel_gemm_reduce_scatter_streamk,
    "b_full_load": kernel_gemm_reduce_scatter_b_full_load,
}


def calc_streamk_split(M, N, K, BLOCK_SIZE_M, BLOCK_SIZE_N, ncore=None):
    """Return (DP_TILES, K_SPLIT) for the StreamK template.

    SK-SK (tile count <= ncore/2) K-splits every tile; otherwise the head tiles
    are full-K DP and the remainder is K-split.  Mirrors the routing in
    ttt.py's _calc_streamk_split so the CSV replay matches the tuned launch.
    """
    ncore = ncore if ncore is not None else driver.active.utils.get_aicore_num()
    m_cnt = -(-M // BLOCK_SIZE_M)
    n_cnt = -(-N // BLOCK_SIZE_N)
    total_mn_cnt = m_cnt * n_cnt
    if total_mn_cnt <= ncore // 2:
        return 0, ncore // total_mn_cnt
    rem = total_mn_cnt % ncore
    if rem == 0:
        return total_mn_cnt, 1
    dp_tiles = total_mn_cnt - rem
    tail_k_cnt = ncore // rem
    sk_single_core_k = -(-K // tail_k_cnt)
    return dp_tiles, -(-K // sk_single_core_k)


def launch_rs_gemm(
    template,
    A,
    B,
    C,
    C_local,
    recv_mem,
    signal_mem,
    rank,
    rank_size,
    pvalue,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    BLOCK_SIZE_K,
    SIGNAL_STRIDE,
    limit_auto_multi_buffer="no-l0c",
    unit_flag=False,
):
    """Launch one of the three RS-fused GEMM templates.

    ``C_local`` / ``recv_mem`` may be fp16 or fp32; the kernels derive their
    getmem byte count from ``C_local.element_size()``, so streamk can run its
    K-split partials in fp32 while basic / b_full_load stay fp16.
    """
    M, K = A.shape
    _, N = B.shape
    ncore = driver.active.utils.get_aicore_num()
    kernel = _RS_KERNELS[template]
    elem_bytes = C_local.element_size()
    if template == "b_full_load":
        if BLOCK_SIZE_M * BLOCK_SIZE_K * 4 + BLOCK_SIZE_N * BLOCK_SIZE_K * 2 > 512 * 1024:
            raise ValueError(
                f"b_full_load template cannot keep the whole B matrix in tile: "
                f"required = {BLOCK_SIZE_M * BLOCK_SIZE_K * 4 + BLOCK_SIZE_N * BLOCK_SIZE_K * 2} bytes "
                f"> 512 KB. Reduce BLOCK_SIZE_K/BLOCK_SIZE_N or switch to another template."
            )
    if template == "streamk":
        dp_tiles, k_split = calc_streamk_split(
            M, N, K, BLOCK_SIZE_M, BLOCK_SIZE_N, ncore
        )
        kernel[ncore, 1, 1](
            A,
            B,
            C,
            C_local,
            recv_mem,
            signal_mem,
            rank,
            rank_size,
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
            DP_TILES=dp_tiles,
            K_SPLIT=k_split,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_K=BLOCK_SIZE_K,
            ELEM_BYTES=elem_bytes,
            SIGNAL_STRIDE=SIGNAL_STRIDE,
            limit_auto_multi_buffer_of_local_buffer=limit_auto_multi_buffer,
            unit_flag=unit_flag,
        )
        return
    kernel[ncore, 1, 1](
        A,
        B,
        C,
        C_local,
        recv_mem,
        signal_mem,
        rank,
        rank_size,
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
        ELEM_BYTES=elem_bytes,
        SIGNAL_STRIDE=SIGNAL_STRIDE,
        limit_auto_multi_buffer_of_local_buffer=limit_auto_multi_buffer,
        unit_flag=unit_flag,
    )


def gemm_reduce_scatter(
    A,
    B,
    C,
    C_local,
    recv_mem,
    signal_mem,
    rank,
    rank_size,
    pvalue,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    BLOCK_SIZE_K,
    SIGNAL_STRIDE,
    limit_auto_multi_buffer="no-l0c",
    unit_flag=False,
):
    """consume gemm (basic template; kept for the tutorial's own test path)"""
    launch_rs_gemm(
        "basic",
        A,
        B,
        C,
        C_local,
        recv_mem,
        signal_mem,
        rank,
        rank_size,
        pvalue,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        SIGNAL_STRIDE,
        limit_auto_multi_buffer=limit_auto_multi_buffer,
        unit_flag=unit_flag,
    )
def torch_gemm_reduce_scatter(A_local, B_local, world_size):
    C_full = torch.matmul(A_local, B_local)
    input_list = list(torch.chunk(C_full, world_size, dim=0))
    rank = dist.get_rank()
    output_chunk = torch.empty_like(input_list[rank])
    dist.reduce_scatter(output_chunk, input_list, op=dist.ReduceOp.SUM)
    return output_chunk


# --------------------------------------------------------------------------- #
# Accuracy check: two-stage, reduce-scatter aware.
#
# Stage 1 (cheap): per-element isclose against the Torch golden on this rank's
# own M-slice.  Passing it needs no CPU reference at all.
# Stage 2 (only when stage 1 fails): rebuild this rank's M-slice of
# sum_s A_s @ B_s in CPU FP64 and compare the *error ratios* of the kernel and
# the Torch golden against that truth.  Comparing ratios (not absolute errors)
# makes the check immune to fp16 ULP-level rounding while still catching real
# O(|C|) errors.
#
# Inputs must come from generate_matrices_for_rank so stage 2 can regenerate
# them.  There is no cross-rank agreement check: every rank owns a distinct
# M-slice of the reduced output.
# --------------------------------------------------------------------------- #
ACCURACY_RTOL = 1e-3
ACCURACY_ATOL = 1e-3
MARE_RATIO_LIMIT = 2.0
MERE_RATIO_LIMIT = 1.2
RMSE_RATIO_LIMIT = 1.2
RELATIVE_ERROR_EPSILON = 1e-7
SMALL_VALUE_THRESHOLD = 2 ** (-8)
SMALL_VALUE_ERROR = 2 ** (-16)
SMALL_VALUE_COUNT_RATIO_LIMIT = 2.0
CPU_REFERENCE_ROW_CHUNK = 64


def generate_matrices_for_rank(rank, M, N, K, dtype, seed_base=42):
    """Generate this rank's A and B deterministically from a rank-specific seed."""
    torch.manual_seed(seed_base + rank)
    A = torch.rand([M, K], dtype=dtype) * 2 - 1
    B = torch.rand([K, N], dtype=dtype) * 2 - 1
    return A, B


def _metric_ratio(custom_value, reference_value):
    if reference_value == 0.0:
        return 1.0 if custom_value == 0.0 else float("inf")
    return custom_value / reference_value


def _error_metrics(result, truth):
    """Return MARE, MERE and RMSE against a CPU FP64 truth tensor."""
    result = result.detach().cpu().to(torch.float64)
    truth = truth.detach().cpu().to(torch.float64)
    if not bool(torch.isfinite(result).all().item()):
        raise ValueError("result contains NaN or Inf")
    if not bool(torch.isfinite(truth).all().item()):
        raise ValueError("CPU FP64 reference contains NaN or Inf")
    difference = result - truth
    relative_error = difference.abs() / (truth.abs() + RELATIVE_ERROR_EPSILON)
    return {
        "mare": relative_error.max().item(),
        "mere": relative_error.mean().item(),
        "rmse": difference.square().mean().sqrt().item(),
    }


def _cpu_fp64_reference_rank(M, N, K, rank, rank_size, dtype):
    """Rebuild this rank's M-slice of sum_s A_s @ B_s in CPU FP64.

    Reduce-scatter output on ``rank`` is the M-slice
    ``[rank*m_per_rank : (rank+1)*m_per_rank]`` of the summed GEMM.  ``M`` is
    always a multiple of ``rank_size`` (the caller rounds it up when generating
    the inputs), so the split is exact.  The full ``(M, N)`` truth is never
    materialized: each source rank's GEMM is computed straight into that slice.
    Row chunks limit temporaries.
    """
    m_per_rank = M // rank_size
    row_lo = rank * m_per_rank
    truth = torch.zeros((m_per_rank, N), dtype=torch.float64)
    for source_rank in range(rank_size):
        A_cpu, B_cpu = generate_matrices_for_rank(source_rank, M, N, K, dtype)
        B_cpu_fp64 = B_cpu.to(torch.float64)
        for row_start in range(0, m_per_rank, CPU_REFERENCE_ROW_CHUNK):
            row_end = min(row_start + CPU_REFERENCE_ROW_CHUNK, m_per_rank)
            truth[row_start:row_end] += torch.matmul(
                A_cpu[row_lo + row_start:row_lo + row_end].to(torch.float64),
                B_cpu_fp64,
            )
        del A_cpu, B_cpu, B_cpu_fp64
    return truth


def check_accuracy(C_golden, C_local, rank, rank_size, M, K, N, dtype):
    """Validate this rank's reduce-scatter M-slice against the Torch golden.

    Returns (passed, failures).  Runs outside the profiled region; the inputs
    must come from generate_matrices_for_rank with its default seed.
    """
    close_mask = torch.isclose(
        C_local, C_golden, rtol=ACCURACY_RTOL, atol=ACCURACY_ATOL
    )
    bad_count = int((~close_mask).sum().item())
    max_abs_error = float((C_local - C_golden).abs().max().item())

    decision = 1 if bad_count == 0 else 0
    metric_values = [float("nan")] * 9
    domain_values = [0, 0, 0, 0]
    pass_values = [1, 1]
    cpu_reference_error = ""

    if bad_count > 0:
        try:
            cpu_truth = _cpu_fp64_reference_rank(M, N, K, rank, rank_size, dtype)
            kernel_result = C_local.detach().cpu().to(torch.float64)
            torch_result = C_golden.detach().cpu().to(torch.float64)

            small_mask = cpu_truth.abs() < SMALL_VALUE_THRESHOLD
            normal_mask = ~small_mask
            normal_count = int(normal_mask.sum().item())
            small_count = int(small_mask.sum().item())

            metric_names = ("mare", "mere", "rmse")
            kernel_metrics = {name: float("nan") for name in metric_names}
            torch_metrics = {name: float("nan") for name in metric_names}
            ratios = {name: float("nan") for name in metric_names}
            normal_pass = True
            if normal_count > 0:
                kernel_metrics = _error_metrics(
                    kernel_result[normal_mask], cpu_truth[normal_mask]
                )
                torch_metrics = _error_metrics(
                    torch_result[normal_mask], cpu_truth[normal_mask]
                )
                ratios = {
                    name: _metric_ratio(kernel_metrics[name], torch_metrics[name])
                    for name in metric_names
                }
                limits = {
                    "mare": MARE_RATIO_LIMIT,
                    "mere": MERE_RATIO_LIMIT,
                    "rmse": RMSE_RATIO_LIMIT,
                }
                normal_pass = all(
                    ratios[name] <= limits[name]
                    or math.isclose(
                        ratios[name], limits[name], rel_tol=1e-12, abs_tol=1e-12
                    )
                    for name in metric_names
                )

            npu_small_error_count = 0
            torch_small_error_count = 0
            small_pass = True
            if small_count > 0:
                npu_small_error_count = int(
                    (
                        (kernel_result[small_mask] - cpu_truth[small_mask]).abs()
                        > SMALL_VALUE_ERROR
                    )
                    .sum()
                    .item()
                )
                torch_small_error_count = int(
                    (
                        (torch_result[small_mask] - cpu_truth[small_mask]).abs()
                        > SMALL_VALUE_ERROR
                    )
                    .sum()
                    .item()
                )
                small_count_ratio = npu_small_error_count / max(
                    torch_small_error_count, 1
                )
                small_pass = (
                    small_count_ratio <= SMALL_VALUE_COUNT_RATIO_LIMIT
                    or math.isclose(
                        small_count_ratio,
                        SMALL_VALUE_COUNT_RATIO_LIMIT,
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    )
                )

            metric_values = (
                [kernel_metrics[name] for name in metric_names]
                + [torch_metrics[name] for name in metric_names]
                + [ratios[name] for name in metric_names]
            )
            domain_values = [
                normal_count,
                small_count,
                npu_small_error_count,
                torch_small_error_count,
            ]
            pass_values = [int(normal_pass), int(small_pass)]
            decision = 1 if (normal_pass and small_pass) else 0
        except Exception as error:  # noqa: BLE001
            cpu_reference_error = str(error)

    if decision == 1:
        if bad_count == 0:
            print(
                f"  {GREEN}[PASS]{RESET} Rank {rank}: M={M}, K={K}, N={N} "
                f"matches Torch golden (atol={ACCURACY_ATOL}, "
                f"rtol={ACCURACY_RTOL}).",
                flush=True,
            )
        else:
            print(
                f"  {GREEN}[PASS]{RESET} Rank {rank}: M={M}, K={K}, N={N} "
                "passed by complete-domain CPU FP64 comparison. "
                f"direct_bad={bad_count}/{C_golden.numel()} "
                f"max_abs={max_abs_error:.9g} "
                f"normal_points={domain_values[0]} "
                f"normal_ratio(MARE/MERE/RMSE)="
                f"({metric_values[6]:.9g},{metric_values[7]:.9g},"
                f"{metric_values[8]:.9g}) "
                f"small_points={domain_values[1]} "
                f"small_errorcount_npu={domain_values[2]} "
                f"small_errorcount_torch={domain_values[3]}.",
                flush=True,
            )
        return True, []

    if cpu_reference_error:
        reason = f"cpu_fp64=ERROR({cpu_reference_error})"
    else:
        reason = (
            f"normal_points={domain_values[0]} "
            f"normal_kernel(MARE/MERE/RMSE)="
            f"({metric_values[0]:.9g},{metric_values[1]:.9g},"
            f"{metric_values[2]:.9g}) "
            f"normal_torch(MARE/MERE/RMSE)="
            f"({metric_values[3]:.9g},{metric_values[4]:.9g},"
            f"{metric_values[5]:.9g}) "
            f"normal_ratio(MARE/MERE/RMSE)="
            f"({metric_values[6]:.9g},{metric_values[7]:.9g},"
            f"{metric_values[8]:.9g}) "
            f"normal_pass={bool(pass_values[0])} "
            f"small_points={domain_values[1]} "
            f"small_errorcount_npu={domain_values[2]} "
            f"small_errorcount_torch={domain_values[3]} "
            f"small_count_ratio="
            f"{domain_values[2] / max(domain_values[3], 1):.9g} "
            f"small_pass={bool(pass_values[1])}"
        )
    print(
        f"  {RED}[FAIL]{RESET} Rank {rank}: M={M}, K={K}, N={N} "
        f"direct_bad={bad_count}/{C_golden.numel()} "
        f"max_abs={max_abs_error:.9g} {reason}",
        flush=True,
    )
    return False, [
        f"M={M} K={K} N={N} rank={rank} "
        f"direct_bad={bad_count}/{C_golden.numel()} "
        f"max_abs={max_abs_error:.9g} {reason}"
    ]


def run_test_distributed():
    BLOCK_SIZE_M = 256
    BLOCK_SIZE_N = 256
    BLOCK_SIZE_K = 128
    pvalue=1
    unit_flag=True
    limit_auto_multi_buffer='no-l0c'
    pe = dist.get_rank()
    local_pe = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    # Two symmetric arenas -- the UDMA receive staging and the local C tile
    # store -- each hold one fp16 tile per (m, n) loop; size the heap from
    # both, page-aligned.
    # Round M up to a world_size multiple so every rank owns exactly
    # m_per_rank rows; the extra rows are real generated data, not padding,
    # and the kernels keep the simple M // rank_size split.
    m_per_rank = -(-M // world_size)
    M_eff = m_per_rank * world_size
    num_loops_m = ((m_per_rank + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M) * world_size
    num_loops_n = (N + BLOCK_SIZE_N - 1) // BLOCK_SIZE_N
    total_loops = num_loops_m * num_loops_n
    arena_elements = total_loops * BLOCK_SIZE_M * BLOCK_SIZE_N
    signal_dtype = torch.int32
    ## 64 byte alignment on aclshmem wait
    SIGNAL_STRIDE = 64 // (torch.iinfo(signal_dtype).bits // 8)
    ncore = driver.active.utils.get_aicore_num()
    loop_num_per_comm = -(-(ncore * pvalue) // world_size) * world_size
    num_loops_comm = -(-total_loops // loop_num_per_comm)
    # One ready flag per block: num_loops_comm * rank_size * max_blocks_per_rank
    # == num_loops_comm * loop_num_per_comm.
    signal_elements = num_loops_comm * loop_num_per_comm * SIGNAL_STRIDE
    pool_bytes = _ash_pool_bytes(
        2 * arena_elements * dtype.itemsize
        + signal_elements * signal_dtype.itemsize
    )

    init_aclshmem(pe, world_size, pool_bytes, ash.OpEngineType.UDMA)
    dist.barrier()
    # TODO: design a multi-buffer (ring) layout for the shmem arenas instead of
    # sizing recv_mem/C_local by the full data shape (one tile per (m, n) loop).
    # The current full-shape allocation occupies too much GM when the input
    # shape and world_size are large; a small ring of staging buffers would
    # bound the footprint.
    recv_mem_size = total_loops * BLOCK_SIZE_M * BLOCK_SIZE_N
    recv_mem = ash.aclshmem_create_tensor(
        [recv_mem_size],
        dtype=dtype,
        device_id=local_pe,
    )
    C_local_size = total_loops * BLOCK_SIZE_M * BLOCK_SIZE_N
    C_local = ash.aclshmem_create_tensor(
        [C_local_size],
        dtype=dtype,
        device_id=local_pe,
    )
    signal_mem = ash.aclshmem_create_tensor(
        [signal_elements],
        dtype=signal_dtype,
        device_id=local_pe,
    )
    A_cpu, B_cpu = generate_matrices_for_rank(pe, M_eff, N, K, dtype)
    A_local = A_cpu.npu().contiguous()
    B_local = B_cpu.npu().contiguous()
    C = torch.zeros([m_per_rank, N], dtype=torch.float16).npu()
    C_golden = torch_gemm_reduce_scatter(A_local, B_local, world_size)
    signal_mem.fill_(0)
    dist.barrier()
    gemm_reduce_scatter(
        A_local,
        B_local,
        C,
        C_local,
        recv_mem,
        signal_mem,
        pe,
        world_size,
        pvalue,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        SIGNAL_STRIDE,
        limit_auto_multi_buffer=limit_auto_multi_buffer,
        unit_flag=unit_flag,
    )
    torch.npu.synchronize()
    passed = torch.tensor([1], dtype=torch.int32).npu()
    error_msg = ""
    try:
        ok, failures = check_accuracy(
            C_golden, C, pe, world_size, M_eff, K, N, dtype
        )
        if not ok:
            raise AssertionError("; ".join(failures))
    except AssertionError as error:
        passed[0] = 0
        error_msg = str(error)
    # Gather all ranks' pass/fail status
    all_passed = [torch.zeros(1, dtype=torch.int32).npu() for _ in range(world_size)]
    dist.all_gather(all_passed, passed)
    dist.barrier()
    if any(r.item() == 0 for r in all_passed):
        raise AssertionError(
            error_msg or "gemm_reduce_scatter_udma correctness check failed"
        )
    ash.aclshmem_free_tensor(recv_mem)
    ash.aclshmem_free_tensor(C_local)
    ash.aclshmem_free_tensor(signal_mem)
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
