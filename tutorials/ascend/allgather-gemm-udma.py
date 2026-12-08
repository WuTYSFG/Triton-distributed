# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import os
import torch_npu
import torch
import torch.distributed as dist
import triton
import triton.language as tl
import triton_dist.language as dl
from triton.runtime import driver
import triton.language.extra.cann.extension as ext
from triton.language.extra.cann.extension import sub_vec_id
from triton_dist.language.extra import libshmem_device
from triton_dist.language.extra.ascend.algorithm import (
    gemm_swizzle2d_Nz,
)

import shmem as ash
from utils import ACLSHMEM_MAX_LOCAL_SIZE, SHMEM_PAGE_SIZE, init_aclshmem


SIGNAL_DTYPE = torch.int32
SIGNAL_STRIDE = 16  # 16 int32 elements = 64-byte cacheline aligned signal slot


def _align_page(nbytes: int) -> int:
    return -(-nbytes // SHMEM_PAGE_SIZE) * SHMEM_PAGE_SIZE


def signal_mem_elems(world_size: int, buffer_num: int, ncore: int | None = None, *, basic_stages: int | None = None) -> int:
    """Size ready flags, remote credits and local completion flags for the selected layout."""
    if ncore is None:
        ncore = driver.active.utils.get_aicore_num()
    if basic_stages is not None:
        release_slots = min(buffer_num, max(basic_stages - buffer_num, 0))
        local_done_slots = release_slots * ncore if world_size > 1 else 0
        return ((basic_stages + release_slots) * world_size + local_done_slots) * SIGNAL_STRIDE
    nvec = driver.active.utils.get_aivector_core_num()
    ready_stride = world_size + nvec
    return (
        buffer_num * (ready_stride + ncore + world_size * ncore)
    ) * SIGNAL_STRIDE


# ANSI color codes
GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"
BOLD = "\033[1m"
CYAN = "\033[96m"


@triton.jit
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
    SIGNAL_STRIDE: tl.constexpr,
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
                                + (remote_consumed_offset + buffer_id * rank_size + target_rank) * SIGNAL_STRIDE,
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
                            signal_mem_ptr + (global_id_m * rank_size + ready_slot) * SIGNAL_STRIDE,
                            target_rank,
                            signal=gen,
                            sig_op="set",
                        )
        elif lane == 0 and pid < active_cores and rank_size > 1:
            for global_id_m in range(num_loops_m):
                if global_id_m + buffer_num < num_loops_m:
                    buffer_id = global_id_m % buffer_num
                    gen = global_id_m // buffer_num + 1
                    done_ptr = signal_mem_ptr + (local_done_offset + buffer_id * ncore + pid) * SIGNAL_STRIDE
                    token = dl.wait(done_ptr, 1, "sys", "acquire", waitValue=gen)
                    credit_ptr = dl.consume_token(signal_mem_ptr, token)
                    libshmem_device.quiet_lowlevel(
                        transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
                    )
                    for sender_rank in range(rank_size):
                        if sender_rank != rank:
                            dl.notify(
                                credit_ptr
                                + (remote_consumed_offset + buffer_id * rank_size + rank) * SIGNAL_STRIDE,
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
                    signal_mem_ptr + global_id_m * rank_size * SIGNAL_STRIDE,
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
                    done_ptr = signal_mem_ptr + (local_done_offset + buffer_id * ncore + pid) * SIGNAL_STRIDE
                    dl.notify(dl.consume_token(done_ptr, completed), rank, signal=gen, sig_op="set")


@triton.jit
def kernel_allgather_gemm_streamk(
    a_ptr,
    b_ptr,
    c_ptr,
    peer_mem_ptr,
    signal_mem_ptr,
    rank,
    rank_size,
    buffer_num,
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
    COMM_BLOCK_SIZE_M: tl.constexpr,
    COMM_BLOCK_SIZE_K: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
):
    """DP + K-split tail GEMM after the UDMA allgather.

    Per M-block group the tile space is
    ``rank_size * ceil(actual_block_size_m / BLOCK_SIZE_M) * ceil(N / BLOCK_SIZE_N)``.
    DP_TILES head tiles run the full K and store directly; the remaining tiles
    are split into K_SPLIT slices whose partials atomic_add into C (so C must
    be zeroed before every launch).
    """
    dtype = tl.float16
    subblock_idx = sub_vec_id()
    ncore = tl.num_programs(axis=0)
    pid = tl.program_id(axis=0)
    num_loops_m = tl.cdiv(M, BLOCK_SIZE_M * pvalue)
    num_loops_n = tl.cdiv(N, BLOCK_SIZE_N)
    buffer_row_size = BLOCK_SIZE_M * pvalue * rank_size
    total_core = ncore + max(ncore - rank_size, 0)
    ready_stride = rank_size + 2 * ncore
    local_consumed_offset = buffer_num * ready_stride
    remote_consumed_offset = local_consumed_offset + buffer_num * ncore
    for global_id_m in range(num_loops_m):
        buffer_id = global_id_m % buffer_num
        gen = global_id_m // buffer_num + 1
        actual_block_size_m = BLOCK_SIZE_M * pvalue
        if global_id_m == num_loops_m - 1:
            actual_block_size_m = M - global_id_m * BLOCK_SIZE_M * pvalue
        num_k_blocks = tl.cdiv(K, BLOCK_SIZE_K)
        comm_num_m_blocks = tl.cdiv(actual_block_size_m, COMM_BLOCK_SIZE_M)
        comm_num_k_blocks = tl.cdiv(K, COMM_BLOCK_SIZE_K)
        if subblock_idx == 1 and pid < rank_size:
            max_put_bytes = 8192 * 12544 * dtype.primitive_bitwidth // 8
            rows_per_put = max_put_bytes // (K * dtype.primitive_bitwidth // 8)
            rows_per_put = max(rows_per_put, 1)
            for target_rank in range(pid, rank_size, ncore):
                if target_rank != rank:
                    peer_mem_put_ptr = peer_mem_ptr
                    if global_id_m >= buffer_num:
                        remote_tok = dl.wait(
                            signal_mem_ptr
                            + (
                                remote_consumed_offset
                                + (buffer_id * rank_size + target_rank) * ncore
                            )
                            * SIGNAL_STRIDE,
                            ncore,
                            "sys",
                            "acquire",
                            waitValue=gen - 1,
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
                        libshmem_device.putmem(
                            peer_mem_put_ptr + dst_base + m_off * K,
                            a_ptr + src_base + m_off * K,
                            chunk_rows * K * dtype.primitive_bitwidth // 8,
                            target_rank,
                        )
                    dl.notify(
                        signal_mem_ptr
                        + (buffer_id * ready_stride + rank) * SIGNAL_STRIDE,
                        target_rank,
                        signal=gen,
                        sig_op="set",
                    )
        if subblock_idx == 0 or (subblock_idx == 1 and pid >= rank_size):
            local_pid = pid
            if subblock_idx == 1:
                local_pid = ncore + pid - rank_size
            peer_mem_local_ptr = peer_mem_ptr
            if global_id_m >= buffer_num:
                local_tok = dl.wait(
                    signal_mem_ptr
                    + (local_consumed_offset + buffer_id * ncore) * SIGNAL_STRIDE,
                    ncore,
                    "sys",
                    "acquire",
                    waitValue=gen - 1,
                )
                peer_mem_local_ptr = dl.consume_token(peer_mem_ptr, local_tok)
            remote_ptr = dl.symm_at(peer_mem_local_ptr, rank)
            for k in range(
                local_pid, comm_num_m_blocks * comm_num_k_blocks, total_core
            ):
                block_id_m = k // comm_num_k_blocks
                block_id_k = k % comm_num_k_blocks
                comm_row_shape = tl.minimum(
                    actual_block_size_m - block_id_m * COMM_BLOCK_SIZE_M,
                    COMM_BLOCK_SIZE_M,
                )
                comm_offs_m = (
                    tl.arange(0, COMM_BLOCK_SIZE_M)
                    + block_id_m * COMM_BLOCK_SIZE_M
                    + global_id_m * BLOCK_SIZE_M * pvalue
                )
                comm_offs_k = (
                    tl.arange(0, COMM_BLOCK_SIZE_K) + block_id_k * COMM_BLOCK_SIZE_K
                )
                a_ptrs = a_ptr + (
                    comm_offs_m[:, None] * stride_am + comm_offs_k[None, :] * stride_ak
                )
                peermem_comm_offs_m = (
                    buffer_id * buffer_row_size
                    + rank * BLOCK_SIZE_M * pvalue
                    + block_id_m * COMM_BLOCK_SIZE_M
                    + tl.arange(0, COMM_BLOCK_SIZE_M)
                )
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
                    remote_ptrs, a, mask=(comm_offs_k[None, :] < K) & peermem_comm_msk_m
                )
        libshmem_device.quiet_lowlevel(
            transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
        )
        if subblock_idx == 0 or (subblock_idx == 1 and pid >= rank_size):
            local_pid = pid
            if subblock_idx == 1:
                local_pid = ncore + pid - rank_size
            dl.notify(
                signal_mem_ptr
                + (buffer_id * ready_stride + rank_size + local_pid) * SIGNAL_STRIDE,
                rank,
                signal=gen,
                sig_op="set",
            )
            if pid == 0 and subblock_idx == 0:
                dl.notify(
                    signal_mem_ptr + (buffer_id * ready_stride + rank) * SIGNAL_STRIDE,
                    rank,
                    signal=gen,
                    sig_op="set",
                )
        ready_token = dl.wait(
            signal_mem_ptr + (buffer_id * ready_stride) * SIGNAL_STRIDE,
            rank_size + total_core,
            "sys",
            "acquire",
            waitValue=gen,
        )
        peer_mem_ready_ptr = dl.consume_token(peer_mem_ptr, ready_token)
        signal_mem_ready_ptr = dl.consume_token(signal_mem_ptr, ready_token)
        num_tiles_m = tl.cdiv(actual_block_size_m, BLOCK_SIZE_M)
        tiles_per_group = num_tiles_m * num_loops_n * rank_size
        dp_tiles = tl.minimum(DP_TILES, tiles_per_group)
        slice_k = tl.cdiv(K, K_SPLIT)
        max_k_tiles = tl.cdiv(slice_k, BLOCK_SIZE_K)
        total_work = dp_tiles + (tiles_per_group - dp_tiles) * K_SPLIT
        for work_id in range(pid, total_work, ncore):
            is_dp = work_id < dp_tiles
            sk_idx = work_id - dp_tiles
            mn = tl.where(is_dp, work_id, dp_tiles + sk_idx // K_SPLIT)
            ks = tl.where(is_dp, 0, sk_idx % K_SPLIT)
            k_begin = tl.where(is_dp, 0, ks * slice_k)
            k_end = tl.where(is_dp, K, tl.minimum(k_begin + slice_k, K))
            k_iters = tl.where(is_dp, num_k_blocks, max_k_tiles)
            block_id_m, block_id_n = gemm_swizzle2d_Nz(
                mn,
                rank_size * BLOCK_SIZE_M * num_tiles_m,
                N,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
            )
            rank_idx = block_id_m // num_tiles_m
            block_id_m = rank_idx * pvalue + (block_id_m % num_tiles_m)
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
            offs_bn = block_id_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            b_col_offs = offs_bn[None, :] * stride_bn
            msk_n = offs_bn[None, :] < N
            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            for kt in range(k_iters):
                offs_k = k_begin + kt * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
                a_ptrs = peer_mem_ready_ptr + (
                    matmul_offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
                )
                b_ptrs = b_ptr + (
                    offs_k[:, None] * stride_bk + b_col_offs
                )
                a = tl.load(
                    a_ptrs, mask=(offs_k[None, :] < k_end) & matmul_msk_am, other=0.0
                )
                b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_end) & msk_n, other=0.0)
                accumulator += tl.dot(a, b)
            tl.extra.cann.extension.compile_hint(
                accumulator, "matmul_at_least_once"
            )
            offs_cm = (
                block_id_m // pvalue * M
                + global_id_m * BLOCK_SIZE_M * pvalue
                + (block_id_m % pvalue) * BLOCK_SIZE_M
                + tl.arange(0, BLOCK_SIZE_M)
            ).to(tl.int64)
            offs_cn = block_id_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            c_ptrs = (
                c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
            )
            c_mask = (offs_cm[:, None] < M * (block_id_m // pvalue + 1)) & (
                offs_cn[None, :] < N
            )
            tl.atomic_add(c_ptrs, accumulator, mask=c_mask)
        if global_id_m + buffer_num < num_loops_m:
            if subblock_idx == 0:
                libshmem_device.quiet_lowlevel(
                    transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
                )
                dl.notify(
                    signal_mem_ready_ptr
                    + (local_consumed_offset + buffer_id * ncore + pid) * SIGNAL_STRIDE,
                    rank,
                    signal=gen,
                    sig_op="set",
                )
                for sender_rank in range(rank_size):
                    if sender_rank != rank:
                        dl.notify(
                            signal_mem_ready_ptr
                            + (
                                remote_consumed_offset
                                + (buffer_id * rank_size + rank) * ncore
                                + pid
                            )
                            * SIGNAL_STRIDE,
                            sender_rank,
                            signal=gen,
                            sig_op="set",
                        )


@triton.jit
def kernel_allgather_gemm_b_full_load(
    a_ptr,
    b_ptr,
    c_ptr,
    peer_mem_ptr,
    signal_mem_ptr,
    rank,
    rank_size,
    buffer_num,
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
    COMM_BLOCK_SIZE_M: tl.constexpr,
    COMM_BLOCK_SIZE_K: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
):
    """Whole-B resident GEMM after the UDMA allgather.

    BLOCK_SIZE_N spans the full N and BLOCK_SIZE_K covers the whole K, so the
    gathered A tile [BLOCK_SIZE_M, K] is dotted against the resident B in one
    shot (no K loop).  The whole B [K, N] is loaded ONCE per launch, outside
    the outermost M-block-group loop, by the GEMM cores (subblock 0 + the
    spare subblock-1 cores) that run the dots.
    """
    dtype = tl.float16
    subblock_idx = sub_vec_id()
    ncore = tl.num_programs(axis=0)
    pid = tl.program_id(axis=0)
    num_loops_m = tl.cdiv(M, BLOCK_SIZE_M * pvalue)
    buffer_row_size = BLOCK_SIZE_M * pvalue * rank_size
    total_core = ncore + max(ncore - rank_size, 0)
    ready_stride = rank_size + 2 * ncore
    local_consumed_offset = buffer_num * ready_stride
    remote_consumed_offset = local_consumed_offset + buffer_num * ncore
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_n = tl.arange(0, BLOCK_SIZE_N)
    b = tl.load(
        b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
        mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
        other=0.0,
    )
    for global_id_m in range(num_loops_m):
        buffer_id = global_id_m % buffer_num
        gen = global_id_m // buffer_num + 1
        actual_block_size_m = BLOCK_SIZE_M * pvalue
        if global_id_m == num_loops_m - 1:
            actual_block_size_m = M - global_id_m * BLOCK_SIZE_M * pvalue
        comm_num_m_blocks = tl.cdiv(actual_block_size_m, COMM_BLOCK_SIZE_M)
        comm_num_k_blocks = tl.cdiv(K, COMM_BLOCK_SIZE_K)
        if subblock_idx == 1 and pid < rank_size:
            max_put_bytes = 8192 * 12544 * dtype.primitive_bitwidth // 8
            rows_per_put = max_put_bytes // (K * dtype.primitive_bitwidth // 8)
            rows_per_put = max(rows_per_put, 1)
            for target_rank in range(pid, rank_size, ncore):
                if target_rank != rank:
                    peer_mem_put_ptr = peer_mem_ptr
                    if global_id_m >= buffer_num:
                        remote_tok = dl.wait(
                            signal_mem_ptr
                            + (
                                remote_consumed_offset
                                + (buffer_id * rank_size + target_rank) * ncore
                            )
                            * SIGNAL_STRIDE,
                            ncore,
                            "sys",
                            "acquire",
                            waitValue=gen - 1,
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
                        libshmem_device.putmem(
                            peer_mem_put_ptr + dst_base + m_off * K,
                            a_ptr + src_base + m_off * K,
                            chunk_rows * K * dtype.primitive_bitwidth // 8,
                            target_rank,
                        )
                    dl.notify(
                        signal_mem_ptr
                        + (buffer_id * ready_stride + rank) * SIGNAL_STRIDE,
                        target_rank,
                        signal=gen,
                        sig_op="set",
                    )
        if subblock_idx == 0 or (subblock_idx == 1 and pid >= rank_size):
            local_pid = pid
            if subblock_idx == 1:
                local_pid = ncore + pid - rank_size
            peer_mem_local_ptr = peer_mem_ptr
            if global_id_m >= buffer_num:
                local_tok = dl.wait(
                    signal_mem_ptr
                    + (local_consumed_offset + buffer_id * ncore) * SIGNAL_STRIDE,
                    ncore,
                    "sys",
                    "acquire",
                    waitValue=gen - 1,
                )
                peer_mem_local_ptr = dl.consume_token(peer_mem_ptr, local_tok)
            remote_ptr = dl.symm_at(peer_mem_local_ptr, rank)
            for k in range(
                local_pid, comm_num_m_blocks * comm_num_k_blocks, total_core
            ):
                block_id_m = k // comm_num_k_blocks
                block_id_k = k % comm_num_k_blocks
                comm_row_shape = tl.minimum(
                    actual_block_size_m - block_id_m * COMM_BLOCK_SIZE_M,
                    COMM_BLOCK_SIZE_M,
                )
                comm_offs_m = (
                    tl.arange(0, COMM_BLOCK_SIZE_M)
                    + block_id_m * COMM_BLOCK_SIZE_M
                    + global_id_m * BLOCK_SIZE_M * pvalue
                )
                comm_offs_k = (
                    tl.arange(0, COMM_BLOCK_SIZE_K) + block_id_k * COMM_BLOCK_SIZE_K
                )
                a_ptrs = a_ptr + (
                    comm_offs_m[:, None] * stride_am + comm_offs_k[None, :] * stride_ak
                )
                peermem_comm_offs_m = (
                    buffer_id * buffer_row_size
                    + rank * BLOCK_SIZE_M * pvalue
                    + block_id_m * COMM_BLOCK_SIZE_M
                    + tl.arange(0, COMM_BLOCK_SIZE_M)
                )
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
                    remote_ptrs, a, mask=(comm_offs_k[None, :] < K) & peermem_comm_msk_m
                )
        libshmem_device.quiet_lowlevel(
            transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
        )
        if subblock_idx == 0 or (subblock_idx == 1 and pid >= rank_size):
            local_pid = pid
            if subblock_idx == 1:
                local_pid = ncore + pid - rank_size
            dl.notify(
                signal_mem_ptr
                + (buffer_id * ready_stride + rank_size + local_pid) * SIGNAL_STRIDE,
                rank,
                signal=gen,
                sig_op="set",
            )
            if pid == 0 and subblock_idx == 0:
                dl.notify(
                    signal_mem_ptr + (buffer_id * ready_stride + rank) * SIGNAL_STRIDE,
                    rank,
                    signal=gen,
                    sig_op="set",
                )
        ready_token = dl.wait(
            signal_mem_ptr + (buffer_id * ready_stride) * SIGNAL_STRIDE,
            rank_size + total_core,
            "sys",
            "acquire",
            waitValue=gen,
        )
        peer_mem_ready_ptr = dl.consume_token(peer_mem_ptr, ready_token)
        signal_mem_ready_ptr = dl.consume_token(signal_mem_ptr, ready_token)
        if subblock_idx == 0 or (subblock_idx == 1 and pid >= rank_size):
            num_tiles_m = tl.cdiv(actual_block_size_m, BLOCK_SIZE_M)
            for block_id in range(pid, num_tiles_m * rank_size, ncore):
                block_id_m, block_id_n = gemm_swizzle2d_Nz(
                    block_id,
                    rank_size * BLOCK_SIZE_M * num_tiles_m,
                    N,
                    BLOCK_SIZE_M,
                    BLOCK_SIZE_N,
                )
                rank_idx = block_id_m // num_tiles_m
                block_id_m = rank_idx * pvalue + (block_id_m % num_tiles_m)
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
                a = tl.load(
                    peer_mem_ready_ptr
                    + matmul_offs_am[:, None] * stride_am
                    + offs_k[None, :] * stride_ak,
                    mask=(offs_k[None, :] < K) & matmul_msk_am,
                    other=0.0,
                )
                accumulator = tl.dot(a, b)
                tl.extra.cann.extension.compile_hint(
                    accumulator, "matmul_at_least_once"
                )
                offs_cm = (
                    block_id_m // pvalue * M
                    + global_id_m * BLOCK_SIZE_M * pvalue
                    + (block_id_m % pvalue) * BLOCK_SIZE_M
                    + tl.arange(0, BLOCK_SIZE_M)
                ).to(tl.int64)
                offs_cn = block_id_n * BLOCK_SIZE_N + offs_n
                c_ptrs = (
                    c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
                )
                c_mask = (offs_cm[:, None] < M * (block_id_m // pvalue + 1)) & (
                    offs_cn[None, :] < N
                )
                tl.store(c_ptrs, accumulator, mask=c_mask)
        if global_id_m + buffer_num < num_loops_m:
            if subblock_idx == 0:
                libshmem_device.quiet_lowlevel(
                    transport=libshmem_device.ACLSHMEM_TRANSPORT_MTE
                )
                dl.notify(
                    signal_mem_ready_ptr
                    + (local_consumed_offset + buffer_id * ncore + pid) * SIGNAL_STRIDE,
                    rank,
                    signal=gen,
                    sig_op="set",
                )
                for sender_rank in range(rank_size):
                    if sender_rank != rank:
                        dl.notify(
                            signal_mem_ready_ptr
                            + (
                                remote_consumed_offset
                                + (buffer_id * rank_size + rank) * ncore
                                + pid
                            )
                            * SIGNAL_STRIDE,
                            sender_rank,
                            signal=gen,
                            sig_op="set",
                        )


_LAUNCH = {
    "basic": kernel_allgather_gemm,
    "streamk": kernel_allgather_gemm_streamk,
    "b_full_load": kernel_allgather_gemm_b_full_load,
}


def calc_streamk_split(M, N, K, BLOCK_SIZE_M, BLOCK_SIZE_N, ncore=None):
    """Return (DP_TILES, K_SPLIT) for the StreamK template.

    SK-SK (tile count <= ncore/2) K-splits every tile; otherwise the head tiles
    are full-K DP and the remainder is K-split.  Mirrors the routing in
    ttt2.py's _calc_streamk_split so the CSV replay matches the tuned launch.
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


def launch_allgather_gemm(
    template,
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
    limit_auto_multi_buffer="no-l0c",
    unit_flag=False,
):
    """Launch one of the three allgather+GEMM templates."""
    M, K = A.shape
    _, N = B.shape
    ncore = driver.active.utils.get_aicore_num()
    if template == "basic":
        stages = triton.cdiv(M, BLOCK_SIZE_M * pvalue)
        required = signal_mem_elems(rank_size, buffer_num, ncore, basic_stages=stages)
        if signal_mem.numel() < required:
            raise ValueError(f"basic needs {required} signal elements for {stages} stages")
    kernel = _LAUNCH[template]
    if template == "b_full_load":
        if BLOCK_SIZE_M * BLOCK_SIZE_K * 4 + BLOCK_SIZE_N * BLOCK_SIZE_K * 2 > 512 * 1024:
            raise ValueError(
                f"b_full_load template cannot keep the whole B matrix in tile: "
                f"required = {BLOCK_SIZE_M * BLOCK_SIZE_K * 4 + BLOCK_SIZE_N * BLOCK_SIZE_K * 2} bytes "
                f"> 512 KB. Reduce BLOCK_SIZE_K/BLOCK_SIZE_N or switch to another template."
            )
    if template == "streamk":
        dp_tiles, k_split = calc_streamk_split(
            BLOCK_SIZE_M * pvalue * rank_size, N, K,
            BLOCK_SIZE_M, BLOCK_SIZE_N, ncore,
        )
        kernel[ncore, 1, 1](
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
            DP_TILES=dp_tiles,
            K_SPLIT=k_split,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_K=BLOCK_SIZE_K,
            COMM_BLOCK_SIZE_M=COMM_BLOCK_SIZE_M,
            COMM_BLOCK_SIZE_K=COMM_BLOCK_SIZE_K,
            SIGNAL_STRIDE=SIGNAL_STRIDE,
            limit_auto_multi_buffer_of_local_buffer=limit_auto_multi_buffer,
            unit_flag=unit_flag,
        )
        return
    
    kernel[ncore, 1, 1](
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
        limit_auto_multi_buffer_of_local_buffer=limit_auto_multi_buffer,
        unit_flag=unit_flag,
        disable_auto_inject_block_sync=(template == "basic"),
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
    """consume gemm (basic template; kept for the tutorial's own test path)"""
    launch_allgather_gemm(
        "basic",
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


def _peer_mem_elems(M, K, world_size):
    """Return the fp16 peer staging elements one (M, N, K) case needs."""
    return min(128, M) * 4 * world_size * 2 * max(K, min(256, K))


def symmetric_memory_size(world_size, M, K, buffer_num=2) -> int:
    """Return the aligned ACLSHMEM heap capacity one GEMM case needs."""
    peer_bytes = _align_page(_peer_mem_elems(M, K, world_size) * 2)
    signal_bytes = _align_page(
        signal_mem_elems(world_size, buffer_num, basic_stages=triton.cdiv(M, min(128, M) * 4)) * SIGNAL_DTYPE.itemsize
    )
    return peer_bytes + signal_bytes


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


def ash_pool_bytes(world_size, M, K) -> int:
    """Symmetric heap: ALLGATHER_GEMM_ASH_SIZE_GB override, else the case requirement."""
    return _ash_pool_bytes(symmetric_memory_size(world_size, M, K))


def shmem_init(pe, world_size, pool_bytes):
    """Initialize SHMEM once."""
    init_aclshmem(pe, world_size, pool_bytes, ash.OpEngineType.UDMA)


def run_test_case(M, N, K, pe, world_size, dtype):
    local_pe = int(os.environ["LOCAL_RANK"])
    buffer_num = 2
    BLOCK_SIZE_M = min(128, M)
    BLOCK_SIZE_N = min(256, N)
    BLOCK_SIZE_K = min(256, K)
    COMM_BLOCK_SIZE_M = 20
    COMM_BLOCK_SIZE_K = BLOCK_SIZE_K
    pvalue = 4
    # Calculate peer_mem and signal_mem sizes based on world_size
    peer_mem_size = _peer_mem_elems(M, K, world_size)
    signal_size = signal_mem_elems(world_size, buffer_num, basic_stages=triton.cdiv(M, BLOCK_SIZE_M * pvalue))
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
    # Run the distributed kernel with local A
    allgather_gemm_check_accuracy(C_golden, C.to(torch.float16), pe, world_size, M, K, N)
    ash.aclshmem_free_tensor(signal_mem)
    ash.aclshmem_free_tensor(peer_mem)
    dist.barrier()


if __name__ == "__main__":
    local_pe = int(os.environ["LOCAL_RANK"])
    pe = int(os.environ["RANK"])
    torch.npu.set_device(local_pe)
    dist.init_process_group(backend="hccl", rank=pe)
    dtype = torch.float16
    world_size = dist.get_world_size()
    buffer_num = 2
    # Read test cases from CSV
    M, N, K = [4096, 4096, 4096]
    shmem_init(pe, world_size, ash_pool_bytes(world_size, M, K))
    ncore = driver.active.utils.get_aicore_num()
    run_test_case(M, N, K, pe, world_size, dtype)

    _ = ash.aclshmem_finalize()
    if local_pe == 0:
        print(f"[INFO] Test passed successfully for {world_size} ranks!")
