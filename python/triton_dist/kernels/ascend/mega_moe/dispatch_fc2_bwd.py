# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import triton
import triton.language as tl
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device

from .local_fence import local_fence as _local_fence


@triton.jit
def _wait_bounded_report(sig_ptr, want, site, slot_id, expert_id, pid,
                         dbg_ptr):
    'Bounded signal spin; record diagnostic state on timeout.'
    cur = tl.load(sig_ptr)
    spins = 0
    while (cur < want) & (spins < 1000000):
        cur = tl.load(sig_ptr)
        spins += 1
    if cur < want:
        tl.store(dbg_ptr + pid * 8 + 0, site)
        tl.store(dbg_ptr + pid * 8 + 1, slot_id)
        tl.store(dbg_ptr + pid * 8 + 2, want)
        tl.store(dbg_ptr + pid * 8 + 3, cur)
        tl.store(dbg_ptr + pid * 8 + 4, expert_id)
        tl.store(dbg_ptr + pid * 8 + 5, spins)
from .common import _sys_cnt_tick


@triton.jit
def _fc2_bwd_gemm_one_mn_tile(
    input_ptr, weight_ptr, output_ptr,
    expert_id, m_off, m_size, n_tile, N, K,
    stride_im, stride_ik, stride_we, stride_wk, stride_wn, stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    WEIGHT_EXPERT_BASE: tl.constexpr,
    dtype: tl.constexpr,
):
    'fc2 input-grad GEMM one tile. A = peer_mem[m_off, H] CONTIGUOUS (no gather),'
    if m_size > 0:
        om = tl.arange(0, BLOCK_M); on_ = tl.arange(0, BLOCK_N); ok = tl.arange(0, BLOCK_K)
        m_mask = om < m_size
        n_offs = n_tile * BLOCK_N + on_; n_mask = n_offs < N
        input_tile_ptr = input_ptr + m_off.to(tl.int64) * stride_im
        output_tile_ptr = output_ptr + m_off.to(tl.int64) * stride_om
        wb = (expert_id.to(tl.int64) - WEIGHT_EXPERT_BASE) * stride_we
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for ks in range(0, K, BLOCK_K):
            k_offs = ks + ok; k_mask = k_offs < K
            ao = om[:, None] * stride_im + k_offs[None, :] * stride_ik
            a = tl.load(input_tile_ptr + ao, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            bo = k_offs[:, None] * stride_wk + n_offs[None, :] * stride_wn
            b = tl.load(weight_ptr + wb + bo, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
            acc += tl.dot(a, b)
        co = om[:, None] * stride_om + n_offs[None, :] * stride_on
        tl.store(output_tile_ptr + co, acc.to(output_ptr.dtype.element_ty),
                 mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _dispatch_grad_source_tiles(
    pid, num_cores,
    gco_ptr, peer_mem_ptr, signal_mem_ptr,
    send_bucket_starts_ptr, send_counts_re_ptr, send_bucket_dst_starts_ptr,
    signal_epoch,
    H: tl.constexpr, stride_gm, stride_gn, source_route_ptr, topk,
    LOCAL_RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    EXPERTS_PER_RANK: tl.constexpr,
    MAX_BWD_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H_PUSH: tl.constexpr,
    COPY_ELEMENTS: tl.constexpr = 8192,
    TILE_SPLIT: tl.constexpr = 1,
):
    'Per-(dst,expert,tile) direct remote store + fence + signal_op SET.'
    num_tasks: tl.constexpr = WORLD_SIZE * EXPERTS_PER_RANK
    copy_columns: tl.constexpr = min(BLOCK_H_PUSH, COPY_ELEMENTS // BLOCK_M)
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, copy_columns)
    for split_task in range(pid, num_tasks * TILE_SPLIT, num_cores):
        work_id = split_task // TILE_SPLIT
        tile_part = split_task % TILE_SPLIT
        dst_rank = work_id % WORLD_SIZE
        expert_id = work_id // WORLD_SIZE
        task_id = dst_rank * EXPERTS_PER_RANK + expert_id
        task_start = tl.load(send_bucket_starts_ptr + task_id)
        task_count = tl.load(send_counts_re_ptr + task_id)
        task_dst_start = tl.load(send_bucket_dst_starts_ptr + task_id)
        num_source_tiles = tl.cdiv(task_count, BLOCK_M)
        for source_tile in range(tile_part, num_source_tiles, TILE_SPLIT):
            tile_start = source_tile * BLOCK_M
            tile_count = tl.minimum(BLOCK_M, task_count - tile_start)
            remote_tile = dl.symm_at(
                peer_mem_ptr + (task_dst_start.to(tl.int64) + tile_start) * H,
                dst_rank)
            route = tl.load(source_route_ptr + task_start + tile_start + rows,
                            mask=rows < tile_count, other=0).to(tl.int64)
            source_rows = route // topk
            for col_start in range(0, H, copy_columns):
                columns = col_start + cols
                mask = (rows[:, None] < tile_count) & (columns[None, :] < H)
                v = tl.load(gco_ptr + source_rows[:, None] * stride_gm
                            + columns[None, :] * stride_gn, mask=mask, other=0.0)
                tl.store(remote_tile + rows[:, None] * H + columns[None, :],
                         v, mask=mask)
            _local_fence()
            signal_slot = (
                (LOCAL_RANK * EXPERTS_PER_RANK + expert_id) * MAX_BWD_TILES
                + source_tile
            )
            libshmem_device.signal_op(
                signal_mem_ptr + signal_slot * 16,
                signal_epoch,
                libshmem_device.ACLSHMEM_SIGNAL_SET,
                dst_rank)


@triton.jit
def _fc2_bwd_sweep_windows(
        sweep_weight_ptr, peer_mem_ptr, signal_mem_ptr, recv_counts_re_ptr,
        output_ptr,
        expert_id, expert_size, expert_off, n_tile,
        N, K,
        stride_im, stride_ik, stride_we, stride_wk, stride_wn,
        stride_om, stride_on,
        signal_epoch, pid, b1_signal_ptr, b1_epoch,
        num_n_tiles, max_win, wait_ticks, dummy_w,
        wait_dbg_ptr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        TILE_M: tl.constexpr,
        WORLD_SIZE: tl.constexpr, EXPERTS_PER_RANK: tl.constexpr,
        MAX_BWD_TILES: tl.constexpr, WEIGHT_EXPERT_BASE,
        dtype: tl.constexpr,
        SIGNAL_ON: tl.constexpr, LOCAL_RANK: tl.constexpr,
        WAIT_ACC: tl.constexpr, WAIT_DEBUG: tl.constexpr,
        DEFERRED_WAIT: tl.constexpr, DEFER_SPINS: tl.constexpr,
        window_part=0, M_SPLIT: tl.constexpr = 1):
    'v3 (r7r6b conviction): the m_window sweep as a callable so site 26 can'
    num_m_windows = tl.cdiv(expert_size, BLOCK_M)
    for m_window in range(window_part, num_m_windows, M_SPLIT):
        window_start = m_window * BLOCK_M
        window_size = tl.minimum(BLOCK_M, expert_size - window_start)
        window_end = window_start + window_size
        source_start = 0
        ready_token = 0
        if WAIT_ACC:
            _w0 = _sys_cnt_tick(dummy_w)
        for source_id in range(WORLD_SIZE):
            source_size = tl.load(
                recv_counts_re_ptr
                + source_id * EXPERTS_PER_RANK
                + expert_id)
            source_end = source_start + source_size
            overlap_start = tl.maximum(window_start, source_start)
            overlap_end = tl.minimum(window_end, source_end)
            if overlap_start < overlap_end:
                first_source_tile = (
                    overlap_start - source_start
                ) // TILE_M
                last_source_tile = (
                    overlap_end - source_start - 1
                ) // TILE_M
                for source_tile in range(
                    first_source_tile, last_source_tile + 1
                ):
                    signal_slot = (
                        (source_id * EXPERTS_PER_RANK + expert_id)
                        * MAX_BWD_TILES
                        + source_tile
                    )
                    if WAIT_DEBUG:
                        _wait_bounded_report(
                            signal_mem_ptr + signal_slot * 16,
                            signal_epoch, 2, signal_slot, expert_id,
                            pid, wait_dbg_ptr)
                        token = 0
                    elif DEFERRED_WAIT:
                        wptr = signal_mem_ptr + signal_slot * 16
                        obs = tl.load(wptr)
                        spins = 0
                        while (obs < signal_epoch) & (
                                spins < DEFER_SPINS):
                            obs = tl.load(wptr)
                            spins += 1
                        if obs >= signal_epoch:
                            token = dl.wait(
                                wptr, 1, "gpu", "acquire",
                                waitValue=signal_epoch)
                        else:
                            token = 0
                            tl.store(wait_dbg_ptr + pid * 8 + 0, 27)
                            tl.store(wait_dbg_ptr + pid * 8 + 1,
                                     source_id)
                            tl.store(wait_dbg_ptr + pid * 8 + 2,
                                     signal_epoch)
                            tl.store(wait_dbg_ptr + pid * 8 + 3, obs)
                            tl.store(wait_dbg_ptr + pid * 8 + 4,
                                     source_tile)
                            tl.store(wait_dbg_ptr + pid * 8 + 5, spins)
                    else:
                        token = dl.wait(
                            signal_mem_ptr + signal_slot * 16,
                            1, "gpu", "acquire",
                            waitValue=signal_epoch)
                    ready_token += token
            source_start = source_end
        if WAIT_ACC:
            _w1 = _sys_cnt_tick(dummy_w)
            wait_ticks += _w1 - _w0
        ready_input_ptr = dl.consume_token(peer_mem_ptr, ready_token)
        _fc2_bwd_gemm_one_mn_tile(
            ready_input_ptr, sweep_weight_ptr, output_ptr,
            expert_id, expert_off + window_start, window_size, n_tile, N, K,
            stride_im, stride_ik, stride_we, stride_wk, stride_wn, stride_om, stride_on,
            BLOCK_M, BLOCK_N, BLOCK_K, WEIGHT_EXPERT_BASE, dtype)
        if SIGNAL_ON:
            _local_fence()
            libshmem_device.signal_op(
                b1_signal_ptr
                + ((expert_id * num_n_tiles + n_tile) * max_win
                   + m_window) * 16,
                b1_epoch, libshmem_device.ACLSHMEM_SIGNAL_SET,
                LOCAL_RANK)
    return wait_ticks


@triton.jit(do_not_specialize=["FIRST_EXPERT", "LAST_EXPERT",
                                  "WEIGHT_EXPERT_BASE"])
def _fc2_bwd_gemm_merged_tiles_wait(
    pid, ncore,
    peer_mem_ptr, signal_mem_ptr, fc2_ptr, output_ptr,
    recv_per_expert_ptr, recv_expert_offs_ptr, recv_counts_re_ptr,
    signal_epoch,
    N, K,
    stride_im, stride_ik, stride_we, stride_wk, stride_wn, stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    TILE_M: tl.constexpr,
    WORLD_SIZE: tl.constexpr, EXPERTS_PER_RANK: tl.constexpr,
    FIRST_EXPERT, LAST_EXPERT,
    WEIGHT_EXPERT_BASE,
    MAX_BWD_TILES: tl.constexpr, dtype: tl.constexpr,
    b1_signal_ptr, b1_epoch,
    SIGNAL_ON: tl.constexpr, LOCAL_RANK: tl.constexpr,
    wait_acc_ptr=None, WAIT_ACC: tl.constexpr = 0,
    replica_weight_ready_ptr=None, replica_weight_epoch=0,
    WAIT_REPLICA_WEIGHTS: tl.constexpr = 0,
    wait_dbg_ptr=None, WAIT_DEBUG: tl.constexpr = 0,
    DEFERRED_WAIT: tl.constexpr = 0,
    DEFER_SPINS: tl.constexpr = 1000000,
    M_SPLIT: tl.constexpr = 1,
    ROTATE_M_PARTS: tl.constexpr = False,
):
    'Consume merged expert M windows as their source tiles become ready. Adapted'
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    max_win = 1
    if SIGNAL_ON:
        for e0 in range(EXPERTS_PER_RANK):
            sz0 = tl.load(recv_per_expert_ptr + e0)
            max_win = tl.maximum(max_win, tl.cdiv(sz0, BLOCK_M))
    first_task = FIRST_EXPERT * num_n_tiles * M_SPLIT
    last_task = LAST_EXPERT * num_n_tiles * M_SPLIT
    wait_ticks = tl.zeros((1,), dtype=tl.int64)
    dummy_w = tl.arange(0, 1)
    for task_id in range(pid + first_task, last_task, ncore):
        logical_task = task_id // M_SPLIT
        window_part = task_id % M_SPLIT
        expert_id = logical_task // num_n_tiles
        if ROTATE_M_PARTS:
            window_part = (window_part + expert_id) % M_SPLIT
        n_tile = logical_task % num_n_tiles
        expert_size = tl.load(recv_per_expert_ptr + expert_id)
        expert_off = tl.load(recv_expert_offs_ptr + expert_id)
        if expert_size > 0:
            if WAIT_REPLICA_WEIGHTS:
                replica_slot = expert_id - WEIGHT_EXPERT_BASE
                if WAIT_DEBUG:
                    _wait_bounded_report(
                        replica_weight_ready_ptr + replica_slot * 16,
                        replica_weight_epoch, 1, replica_slot, expert_id,
                        pid, wait_dbg_ptr)
                    sweep_weight_ptr = fc2_ptr
                elif DEFERRED_WAIT:
                    wptr = replica_weight_ready_ptr + replica_slot * 16
                    obs = tl.load(wptr)
                    spins = 0
                    while (obs < replica_weight_epoch) & (
                            spins < DEFER_SPINS):
                        obs = tl.load(wptr)
                        spins += 1
                    if obs >= replica_weight_epoch:
                        weight_token = dl.wait(
                            wptr, 1, "gpu", "acquire",
                            waitValue=replica_weight_epoch)
                        sweep_weight_ptr = dl.consume_token(
                            fc2_ptr, weight_token)
                        wait_ticks = _fc2_bwd_sweep_windows(
                            sweep_weight_ptr, peer_mem_ptr, signal_mem_ptr,
                            recv_counts_re_ptr, output_ptr,
                            expert_id, expert_size, expert_off, n_tile,
                            N, K,
                            stride_im, stride_ik, stride_we, stride_wk,
                            stride_wn, stride_om, stride_on,
                            signal_epoch, pid, b1_signal_ptr, b1_epoch,
                            num_n_tiles, max_win, wait_ticks, dummy_w,
                            wait_dbg_ptr,
                            BLOCK_M, BLOCK_N, BLOCK_K, TILE_M,
                            WORLD_SIZE, EXPERTS_PER_RANK,
                            MAX_BWD_TILES, WEIGHT_EXPERT_BASE, dtype,
                            SIGNAL_ON, LOCAL_RANK,
                            WAIT_ACC, WAIT_DEBUG,
                            DEFERRED_WAIT, DEFER_SPINS,
                            window_part, M_SPLIT)
                    else:
                        tl.store(wait_dbg_ptr + pid * 8 + 0, 26)
                        tl.store(wait_dbg_ptr + pid * 8 + 1, replica_slot)
                        tl.store(wait_dbg_ptr + pid * 8 + 2,
                                 replica_weight_epoch)
                        tl.store(wait_dbg_ptr + pid * 8 + 3, obs)
                        tl.store(wait_dbg_ptr + pid * 8 + 4, expert_id)
                        tl.store(wait_dbg_ptr + pid * 8 + 5, spins)
                else:
                    weight_token = dl.wait(
                        replica_weight_ready_ptr + replica_slot * 16,
                        1, "gpu", "acquire",
                        waitValue=replica_weight_epoch)
                    sweep_weight_ptr = dl.consume_token(fc2_ptr, weight_token)
            else:
                sweep_weight_ptr = fc2_ptr
            if not (WAIT_REPLICA_WEIGHTS and DEFERRED_WAIT
                    and not WAIT_DEBUG):
                wait_ticks = _fc2_bwd_sweep_windows(
                    sweep_weight_ptr, peer_mem_ptr, signal_mem_ptr,
                    recv_counts_re_ptr, output_ptr,
                    expert_id, expert_size, expert_off, n_tile,
                    N, K,
                    stride_im, stride_ik, stride_we, stride_wk, stride_wn,
                    stride_om, stride_on,
                    signal_epoch, pid, b1_signal_ptr, b1_epoch,
                    num_n_tiles, max_win, wait_ticks, dummy_w,
                    wait_dbg_ptr,
                    BLOCK_M, BLOCK_N, BLOCK_K, TILE_M,
                    WORLD_SIZE, EXPERTS_PER_RANK,
                    MAX_BWD_TILES, WEIGHT_EXPERT_BASE, dtype,
                    SIGNAL_ON, LOCAL_RANK,
                    WAIT_ACC, WAIT_DEBUG,
                    DEFERRED_WAIT, DEFER_SPINS,
                    window_part, M_SPLIT)
    if WAIT_ACC:
        tl.store(wait_acc_ptr + pid + dummy_w, wait_ticks)
