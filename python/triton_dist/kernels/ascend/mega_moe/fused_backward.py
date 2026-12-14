# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import triton
import triton.language as tl
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device

from .local_fence import local_fence as _local_fence
import triton.language.extra.cann.extension as al
from triton.language.extra.cann.extension import sub_vec_id

from .backward_udma import (
    GATE_PAD,
    _pack_backward_routes,
    _deliver_backward_packed_tiles,
    _pack_backward_return_gates,
    _copy_backward_return_self,
    _put_backward_return_peers,
    _store_gate_grad,
    _load_gate_grad,
)
from .replica_grad_reduce import (
    reset_grad_pull_ring,
    consume_grad_pull_ring,
    produce_grad_pull_ring,
)
from .dispatch_fc2_bwd import (
    _dispatch_grad_source_tiles,
    _fc2_bwd_gemm_merged_tiles_wait,
    _wait_bounded_report,
)
from .replica_weight_prefetch import (
    _push_replica_weights_udma_peer,
    _udma_put_signal_nbi,
    _udma_quiet,
)


@triton.jit
def _mixed_backward_barrier(WORLD_SIZE: tl.constexpr):
    """Synchronize Cube and Vector lanes across pipeline stages."""
    al.sync_block_all('all', 15)
    if WORLD_SIZE > 1:
        with al.scope(core_mode='vector', disable_auto_sync=True):
            libshmem_device.barrier_all_vec()
    al.sync_block_all('all', 15)


@triton.jit
def _mega_swiglu_bwd_row(
    row,
    dC_ready_ptr, dC_stride,
    AB_ptr, AB_stride,
    ffn,
    scale_ptr,
    dAB_ptr,
    dscale_ptr,
    situ_beta, situ_linear_beta, clamp_limit,
    BLOCK_SIZE: tl.constexpr,
    ACTIVATION: tl.constexpr,
    HAS_LINEAR_BETA: tl.constexpr,
    fc1_scale_ptr,
    FC1_FP8: tl.constexpr, FC1_GROUP_N: tl.constexpr,
):
    'One row of the step-2 swiglu/situ backward (kernels/swiglu_bwd.py:32-70'
    offs = tl.arange(0, BLOCK_SIZE)
    r64 = row.to(tl.int64)
    a_ptr = AB_ptr + r64 * AB_stride          # gate half
    b_ptr = a_ptr + ffn                        # up half
    dc_ptr = dC_ready_ptr + r64 * dC_stride
    mask = offs < ffn
    dc = tl.load(dc_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if FC1_FP8:
        scale_row = fc1_scale_ptr + r64 * ((2 * ffn) // FC1_GROUP_N)
        a = a * tl.load(scale_row + offs // FC1_GROUP_N,
                        mask=mask, other=0.0)
        b = b * tl.load(scale_row + (ffn + offs) // FC1_GROUP_N,
                        mask=mask, other=0.0)
    if ACTIVATION == 0:
        sigmoid_a = tl.sigmoid(a)
        act_a = a * sigmoid_a
        dact_a = act_a * (1 - sigmoid_a) + sigmoid_a
        v = b
        dv = 1.0
    elif ACTIVATION == 2:
        gc = tl.minimum(a, clamp_limit)
        uc = tl.minimum(tl.maximum(b, -clamp_limit), clamp_limit)
        sig = tl.sigmoid(gc)
        act_a = gc * sig
        dact_a = (sig + gc * sig * (1.0 - sig)) * (a <= clamp_limit).to(tl.float32)
        v = uc
        dv = (tl.abs(b) <= clamp_limit).to(tl.float32)
    else:
        t = 2.0 * tl.sigmoid(2.0 * a / situ_beta) - 1.0
        s = tl.sigmoid(a)
        act_a = situ_beta * t * s
        dact_a = (1.0 - t * t) * s + situ_beta * t * s * (1.0 - s)
        if HAS_LINEAR_BETA:
            tu = 2.0 * tl.sigmoid(2.0 * b / situ_linear_beta) - 1.0
            v = situ_linear_beta * tu
            dv = 1.0 - tu * tu
        else:
            v = b
            dv = 1.0
    sc = tl.load(scale_ptr + r64)
    da = dc * dact_a * v * sc
    db = dc * act_a * dv * sc
    tl.store(dAB_ptr + r64 * AB_stride + offs, da.to(dAB_ptr.dtype.element_ty), mask=mask)
    tl.store(dAB_ptr + r64 * AB_stride + ffn + offs, db.to(dAB_ptr.dtype.element_ty), mask=mask)
    tl.store(dscale_ptr + r64, tl.sum(act_a * v * dc))


@triton.jit
def _mega_swiglu_bwd(
    pid, nprogs,
    dC_ptr, dC_stride,
    AB_ptr, AB_stride,
    ffn,
    scale_ptr,
    dAB_ptr,
    dscale_ptr,
    n_rows,
    situ_beta, situ_linear_beta, clamp_limit,
    BLOCK_SIZE: tl.constexpr,
    ACTIVATION: tl.constexpr,
    HAS_LINEAR_BETA: tl.constexpr,
    fc1_scale_ptr,
    FC1_FP8: tl.constexpr, FC1_GROUP_N: tl.constexpr,
):
    'Step-2 body (kernels/swiglu_bwd.py:32-70 verbatim): ungated vector'
    for row in range(pid, n_rows, nprogs):
        _mega_swiglu_bwd_row(
            row, dC_ptr, dC_stride, AB_ptr, AB_stride, ffn,
            scale_ptr, dAB_ptr, dscale_ptr,
            situ_beta, situ_linear_beta, clamp_limit,
            BLOCK_SIZE, ACTIVATION, HAS_LINEAR_BETA,
            fc1_scale_ptr, FC1_FP8, FC1_GROUP_N)


@triton.jit
def _mega_wgrad_sweep(
    pid, ncores,
    grad_out_ptr, stride_outm, stride_outn,   # [M, N] expert-major (NO host transpose)
    orig_in_ptr, stride_om, stride_ok,        # [M, K]
    grad_w_ptr, stride_we, stride_wn, stride_wk,   # [E, N, K] out
    split_size_cum_per_expert_ptr, expert_counts_ptr,
    N, K, num_tiles_n, num_tiles_k, task_begin, task_end,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    WAIT_DISP: tl.constexpr,
    signal_mem_ptr, signal_epoch_val, recv_counts_re_ptr,
    WORLD_SIZE_C: tl.constexpr, PHYSICAL_EXPERTS: tl.constexpr,
    MAX_BWD_TILES_C: tl.constexpr, TILE_M_C: tl.constexpr,
    wait_dbg_ptr=None,
    DEFERRED_WAIT: tl.constexpr = 0,
    DEFER_SPINS: tl.constexpr = 1000000,
    EXPERT_PHASE: tl.constexpr = 0,
    replica_grad_w_ptr=None,
    HOME_EXPERTS: tl.constexpr = 0,
    SPLIT_OUTPUT: tl.constexpr = False,
):
    'Split output tables before entering the GEMM accumulator loop.'
    if SPLIT_OUTPUT:
        per_expert = num_tiles_n * num_tiles_k
        if EXPERT_PHASE == 1:
            per_expert = (per_expert + 1) // 2
        elif EXPERT_PHASE == 2:
            per_expert = per_expert // 2
        home_end = HOME_EXPERTS * per_expert
        if EXPERT_PHASE > 0:
            home_end += task_begin

    for table in tl.static_range(0, 2 if SPLIT_OUTPUT else 1):
        if table == 0:
            output_ptr = grad_w_ptr
            output_base = 0
            begin = task_begin
            end = task_end
            if SPLIT_OUTPUT:
                end = tl.minimum(task_end, home_end)
        else:
            output_ptr = replica_grad_w_ptr
            output_base = HOME_EXPERTS
            begin = tl.maximum(task_begin, home_end)
            end = task_end
        table_pid = (pid - (begin - task_begin) % ncores + ncores) % ncores
        _mega_wgrad_sweep_table(
            table_pid, ncores,
            grad_out_ptr, stride_outm, stride_outn,
            orig_in_ptr, stride_om, stride_ok,
            output_ptr, stride_we, stride_wn, stride_wk,
            split_size_cum_per_expert_ptr, expert_counts_ptr,
            N, K, num_tiles_n, num_tiles_k, begin, end,
            BLOCK_M, BLOCK_N, BLOCK_K, NUM_STAGES,
            WAIT_DISP, signal_mem_ptr, signal_epoch_val, recv_counts_re_ptr,
            WORLD_SIZE_C, PHYSICAL_EXPERTS, MAX_BWD_TILES_C, TILE_M_C,
            wait_dbg_ptr, DEFERRED_WAIT, DEFER_SPINS, EXPERT_PHASE,
            task_origin=task_begin, OUTPUT_EXPERT_BASE=output_base)


@triton.jit
def _mega_wgrad_sweep_table(
    pid, ncores,
    grad_out_ptr, stride_outm, stride_outn,   # [M, N] expert-major (NO host transpose)
    orig_in_ptr, stride_om, stride_ok,        # [M, K]
    grad_w_ptr, stride_we, stride_wn, stride_wk,   # [E, N, K] out
    split_size_cum_per_expert_ptr, expert_counts_ptr,
    N, K, num_tiles_n, num_tiles_k, task_begin, task_end,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    WAIT_DISP: tl.constexpr,
    signal_mem_ptr, signal_epoch_val, recv_counts_re_ptr,
    WORLD_SIZE_C: tl.constexpr, PHYSICAL_EXPERTS: tl.constexpr,
    MAX_BWD_TILES_C: tl.constexpr, TILE_M_C: tl.constexpr,
    wait_dbg_ptr=None,
    DEFERRED_WAIT: tl.constexpr = 0,
    DEFER_SPINS: tl.constexpr = 1000000,
    EXPERT_PHASE: tl.constexpr = 0,
    task_origin=0,
    OUTPUT_EXPERT_BASE: tl.constexpr = 0,
):
    'Grouped weight-grad GEMM ``grad_w[E,N,K] = grad_out^T @ orig_in``.'
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_m = tl.arange(0, BLOCK_M)
    for task in range(task_begin + pid, task_end, ncores):
        if EXPERT_PHASE > 0:
            per_expert = num_tiles_n * num_tiles_k
            first_half = (per_expert + 1) // 2
            if EXPERT_PHASE == 1:
                phase_size = first_half
                phase_offset = 0
            else:
                phase_size = per_expert - first_half
                phase_offset = first_half
            local_task = task - task_origin
            e = local_task // tl.maximum(phase_size, 1)
            rem = local_task % tl.maximum(phase_size, 1) + phase_offset
        else:
            e = task // (num_tiles_n * num_tiles_k)
            rem = task - e * (num_tiles_n * num_tiles_k)   # % w/o modulo op
        tn = rem // num_tiles_k
        tk = rem - tn * num_tiles_k                    # % w/o modulo op
        split_begin = tl.load(split_size_cum_per_expert_ptr + e)
        split_size = tl.load(expert_counts_ptr + e)
        grad_out_base = grad_out_ptr
        if WAIT_DISP:
            token = 0
            for source_id in range(WORLD_SIZE_C):
                source_size = tl.load(
                    recv_counts_re_ptr + source_id * PHYSICAL_EXPERTS + e)
                if source_size > 0:
                    last_source_tile = (source_size - 1) // TILE_M_C
                    for source_tile in range(last_source_tile + 1):
                        wptr = (signal_mem_ptr
                                + ((source_id * PHYSICAL_EXPERTS + e)
                                   * MAX_BWD_TILES_C
                                   + source_tile) * 16)
                        if DEFERRED_WAIT:
                            obs = tl.load(wptr)
                            spins = 0
                            while (obs < signal_epoch_val) & (
                                    spins < DEFER_SPINS):
                                obs = tl.load(wptr)
                                spins += 1
                            if obs >= signal_epoch_val:
                                token += dl.wait(
                                    wptr, 1, "gpu", "acquire",
                                    waitValue=signal_epoch_val)
                            else:
                                tl.store(wait_dbg_ptr + pid * 8 + 0, 25)
                                tl.store(wait_dbg_ptr + pid * 8 + 1,
                                         source_id)
                                tl.store(wait_dbg_ptr + pid * 8 + 2,
                                         signal_epoch_val)
                                tl.store(wait_dbg_ptr + pid * 8 + 3, obs)
                                tl.store(wait_dbg_ptr + pid * 8 + 4,
                                         source_tile)
                                tl.store(wait_dbg_ptr + pid * 8 + 5, spins)
                        else:
                            token += dl.wait(
                                wptr, 1, "gpu", "acquire",
                                waitValue=signal_epoch_val)
            grad_out_base = dl.consume_token(grad_out_ptr, token)
        n_start = tn * BLOCK_N
        k_start = tk * BLOCK_K
        nmask = (n_start + offs_n) < N
        kmask = (k_start + offs_k) < K
        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        loop_rows = tl.maximum(split_size, 1)
        for m in tl.range(0, loop_rows, BLOCK_M, num_stages=NUM_STAGES):
            mm = m + offs_m
            mmask = mm < split_size
            row64 = (split_begin + mm).to(tl.int64)
            a_off = row64[None, :] * stride_outm + (n_start + offs_n[:, None]) * stride_outn
            a = tl.load(grad_out_base + a_off, mask=nmask[:, None] & mmask[None, :], other=0.0)
            b_off = row64[:, None] * stride_om + (k_start + offs_k[None, :]) * stride_ok
            b = tl.load(orig_in_ptr + b_off, mask=mmask[:, None] & kmask[None, :], other=0.0)
            acc += tl.dot(a, b)
        c_off = ((e - OUTPUT_EXPERT_BASE).to(tl.int64) * stride_we
                 + (n_start + offs_n[:, None]) * stride_wn
                 + (k_start + offs_k[None, :]) * stride_wk)
        tl.store(grad_w_ptr + c_off, acc.to(grad_w_ptr.dtype.element_ty),
                 mask=nmask[:, None] & kmask[None, :])


@triton.jit
def _mega_combine_gemm(
    pid, ncores,
    inp_ptr, stride_im, stride_ik,          # grad_fc1_output [M, 2*ffn]
    weight_ptr, stride_we, stride_wk, stride_wn,   # ONE table [E, 2*ffn, H] (K, N)
    expert_base,                            # table re-base (0 / MoonEP home_base)
    hidden_buf_ptr,                         # [M, H] out (row stride = N)
    tile_expert_ptr, tile_row0_ptr, tile_rows_ptr,
    N, K, num_tiles_n, num_tiles_m,
    tile_m_begin, tile_m_end,
    signal_mem_ptr, signal_epoch,           # B3 readiness slots (SIGNAL_ON)
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    SIGNAL_ON: tl.constexpr, LOCAL_RANK: tl.constexpr,
    replica_weight_ready_ptr=None, replica_weight_epoch=0,
    WAIT_REPLICA_WEIGHTS: tl.constexpr = 0,
    wait_dbg_ptr=None, WAIT_DEBUG: tl.constexpr = 0,
    GROUP_M: tl.constexpr = 0,
    OUTPUT_ROW_STRIDE: tl.constexpr = 0,
    x_ready_mem_ptr=None, x_ready_epoch=0,
    recv_seg_starts_ptr=None, recv_expert_offs_ptr=None,
    WAIT_X: tl.constexpr = False,
    X_WORLD: tl.constexpr = 0, X_PHYSICAL_EXPERTS: tl.constexpr = 0,
    X_MAX_TILES: tl.constexpr = 0,
    x_seen_ptr=None, x_seen_stride=1,
):
    'fc1 input-grad GEMM ``hidden_buf[m, :] = grad_fc1_output[m, :] @'
    om = tl.arange(0, BLOCK_M)
    on_ = tl.arange(0, BLOCK_N)
    ok = tl.arange(0, BLOCK_K)
    group_tiles = tile_m_end - tile_m_begin
    total_tasks = group_tiles * num_tiles_n
    for task_id in range(pid, total_tasks, ncores):
        if GROUP_M > 0:
            tasks_per_group = GROUP_M * num_tiles_n
            first_m = (task_id // tasks_per_group) * GROUP_M
            group_m = tl.minimum(group_tiles - first_m, GROUP_M)
            within = task_id % tasks_per_group
            tile_m = tile_m_begin + first_m + within % group_m
            tile_n = within // group_m
        else:
            tile_m = tile_m_begin + task_id % group_tiles
            tile_n = task_id // group_tiles
        expert_id = tl.load(tile_expert_ptr + tile_m)
        row_start = tl.load(tile_row0_ptr + tile_m)
        rem = tl.load(tile_rows_ptr + tile_m)
        if WAIT_X:
            if isinstance(x_ready_epoch, int):
                _x_tag = tl.full([], x_ready_epoch, tl.int32)
            else:
                _x_tag = x_ready_epoch.to(tl.int32)
            _x_seen = x_seen_ptr + pid * x_seen_stride + tile_m
            if tl.load(_x_seen) != _x_tag:
                _x_lo = row_start.to(tl.int64)
                _x_hi = _x_lo + rem.to(tl.int64)
                for _xp in range(X_WORLD):
                    _xt = _xp * X_PHYSICAL_EXPERTS + expert_id
                    _seg = (recv_seg_starts_ptr
                            + expert_id * (X_WORLD + 1) + _xp)
                    _sg0 = tl.load(_seg)
                    _sg1 = tl.load(_seg + 1)
                    _xb = (tl.load(recv_expert_offs_ptr + expert_id)
                           + _sg0).to(tl.int64)
                    _xc = _sg1 - _sg0
                    _se = _xb + _xc
                    if (_xb < _x_hi) & (_se > _x_lo):
                        _xn = tl.cdiv(_xc, 64)
                        _t0 = tl.maximum(0, (_x_lo - _xb) // 64)
                        _t1 = tl.minimum(_xn, tl.cdiv(_x_hi - _xb, 64))
                        for _xi in range(_t0, _t1):
                            _x_tok = dl.wait(
                                x_ready_mem_ptr
                                + (_xt * X_MAX_TILES + _xi) * 16,
                                1, "gpu", "acquire",
                                waitValue=x_ready_epoch)
                tl.store(_x_seen, _x_tag)
        n_start = tile_n * BLOCK_N
        mm = om < rem
        mn = on_ < (N - n_start)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        wb = (expert_id.to(tl.int64) - expert_base) * stride_we
        sweep_base = wb
        if WAIT_REPLICA_WEIGHTS:
            replica_slot = expert_id - expert_base
            if WAIT_DEBUG:
                _wait_bounded_report(
                    replica_weight_ready_ptr + replica_slot * 16,
                    replica_weight_epoch, 3, replica_slot, expert_id,
                    pid, wait_dbg_ptr)
                sweep_base = wb
            else:
                weight_token = dl.wait(
                    replica_weight_ready_ptr + replica_slot * 16,
                    1, "gpu", "acquire", waitValue=replica_weight_epoch)
                sweep_base = dl.consume_token(wb, weight_token)
        else:
            sweep_base = wb
        row_base = row_start.to(tl.int64) + om.to(tl.int64)
        for ks in tl.range(0, K, BLOCK_K, num_stages=NUM_STAGES):
            mk = ok < (K - ks)
            ao = row_base[:, None] * stride_im + (ks + ok[None, :]) * stride_ik
            a = tl.load(inp_ptr + ao, mask=mm[:, None] & mk[None, :], other=0.0)
            bo = sweep_base + (ks + ok[:, None]) * stride_wk + (n_start + on_[None, :]) * stride_wn
            b = tl.load(weight_ptr + bo, mask=mk[:, None] & mn[None, :], other=0.0)
            acc += tl.dot(a, b)
        row_stride = OUTPUT_ROW_STRIDE if OUTPUT_ROW_STRIDE > 0 else N
        co = row_base[:, None] * row_stride + (n_start + on_[None, :])
        tl.store(hidden_buf_ptr + co, acc.to(hidden_buf_ptr.dtype.element_ty),
                 mask=mm[:, None] & mn[None, :])
        if SIGNAL_ON:
            _local_fence()
            libshmem_device.signal_op(
                signal_mem_ptr + (tile_m * num_tiles_n + tile_n) * 16,
                signal_epoch, libshmem_device.ACLSHMEM_SIGNAL_SET, LOCAL_RANK)


@triton.jit
def _mega_push_rows(
    pid, num_progs,
    hidden_buf_ptr,
    write_rank_by_src_ptr, write_off_by_src_ptr,
    combine_buf_ptr,
    grad_gate_ptr,
    H_push, M,
    BLOCK_N_PUSH: tl.constexpr, GATE_PAD: tl.constexpr,
):
    'Reverse-A2A push (expert->home) over src_pos in [0, M) — RUNTIME'
    ovp = tl.arange(0, BLOCK_N_PUSH)
    row_stride = H_push + GATE_PAD
    for src_pos in range(pid, M, num_progs):
        sp64 = src_pos.to(tl.int64)
        dst_rank = tl.load(write_rank_by_src_ptr + sp64)
        dst_off = tl.load(write_off_by_src_ptr + sp64).to(tl.int64)
        dst_base = dl.symm_at(combine_buf_ptr, dst_rank) + dst_off * row_stride
        for ns in range(0, H_push, BLOCK_N_PUSH):
            mask = ovp < (H_push - ns)
            val = tl.load(hidden_buf_ptr + sp64 * H_push + (ns + ovp),
                          mask=mask, other=0.0)
            tl.store(dst_base + ns + ovp, val, mask=mask)
        _store_gate_grad(dst_base + H_push, tl.load(grad_gate_ptr + sp64))


@triton.jit
def _mega_push_saved_segments(
    pid, cores, hidden_ptr, gate_ptr, combine_ptr,
    expert_offsets_ptr, seg_starts_ptr, dst_starts_ptr,
    WORLD: tl.constexpr, PHYSICAL_EXPERTS: tl.constexpr, H: tl.constexpr,
    BLOCK_N: tl.constexpr, GATE_PAD_C: tl.constexpr,
):
    'Store fallback using the same saved segments as the UDMA return.'
    cols = tl.arange(0, BLOCK_N)
    stride: tl.constexpr = H + GATE_PAD_C
    for bucket in range(PHYSICAL_EXPERTS * WORLD):
        expert = bucket // WORLD
        peer = (bucket % WORLD).to(tl.int32)
        offset = tl.load(expert_offsets_ptr + expert)
        seg = seg_starts_ptr + expert * (WORLD + 1) + peer
        begin = offset + tl.load(seg)
        end = offset + tl.load(seg + 1)
        if begin < end:
            destination = tl.load(dst_starts_ptr + bucket).to(tl.int64)
            remote = dl.symm_at(combine_ptr, peer)
            first = begin + (pid + cores - begin % cores) % cores
            for row in range(first, end, cores):
                dst = remote + (destination + row - begin) * stride
                for col in range(0, H, BLOCK_N):
                    valid = cols < H - col
                    values = tl.load(hidden_ptr + row.to(tl.int64) * H + col + cols,
                                     mask=valid, other=0.0)
                    tl.store(dst + col + cols, values, mask=valid)
                _store_gate_grad(dst + H, tl.load(gate_ptr + row))


@triton.jit
def _mega_reduce(
    pid, num_progs,
    inv_sort_idxs_ptr,
    combine_buf_ptr,
    output_ptr,
    grad_routing_ptr,
    B, topk, H_push,
    stride_om, stride_on,
    BLOCK_N_PUSH: tl.constexpr, GATE_PAD: tl.constexpr,
):
    'Topk-sum reduce peer_mem -> grad_hidden + gather the packed gate'
    ovr = tl.arange(0, BLOCK_N_PUSH)
    row_stride = H_push + GATE_PAD
    for ti in range(pid, B, num_progs):
        ti64 = ti.to(tl.int64)
        for j in range(topk):
            fi = (ti * topk + j).to(tl.int64)
            sp = tl.load(inv_sort_idxs_ptr + fi).to(tl.int64)
            tl.store(grad_routing_ptr + fi,
                     _load_gate_grad(combine_buf_ptr + sp * row_stride + H_push))
        for ns in range(0, H_push, BLOCK_N_PUSH):
            mask = ovr < (H_push - ns)
            acc = tl.zeros((BLOCK_N_PUSH,), dtype=tl.float32)
            for j in range(topk):
                fi = ti * topk + j
                sp = tl.load(inv_sort_idxs_ptr + fi).to(tl.int64)
                acc += tl.load(combine_buf_ptr + sp * row_stride + (ns + ovr),
                               mask=mask, other=0.0)
            oo = ti64 * stride_om + (ns + ovr) * stride_on
            tl.store(output_ptr + oo, acc.to(output_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _mega_down_copy_chunks(dst, src, first_chunk, ncores, n_down,
                           BLK: tl.constexpr):
    """Copy down-gradient elements in strided chunks across cores."""
    offsets = tl.arange(0, BLK)
    for chunk in range(first_chunk, tl.cdiv(n_down, BLK), ncores):
        index = chunk * BLK + offsets
        value = tl.load(src + index, mask=index < n_down, other=0.0)
        tl.store(dst + index, value, mask=index < n_down)


@triton.jit
def _mega_grad_seed_sink(
    pid, ncores,
    grad_fc1_ptr,              # [home or physical experts, 2F, H] (P5 output)
    grad_fc2_ptr,              # [home or physical experts, H, F] (P3 output)
    acc_gate_up_ptr,           # [home experts, 2F, H] reduction output
    acc_down_ptr,              # [home experts, H, F] reduction output
    gate_up_slot_ptr,          # symmetric [home experts, 2F, H] linear storage
    down_slot_ptr,             # symmetric [home experts, H, F] linear storage
    consumed_ptr, consumed_count,
    HOME_EXPERTS, H_dim, F_dim,
    BLK: tl.constexpr,
    SINK_GU: tl.constexpr, SINK_DN: tl.constexpr,
    replica_down_ready_ptr=None, reprefetch_epoch=0,
    WAIT_REPLICA_DOWN: tl.constexpr = False,
    p3_ready_ptr=None, p3_epoch=0,
    WAIT_P3: tl.constexpr = False,
    SEED_HOME: tl.constexpr = True,
    replica_grad_fc1_ptr=None, replica_grad_fc2_ptr=None,
    SPLIT_WGRAD: tl.constexpr = False,
):
    'P6a seed+sink, SPLIT BY TABLE for the transport wave (2026-09-10):'
    n_down = H_dim * F_dim
    offs = tl.arange(0, BLK)
    rows = HOME_EXPERTS + consumed_count
    first_row = 0 if SEED_HOME else HOME_EXPERTS
    if SINK_GU:
        n_gu = H_dim * 2 * F_dim
        gu_chunks = tl.cdiv(n_gu, BLK)
        for task in range(first_row * gu_chunks + pid, rows * gu_chunks, ncores):
            row = task // gu_chunks
            start = (task - row * gu_chunks) * BLK
            mask = start + offs < n_gu
            if row < HOME_EXPERTS:
                base = row.to(tl.int64) * n_gu
                value = tl.load(grad_fc1_ptr + base + start + offs,
                                mask=mask, other=0.0)
                tl.store(acc_gate_up_ptr + base + start + offs,
                         value.to(tl.float32), mask=mask)
            else:
                slot = tl.load(consumed_ptr + (row - HOME_EXPERTS)).to(tl.int64)
                if SPLIT_WGRAD:
                    value = tl.load(replica_grad_fc1_ptr + slot * n_gu + start + offs,
                                    mask=mask, other=0.0)
                else:
                    source = (HOME_EXPERTS + slot) * n_gu
                    value = tl.load(grad_fc1_ptr + source + start + offs,
                                    mask=mask, other=0.0)
                tl.store(gate_up_slot_ptr + slot * n_gu + start + offs,
                         value, mask=mask)
    if SINK_DN:
        dn_chunks = tl.cdiv(n_down, BLK)
        if WAIT_REPLICA_DOWN or WAIT_P3:
            if sub_vec_id() == 0:
                tl.static_assert(not (SPLIT_WGRAD and WAIT_P3),
                                 "split wgrad requires the full B2 barrier")
                source = grad_fc2_ptr
                if WAIT_P3:
                    token = 0
                    for producer in range(ncores):
                        token += dl.wait(p3_ready_ptr + producer * 16,
                                         1, "gpu", "acquire", waitValue=p3_epoch)
                    source = dl.consume_token(grad_fc2_ptr, token)
                for row in range(first_row, rows):
                    first = (pid - (row * dn_chunks) % ncores + ncores) % ncores
                    if first < dn_chunks:
                        if row < HOME_EXPERTS:
                            row64 = row.to(tl.int64)
                            _mega_down_copy_chunks(
                                acc_down_ptr + row64 * n_down,
                                source + row64 * n_down,
                                first, ncores, n_down, BLK)
                        else:
                            slot = tl.load(consumed_ptr + (row - HOME_EXPERTS))
                            ready_slot_ptr = down_slot_ptr
                            if WAIT_REPLICA_DOWN:
                                token = dl.wait(replica_down_ready_ptr + slot * 16,
                                                1, "gpu", "acquire",
                                                waitValue=reprefetch_epoch)
                                ready_slot_ptr = dl.consume_token(down_slot_ptr, token)
                            if SPLIT_WGRAD:
                                _mega_down_copy_chunks(
                                    ready_slot_ptr + slot.to(tl.int64) * n_down,
                                    replica_grad_fc2_ptr + slot.to(tl.int64) * n_down,
                                    first, ncores, n_down, BLK)
                            else:
                                _mega_down_copy_chunks(
                                    ready_slot_ptr + slot.to(tl.int64) * n_down,
                                    source + (HOME_EXPERTS + slot).to(tl.int64) * n_down,
                                    first, ncores, n_down, BLK)
        else:
            for task in range(first_row * dn_chunks + pid, rows * dn_chunks, ncores):
                row = task // dn_chunks
                start = (task - row * dn_chunks) * BLK
                m = (start + offs) < n_down
                if row < HOME_EXPERTS:
                    row64 = row.to(tl.int64)
                    v = tl.load(grad_fc2_ptr + row64 * n_down + start + offs,
                                mask=m, other=0.0)
                    tl.store(acc_down_ptr + row64 * n_down + start + offs,
                             v.to(tl.float32), mask=m)
                else:
                    slot = tl.load(consumed_ptr + (row - HOME_EXPERTS))
                    slot64 = slot.to(tl.int64)
                    phys64 = (HOME_EXPERTS + slot).to(tl.int64)
                    if SPLIT_WGRAD:
                        v = tl.load(replica_grad_fc2_ptr + slot64 * n_down + start + offs,
                                    mask=m, other=0.0)
                    else:
                        v = tl.load(grad_fc2_ptr + phys64 * n_down + start + offs,
                                    mask=m, other=0.0)
                    tl.store(down_slot_ptr + slot64 * n_down + start + offs,
                             v, mask=m)
    _local_fence()


@triton.jit
def _mega_grad_reduce_udma(
    pid, ncores, seed_ptr, output_ptr, slot_ptr,
    desc_peer_ptr, desc_slot_ptr, home_offsets_ptr,
    staging_ptr, arrival_ptr, epoch, elems, wait_dbg_ptr,
    HOME_EXPERTS: tl.constexpr, CHUNK: tl.constexpr, ACC_BLK: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
    WAIT_DEBUG: tl.constexpr, DEFERRED_WAIT: tl.constexpr,
    DEFER_SPINS: tl.constexpr, SITE: tl.constexpr,
):
    'Reduce one table in FP32 blocks, casting only the final sum to BF16.'
    offsets = tl.arange(0, ACC_BLK)
    chunks = tl.cdiv(elems, CHUNK)
    for task in range(pid, HOME_EXPERTS * chunks, ncores):
        home = task // chunks
        chunk_start = (task - home * chunks) * CHUNK
        count = tl.minimum(CHUNK, elems - chunk_start)
        start = tl.load(home_offsets_ptr + home)
        end = tl.load(home_offsets_ptr + home + 1)
        for block_start in range(0, count, ACC_BLK):
            local = block_start + offsets
            mask = local < count
            index = home.to(tl.int64) * elems + chunk_start + local
            acc = tl.load(seed_ptr + index, mask=mask, other=0.0).to(tl.float32)
            for ordinal in range(start, end):
                peer = tl.load(desc_peer_ptr + ordinal)
                slot = tl.load(desc_slot_ptr + ordinal).to(tl.int64)
                if peer == LOCAL_RANK:
                    acc += tl.load(slot_ptr + slot * elems + chunk_start + local,
                                   mask=mask, other=0.0).to(tl.float32)
                else:
                    sidx = ordinal * chunks + (task - home * chunks)
                    value = epoch
                    token = 0
                    ready = True
                    if WAIT_DEBUG:
                        _wait_bounded_report(arrival_ptr + 2 * sidx, value, SITE,
                                             task, ordinal, pid, wait_dbg_ptr)
                    elif DEFERRED_WAIT:
                        observed = tl.load(arrival_ptr + 2 * sidx)
                        spins = 0
                        while (observed < value) & (spins < DEFER_SPINS):
                            observed = tl.load(arrival_ptr + 2 * sidx)
                            spins += 1
                        ready = observed >= value
                        if ready:
                            token = dl.wait(arrival_ptr + 2 * sidx, 1, "gpu",
                                            "acquire", waitValue=value)
                        else:
                            tl.store(wait_dbg_ptr + pid * 8 + 0, SITE + 10)
                            tl.store(wait_dbg_ptr + pid * 8 + 1, task)
                            tl.store(wait_dbg_ptr + pid * 8 + 2, value)
                            tl.store(wait_dbg_ptr + pid * 8 + 3, observed)
                            tl.store(wait_dbg_ptr + pid * 8 + 4, ordinal)
                            tl.store(wait_dbg_ptr + pid * 8 + 5, spins)
                    else:
                        token = dl.wait(arrival_ptr + 2 * sidx, 1, "gpu",
                                        "acquire", waitValue=value)
                    source = dl.consume_token(staging_ptr, token)
                    if ready:
                        acc += tl.load(source + sidx.to(tl.int64) * CHUNK + local,
                                       mask=mask, other=0.0).to(tl.float32)
            tl.store(output_ptr + index, acc.to(output_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _mega_grad_owner_pull(
    pid, ncores,
    acc_gate_up_ptr, acc_down_ptr,
    gate_up_slot_ptr, down_slot_ptr,
    desc_peer_ptr, desc_slot_ptr, home_offsets_ptr,
    staging_gu_ptr, staging_dn_ptr,   # compact UDMA replica rows
    grad_arr_gu_ptr, grad_arr_dn_ptr,     # arrival words, LOW int32 views (UDMA)
    grad_cred_gu_ptr, grad_cred_dn_ptr,   # unused signature placeholders
    gtrans_epoch,
    gu_elems, dn_elems,
    wait_dbg_ptr,
    HOME_EXPERTS: tl.constexpr,
    GRAD_CHUNK: tl.constexpr, ACC_BLK: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
    PULL_GU: tl.constexpr, PULL_DN: tl.constexpr,
    GRAD_UDMA: tl.constexpr,
    WAIT_DEBUG: tl.constexpr,
    DEFERRED_WAIT: tl.constexpr,
    DEFER_SPINS: tl.constexpr,
    seed_gate_up_ptr=None, seed_down_ptr=None,
):
    'P6b direct owner reduction for the UDMA push transport.'
    tl.static_assert(GRAD_UDMA)
    if PULL_GU:
        _mega_grad_reduce_udma(
            pid, ncores, seed_gate_up_ptr, acc_gate_up_ptr, gate_up_slot_ptr,
            desc_peer_ptr, desc_slot_ptr, home_offsets_ptr,
            staging_gu_ptr, grad_arr_gu_ptr, gtrans_epoch, gu_elems, wait_dbg_ptr,
            HOME_EXPERTS, GRAD_CHUNK, ACC_BLK, LOCAL_RANK,
            WAIT_DEBUG, DEFERRED_WAIT, DEFER_SPINS, 10)
    if PULL_DN:
        _mega_grad_reduce_udma(
            pid, ncores, seed_down_ptr, acc_down_ptr, down_slot_ptr,
            desc_peer_ptr, desc_slot_ptr, home_offsets_ptr,
            staging_dn_ptr, grad_arr_dn_ptr, gtrans_epoch, dn_elems, wait_dbg_ptr,
            HOME_EXPERTS, GRAD_CHUNK, ACC_BLK, LOCAL_RANK,
            WAIT_DEBUG, DEFERRED_WAIT, DEFER_SPINS, 11)


@triton.jit
def _mega_grad_udma_push_sweep(
        pid, num_cores,
        push_sched_ptr,          # [HOME_EXPERTS] rows: dest, home, descriptor, my_slot
        gate_up_slot_ptr, down_slot_ptr,
        staging_gu_ptr, staging_dn_ptr,   # shared payload, leased by table/phase
        grad_arr_gu_ptr, grad_arr_dn_ptr,  # arrival words, u64 views (tail SET)
        grad_cred_gu_ptr, grad_cred_dn_ptr,  # unused signature placeholders
        gu_elems, dn_elems, gtrans_epoch,
        wait_dbg_ptr,
        HOME_EXPERTS: tl.constexpr,
        GRAD_CHUNK: tl.constexpr,
        LOCAL_RANK: tl.constexpr,
        PUSH_GU: tl.constexpr, PUSH_DN: tl.constexpr,
        WAIT_DEBUG: tl.constexpr,
        WORLD_SIZE: tl.constexpr,
):
    'Peer side of the GRAD_UDMA grad transport (2026-09-22 combo plan,'
    tl.static_assert(not (PUSH_GU and PUSH_DN),
                     "shared UDMA staging requires one table per phase")
    pushed = False
    if PUSH_GU:
        gu_chunks = tl.cdiv(gu_elems, GRAD_CHUNK)
        for row in range(0, HOME_EXPERTS):
            dest = tl.load(push_sched_ptr + row * 4 + 0)
            descriptor = tl.load(push_sched_ptr + row * 4 + 2)
            my_slot = tl.load(push_sched_ptr + row * 4 + 3)
            if (dest % num_cores == pid) & (dest != LOCAL_RANK) & (descriptor >= 0):
                pushed = True
                val = gtrans_epoch
                slot64 = my_slot.to(tl.int64)
                for chunk in range(0, gu_chunks):
                    cs = chunk * GRAD_CHUNK
                    cnt = tl.minimum(GRAD_CHUNK, gu_elems - cs)
                    sidx = descriptor * gu_chunks + chunk
                    _udma_put_signal_nbi(
                        staging_gu_ptr + sidx.to(tl.int64) * GRAD_CHUNK,
                        gate_up_slot_ptr + slot64 * gu_elems + cs,
                        cnt, grad_arr_gu_ptr + sidx,
                        val.to(tl.uint64), dest)
    if PUSH_DN:
        dn_chunks = tl.cdiv(dn_elems, GRAD_CHUNK)
        for row in range(0, HOME_EXPERTS):
            dest = tl.load(push_sched_ptr + row * 4 + 0)
            descriptor = tl.load(push_sched_ptr + row * 4 + 2)
            my_slot = tl.load(push_sched_ptr + row * 4 + 3)
            if (dest % num_cores == pid) & (dest != LOCAL_RANK) & (descriptor >= 0):
                pushed = True
                val = gtrans_epoch
                slot64 = my_slot.to(tl.int64)
                for chunk in range(0, dn_chunks):
                    cs = chunk * GRAD_CHUNK
                    cnt = tl.minimum(GRAD_CHUNK, dn_elems - cs)
                    sidx = descriptor * dn_chunks + chunk
                    _udma_put_signal_nbi(
                        staging_dn_ptr + sidx.to(tl.int64) * GRAD_CHUNK,
                        down_slot_ptr + slot64 * dn_elems + cs,
                        cnt, grad_arr_dn_ptr + sidx,
                        val.to(tl.uint64), dest)
    if pushed:
        for peer in range(pid, WORLD_SIZE, num_cores):
            if peer != LOCAL_RANK:
                _udma_quiet(peer)


@triton.jit
def _redispatch_hidden_direct(
    pid, nprogs,
    hidden_ptr, stride_rm,
    send_src_idx_ptr, redis_buf_ptr,
    send_bucket_starts_ptr, send_counts_re_ptr, send_bucket_dst_starts_ptr,
    task_begin, task_end,
    H: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    PHYSICAL_EXPERTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    "Redispatch hidden rows directly into remote expert buffers."
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    for work_id in range(task_begin + pid, task_end, nprogs):
        dst_rank = (work_id % WORLD_SIZE).to(tl.int32)
        expert_id = work_id // WORLD_SIZE
        task_id = dst_rank * PHYSICAL_EXPERTS + expert_id
        task_start = tl.load(send_bucket_starts_ptr + task_id)
        task_count = tl.load(send_counts_re_ptr + task_id)
        task_dst_start = tl.load(send_bucket_dst_starts_ptr + task_id)
        remote = dl.symm_at(redis_buf_ptr, dst_rank)
        for tile_start in range(0, task_count, BLOCK_M):
            tile_rows = tile_start + rows
            row_mask = tile_rows < task_count
            source_rows = tl.load(
                send_src_idx_ptr + task_start + tile_rows,
                mask=row_mask, other=0).to(tl.int64)
            dst_rows = (task_dst_start + tile_rows).to(tl.int64)
            for col_start in range(0, H, BLOCK_N):
                cc = col_start + cols
                col_mask = cc < H
                values = tl.load(
                    hidden_ptr + source_rows[:, None] * stride_rm + cc[None, :],
                    mask=row_mask[:, None] & col_mask[None, :], other=0.0)
                tl.store(
                    remote + dst_rows[:, None] * H + cc[None, :], values,
                    mask=row_mask[:, None] & col_mask[None, :])


@triton.jit
def _recompute_act_rows(
    pid, nprogs,
    fc1_out_ptr, stride_om,
    scale_ptr,
    actw_ptr, stride_am,
    ffn, n_rows,
    situ_beta, situ_linear_beta, clamp_limit,
    BLOCK_SIZE: tl.constexpr,
    ACTIVATION: tl.constexpr,
    HAS_LINEAR_BETA: tl.constexpr,
    fc1_scale_ptr,
    FC1_FP8: tl.constexpr, FC1_GROUP_N: tl.constexpr,
):
    "weighted_swiglu's row formula verbatim (tl.math.tanh, fp32"
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < ffn
    for row in range(pid, n_rows, nprogs):
        r64 = row.to(tl.int64)
        gate = tl.load(fc1_out_ptr + r64 * stride_om + offs,
                       mask=mask, other=0.0).to(tl.float32)
        up = tl.load(fc1_out_ptr + r64 * stride_om + ffn + offs,
                     mask=mask, other=0.0).to(tl.float32)
        if FC1_FP8:
            scale_row = fc1_scale_ptr + r64 * ((2 * ffn) // FC1_GROUP_N)
            gate = gate * tl.load(scale_row + offs // FC1_GROUP_N,
                                  mask=mask, other=0.0)
            up = up * tl.load(scale_row + (ffn + offs) // FC1_GROUP_N,
                              mask=mask, other=0.0)
        if ACTIVATION == 0:
            act = gate * tl.sigmoid(gate) * up
        elif ACTIVATION == 2:
            gc = tl.minimum(gate, clamp_limit)
            uc = tl.minimum(tl.maximum(up, -clamp_limit), clamp_limit)
            act = gc * tl.sigmoid(gc) * uc
        else:
            situ_a = situ_beta * tl.math.tanh(gate / situ_beta) * tl.sigmoid(gate)
            if HAS_LINEAR_BETA:
                up = situ_linear_beta * tl.math.tanh(up / situ_linear_beta)
            act = situ_a * up
        sc = tl.load(scale_ptr + r64).to(tl.float32)
        act = act * sc
        tl.store(actw_ptr + r64 * stride_am + offs,
                 act.to(actw_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=[
    "signal_epoch",
    "repref_epoch", "repref_desc_count",   # re-prefetch routing geometry
])
def kernel_moe_backward_mega(
    gco_ptr, peer_mem_ptr, signal_mem_ptr,
    send_bucket_starts_ptr, send_counts_re_ptr, send_bucket_dst_starts_ptr,
    H: tl.constexpr, stride_gm, stride_gn, source_route_ptr, source_topk,
    fc2_ptr, grad_swiglu_ptr,
    recv_per_expert_ptr, recv_expert_offs_ptr, recv_counts_re_ptr,
    N1, K1,
    stride_we1, stride_wk1, stride_wn1,
    signal_epoch,
    AB_ptr,                     # fc1_output [M, 2*ffn] contiguous (stride K4)
    scale_ptr,                  # recv_weights_sorted [M]
    dAB_ptr,                    # grad_fc1_output out [M, 2*ffn] (== inp4_ptr)
    dscale_ptr,                 # grad_gate out [M] (== grad_gate_ptr)
    ffn, n_rows,
    situ_beta, situ_linear_beta, clamp_limit,
    orig_in3_ptr, stride_om3, stride_ok3,      # swiglu_out_weighted [M, ffn]
    grad_fc2_ptr, stride_we3, stride_wn3, stride_wk3,
    split_cum_ptr, expert_counts_ptr,          # shared by P3/P5
    N3, K3, num_tn3, num_tk3, w3_total,
    fc1_combined_ptr, stride_we4, stride_wk4, stride_wn4,
    hidden_buf_ptr,
    tile_expert_ptr, tile_row0_ptr, tile_rows_ptr,
    N4, K4, num_tiles_n4, num_tiles_m4,
    stride_im4, stride_ik4,
    write_rank_by_src_ptr, write_off_by_src_ptr,
    M4,
    inv_sort_ptr, grad_hidden_ptr, grad_routing_ptr,
    B4, topk4,
    orig_in5_ptr, stride_om5, stride_ok5,      # recv_hidden_sorted [M, H]
    grad_fc1_ptr, stride_we5, stride_wn5, stride_wk5,
    N5, K5, num_tn5, num_tk5, w5_split, w5_total,
    D_BM: tl.constexpr, D_BN: tl.constexpr, D_BK: tl.constexpr,
    DISPATCH_COPY_ELEMENTS: tl.constexpr,
    PUSH_BLOCK_M: tl.constexpr,
    WORLD_SIZE: tl.constexpr, PHYSICAL_EXPERTS: tl.constexpr,
    MAX_BWD_TILES: tl.constexpr, LOCAL_RANK: tl.constexpr,
    BLOCK_H_PUSH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ACTIVATION: tl.constexpr, HAS_LINEAR_BETA: tl.constexpr,
    FC1_FP8: tl.constexpr, FC1_GROUP_N: tl.constexpr,
    W_BM: tl.constexpr, W_BN: tl.constexpr, W_BK: tl.constexpr,
    W_NS: tl.constexpr,
    C_BM: tl.constexpr, C_BN: tl.constexpr, C_BK: tl.constexpr,
    C_NS: tl.constexpr,
    BLOCK_N_PUSH: tl.constexpr, GATE_PAD_C: tl.constexpr,
    P1_ON: tl.constexpr, P23_ON: tl.constexpr,
    P4_ON: tl.constexpr, P5_ON: tl.constexpr,
    combine_buf_ptr,
    fc1_scale_ptr,
    replica_fc2_ptr, stride_rwe1, stride_rwk1, stride_rwn1,   # P1 replica fc2
    replica_w4_ptr, stride_rwe4, stride_rwk4, stride_rwn4,    # P4a replica gate/up
    tile_home_bound4, home_base4,
    acc_gate_up_ptr, acc_down_ptr,           # GU [home,2F,H] and DN [home,H,F] reduction outputs
    gate_up_slot_ptr, down_slot_ptr,         # symmetric tables with the same linear layouts
    grad_desc_peer_ptr, grad_desc_slot_ptr, grad_home_offsets_ptr,
    grad_consumed_slots_ptr, grad_consumed_count,
    staging_gu_ptr, staging_dn_ptr,          # [task, chunk] UDMA rows
    grad_arr_gu_ptr, grad_arr_dn_ptr,          # arrival words, u64 views (UDMA pusher)
    grad_arr_gu_i32_ptr, grad_arr_dn_i32_ptr,  # arrival words, low-int32 views (UDMA consumer)
    grad_cred_gu_ptr, grad_cred_dn_ptr,        # unused signature placeholders
    grad_push_sched_ptr, gtrans_epoch,
    gate_up_elems, down_elems,
    HOME_EXPERTS: tl.constexpr, ACTIVE_E: tl.constexpr,
    GRAD_REDUCE: tl.constexpr,
    GRAD_UDMA: tl.constexpr,
    GRAD_PULL: tl.constexpr, GRAD_PULL_BUFFER_DEPTH: tl.constexpr,
    GRAD_CHUNK: tl.constexpr, ACC_BLK: tl.constexpr,
    GRAD_ACCUM_BLOCK: tl.constexpr,
    repref_etc_ptr, repref_desc_ids_ptr, repref_desc_count,
    repref_gate_ready_ptr, repref_down_ready_ptr, repref_epoch,
    rref_gu_src_ptr, rref_dn_src_ptr,
    repref_gate_ready_u64_ptr, repref_down_ready_u64_ptr,
    wait_dbg_ptr, rref_rb_ptr,
    x_signal_ptr, x_signal_u64_ptr, x_signal_epoch,
    x_seen_ptr, x_seen_stride,
    REPREFETCH: tl.constexpr,
    REPREFETCH_FUSED: tl.constexpr,
    X_READY_PIPELINE: tl.constexpr,
    WAIT_DEBUG: tl.constexpr,
    DEFERRED_WAIT: tl.constexpr, DEFER_SPINS: tl.constexpr,
    RREF_GU_ELEMS: tl.constexpr, RREF_GU_CHUNK: tl.constexpr, RREF_GU_NCHUNK: tl.constexpr,
    RREF_DN_ELEMS: tl.constexpr, RREF_DN_CHUNK: tl.constexpr, RREF_DN_NCHUNK: tl.constexpr,
    replica_grad_fc1_ptr, replica_grad_fc2_ptr,
    SPLIT_WGRAD: tl.constexpr,
    dispatch_packed_ptr, dispatch_signal_u64_ptr,
    DISPATCH_UDMA: tl.constexpr,
):
    'One launch for the whole non-MoonEP MoE backward — see the module'
    pid = tl.program_id(axis=0)
    num_cores = tl.num_programs(axis=0)


    if DISPATCH_UDMA:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            _pack_backward_routes(
                pid * 2 + sub_vec_id(), num_cores * 2,
                gco_ptr, stride_gm, stride_gn, source_route_ptr, source_topk,
                dispatch_packed_ptr, send_bucket_starts_ptr, send_counts_re_ptr,
                H, WORLD_SIZE, PHYSICAL_EXPERTS, PUSH_BLOCK_M)
        _mixed_backward_barrier(WORLD_SIZE)

    if P1_ON:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if REPREFETCH_FUSED:
                if (sub_vec_id() == 1) & (repref_desc_count > 0):
                    for peer in range(pid, WORLD_SIZE, num_cores):
                        if peer != LOCAL_RANK:
                            _push_replica_weights_udma_peer(
                                peer, rref_gu_src_ptr, rref_dn_src_ptr,
                                replica_w4_ptr, replica_fc2_ptr,
                                repref_gate_ready_u64_ptr, repref_down_ready_u64_ptr,
                                repref_etc_ptr, repref_epoch,
                                LOCAL_RANK, HOME_EXPERTS,
                                RREF_GU_ELEMS, RREF_GU_CHUNK,
                                RREF_DN_ELEMS, RREF_DN_CHUNK,
                                DOWN_FIRST_ALL_SLOTS=True, PANEL_MASK=3)
            if DISPATCH_UDMA:
                _deliver_backward_packed_tiles(
                    pid, num_cores, dispatch_packed_ptr, peer_mem_ptr,
                    signal_mem_ptr, dispatch_signal_u64_ptr,
                    send_bucket_starts_ptr, send_counts_re_ptr,
                    send_bucket_dst_starts_ptr, signal_epoch,
                    H, WORLD_SIZE, PHYSICAL_EXPERTS, LOCAL_RANK, MAX_BWD_TILES,
                    SIGNAL_TILES=True, DRAIN=False, BLOCK_M=PUSH_BLOCK_M)
            elif sub_vec_id() == 0:
                _dispatch_grad_source_tiles(
                    pid, num_cores,
                    gco_ptr, peer_mem_ptr, signal_mem_ptr,
                    send_bucket_starts_ptr, send_counts_re_ptr,
                    send_bucket_dst_starts_ptr,
                    signal_epoch, H, stride_gm, stride_gn, source_route_ptr, source_topk,
                    LOCAL_RANK, WORLD_SIZE, PHYSICAL_EXPERTS,
                    MAX_BWD_TILES, PUSH_BLOCK_M, BLOCK_H_PUSH,
                    COPY_ELEMENTS=DISPATCH_COPY_ELEMENTS)
        with al.scope(core_mode="cube", disable_auto_sync=True):
            _fc2_bwd_gemm_merged_tiles_wait(
                pid, num_cores,
                peer_mem_ptr, signal_mem_ptr, fc2_ptr, grad_swiglu_ptr,
                recv_per_expert_ptr, recv_expert_offs_ptr, recv_counts_re_ptr,
                signal_epoch,
                N1, K1,
                H, 1, stride_we1, stride_wk1, stride_wn1, N1, 1,
                D_BM, D_BN, D_BK, PUSH_BLOCK_M,
                WORLD_SIZE, PHYSICAL_EXPERTS,
                0, HOME_EXPERTS, 0,
                MAX_BWD_TILES, tl.bfloat16,
                signal_mem_ptr, signal_epoch, SIGNAL_ON=False,
                LOCAL_RANK=LOCAL_RANK,
                wait_dbg_ptr=wait_dbg_ptr, WAIT_DEBUG=WAIT_DEBUG,
                DEFERRED_WAIT=DEFERRED_WAIT, DEFER_SPINS=DEFER_SPINS)
            if ACTIVE_E > HOME_EXPERTS:
                _fc2_bwd_gemm_merged_tiles_wait(
                    pid, num_cores,
                    peer_mem_ptr, signal_mem_ptr, replica_fc2_ptr,
                    grad_swiglu_ptr,
                    recv_per_expert_ptr, recv_expert_offs_ptr,
                    recv_counts_re_ptr,
                    signal_epoch,
                    N1, K1,
                    H, 1, stride_rwe1, stride_rwk1, stride_rwn1, N1, 1,
                    D_BM, D_BN, D_BK, PUSH_BLOCK_M,
                    WORLD_SIZE, PHYSICAL_EXPERTS,
                    HOME_EXPERTS, ACTIVE_E, HOME_EXPERTS,
                    MAX_BWD_TILES, tl.bfloat16,
                    signal_mem_ptr, signal_epoch, SIGNAL_ON=False,
                    LOCAL_RANK=LOCAL_RANK,
                    replica_weight_ready_ptr=repref_down_ready_ptr,
                    replica_weight_epoch=repref_epoch,
                    WAIT_REPLICA_WEIGHTS=REPREFETCH_FUSED,
                    wait_dbg_ptr=wait_dbg_ptr, WAIT_DEBUG=WAIT_DEBUG,
                    DEFERRED_WAIT=DEFERRED_WAIT, DEFER_SPINS=DEFER_SPINS)
    _mixed_backward_barrier(WORLD_SIZE)

    if P23_ON:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            _mega_swiglu_bwd(
                pid, num_cores,
                grad_swiglu_ptr, N1,
                AB_ptr, K4,
                ffn, scale_ptr, dAB_ptr, dscale_ptr, n_rows,
                situ_beta, situ_linear_beta, clamp_limit,
                BLOCK_SIZE, ACTIVATION, HAS_LINEAR_BETA,
                fc1_scale_ptr, FC1_FP8, FC1_GROUP_N)
        with al.scope(core_mode="cube", disable_auto_sync=True):
            _mega_wgrad_sweep(
                pid, num_cores,
                peer_mem_ptr, H, 1,
                orig_in3_ptr, stride_om3, stride_ok3,
                grad_fc2_ptr, stride_we3, stride_wn3, stride_wk3,
                split_cum_ptr, expert_counts_ptr,
                N3, K3, num_tn3, num_tk3, 0, w3_total,
                W_BM, W_BN, W_BK, W_NS,
                replica_grad_w_ptr=replica_grad_fc2_ptr,
                HOME_EXPERTS=HOME_EXPERTS, SPLIT_OUTPUT=SPLIT_WGRAD,
                WAIT_DISP=False,
                wait_dbg_ptr=wait_dbg_ptr, DEFERRED_WAIT=DEFERRED_WAIT,
                DEFER_SPINS=DEFER_SPINS,
                signal_mem_ptr=signal_mem_ptr, signal_epoch_val=signal_epoch,
                recv_counts_re_ptr=recv_counts_re_ptr,
                WORLD_SIZE_C=WORLD_SIZE, PHYSICAL_EXPERTS=PHYSICAL_EXPERTS,
                MAX_BWD_TILES_C=MAX_BWD_TILES, TILE_M_C=64)
    if DISPATCH_UDMA or REPREFETCH_FUSED:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if sub_vec_id() == 1:
                for peer in range(pid, WORLD_SIZE, num_cores):
                    if peer != LOCAL_RANK:
                        _udma_quiet(peer)
    _mixed_backward_barrier(WORLD_SIZE)

    if GRAD_REDUCE:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            _mega_grad_seed_sink(
                pid, num_cores,
                grad_fc1_ptr, grad_fc2_ptr,
                acc_gate_up_ptr, acc_down_ptr,
                gate_up_slot_ptr, down_slot_ptr,
                grad_consumed_slots_ptr, grad_consumed_count,
                HOME_EXPERTS, H, ffn,
                GRAD_ACCUM_BLOCK,
                replica_grad_fc1_ptr=replica_grad_fc1_ptr,
                replica_grad_fc2_ptr=replica_grad_fc2_ptr, SPLIT_WGRAD=SPLIT_WGRAD,
                SINK_GU=0, SINK_DN=1,
                replica_down_ready_ptr=repref_down_ready_ptr,
                reprefetch_epoch=repref_epoch,
                WAIT_REPLICA_DOWN=False,
                WAIT_P3=False, SEED_HOME=not GRAD_UDMA)

    if P4_ON:
        with al.scope(core_mode="cube", disable_auto_sync=True):
            _mega_combine_gemm(
                pid, num_cores,
                dAB_ptr, stride_im4, stride_ik4,
                fc1_combined_ptr, stride_we4, stride_wk4, stride_wn4,
                0,
                hidden_buf_ptr,
                tile_expert_ptr, tile_row0_ptr, tile_rows_ptr,
                N4, K4, num_tiles_n4, num_tiles_m4,
                0, tile_home_bound4,
                signal_mem_ptr, signal_epoch,
                C_BM, C_BN, C_BK, C_NS,
                SIGNAL_ON=False, LOCAL_RANK=LOCAL_RANK,
                GROUP_M=8)
            if ACTIVE_E > HOME_EXPERTS:
                _mega_combine_gemm(
                    pid, num_cores,
                    dAB_ptr, stride_im4, stride_ik4,
                    replica_w4_ptr, stride_rwe4, stride_rwk4, stride_rwn4,
                    home_base4,
                    hidden_buf_ptr,
                    tile_expert_ptr, tile_row0_ptr, tile_rows_ptr,
                    N4, K4, num_tiles_n4, num_tiles_m4,
                    tile_home_bound4, num_tiles_m4,
                    signal_mem_ptr, signal_epoch,
                    C_BM, C_BN, C_BK, C_NS,
                    SIGNAL_ON=False, LOCAL_RANK=LOCAL_RANK,
                    GROUP_M=8,
                    replica_weight_ready_ptr=repref_gate_ready_ptr,
                    replica_weight_epoch=repref_epoch,
                    WAIT_REPLICA_WEIGHTS=False,
                    wait_dbg_ptr=wait_dbg_ptr, WAIT_DEBUG=WAIT_DEBUG)
    _mixed_backward_barrier(WORLD_SIZE)

    if P4_ON:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if sub_vec_id() == 0:
                _mega_push_rows(
                    pid, num_cores,
                    hidden_buf_ptr,
                    write_rank_by_src_ptr, write_off_by_src_ptr,
                    combine_buf_ptr, dscale_ptr,
                    H, M4,
                    BLOCK_N_PUSH, GATE_PAD_C)

    if P5_ON:
        with al.scope(core_mode="cube", disable_auto_sync=True):
            _mega_wgrad_sweep(
                pid, num_cores,
                dAB_ptr, K4, 1,
                orig_in5_ptr, stride_om5, stride_ok5,
                grad_fc1_ptr, stride_we5, stride_wn5, stride_wk5,
                split_cum_ptr, expert_counts_ptr,
                N5, K5, num_tn5, num_tk5, 0, w5_split,
                W_BM, W_BN, W_BK, W_NS,
                replica_grad_w_ptr=replica_grad_fc1_ptr,
                HOME_EXPERTS=HOME_EXPERTS, SPLIT_OUTPUT=SPLIT_WGRAD,
                WAIT_DISP=0,
                signal_mem_ptr=signal_mem_ptr, signal_epoch_val=signal_epoch,
                recv_counts_re_ptr=recv_counts_re_ptr,
                WORLD_SIZE_C=WORLD_SIZE, PHYSICAL_EXPERTS=PHYSICAL_EXPERTS,
                MAX_BWD_TILES_C=MAX_BWD_TILES, TILE_M_C=64)
    _mixed_backward_barrier(WORLD_SIZE)

    if P4_ON:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            _mega_reduce(
                pid, num_cores,
                inv_sort_ptr, combine_buf_ptr,
                grad_hidden_ptr, grad_routing_ptr,
                B4, topk4, H,
                H, 1,
                BLOCK_N_PUSH, GATE_PAD_C)
    if P5_ON:
        with al.scope(core_mode="cube", disable_auto_sync=True):
            _mega_wgrad_sweep(
                pid, num_cores,
                dAB_ptr, K4, 1,
                orig_in5_ptr, stride_om5, stride_ok5,
                grad_fc1_ptr, stride_we5, stride_wn5, stride_wk5,
                split_cum_ptr, expert_counts_ptr,
                N5, K5, num_tn5, num_tk5, w5_split, w5_total,
                W_BM, W_BN, W_BK, W_NS,
                replica_grad_w_ptr=replica_grad_fc1_ptr,
                HOME_EXPERTS=HOME_EXPERTS, SPLIT_OUTPUT=SPLIT_WGRAD,
                WAIT_DISP=0,
                signal_mem_ptr=signal_mem_ptr, signal_epoch_val=signal_epoch,
                recv_counts_re_ptr=recv_counts_re_ptr,
                WORLD_SIZE_C=WORLD_SIZE, PHYSICAL_EXPERTS=PHYSICAL_EXPERTS,
                MAX_BWD_TILES_C=MAX_BWD_TILES, TILE_M_C=64)

    if GRAD_REDUCE:
        if GRAD_PULL:
            with al.scope(core_mode="vector", disable_auto_sync=True):
                if sub_vec_id() == 1:
                    reset_grad_pull_ring(pid, grad_arr_gu_i32_ptr, grad_cred_gu_ptr, GRAD_PULL_BUFFER_DEPTH)
                    reset_grad_pull_ring(pid, grad_arr_dn_i32_ptr, grad_cred_dn_ptr, GRAD_PULL_BUFFER_DEPTH)
        _mixed_backward_barrier(WORLD_SIZE)
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if GRAD_PULL:
                if sub_vec_id() == 0:
                    consume_grad_pull_ring(
                        pid, num_cores, acc_down_ptr, staging_dn_ptr,
                        grad_arr_dn_i32_ptr, grad_cred_dn_ptr,
                        grad_home_offsets_ptr, down_elems,
                        HOME_EXPERTS=HOME_EXPERTS, CHUNK=GRAD_CHUNK, BUFFER_DEPTH=GRAD_PULL_BUFFER_DEPTH,
                        ACC_BLOCK=ACC_BLK, LOCAL_RANK=LOCAL_RANK)
                else:
                    produce_grad_pull_ring(
                        pid, num_cores, down_slot_ptr, staging_dn_ptr,
                        grad_arr_dn_i32_ptr, grad_cred_dn_ptr,
                        grad_desc_peer_ptr, grad_desc_slot_ptr, grad_home_offsets_ptr, down_elems,
                        HOME_EXPERTS=HOME_EXPERTS, CHUNK=GRAD_CHUNK, BUFFER_DEPTH=GRAD_PULL_BUFFER_DEPTH,
                        LOCAL_RANK=LOCAL_RANK)
            elif sub_vec_id() == 0:
                _mega_grad_owner_pull(
                    pid, num_cores,
                    acc_gate_up_ptr, acc_down_ptr,
                    gate_up_slot_ptr, down_slot_ptr,
                    grad_desc_peer_ptr, grad_desc_slot_ptr, grad_home_offsets_ptr,
                    staging_gu_ptr, staging_dn_ptr,
                    grad_arr_gu_i32_ptr, grad_arr_dn_i32_ptr,
                    grad_cred_gu_ptr, grad_cred_dn_ptr, gtrans_epoch,
                    gate_up_elems, down_elems, wait_dbg_ptr,
                    HOME_EXPERTS=HOME_EXPERTS, GRAD_CHUNK=GRAD_CHUNK,
                    ACC_BLK=ACC_BLK, LOCAL_RANK=LOCAL_RANK,
                    PULL_GU=0, PULL_DN=1, GRAD_UDMA=GRAD_UDMA,
                    WAIT_DEBUG=WAIT_DEBUG,
                    DEFERRED_WAIT=DEFERRED_WAIT,
                    DEFER_SPINS=DEFER_SPINS,
                    seed_gate_up_ptr=grad_fc1_ptr, seed_down_ptr=grad_fc2_ptr)
            if GRAD_UDMA:
                if sub_vec_id() == 1:
                    _mega_grad_udma_push_sweep(
                        pid, num_cores,
                        grad_push_sched_ptr,
                        gate_up_slot_ptr, down_slot_ptr,
                        staging_gu_ptr, staging_dn_ptr,
                        grad_arr_gu_ptr, grad_arr_dn_ptr,
                        grad_cred_gu_ptr, grad_cred_dn_ptr,
                        gate_up_elems, down_elems, gtrans_epoch, wait_dbg_ptr,
                        HOME_EXPERTS=HOME_EXPERTS, GRAD_CHUNK=GRAD_CHUNK,
                        WORLD_SIZE=WORLD_SIZE, LOCAL_RANK=LOCAL_RANK,
                        PUSH_GU=0, PUSH_DN=1, WAIT_DEBUG=WAIT_DEBUG)
            _mega_grad_seed_sink(
                pid, num_cores,
                grad_fc1_ptr, grad_fc2_ptr,
                acc_gate_up_ptr, acc_down_ptr,
                gate_up_slot_ptr, down_slot_ptr,
                grad_consumed_slots_ptr, grad_consumed_count,
                HOME_EXPERTS, H, ffn,
                GRAD_ACCUM_BLOCK,
                replica_grad_fc1_ptr=replica_grad_fc1_ptr,
                replica_grad_fc2_ptr=replica_grad_fc2_ptr, SPLIT_WGRAD=SPLIT_WGRAD,
                SINK_GU=1, SINK_DN=0,
                SEED_HOME=not GRAD_UDMA)
        _mixed_backward_barrier(WORLD_SIZE)
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if GRAD_PULL:
                if sub_vec_id() == 0:
                    consume_grad_pull_ring(
                        pid, num_cores, acc_gate_up_ptr, staging_gu_ptr,
                        grad_arr_gu_i32_ptr, grad_cred_gu_ptr,
                        grad_home_offsets_ptr, gate_up_elems,
                        HOME_EXPERTS=HOME_EXPERTS, CHUNK=GRAD_CHUNK, BUFFER_DEPTH=GRAD_PULL_BUFFER_DEPTH,
                        ACC_BLOCK=ACC_BLK, LOCAL_RANK=LOCAL_RANK)
                else:
                    produce_grad_pull_ring(
                        pid, num_cores, gate_up_slot_ptr, staging_gu_ptr,
                        grad_arr_gu_i32_ptr, grad_cred_gu_ptr,
                        grad_desc_peer_ptr, grad_desc_slot_ptr, grad_home_offsets_ptr, gate_up_elems,
                        HOME_EXPERTS=HOME_EXPERTS, CHUNK=GRAD_CHUNK, BUFFER_DEPTH=GRAD_PULL_BUFFER_DEPTH,
                        LOCAL_RANK=LOCAL_RANK)
            elif sub_vec_id() == 0:
                _mega_grad_owner_pull(
                    pid, num_cores,
                    acc_gate_up_ptr, acc_down_ptr,
                    gate_up_slot_ptr, down_slot_ptr,
                    grad_desc_peer_ptr, grad_desc_slot_ptr, grad_home_offsets_ptr,
                    staging_gu_ptr, staging_dn_ptr,
                    grad_arr_gu_i32_ptr, grad_arr_dn_i32_ptr,
                    grad_cred_gu_ptr, grad_cred_dn_ptr, gtrans_epoch,
                    gate_up_elems, down_elems, wait_dbg_ptr,
                    HOME_EXPERTS=HOME_EXPERTS, GRAD_CHUNK=GRAD_CHUNK,
                    ACC_BLK=ACC_BLK, LOCAL_RANK=LOCAL_RANK,
                    PULL_GU=1, PULL_DN=0, GRAD_UDMA=GRAD_UDMA,
                    WAIT_DEBUG=WAIT_DEBUG,
                    DEFERRED_WAIT=DEFERRED_WAIT,
                    DEFER_SPINS=DEFER_SPINS,
                    seed_gate_up_ptr=grad_fc1_ptr, seed_down_ptr=grad_fc2_ptr)
            if GRAD_UDMA:
                if sub_vec_id() == 1:
                    _mega_grad_udma_push_sweep(
                        pid, num_cores,
                        grad_push_sched_ptr,
                        gate_up_slot_ptr, down_slot_ptr,
                        staging_gu_ptr, staging_dn_ptr,
                        grad_arr_gu_ptr, grad_arr_dn_ptr,
                        grad_cred_gu_ptr, grad_cred_dn_ptr,
                        gate_up_elems, down_elems, gtrans_epoch, wait_dbg_ptr,
                        HOME_EXPERTS=HOME_EXPERTS, GRAD_CHUNK=GRAD_CHUNK,
                        WORLD_SIZE=WORLD_SIZE, LOCAL_RANK=LOCAL_RANK,
                        PUSH_GU=1, PUSH_DN=0, WAIT_DEBUG=WAIT_DEBUG)
        _mixed_backward_barrier(WORLD_SIZE)


@triton.jit(do_not_specialize=[
    "signal_epoch",
    "repref_epoch", "repref_desc_count",         # re-prefetch routing geometry
    "n_rows", "w3_total",                        # P2/P3 routing geometry
    "num_tiles_m4", "M4", "tile_home_bound4",    # P4 tile/split geometry
    "w5_split", "w5_total",                      # P5 wgrad split geometry
    "gtrans_epoch", "grad_consumed_count",           # grad-UDMA transport state
    "gate_up_elems", "down_elems",                    # grad-UDMA payload geometry
    "home_base4",                                # P4 replica home base
])
def kernel_moe_backward_mega_recompute(
    gco_ptr, peer_mem_ptr, signal_mem_ptr,
    send_bucket_starts_ptr, send_counts_re_ptr, send_bucket_dst_starts_ptr,
    H: tl.constexpr, stride_gm, stride_gn, source_route_ptr, source_topk,
    fc2_ptr, grad_swiglu_ptr,
    recv_per_expert_ptr, recv_expert_offs_ptr, recv_counts_re_ptr,
    N1, K1,
    stride_we1, stride_wk1, stride_wn1,
    signal_epoch,
    AB_ptr,                     # fc1_output [M, 2*ffn] contiguous (stride K4)
    scale_ptr,                  # recv_weights_sorted [M]
    dAB_ptr,                    # grad_fc1_output out [M, 2*ffn] (== inp4_ptr)
    dscale_ptr,                 # grad_gate out [M] (== grad_gate_ptr)
    ffn, n_rows,
    situ_beta, situ_linear_beta, clamp_limit,
    orig_in3_ptr, stride_om3, stride_ok3,      # swiglu_out_weighted [M, ffn]
    grad_fc2_ptr, stride_we3, stride_wn3, stride_wk3,
    split_cum_ptr, expert_counts_ptr,          # shared by P3/P5
    N3, K3, num_tn3, num_tk3, w3_total,
    fc1_combined_ptr, stride_we4, stride_wk4, stride_wn4,
    hidden_buf_ptr,
    tile_expert_ptr, tile_row0_ptr, tile_rows_ptr,
    N4, K4, num_tiles_n4, num_tiles_m4,
    stride_im4, stride_ik4,
    write_rank_by_src_ptr, write_off_by_src_ptr,
    M4,
    inv_sort_ptr, grad_hidden_ptr, grad_routing_ptr,
    B4, topk4,
    orig_in5_ptr, stride_om5, stride_ok5,      # recv_hidden_sorted [M, H]
    grad_fc1_ptr, stride_we5, stride_wn5, stride_wk5,
    N5, K5, num_tn5, num_tk5, w5_split, w5_total,
    D_BM: tl.constexpr, D_BN: tl.constexpr, D_BK: tl.constexpr,
    DISPATCH_COPY_ELEMENTS: tl.constexpr,
    PUSH_BLOCK_M: tl.constexpr,
    WORLD_SIZE: tl.constexpr, PHYSICAL_EXPERTS: tl.constexpr,
    MAX_BWD_TILES: tl.constexpr, LOCAL_RANK: tl.constexpr,
    BLOCK_H_PUSH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ACTIVATION: tl.constexpr, HAS_LINEAR_BETA: tl.constexpr,
    FC1_FP8: tl.constexpr, FC1_GROUP_N: tl.constexpr,
    W_BM: tl.constexpr, W_BN: tl.constexpr, W_BK: tl.constexpr,
    W_NS: tl.constexpr,
    C_BM: tl.constexpr, C_BN: tl.constexpr, C_BK: tl.constexpr,
    C_NS: tl.constexpr,
    BLOCK_N_PUSH: tl.constexpr, GATE_PAD_C: tl.constexpr,
    P1_ON: tl.constexpr, P23_ON: tl.constexpr,
    P4_ON: tl.constexpr, P5_ON: tl.constexpr,
    combine_buf_ptr,
    fc1_scale_ptr,
    replica_fc2_ptr, stride_rwe1, stride_rwk1, stride_rwn1,   # P1 replica fc2
    replica_w4_ptr, stride_rwe4, stride_rwk4, stride_rwn4,    # P4a replica gate/up
    tile_home_bound4, home_base4,
    acc_gate_up_ptr, acc_down_ptr,           # GU [home,2F,H] and DN [home,H,F] reduction outputs
    gate_up_slot_ptr, down_slot_ptr,         # symmetric tables with the same linear layouts
    grad_desc_peer_ptr, grad_desc_slot_ptr, grad_home_offsets_ptr,
    grad_consumed_slots_ptr, grad_consumed_count,
    staging_gu_ptr, staging_dn_ptr,          # [task, chunk] UDMA rows
    grad_arr_gu_ptr, grad_arr_dn_ptr,          # arrival words, u64 views (UDMA pusher)
    grad_arr_gu_i32_ptr, grad_arr_dn_i32_ptr,  # arrival words, low-int32 views (UDMA consumer)
    grad_cred_gu_ptr, grad_cred_dn_ptr,        # unused signature placeholders
    grad_push_sched_ptr, gtrans_epoch,
    gate_up_elems, down_elems,
    HOME_EXPERTS: tl.constexpr, ACTIVE_E: tl.constexpr,
    GRAD_REDUCE: tl.constexpr,
    GRAD_UDMA: tl.constexpr,
    GRAD_PULL: tl.constexpr, GRAD_PULL_BUFFER_DEPTH: tl.constexpr,
    GRAD_CHUNK: tl.constexpr, ACC_BLK: tl.constexpr,
    GRAD_ACCUM_BLOCK: tl.constexpr,
    repref_etc_ptr, repref_desc_ids_ptr, repref_desc_count,
    repref_gate_ready_ptr, repref_down_ready_ptr, repref_epoch,
    rref_gu_src_ptr, rref_dn_src_ptr,
    repref_gate_ready_u64_ptr, repref_down_ready_u64_ptr,
    wait_dbg_ptr, rref_rb_ptr,
    x_signal_ptr, x_signal_u64_ptr, x_signal_epoch,
    x_seen_ptr, x_seen_stride,
    REPREFETCH: tl.constexpr,
    REPREFETCH_FUSED: tl.constexpr,
    X_READY_PIPELINE: tl.constexpr,
    WAIT_DEBUG: tl.constexpr,
    DEFERRED_WAIT: tl.constexpr, DEFER_SPINS: tl.constexpr,
    RREF_GU_ELEMS: tl.constexpr, RREF_GU_CHUNK: tl.constexpr, RREF_GU_NCHUNK: tl.constexpr,
    RREF_DN_ELEMS: tl.constexpr, RREF_DN_CHUNK: tl.constexpr, RREF_DN_NCHUNK: tl.constexpr,
    replica_grad_fc1_ptr, replica_grad_fc2_ptr,
    SPLIT_WGRAD: tl.constexpr,
    dispatch_packed_ptr, dispatch_signal_u64_ptr,
    DISPATCH_UDMA: tl.constexpr,
    redis_src_ptr, stride_rm,              # pre-dispatch token copy [B, H]
    send_src_idx_ptr,                      # send slot -> source row (sort//topk)
    redis_buf_ptr,                         # symmetric slab [rows, H] = P5's B
    SAVED_RECOMPUTE: tl.constexpr,
    REDIS_BM: tl.constexpr, REDIS_BN: tl.constexpr,
    w1_home_ptr, w1_he, w1_hk, w1_hn,      # home gate/up table, native strides
    w1_rep_ptr, w1_re, w1_rk, w1_rn,       # replica gate/up table (MoonEP)
    num_tn_fc1r,
    FC1_RECOMPUTE: tl.constexpr,
    redispatch_packed_ptr,
    REDISPATCH_UDMA: tl.constexpr,
    REDUCE_DUALVEC: tl.constexpr,
    DISPATCH_M_SPLIT: tl.constexpr,
    DISPATCH_ROTATE_PARTS: tl.constexpr,
    RETURN_UDMA: tl.constexpr,
    DISPATCH_TILE_SPLIT: tl.constexpr,
    EARLY_DOWN_PULL: tl.constexpr,
    GRAD_WAVE_PULL: tl.constexpr,
    recv_seg_starts_ptr, return_dst_starts_ptr,
    COMPACT_METADATA: tl.constexpr,
    BUILD_TILE_METADATA: tl.constexpr,
):
    'One launch for the whole non-MoonEP MoE backward — see the module'
    pid = tl.program_id(axis=0)
    num_cores = tl.num_programs(axis=0)

    # Build combine-GEMM tile metadata on device.
    if BUILD_TILE_METADATA:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if sub_vec_id() == 0:
                _build_backward_gemm_tiles(
                    pid, num_cores, expert_counts_ptr, recv_expert_offs_ptr,
                    tile_expert_ptr, tile_row0_ptr, tile_rows_ptr, num_tiles_m4,
                    PHYSICAL_EXPERTS, C_BM,
                    triton.next_power_of_2(PHYSICAL_EXPERTS))
                _local_fence()
        al.sync_block_all("all", 15)


    # Pack token-gradient dispatch and hidden-state redispatch routes.
    if DISPATCH_UDMA or REDISPATCH_UDMA:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            worker = pid * 2 + sub_vec_id()
            if DISPATCH_UDMA:
                _pack_backward_routes(
                    worker, num_cores * 2,
                    gco_ptr, stride_gm, stride_gn, source_route_ptr, source_topk,
                    dispatch_packed_ptr, send_bucket_starts_ptr, send_counts_re_ptr,
                    H, WORLD_SIZE, PHYSICAL_EXPERTS, PUSH_BLOCK_M)
            if REDISPATCH_UDMA:
                _pack_backward_routes(
                    worker, num_cores * 2,
                    redis_src_ptr, stride_rm, 1, source_route_ptr, source_topk,
                    redispatch_packed_ptr, send_bucket_starts_ptr, send_counts_re_ptr,
                    H, WORLD_SIZE, PHYSICAL_EXPERTS, REDIS_BM, REDIS_BN)
        _mixed_backward_barrier(WORLD_SIZE)

    # P1: dispatch output gradients and compute FC2 input gradients.
    if P1_ON:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if REPREFETCH_FUSED:
                if (sub_vec_id() == 1) & (repref_desc_count > 0):
                    for peer in range(pid, WORLD_SIZE, num_cores):
                        if peer != LOCAL_RANK:
                            _push_replica_weights_udma_peer(
                                peer, rref_gu_src_ptr, rref_dn_src_ptr,
                                replica_w4_ptr, replica_fc2_ptr,
                                repref_gate_ready_u64_ptr, repref_down_ready_u64_ptr,
                                repref_etc_ptr, repref_epoch,
                                LOCAL_RANK, HOME_EXPERTS,
                                RREF_GU_ELEMS, RREF_GU_CHUNK,
                                RREF_DN_ELEMS, RREF_DN_CHUNK,
                                DOWN_FIRST_ALL_SLOTS=True, PANEL_MASK=3)
            if DISPATCH_UDMA:
                _deliver_backward_packed_tiles(
                    pid, num_cores, dispatch_packed_ptr, peer_mem_ptr,
                    signal_mem_ptr, dispatch_signal_u64_ptr,
                    send_bucket_starts_ptr, send_counts_re_ptr,
                    send_bucket_dst_starts_ptr, signal_epoch,
                    H, WORLD_SIZE, PHYSICAL_EXPERTS, LOCAL_RANK, MAX_BWD_TILES,
                    SIGNAL_TILES=True, DRAIN=False, BLOCK_M=PUSH_BLOCK_M)
            elif sub_vec_id() == 0:
                _dispatch_grad_source_tiles(
                    pid, num_cores,
                    gco_ptr, peer_mem_ptr, signal_mem_ptr,
                    send_bucket_starts_ptr, send_counts_re_ptr,
                    send_bucket_dst_starts_ptr,
                    signal_epoch, H, stride_gm, stride_gn, source_route_ptr, source_topk,
                    LOCAL_RANK, WORLD_SIZE, PHYSICAL_EXPERTS,
                    MAX_BWD_TILES, PUSH_BLOCK_M, BLOCK_H_PUSH,
                    COPY_ELEMENTS=DISPATCH_COPY_ELEMENTS,
                    TILE_SPLIT=DISPATCH_TILE_SPLIT)
            if SAVED_RECOMPUTE and not FC1_RECOMPUTE:
                _recompute_act_rows(
                    pid, num_cores,
                    AB_ptr, K4,
                    scale_ptr,
                    orig_in3_ptr, stride_om3,
                    ffn, n_rows, situ_beta, situ_linear_beta, clamp_limit,
                    BLOCK_SIZE, ACTIVATION, HAS_LINEAR_BETA,
                    fc1_scale_ptr, FC1_FP8, FC1_GROUP_N)
            if SAVED_RECOMPUTE and FC1_RECOMPUTE:
                if REDISPATCH_UDMA:
                    _deliver_backward_packed_tiles(
                        pid, num_cores, redispatch_packed_ptr, redis_buf_ptr,
                        x_signal_ptr if X_READY_PIPELINE else signal_mem_ptr,
                        x_signal_u64_ptr if X_READY_PIPELINE
                        else dispatch_signal_u64_ptr,
                        send_bucket_starts_ptr, send_counts_re_ptr,
                        send_bucket_dst_starts_ptr,
                        x_signal_epoch if X_READY_PIPELINE else signal_epoch,
                        H, WORLD_SIZE, PHYSICAL_EXPERTS, LOCAL_RANK, MAX_BWD_TILES,
                        SIGNAL_TILES=X_READY_PIPELINE,
                        DRAIN=not X_READY_PIPELINE,
                        BLOCK_M=REDIS_BM, BLOCK_N=REDIS_BN)
                elif sub_vec_id() == 0:
                    _redispatch_hidden_direct(
                        pid, num_cores,
                        redis_src_ptr, stride_rm,
                        send_src_idx_ptr, redis_buf_ptr,
                        send_bucket_starts_ptr, send_counts_re_ptr,
                        send_bucket_dst_starts_ptr,
                        0, WORLD_SIZE * PHYSICAL_EXPERTS,
                        H, WORLD_SIZE, PHYSICAL_EXPERTS,
                        REDIS_BM, REDIS_BN)
        with al.scope(core_mode="cube", disable_auto_sync=True):
            _fc2_bwd_gemm_merged_tiles_wait(
                pid, num_cores,
                peer_mem_ptr, signal_mem_ptr, fc2_ptr, grad_swiglu_ptr,
                recv_per_expert_ptr, recv_expert_offs_ptr, recv_counts_re_ptr,
                signal_epoch,
                N1, K1,
                H, 1, stride_we1, stride_wk1, stride_wn1, N1, 1,
                D_BM, D_BN, D_BK, PUSH_BLOCK_M,
                WORLD_SIZE, PHYSICAL_EXPERTS,
                0, HOME_EXPERTS, 0,
                MAX_BWD_TILES, tl.bfloat16,
                signal_mem_ptr, signal_epoch, SIGNAL_ON=False,
                LOCAL_RANK=LOCAL_RANK,
                wait_dbg_ptr=wait_dbg_ptr, WAIT_DEBUG=WAIT_DEBUG,
                DEFERRED_WAIT=DEFERRED_WAIT, DEFER_SPINS=DEFER_SPINS,
                M_SPLIT=DISPATCH_M_SPLIT, ROTATE_M_PARTS=DISPATCH_ROTATE_PARTS)
            if ACTIVE_E > HOME_EXPERTS:
                _fc2_bwd_gemm_merged_tiles_wait(
                    pid, num_cores,
                    peer_mem_ptr, signal_mem_ptr, replica_fc2_ptr,
                    grad_swiglu_ptr,
                    recv_per_expert_ptr, recv_expert_offs_ptr,
                    recv_counts_re_ptr,
                    signal_epoch,
                    N1, K1,
                    H, 1, stride_rwe1, stride_rwk1, stride_rwn1, N1, 1,
                    D_BM, D_BN, D_BK, PUSH_BLOCK_M,
                    WORLD_SIZE, PHYSICAL_EXPERTS,
                    HOME_EXPERTS, ACTIVE_E, HOME_EXPERTS,
                    MAX_BWD_TILES, tl.bfloat16,
                    signal_mem_ptr, signal_epoch, SIGNAL_ON=False,
                    LOCAL_RANK=LOCAL_RANK,
                    replica_weight_ready_ptr=repref_down_ready_ptr,
                    replica_weight_epoch=repref_epoch,
                    WAIT_REPLICA_WEIGHTS=REPREFETCH_FUSED,
                    wait_dbg_ptr=wait_dbg_ptr, WAIT_DEBUG=WAIT_DEBUG,
                    DEFERRED_WAIT=DEFERRED_WAIT, DEFER_SPINS=DEFER_SPINS,
                    M_SPLIT=DISPATCH_M_SPLIT, ROTATE_M_PARTS=DISPATCH_ROTATE_PARTS)
    _mixed_backward_barrier(WORLD_SIZE)

    # Recompute FC1 activations when they were not saved.
    if FC1_RECOMPUTE:
        with al.scope(core_mode="cube", disable_auto_sync=True):
            _mega_combine_gemm(
                pid, num_cores,
                redis_buf_ptr, H, 1,
                w1_home_ptr, w1_he, w1_hk, w1_hn,
                0,
                AB_ptr,
                tile_expert_ptr, tile_row0_ptr, tile_rows_ptr,
                K4, H, num_tn_fc1r, num_tiles_m4,
                0, tile_home_bound4,
                signal_mem_ptr, signal_epoch,
                C_BM, C_BN, C_BK, C_NS,
                SIGNAL_ON=False, LOCAL_RANK=LOCAL_RANK,
                GROUP_M=8,
                x_ready_mem_ptr=x_signal_ptr,
                x_ready_epoch=x_signal_epoch,
                x_seen_ptr=x_seen_ptr, x_seen_stride=x_seen_stride,
                recv_seg_starts_ptr=recv_seg_starts_ptr,
                recv_expert_offs_ptr=recv_expert_offs_ptr,
                WAIT_X=X_READY_PIPELINE, X_WORLD=WORLD_SIZE,
                X_PHYSICAL_EXPERTS=PHYSICAL_EXPERTS, X_MAX_TILES=MAX_BWD_TILES)
            if ACTIVE_E > HOME_EXPERTS:
                _mega_combine_gemm(
                    pid, num_cores,
                    redis_buf_ptr, H, 1,
                    w1_rep_ptr, w1_re, w1_rk, w1_rn,
                    home_base4,
                    AB_ptr,
                    tile_expert_ptr, tile_row0_ptr, tile_rows_ptr,
                    K4, H, num_tn_fc1r, num_tiles_m4,
                    tile_home_bound4, num_tiles_m4,
                    signal_mem_ptr, signal_epoch,
                    C_BM, C_BN, C_BK, C_NS,
                    SIGNAL_ON=False, LOCAL_RANK=LOCAL_RANK,
                    GROUP_M=8,
                    x_ready_mem_ptr=x_signal_ptr,
                    x_ready_epoch=x_signal_epoch,
                    x_seen_ptr=x_seen_ptr, x_seen_stride=x_seen_stride,
                    recv_seg_starts_ptr=recv_seg_starts_ptr,
                    recv_expert_offs_ptr=recv_expert_offs_ptr,
                    WAIT_X=X_READY_PIPELINE, X_WORLD=WORLD_SIZE,
                    X_PHYSICAL_EXPERTS=PHYSICAL_EXPERTS, X_MAX_TILES=MAX_BWD_TILES,
                    replica_weight_ready_ptr=repref_gate_ready_ptr,
                    replica_weight_epoch=repref_epoch,
                    WAIT_REPLICA_WEIGHTS=False)
        _mixed_backward_barrier(WORLD_SIZE)
        with al.scope(core_mode="vector", disable_auto_sync=True):
            _rp = pid * 2 + sub_vec_id()
            _rn = num_cores * 2
            _recompute_act_rows(
                _rp, _rn,
                AB_ptr, K4,
                scale_ptr,
                orig_in3_ptr, stride_om3,
                ffn, n_rows, situ_beta, situ_linear_beta, clamp_limit,
                BLOCK_SIZE, ACTIVATION, HAS_LINEAR_BETA,
                fc1_scale_ptr, FC1_FP8, FC1_GROUP_N)
        _mixed_backward_barrier(WORLD_SIZE)

    # P2/P3: compute activation gradients and FC2 weight gradients.
    if P23_ON:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            _mega_swiglu_bwd(
                (pid + sub_vec_id() * num_cores).to(tl.int32),
                2 * num_cores,
                grad_swiglu_ptr, N1,
                AB_ptr, K4,
                ffn, scale_ptr, dAB_ptr, dscale_ptr, n_rows,
                situ_beta, situ_linear_beta, clamp_limit,
                BLOCK_SIZE, ACTIVATION, HAS_LINEAR_BETA,
                fc1_scale_ptr, FC1_FP8, FC1_GROUP_N)
        with al.scope(core_mode="cube", disable_auto_sync=True):
            _mega_wgrad_sweep(
                pid, num_cores,
                peer_mem_ptr, H, 1,
                orig_in3_ptr, stride_om3, stride_ok3,
                grad_fc2_ptr, stride_we3, stride_wn3, stride_wk3,
                split_cum_ptr, expert_counts_ptr,
                N3, K3, num_tn3, num_tk3, 0, w3_total,
                W_BM, W_BN, W_BK, W_NS,
                replica_grad_w_ptr=replica_grad_fc2_ptr,
                HOME_EXPERTS=HOME_EXPERTS, SPLIT_OUTPUT=SPLIT_WGRAD,
                WAIT_DISP=False,
                wait_dbg_ptr=wait_dbg_ptr, DEFERRED_WAIT=DEFERRED_WAIT,
                DEFER_SPINS=DEFER_SPINS,
                signal_mem_ptr=signal_mem_ptr, signal_epoch_val=signal_epoch,
                recv_counts_re_ptr=recv_counts_re_ptr,
                WORLD_SIZE_C=WORLD_SIZE, PHYSICAL_EXPERTS=PHYSICAL_EXPERTS,
                MAX_BWD_TILES_C=MAX_BWD_TILES, TILE_M_C=64)
    if DISPATCH_UDMA or REPREFETCH_FUSED:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if sub_vec_id() == 1:
                for peer in range(pid, WORLD_SIZE, num_cores):
                    if peer != LOCAL_RANK:
                        _udma_quiet(peer)
    _mixed_backward_barrier(WORLD_SIZE)

    # Redispatch hidden states for FC1 weight gradients.
    if SAVED_RECOMPUTE and not FC1_RECOMPUTE:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if REDISPATCH_UDMA:
                _deliver_backward_packed_tiles(
                    pid, num_cores, redispatch_packed_ptr, redis_buf_ptr,
                    signal_mem_ptr, dispatch_signal_u64_ptr,
                    send_bucket_starts_ptr, send_counts_re_ptr,
                    send_bucket_dst_starts_ptr, signal_epoch,
                    H, WORLD_SIZE, PHYSICAL_EXPERTS, LOCAL_RANK, MAX_BWD_TILES,
                    SIGNAL_TILES=False, DRAIN=True,
                    BLOCK_M=REDIS_BM, BLOCK_N=REDIS_BN)
            elif sub_vec_id() == 0:
                _redispatch_hidden_direct(
                    pid, num_cores,
                    redis_src_ptr, stride_rm,
                    send_src_idx_ptr, redis_buf_ptr,
                    send_bucket_starts_ptr, send_counts_re_ptr,
                    send_bucket_dst_starts_ptr,
                    0, WORLD_SIZE * PHYSICAL_EXPERTS,
                    H, WORLD_SIZE, PHYSICAL_EXPERTS,
                    REDIS_BM, REDIS_BN)
    if EARLY_DOWN_PULL:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if sub_vec_id() == 1:
                reset_grad_pull_ring(
                    pid, grad_arr_dn_i32_ptr, grad_cred_dn_ptr, GRAD_PULL_BUFFER_DEPTH)
    # Seed home down gradients and stage replica down gradients.
    if GRAD_REDUCE:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            _mega_grad_seed_sink(
                pid, num_cores,
                grad_fc1_ptr, grad_fc2_ptr,
                acc_gate_up_ptr, acc_down_ptr,
                gate_up_slot_ptr, down_slot_ptr,
                grad_consumed_slots_ptr, grad_consumed_count,
                HOME_EXPERTS, H, ffn,
                GRAD_ACCUM_BLOCK,
                replica_grad_fc1_ptr=replica_grad_fc1_ptr,
                replica_grad_fc2_ptr=replica_grad_fc2_ptr, SPLIT_WGRAD=SPLIT_WGRAD,
                SINK_GU=0, SINK_DN=1,
                replica_down_ready_ptr=repref_down_ready_ptr,
                reprefetch_epoch=repref_epoch,
                WAIT_REPLICA_DOWN=False,
                WAIT_P3=False, SEED_HOME=not GRAD_UDMA)

    # P4: compute expert input gradients and return them for reduction.
    if P4_ON:
        with al.scope(core_mode="cube", disable_auto_sync=True):
            _mega_combine_gemm(
                pid, num_cores,
                dAB_ptr, stride_im4, stride_ik4,
                fc1_combined_ptr, stride_we4, stride_wk4, stride_wn4,
                0,
                hidden_buf_ptr,
                tile_expert_ptr, tile_row0_ptr, tile_rows_ptr,
                N4, K4, num_tiles_n4, num_tiles_m4,
                0, tile_home_bound4,
                signal_mem_ptr, signal_epoch,
                C_BM, C_BN, C_BK, C_NS,
                SIGNAL_ON=False, LOCAL_RANK=LOCAL_RANK,
                GROUP_M=8,
                OUTPUT_ROW_STRIDE=H + GATE_PAD_C if RETURN_UDMA else 0)
            if ACTIVE_E > HOME_EXPERTS:
                _mega_combine_gemm(
                    pid, num_cores,
                    dAB_ptr, stride_im4, stride_ik4,
                    replica_w4_ptr, stride_rwe4, stride_rwk4, stride_rwn4,
                    home_base4,
                    hidden_buf_ptr,
                    tile_expert_ptr, tile_row0_ptr, tile_rows_ptr,
                    N4, K4, num_tiles_n4, num_tiles_m4,
                    tile_home_bound4, num_tiles_m4,
                    signal_mem_ptr, signal_epoch,
                    C_BM, C_BN, C_BK, C_NS,
                    SIGNAL_ON=False, LOCAL_RANK=LOCAL_RANK,
                    GROUP_M=8,
                    OUTPUT_ROW_STRIDE=H + GATE_PAD_C if RETURN_UDMA else 0,
                    replica_weight_ready_ptr=repref_gate_ready_ptr,
                    replica_weight_epoch=repref_epoch,
                    WAIT_REPLICA_WEIGHTS=False,
                    wait_dbg_ptr=wait_dbg_ptr, WAIT_DEBUG=WAIT_DEBUG)
    if RETURN_UDMA:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            _pack_backward_return_gates(
                pid * 2 + sub_vec_id(), num_cores * 2,
                hidden_buf_ptr, dscale_ptr, M4, H, GATE_PAD_C)
    _mixed_backward_barrier(WORLD_SIZE)

    if P4_ON:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if RETURN_UDMA:
                _copy_backward_return_self(
                    pid * 2 + sub_vec_id(), num_cores * 2,
                    hidden_buf_ptr, combine_buf_ptr, recv_counts_re_ptr,
                    recv_expert_offs_ptr, write_off_by_src_ptr,
                    LOCAL_RANK, WORLD_SIZE, PHYSICAL_EXPERTS, H + GATE_PAD_C,
                    seg_starts_ptr=recv_seg_starts_ptr, COMPACT=COMPACT_METADATA)
                if sub_vec_id() == 1:
                    _put_backward_return_peers(
                        pid, num_cores, hidden_buf_ptr, combine_buf_ptr,
                        recv_counts_re_ptr, recv_expert_offs_ptr, write_off_by_src_ptr,
                        LOCAL_RANK, WORLD_SIZE, PHYSICAL_EXPERTS, H + GATE_PAD_C,
                        seg_starts_ptr=recv_seg_starts_ptr, COMPACT=COMPACT_METADATA)
            else:
                if sub_vec_id() == 0:
                    if COMPACT_METADATA:
                        _mega_push_saved_segments(
                            pid, num_cores, hidden_buf_ptr, dscale_ptr,
                            combine_buf_ptr, recv_expert_offs_ptr,
                            recv_seg_starts_ptr, return_dst_starts_ptr,
                            WORLD_SIZE, PHYSICAL_EXPERTS, H,
                            BLOCK_N_PUSH, GATE_PAD_C)
                    else:
                        _mega_push_rows(
                            pid, num_cores,
                            hidden_buf_ptr,
                            write_rank_by_src_ptr, write_off_by_src_ptr,
                            combine_buf_ptr, dscale_ptr,
                            H, M4,
                            BLOCK_N_PUSH, GATE_PAD_C)

    # Pull and reduce down gradients alongside the first FC1 WGrad wave.
    if EARLY_DOWN_PULL:
        tl.static_assert(GRAD_PULL)
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if sub_vec_id() == 0:
                consume_grad_pull_ring(
                    pid, num_cores, acc_down_ptr, staging_dn_ptr,
                    grad_arr_dn_i32_ptr, grad_cred_dn_ptr,
                    grad_home_offsets_ptr, down_elems,
                    HOME_EXPERTS=HOME_EXPERTS, CHUNK=GRAD_CHUNK, BUFFER_DEPTH=GRAD_PULL_BUFFER_DEPTH,
                    ACC_BLOCK=ACC_BLK, LOCAL_RANK=LOCAL_RANK)
            else:
                produce_grad_pull_ring(
                    pid, num_cores, down_slot_ptr, staging_dn_ptr,
                    grad_arr_dn_i32_ptr, grad_cred_dn_ptr,
                    grad_desc_peer_ptr, grad_desc_slot_ptr, grad_home_offsets_ptr, down_elems,
                    HOME_EXPERTS=HOME_EXPERTS, CHUNK=GRAD_CHUNK, BUFFER_DEPTH=GRAD_PULL_BUFFER_DEPTH,
                    LOCAL_RANK=LOCAL_RANK)

    # P5a: compute the first FC1 weight-gradient wave.
    if P5_ON:
        with al.scope(core_mode="cube", disable_auto_sync=True):
            _mega_wgrad_sweep(
                pid, num_cores,
                dAB_ptr, K4, 1,
                orig_in5_ptr, stride_om5, stride_ok5,
                grad_fc1_ptr, stride_we5, stride_wn5, stride_wk5,
                split_cum_ptr, expert_counts_ptr,
                N5, K5, num_tn5, num_tk5,
                0, w5_split,
                W_BM, W_BN, W_BK, W_NS,
                replica_grad_w_ptr=replica_grad_fc1_ptr,
                HOME_EXPERTS=HOME_EXPERTS, SPLIT_OUTPUT=SPLIT_WGRAD or GRAD_WAVE_PULL,
                WAIT_DISP=0,
                signal_mem_ptr=signal_mem_ptr, signal_epoch_val=signal_epoch,
                recv_counts_re_ptr=recv_counts_re_ptr,
                WORLD_SIZE_C=WORLD_SIZE, PHYSICAL_EXPERTS=PHYSICAL_EXPERTS,
                MAX_BWD_TILES_C=MAX_BWD_TILES, TILE_M_C=64,
                EXPERT_PHASE=1)
    if GRAD_WAVE_PULL:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if sub_vec_id() == 1:
                reset_grad_pull_ring(
                    pid, grad_arr_gu_i32_ptr, grad_cred_gu_ptr, GRAD_PULL_BUFFER_DEPTH)
    _mixed_backward_barrier(WORLD_SIZE)

    # Restore token-order input and routing gradients.
    if P4_ON:
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if REDUCE_DUALVEC:
                _mega_reduce(
                    (pid + sub_vec_id() * num_cores).to(tl.int32),
                    2 * num_cores,
                    inv_sort_ptr, combine_buf_ptr,
                    grad_hidden_ptr, grad_routing_ptr,
                    B4, topk4, H,
                    H, 1,
                    BLOCK_N_PUSH, GATE_PAD_C)
            else:
                _mega_reduce(
                    pid, num_cores,
                    inv_sort_ptr, combine_buf_ptr,
                    grad_hidden_ptr, grad_routing_ptr,
                    B4, topk4, H,
                    H, 1,
                    BLOCK_N_PUSH, GATE_PAD_C)
    # Reduce the first gate/up wave alongside the second FC1 WGrad wave.
    if GRAD_WAVE_PULL:
        tl.static_assert(EARLY_DOWN_PULL)
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if sub_vec_id() == 0:
                consume_grad_pull_ring(
                    pid, num_cores, acc_gate_up_ptr, staging_gu_ptr,
                    grad_arr_gu_i32_ptr, grad_cred_gu_ptr,
                    grad_home_offsets_ptr, gate_up_elems,
                    HOME_EXPERTS=HOME_EXPERTS, CHUNK=GRAD_CHUNK, BUFFER_DEPTH=GRAD_PULL_BUFFER_DEPTH,
                    ACC_BLOCK=ACC_BLK, LOCAL_RANK=LOCAL_RANK, PARTS=2, PART=0)
            else:
                produce_grad_pull_ring(
                    pid, num_cores, gate_up_slot_ptr, staging_gu_ptr,
                    grad_arr_gu_i32_ptr, grad_cred_gu_ptr,
                    grad_desc_peer_ptr, grad_desc_slot_ptr, grad_home_offsets_ptr, gate_up_elems,
                    HOME_EXPERTS=HOME_EXPERTS, CHUNK=GRAD_CHUNK, BUFFER_DEPTH=GRAD_PULL_BUFFER_DEPTH,
                    LOCAL_RANK=LOCAL_RANK, PARTS=2, PART=0)
    # P5b: compute the second FC1 weight-gradient wave.
    if P5_ON:
        with al.scope(core_mode="cube", disable_auto_sync=True):
            _mega_wgrad_sweep(
                pid, num_cores,
                dAB_ptr, K4, 1,
                orig_in5_ptr, stride_om5, stride_ok5,
                grad_fc1_ptr, stride_we5, stride_wn5, stride_wk5,
                split_cum_ptr, expert_counts_ptr,
                N5, K5, num_tn5, num_tk5,
                w5_split, w5_total,
                W_BM, W_BN, W_BK, W_NS,
                replica_grad_w_ptr=replica_grad_fc1_ptr,
                HOME_EXPERTS=HOME_EXPERTS, SPLIT_OUTPUT=SPLIT_WGRAD or GRAD_WAVE_PULL,
                WAIT_DISP=0,
                signal_mem_ptr=signal_mem_ptr, signal_epoch_val=signal_epoch,
                recv_counts_re_ptr=recv_counts_re_ptr,
                WORLD_SIZE_C=WORLD_SIZE, PHYSICAL_EXPERTS=PHYSICAL_EXPERTS,
                MAX_BWD_TILES_C=MAX_BWD_TILES, TILE_M_C=64,
                EXPERT_PHASE=2)

    # P6: finish down and gate/up replica-gradient reductions.
    if GRAD_REDUCE:
        if GRAD_PULL:
            with al.scope(core_mode="vector", disable_auto_sync=True):
                if sub_vec_id() == 1:
                    if GRAD_WAVE_PULL:
                        reset_grad_pull_ring(pid, grad_arr_dn_i32_ptr, grad_cred_dn_ptr, GRAD_PULL_BUFFER_DEPTH)
                    else:
                        reset_grad_pull_ring(pid, grad_arr_gu_i32_ptr, grad_cred_gu_ptr, GRAD_PULL_BUFFER_DEPTH)
                        if not EARLY_DOWN_PULL:
                            reset_grad_pull_ring(pid, grad_arr_dn_i32_ptr, grad_cred_dn_ptr, GRAD_PULL_BUFFER_DEPTH)
        _mixed_backward_barrier(WORLD_SIZE)
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if GRAD_PULL:
                if not EARLY_DOWN_PULL:
                    if sub_vec_id() == 0:
                        consume_grad_pull_ring(
                            pid, num_cores, acc_down_ptr, staging_dn_ptr,
                            grad_arr_dn_i32_ptr, grad_cred_dn_ptr,
                            grad_home_offsets_ptr, down_elems,
                            HOME_EXPERTS=HOME_EXPERTS, CHUNK=GRAD_CHUNK, BUFFER_DEPTH=GRAD_PULL_BUFFER_DEPTH,
                            ACC_BLOCK=ACC_BLK, LOCAL_RANK=LOCAL_RANK)
                    else:
                        produce_grad_pull_ring(
                            pid, num_cores, down_slot_ptr, staging_dn_ptr,
                            grad_arr_dn_i32_ptr, grad_cred_dn_ptr,
                            grad_desc_peer_ptr, grad_desc_slot_ptr, grad_home_offsets_ptr, down_elems,
                            HOME_EXPERTS=HOME_EXPERTS, CHUNK=GRAD_CHUNK, BUFFER_DEPTH=GRAD_PULL_BUFFER_DEPTH,
                            LOCAL_RANK=LOCAL_RANK)
            elif sub_vec_id() == 0:
                _mega_grad_owner_pull(
                    pid, num_cores,
                    acc_gate_up_ptr, acc_down_ptr,
                    gate_up_slot_ptr, down_slot_ptr,
                    grad_desc_peer_ptr, grad_desc_slot_ptr, grad_home_offsets_ptr,
                    staging_gu_ptr, staging_dn_ptr,
                    grad_arr_gu_i32_ptr, grad_arr_dn_i32_ptr,
                    grad_cred_gu_ptr, grad_cred_dn_ptr, gtrans_epoch,
                    gate_up_elems, down_elems, wait_dbg_ptr,
                    HOME_EXPERTS=HOME_EXPERTS, GRAD_CHUNK=GRAD_CHUNK,
                    ACC_BLK=ACC_BLK, LOCAL_RANK=LOCAL_RANK,
                    PULL_GU=0, PULL_DN=1, GRAD_UDMA=GRAD_UDMA,
                    WAIT_DEBUG=WAIT_DEBUG,
                    DEFERRED_WAIT=DEFERRED_WAIT,
                    DEFER_SPINS=DEFER_SPINS,
                    seed_gate_up_ptr=grad_fc1_ptr, seed_down_ptr=grad_fc2_ptr)
            if GRAD_UDMA:
                if sub_vec_id() == 1:
                    _mega_grad_udma_push_sweep(
                        pid, num_cores,
                        grad_push_sched_ptr,
                        gate_up_slot_ptr, down_slot_ptr,
                        staging_gu_ptr, staging_dn_ptr,
                        grad_arr_gu_ptr, grad_arr_dn_ptr,
                        grad_cred_gu_ptr, grad_cred_dn_ptr,
                        gate_up_elems, down_elems, gtrans_epoch, wait_dbg_ptr,
                        HOME_EXPERTS=HOME_EXPERTS, GRAD_CHUNK=GRAD_CHUNK,
                        WORLD_SIZE=WORLD_SIZE, LOCAL_RANK=LOCAL_RANK,
                        PUSH_GU=0, PUSH_DN=1, WAIT_DEBUG=WAIT_DEBUG)
            if not GRAD_WAVE_PULL:
                _mega_grad_seed_sink(
                    pid, num_cores,
                    grad_fc1_ptr, grad_fc2_ptr,
                    acc_gate_up_ptr, acc_down_ptr,
                    gate_up_slot_ptr, down_slot_ptr,
                    grad_consumed_slots_ptr, grad_consumed_count,
                    HOME_EXPERTS, H, ffn,
                    GRAD_ACCUM_BLOCK,
                    replica_grad_fc1_ptr=replica_grad_fc1_ptr,
                    replica_grad_fc2_ptr=replica_grad_fc2_ptr, SPLIT_WGRAD=SPLIT_WGRAD,
                    SINK_GU=1, SINK_DN=0,
                    SEED_HOME=not GRAD_UDMA)
        if not GRAD_WAVE_PULL:
            _mixed_backward_barrier(WORLD_SIZE)
        with al.scope(core_mode="vector", disable_auto_sync=True):
            if GRAD_PULL:
                if GRAD_WAVE_PULL:
                    if sub_vec_id() == 0:
                        consume_grad_pull_ring(
                            pid, num_cores, acc_gate_up_ptr, staging_dn_ptr,
                            grad_arr_dn_i32_ptr, grad_cred_dn_ptr,
                            grad_home_offsets_ptr, gate_up_elems,
                            HOME_EXPERTS=HOME_EXPERTS, CHUNK=GRAD_CHUNK, BUFFER_DEPTH=GRAD_PULL_BUFFER_DEPTH,
                            ACC_BLOCK=ACC_BLK, LOCAL_RANK=LOCAL_RANK, PARTS=2, PART=1)
                    else:
                        produce_grad_pull_ring(
                            pid, num_cores, gate_up_slot_ptr, staging_dn_ptr,
                            grad_arr_dn_i32_ptr, grad_cred_dn_ptr,
                            grad_desc_peer_ptr, grad_desc_slot_ptr, grad_home_offsets_ptr, gate_up_elems,
                            HOME_EXPERTS=HOME_EXPERTS, CHUNK=GRAD_CHUNK, BUFFER_DEPTH=GRAD_PULL_BUFFER_DEPTH,
                            LOCAL_RANK=LOCAL_RANK, PARTS=2, PART=1)
                elif sub_vec_id() == 0:
                    consume_grad_pull_ring(
                        pid, num_cores, acc_gate_up_ptr, staging_gu_ptr,
                        grad_arr_gu_i32_ptr, grad_cred_gu_ptr,
                        grad_home_offsets_ptr, gate_up_elems,
                        HOME_EXPERTS=HOME_EXPERTS, CHUNK=GRAD_CHUNK, BUFFER_DEPTH=GRAD_PULL_BUFFER_DEPTH,
                        ACC_BLOCK=ACC_BLK, LOCAL_RANK=LOCAL_RANK)
                else:
                    produce_grad_pull_ring(
                        pid, num_cores, gate_up_slot_ptr, staging_gu_ptr,
                        grad_arr_gu_i32_ptr, grad_cred_gu_ptr,
                        grad_desc_peer_ptr, grad_desc_slot_ptr, grad_home_offsets_ptr, gate_up_elems,
                        HOME_EXPERTS=HOME_EXPERTS, CHUNK=GRAD_CHUNK, BUFFER_DEPTH=GRAD_PULL_BUFFER_DEPTH,
                        LOCAL_RANK=LOCAL_RANK)
            elif sub_vec_id() == 0:
                _mega_grad_owner_pull(
                    pid, num_cores,
                    acc_gate_up_ptr, acc_down_ptr,
                    gate_up_slot_ptr, down_slot_ptr,
                    grad_desc_peer_ptr, grad_desc_slot_ptr, grad_home_offsets_ptr,
                    staging_gu_ptr, staging_dn_ptr,
                    grad_arr_gu_i32_ptr, grad_arr_dn_i32_ptr,
                    grad_cred_gu_ptr, grad_cred_dn_ptr, gtrans_epoch,
                    gate_up_elems, down_elems, wait_dbg_ptr,
                    HOME_EXPERTS=HOME_EXPERTS, GRAD_CHUNK=GRAD_CHUNK,
                    ACC_BLK=ACC_BLK, LOCAL_RANK=LOCAL_RANK,
                    PULL_GU=1, PULL_DN=0, GRAD_UDMA=GRAD_UDMA,
                    WAIT_DEBUG=WAIT_DEBUG,
                    DEFERRED_WAIT=DEFERRED_WAIT,
                    DEFER_SPINS=DEFER_SPINS,
                    seed_gate_up_ptr=grad_fc1_ptr, seed_down_ptr=grad_fc2_ptr)
            if GRAD_UDMA:
                if sub_vec_id() == 1:
                    _mega_grad_udma_push_sweep(
                        pid, num_cores,
                        grad_push_sched_ptr,
                        gate_up_slot_ptr, down_slot_ptr,
                        staging_gu_ptr, staging_dn_ptr,
                        grad_arr_gu_ptr, grad_arr_dn_ptr,
                        grad_cred_gu_ptr, grad_cred_dn_ptr,
                        gate_up_elems, down_elems, gtrans_epoch, wait_dbg_ptr,
                        HOME_EXPERTS=HOME_EXPERTS, GRAD_CHUNK=GRAD_CHUNK,
                        WORLD_SIZE=WORLD_SIZE, LOCAL_RANK=LOCAL_RANK,
                        PUSH_GU=1, PUSH_DN=0, WAIT_DEBUG=WAIT_DEBUG)
        _mixed_backward_barrier(WORLD_SIZE)



@triton.jit
def _build_backward_gemm_tiles(pid, cores, counts_ptr, expert_offsets_ptr,
                               tile_expert_ptr, tile_row0_ptr, tile_rows_ptr,
                               total_tiles, PHYSICAL_EXPERTS: tl.constexpr, BM: tl.constexpr,
                               E_BLOCK: tl.constexpr):
    experts = tl.arange(0, E_BLOCK)
    safe_experts = tl.minimum(experts, PHYSICAL_EXPERTS - 1)
    counts = tl.load(counts_ptr + safe_experts, mask=experts < PHYSICAL_EXPERTS, other=0)
    tiles = tl.cdiv(counts, BM)
    lanes = tl.arange(0, 64)
    for expert in range(pid, PHYSICAL_EXPERTS, cores):
        first_tile = tl.sum(tl.where(experts < expert, tiles, 0), 0)
        count = tl.load(counts_ptr + expert)
        offset = tl.load(expert_offsets_ptr + expert)
        ntiles = tl.cdiv(count, BM)
        for start in range(0, ntiles, 64):
            chunk = start + lanes
            valid = chunk < ntiles
            tile = tl.minimum(first_tile + chunk, total_tiles - 1)
            tl.store(tile_expert_ptr + tile, expert, mask=valid)
            tl.store(tile_row0_ptr + tile, offset + chunk * BM, mask=valid)
            tl.store(tile_rows_ptr + tile, tl.minimum(BM, count - chunk * BM),
                     mask=valid)
