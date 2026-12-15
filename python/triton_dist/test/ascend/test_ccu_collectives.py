# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""End-to-end multi-rank verification suite for ``triton_dist.ccu`` (zero UB_MEM / aclshmem).

Compatible with ``test/ascend/run.sh`` (2 ranks) and full 4-rank Unified Bus mesh:

    torchrun --standalone --nproc_per_node=4 \
      python/triton_dist/test/ascend/test_ccu_collectives.py
"""

from __future__ import annotations

import argparse
import os
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import triton
import triton.language as tl

from triton_dist.ccu import (
    CcuContext,
    CcuPipelinedMailbox,
    ccu_all_gather_into_tensor,
    ccu_all_to_all_reduce,
    ccu_all_to_all_single,
    ccu_all_to_all_v_gm,
    ccu_publish_ready_value,
    ccu_publish_slice_desc,
    ccu_reduce_scatter_tensor,
    ccu_wakeup_stage,
)
from triton_dist.layers.ascend.ccu_gemm_overlap import (
    ccu_chunked_allgather_matmul,
    ccu_chunked_matmul_reduce_scatter,
    ccu_moe_shared_expert_overlap,
)


@triton.jit(do_not_specialize=["rank", "epoch"])
def _triton_mailbox_producer_kernel(
    in_ptr,
    stage_src_ptr,
    rank,
    epoch,
    ROW_ELEMS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
):
    """Example @triton.jit kernel computing slot payloads into stage_src_ptr."""
    pid = tl.program_id(0)
    if pid < NUM_SLOTS:
        offs = pid * ROW_ELEMS + tl.arange(0, ROW_ELEMS)
        vals = tl.load(in_ptr + offs)
        delta = (rank * 10 + pid + epoch) + tl.zeros((), dtype=tl.int32)
        out_vals = vals + delta.to(vals.dtype)
        tl.store(stage_src_ptr + offs, out_vals)


@triton.jit(do_not_specialize=["rank", "epoch", "stage_src_base_bytes", "stage_dst_base_bytes"])
def _triton_mailbox_trigger_kernel(
    stage_ctrl_ptr,
    rank,
    epoch,
    stage_src_base_bytes,
    stage_dst_base_bytes,
    N_PEERS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    SLOT_BYTES: tl.constexpr,
):
    """Publishes (NUM_SLOTS * N_PEERS) dynamic slice descriptors (including 0B skip on slot 1) & wakes CCU."""
    for slot in tl.static_range(0, NUM_SLOTS):
        ccu_publish_ready_value(stage_ctrl_ptr, slot, epoch)
        for pi in tl.static_range(0, N_PEERS):
            slice_idx = slot * N_PEERS + pi
            nbytes = tl.where((slot == 1) & (pi == 0), 0, SLOT_BYTES)
            src_off = stage_src_base_bytes + slot * SLOT_BYTES
            dst_off = stage_dst_base_bytes + (rank * NUM_SLOTS + slot) * SLOT_BYTES
            ccu_publish_slice_desc(stage_ctrl_ptr, slice_idx, src_off, dst_off, nbytes)
    ccu_wakeup_stage(stage_ctrl_ptr)


def _is_ascend_950(local_rank: int) -> bool:
    soc_env = os.environ.get("ASCEND_SOC_VERSION", "")
    if "950" in soc_env:
        return True
    try:
        dev_name = str(torch.npu.get_device_name(local_rank))
    except Exception:
        dev_name = ""
    return "950" in dev_name


def _init_dist() -> tuple[int, int, torch.device]:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return rank, world_size, torch.device(f"npu:{local_rank}")


def test_uniform_and_split_all_to_all(rank: int, world_size: int, device: torch.device) -> None:
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        inp = torch.arange(world_size * 64 * 256, device=device, dtype=torch.float32).to(dtype)
        inp = (inp * 0.001 + rank).reshape(world_size * 64, 256).contiguous()
        out_ccu = torch.empty_like(inp)
        out_ref = torch.empty_like(inp)

        ccu_all_to_all_single(out_ccu, inp)
        dist.all_to_all_single(out_ref, inp)
        torch.npu.synchronize()
        assert torch.equal(out_ccu, out_ref), f"Uniform AllToAll mismatch for {dtype} on rank {rank}"

    # Skewed host-split AllToAllv with 0-row empty peer
    send_matrix = [[0 if src == dst_r else ((src + 1) * 8 + dst_r * 4)
                    for dst_r in range(world_size)]
                   for src in range(world_size)]
    # Include a genuine 0-byte remote peer path when world_size >= 3
    if world_size >= 3:
        send_matrix[0][2] = 0
        send_matrix[2][0] = 0
    in_splits = send_matrix[rank]
    out_splits = [send_matrix[src][rank] for src in range(world_size)]

    in_var = torch.randn((sum(in_splits), 512), dtype=torch.bfloat16, device=device)
    out_var_ccu = torch.zeros((sum(out_splits), 512), dtype=torch.bfloat16, device=device)
    out_var_ref = torch.zeros_like(out_var_ccu)

    ccu_all_to_all_single(out_var_ccu, in_var, output_split_sizes=out_splits, input_split_sizes=in_splits)
    dist.all_to_all_single(out_var_ref, in_var, output_split_sizes=out_splits, input_split_sizes=in_splits)
    torch.npu.synchronize()
    assert torch.equal(out_var_ccu, out_var_ref), f"Variable-split AllToAll mismatch on rank {rank}"

    # Verify negative / out-of-bounds split validation & clear_caches() Tensor handle invalidation
    for bad_splits in ([-1] + [0] * (world_size - 1), [in_var.shape[0] + 1] + [0] * (world_size - 1)):
        try:
            ccu_all_to_all_single(out_var_ccu, in_var, output_split_sizes=out_splits, input_split_sizes=bad_splits)
            raise AssertionError("Expected ValueError for invalid split sizes")
        except ValueError:
            pass

    ctx = CcuContext.get()
    gen_before = ctx._cache_generation
    ctx.clear_caches()
    assert ctx._cache_generation == gen_before + 1
    out_var_ccu.zero_()
    ccu_all_to_all_single(out_var_ccu, in_var, output_split_sizes=out_splits, input_split_sizes=in_splits)
    torch.npu.synchronize()
    assert torch.equal(out_var_ccu, out_var_ref), f"Post-clear_caches AllToAll mismatch on rank {rank}"


def test_zero_d2h_gm_all_to_all_v(rank: int, world_size: int, device: torch.device) -> None:
    row_elems = 1024
    elem_bytes = 2  # bfloat16
    row_bytes = row_elems * elem_bytes

    # Skewed MoE token counts per (src, dst) including 0-token empty expert routes
    counts = [[0 if (s + d) % 3 == 0 and s != d else (16 * (s + 1) + 8 * d)
               for d in range(world_size)]
              for s in range(world_size)]
    my_send = counts[rank]
    my_recv = [counts[s][rank] for s in range(world_size)]

    inp = (torch.arange(sum(my_send) * row_elems, device=device, dtype=torch.float32) % 97 + rank * 100).to(
        torch.bfloat16).reshape(sum(my_send), row_elems)
    out_ccu = torch.zeros((sum(my_recv), row_elems), dtype=torch.bfloat16, device=device)
    out_ref = torch.zeros_like(out_ccu)

    # Build [3, world_size] int64 GM descriptor on device
    src_offs = []
    acc = 0
    for c in my_send:
        src_offs.append(acc * row_bytes)
        acc += c
    dst_offs = [sum(counts[s][d] for s in range(rank)) * row_bytes for d in range(world_size)]
    nbytes = [0 if d == rank else my_send[d] * row_bytes for d in range(world_size)]

    gm_desc = torch.tensor([src_offs, dst_offs, nbytes], dtype=torch.int64, device=device).contiguous()
    # Local rank->rank copy + CCU zero-D2H remote transfers
    if my_send[rank] > 0:
        s0 = src_offs[rank] // row_bytes
        d0 = dst_offs[rank] // row_bytes
        out_ccu[d0:d0 + my_send[rank]].copy_(inp[s0:s0 + my_send[rank]])
    ccu_all_to_all_v_gm(out_ccu, inp, gm_desc)
    dist.all_to_all_single(out_ref, inp, output_split_sizes=my_recv, input_split_sizes=my_send)
    torch.npu.synchronize()
    assert torch.equal(out_ccu, out_ref), f"Zero-D2H GM AllToAllv mismatch on rank {rank}"


def test_all_gather_and_hardware_write_reduce(rank: int, world_size: int, device: torch.device) -> None:
    # 1. AllGather
    shard = torch.randn((128, 512), dtype=torch.bfloat16, device=device)
    ag_ccu = torch.empty((world_size * 128, 512), dtype=torch.bfloat16, device=device)
    ag_ref = torch.empty_like(ag_ccu)
    ccu_all_gather_into_tensor(ag_ccu, shard)
    dist.all_gather_into_tensor(ag_ref, shard)
    torch.npu.synchronize()
    assert torch.equal(ag_ccu, ag_ref), f"AllGather mismatch on rank {rank}"

    # 2. Hardware WriteReduce ReduceScatter (Exact integer values in BF16 & FP32 -> MaxErr == 0.0!)
    for dtype in (torch.bfloat16, torch.float32):
        rs_in = torch.full((world_size * 128, 512), float(rank + 1), dtype=dtype, device=device)
        rs_ccu = torch.empty((128, 512), dtype=dtype, device=device)
        ccu_reduce_scatter_tensor(rs_ccu, rs_in)
        torch.npu.synchronize()
        expected_val = float(world_size * (world_size + 1) // 2)
        max_err = float((rs_ccu.float() - expected_val).abs().max().item())
        assert max_err == 0.0, f"WriteReduce ReduceScatter {dtype} max_err={max_err} != 0.0"

    # 3. Hardware WriteReduce MoE AllToAllReduce on random BF16 & FP32 tensors
    for dtype, tol in ((torch.bfloat16, 2e-2), (torch.float32, 1e-5)):
        torch.manual_seed(1234 + rank)
        peer_contribs = torch.randn((world_size, 64, 512), dtype=dtype, device=device) * 0.25
        out_ccu = torch.empty((64, 512), dtype=dtype, device=device)
        ccu_all_to_all_reduce(out_ccu, peer_contribs)

        # Reference via all_to_all + sum
        recv_all = torch.empty_like(peer_contribs)
        dist.all_to_all_single(recv_all, peer_contribs)
        out_ref = recv_all.float().sum(dim=0).to(dtype)
        torch.npu.synchronize()
        assert torch.allclose(out_ccu, out_ref, rtol=tol, atol=tol), (
            f"AllToAllReduce {dtype} mismatch: max_diff={(out_ccu.float() - out_ref.float()).abs().max().item()}")


def test_triton_coherent_l2_mailbox(rank: int, world_size: int, device: torch.device) -> None:
    ctx = CcuContext.get()
    num_slots = min(4, 15 // ctx.n_peers)
    num_stages = 4
    row_elems = 1024  # 2 KB BF16 per slot
    slot_bytes = row_elems * 2

    src_staged = torch.zeros((num_stages, num_slots, row_elems), dtype=torch.bfloat16, device=device)
    dst_staged = torch.zeros((num_stages, world_size * num_slots, row_elems), dtype=torch.bfloat16, device=device)
    base_in = torch.ones((num_slots, row_elems), dtype=torch.bfloat16, device=device)

    mailbox = CcuPipelinedMailbox(ctx, src_staged, dst_staged, num_local_slots=num_slots, num_stages=num_stages,
                                  sync_on_complete=True)

    # Warmup JIT compile BEFORE prelaunching CCU so CCU spin timer doesn't wait on Triton compile!
    _triton_mailbox_producer_kernel[(num_slots, )](
        base_in,
        src_staged[0],
        rank,
        0,
        ROW_ELEMS=row_elems,
        NUM_SLOTS=num_slots,
    )
    torch.npu.synchronize()
    dummy_ctrl = torch.zeros_like(mailbox.stage_ctrl(0))
    _triton_mailbox_trigger_kernel[(1, )](
        dummy_ctrl,
        rank,
        1,
        0,
        0,
        N_PEERS=ctx.n_peers,
        NUM_SLOTS=num_slots,
        SLOT_BYTES=slot_bytes,
    )
    torch.npu.synchronize()
    dist.barrier()

    # Run 12 back-to-back ring-buffered iterations (3 full wraps around 4 stages!)
    for it in range(12):
        stage = it % num_stages
        epoch = it + 1
        dst_staged[stage].zero_()
        torch.npu.synchronize()
        dist.barrier()

        work = mailbox.prelaunch(stage)
        stage_src_bytes = stage * num_slots * slot_bytes
        stage_dst_bytes = stage * world_size * num_slots * slot_bytes

        _triton_mailbox_producer_kernel[(num_slots, )](
            base_in,
            src_staged[stage],
            rank,
            epoch,
            ROW_ELEMS=row_elems,
            NUM_SLOTS=num_slots,
        )
        _triton_mailbox_trigger_kernel[(1, )](
            mailbox.stage_ctrl(stage),
            rank,
            epoch,
            stage_src_bytes,
            stage_dst_bytes,
            N_PEERS=ctx.n_peers,
            NUM_SLOTS=num_slots,
            SLOT_BYTES=slot_bytes,
        )
        work.wait()
        torch.npu.synchronize()

        rdy = mailbox.stage_ready(stage).cpu()
        ctrl_words = mailbox.stage_ctrl(stage).cpu()
        for slice_idx in range(num_slots * ctx.n_peers):
            assert int(ctrl_words[8 + slice_idx * 4 + 2].item()) == 0, (
                f"Iter {it}: slice {slice_idx} nbytes was not cleared in GM after CCU consumption")
        got = dst_staged[stage].float().cpu()
        for peer in ctx.ordered_peers:
            for slot in range(num_slots):
                assert int(rdy[peer, slot, 0].item()) == epoch, (
                    f"Iter {it}: ready[{peer}, {slot}] = {rdy[peer, slot, 0].item()} != {epoch}")
                peer_first_target = (peer + 1) % world_size
                skipped = (slot == 1) and (rank == peer_first_target)
                expected_val = 0.0 if skipped else float(1 + peer * 10 + slot + epoch)
                max_diff = float((got[peer * num_slots + slot] - expected_val).abs().max().item())
                assert max_diff == 0.0, (
                    f"Iter {it} rank {rank} from peer {peer} slot {slot}: max_diff={max_diff} (expected {expected_val})"
                )


def test_overlapped_gemm_layers(rank: int, world_size: int, device: torch.device) -> None:
    torch.manual_seed(42 + rank)
    x_local = torch.randn((256, 512), dtype=torch.bfloat16, device=device) * 0.1
    torch.manual_seed(99)
    w_ag = torch.randn((512, 512), dtype=torch.bfloat16, device=device) * 0.1

    out_ag_mm = ccu_chunked_allgather_matmul(x_local, w_ag)
    x_full = torch.empty((world_size * 256, 512), dtype=torch.bfloat16, device=device)
    dist.all_gather_into_tensor(x_full, x_local)
    ref_ag_mm = torch.matmul(x_full, w_ag)
    torch.npu.synchronize()
    assert torch.allclose(out_ag_mm, ref_ag_mm, rtol=1e-2, atol=1e-2), "ccu_chunked_allgather_matmul mismatch"

    x_rs = torch.randn((world_size * 256, 512), dtype=torch.bfloat16, device=device) * 0.1
    out_mm_rs = ccu_chunked_matmul_reduce_scatter(x_rs, w_ag, num_chunks=2)
    mm_full = torch.matmul(x_rs, w_ag)
    ref_mm_rs = torch.empty((256, 512), dtype=torch.bfloat16, device=device)
    dist.reduce_scatter_tensor(ref_mm_rs, mm_full)
    torch.npu.synchronize()
    assert torch.allclose(out_mm_rs, ref_mm_rs, rtol=2e-2, atol=2e-2), "ccu_chunked_matmul_reduce_scatter mismatch"

    routed_send = torch.randn((world_size * 64, 512), dtype=torch.bfloat16, device=device)
    routed_recv = torch.empty_like(routed_send)
    shared_out, _ = ccu_moe_shared_expert_overlap(lambda: torch.matmul(x_local, w_ag), routed_send, routed_recv)
    ref_recv = torch.empty_like(routed_send)
    dist.all_to_all_single(ref_recv, routed_send)
    torch.npu.synchronize()
    assert torch.equal(routed_recv, ref_recv), "ccu_moe_shared_expert_overlap AllToAll mismatch"
    assert torch.allclose(shared_out, torch.matmul(x_local, w_ag), rtol=1e-2, atol=1e-2)

    combine_out = torch.empty((64, 512), dtype=torch.bfloat16, device=device)
    shared_out_c, _ = ccu_moe_shared_expert_overlap(
        lambda: torch.matmul(x_local, w_ag),
        routed_send,
        combine_out,
        combine_reduce=True,
    )
    ref_rs = torch.empty((64, 512), dtype=torch.float32, device=device)
    dist.reduce_scatter_tensor(ref_rs, routed_send.float())
    torch.npu.synchronize()
    assert torch.allclose(combine_out.float(), ref_rs, rtol=2e-2,
                          atol=2e-2), ("ccu_moe_shared_expert_overlap combine_reduce mismatch")
    assert torch.allclose(shared_out_c, shared_out, rtol=1e-2, atol=1e-2)


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--mode", default="both")
    parser.add_argument("--case", default="full")
    parser.parse_known_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    if not _is_ascend_950(local_rank):
        if local_rank == 0:
            print("[SKIP] test_ccu_collectives requires Ascend 950 IO-Die CCU; skipping on non-950 device.", flush=True)
        return

    rank, world_size, device = _init_dist()
    try:
        test_uniform_and_split_all_to_all(rank, world_size, device)
        if rank == 0:
            print(f"[PASS 1/5] ccu_all_to_all_single (uniform & skewed splits, world={world_size})", flush=True)

        test_zero_d2h_gm_all_to_all_v(rank, world_size, device)
        if rank == 0:
            print("[PASS 2/5] ccu_all_to_all_v_gm (zero-D2H NPU GM descriptor + 0B skip)", flush=True)

        test_all_gather_and_hardware_write_reduce(rank, world_size, device)
        if rank == 0:
            print("[PASS 3/5] ccu_all_gather + hardware BF16/FP32 WriteReduce (RS & AllToAllReduce)", flush=True)

        test_triton_coherent_l2_mailbox(rank, world_size, device)
        if rank == 0:
            print("[PASS 4/5] @triton.jit <-> CCU Coherent-L2 Pipelined Mailbox (12 ring stages)", flush=True)

        test_overlapped_gemm_layers(rank, world_size, device)
        if rank == 0:
            print("[PASS 5/5] Overlapped GEMM+CCU layers (AG+MM, MM+RS, SharedExpert+MoE)", flush=True)
            print("ALL_TRITON_DIST_CCU_TESTS_PASSED", flush=True)
    finally:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
