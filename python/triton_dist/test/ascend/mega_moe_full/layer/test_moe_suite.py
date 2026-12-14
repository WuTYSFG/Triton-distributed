# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Distributed single-kernel forward and fused-backward functional suites.

Every pytest node represents one concrete ``CaseSpec``.  Shape and token
selection happen at collection time; workers never inspect shape-selection
environment variables.
"""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist

from triton_dist.test.ascend.mega_moe_full.config import CaseSpec, select_cases
from triton_dist.function.ascend.mega_moe import (
    FusedMoEForward,
    MoEForwardConfig,
    moe_backward_triton,
    pack_gate_up_weights,
)
from triton_dist.test.ascend.mega_moe_full.reference.torch_forward import moe_forward
from triton_dist.function.ascend.mega_moe.runtime.device import device_str, resolve_local_device
import triton_dist.kernels.ascend.mega_moe.fused_forward as fused_forward_module
from triton_dist.test.ascend.mega_moe_full.reference.moonep_planning import plan_moonep_b0_b3
from triton_dist.test.ascend.mega_moe_full.reference import baselines as baseline_module
from triton_dist.test.ascend.mega_moe_full import _moe_dist_testkit as kit
from triton_dist.test.ascend.mega_moe_full.reference.baselines import (
    _compare_full_output,
    backward_torch_baseline,
    build_backward_saved,
    compare_backward_gradients,
    make_down_weights,
    make_gate_up_weights,
    make_routing_weights,
    prepare_inputs,
    run_full_one,
    torch_moe_fwd_golden,
)
from triton_dist.test.ascend.mega_moe_full._numeric import (
    GRAD_ATOL,
    GRAD_RTOL,
    OUTPUT_ATOL,
    OUTPUT_RTOL,
    assert_close,
    cmp_grad,
    diagnose,
)

# Stage H3 (master plan §3.2.3) adds the merged native-saved autograd Function
# and exports it from ``triton_dist.function.ascend.mega_moe.ops``.  Collection must stay working on a tree
# without it, so the import degrades to ``None`` and the case skips.
try:
    from triton_dist.function.ascend.mega_moe.ops import MegaMoEFunction  # noqa: E402
except ImportError:
    try:
        from triton_dist.function.ascend.mega_moe.ops.function import MegaMoEFunction  # noqa: E402
    except ImportError:
        MegaMoEFunction = None


NATIVE_SAVED_H2_RTOL = 2e-2
NATIVE_SAVED_H2_ATOL = 2e-2












def test_pack_gate_up_weights_returns_contiguous_kn_layout():
    gate = torch.arange(24, dtype=torch.bfloat16).reshape(2, 3, 4)
    up = gate + 100
    packed = pack_gate_up_weights(gate, up)

    assert packed.shape == (2, 4, 6)
    assert packed.is_contiguous()
    torch.testing.assert_close(packed[:, :, :3], gate.transpose(1, 2))
    torch.testing.assert_close(packed[:, :, 3:], up.transpose(1, 2))








def run_single_kernel_forward_case(
    rank: int, world_size: int, fc1_block_m: int = 256, tokens: int = 64,
    num_experts: int = 8, save_fc1_dtype: str = "bf16",
) -> None:
    """Exercise the one-launch home-expert path against the Torch oracle.

    ``save_fc1_dtype`` selects the saved-FC1 format asserted in the
    return_saved sub-case (the "bf16" raw default, "fp8" E4M3 + scales, or
    the "fp16" plain-copy A/B branch); the fp8 opt-in is additionally
    exercised with a halved M tile through its own operator below. Saved-FC1
    checks explicitly disable backward recompute."""
    if kit.ash is None or kit.torch_npu is None:
        raise RuntimeError("single-kernel forward requires NPU and ACLSHMEM")

    hidden, ffn, topk = 256, 512, 2
    device = device_str(resolve_local_device(rank))
    dtype = torch.bfloat16
    ep_group = dist.group.WORLD
    all_passed = True

    with kit.aclshmem_session(
        rank,
        world_size,
        kit.get_ash_size_bytes(default_gb=1),
        enable_udma=True,
    ):
        os.environ["MEGAMOE_BWD_FC1_RECOMPUTE"] = "0"
        op = FusedMoEForward(
            ep_group,
            max_tokens_per_rank=tokens,
            hidden_size=hidden,
            top_k=topk,
            num_experts=num_experts,
            config=MoEForwardConfig(
                receive_capacity_factor=float(world_size),
                save_fc1_dtype=save_fc1_dtype,
                fc1_gemm_block_size_m=fc1_block_m,
                fc2_combine_block_size_m=fc1_block_m,
            ),
        )
        try:
            w_gate, w_up = make_gate_up_weights(
                num_experts,
                hidden,
                ffn,
                world_size,
                rank,
                dtype,
                device,
            )
            packed_w1 = pack_gate_up_weights(w_gate, w_up)
            w2 = make_down_weights(
                num_experts,
                hidden,
                ffn,
                world_size,
                rank,
                dtype,
                device,
            )
            hs, expert_indices = prepare_inputs(
                tokens,
                hidden,
                num_experts,
                topk,
                dtype,
                device,
                seed=9100 + rank,
                drop_frac=0.25,
            )
            expert_indices[0, 0] = -1
            routing_weights = make_routing_weights(
                tokens,
                topk,
                device,
                seed=9200 + rank,
            )
            dist.barrier(group=ep_group)

            for iteration in range(2):
                all_passed &= run_full_one(
                    op,
                    hs,
                    expert_indices,
                    routing_weights,
                    w_gate,
                    w_up,
                    packed_w1,
                    w2,
                    num_experts,
                    f"single-kernel-forward-w{world_size}-iter{iteration}",
                    rank,
                    device,
                )

            all_to_rank_zero = torch.zeros_like(expert_indices)
            all_passed &= run_full_one(
                op,
                hs,
                all_to_rank_zero,
                routing_weights,
                w_gate,
                w_up,
                packed_w1,
                w2,
                num_experts,
                f"single-kernel-forward-w{world_size}-zero-receive",
                rank,
                device,
            )

            all_dropped = torch.full_like(expert_indices, num_experts)
            all_passed &= run_full_one(
                op,
                hs,
                all_dropped,
                routing_weights,
                w_gate,
                w_up,
                packed_w1,
                w2,
                num_experts,
                f"single-kernel-forward-w{world_size}-all-dropped",
                rank,
                device,
            )
            dropped_inverse_ok = bool(
                (op._route_to_send[:all_dropped.numel()] == -1).all().item())
            all_passed &= dropped_inverse_ok
            if not dropped_inverse_ok:
                print(f"[rank {rank}] single-kernel all-dropped retained stale "
                      "route_to_send entries", flush=True)

            # return_saved=True drives the same single launch and returns the
            # redesigned backward contract: the raw FC1 GEMM result plus the
            # dispatch in pre-dispatch form (input references + receive
            # layout tables, no materialized receive clone).  The replay
            # oracle cannot replay dropped routes, so this sub-case uses its
            # own dropless inputs.
            saved_hs, saved_experts = prepare_inputs(
                tokens,
                hidden,
                num_experts,
                topk,
                dtype,
                device,
                seed=7300 + rank,
            )
            saved_weights = make_routing_weights(
                tokens, topk, device, seed=7400 + rank,
            )
            dist.barrier(group=ep_group)
            with torch.no_grad():
                saved_output, saved = op.forward(
                    saved_hs,
                    saved_experts,
                    packed_w1,
                    w2,
                    saved_weights,
                    return_saved=True,
                )
            saved_golden = torch_moe_fwd_golden(
                saved_hs,
                saved_weights,
                saved_experts,
                w_gate,
                w_up,
                w2,
                num_experts,
                ep_group,
            )
            all_passed &= _compare_full_output(
                saved_output,
                saved_golden,
                f"single-kernel-forward-w{world_size}-saved-output",
                rank,
                device,
                ep_group,
            )
            with torch.no_grad():
                _, replay_saved = moe_forward(
                    saved_hs,
                    saved_weights,
                    saved_experts,
                    w_gate,
                    w_up,
                    w2,
                    ep_group,
                    topk,
                    return_saved=True,
                )
            saved_keys = {
                "fc1_output",
                # megaknl_zjg's mega backward recompute consumes the per-row
                # routing weight (ops/backward.py scale_ptr contract), so the
                # single-kernel saved dict carries one key past origin/main.
                "recv_weights_sorted",
                "hidden_states",
                "selected_experts",
                "routing_weights",
                "recv_expert_offsets",
                "recv_counts_by_source_expert",
                "send_token_indices",
                "send_route_indices",
                "route_to_send_indices",
                "total_send",
                "total_recv",
                "M",
                "_routing_generation",
                "_owner_token",
            }
            if save_fc1_dtype == "fp8":
                saved_keys |= {"fc1_output_scale", "fc1_scale_group_size"}
            experts_per_rank = num_experts // world_size
            group_n = op.config.fc1_gemm_block_size_n // 2
            num_groups = (2 * ffn) // group_n
            send_tables_ok = (
                saved["send_token_indices"].shape
                == saved["send_route_indices"].shape
                and int(saved["send_token_indices"].numel())
                == int(saved["total_send"])
                and int(saved["total_send"])
                == int(replay_saved["total_send"])
                and bool(
                    (saved["send_token_indices"] >= 0).all()
                    and (saved["send_token_indices"] < tokens).all()
                )
            )
            flat_experts = saved_experts.reshape(-1).cpu().tolist()
            expected_routes = sorted(
                (route for route, expert in enumerate(flat_experts)
                 if 0 <= expert < num_experts),
                key=flat_experts.__getitem__,
            )
            send_tables_ok &= (
                saved["send_route_indices"].cpu().tolist() == expected_routes
                and saved["send_token_indices"].cpu().tolist()
                == [route // topk for route in expected_routes]
            )
            expected_inverse = [-1] * len(flat_experts)
            for send_row, route in enumerate(expected_routes):
                expected_inverse[route] = send_row
            send_tables_ok &= (
                saved["route_to_send_indices"].cpu().tolist()
                == expected_inverse
                and saved["inv_sort"].cpu().tolist() == expected_inverse
            )
            wave_table = op._single_wave_expert_offsets.cpu().tolist()
            task_offsets = op._single_wave_task_offsets.cpu().tolist()
            task_table = op._single_wave_tasks.cpu().tolist()
            max_waves = op._single_pipeline_max_groups
            windows = op.config.single_kernel_group_windows
            tasks_ok = True
            for destination in range(world_size):
                for wave in range(max_waves):
                    expected_tasks = []
                    for expert in range(experts_per_rank):
                        first_block, row_base = wave_table[destination][expert]
                        rows = wave_table[destination][expert + 1][1] - row_base
                        begin = min(rows, max(wave * windows - first_block, 0) * fc1_block_m)
                        end = min(rows, max((wave + 1) * windows - first_block, 0) * fc1_block_m)
                        if begin < end:
                            expected_tasks.append([expert, row_base, begin, end, first_block])
                    start, end = task_offsets[destination][wave:wave + 2]
                    tasks_ok &= task_table[destination][start:end] == expected_tasks
            checkers = min(2 * op.num_aicore_programs, world_size)
            checked_base = max_waves * (2 * op.num_aicore_programs + world_size)
            checked_epochs = op._single_pipeline_signal_storage[
                checked_base * 16:(checked_base + checkers) * 16:16
            ].cpu().tolist()
            tasks_ok &= checked_epochs == [op._tile_signal_epoch - 1] * checkers
            send_tables_ok &= tasks_ok
            recv_layout_ok = (
                tuple(saved["recv_counts_by_source_expert"].shape)
                == (world_size, experts_per_rank)
                and int(saved["recv_counts_by_source_expert"].sum().item())
                == int(saved["total_recv"])
                and int(saved["recv_expert_offsets"].numel())
                == experts_per_rank + 1
                and int(saved["recv_expert_offsets"][-1].item())
                == int(saved["total_recv"])
            )
            # Backward enrichment adds metadata and workspace handles beyond
            # the native fields whose values are checked here.
            saved_ok = (
                saved_keys <= set(saved)
                and saved.get("_owner_token") == id(op._routing_owner_token)
                and saved.get("_routing_generation")
                == op._routing_generation
                # Pre-dispatch references are zero-copy views of the inputs.
                and saved["hidden_states"] is saved_hs
                and saved["selected_experts"] is saved_experts
                and saved["routing_weights"] is saved_weights
                and int(saved["total_recv"]) == int(replay_saved["total_recv"])
                and int(saved["M"]) == int(saved["total_recv"])
                and send_tables_ok
                and recv_layout_ok
                and tuple(saved["fc1_output"].shape)
                == tuple(replay_saved["fc1_output"].shape)
            )
            if save_fc1_dtype == "fp8":
                saved_ok &= (
                    # FP8 E4M3 payload + per-row/per-group FP32 scales.
                    saved["fc1_output"].dtype == torch.float8_e4m3fn
                    and saved["fc1_output_scale"].dtype == torch.float32
                    and int(saved["fc1_scale_group_size"]) == group_n
                    and tuple(saved["fc1_output_scale"].shape)
                    == (int(saved["total_recv"]), num_groups)
                )
            elif save_fc1_dtype == "fp16":
                # Plain FP16 copy of the raw gate/up values.
                saved_ok &= saved["fc1_output"].dtype == torch.float16
            else:
                # Default format: raw BF16 gate/up tiles, no scale keys.
                saved_ok &= saved["fc1_output"].dtype == torch.bfloat16
            if saved_ok:
                try:
                    ref = replay_saved["fc1_output"].float()
                    if save_fc1_dtype == "fp8":
                        # Grouped error bound for the E4M3 quantized save:
                        # dequantize with the saved scales and compare
                        # against the replay oracle per column group.  E4M3
                        # round-to-nearest is bounded by 1/16 of the value
                        # (a truncating backend doubles that to 1/8), and
                        # the two GEMM implementations themselves differ by
                        # ~2e-2, so a 0.15 x group-amax bound covers both
                        # with margin.
                        deq = (
                            saved["fc1_output"].float()
                            .view(int(saved["total_recv"]), num_groups,
                                  group_n)
                            * saved["fc1_output_scale"][:, :, None]
                        ).view(ref.shape)
                        group_amax = (
                            ref.view(ref.shape[0], num_groups, group_n)
                            .abs()
                            .amax(dim=-1)
                        )
                        err = (deq - ref).abs().view(
                            ref.shape[0], num_groups, group_n
                        )
                        if not bool((err <= 0.15 * group_amax + 1e-3).all()):
                            raise AssertionError(
                                "dequantized fc1 exceeds the grouped error "
                                f"bound (max {float(err.max().item()):.4f})"
                            )
                        # The scale must be the group amax / 448 (E4M3 max);
                        # near-zero groups keep the kernel's 1/448 sentinel,
                        # and the relative GEMM difference between the two
                        # sides inflates small amaxes, so the bound stays
                        # loose — its job is catching a misaligned scale
                        # table, which would explode the error bound above,
                        # not re-measuring fp8.
                        expected_scale = torch.where(
                            group_amax > 1e-3, group_amax,
                            torch.ones_like(group_amax),
                        ) / 448.0
                        assert_close(
                            saved["fc1_output_scale"],
                            expected_scale,
                            rtol=1e-1,
                            atol=1e-3,
                        )
                    elif save_fc1_dtype == "fp16":
                        # The FP16 copy keeps the raw GEMM values: only the
                        # two implementations' ~2e-2 difference plus fp16
                        # rounding show up.
                        err = (saved["fc1_output"].float() - ref).abs()
                        if not bool(
                            (err <= 0.15 * ref.abs() + 1e-3).all()
                        ):
                            raise AssertionError(
                                "fp16 fc1 exceeds the grouped error bound "
                                f"(max {float(err.max().item()):.4f})"
                            )
                    else:
                        # Default BF16: the raw values — only the two GEMM
                        # implementations' ~2e-2 difference shows up.
                        assert_close(
                            saved["fc1_output"].float(), ref,
                            rtol=NATIVE_SAVED_H2_RTOL,
                            atol=NATIVE_SAVED_H2_ATOL,
                        )
                except AssertionError:
                    saved_ok = False
            if not saved_ok:
                print(
                    f"[rank {rank}] single-kernel-forward-w{world_size}: "
                    "saved contract (fc1 + pre-dispatch tables) mismatched "
                    "the replay oracle",
                    flush=True,
                )
            all_passed &= saved_ok

            # save_fc1_dtype="fp8" opt-in (!59 contract): FP8 E4M3 payload
            # plus per-row/per-group FP32 scales.  The in-kernel quantize leg
            # raises the fused launch's Unified Buffer demand, so this op
            # halves the M tile to stay under budget at this suite shape.
            fp8_op = FusedMoEForward(
                ep_group,
                max_tokens_per_rank=tokens,
                hidden_size=hidden,
                top_k=topk,
                num_experts=num_experts,
                config=MoEForwardConfig(
                    receive_capacity_factor=float(world_size),
                    fc1_gemm_block_size_m=min(fc1_block_m, 128),
                    fc2_combine_block_size_m=min(fc1_block_m, 128),
                    save_fc1_dtype="fp8",
                ),
            )
            try:
                dist.barrier(group=ep_group)
                with torch.no_grad():
                    _, fp8_saved = fp8_op.forward(
                        saved_hs,
                        saved_experts,
                        packed_w1,
                        w2,
                        saved_weights,
                        return_saved=True,
                    )
                fp8_keys = saved_keys | {
                    "fc1_output_scale",
                    "fc1_scale_group_size",
                }
                fp8_group_n = fp8_op.config.fc1_gemm_block_size_n // 2
                fp8_num_groups = (2 * ffn) // fp8_group_n
                fp8_ok = (
                    fp8_keys <= set(fp8_saved)
                    and fp8_saved["fc1_output"].dtype == torch.float8_e4m3fn
                    and fp8_saved["fc1_output_scale"].dtype == torch.float32
                    and int(fp8_saved["fc1_scale_group_size"]) == fp8_group_n
                    and tuple(fp8_saved["fc1_output_scale"].shape)
                    == (int(fp8_saved["total_recv"]), fp8_num_groups)
                    and int(fp8_saved["total_recv"])
                    == int(replay_saved["total_recv"])
                )
                if fp8_ok:
                    try:
                        # Grouped error bound for the E4M3 quantized save:
                        # dequantize with the saved scales and compare against
                        # the replay oracle per column group.  E4M3 round-to-
                        # nearest is bounded by 1/16 of the value (a
                        # truncating backend doubles that to 1/8), and the two
                        # GEMM implementations themselves differ by ~2e-2, so
                        # a 0.15 x group-amax bound covers both with margin.
                        ref = replay_saved["fc1_output"].float()
                        deq = (
                            fp8_saved["fc1_output"].float()
                            .view(
                                int(fp8_saved["total_recv"]),
                                fp8_num_groups,
                                fp8_group_n,
                            )
                            * fp8_saved["fc1_output_scale"][:, :, None]
                        ).view(ref.shape)
                        group_amax = (
                            ref.view(ref.shape[0], fp8_num_groups, fp8_group_n)
                            .abs()
                            .amax(dim=-1, keepdim=True)
                        )
                        err = (deq - ref).abs().view(
                            ref.shape[0], fp8_num_groups, fp8_group_n
                        )
                        if not bool((err <= 0.15 * group_amax + 1e-3).all()):
                            raise AssertionError(
                                "dequantized fc1 exceeds the grouped error "
                                "bound "
                                f"(max {float(err.max().item()):.4f})"
                            )
                        # The scale must be the group amax / 448 (E4M3 max);
                        # near-zero groups keep the kernel's 1/448 sentinel,
                        # and the relative GEMM difference between the two
                        # sides inflates small amaxes, so the bound stays
                        # loose — its job is catching a misaligned scale
                        # table, which would explode the error bound above,
                        # not re-measuring fp8.
                        expected_scale = torch.where(
                            group_amax > 1e-3, group_amax,
                            torch.ones_like(group_amax),
                        ).squeeze(-1) / 448.0
                        assert_close(
                            fp8_saved["fc1_output_scale"],
                            expected_scale,
                            rtol=1e-1,
                            atol=1e-3,
                        )
                    except AssertionError:
                        fp8_ok = False
                if not fp8_ok:
                    print(
                        f"[rank {rank}] single-kernel-forward-w{world_size}: "
                        "FP8 saved contract mismatched the replay oracle",
                        flush=True,
                    )
                all_passed &= fp8_ok
            finally:
                fp8_op.finalize()

        finally:
            op.finalize()

        overflow_op = FusedMoEForward(
            ep_group,
            max_tokens_per_rank=tokens,
            hidden_size=hidden,
            top_k=topk,
            num_experts=num_experts,
            config=MoEForwardConfig(
                receive_capacity_factor=1.0,
                fc1_gemm_block_size_m=fc1_block_m,
                fc2_combine_block_size_m=fc1_block_m,
            ),
        )
        try:
            rejected_overflow = False
            try:
                overflow_op.forward(
                    hs,
                    torch.zeros_like(expert_indices),
                    packed_w1,
                    w2,
                    routing_weights,
                )
            except ValueError as exc:
                rejected_overflow = "required receive size" in str(exc)
            all_passed &= rejected_overflow
        finally:
            overflow_op.finalize()

        flag = torch.tensor(
            [1 if all_passed else 0],
            dtype=torch.int32,
            device=device,
        )
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=ep_group)
        if not bool(flag.item()):
            raise AssertionError("single-kernel forward mismatched the oracle")


def run_single_kernel_kimi_k3_case(rank: int, world_size: int) -> None:
    """Validate the fused launch at the trimmed Kimi-K3 W8/T4K shape."""
    if world_size not in (4, 8):
        raise ValueError(
            "the Kimi-K3 single-kernel case requires four or eight ranks"
        )
    if kit.ash is None or kit.torch_npu is None:
        raise RuntimeError("Kimi-K3 single-kernel forward requires NPU and ACLSHMEM")

    base_case = next(
        case
        for case in select_cases(
            direction="forward",
            tags={"performance", "kimi", "trimmed"},
        )
        if case.world_size == world_size and case.tokens == 4096
    )
    heap_size = kit.get_ash_size_bytes(default_gb=2)
    required_heap = baseline_module._required_ash_bytes(base_case, world_size)
    if required_heap >= heap_size:
        raise RuntimeError(
            "Kimi-K3 single-kernel test needs more ACLSHMEM heap: "
            f"required={required_heap}, configured={heap_size}"
        )

    device = device_str(resolve_local_device(rank))
    ep_group = dist.group.WORLD
    with kit.aclshmem_session(rank, world_size, heap_size, enable_udma=True):
        op = FusedMoEForward(
            ep_group,
            max_tokens_per_rank=base_case.tokens,
            hidden_size=base_case.hidden,
            top_k=base_case.topk,
            num_experts=base_case.num_experts,
            config=MoEForwardConfig(
                receive_capacity_factor=base_case.capacity_factor,
                fc1_gemm_block_size_k=256,
                fc2_gemm_block_size_k=256,
            ),
        )
        try:
            experts_per_rank = base_case.num_experts // world_size
            packed_w1, down_weight, _ = baseline_module._make_local_weights(
                base_case,
                experts_per_rank,
                rank,
                device,
            )
            for token_count in (64, base_case.tokens):
                case = (
                    base_case
                    if token_count == base_case.tokens
                    else replace(
                        base_case,
                        case_id=(
                            # swap the trailing token slug (…-w4-t4k → …-t64);
                            # a hardcoded -w8- id would fail validate() at w4
                            base_case.case_id[
                                : base_case.case_id.rfind("-")
                            ]
                            + "-t64"
                        ),
                        tokens=token_count,
                    ).validate()
                )
                hidden_states, selected_experts, routing_weights = (
                    baseline_module._prepare_inputs(case, rank, device)
                )
                dist.barrier(group=ep_group)
                actual = op.forward(
                    hidden_states,
                    selected_experts,
                    packed_w1,
                    down_weight,
                    routing_weights,
                )
                expected = baseline_module._logical_torch_golden(
                    case,
                    ep_group,
                    hidden_states,
                    selected_experts,
                    routing_weights,
                    packed_w1,
                    down_weight,
                )
                baseline_module._assert_close_collective(
                    actual,
                    expected,
                    device,
                    f"single-kernel-{case.case_id}",
                    ep_group,
                )
                if rank == 0:
                    print(f"[PASS] single-kernel-{case.case_id}", flush=True)
                del actual, expected
                del hidden_states, selected_experts, routing_weights
                torch.npu.empty_cache()
                dist.barrier(group=ep_group)
        finally:
            op.finalize()




























# ----------------------------------------------------------------------------
# M3: symmetric replica slots + owner-pull reduction
# ----------------------------------------------------------------------------















def _megamoe_function_grads(leaves, ffn_dim):
    """Map the Function's autograd grads onto the five canonical check keys.

    ``grad_gate_up`` arrives in the Kimi ``[E, H, 2F]`` layout
    (``cat(g1, g2, dim=1).transpose(1, 2)``); the canonical keys expect the
    replay's ``[E, F, H]`` halves.
    """
    hidden_leaf, routing_leaf, gate_up_leaf, down_leaf = leaves
    grad_gate_up = gate_up_leaf.grad
    return dict(
        grad_hidden=hidden_leaf.grad,
        grad_routing_weights=routing_leaf.grad,
        grad_fc1_1=grad_gate_up[:, :, :ffn_dim].transpose(1, 2),
        grad_fc1_2=grad_gate_up[:, :, ffn_dim:].transpose(1, 2),
        grad_fc2=down_leaf.grad,
    )






def run_single_kernel_situglu_autograd_case(
    rank: int, world_size: int, down_direct: bool = False,
    num_experts: int = 0,
) -> None:
    """End-to-end gate for the single-kernel forward + mega recompute backward.

    Single-kernel forward returns the MINIMAL saved contract; ops/
    function.py routes it through ``_enrich_backward_saved`` (closed-form plan
    tables + the two layout tripwires) and the backward runs the one-launch
    fused kernel with ``MOE_SAVED_RECOMPUTE=1``, which
    recomputes the big activations in-launch instead of consuming them.  This
    case pins that whole chain to the same SiTU eager golden as
    ``run_megamoe_situglu_autograd_case`` — any layout drift in the adapter
    (fc1_output / recv_weights_sorted pass-through) or the re-dispatch
    recompute shows up as a gradient mismatch.

    ``down_direct=True`` additionally hands the op the FRAMEWORK'S
    down-projection view — a transposed stride view of an ``[E, F, H]``
    table (values identical, strides ``(F*H, 1, H)``) — instead of a
    contiguous ``[E, H, F]`` table: with the staging removal every path
    addresses the down table through stride parameters (the XW
    natural-layout read), so this case pins the framework hand-off
    end-to-end; the default ``down_direct=False`` keeps the contiguous
    special case covered.
    """
    if kit.ash is None or kit.torch_npu is None:
        raise RuntimeError("single-kernel autograd requires NPU and ACLSHMEM")
    if MegaMoEFunction is None:
        raise RuntimeError("MegaMoEFunction is unavailable")

    # The single-kernel contract is only consumable by the recompute mega
    # backward; set the gates for this case and restore them after (the suite
    # may run other backward variants in the same process).
    _bwd_env = {"MOE_SAVED_RECOMPUTE": "1"}
    _env_before = {k: os.environ.get(k) for k in _bwd_env}
    os.environ.update(_bwd_env)

    # E>32 is legal since release_v3: the route scatter takes the ordinal
    # path past one bin block (the corrupting multi-bin-block loop is gone;
    # see _scatter_stable_routes).  The default shapes stay historical —
    # at w8 the exact Kimi-K3 integration shape (S=1024, H=7168, F=3072,
    # topk=8, E=32, EPR=4); w2 is the small smoke.  An explicit
    # ``num_experts`` overrides E and keeps the small shape.
    if num_experts > 0:
        tokens, hidden, ffn, topk = 512, 512, 256, 4
    elif world_size == 8:
        tokens, hidden, ffn, topk, num_experts = 1024, 7168, 3072, 8, 32
    else:
        tokens, hidden, ffn, topk, num_experts = 512, 512, 256, 4, 32
    situ_beta, situ_linear_beta = 4.0, 25.0
    device = device_str(resolve_local_device(rank))
    dtype = torch.bfloat16
    ep_group = dist.group.WORLD
    label = f"single-kernel-situglu-autograd-w{world_size}"

    try:
        with kit.aclshmem_session(
            rank, world_size,
            kit.get_ash_size_bytes(default_gb=8 if world_size == 8 else 2),
            enable_udma=True,
        ):
            peer_mem = kit.make_moonep_backward_peer_mem(
                tokens * topk * world_size, tokens * topk, hidden, dtype, rank,
                ep_group,
            )
            try:
                op = FusedMoEForward(
                    ep_group,
                    max_tokens_per_rank=tokens,
                    hidden_size=hidden,
                    top_k=topk,
                    num_experts=num_experts,
                    config=MoEForwardConfig(
                        receive_capacity_factor=float(world_size),
                        activation="situglu",
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                        # single-kernel constraint: the two block sizes must
                        # match (defaults are 256/256; set explicitly).
                        fc1_gemm_block_size_m=256,
                        fc2_combine_block_size_m=256,
                    ),
                )
                try:
                    w_gate, w_up = make_gate_up_weights(
                        num_experts, hidden, ffn, world_size, rank, dtype,
                        device,
                    )
                    packed_w1 = pack_gate_up_weights(w_gate, w_up)
                    w2 = make_down_weights(
                        num_experts, hidden, ffn, world_size, rank, dtype,
                        device,
                    )
                    if down_direct:
                        # framework hand-off pattern: a transposed stride
                        # view of the host's [E, F, H] table (identical
                        # values, strides (F*H, 1, H), non-contiguous)
                        w2_view = (
                            w2.transpose(1, 2).contiguous().transpose(1, 2)
                        )
                        if w2_view.is_contiguous() or not torch.equal(
                            w2_view, w2
                        ):
                            raise AssertionError(
                                "down_direct setup failed to build a "
                                "value-identical strided view"
                            )
                    # Droless inputs (no drop_frac): the adapter rejects
                    # dropped routes — capacity_factor=world_size keeps them.
                    hs, expert_indices = prepare_inputs(
                        tokens, hidden, num_experts, topk, dtype, device,
                        seed=2303 + rank,
                    )
                    routing_weights = make_routing_weights(
                        tokens, topk, device, seed=2304 + rank
                    )
                    torch.manual_seed(2305 + rank)
                    dy = torch.randn(
                        tokens, hidden, dtype=dtype, device=device
                    )

                    # Same SiTU eager golden as the situglu autograd case.
                    with torch.no_grad():
                        _, golden_saved = moe_forward(
                            hs, routing_weights, expert_indices, w_gate, w_up,
                            w2, ep_group, topk, return_saved=True,
                        )
                        gate = golden_saved["gate"].float()
                        up = golden_saved["up"].float()
                        situ_a = (
                            situ_beta
                            * torch.tanh(gate / situ_beta)
                            * torch.sigmoid(gate)
                        )
                        up_v = situ_linear_beta * torch.tanh(
                            up / situ_linear_beta
                        )
                        golden_saved["swiglu_out_weighted"] = (
                            situ_a
                            * up_v
                            * golden_saved["recv_weights_sorted"]
                            .float()
                            .unsqueeze(-1)
                        ).to(dtype)
                        golden_saved["activation"] = "situglu"
                        golden_saved["situ_beta"] = situ_beta
                        golden_saved["situ_linear_beta"] = situ_linear_beta
                        golden = backward_torch_baseline(golden_saved, dy)

                    state = None

                    def run_function_step():
                        hidden_leaf = hs.clone().requires_grad_(True)
                        routing_leaf = (
                            routing_weights.clone().requires_grad_(True)
                        )
                        gate_up_leaf = packed_w1.clone().requires_grad_(True)
                        if down_direct:
                            # the strided view itself is the leaf — cloning
                            # would materialize a contiguous table and
                            # defeat the point
                            down_leaf = w2_view.requires_grad_(True)
                        else:
                            down_leaf = w2.clone().requires_grad_(True)
                        output = MegaMoEFunction.apply(
                            op, hidden_leaf, routing_leaf, expert_indices,
                            gate_up_leaf, down_leaf, peer_mem, state,
                        )
                        output.backward(dy)
                        return (
                            hidden_leaf, routing_leaf, gate_up_leaf, down_leaf
                        )

                    dist.barrier()
                    first_grads = _megamoe_function_grads(
                        run_function_step(), ffn
                    )
                    for name, value in first_grads.items():
                        if value is None or tuple(value.shape) != tuple(
                            golden[name].shape
                        ):
                            raise AssertionError(
                                f"{label}: grad {name} shape "
                                f"{None if value is None else tuple(value.shape)}"
                                f" != golden {tuple(golden[name].shape)}"
                            )
                    all_ok, details = compare_backward_gradients(
                        first_grads, golden
                    )
                    workspace = op._backward_workspace
                    epoch_after_first = workspace.entries.get(
                        "_bwd_tile_signal_epoch", 1
                    )
                    if workspace.entries.get("_bwd_tile_signal_mem") is None:
                        raise AssertionError(
                            f"{label}: the Function did not persist signal_mem "
                            "in the backward workspace"
                        )
                    if not workspace.entries:
                        raise AssertionError(
                            f"{label}: the mega backward did not persist its "
                            "slabs/epochs in the backward workspace"
                        )
                    if down_direct and getattr(op, "_fc2_ws", None) is not None:
                        raise AssertionError(
                            f"{label}: the down weight was staged anyway "
                            "(op._fc2_ws is allocated)"
                        )

                    # Slab/epoch reuse across steps must stay bitwise.
                    second_grads = _megamoe_function_grads(
                        run_function_step(), ffn
                    )
                    for name, again in second_grads.items():
                        if not torch.equal(again, first_grads[name]):
                            raise AssertionError(
                                f"{label}: slab reuse changed grad {name}"
                            )
                    epoch_after_second = workspace.entries.get(
                        "_bwd_tile_signal_epoch", 1
                    )
                    if epoch_after_second < epoch_after_first or epoch_after_second < 1:
                        raise AssertionError(
                            f"{label}: the Function did not advance the workspace "
                            f"epoch (after first={epoch_after_first}, "
                            f"after second={epoch_after_second})"
                        )

                    flag = torch.tensor(
                        [1 if all_ok else 0], dtype=torch.int32, device=device
                    )
                    dist.all_reduce(
                        flag, op=dist.ReduceOp.MIN, group=ep_group
                    )
                    if rank == 0 and not bool(flag.item()):
                        print(
                            f"{label} gradient details: {details}", flush=True
                        )
                    if not bool(flag.item()):
                        raise AssertionError(
                            f"{label}: single-kernel forward + mega recompute "
                            "backward grads mismatched the SiTU eager golden"
                        )
                finally:
                    op.finalize()
            finally:
                kit.ash.aclshmem_free_tensor(peer_mem)
    finally:
        for key, value in _env_before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _quantize_fc1_half(x, group_n: int):
    """Golden-side twin of the kernel's fp8 save leg (fused_forward's
    FC1_FP8 block): per-(row, group) E4M3 quantize-dequantize with scale =
    max(amax, 1e-3-sentinel)/448.  Applying it to the EAGER golden's gate/up
    halves makes the gradient comparison measure the MoonEP path's handling
    of the quantized save, not fp8 rounding noise (both sides then sit at
    the same quantized point; the residual is the two implementations'
    usual ~2e-2 plus e4m3 cast-boundary ulps)."""
    rows, ffn_dim = x.shape
    if ffn_dim % group_n:
        raise ValueError(
            f"quantize groups must tile the half: ffn={ffn_dim} "
            f"group_n={group_n}")
    g = x.float().view(rows, ffn_dim // group_n, group_n)
    amax = g.abs().amax(dim=-1, keepdim=True)
    safe = torch.where(amax > 1e-3, amax, torch.ones_like(amax))
    q = (g * (448.0 / safe)).to(torch.float8_e4m3fn)
    deq = (q.float() * (safe / 448.0)).view(rows, ffn_dim)
    return deq.to(x.dtype)


def _compare_grads_relaxed(grads, golden, *, rtol, atol):
    """cmp_grad over the five canonical keys with explicit tolerances —
    compare_backward_gradients' fixed GRAD_* bound does not fit a
    quantized-save gate."""
    rows = []
    all_ok = True
    for name in ("grad_hidden", "grad_routing_weights", "grad_fc1_1",
                 "grad_fc1_2", "grad_fc2"):
        ok, max_abs, rel, nbad = cmp_grad(
            name, grads[name], golden[name], rtol=rtol, atol=atol)
        rows.append({"name": name, "ok": bool(ok), "max_abs": max_abs,
                     "relative": rel, "mismatches": nbad})
        all_ok = all_ok and ok
    return bool(all_ok), rows


def run_single_kernel_moonep_autograd_case(
    rank: int, world_size: int, save_fc1_dtype: str = "bf16",
) -> None:
    """Single-kernel MoonEP forward + mega recompute backward + reprefetch.

    Single-kernel forward with ``enable_moonep``: the minimal
    contract's layout tables are PHYSICAL-slot (home | replica); the
    adapter's MoonEP branch expands them into the physical backward contract
    (plan tables snapshotted from the device planner's metadata, live
    replica weight tables, auto-lend staged) and the backward runs the
    one-launch mega kernel.  Gradients pin to the SAME SiTU eager golden as
    the non-MoonEP case — MoonEP only moves rows between slots, so every
    gradient must be numerically identical.

    The step interleave is the megamoe_shared_op whole-net scenario in
    miniature on ONE operator: fwd(step1) -> fwd(step2) -> bwd(step2) ->
    bwd(step1).  Step 2 uses SCALED weights, so at bwd(step1) time both the
    operator's replica tables and its staged ETC cache hold step 2's state —
    the grads can only match the golden if (a) MOE_MEGA_REPREFETCH (default
    on) really re-pushed step 1's replica weights in-launch, and (b) the
    grad transport pulled over step 1's own ETC (the saved-dict override),
    not the operator cache's.  Skewed Kimi routes guarantee replica traffic
    in both steps (asserted against the host planning oracle up front).
    """
    if kit.ash is None or kit.torch_npu is None:
        raise RuntimeError("single-kernel autograd requires NPU and ACLSHMEM")
    if MegaMoEFunction is None:
        raise RuntimeError("MegaMoEFunction is unavailable")

    # MOE_MEGA_REPREFETCH stays UNSET: default-on is part of the contract
    # under test (pooled/rewritten tables are only correct with the
    # in-launch re-push; =0 is valid only with per-layer, per-step tables).
    _bwd_env = {"MOE_SAVED_RECOMPUTE": "1"}
    _env_before = {k: os.environ.get(k) for k in _bwd_env}
    os.environ.update(_bwd_env)

    # Same shapes as the non-MoonEP single-kernel case: w2 small smoke
    # (E=32, epn=16), w8 the exact Kimi-K3 integration shape (E=32, EPR=4,
    # needs the 8GB symmetric heap like its non-MoonEP twin).
    if world_size == 8:
        tokens, hidden, ffn, topk, num_experts = 1024, 7168, 3072, 8, 32
    else:
        tokens, hidden, ffn, topk, num_experts = 512, 512, 256, 4, 32
    situ_beta, situ_linear_beta = 4.0, 25.0
    device = device_str(resolve_local_device(rank))
    dtype = torch.bfloat16
    ep_group = dist.group.WORLD
    label = f"single-kernel-moonep-autograd-w{world_size}"
    if save_fc1_dtype == "fp8":
        label += "-fp8"

    from triton_dist.test.ascend.mega_moe_full.reference.kimi_routes import kimi_skewed_routes

    def cpu_step_routes(shift, r):
        """Replica-engaging routes per (step shift, source rank), CPU int64.

        w8/Kimi shape: the recorded router-collapse profile (the helper
        requires W8 + topk 8/16).  w2 smoke: one hot expert per step
        (alternating home ranks) plus a per-rank random spread — the hot
        expert overflows its home budget onto replicas while the rest keeps
        every expert's gradient exercised.
        """
        if world_size == 8:
            return (
                (kimi_skewed_routes(tokens, num_experts, topk, r) + shift)
                % num_experts
            )
        torch.manual_seed(9000 + r * 10 + shift)
        routes = torch.randint(
            0, num_experts, (tokens, topk), dtype=torch.int64
        )
        # step1 hammers rank0's first home expert, step2 rank1's — each
        # step's overflow lands on the OTHER rank's replica slots.
        routes[:, 0] = 0 if shift == 0 else num_experts // world_size
        return routes

    def skewed_step_routes(shift):
        return cpu_step_routes(shift, rank).to(
            device=device, dtype=torch.int32
        ).contiguous()

    # The skewed routes must actually engage replicas in every step — check
    # against the host planning oracle BEFORE running, so a routing change
    # that silently drops replica traffic fails loudly here, not as a
    # vacuous pass downstream.
    for shift in (0, 4):
        counts = torch.stack(
            [
                torch.bincount(
                    cpu_step_routes(shift, r).flatten().long(),
                    minlength=num_experts,
                )
                for r in range(world_size)
            ]
        )
        oracle = plan_moonep_b0_b3(counts)
        if not bool((oracle.experts_to_copy >= 0).any()):
            raise AssertionError(
                f"{label}: skewed routes (shift={shift}) produced no "
                "replicas; the case cannot exercise the replica paths"
            )

    try:
        with kit.aclshmem_session(
            rank, world_size,
            kit.get_ash_size_bytes(default_gb=8 if world_size == 8 else 2),
            enable_udma=True,
        ):
            peer_mem = kit.make_moonep_backward_peer_mem(
                tokens * topk * world_size, tokens * topk, hidden, dtype, rank,
                ep_group,
            )
            try:
                op = FusedMoEForward(
                    ep_group,
                    max_tokens_per_rank=tokens,
                    hidden_size=hidden,
                    top_k=topk,
                    num_experts=num_experts,
                    config=MoEForwardConfig(
                        receive_capacity_factor=float(world_size),
                        activation="situglu",
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                        enable_moonep=True,
                        save_fc1_dtype=save_fc1_dtype,
                        # fp8 halves the fc1 payload UB demand (e4m3 pair
                        # buffer rides the block), so the quantized config
                        # halves the M blocks — mirrors the !29 quantized-run
                        # geometry
                        fc1_gemm_block_size_m=(
                            128 if save_fc1_dtype == "fp8" else 256
                        ),
                        fc2_combine_block_size_m=(
                            128 if save_fc1_dtype == "fp8" else 256
                        ),
                    ),
                )
                try:
                    w_gate, w_up = make_gate_up_weights(
                        num_experts, hidden, ffn, world_size, rank, dtype,
                        device,
                    )
                    w2 = make_down_weights(
                        num_experts, hidden, ffn, world_size, rank, dtype,
                        device,
                    )

                    def make_golden(hs, rw, ei, dy, gate_w, up_w, down_w):
                        # same SiTU eager recipe as the situglu autograd case
                        with torch.no_grad():
                            _, gs = moe_forward(
                                hs, rw, ei, gate_w, up_w, down_w, ep_group,
                                topk, return_saved=True,
                            )
                            gate = gs["gate"].float()
                            up = gs["up"].float()
                            if save_fc1_dtype == "fp8":
                                # the mega backward reads the QUANTIZED save;
                                # quantize the golden to the same point so the
                                # compare measures the moonep path's handling
                                # of the fp8 save, not e4m3 noise.  Kernel
                                # group size: fc1_scale_group_size =
                                # fc1_gemm_block_size_n // 2
                                group_n = op.config.fc1_gemm_block_size_n // 2
                                gate = _quantize_fc1_half(gate, group_n)
                                up = _quantize_fc1_half(up, group_n)
                            situ_a = (
                                situ_beta
                                * torch.tanh(gate / situ_beta)
                                * torch.sigmoid(gate)
                            )
                            up_v = situ_linear_beta * torch.tanh(
                                up / situ_linear_beta
                            )
                            gs["swiglu_out_weighted"] = (
                                situ_a
                                * up_v
                                * gs["recv_weights_sorted"]
                                .float()
                                .unsqueeze(-1)
                            ).to(dtype)
                            gs["activation"] = "situglu"
                            gs["situ_beta"] = situ_beta
                            gs["situ_linear_beta"] = situ_linear_beta
                            return backward_torch_baseline(gs, dy)

                    # Two steps: different routes AND different weight values
                    # (step 2 scaled), so the pooled replica content at
                    # bwd(step1) time is step 2's — reading it un-repushed
                    # would produce wrong grads, not just a stale-but-equal
                    # pass.
                    steps = []
                    for idx, (shift, g_scale, d_scale) in enumerate(
                        ((0, 1.0, 1.0), (4, 0.75, 0.5))
                    ):
                        hs, _ = prepare_inputs(
                            tokens, hidden, num_experts, topk, dtype, device,
                            seed=2303 + rank + idx,
                        )
                        rw = make_routing_weights(
                            tokens, topk, device, seed=2304 + rank + idx
                        )
                        torch.manual_seed(2305 + rank + idx)
                        dy = torch.randn(
                            tokens, hidden, dtype=dtype, device=device
                        )
                        ei = skewed_step_routes(shift)
                        gate_w = w_gate * g_scale
                        up_w = w_up * g_scale
                        down_w = w2 * d_scale
                        steps.append(
                            dict(
                                hs=hs, rw=rw, ei=ei, dy=dy,
                                gate_w=gate_w, up_w=up_w, down_w=down_w,
                                packed=pack_gate_up_weights(gate_w, up_w),
                                golden=make_golden(
                                    hs, rw, ei, dy, gate_w, up_w, down_w
                                ),
                            )
                        )

                    state = None

                    def forward_step(step):
                        hidden_leaf = step["hs"].clone().requires_grad_(True)
                        routing_leaf = (
                            step["rw"].clone().requires_grad_(True)
                        )
                        gate_up_leaf = (
                            step["packed"].clone().requires_grad_(True)
                        )
                        down_leaf = step["down_w"].clone().requires_grad_(True)
                        output = MegaMoEFunction.apply(
                            op, hidden_leaf, routing_leaf, step["ei"],
                            gate_up_leaf, down_leaf, peer_mem, state,
                        )
                        return output, (
                            hidden_leaf, routing_leaf, gate_up_leaf, down_leaf
                        )

                    # G2 r45: per-step workspace + replica-panel forensics.
                    # The op reuses these buffers across forward calls, so
                    # step1's state must be captured BEFORE fwd(step2)
                    # overwrites it — hence the in-place dump right after
                    # each forward instead of inside the deferred probe
                    # below.  Offline chain: zero-served token ->
                    # route_to_send -> destination row -> activation /
                    # fc2_output row -> combine row -> out; the panel
                    # end-state vs the expected scaled weights splits
                    # read-before-landing (race) from a permanent hole.
                    # Host-side sync only; no extra collectives (r43
                    # lesson: every online collective must be symmetric).
                    def _fwd_ws_dump(step_name):
                        if os.environ.get(
                                "MOE_MEGA_FWD_DUMP", "0") != "1":
                            return
                        payload = {
                            "step": step_name, "rank": rank,
                            "label": label,
                            "activation":
                                op._single_weighted_activation.cpu(),
                            "fc2_output": op._single_fc2_output.cpu(),
                            "combine_buf": op._combine_fc2_buf.cpu(),
                            "route_to_send": op._route_to_send.cpu(),
                            "pull_tile_dst_start":
                                op._pull_tile_dst_start.cpu(),
                        }
                        rb = op._replica_weight_buffers
                        if rb is not None:
                            payload["replica_gate_up"] = (
                                rb.gate_up_mem.cpu())
                            payload["replica_down"] = rb.down_mem.cpu()
                            payload["replica_push_epoch"] = (
                                int(rb.push_epoch))
                            payload["gate_up_expert_shape"] = (
                                rb.gate_up_expert_shape)
                            payload["down_expert_shape"] = (
                                rb.down_expert_shape)
                            payload["replica_epn"] = rb.experts_per_rank
                        for nm in ("replica_gate_ready",
                                   "replica_down_ready"):
                            buf = getattr(op.context, nm, None)
                            if buf is not None:
                                payload[nm] = buf.cpu()
                        # Planning tables (node1's zero-cost pre-step,
                        # G2 r45): if the hot expert's planned rows/blocks
                        # are short here, the defect is in the planning
                        # layer (_build_dynamic_wave_offsets /
                        # _balanced_count_cube_destination) and the
                        # execution-layer chain below is moot.
                        payload["wave_expert_offsets"] = (
                            op._single_wave_expert_offsets.cpu())
                        buf = getattr(
                            op.context, "metadata_recv_seg_starts", None)
                        if buf is not None:
                            payload["recv_seg_starts"] = buf.cpu()
                        buf = getattr(
                            op.context, "metadata_counts_mem", None)
                        if buf is not None:
                            payload["counts_mem"] = buf.cpu()
                        dump_dir = os.path.join(
                            "/mnt/share/mmdumps",
                            os.environ.get(
                                "MOE_MEGA_FWD_DUMP_TAG", "fwd"),
                        )
                        os.makedirs(dump_dir, exist_ok=True)
                        torch.save(
                            payload,
                            os.path.join(
                                dump_dir,
                                f"r{rank}_{step_name}_ws.pt"),
                        )
                        print(
                            f"[fwd-dump r{rank}] {step_name} ws saved "
                            f"act={tuple(payload['activation'].shape)} "
                            f"combine="
                            f"{tuple(payload['combine_buf'].shape)} "
                            f"epoch={payload.get('replica_push_epoch')}",
                            flush=True,
                        )

                    dist.barrier()
                    out1, leaves1 = forward_step(steps[0])
                    _fwd_ws_dump("step1")
                    # release_v4 deferred-adapter contract: the ETC cache
                    # is staged at BACKWARD entry (the adapter reads the
                    # forward's plan pack there), so right after the
                    # forward it must still be unstaged — and the backward
                    # of each step auto-lends from its OWN saved ETC
                    # snapshot (asserted by the grad compares at the end:
                    # bwd(step1) runs after fwd(step2) rewrote every
                    # shared workspace and still matches step 1's golden).
                    if op._replica_experts_cache is not None:
                        raise AssertionError(
                            f"{label}: the adapter ran inside the forward "
                            "(op._replica_experts_cache staged early) — "
                            "the release_v4 deferral is broken"
                        )
                    # fwd(step2) rewrites the shared planning workspaces,
                    # the replica tables AND the operator's ETC cache.
                    out2, leaves2 = forward_step(steps[1])
                    _fwd_ws_dump("step2")

                    # G2 r42b/r43: forward-output row-level probe.  The
                    # grads compare never looks at out1/out2, so "forward
                    # green" was an assumption; this decides serve-vs-
                    # backward by direct row compare against the same SiTU
                    # eager recipe make_golden trusts.  Hot row = one of
                    # the token's routes hits the step's hammered expert —
                    # exactly the rows the OTHER rank's replica slots
                    # serve.  v2 adds the bad-row portrait: row ids and
                    # contiguity (block=boundary bug vs scattered=chunk
                    # index bug), per-row bad-column fraction, and the
                    # stale/zero fingerprint — each bad row is classified
                    # by which reference it sits closest to: step1's
                    # unscaled weights (stale panel), the hot contribution
                    # zeroed out (missing/zero panel), or neither
                    # (mapping).  Step1 has no earlier panel version, so
                    # it only gets the zero-vs-other split.
                    if os.environ.get("MOE_MEGA_FWD_DUMP", "0") == "1":
                        # Exactly ONE distributed eager per step per side
                        # (2<->2, issue-order symmetric — the r43 lesson:
                        # n_bad-gated extra refs made it 4 vs 5, the HCCL
                        # collectives cross-paired, and the unpaired fifth
                        # hung the peer 12 min to SIGKILL).  All stale/zero
                        # fingerprint work runs OFFLINE from the raw dump.
                        for name, out, step, g_scale, d_scale in (
                            ("step1", out1, steps[0], 1.0, 1.0),
                            ("step2", out2, steps[1], 0.75, 0.5),
                        ):
                            hot = 0 if name == "step1" else (
                                num_experts // world_size
                            )
                            with torch.no_grad():
                                # return_saved=False yields the bare output
                                # tensor (no saved-state tuple to unpack).
                                ref = moe_forward(
                                    step["hs"], step["rw"], step["ei"],
                                    step["gate_w"], step["up_w"],
                                    step["down_w"], ep_group, topk,
                                    return_saved=False,
                                    activation="situglu",
                                    situ_beta=situ_beta,
                                    situ_linear_beta=situ_linear_beta,
                                )
                                diff = (out.float() - ref.float()).abs()
                                rowbad = (diff > 5e-2).any(dim=-1)
                                has_hot = (step["ei"] == hot).any(dim=-1)
                                print(
                                    f"[fwd-dump r{rank}] {name} "
                                    f"rows_bad={int(rowbad.sum())}/{tokens}"
                                    f" hot_bad="
                                    f"{int((rowbad & has_hot).sum())}"
                                    f"/{int(has_hot.sum())} "
                                    f"nonhot_bad="
                                    f"{int((rowbad & ~has_hot).sum())} "
                                    f"max_abs={float(diff.max()):.6f}",
                                    flush=True,
                                )
                                # Raw dump BEFORE anything that can hang and
                                # BEFORE the bad-row early-out: unconditional
                                # (green steps too — they validate the save
                                # path and land a baseline).  The backward
                                # below can still kill this worker (r43:
                                # collective-ordering mismatch, then the
                                # bwd waiting on a dead peer).  One weight
                                # set (step2's is step1's scaled by
                                # g/d_scale) plus the scales rebuilds every
                                # reference offline — stale/zero refs, full
                                # argmin classification, portraits, all of
                                # it; NFS so both nodes' files land in one
                                # place.
                                dump_dir = os.path.join(
                                    "/mnt/share/mmdumps",
                                    os.environ.get(
                                        "MOE_MEGA_FWD_DUMP_TAG", "fwd"),
                                )
                                os.makedirs(dump_dir, exist_ok=True)
                                torch.save(
                                    {
                                        "label": label, "rank": rank,
                                        "step": name, "tokens": tokens,
                                        "num_experts": num_experts,
                                        "topk": topk, "hot": hot,
                                        "situ_beta": situ_beta,
                                        "situ_linear_beta":
                                            situ_linear_beta,
                                        "g_scale": g_scale,
                                        "d_scale": d_scale,
                                        "out": out.cpu(),
                                        "ref": ref.cpu(),
                                        "hs": step["hs"].cpu(),
                                        "rw": step["rw"].cpu(),
                                        "ei": step["ei"].cpu(),
                                        "gate_w":
                                            steps[0]["gate_w"].cpu(),
                                        "up_w": steps[0]["up_w"].cpu(),
                                        "down_w":
                                            steps[0]["down_w"].cpu(),
                                    },
                                    os.path.join(
                                        dump_dir,
                                        f"r{rank}_{name}.pt"),
                                )
                                print(
                                    f"[fwd-dump r{rank}] {name} saved "
                                    f"{dump_dir}/r{rank}_{name}.pt",
                                    flush=True,
                                )
                                bad_ids = rowbad.nonzero(
                                    as_tuple=True)[0]
                                n_bad = int(bad_ids.numel())
                                if n_bad == 0:
                                    continue
                                # Contiguity: run-length summary over the
                                # sorted bad ids plus head/tail samples.
                                # max_run is the longest CONSECUTIVE run
                                # (a span measure would read scattered
                                # ids as one long block).
                                gaps = bad_ids[1:] - bad_ids[:-1]
                                breaks = (gaps != 1).nonzero(
                                    as_tuple=True)[0]
                                run_starts = torch.cat(
                                    (bad_ids[:1],
                                     bad_ids[breaks + 1]))
                                run_ends = torch.cat(
                                    (bad_ids[breaks],
                                     bad_ids[-1:]))
                                run_lens = run_ends - run_starts + 1
                                n_runs = int(run_lens.numel())
                                max_run = int(run_lens.max().item())
                                colfrac = (
                                    (diff[bad_ids] > 5e-2)
                                    .float().mean(dim=-1)
                                )
                                show = bad_ids[:32].tolist()
                                if n_bad > 40:
                                    show += bad_ids[-8:].tolist()
                                print(
                                    f"[fwd-dump r{rank}] {name} portrait: "
                                    f"n_runs={n_runs} max_run={max_run} "
                                    f"colfrac(min/med/max)="
                                    f"{float(colfrac.min()):.3f}/"
                                    f"{float(colfrac.median()):.3f}/"
                                    f"{float(colfrac.max()):.3f} "
                                    f"rows[:32,+8]={show}",
                                    flush=True,
                                )

                    # Reverse-order backwards (framework autograd order).
                    out2.backward(steps[1]["dy"])
                    grads2 = _megamoe_function_grads(leaves2, ffn)
                    out1.backward(steps[0]["dy"])
                    grads1 = _megamoe_function_grads(leaves1, ffn)

                    for step_name, grads, step in (
                        ("step2", grads2, steps[1]),
                        ("step1", grads1, steps[0]),
                    ):
                        if save_fc1_dtype == "fp8":
                            # e4m3 cast boundaries move the activation a
                            # quantization step; the fixed GRAD_* bound of
                            # compare_backward_gradients does not fit a
                            # quantized-save gate
                            all_ok, details = _compare_grads_relaxed(
                                grads, step["golden"], rtol=1e-1, atol=5e-2
                            )
                        else:
                            all_ok, details = compare_backward_gradients(
                                grads, step["golden"]
                            )
                        if not all_ok:
                            print(
                                f"{label} {step_name} rank{rank} LOCAL-FAIL "
                                f"gradient details: {details}",
                                flush=True,
                            )
                        flag = torch.tensor(
                            [1 if all_ok else 0],
                            dtype=torch.int32,
                            device=device,
                        )
                        dist.all_reduce(
                            flag, op=dist.ReduceOp.MIN, group=ep_group
                        )
                        if not bool(flag.item()):
                            raise AssertionError(
                                f"{label}: {step_name} single-kernel MoonEP "
                                "forward + mega recompute backward grads "
                                "mismatched the SiTU eager golden"
                            )

                    # Post-lend recovery: the backwards invalidated the
                    # replica weight cache; a plain forward must re-push and
                    # still match the independent forward golden.
                    expected1 = torch_moe_fwd_golden(
                        steps[0]["hs"], steps[0]["rw"], steps[0]["ei"],
                        steps[0]["gate_w"], steps[0]["up_w"],
                        steps[0]["down_w"], num_experts, ep_group,
                    )
                    with torch.no_grad():
                        produced1, _ = op.forward(
                            steps[0]["hs"], steps[0]["ei"],
                            steps[0]["packed"], steps[0]["down_w"],
                            steps[0]["rw"], return_saved=True,
                        )
                    assert_close(
                        produced1, expected1,
                        rtol=OUTPUT_RTOL, atol=OUTPUT_ATOL,
                    )
                finally:
                    op.finalize()
            finally:
                kit.ash.aclshmem_free_tensor(peer_mem)
    finally:
        for key, value in _env_before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_single_kernel_shared_op_interleave_case(
    rank: int, world_size: int
) -> None:
    """Shared-operator interleave: all forwards first, backwards in reverse.

    With ``ep_plan.megamoe_shared_op: true`` a framework host runs every
    same-shape MoE layer on ONE operator (one set of planning/mirror
    workspaces, one state): layer1 fwd, layer2 fwd, ..., layerN bwd, ...,
    layer1 bwd.  The second forward bumps the operator's routing
    generation BEFORE layer1's backward runs — the guard in
    MegaMoEFunction.backward must let that pass for the single-kernel
    snapshot (``_single_kernel_snapshot``), while the backward of each
    layer must still reproduce its own SiTU eager golden (the snapshot
    must not alias anything the later forward rewrote).  Two steps on one
    operator with DIFFERENT inputs mirror the two-layer interleaving; the
    shared state also carries the mega slabs/epoch across both backwards.
    """
    if kit.ash is None or kit.torch_npu is None:
        raise RuntimeError("single-kernel autograd requires NPU and ACLSHMEM")
    if MegaMoEFunction is None:
        raise RuntimeError("MegaMoEFunction is unavailable")

    _bwd_env = {"MOE_SAVED_RECOMPUTE": "1"}
    _env_before = {k: os.environ.get(k) for k in _bwd_env}
    os.environ.update(_bwd_env)

    # small smoke shape (the interleave property is shape-independent; E<=32
    # per the adapter's scatter guard)
    tokens, hidden, ffn, topk, num_experts = 512, 512, 256, 4, 32
    situ_beta, situ_linear_beta = 4.0, 25.0
    device = device_str(resolve_local_device(rank))
    dtype = torch.bfloat16
    ep_group = dist.group.WORLD
    label = f"single-kernel-shared-op-interleave-w{world_size}"

    try:
        with kit.aclshmem_session(
            rank, world_size, kit.get_ash_size_bytes(default_gb=2),
            enable_udma=True,
        ):
            peer_mem = kit.make_moonep_backward_peer_mem(
                tokens * topk * world_size, tokens * topk, hidden, dtype, rank,
                ep_group,
            )
            try:
                op = FusedMoEForward(
                    ep_group,
                    max_tokens_per_rank=tokens,
                    hidden_size=hidden,
                    top_k=topk,
                    num_experts=num_experts,
                    config=MoEForwardConfig(
                        receive_capacity_factor=float(world_size),
                        activation="situglu",
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                        fc1_gemm_block_size_m=256,
                        fc2_combine_block_size_m=256,
                    ),
                )
                try:
                    w_gate, w_up = make_gate_up_weights(
                        num_experts, hidden, ffn, world_size, rank, dtype,
                        device,
                    )
                    packed_w1 = pack_gate_up_weights(w_gate, w_up)
                    w2 = make_down_weights(
                        num_experts, hidden, ffn, world_size, rank, dtype,
                        device,
                    )

                    def make_step_inputs(seed):
                        hs, expert_indices = prepare_inputs(
                            tokens, hidden, num_experts, topk, dtype, device,
                            seed=seed + rank,
                        )
                        routing_weights = make_routing_weights(
                            tokens, topk, device, seed=seed + 100 + rank
                        )
                        torch.manual_seed(seed + 200 + rank)
                        dy = torch.randn(
                            tokens, hidden, dtype=dtype, device=device
                        )
                        return hs, routing_weights, expert_indices, dy

                    def make_golden(hs, routing_weights, expert_indices, dy):
                        # same SiTU eager recipe as the situglu autograd case
                        with torch.no_grad():
                            _, golden_saved = moe_forward(
                                hs, routing_weights, expert_indices, w_gate,
                                w_up, w2, ep_group, topk, return_saved=True,
                            )
                            gate = golden_saved["gate"].float()
                            up = golden_saved["up"].float()
                            situ_a = (
                                situ_beta
                                * torch.tanh(gate / situ_beta)
                                * torch.sigmoid(gate)
                            )
                            up_v = situ_linear_beta * torch.tanh(
                                up / situ_linear_beta
                            )
                            golden_saved["swiglu_out_weighted"] = (
                                situ_a
                                * up_v
                                * golden_saved["recv_weights_sorted"]
                                .float()
                                .unsqueeze(-1)
                            ).to(dtype)
                            golden_saved["activation"] = "situglu"
                            golden_saved["situ_beta"] = situ_beta
                            golden_saved["situ_linear_beta"] = situ_linear_beta
                            return backward_torch_baseline(golden_saved, dy)

                    steps = [
                        make_step_inputs(2401),
                        make_step_inputs(2402),
                    ]
                    goldens = [
                        make_golden(hs, rw, ei, dy)
                        for hs, rw, ei, dy in steps
                    ]

                    def apply_step(hs, rw, ei):
                        hidden_leaf = hs.clone().requires_grad_(True)
                        routing_leaf = rw.clone().requires_grad_(True)
                        gate_up_leaf = (
                            packed_w1.clone().requires_grad_(True)
                        )
                        down_leaf = w2.clone().requires_grad_(True)
                        output = MegaMoEFunction.apply(
                            op, hidden_leaf, routing_leaf, ei,
                            gate_up_leaf, down_leaf, peer_mem, state,
                        )
                        return output, (
                            hidden_leaf, routing_leaf, gate_up_leaf,
                            down_leaf,
                        )

                    state = None

                    # all forwards first (the second bumps the routing
                    # generation before the first backward), backwards in
                    # reverse layer order afterwards
                    dist.barrier()
                    outs = [
                        apply_step(hs, rw, ei)
                        for hs, rw, ei, _dy in steps
                    ]
                    all_ok = True
                    details = ""
                    for idx in reversed(range(len(steps))):
                        out, leaves = outs[idx]
                        out.backward(steps[idx][3])
                        grads = _megamoe_function_grads(leaves, ffn)
                        ok, details = compare_backward_gradients(
                            grads, goldens[idx]
                        )
                        if not ok:
                            # per-step print: the loop-level `details` only
                            # survives the LAST compare, hiding which step
                            # (or rank) of the interleave diverged
                            print(
                                f"[r{rank}] {label} step{idx} gradient "
                                f"details: {details}",
                                flush=True,
                            )
                        all_ok = all_ok and ok
                    workspace = op._backward_workspace
                    epoch = workspace.entries.get("_bwd_tile_signal_epoch", 1)
                    if epoch < len(steps) or epoch < 1:
                        raise AssertionError(
                            f"{label}: workspace epoch did not advance "
                            f"through both backwards (epoch={epoch})"
                        )
                    if not workspace.entries:
                        raise AssertionError(
                            f"{label}: the mega backward did not persist its "
                            "slabs/epochs in the backward workspace"
                        )

                    flag = torch.tensor(
                        [1 if all_ok else 0], dtype=torch.int32, device=device
                    )
                    dist.all_reduce(
                        flag, op=dist.ReduceOp.MIN, group=ep_group
                    )
                    if rank == 0 and not bool(flag.item()):
                        print(
                            f"{label} gradient details: {details}", flush=True
                        )
                    if not bool(flag.item()):
                        raise AssertionError(
                            f"{label}: shared-operator interleaved backwards "
                            "mismatched their SiTU eager goldens"
                        )
                finally:
                    op.finalize()
            finally:
                kit.ash.aclshmem_free_tensor(peer_mem)
    finally:
        for key, value in _env_before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value




def test_single_kernel_forward_w2(dist_test):
    dist_test(run_single_kernel_forward_case, world_size=2)


@pytest.mark.dist
@pytest.mark.functional
def test_single_kernel_forward_w8(dist_test):
    dist_test(run_single_kernel_forward_case, world_size=8)


@pytest.mark.dist
@pytest.mark.functional
def test_single_kernel_forward_w4(dist_test):
    """Dual-node G2 shape: two ranks per node, EPR doubles (experts stay 8).

    The w4 variant covers the 2x2 gate (PE count >= device count semantics)
    on machines where only two cards per node are free; the w8 forms remain
    the G3 gate.
    """
    dist_test(run_single_kernel_forward_case, world_size=4)


@pytest.mark.dist
@pytest.mark.functional
def test_single_kernel_forward_fp16_saved_w2(dist_test):
    dist_test(
        run_single_kernel_forward_case, world_size=2, args=(256, 64, 8, "fp16")
    )


@pytest.mark.dist
@pytest.mark.functional
@pytest.mark.parametrize(
    "tokens,block_m", [(3, 256), (4097, 256), (4097, 128)],
    ids=("tiny-tail", "m256-multi-wave", "m128-multi-wave"),
)
def test_single_kernel_dynamic_waves_w8(dist_test, tokens, block_m):
    dist_test(
        run_single_kernel_forward_case, world_size=8,
        args=(block_m, tokens, 32),
    )


@pytest.mark.dist
@pytest.mark.functional
@pytest.mark.parametrize("num_experts", (128,), ids=("e128",))
def test_single_kernel_routing_large_experts_w8(dist_test, num_experts):
    dist_test(
        run_single_kernel_forward_case, world_size=8,
        args=(256, 2051, num_experts),
    )


@pytest.mark.dist
@pytest.mark.functional
@pytest.mark.parametrize(
    "tokens,block_m", [(3, 256), (4097, 256), (4097, 128)],
    ids=("tiny-tail", "m256-multi-wave", "m128-multi-wave"),
)
def test_single_kernel_dynamic_waves_w4(dist_test, tokens, block_m):
    """Multi-wave semantics are token-driven; world=4 keeps experts=32
    (EPR=8) so the wave-splitting logic is exercised identically."""
    dist_test(
        run_single_kernel_forward_case, world_size=4,
        args=(block_m, tokens, 32),
    )


@pytest.mark.dist
@pytest.mark.functional
@pytest.mark.slow
@pytest.mark.kimi
def test_single_kernel_kimi_k3_t4k_w8(dist_test):
    dist_test(run_single_kernel_kimi_k3_case, world_size=8)


@pytest.mark.dist
@pytest.mark.functional
@pytest.mark.slow
@pytest.mark.kimi
def test_single_kernel_kimi_k3_t4k_w4(dist_test):
    """Dual-node G2 shape (2x2): same trimmed Kimi topology with E=32 kept,
    so each rank hosts eight local experts instead of four."""
    dist_test(run_single_kernel_kimi_k3_case, world_size=4)


@pytest.mark.dist
@pytest.mark.functional
def test_single_kernel_situglu_autograd_w2(dist_test):
    dist_test(run_single_kernel_situglu_autograd_case, world_size=2)






@pytest.mark.dist
@pytest.mark.functional
def test_single_kernel_situglu_autograd_w8(dist_test):
    dist_test(run_single_kernel_situglu_autograd_case, world_size=8)


@pytest.mark.dist
@pytest.mark.functional
@pytest.mark.parametrize("num_experts", (64, 96), ids=("e64", "e96"))
def test_single_kernel_situglu_autograd_large_e_w8(dist_test, num_experts):
    """E>32 legacy (non-MoonEP) forward+backward contract: release_v3 routes
    the scatter through the ordinal path past one bin block, which lifts the
    historical E<=32 adapter guard.  E=64/96 land squarely in the previously
    rejected 33..127 window (NUM_BINS_PAD 64/128, two padded lanes)."""
    dist_test(
        run_single_kernel_situglu_autograd_case, world_size=8,
        args=(False, num_experts),
    )


@pytest.mark.dist
@pytest.mark.functional
def test_single_kernel_situglu_autograd_w4(dist_test):
    """Dual-node G2 shape (2x2): world!=8 branch gives the small smoke shape
    with experts=32, so EPR doubles instead of the shape changing."""
    dist_test(run_single_kernel_situglu_autograd_case, world_size=4)




@pytest.mark.dist
@pytest.mark.functional
def test_single_kernel_moonep_autograd_w2(dist_test, monkeypatch):
    # Exercise the default selection even when a launch script exports a
    # different gradient transport.
    monkeypatch.delenv("MOE_MEGA_GRAD_TRANSPORT", raising=False)
    dist_test(run_single_kernel_moonep_autograd_case, world_size=2)


@pytest.mark.dist
@pytest.mark.functional
@pytest.mark.kimi
def test_single_kernel_moonep_autograd_w8(dist_test):
    dist_test(run_single_kernel_moonep_autograd_case, world_size=8)


@pytest.mark.dist
@pytest.mark.functional
def test_single_kernel_moonep_autograd_fp8_w2(dist_test):
    """fp8 saved-FC1 + FC1 host offload under the single-kernel moonep path.

    The production quantized config (!29/!59) pairs the e4m3 save with the
    host offload; this exercises both through the moonep adapter (FC1_FP8
    and MOONEP are independent constexprs in the forward launch, the scale
    save is moonep-agnostic, the mega backward dequantizes at load sites).
    The golden quantizes its gate/up to the same e4m3 point, so the relaxed
    compare isolates the moonep handling from quantization noise.
    """
    dist_test(
        run_single_kernel_moonep_autograd_case, world_size=2, args=("fp8",)
    )






@pytest.mark.dist
@pytest.mark.functional
def test_single_kernel_moonep_autograd_w4(dist_test):
    """Dual-node G2 shape (2x2): the world!=8 branch gives the small smoke
    shape with experts=32, so EPR doubles instead of the shape changing —
    the MoonEP mirror of the situglu_w4 twin."""
    dist_test(run_single_kernel_moonep_autograd_case, world_size=4)


@pytest.mark.dist
@pytest.mark.functional
def test_single_kernel_moonep_autograd_fp8_w4(dist_test):
    """fp8 saved-FC1 + FC1 host offload under the moonep path at the
    dual-node G2 shape (2x2) — the w4 twin of the fp8_w2 case above."""
    dist_test(
        run_single_kernel_moonep_autograd_case, world_size=4, args=("fp8",)
    )


@pytest.mark.dist
@pytest.mark.functional
def test_single_kernel_shared_op_interleave_w2(dist_test):
    dist_test(run_single_kernel_shared_op_interleave_case, world_size=2)


@pytest.mark.dist
@pytest.mark.functional
def test_single_kernel_situglu_autograd_downdirect_w2(dist_test):
    dist_test(
        run_single_kernel_situglu_autograd_case, world_size=2,
        args=(True,),
    )


































# TODO: future work — when an all-directions session is introduced, finish and
# fully clean forward before starting backward; do not reuse operator, peer
# memory, or ACLSHMEM heap.  Each parameterized node currently owns an isolated
# lifecycle.
