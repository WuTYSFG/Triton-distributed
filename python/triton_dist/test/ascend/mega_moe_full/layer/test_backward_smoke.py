"""Small single-forward + single-backward numerical smoke matrix.

Run on an NPU host:
  pytest -q tests/layer/test_backward_smoke.py -k w2
  pytest -q tests/layer/test_backward_smoke.py -k 'w4 or w8'

The independent Torch/HCCL reference owns its routing and saved tables. Every
case checks forward output and all five backward gradients. Launch recording
asserts the requested paths actually ran; requesting UDMA and silently falling
back to store is not a pass. No performance claims are made by these tests.
"""
import os
from dataclasses import dataclass
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from triton_dist.test.ascend.mega_moe_full.reference.baselines import (
    _compare_full_output,
    backward_torch_baseline,
    make_down_weights,
    make_gate_up_weights,
    make_routing_weights,
    moe_forward,
)
from triton_dist.test.ascend.mega_moe_full._numeric import GRAD_ATOL, GRAD_RTOL, OUTPUT_ATOL, OUTPUT_RTOL
from triton_dist.test.ascend.mega_moe_full import _moe_dist_testkit as kit
from triton_dist.function.ascend.mega_moe import FusedMoEForward, MoEForwardConfig, pack_gate_up_weights
from triton_dist.function.ascend.mega_moe.ops.function import MegaMoEFunction
from triton_dist.function.ascend.mega_moe.runtime.backward_config import (
    DEFAULT_GRAD_PULL_BUFFER_DEPTH,
)
from triton_dist.function.ascend.mega_moe.runtime.device import device_str, resolve_local_device
from triton_dist.test.ascend.mega_moe_full.reference.moonep_planning import plan_moonep_b0_b3
from triton_dist.kernels.ascend.mega_moe.common import device_utils


@dataclass(frozen=True)
class BackwardSmokeCase:
    name: str
    world: int = 2
    tokens: int = 65
    hidden: int = 256
    ffn: int = 256
    experts: int = 32
    topk: int = 4
    routing: str = "hot"
    moonep: bool = True
    transports: tuple = ("udma", "udma", "udma")
    fc1_recompute: bool = False
    activation: str = "swiglu"
    block_m: int = 128
    steps: int = 1
    interleave: bool = False
    checkpoint: bool = False
    zero_dy: bool = False
    zero_routing_weights: bool = False
    strided_dy: bool = False
    extra_env: tuple = ()


STORE = ("store", "store", "store")
BACKWARD_SMOKE_CASES = (
    BackwardSmokeCase("w2-local-t1-k1", tokens=1, topk=1, routing="local", transports=STORE),
    BackwardSmokeCase("w2-balanced-t64", tokens=64, routing="balanced"),
    BackwardSmokeCase("w2-cross-t63-k3", tokens=63, topk=3, routing="cross", transports=STORE),
    BackwardSmokeCase("w2-hot-t65"),
    BackwardSmokeCase("w2-hot-t65-all-store", transports=STORE),
    BackwardSmokeCase("w2-hot-t65-recompute", fc1_recompute=True, transports=STORE),
    BackwardSmokeCase("w2-grad-udma", extra_env=(
        ("MOE_MEGA_GRAD_TRANSPORT", "udma"),
    )),
    BackwardSmokeCase("w2-situ-t129-k8-bm256", tokens=129, hidden=512, topk=8,
                      activation="situglu", block_m=256),
    BackwardSmokeCase("w2-e128-t65-k8", experts=128, topk=8),
    BackwardSmokeCase("w2-empty-recv-rank", routing="collapsed", topk=1,
                      moonep=False, transports=STORE),
    BackwardSmokeCase("w2-zero-dy", zero_dy=True),
    BackwardSmokeCase("w2-zero-route-weights-k3", topk=3, zero_routing_weights=True),
    BackwardSmokeCase("w2-duplicate-k3-strided-dy", topk=3, routing="duplicate", strided_dy=True),
    BackwardSmokeCase("w2-plan-churn", routing="churn", steps=3),
    BackwardSmokeCase("w2-interleaved-layers", routing="churn", steps=3, interleave=True),
    BackwardSmokeCase("w2-checkpoint-replay", steps=2, interleave=True, checkpoint=True),
    BackwardSmokeCase("w4-hot-t65", world=4),
    BackwardSmokeCase("w8-hot-t65", world=8),
)


def smoke_routes(case, rank, step):
    """Deterministic logical expert ids independent of the production planner."""
    epr = case.experts // case.world
    mode = case.routing
    if mode == "churn":
        mode = "balanced" if step % 3 == 1 else "hot"
    hot = (step % case.world) * epr
    routes = []
    for token in range(case.tokens):
        row = []
        for slot in range(case.topk):
            if mode == "local":
                expert = rank * epr + (token + slot) % epr
            elif mode == "cross":
                expert = ((rank + 1) % case.world) * epr + (token + slot) % epr
            elif mode == "balanced":
                owner = (rank + token * case.topk + slot) % case.world
                expert = owner * epr + (token * case.topk + slot + rank * 7) % epr
            elif mode == "collapsed":
                expert = hot
            elif mode in ("hot", "duplicate"):
                expert = hot if slot < (2 if mode == "duplicate" else 1) else (
                    hot + (token * case.topk + slot + rank * 7) % epr)
            else:
                raise ValueError(f"unknown route pattern: {mode}")
            row.append(expert)
        routes.append(row)
    return routes


def smoke_environment(case):
    """Pin correctness paths instead of inheriting a profiling/bisect setup."""
    if len(set(case.transports)) != 1:
        raise ValueError("smoke transports must use one unified token transport")
    env = {
        "MOE_SAVED_RECOMPUTE": "1",
        "MEGAMOE_BWD_FC1_RECOMPUTE": str(int(case.fc1_recompute)),
        "MOE_MEGA_REPREFETCH": "1",
        "MOE_MEGA_REPREFETCH_FUSED": "1",
        "MOE_BWD_PREFETCH_SCHEDULE": "external_prepare",
        "MOE_MEGA_GRAD_TRANSPORT": "udma_pull",
        "MOE_MEGA_TOKEN_TRANSPORT": case.transports[0],
        "MOE_COMBINE_GEMM_BM": str(case.block_m),
        "MOE_COMBINE_GEMM_BN": "128",
    }
    env.update(case.extra_env)
    return env


class _RecordLaunch:
    """Observe real constexpr arguments, without retaining tensor arguments."""
    def __init__(self, kernel, records):
        self.kernel, self.records = kernel, records

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def run(*args, **kwargs):
            self.records.append({key: kwargs[key] for key in (
                "DISPATCH_UDMA", "REDISPATCH_UDMA", "RETURN_UDMA", "FC1_RECOMPUTE",
                "COMPACT_METADATA", "BUILD_TILE_METADATA", "GRAD_REDUCE",
                "GRAD_UDMA", "GRAD_PULL", "GRAD_PULL_BUFFER_DEPTH",
                "EARLY_DOWN_PULL", "GRAD_WAVE_PULL", "X_READY_PIPELINE",
                "REPREFETCH_FUSED")})
            return launch(*args, **kwargs)
        return run


def _check_tensor(errors, name, actual, expected, *, forward=False):
    try:
        assert actual is not None, "gradient is missing"
        assert bool(torch.isfinite(actual).all()), "non-finite result"
        assert bool(torch.isfinite(expected).all()), "non-finite reference"
        torch.testing.assert_close(
            actual.float(), expected.float(),
            rtol=OUTPUT_RTOL if forward else GRAD_RTOL,
            atol=OUTPUT_ATOL if forward else GRAD_ATOL)
    except AssertionError as error:
        errors.append(f"{name}: {error}")


def check_forward_output(actual, expected, label, rank, device, ep_group):
    return _compare_full_output(actual, expected, label, rank, device, ep_group)


def check_backward_gradients(actual, step, ffn, *, zero_dy=False,
                             zero_routing_weights=False):
    errors = []
    if actual["grad_routing_weights"].dtype != torch.float32:
        errors.append("routing gradient lost FP32 dtype")
    for key, value in actual.items():
        _check_tensor(errors, key, value, step["golden"][key])
        must_be_zero = zero_dy or (zero_routing_weights and key != "grad_routing_weights")
        if must_be_zero and bool(torch.count_nonzero(value)):
            errors.append(f"{key}: expected exact zeros")
        if key in ("grad_fc1_1", "grad_fc1_2", "grad_fc2"):
            if bool(torch.count_nonzero(value[step["unused"]])):
                errors.append(f"{key}: unused expert has a gradient")
    if not zero_dy and not bool(torch.count_nonzero(step["golden"]["grad_routing_weights"])):
        errors.append("vacuous all-zero reference")
    return errors


def direct_gradient_dict(grads, ffn):
    gate_up = grads.get("grad_gate_up_packed")
    if gate_up is None:
        gate_up = torch.cat(
            (grads["grad_fc1_1"], grads["grad_fc1_2"]), dim=1).transpose(1, 2)
    return dict(
        grad_hidden=grads["grad_hidden"],
        grad_routing_weights=grads["grad_routing_weights"],
        grad_fc1_1=gate_up[:, :, :ffn].transpose(1, 2),
        grad_fc1_2=gate_up[:, :, ffn:].transpose(1, 2),
        grad_fc2=grads["grad_fc2"],
    )


def _prepare_steps(case, rank, device):
    gate, up = make_gate_up_weights(case.experts, case.hidden, case.ffn, case.world,
                                    rank, torch.bfloat16, device)
    down = make_down_weights(case.experts, case.hidden, case.ffn, case.world,
                            rank, torch.bfloat16, device)
    steps = []
    for index in range(case.steps):
        all_routes = [smoke_routes(case, r, index) for r in range(case.world)]
        counts = torch.tensor([
            [sum(e == expert for row in source for e in row) for expert in range(case.experts)]
            for source in all_routes], dtype=torch.int64)
        has_replicas = False
        if case.moonep:
            plan = plan_moonep_b0_b3(counts)
            has_replicas = bool((plan.experts_to_copy >= 0).any())
            mode = case.routing
            if mode == "churn":
                mode = "balanced" if index % 3 == 1 else "hot"
            assert has_replicas == (mode in ("hot", "duplicate", "collapsed")), (
                f"{case.name}: routing did not exercise the intended replica regime")
        torch.manual_seed(2303 + rank * 100 + index)
        hidden = torch.randn(case.tokens, case.hidden, dtype=torch.bfloat16, device=device) * 0.5
        routing = make_routing_weights(case.tokens, case.topk, device, seed=3304 + rank * 100 + index)
        if case.zero_routing_weights:
            routing.zero_()
        if case.strided_dy:
            dy = torch.randn(case.tokens, 2 * case.hidden, dtype=torch.bfloat16, device=device)[:, ::2]
            assert not dy.is_contiguous()
        else:
            dy = torch.randn_like(hidden)
        if case.zero_dy:
            dy.zero_()
        selected = torch.tensor(all_routes[rank], dtype=torch.int32, device=device)
        # Distinct weights in each layer/iteration expose stale replica data.
        scale = 1.0 - 0.125 * index
        gu = pack_gate_up_weights(gate * scale, up * scale)
        dn = down * (scale * scale)
        with torch.no_grad():
            reference, saved = moe_forward(
                hidden, routing, selected, gate * scale, up * scale, dn,
                dist.group.WORLD, case.topk, return_saved=True,
                activation=case.activation, situ_beta=4.0, situ_linear_beta=25.0)
            golden = backward_torch_baseline(saved, dy)
        epr = case.experts // case.world
        unused = (counts.sum(0)[rank * epr:(rank + 1) * epr] == 0).nonzero().flatten().to(device)
        steps.append(dict(hidden=hidden, routing=routing, selected=selected, gu=gu, down=dn,
                          dy=dy, reference=reference, golden=golden, unused=unused,
                          replicas=has_replicas))
    return steps


def _run_backward_smoke(rank, world, case):
    from triton_dist.kernels.ascend.mega_moe import fused_backward
    from triton_dist.function.ascend.mega_moe.ops import _enrich_backward_saved as adapter

    assert world == case.world
    device = device_str(resolve_local_device(rank))
    errors, launches, contracts = [], [], []
    environment = smoke_environment(case)
    with patch.dict(os.environ, environment):
        steps = _prepare_steps(case, rank, device)
        torch.npu.synchronize()
        dist.barrier()
        with kit.aclshmem_session(rank, world, kit.get_ash_size_bytes(2), enable_udma=True):
            # First symmetric allocation, with padding for the non-MoonEP
            # all-hot rank too (M + largest expert <= 2 * global routes).
            peer_mem = kit.make_moonep_backward_peer_mem(
                2 * case.tokens * case.topk * world, case.tokens * case.topk,
                case.hidden, torch.bfloat16, rank, dist.group.WORLD)
            op = None
            try:
                op = FusedMoEForward(
                    dist.group.WORLD, max_tokens_per_rank=case.tokens, hidden_size=case.hidden,
                    top_k=case.topk, num_experts=case.experts,
                    config=MoEForwardConfig(
                        enable_moonep=case.moonep,
                        receive_capacity_factor=float(world), activation=case.activation,
                        situ_beta=4.0, situ_linear_beta=25.0,
                        fc1_gemm_block_size_m=128, fc1_gemm_block_size_n=128,
                        fc2_combine_block_size_m=128, fc2_gemm_block_size_n=128))
                state = None
                original_enrich = adapter.enrich_backward_saved

                def record_contract(*args, **kwargs):
                    saved = original_enrich(*args, **kwargs)
                    contracts.append(dict(
                        compact=bool(saved.get("_mega_metadata_reuse")),
                        legacy=all(key in saved for key in ("local_sort_idxs", "inv_local")),
                        reused_offsets=saved["split_size_cum_per_expert"] is saved["recv_expert_offsets"],
                        saved_fc1="fc1_output" in saved))
                    return saved

                def forward(step):
                    leaves = tuple(step[key].detach().clone().requires_grad_()
                                   for key in ("hidden", "routing", "gu", "down"))

                    def apply(hidden, routing, gu, down):
                        return MegaMoEFunction.apply(op, hidden, routing, step["selected"],
                                                     gu, down, peer_mem, state)

                    output = checkpoint(apply, *leaves, use_reentrant=False) if case.checkpoint else apply(*leaves)
                    return output, leaves

                def backward(index, output, leaves):
                    step = steps[index]
                    output.backward(step["dy"])
                    torch.npu.synchronize()
                    if any(leaf.grad is None for leaf in leaves):
                        errors.append(f"step {index}: missing autograd leaf gradient")
                        return
                    dh, dr, dgu, dd = (leaf.grad for leaf in leaves)
                    actual = dict(grad_hidden=dh, grad_routing_weights=dr,
                                  grad_fc1_1=dgu[:, :, :case.ffn].transpose(1, 2),
                                  grad_fc1_2=dgu[:, :, case.ffn:].transpose(1, 2), grad_fc2=dd)
                    errors.extend(f"step {index}: {error}" for error in check_backward_gradients(
                        actual, step, case.ffn, zero_dy=case.zero_dy,
                        zero_routing_weights=case.zero_routing_weights))

                with patch.object(adapter, "enrich_backward_saved", record_contract), patch.object(
                    fused_backward, "kernel_moe_backward_mega_recompute",
                    _RecordLaunch(fused_backward.kernel_moe_backward_mega_recompute, launches)
                ), patch.object(op, "forward", wraps=op.forward) as observed_forward:
                    pending = []
                    for index, step in enumerate(steps):
                        output, leaves = forward(step)
                        _check_tensor(errors, f"step {index}/forward", output, step["reference"], forward=True)
                        if case.interleave:
                            pending.append((index, output, leaves))
                        else:
                            backward(index, output, leaves)
                    for index, output, leaves in reversed(pending):
                        backward(index, output, leaves)
                    if case.checkpoint and observed_forward.call_count < 2 * case.steps:
                        errors.append("checkpoint did not replay every forward")

                compact = case.moonep
                grad_mode = environment["MOE_MEGA_GRAD_TRANSPORT"]
                grad_pull = case.moonep and grad_mode == "udma_pull"
                early_pull = grad_pull
                expected_flags = dict(
                    DISPATCH_UDMA=case.transports[0] == "udma",
                    REDISPATCH_UDMA=case.transports[1] == "udma",
                    RETURN_UDMA=case.transports[2] == "udma",
                    FC1_RECOMPUTE=case.fc1_recompute, COMPACT_METADATA=compact,
                    BUILD_TILE_METADATA=compact, GRAD_REDUCE=case.moonep,
                    GRAD_UDMA=case.moonep and grad_mode == "udma",
                    GRAD_PULL=grad_pull,
                    GRAD_PULL_BUFFER_DEPTH=(
                        DEFAULT_GRAD_PULL_BUFFER_DEPTH if grad_pull else 1),
                    EARLY_DOWN_PULL=early_pull,
                    GRAD_WAVE_PULL=early_pull,
                    X_READY_PIPELINE=False)
                ordered_steps = reversed(steps) if case.interleave else steps
                expected_launches = [dict(
                    expected_flags,
                    REPREFETCH_FUSED=step["replicas"])
                    for step in ordered_steps]
                if launches != expected_launches:
                    errors.append(f"wrong mega launches: expected {expected_launches}, got {launches}")
                expected_contract = dict(compact=compact, legacy=not compact,
                                         reused_offsets=compact, saved_fc1=not case.fc1_recompute)
                if len(contracts) != case.steps or any(record != expected_contract for record in contracts):
                    errors.append(f"wrong saved contracts: expected {expected_contract}, got {contracts}")
                epoch = op._backward_workspace.entries.get("_bwd_tile_signal_epoch", 1)
                if epoch < case.steps:
                    errors.append(f"backward signal epoch did not advance: {epoch}")
                # All ranks finish numerical checks before any one raises.
                for error in errors:
                    print(f"[{case.name} rank={rank}] {error}", flush=True)
                ok = torch.tensor([not errors], dtype=torch.int32, device=device)
                dist.all_reduce(ok, op=dist.ReduceOp.MIN)
                assert bool(ok.item()), f"{case.name}: backward smoke failed; see per-rank diagnostics"
                if rank == 0:
                    print(f"[{case.name}] PASS: output + 5 gradients, {len(launches)} mega launches, "
                          f"replicas={[step['replicas'] for step in steps]}, flags={expected_flags}", flush=True)
            finally:
                torch.npu.synchronize()
                if op is not None:
                    op.finalize()
                kit.ash.aclshmem_free_tensor(peer_mem)


@pytest.mark.dist
@pytest.mark.npu
@pytest.mark.functional
@pytest.mark.backward
@pytest.mark.smoke
@pytest.mark.parametrize("case", BACKWARD_SMOKE_CASES, ids=lambda case: case.name)
def test_backward_smoke(dist_test, case):
    if kit.torch_npu is None or kit.ash is None:
        pytest.skip("requires NPU and ACLSHMEM")
    if case.transports[2] == "udma" and not str(device_utils().get_arch()).startswith(
            ("Ascend950DT", "Ascend950PR")):
        pytest.skip("gradient-return UDMA requires Ascend950DT or Ascend950PR; use the store cases")
    dist_test(_run_backward_smoke, world_size=case.world, args=(case,))
