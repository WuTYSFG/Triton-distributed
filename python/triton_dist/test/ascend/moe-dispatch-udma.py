# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Verify/profile the single resident Ascend UDMA MoE dispatch kernel.

Examples (four ranks):
    torchrun --standalone --nproc-per-node=4 moe-dispatch-udma.py --mode verify
    torchrun --standalone --nproc-per-node=4 moe-dispatch-udma.py --mode both

For a multi-QP run, set QP_NUM=3, MOE_COMM_TILE_ROWS=32 and NODES_PER_FRAME to
the physical nodes per cabinet; torchrun supplies LOCAL_WORLD_SIZE. To exercise
all three tier schedules locally, use 8 logical ranks with MOE_RANKS_PER_NODE=2
and NODES_PER_FRAME=2 (this does not measure cross-cabinet bandwidth).
"""

import os
import math
import random

import shmem as ash
import torch
import torch.distributed as dist

from prof import (
    distributed_max_times,
    load_tutorial,
    perf_enabled,
    prof,
    run_options,
    select_cases,
    timing_stats,
    verify_enabled,
)

from utils import ACLSHMEM_MAX_LOCAL_SIZE, SHMEM_PAGE_SIZE

WARMUP = int(
    os.environ.get("MOE_PROFILE_WARMUP", os.environ.get("ASCEND_PROFILE_WARMUP", "5"))
)
ITERS = int(
    os.environ.get("MOE_PROFILE_ITERS", os.environ.get("ASCEND_PROFILE_ITERS", "50"))
)

if WARMUP < 0:
    raise ValueError(f"MOE_PROFILE_WARMUP must be >= 0, got {WARMUP}")
if ITERS <= 0:
    raise ValueError(f"MOE_PROFILE_ITERS must be > 0, got {ITERS}")


GREEN = "\033[92m"
RESET = "\033[0m"
BOLD = "\033[1m"
_DEFAULT_N_LIST = [
    n + offset for n in (2048, 4096, 8192, 16384, 32768) for offset in range(-1, 1)
]


def _cases():
    def values(name, default):
        return [
            int(value) for value in os.environ.get(name, default).split(",") if value
        ]

    return [
        (route.strip(), n, k, e, d)
        for route in os.environ.get("MOE_ROUTE_MODES", "random").split(",")
        if route.strip()
        for n in values("MOE_N_LIST", ",".join(map(str, _DEFAULT_N_LIST)))
        for k in values("MOE_TOPK_LIST", "8")
        for e in values("MOE_NLE_LIST", "40,160")
        for d in values("MOE_D", "4096,12288")
    ]


def _init_aclshmem(tutorial, cases):
    r = dist.get_world_size()
    tokens = max(n * k for _, n, k, _, _ in cases)
    d = max(d for _, _, _, _, d in cases)
    if any(route != "random" for route, *_ in cases):
        per_source = tokens
    else:
        mean = tokens / r
        sigma = math.sqrt(max(1.0, mean * (1.0 - 1.0 / r)))
        per_source = math.ceil(mean + 6.0 * sigma) + 1
    depth = min(tutorial.STAGE_DEPTH, (per_source + tutorial.TILE - 1) // tutorial.TILE)
    cores = tutorial.driver.active.utils.get_aivector_core_num()
    signals = r + 2 * r * depth + 2 * cores * tutorial.DEPTH
    required = r * (per_source + depth * tutorial.TILE) * d * 2
    required += signals * tutorial.SLOT.value * 8 + 4 * SHMEM_PAGE_SIZE
    override = os.environ.get("MOE_ASH_SIZE_GB")
    heap_bytes = int(override) * 2**30 if override is not None else required
    heap_bytes = -(-heap_bytes // SHMEM_PAGE_SIZE) * SHMEM_PAGE_SIZE
    if heap_bytes > ACLSHMEM_MAX_LOCAL_SIZE:
        raise ValueError(
            "symmetric heap exceeds the 40 GiB limit; reduce the test shapes"
        )
    tutorial.init_dispatch_shmem(dist.get_rank(), r, heap_bytes)


def generate_random_exp_indices(token_num, total_num_experts, topk, drop_ratio=0.0):
    """Generate random expert routing indices, mirroring NVIDIA test_ep_ll_a2a.py.

    Returns (token_num, topk) int64 tensor on CPU.
    """
    exp_indices = []
    exp_list = list(range(total_num_experts))
    for tid in range(token_num):
        top_selected = random.sample(exp_list, topk)
        for i, _ in enumerate(top_selected):
            if random.uniform(0, 1) < drop_ratio:
                top_selected[i] = total_num_experts  # dropped token sentinel
        exp_indices.append(top_selected)
    return torch.tensor(exp_indices, dtype=torch.int64)


def generate_hot_exp_indices(token_num, total_num_experts, topk, target_expert=0):
    """Route every choice to one global expert to stress a single hot bucket."""
    target_expert = int(target_expert) % total_num_experts
    return torch.full((token_num, topk), target_expert, dtype=torch.int64)


def generate_skewed_exp_indices(token_num, total_num_experts, topk, target_expert=0):
    """Route one choice per token to a hotspot and keep top-k experts unique."""
    if topk > total_num_experts:
        raise ValueError(
            f"topk={topk} cannot be unique with total_num_experts={total_num_experts}"
        )
    target_expert = int(target_expert) % total_num_experts
    other_experts = [
        expert for expert in range(total_num_experts) if expert != target_expert
    ]
    routing = []
    for _ in range(token_num):
        selected = [target_expert]
        selected.extend(random.sample(other_experts, topk - 1))
        random.shuffle(selected)
        routing.append(selected)
    return torch.tensor(routing, dtype=torch.int64)


def _make_data(
    token_num,
    hidden,
    num_experts,
    topk,
    rank,
    route_mode="random",
    dtype=torch.bfloat16,
):
    """Generate a single test case.

    Mirrors NVIDIA test_ep_ll_a2a._make_data.

    Args:
        token_num: number of tokens on this rank (N).
        hidden: hidden dimension (D).
        num_experts: total global experts (= ep_size * num_local_experts).
        topk: number of experts each token is routed to.
        rank: current rank (for seed-offset reproducible data).
        route_mode: "random" for normal random routing, "hot" for one hot bucket.
        dtype: tensor data type.

    Returns:
        mlp_input: (N, D) bf16 tensor on CPU.
        routing: (N, topk) int64 on CPU.
    """
    # Deterministic per-rank seed offset
    gen_in = torch.Generator(device="cpu").manual_seed(1000 + rank)
    mlp_input = torch.randn(
        token_num, hidden, dtype=torch.float32, generator=gen_in
    ).to(dtype)

    if route_mode == "random":
        routing = generate_random_exp_indices(token_num, num_experts, topk)
    elif route_mode == "hot":
        routing = generate_hot_exp_indices(
            token_num, num_experts, topk, target_expert=0
        )
    elif route_mode == "skewed":
        routing = generate_skewed_exp_indices(
            token_num, num_experts, topk, target_expert=0
        )
    else:
        raise ValueError(f"Unsupported route_mode: {route_mode}")

    return mlp_input, routing


def _dispatch_case_stats(splits, tile_rows):
    """Return the largest peer transfer (rows) and total remote puts across all ranks."""
    world_size = dist.get_world_size()
    peer_rows = splits.reshape(world_size, -1).sum(dim=1)
    peer_tiles = (peer_rows + tile_rows - 1) // tile_rows
    peer_tiles[dist.get_rank()] = 0
    local_stats = torch.stack((peer_rows.max(), peer_tiles.sum()))
    stats = [torch.empty_like(local_stats) for _ in range(world_size)]
    dist.all_gather(stats, local_stats)
    maxima, remote_puts = torch.stack(stats).cpu().unbind(dim=1)
    return max(1, int(maxima.max())), int(remote_puts.sum())


def _run_sweep(tutorial, cases, case_executor, verify):
    """Compare single dispatch with Torch/HCCL over the selected shape sweep.

    The optional executor times complete recipes from common input/count tensors.
    Every candidate call rebuilds its metadata inside the resident kernel.
    """
    pe = dist.get_rank()
    local_pe = int(os.environ["LOCAL_RANK"])
    ep_size = dist.get_world_size()
    _init_aclshmem(tutorial, cases)
    try:
        test_cases = cases
        if pe == 0:
            print(
                f"{BOLD}[START]{RESET} Single MoE dispatch sweep ({len(test_cases)} cases) "
                f"on world_size={ep_size}, transport=UDMA, dtype=bfloat16",
                flush=True,
            )
        for case_idx, (route_mode, n, topk, e, hidden_size) in enumerate(test_cases):
            dist.barrier()
            if pe == 0:
                print(
                    f"\n{BOLD}Case {case_idx + 1}/{len(test_cases)}:{RESET} "
                    f"N={n}, topk={topk}, E={e}, D={hidden_size}, ep={ep_size}, route={route_mode}",
                    flush=True,
                )
            # Fixed per-rank route stream makes adjacent N cases comparable.
            random.seed(int(os.environ.get("MOE_ROUTE_SEED", "2026")) + pe)
            torch.manual_seed(int(os.environ.get("MOE_ROUTE_SEED", "2026")) + pe)
            mlp_input, routing = _make_data(
                n, hidden_size, ep_size * e, topk, pe, route_mode
            )
            mlp_input = mlp_input.npu()
            scatter, splits_cpu, splits, incoming = tutorial.prepare_dispatch_routing(
                routing, e, mlp_input.device
            )
            incoming_cpu = incoming.cpu()
            capacity, remote_puts = _dispatch_case_stats(splits, tutorial.TILE)
            total_recv = int(incoming_cpu.sum().item())
            dist.barrier()
            output_base = ash.aclshmem_create_tensor(
                [ep_size * capacity * hidden_size],
                dtype=torch.bfloat16,
                device_id=local_pe,
            )
            context = None
            try:
                out = output_base[: total_recv * hidden_size].view(
                    total_recv, hidden_size
                )
                output_base.fill_(float("nan"))
                context = tutorial.prepare_context(
                    n,
                    topk,
                    hidden_size,
                    ep_size,
                    e,
                    capacity,
                    local_pe,
                    mlp_input.device,
                )
                if pe == 0:
                    print(
                        f"  kernel=single, tile_rows={tutorial.TILE}, ring_depth={tutorial.DEPTH}, "
                        f"stage_depth={context['stage_depth']}, local_tile={tutorial.LOCAL_ROWS}x{context['block_d']}, "
                        f"tier_senders={context['lanes']}, packers={context['producers']}, "
                        f"planned_remote_puts={remote_puts}, "
                        f"sender_plan=in_kernel, timing_boundary=common_inputs_full_recipe",
                        flush=True,
                    )

                def run_golden():
                    return tutorial.torch_golden_dispatch(
                        splits_cpu,
                        incoming_cpu,
                        mlp_input,
                        scatter,
                        ep_size,
                        None,
                        e,
                    )

                def run_candidate():
                    tutorial.launch_dispatch(
                        context,
                        mlp_input,
                        scatter,
                        splits,
                        incoming,
                        output_base,
                        pe,
                        ep_size,
                        e,
                    )

                case_info = {
                    "route": route_mode,
                    "n": n,
                    "d": hidden_size,
                    "topk": topk,
                    "local_experts": e,
                    "ranks": ep_size,
                }
                if case_executor is None:
                    dist.barrier()
                    torch.npu.synchronize()
                    golden = run_golden()
                    torch.npu.synchronize()
                    dist.barrier()
                    run_candidate()
                    torch.npu.synchronize()
                else:
                    golden = case_executor(run_golden, run_candidate, case_info)
                assert golden is not None
                dist.barrier()
                if verify:
                    tutorial.assert_dispatch_matches_golden(golden, out)
            finally:
                if context is not None:
                    tutorial.free_context(context)
                torch.npu.synchronize()
                ash.aclshmem_free_tensor(output_base)
        if pe == 0:
            print(
                f"\n{GREEN}[SUCCESS]{RESET} All {len(test_cases)} single MoE dispatch cases "
                f"{'verified' if verify else 'completed'}.",
                flush=True,
            )
    finally:
        torch.npu.synchronize()
        ash.aclshmem_finialize()


def _make_case_executor(speedups, median_speedups):
    def execute(golden_recipe, candidate_recipe, case):
        timed_golden = prof(
            golden_recipe, label="moe_dispatch_golden", warmup=WARMUP, iters=ITERS
        )
        timed_candidate = prof(
            candidate_recipe,
            label="moe_dispatch_udma_single",
            warmup=WARMUP,
            iters=ITERS,
        )
        golden = timed_golden()
        timed_candidate()
        if not perf_enabled():
            return golden
        golden_stats = timing_stats(distributed_max_times(timed_golden.prof.times_ms))
        candidate_stats = timing_stats(
            distributed_max_times(timed_candidate.prof.times_ms)
        )
        speedup = golden_stats["mean"] / candidate_stats["mean"]
        median_speedup = golden_stats["median"] / candidate_stats["median"]

        if dist.get_rank() == 0:
            speedups.append(speedup)
            median_speedups.append(median_speedup)
            print(
                "  [PERF recipe] kernel=single, metric=npu_event, max-rank mean: "
                f"golden={golden_stats['mean']:.4f} ms, "
                f"udma={candidate_stats['mean']:.4f} ms, "
                f"speedup={speedup:.3f}x; "
                f"median: golden={golden_stats['median']:.4f} ms, "
                f"triton={candidate_stats['median']:.4f} ms, "
                f"speedup={median_speedup:.3f}x; "
                f"range: golden=[{golden_stats['min']:.4f}, "
                f"{golden_stats['max']:.4f}] ms, "
                f"triton=[{candidate_stats['min']:.4f}, "
                f"{candidate_stats['max']:.4f}] ms",
                flush=True,
            )
            print(
                "EVENT_TIMING "
                f"op=moe_dispatch_udma kernel=single route={case['route']} n={case['n']} "
                f"d={case['d']} topk={case['topk']} "
                f"local_experts={case['local_experts']} ranks={case['ranks']} "
                f"golden_ms={golden_stats['mean']:.4f} "
                f"candidate_ms={candidate_stats['mean']:.4f} speedup={speedup:.3f}",
                flush=True,
            )
        return golden

    return execute


def main():
    tutorial = load_tutorial("moe-dispatch-udma")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    try:
        rank = dist.get_rank()
        print(f"[INFO] Rank {rank} of {dist.get_world_size()} initialized", flush=True)
        dist.barrier()
        cases = select_cases(_cases())
        if rank == 0 and perf_enabled():
            print(f"[PERF CONFIG] warmup={WARMUP}, iters={ITERS}", flush=True)
        speedups = []
        median_speedups = []
        _run_sweep(
            tutorial,
            cases,
            _make_case_executor(speedups, median_speedups),
            verify_enabled(),
        )
        if rank == 0 and speedups:
            print(
                f"[PERF SUMMARY] kernel=single, metric=npu_event, cases={len(speedups)}, "
                f"arithmetic_mean_speedup={sum(speedups) / len(speedups):.3f}x, "
                "arithmetic_mean_median_speedup="
                f"{sum(median_speedups) / len(median_speedups):.3f}x",
                flush=True,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    run_options(strict=True, description=__doc__)
    main()
