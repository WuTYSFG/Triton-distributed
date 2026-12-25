# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Check and time BF16 CCU MoE dispatch against Torch/HCCL on Ascend 950.

    torchrun --standalone --nproc-per-node=2 moe-dispatch-ccu.py --mode both --case random

Set MOE_N_LIST, MOE_TOPK_LIST, MOE_NLE_LIST, MOE_D and MOE_ROUTE_MODES
to select the same cases as moe-dispatch-udma.py.
"""

import gc
import os
import random

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from prof import (
    _resolve_counts,
    check_all_ranks_close,
    load_tutorial,
    perf_enabled,
    prof,
    prof_report_max_rank,
    run_options,
    select_cases,
)
from triton.language.extra.ccu import CcuContext

WARMUP, ITERS = _resolve_counts(
    int(os.environ.get("MOE_PROFILE_WARMUP", "5")),
    int(os.environ.get("MOE_PROFILE_ITERS", "50")),
)
SEED = int(os.environ.get("MOE_ROUTE_SEED", "2026"))
_DEFAULT_N_LIST = [n + offset for n in (2048, 4096, 8192, 16384, 32768) for offset in (-1, 0)]


def _cases():
    def values(name, default):
        return [int(x) for x in os.environ.get(name, default).split(",") if x]

    return [
        (mode.strip(), n, k, e, d)
        for mode in os.environ.get("MOE_ROUTE_MODES", "random").split(",")
        if mode.strip()
        for n in values("MOE_N_LIST", ",".join(map(str, _DEFAULT_N_LIST)))
        for k in values("MOE_TOPK_LIST", "8")
        for e in values("MOE_NLE_LIST", "40,160")
        for d in values("MOE_D", "4096,12288")
    ]


def make_routing(n, k, total_experts, mode, rank):
    """Match the per-rank RNG stream of the UDMA Dispatch test."""
    rng = random.Random(SEED + rank)
    if mode == "hot":
        return torch.zeros((n, k), dtype=torch.int64)
    experts = list(range(total_experts))
    rows = []
    for _ in range(n):
        if mode == "random":
            row = rng.sample(experts, k)
            # UDMA draws a drop decision for every choice even at drop_ratio=0.
            for _ in range(k):
                rng.random()
        elif mode == "skewed":
            row = [0] + rng.sample(experts[1:], k - 1)
            rng.shuffle(row)
        else:
            raise ValueError(f"Unsupported route_mode: {mode}")
        rows.append(row)
    return torch.tensor(rows, dtype=torch.int64)


def torch_golden_dispatch(splits_cpu, incoming_cpu, x, scatter, world, experts):
    """Expand, permute and exchange the tokens, then restore expert-major order."""
    repeated = x.unsqueeze(1).repeat(1, scatter.shape[1], 1).view(-1, x.shape[-1])
    packed = torch.empty_like(repeated)
    packed[scatter.flatten()] = repeated
    received = x.new_empty((int(incoming_cpu.sum()), x.shape[-1]))
    work = dist.all_to_all_single(
        received,
        packed,
        output_split_sizes=incoming_cpu.reshape(world, -1).sum(-1).tolist(),
        input_split_sizes=splits_cpu.reshape(world, -1).sum(-1).tolist(),
        async_op=True,
    )
    work.wait()
    buckets = torch.split(received, incoming_cpu.tolist())
    return torch.cat([buckets[src * experts + e] for e in range(experts) for src in range(world)])


def run_case(tut, case, rank, world):
    mode, n, k, e, d = case
    torch.manual_seed(SEED + rank)
    generator = torch.Generator(device="cpu").manual_seed(1000 + rank)
    x = torch.randn(n, d, dtype=torch.float32, generator=generator).bfloat16().npu()
    choices = make_routing(n, k, world * e, mode, rank).flatten()
    splits_cpu = torch.bincount(choices, minlength=world * e).int()
    scatter = torch.empty_like(choices)
    scatter[choices.argsort(stable=True)] = torch.arange(n * k)
    scatter = scatter.view(n, k).npu()
    splits = splits_cpu.npu()
    incoming = torch.empty_like(splits)
    dist.all_to_all_single(incoming, splits)
    incoming_cpu = incoming.cpu()
    out = x.new_full((int(incoming_cpu.sum()), d), float("nan"))
    ctx = tut.MoeContext(n, k, d, e)

    @prof(label="moe_dispatch_golden", warmup=WARMUP, iters=ITERS)
    def run_golden():
        return torch_golden_dispatch(splits_cpu, incoming_cpu, x, scatter, world, e)

    @prof(label="moe_dispatch_ccu", warmup=WARMUP, iters=ITERS)
    def run_candidate():
        return tut.launch_dispatch(ctx, x, scatter, splits, incoming, out)

    expected = run_golden()
    actual = run_candidate()
    desc = f"route={mode} n={n} d={d} topk={k} local_experts={e} ranks={world}"
    stats = prof_report_max_rank(run_golden, run_candidate, desc, engine="ccu", kernel="single")
    check_all_ranks_close(actual, expected, rtol=0, atol=0, context=f"Dispatch {desc}")
    return stats


def main():
    run_options(strict=True, description=__doc__)
    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    if "950" not in torch.npu.get_device_name(local_rank):
        if local_rank == 0:
            print("[SKIP] CCU requires Ascend 950")
        return
    dist.init_process_group("hccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        tut = load_tutorial("moe-dispatch-ccu")
        cases = select_cases(_cases())
        if not cases or any(min(case[1:]) <= 0 for case in cases):
            raise ValueError("expected at least one valid MoE shape with positive dimensions")
        if rank == 0:
            print(f"[START] CCU MoE dispatch sweep ({len(cases)} cases), ranks={world}, dtype=bfloat16")
            if perf_enabled():
                print(f"[PERF CONFIG] warmup={WARMUP}, iters={ITERS}", flush=True)
        ctx = CcuContext.get()
        results = []
        for i, case in enumerate(cases, 1):
            dist.barrier()
            if rank == 0:
                mode, n, k, e, d = case
                print(
                    f"Case {i}/{len(cases)}: route={mode}, N={n}, K={k}, E={e}, D={d}, "
                    "timing_boundary=common_inputs_full_recipe",
                    flush=True,
                )
            stats = run_case(tut, case, rank, world)
            if stats is not None:
                results.append(stats)
            ctx.clear_caches()
            gc.collect()
            torch.npu.empty_cache()
        if rank == 0:
            if results:
                means, medians = zip(*results)
                print(
                    f"[PERF SUMMARY] kernel=single, metric=npu_event, cases={len(results)}, "
                    f"arithmetic_mean_speedup={sum(means) / len(means):.3f}x, "
                    f"arithmetic_mean_median_speedup={sum(medians) / len(medians):.3f}x",
                    flush=True,
                )
            print(f"[SUCCESS] All {len(cases)} CCU MoE dispatch cases completed.", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
