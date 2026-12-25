# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Check and time BF16 CCU MoE combine against Torch/HCCL on Ascend 950.

    torchrun --standalone --nproc-per-node=2 moe-combine-ccu.py --mode both --case random

Set MOE_N_LIST, MOE_TOPK_LIST, MOE_NLE_LIST, MOE_D and MOE_ROUTE_MODES
to select the same cases as moe-combine-udma.py.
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
_DEFAULT_N_LIST = [n + offset for n in (2048, 4096, 8192, 16384, 32768) for offset in range(-8, 1)]


def _cases(world):
    def values(name, default):
        return [int(x) for x in os.environ.get(name, default).split(",") if x]

    return [
        (mode.strip(), n, k, e, d)
        for mode in os.environ.get("MOE_ROUTE_MODES", "random").split(",")
        if mode.strip()
        for n in values("MOE_N_LIST", ",".join(map(str, _DEFAULT_N_LIST)))
        for k in values("MOE_TOPK_LIST", "8")
        for e in values("MOE_NLE_LIST", "40,160")
        for d in values("MOE_D", "1536")
        if k <= world * e
    ]


def make_routing(n, k, total_experts, mode, rank):
    """Combine's hot routing always selects expert 0 and keeps the other choices distinct."""
    rng = random.Random(SEED + rank)
    rows = []
    for _ in range(n):
        if mode == "hot":
            remaining = list(range(1, total_experts))
            rng.shuffle(remaining)
            row = [0] + remaining[: k - 1]
        elif mode == "random":
            row = rng.sample(range(total_experts), k)
        else:
            raise ValueError(f"Unsupported route_mode: {mode}")
        rows.append(row)
    return torch.tensor(rows, dtype=torch.int64)


def torch_golden_combine(splits_cpu, incoming_cpu, send, scatter, world, experts):
    """Run the UDMA test's full Torch/HCCL reference, including the scatter mask."""
    counts = incoming_cpu.reshape(world, experts).t().flatten()
    buckets = torch.split(send, counts.tolist())
    packed = torch.cat([buckets[e * world + src] for src in range(world) for e in range(experts)])
    returned = send.new_empty((int(splits_cpu.sum()), send.shape[-1]))
    dist.all_to_all_single(
        returned,
        packed,
        output_split_sizes=splits_cpu.reshape(world, -1).sum(-1).tolist(),
        input_split_sizes=incoming_cpu.reshape(world, -1).sum(-1).tolist(),
    )
    valid = (scatter >= 0) & (scatter < scatter.numel())
    safe = torch.where(valid, scatter, torch.zeros_like(scatter))
    values = returned[safe.flatten()].reshape(*scatter.shape, -1)
    return (values * valid.unsqueeze(-1).to(values.dtype)).sum(1)


def run_case(tut, case, rank, world):
    mode, n, k, e, d = case
    choices = make_routing(n, k, world * e, mode, rank).flatten()
    splits_cpu = torch.bincount(choices, minlength=world * e).int()
    scatter = torch.empty_like(choices)
    scatter[choices.argsort(stable=True)] = torch.arange(n * k)
    scatter = scatter.view(n, k).npu()
    splits = splits_cpu.npu()
    gathered = [torch.empty_like(splits) for _ in range(world)]
    dist.all_gather(gathered, splits)
    incoming = torch.stack(gathered).view(world, world, e)[:, rank, :].contiguous().flatten()
    incoming_cpu = incoming.cpu()
    rows = int(incoming_cpu.sum())
    torch.manual_seed(SEED + rank)
    send = torch.randn((rows, d), dtype=torch.bfloat16).npu()
    out = send.new_full((n, d), float("nan"))
    ctx = tut.MoeContext(n, k, d, e, send_rows=rows)

    @prof(label="moe_combine_golden", warmup=WARMUP, iters=ITERS)
    def run_golden():
        return torch_golden_combine(splits_cpu, incoming_cpu, send, scatter, world, e)

    @prof(label="moe_combine_ccu", warmup=WARMUP, iters=ITERS)
    def run_candidate():
        return tut.launch_combine(ctx, send, scatter, splits, incoming, out)

    expected = run_golden()
    actual = run_candidate()
    desc = f"route={mode} n={n} d={d} topk={k} local_experts={e} ranks={world}"
    stats = prof_report_max_rank(run_golden, run_candidate, desc, engine="ccu")
    check_all_ranks_close(actual, expected, rtol=1e-3, atol=1e-3, context=f"Combine {desc}")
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
        tut = load_tutorial("moe-combine-ccu")
        cases = select_cases(_cases(world))
        if not cases or any(min(case[1:]) <= 0 for case in cases):
            raise ValueError("expected at least one valid MoE shape with positive dimensions")
        if rank == 0:
            print(f"[START] CCU MoE combine sweep ({len(cases)} cases), ranks={world}, dtype=bfloat16")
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
                    f"[PERF SUMMARY] metric=npu_event, cases={len(results)}, "
                    f"arithmetic_mean_speedup={sum(means) / len(means):.3f}x, "
                    f"arithmetic_mean_median_speedup={sum(medians) / len(medians):.3f}x",
                    flush=True,
                )
            print(f"[SUCCESS] All {len(cases)} CCU MoE combine cases completed.", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
