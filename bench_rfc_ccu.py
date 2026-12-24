# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Paired accuracy + max-rank median NPU Event benchmark for Issue #1 ([RFC]: kernel perf with ccu).

Compares WuTYSFG's 2b3b92e CCU baseline vs Improved CCU v2 across all 4 operators
(MoE Combine, MoE Dispatch, Reverse All-to-All, Transpose All-to-All) using WuTYSFG's exact
specifications, RNG seeds, golden accuracy tolerances, and alternating-round max-rank NPU Event timer.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import random
import statistics
import sys

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from triton.runtime import driver

ROOT = Path(__file__).resolve().parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from triton_dist.ccu import CcuContext  # noqa: E402


def load_tut(name: str):
    path = ROOT / "tutorials" / "ascend" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


COMBINE_SPECS = [
    ("C01", 2043, 1536, 160),
    ("C02", 2046, 1536, 40),
    ("C03", 2046, 1536, 160),
    ("C04", 2048, 1536, 160),
    ("C05", 4091, 1536, 40),
    ("C06", 8184, 1536, 40),
    ("C07", 16378, 1536, 40),
    ("C08", 16379, 1536, 40),
    ("C09", 32762, 1536, 160),
    ("C10", 32764, 1536, 160),
]

DISPATCH_SPECS = [
    ("D01", 2047, 12288, 160),
    ("D02", 2048, 4096, 160),
    ("D03", 4095, 4096, 40),
    ("D04", 4096, 4096, 40),
    ("D05", 4096, 4096, 160),
    ("D06", 8191, 4096, 160),
    ("D07", 16384, 12288, 40),
    ("D08", 16384, 4096, 160),
    ("D09", 32768, 4096, 40),
    ("D10", 32768, 4096, 160),
]

REVERSE_SPECS = [
    ("R01", 2047, 8),
    ("R02", 2047, 24),
    ("R03", 2048, 8),
    ("R04", 2048, 24),
    ("R05", 4095, 8),
    ("R06", 4095, 24),
    ("R07", 4096, 8),
    ("R08", 4096, 24),
    ("R09", 8191, 8),
    ("R10", 8191, 24),
    ("R11", 8192, 8),
    ("R12", 8192, 24),
    ("R13", 32767, 8),
    ("R14", 32767, 24),
    ("R15", 32768, 8),
    ("R16", 32768, 24),
    ("R441", 131068, 3),
    ("R443", 131068, 8),
    ("R446", 131068, 24),
]

TRANSPOSE_SPECS = [
    ("T073", 2047, 3),
    ("T088", 2048, 8),
    ("T178", 4096, 8),
    ("T360", 32768, 16),
    ("T361", 131072, 3),
    ("T362", 131072, 24),
]

WUTYSFG_UDMA_950DT = {
    2: {
        "C01": 1.64922, "C02": 1.56461, "C03": 1.76265, "C04": 1.66968, "C05": 2.15780,
        "C06": 3.45359, "C07": 5.85873, "C08": 5.94139, "C09": 10.81637, "C10": 10.92850,
        "D01": 4.75700, "D02": 1.82144, "D03": 3.53887, "D04": 3.40410, "D05": 3.32374,
        "D06": 6.56631, "D07": 35.78785, "D08": 12.97757, "D09": 26.02973, "D10": 26.06251,
        "R01": 0.35420, "R02": 0.54536, "R03": 0.28472, "R04": 0.49939, "R05": 0.50105,
        "R06": 0.77448, "R07": 0.50530, "R08": 0.71209, "R09": 0.72722, "R10": 1.32482,
        "R11": 0.69135, "R12": 1.19500, "R13": 1.76817, "R14": 4.35859, "R15": 1.80533,
        "R16": 4.35730, "R441": 3.04477, "R443": 6.31721, "R446": 16.98292,
        "T073": 0.26848, "T088": 0.37031, "T178": 0.37854, "T360": 3.01749, "T361": 2.32131, "T362": 16.66349,
    },
    4: {
        "C01": 1.69954, "C02": 1.66537, "C03": 1.65018, "C04": 1.62754, "C05": 2.03530,
        "C06": 2.82798, "C07": 4.05323, "C08": 4.16869, "C09": 7.08087, "C10": 7.00636,
        "D01": 2.78227, "D02": 1.37419, "D03": 2.17489, "D04": 2.12267, "D05": 2.09535,
        "D06": 3.62983, "D07": 18.19238, "D08": 6.70006, "D09": 12.89028, "D10": 12.85900,
        "R01": 0.57915, "R02": 0.75825, "R03": 0.65247, "R04": 0.70388, "R05": 0.76618,
        "R06": 0.98518, "R07": 0.70306, "R08": 0.97936, "R09": 0.85820, "R10": 1.61399,
        "R11": 0.96032, "R12": 1.53659, "R13": 2.02945, "R14": 4.55303, "R15": 2.06490,
        "R16": 4.58457,
        "T073": 0.65215, "T088": 0.62828, "T178": 0.69313, "T360": 3.32073, "T361": 2.59722, "T362": 16.76797,
    },
}


def verify_all_ranks(actual: torch.Tensor, expected: torch.Tensor, rtol: float, atol: float, tag: str):
    ok = torch.ones(1, dtype=torch.int32, device=actual.device)
    err_msg = ""
    try:
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    except AssertionError as exc:
        ok.zero_()
        err_msg = str(exc)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if int(ok.item()) == 0:
        if err_msg:
            print(f"[ACCURACY FAIL] rank={dist.get_rank()} {tag}: {err_msg}", flush=True)
        raise AssertionError(f"Accuracy failed on {tag}")


def measure_round_ms(fn, warmup: int, iters: int) -> float:
    stream = torch.npu.current_stream()
    starts = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    for _ in range(warmup):
        torch.npu.synchronize()
        fn()
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()

    for i in range(iters):
        torch.npu.synchronize()
        starts[i].record(stream)
        fn()
        ends[i].record(stream)
        torch.npu.synchronize()

    local_times = torch.tensor([starts[i].elapsed_time(ends[i]) for i in range(iters)], dtype=torch.float32, device="npu")
    dist.all_reduce(local_times, op=dist.ReduceOp.MAX)
    return float(statistics.median(local_times.cpu().tolist()))


def paired_benchmark(fns: dict[str, callable], rounds: int, warmup: int, iters: int) -> dict[str, float]:
    names = list(fns.keys())
    samples: dict[str, list[float]] = {k: [] for k in names}
    for r in range(rounds):
        order = names[r % len(names):] + names[: r % len(names)]
        for k in order:
            ms = measure_round_ms(fns[k], warmup=warmup, iters=iters)
            samples[k].append(ms)
    return {k: float(statistics.median(v)) for k, v in samples.items()}


def probe_links(ctx: CcuContext, rank: int):
    peer = ctx.ordered_peers[0]
    links = ctx.ext.count_ubc_links(ctx.hccl_comm, rank, peer)
    nbytes = 256 * 1024 * 1024
    src = torch.ones(nbytes // 2, dtype=torch.bfloat16, device="npu")
    dst = torch.zeros(nbytes // 2, dtype=torch.bfloat16, device="npu")
    torch.npu.synchronize()
    sp, st = ctx.tensor_ptr_and_token(src)
    peer_dst = ctx.exchange_tensor_handles(dst)

    # Measure single-peer AND all-peer simultaneous bidirectional UB bandwidth!
    def _b_one(b):
        ev = b.event()
        la = b.local_addr(b.var(st))
        ra = b.remote_addr(b.var(peer_dst[peer][1]))
        b.set_addr(la, b.var(sp))
        b.set_addr(ra, b.var(peer_dst[peer][0]))
        m = b.write_mem(ctx.channels[0], ra, la, b.var(nbytes), ev, 0)
        b.wait_event(ev, m)
        b.barrier_all(ctx.channels)

    def _b_all(b):
        ev = b.event()
        vst = b.var(st)
        vln = b.var(nbytes)
        m = 0
        for pi, pe in enumerate(ctx.ordered_peers):
            la = b.local_addr(vst)
            ra = b.remote_addr(b.var(peer_dst[pe][1]))
            b.set_addr(la, b.var(sp))
            b.set_addr(ra, b.var(peer_dst[pe][0]))
            m |= b.write_mem(ctx.channels[pi], ra, la, vln, ev, pi)
        b.wait_event(ev, m)
        b.barrier_all(ctx.channels)

    bw = {}
    for label, fn, mult in [("1peer", _b_one, 1), ("allpeers", _b_all, ctx.n_peers)]:
        kh = ctx.register_program(f"probe_{label}", fn)
        for _ in range(5):
            ctx.launch(kh, (), flush_host_queue=False)
        ctx.ccu_stream.synchronize()
        dist.barrier()
        e0 = torch.npu.Event(enable_timing=True)
        e1 = torch.npu.Event(enable_timing=True)
        e0.record(ctx.ccu_stream)
        ctx.launch(kh, (), flush_host_queue=True)
        for _ in range(24):
            ctx.launch(kh, (), flush_host_queue=False)
        e1.record(ctx.ccu_stream)
        ctx.ccu_stream.synchronize()
        ms = e0.elapsed_time(e1) / 25.0
        bw[label] = round((mult * nbytes / 1e9) / (ms / 1e3), 2)

    if rank == 0:
        print(
            f"[PROBE] device={torch.npu.get_device_name(0)} world={ctx.world_size} "
            f"aiv_cores={driver.active.utils.get_aivector_core_num()} "
            f"links(total,ubc_ctp)={links} bw_1peer={bw['1peer']} GB/s bw_allpeers_outbound={bw['allpeers']} GB/s",
            flush=True,
        )
    del src, dst
    ctx.clear_caches()
    torch.npu.empty_cache()
    return {"links": links, "bw_gbps": bw}


def make_dispatch_routing(n, k, total_experts, rank, seed=2026):
    rng = random.Random(seed + rank)
    experts = list(range(total_experts))
    rows = []
    for _ in range(n):
        row = rng.sample(experts, k)
        for _ in range(k):
            rng.random()
        rows.append(row)
    return torch.tensor(rows, dtype=torch.int64)


def make_combine_routing(n, k, total_experts, rank, seed=2026):
    rng = random.Random(seed + rank)
    return torch.tensor([rng.sample(range(total_experts), k) for _ in range(n)], dtype=torch.int64)


def summarize_op(name: str, world: int, rows: list[dict], rank: int):
    if rank != 0 or not rows:
        return
    v2_over_base = [r["v2_vs_base"] for r in rows]
    v2_over_udma = [r["v2_vs_udma_ref"] for r in rows if r["v2_vs_udma_ref"] is not None]
    base_over_udma = [round(r["udma_ref_ms"] / r["base_ms"], 4) for r in rows if r["udma_ref_ms"]]
    wins_base = sum(1 for x in base_over_udma if x > 1.0)
    wins_v2 = sum(1 for x in v2_over_udma if x > 1.0)
    print(
        f"[SUMMARY {name.upper()} w={world}] cases={len(rows)} | "
        f"median(v2/base)={statistics.median(v2_over_base):.3f}x | "
        f"base_vs_udma_ref: {wins_base}/{len(base_over_udma)} wins (median {statistics.median(base_over_udma):.3f}x) -> "
        f"v2_vs_udma_ref: {wins_v2}/{len(v2_over_udma)} wins (median {statistics.median(v2_over_udma):.3f}x)",
        flush=True,
    )


def run_suite(ops: list[str], rounds: int, warmup: int, iters: int, out_json: str | None, only_ids: set[str] | None = None):
    rank = dist.get_rank()
    world = dist.get_world_size()
    ctx = CcuContext.get()
    report = {"world_size": world, "probe": probe_links(ctx, rank), "results": {}}
    udma_ref = WUTYSFG_UDMA_950DT.get(world, {})

    if "reverse" in ops:
        tut_base = load_tut("reverse-all2all-ccu-v1")
        tut_v2 = load_tut("reverse-all2all-ccu-v2")
        rows = []
        for cid, s, h in REVERSE_SPECS:
            if only_ids and cid not in only_ids:
                continue
            if world == 4 and cid.startswith("R4"):
                continue
            dist.barrier()
            torch.manual_seed(42 + rank)
            a = torch.randn([s * world, h, 128], dtype=torch.bfloat16, device="npu")
            golden = tut_base.torch_reverse_a2a(a, world)

            fn_base = tut_base.prepare_reverse_a2a(a, world)
            fn_v2 = tut_v2.prepare_reverse_a2a_v2(a, world)

            verify_all_ranks(fn_base(), golden, 5e-3, 5e-3, f"rev_base {cid}")
            verify_all_ranks(fn_v2(), golden, 5e-3, 5e-3, f"rev_v2 {cid}")

            times = paired_benchmark({"base": fn_base, "v2": fn_v2}, rounds=rounds, warmup=warmup, iters=iters)
            u_ms = udma_ref.get(cid, 0.0)
            row = {
                "id": cid, "S": s, "H": h,
                "udma_ref_ms": u_ms,
                "base_ms": round(times["base"], 5),
                "v2_ms": round(times["v2"], 5),
                "v2_vs_base": round(times["base"] / times["v2"], 4),
                "v2_vs_udma_ref": round(u_ms / times["v2"], 4) if u_ms else None,
            }
            rows.append(row)
            if rank == 0:
                print(
                    f"[REVERSE w={world}] {cid} (S={s},H={h}): base={row['base_ms']:.4f} ms | "
                    f"v2={row['v2_ms']:.4f} ms (v2/base={row['v2_vs_base']:.3f}x) | "
                    f"udma_ref={u_ms:.4f} ms (v2/udma={row['v2_vs_udma_ref']}x)",
                    flush=True,
                )
            del fn_base, fn_v2, a, golden
            ctx.clear_caches()
            gc.collect()
            torch.npu.empty_cache()
        report["results"]["reverse"] = rows
        summarize_op("reverse", world, rows, rank)

    if "transpose" in ops:
        tut_base = load_tut("transpose-all2all-ccu-v1")
        tut_v2 = load_tut("transpose-all2all-ccu-v2")
        rows = []
        for idx, (cid, s, h) in enumerate(TRANSPOSE_SPECS):
            if only_ids and cid not in only_ids:
                continue
            dist.barrier()
            torch.manual_seed(42 + idx * world + rank)
            a = torch.randn([s, h * world, 128], dtype=torch.bfloat16, device="npu")
            golden = tut_base.torch_transpose_a2a(a, world)

            fn_base = tut_base.prepare_transpose_a2a_baseline(a, world)
            fn_v2 = tut_v2.prepare_transpose_a2a_v2(a, world, num_channels=1)

            verify_all_ranks(fn_base(), golden, 5e-3, 5e-3, f"trans_base {cid}")
            verify_all_ranks(fn_v2(), golden, 5e-3, 5e-3, f"trans_v2 {cid}")

            times = paired_benchmark({"base": fn_base, "v2": fn_v2}, rounds=rounds, warmup=warmup, iters=iters)
            u_ms = udma_ref.get(cid, 0.0)
            row = {
                "id": cid, "S": s, "H": h,
                "udma_ref_ms": u_ms,
                "base_ms": round(times["base"], 5),
                "v2_ms": round(times["v2"], 5),
                "v2_vs_base": round(times["base"] / times["v2"], 4),
                "v2_vs_udma_ref": round(u_ms / times["v2"], 4) if u_ms else None,
            }
            rows.append(row)
            if rank == 0:
                print(
                    f"[TRANSPOSE w={world}] {cid} (S={s},H={h}): base={row['base_ms']:.4f} ms | "
                    f"v2={row['v2_ms']:.4f} ms (v2/base={row['v2_vs_base']:.3f}x) | "
                    f"udma_ref={u_ms:.4f} ms (v2/udma={row['v2_vs_udma_ref']}x)",
                    flush=True,
                )
            del fn_base, fn_v2, a, golden
            ctx.clear_caches()
            gc.collect()
            torch.npu.empty_cache()
        report["results"]["transpose"] = rows
        summarize_op("transpose", world, rows, rank)

    if "combine" in ops:
        tut_base = load_tut("moe-combine-ccu-v1")
        tut_v2 = load_tut("moe-combine-ccu-v2")
        rows = []
        for cid, n, d, e in COMBINE_SPECS:
            if only_ids and cid not in only_ids:
                continue
            k = 8
            dist.barrier()
            choices = make_combine_routing(n, k, world * e, rank).flatten()
            splits_cpu = torch.bincount(choices, minlength=world * e).int()
            scatter = torch.empty_like(choices)
            scatter[choices.argsort(stable=True)] = torch.arange(n * k)
            scatter = scatter.view(n, k).npu()
            splits = splits_cpu.npu()
            gathered = [torch.empty_like(splits) for _ in range(world)]
            dist.all_gather(gathered, splits)
            incoming = torch.stack(gathered).view(world, world, e)[:, rank, :].contiguous().flatten()
            incoming_cpu = incoming.cpu()
            send_rows = int(incoming_cpu.sum())
            torch.manual_seed(2026 + rank)
            send = torch.randn((send_rows, d), dtype=torch.bfloat16).npu()

            counts = incoming_cpu.reshape(world, e).t().flatten()
            buckets = torch.split(send, counts.tolist())
            packed = torch.cat([buckets[ei * world + src] for src in range(world) for ei in range(e)])
            returned = send.new_empty((int(splits_cpu.sum()), d))
            dist.all_to_all_single(
                returned, packed,
                output_split_sizes=splits_cpu.reshape(world, -1).sum(-1).tolist(),
                input_split_sizes=incoming_cpu.reshape(world, -1).sum(-1).tolist(),
            )
            golden = returned[scatter.flatten()].reshape(n, k, d).sum(1)
            del packed, returned, buckets

            out_b = send.new_empty((n, d))
            out_v = send.new_empty((n, d))
            c_base = tut_base.MoeContext(n, k, d, e, send_rows=send_rows)
            c_v2 = tut_v2.MoeCombineV2Context(n, k, d, e, send_rows=send_rows, num_channels=1)

            fn_base = lambda: tut_base.launch_combine(c_base, send, scatter, splits, incoming, out_b)
            fn_v2 = lambda: tut_v2.launch_combine_v2(c_v2, send, scatter, splits, incoming, out_v)

            verify_all_ranks(fn_base(), golden, 1e-3, 1e-3, f"comb_base {cid}")
            verify_all_ranks(fn_v2(), golden, 1e-3, 1e-3, f"comb_v2 {cid}")

            times = paired_benchmark({"base": fn_base, "v2": fn_v2}, rounds=rounds, warmup=warmup, iters=iters)
            u_ms = udma_ref.get(cid, 0.0)
            row = {
                "id": cid, "N": n, "D": d, "E": e,
                "udma_ref_ms": u_ms,
                "base_ms": round(times["base"], 5),
                "v2_ms": round(times["v2"], 5),
                "v2_vs_base": round(times["base"] / times["v2"], 4),
                "v2_vs_udma_ref": round(u_ms / times["v2"], 4) if u_ms else None,
            }
            rows.append(row)
            if rank == 0:
                print(
                    f"[COMBINE w={world}] {cid} (N={n},D={d},E={e}): base={row['base_ms']:.4f} ms | "
                    f"v2={row['v2_ms']:.4f} ms (v2/base={row['v2_vs_base']:.3f}x) | "
                    f"udma_ref={u_ms:.4f} ms (v2/udma={row['v2_vs_udma_ref']}x)",
                    flush=True,
                )
            del c_base, c_v2, send, golden, out_b, out_v
            ctx.clear_caches()
            gc.collect()
            torch.npu.empty_cache()
        report["results"]["combine"] = rows
        summarize_op("combine", world, rows, rank)

    if "dispatch" in ops:
        tut_base = load_tut("moe-dispatch-ccu-v1")
        tut_v2 = load_tut("moe-dispatch-ccu-v2")
        rows = []
        for cid, n, d, e in DISPATCH_SPECS:
            if only_ids and cid not in only_ids:
                continue
            k = 8
            dist.barrier()
            gen = torch.Generator(device="cpu").manual_seed(1000 + rank)
            x = torch.randn(n, d, dtype=torch.float32, generator=gen).bfloat16().npu()
            choices = make_dispatch_routing(n, k, world * e, rank).flatten()
            splits_cpu = torch.bincount(choices, minlength=world * e).int()
            scatter = torch.empty_like(choices)
            scatter[choices.argsort(stable=True)] = torch.arange(n * k)
            scatter = scatter.view(n, k).npu()
            splits = splits_cpu.npu()
            incoming = torch.empty_like(splits)
            dist.all_to_all_single(incoming, splits)
            incoming_cpu = incoming.cpu()
            out_rows = int(incoming_cpu.sum())

            repeated = x.unsqueeze(1).repeat(1, k, 1).view(-1, d)
            packed = torch.empty_like(repeated)
            packed[scatter.flatten()] = repeated
            del repeated
            received = x.new_empty((out_rows, d))
            dist.all_to_all_single(
                received, packed,
                output_split_sizes=incoming_cpu.reshape(world, -1).sum(-1).tolist(),
                input_split_sizes=splits_cpu.reshape(world, -1).sum(-1).tolist(),
            )
            del packed
            buckets = torch.split(received, incoming_cpu.tolist())
            golden = torch.cat([buckets[src * e + ei] for ei in range(e) for src in range(world)])
            del received, buckets

            out_b = x.new_empty((out_rows, d))
            c_base = tut_base.MoeContext(n, k, d, e)
            verify_all_ranks(
                tut_base.launch_dispatch(c_base, x, scatter, splits, incoming, out_b),
                golden, 0, 0, f"disp_base {cid}",
            )

            out_v = x.new_empty((out_rows, d))
            c_v2 = tut_v2.MoeDispatchV2Context(n, k, d, e, num_channels=1)
            verify_all_ranks(
                tut_v2.launch_dispatch_v2(c_v2, x, scatter, splits, incoming, out_v),
                golden, 0, 0, f"disp_v2 {cid}",
            )
            del golden
            torch.npu.empty_cache()

            fn_base = lambda: tut_base.launch_dispatch(c_base, x, scatter, splits, incoming, out_b)
            fn_v2 = lambda: tut_v2.launch_dispatch_v2(c_v2, x, scatter, splits, incoming, out_v)

            times = paired_benchmark({"base": fn_base, "v2": fn_v2}, rounds=rounds, warmup=warmup, iters=iters)
            u_ms = udma_ref.get(cid, 0.0)
            row = {
                "id": cid, "N": n, "D": d, "E": e,
                "udma_ref_ms": u_ms,
                "base_ms": round(times["base"], 5),
                "v2_ms": round(times["v2"], 5),
                "v2_vs_base": round(times["base"] / times["v2"], 4),
                "v2_vs_udma_ref": round(u_ms / times["v2"], 4) if u_ms else None,
            }
            rows.append(row)
            if rank == 0:
                print(
                    f"[DISPATCH w={world}] {cid} (N={n},D={d},E={e}): base={row['base_ms']:.4f} ms | "
                    f"v2={row['v2_ms']:.4f} ms (v2/base={row['v2_vs_base']:.3f}x) | "
                    f"udma_ref={u_ms:.4f} ms (v2/udma={row['v2_vs_udma_ref']}x)",
                    flush=True,
                )
            del c_base, c_v2, x, out_b, out_v
            ctx.clear_caches()
            gc.collect()
            torch.npu.empty_cache()
        report["results"]["dispatch"] = rows
        summarize_op("dispatch", world, rows, rank)

    if rank == 0 and out_json:
        Path(out_json).write_text(json.dumps(report, indent=2))
        print(f"[SAVED] {out_json}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ops", default="reverse,transpose,combine,dispatch")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--ids", default="")
    p.add_argument("--out", default="")
    args = p.parse_args()

    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl")
    try:
        ops = [x.strip() for x in args.ops.split(",") if x.strip()]
        only_ids = {x.strip() for x in args.ids.split(",") if x.strip()} or None
        run_suite(ops, rounds=args.rounds, warmup=args.warmup, iters=args.iters, out_json=args.out or None, only_ids=only_ids)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
