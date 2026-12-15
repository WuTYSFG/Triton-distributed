# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Benchmark suite for ``triton_dist.ccu`` (multi-port collectives & full-chip GEMM overlap).

Usage (4x Ascend 950DT / 950PR):
    torchrun --standalone --nproc_per_node=4 \
      python/triton_dist/benchmark/bench_ascend_ccu.py
"""

from __future__ import annotations

import os
import time
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from triton_dist.ccu import (
    CcuContext,
    ccu_all_to_all_reduce,
    ccu_all_to_all_single,
)


def _max_float(val: float, group=None) -> float:
    gathered = [0.0] * dist.get_world_size(group)
    dist.all_gather_object(gathered, float(val), group=group)
    return max(gathered)


def _bench_us(fn, warmup: int = 15, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    elapsed_us = (time.perf_counter() - t0) * 1e6 / iters
    return _max_float(elapsed_us)


def main() -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    w = dist.get_world_size()
    device = torch.device(f"npu:{local_rank}")

    try:
        ctx = CcuContext.get()
        if rank == 0:
            print(f"=== triton_dist.ccu Benchmark (world_size={w}, n_peers={ctx.n_peers}, 0 AIV) ===", flush=True)
            print(
                f"{'Bytes/Peer':>12} | {'CCU Mesh (us)':>13} | {'CCU Bidi GB/s':>13} | "
                f"{'HCCL CCU (us)':>13} | {'Speedup':>8} | {'BF16 Reduce (us)':>16}",
                flush=True,
            )
            print("-" * 89, flush=True)

        for nbytes_per_peer in (135 * 1024, 786432, 4 * 1024 * 1024, 16 * 1024 * 1024):
            elems_per_peer = nbytes_per_peer // 2
            inp = torch.randn((w, elems_per_peer), dtype=torch.bfloat16, device=device)
            out = torch.empty_like(inp)
            red_out = torch.empty((elems_per_peer, ), dtype=torch.bfloat16, device=device)
            ctx.exchange_tensor_handles(out, cache=True)
            ctx.exchange_tensor_handles(red_out, cache=True)
            torch.npu.synchronize()

            def _run_ccu_mesh():
                with torch.npu.stream(ctx.ccu_stream):
                    ccu_all_to_all_single(out, inp, pre_sync=False, include_self=False)

            def _run_ccu_reduce():
                with torch.npu.stream(ctx.ccu_stream):
                    ccu_all_to_all_reduce(red_out, inp, initialize_from_self=False)

            ccu_us = _bench_us(_run_ccu_mesh)
            hccl_us = _bench_us(lambda: dist.all_to_all_single(out, inp, group=ctx.ccu_pg))
            red_us = _bench_us(_run_ccu_reduce)

            remote_tx_bytes = ctx.n_peers * nbytes_per_peer
            bidi_gbps = (2.0 * remote_tx_bytes / (ccu_us * 1e-6)) / 1e9
            if rank == 0:
                print(
                    f"{nbytes_per_peer:>12} | {ccu_us:>13.2f} | {bidi_gbps:>13.2f} | "
                    f"{hccl_us:>13.2f} | {hccl_us / ccu_us:>7.2f}x | {red_us:>16.2f}",
                    flush=True,
                )

        # Full-chip GEMM + CCU overlap test
        m = n = k = 4096
        gemm_iters = 24
        a = torch.randn((m, k), dtype=torch.bfloat16, device=device)
        b = torch.randn((k, n), dtype=torch.bfloat16, device=device)
        c = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        comm_elems = 8 * 1024 * 1024  # 16 MB/peer BF16
        comm_in = torch.randn((w, comm_elems), dtype=torch.bfloat16, device=device)
        comm_out = torch.empty_like(comm_in)
        red_out = torch.empty((comm_elems, ), dtype=torch.bfloat16, device=device)

        ctx.exchange_tensor_handles(comm_out, cache=True)
        ctx.exchange_tensor_handles(red_out, cache=True)

        def run_gemm():
            for _ in range(gemm_iters):
                torch.matmul(a, b, out=c)

        gemm_only_us = _bench_us(run_gemm, warmup=3, iters=5)
        flops = gemm_iters * 2.0 * m * n * k
        base_tflops = (flops / (gemm_only_us * 1e-6)) / 1e12

        def run_overlap_a2a():
            work = ccu_all_to_all_single(comm_out, comm_in, async_op=True, pre_sync=False)
            run_gemm()
            assert work is not None
            work.wait()

        def run_overlap_reduce():
            work = ccu_all_to_all_reduce(red_out, comm_in, async_op=True)
            run_gemm()
            assert work is not None
            work.wait()

        ov_a2a_us = _bench_us(run_overlap_a2a, warmup=3, iters=5)
        ov_red_us = _bench_us(run_overlap_reduce, warmup=3, iters=5)
        ov_a2a_tflops = (flops / (ov_a2a_us * 1e-6)) / 1e12
        ov_red_tflops = (flops / (ov_red_us * 1e-6)) / 1e12

        if rank == 0:
            print("\n=== Full-Chip 4096^3 BF16 GEMM + 0-AIV CCU Overlap ===", flush=True)
            print(f"Isolated GEMM ({gemm_iters}x 4096^3): {gemm_only_us / 1e3:.2f} ms ({base_tflops:.1f} TFLOPS)",
                  flush=True)
            print(
                f"GEMM + 16MB/peer CCU AllToAll:     {ov_a2a_us / 1e3:.2f} ms "
                f"({ov_a2a_tflops:.1f} TFLOPS = {100.0 * ov_a2a_tflops / base_tflops:.1f}% retained)",
                flush=True,
            )
            print(
                f"GEMM + 16MB/peer CCU WriteReduce:  {ov_red_us / 1e3:.2f} ms "
                f"({ov_red_tflops:.1f} TFLOPS = {100.0 * ov_red_tflops / base_tflops:.1f}% retained)",
                flush=True,
            )
    finally:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
