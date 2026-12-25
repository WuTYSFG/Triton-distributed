# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Optional reverse A2A backend comparisons with per-round max-rank medians.

Invoked by reverse-all2all-ccu.py when --backend is specified. Only the
UDMA and MTE paths need a SHMEM session.
"""

from contextlib import contextmanager
from functools import partial

import torch
import torch.distributed as dist

from prof import (
    _resolve_counts,
    check_all_ranks_close,
    distributed_max_times,
    load_tutorial,
    perf_enabled,
    prof,
    select_cases,
    timing_stats,
)

D = 128


@contextmanager
def shmem_session(backend, world, s_values, h_values):
    if backend == "ccu":
        yield load_tutorial("reverse-all2all-ccu")
        return

    import shmem as ash
    from utils import init_aclshmem

    if backend == "udma":
        tut = load_tutorial("reverse-all2all-udma")
        tut.set_udma_qp_num()
        size = tut.ash_pool_bytes(world, s_values, h_values)
        engine = ash.OpEngineType.UDMA
    else:
        tut = load_tutorial("reverse-all2all")
        size = tut.ash_pool_bytes(world, D, h_values)
        engine = ash.OpEngineType.MTE
    init_aclshmem(dist.get_rank(), world, size, engine)
    try:
        yield tut
    finally:
        ash.aclshmem_finalize()


@contextmanager
def prepare_kernel(backend, tut, x, world, num_chunks=None):
    if backend == "ccu":
        yield tut.prepare_reverse_a2a(x, world, num_chunks=num_chunks), None
        return

    import shmem as ash

    s, h = x.size(0) // world, x.size(1)
    out = torch.empty((s, h * world, D), device=x.device, dtype=x.dtype)
    if backend == "udma":
        peer_size, signal_size = tut.workspace_sizes(world, h)
        signal_type = torch.int64
    else:
        peer_size = tut.COMM_BLOCK_S * h * world * D * tut.BUFFER_NUM
        signal_size = h * world * tut.BUFFER_NUM * tut.SIGNAL_SLOT_STRIDE
        signal_type = torch.int32

    peer = ash.aclshmem_create_tensor([peer_size], dtype=x.dtype, device_id=x.device.index)
    signal = ash.aclshmem_create_tensor([signal_size], dtype=signal_type, device_id=x.device.index)
    try:
        args = (x, out, peer, signal, dist.get_rank(), world, tut.BUFFER_NUM)
        if backend == "udma":
            launch = tut._prepare_reverse_launch(*args, s, h, D, tut.COMM_BLOCK_S, tut.COMM_BLOCK_D)
        else:
            launch = partial(tut.hccl_reverse_a2a_kernel_launcher, *args, tut.COMM_BLOCK_S, tut.COMM_BLOCK_D)

        def run():
            launch()
            return out

        yield run, signal.zero_
    finally:
        ash.aclshmem_free_tensor(peer)
        ash.aclshmem_free_tensor(signal)


def compare(ccu, udma, x, world, num_chunks):
    """Rotate launch order to spread load fluctuations over all three plans."""
    s, h = x.size(0) // world, x.size(1)
    case = f"ranks={world} S={s} H={h} D={D}"
    expected = ccu.torch_reverse_a2a(x, world)
    mailbox = ccu.prepare_reverse_a2a(x, world, num_chunks=1)
    tuned = ccu.prepare_reverse_a2a(x, world, num_chunks=num_chunks)
    warmup, iters = _resolve_counts(None, None) if perf_enabled() else (0, 0)
    with prepare_kernel("udma", udma, x, world) as (launch, reset):
        plans = [("mailbox", mailbox, None), ("ccu", tuned, None), ("udma", launch, reset)]
        events = {
            name: [
                (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
                for _ in range(iters)
            ]
            for name, _, _ in plans
        }
        results = {}
        # Always perform one untimed launch to finish any lazy compilation.
        for i in range(-warmup - 1, iters):
            offset = i % len(plans)
            for name, run, prepare in plans[offset:] + plans[:offset]:
                if prepare is not None:
                    prepare()
                dist.barrier()
                torch.npu.synchronize()
                if i >= 0:
                    start, end = events[name][i]
                    start.record()
                actual = run()
                if i >= 0:
                    end.record()
                torch.npu.synchronize()
                dist.barrier()
                if i == iters - 1:
                    results[name] = actual
        for name, result in results.items():
            check_all_ranks_close(result, expected, rtol=0, atol=0, context=f"{name} {case}")
        if iters:
            us = {}
            for name, pairs in events.items():
                times = distributed_max_times([a.elapsed_time(b) for a, b in pairs])
                us[name] = timing_stats(times)["median"] * 1000
            if dist.get_rank() == 0:
                print(
                    f"REVERSE_A2A backend=compare {case} iters={iters} chunks={tuned.num_chunks} "
                    f"mailbox_us={us['mailbox']:.2f} ccu_us={us['ccu']:.2f} udma_us={us['udma']:.2f} "
                    f"speedup={us['mailbox'] / us['ccu']:.3f}x ccu_over_udma={us['ccu'] / us['udma']:.3f}x",
                    flush=True,
                )


def benchmark(backend, tut, s, h, num_chunks, ccu=None):
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42 + rank)
    x = torch.randn((world * s, h, D), dtype=torch.bfloat16, device="npu")
    if backend == "compare":
        return compare(ccu, tut, x, world, num_chunks)

    @prof(label="eager")
    def eager():
        return tut.torch_reverse_a2a(x, world)

    expected = eager()
    with prepare_kernel(backend, tut, x, world, num_chunks) as (launch, reset):
        kernel = prof(launch, label=backend, prepare=reset)
        actual = kernel()
        case = f"backend={backend} ranks={world} S={s} H={h} D={D}"
        check_all_ranks_close(actual, expected, rtol=0, atol=0, context=case)
        if perf_enabled():
            # Take the maximum across ranks for each invocation before the median.
            ref = timing_stats(distributed_max_times(eager.prof.times_ms))
            got = timing_stats(distributed_max_times(kernel.prof.times_ms))
            if rank == 0:
                print(
                    f"REVERSE_A2A {case} iters={len(kernel.prof.times_ms)} "
                    f"eager_us={ref['median'] * 1000:.2f} kernel_us={got['median'] * 1000:.2f} "
                    f"speedup={ref['median'] / got['median']:.3f}x",
                    flush=True,
                )


def run(backend, num_chunks):
    """Use the original eight comparison shapes unless the caller specifies a sweep."""
    seq_lens = (
        list(range(2040, 2049))  # 2040 to 2048 (9 values)
        + list(range(4088, 4097))  # 4088 to 4096 (9 values)
        + list(range(8184, 8193))  # 8184 to 8192 (9 values)
        + list(range(32760, 32769))  # 32760 to 32769 (9 values)
        + list(range(131064, 131073))  # 131064 to 131073 (9 values)
    )
    heads = [3, 6, 8, 12, 16, 24, 28, 32, 40, 48, 56]
    world = dist.get_world_size()
    ccu = load_tutorial("reverse-all2all-ccu") if backend == "compare" else None
    session = "udma" if backend == "compare" else backend
    with shmem_session(session, world, seq_lens, heads) as tut:
        for s, h in select_cases((s, h) for s in seq_lens for h in heads):
            benchmark(backend, tut, s, h, num_chunks, ccu)
