# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""MTE AllGather + GEMM verification and performance sweep.

Correctness path lives in tutorials/ascend/allgather-gemm.py; this
script re-uses its kernel and golden functions and sweeps the same
shapes as allgather-gemm-udma.py:

    ASCEND_RT_VISIBLE_DEVICES=0,1 \
    torchrun --standalone --nproc_per_node=2 \
      python/triton_dist/test/ascend/allgather-gemm.py --mode=both --case=random
"""

import csv
import os
import statistics
from pathlib import Path

import shmem as ash
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from prof import (
    check_all_ranks_close,
    load_tutorial,
    perf_enabled,
    prof,
    prof_report,
    run_options,
    select_cases,
)
from triton.runtime import driver
from utils import init_aclshmem

tut = load_tutorial("allgather-gemm")

RESET = "\033[0m"
CYAN = "\033[96m"

BLOCK_SIZE_M = 128
BLOCK_SIZE_N = 256
BLOCK_SIZE_K = 256
COMM_BLOCK_SIZE_M = 20
COMM_BLOCK_SIZE_K = 256
BUFFER_NUM = 2
PVALUE = 4


def read_shapes(csv_path):
    """Read (M, K, N) shapes from the shared config CSV, preserving order."""
    with open(csv_path, newline="", encoding="utf-8") as file:
        return [
            (int(row["M"]), int(row["K"]), int(row["N"]))
            for row in csv.DictReader(file)
        ]


def peer_staging_elems(block_m, block_k, K, world_size, buffer_num, pvalue):
    """Return the fp16 peer staging elements one shape needs."""
    return block_m * pvalue * world_size * buffer_num * max(K, block_k)


def run_test_case(shape, pe, world_size, dtype):
    M, K, N = shape
    local_pe = int(os.environ["LOCAL_RANK"])
    peer_mem_size = peer_staging_elems(
        BLOCK_SIZE_M, BLOCK_SIZE_K, K, world_size, BUFFER_NUM, PVALUE
    )
    stages = -(-M // (BLOCK_SIZE_M * PVALUE))
    signal_size = tut.signal_mem_elems(world_size, BUFFER_NUM, stages=stages)
    peer_mem = ash.aclshmem_create_tensor(
        [peer_mem_size],
        dtype=dtype,
        device_id=local_pe,
    )
    signal_mem = ash.aclshmem_create_tensor(
        [signal_size],
        dtype=tut.SIGNAL_DTYPE,
        device_id=local_pe,
    )

    torch.manual_seed(42 + pe)
    A_local = torch.rand([M, K], dtype=dtype).npu() * 2 - 1
    torch.manual_seed(1234)
    B = torch.rand([K, N], dtype=dtype).npu() * 2 - 1
    C = torch.zeros([M * world_size, N], dtype=dtype).npu()

    def reset_kernel_state():
        signal_mem.zero_()

    @prof(label="allgather_gemm", prepare=reset_kernel_state)
    def run_kernel():
        tut.allgather_gemm(
            A_local,
            B,
            C,
            peer_mem,
            signal_mem,
            pe,
            world_size,
            BUFFER_NUM,
            PVALUE,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            COMM_BLOCK_SIZE_M,
            COMM_BLOCK_SIZE_K,
        )

    @prof(label="torch_allgather_gemm")
    def run_golden():
        return tut.torch_allgather_gemm(A_local, B, world_size)

    context = (
        f"M={M} K={K} N={N} BM={BLOCK_SIZE_M} BN={BLOCK_SIZE_N} "
        f"BK={BLOCK_SIZE_K} p={PVALUE}"
    )
    speedup = None
    try:
        C_golden = run_golden()
        run_kernel()
        prof_report(run_golden, run_kernel, context=context)
        if (
            perf_enabled()
            and run_golden.prof is not None
            and run_kernel.prof is not None
            and run_kernel.prof.mean > 0
        ):
            speedup = run_golden.prof.mean / run_kernel.prof.mean
        check_all_ranks_close(C, C_golden, rtol=1e-3, atol=1e-3, context=f"C {context}")
    finally:
        torch.npu.synchronize()
        dist.barrier()
        ash.aclshmem_free_tensor(signal_mem)
        ash.aclshmem_free_tensor(peer_mem)
        dist.barrier()
    return speedup


if __name__ == "__main__":
    options = run_options()
    local_pe = int(os.environ["LOCAL_RANK"])
    pe = int(os.environ["RANK"])
    torch.npu.set_device(local_pe)
    dist.init_process_group(backend="hccl", rank=pe)
    dtype = torch.float16
    world_size = dist.get_world_size()

    config_csv = Path(__file__).with_name("allgather-gemm-udma-config.csv")
    shapes = read_shapes(config_csv)
    selected = select_cases(shapes)
    if local_pe == 0:
        print(f"[INFO] Rank {local_pe} of {world_size} initialized")
        print(
            f"[INFO] Selected test cases: {len(selected)}/{len(shapes)} "
            f"from {config_csv}"
        )
        print(
            "CONFIG "
            f"engine=allgather-gemm ranks={world_size} "
            f"mode={options.mode} case={options.case} "
            f"aicore_num={driver.active.utils.get_aicore_num()} "
            f"vector_cores={driver.active.utils.get_aivector_core_num()} ",
            flush=True,
        )
        if perf_enabled():
            print(
                f"{CYAN}event timing: torch.npu.Event per iteration, "
                f"speedup = golden / kernel{RESET}",
                flush=True,
            )
    dist.barrier()

    max_stages = max(
        -(-shape[0] // (BLOCK_SIZE_M * PVALUE)) for shape in selected
    )
    signal_bytes = tut._align_page(
        tut.signal_mem_elems(world_size, BUFFER_NUM, stages=max_stages)
        * tut.SIGNAL_DTYPE.itemsize
    )
    max_required = (
        max(
            tut._align_page(
                peer_staging_elems(
                    BLOCK_SIZE_M, BLOCK_SIZE_K, shape[1], world_size, BUFFER_NUM, PVALUE
                )
                * dtype.itemsize
            )
            for shape in selected
        )
        + signal_bytes
    )
    init_aclshmem(
        pe,
        world_size,
        tut._ash_pool_bytes(max_required),
        ash.OpEngineType.MTE,
    )
    speedups = []
    try:
        for shape in selected:
            speedup = run_test_case(shape, pe, world_size, dtype)
            if speedup is not None:
                speedups.append(speedup)
        if pe == 0 and perf_enabled():
            if speedups:
                print(
                    f"[AVERAGE] ranks={world_size} case={options.case} "
                    f"cases={len(speedups)} mean_speedup={statistics.mean(speedups):.4f} "
                    f"geomean_speedup={statistics.geometric_mean(speedups):.4f} "
                    "(golden_ms/kernel_ms, equal weight per shape)",
                    flush=True,
                )
            else:
                print(
                    "[AVERAGE] mean_speedup=N/A geomean_speedup=N/A (no timed samples)",
                    flush=True,
                )
    finally:
        ash.aclshmem_finalize()
        dist.destroy_process_group()
