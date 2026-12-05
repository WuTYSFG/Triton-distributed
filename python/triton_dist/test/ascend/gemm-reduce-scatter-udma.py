# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Perf/verify script for the gemm-reduce-scatter-udma tutorial.

Replays the tuned configs in ``gemm-reduce-scatter-udma-config.csv``
(M,K,N,algorithm,BLOCK_SIZE_M,BLOCK_SIZE_N,BLOCK_SIZE_K,pvalue,unit_flag,
limit_auto_multi_buffer) through the tutorial kernels.

    ASCEND_RT_VISIBLE_DEVICES=0,1 \
    torchrun --standalone --nproc_per_node=2 \
      python/triton_dist/test/ascend/gemm-reduce-scatter-udma.py
"""

import csv
import os
from pathlib import Path

import shmem as ash
import torch
import torch.distributed as dist
from triton.runtime import driver

from prof import run_options, select_cases, verify_enabled, load_tutorial, prof, prof_report
from utils import init_aclshmem

tut = load_tutorial("gemm-reduce-scatter-udma")


def read_tuned_configs(csv_path):
    """One tuned config per CSV row, preserving order."""
    with open(csv_path, newline="", encoding="utf-8") as file:
        return [
            (
                int(row["M"]),
                int(row["K"]),
                int(row["N"]),
                row["algorithm"].strip(),
                int(row["BLOCK_SIZE_M"]),
                int(row["BLOCK_SIZE_N"]),
                int(row["BLOCK_SIZE_K"]),
                int(row["pvalue"]),
                row["unit_flag"].strip().lower() == "true",
                row["limit_auto_multi_buffer"].strip(),
            )
            for row in csv.DictReader(file)
        ]


def _buffer_elements(M, N, BM, BN, world_size):
    """C_local / recv_mem element count for one routed (BM, BN) block."""
    m_per_rank = -(-M // world_size)
    total_loops = -(-m_per_rank // BM) * world_size * -(-N // BN)
    return total_loops * BM * BN


def _staging_dtype(template):
    """StreamK accumulates K-split partials, so it stages in fp32; others fp16."""
    return torch.float32 if template == "streamk" else torch.float16


SIGNAL_DTYPE = torch.int32
# 64-byte alignment on aclshmem wait.
SIGNAL_STRIDE = 64 // (torch.iinfo(SIGNAL_DTYPE).bits // 8)


def _signal_elements(M, K, N, BM, BN, world_size, pvalue, template):
    """Signal-arena element count.  streamk owns K_SPLIT sub-slots per tile."""
    ncore = driver.active.utils.get_aicore_num()
    m_per_rank = -(-M // world_size)
    total_loops = -(-m_per_rank // BM) * world_size * -(-N // BN)
    loop_num_per_comm = -(-(ncore * pvalue) // world_size) * world_size
    num_loops_comm = -(-total_loops // loop_num_per_comm)
    base = num_loops_comm * loop_num_per_comm * SIGNAL_STRIDE
    if template == "streamk":
        _, k_split = tut.calc_streamk_split(
            m_per_rank * world_size, N, K, BM, BN
        )
        return k_split * base
    return base


def run_test_case(config, pe, world_size, local_pe):
    (
        M, K, N, template, block_m, block_n, block_k, pvalue, unit_flag,
        limit_auto_multi_buffer,
    ) = config
    dtype = torch.float16
    staging_dtype = _staging_dtype(template)
    buffer_elements = _buffer_elements(M, N, block_m, block_n, world_size)
    signal_elements = _signal_elements(
        M, K, N, block_m, block_n, world_size, pvalue, template
    )
    recv_mem = C_local = signal_mem = None
    passed = torch.tensor([1], dtype=torch.int32, device="npu")
    try:
        recv_mem = ash.aclshmem_create_tensor(
            [buffer_elements], dtype=staging_dtype, device_id=local_pe
        )
        C_local = ash.aclshmem_create_tensor(
            [buffer_elements], dtype=staging_dtype, device_id=local_pe
        )
        signal_mem = ash.aclshmem_create_tensor(
            [signal_elements], dtype=SIGNAL_DTYPE, device_id=local_pe
        )
        # Round M up so every rank owns exactly m_per_rank rows.
        m_per_rank = -(-M // world_size)
        M_eff = m_per_rank * world_size
        A_cpu, B_cpu = tut.generate_matrices_for_rank(pe, M_eff, N, K, dtype)
        A_local = A_cpu.npu().contiguous()
        B_local = B_cpu.npu().contiguous()
        C = torch.zeros([m_per_rank, N], dtype=dtype).npu()

        def reset_outputs():
            C.zero_()
            if template == "streamk":
                C_local.zero_()
            signal_mem.fill_(0)

        @prof(label="gemm_reduce_scatter_udma", prepare=reset_outputs)
        def run_kernel():
            tut.launch_rs_gemm(
                template, A_local, B_local, C, C_local, recv_mem, signal_mem,
                pe, world_size, pvalue, block_m, block_n, block_k, SIGNAL_STRIDE,
                limit_auto_multi_buffer=limit_auto_multi_buffer,
                unit_flag=unit_flag,
            )

        @prof(label="torch_gemm_reduce_scatter")
        def run_golden():
            return tut.torch_gemm_reduce_scatter(A_local, B_local, world_size)

        C_golden = run_golden()
        run_kernel()
        prof_report(
            run_golden,
            run_kernel,
            context=f"M={M_eff} K={K} N={N} algorithm={template} "
                    f"BM={block_m} BN={block_n} BK={block_k} p={pvalue} "
                    f"unit_flag={unit_flag} "
                    f"limit_auto_multi_buffer={limit_auto_multi_buffer}",
        )
        if verify_enabled():
            ok, _ = tut.check_accuracy(
                C_golden, C.to(torch.float16), pe, world_size, M_eff, K, N, dtype
            )
            if not ok:
                passed[0] = 0

    finally:
        if recv_mem is not None:
            ash.aclshmem_free_tensor(recv_mem)
        if C_local is not None:
            ash.aclshmem_free_tensor(C_local)
        if signal_mem is not None:
            ash.aclshmem_free_tensor(signal_mem)
        dist.all_reduce(passed, op=dist.ReduceOp.MIN)
        if passed.item() == 0:
            raise AssertionError(f"test case failed on at least one rank: {config[:4]}")


def main():
    pe = dist.get_rank()
    world_size = dist.get_world_size()
    local_pe = int(os.environ["LOCAL_RANK"])

    config_csv = Path(__file__).with_name("gemm-reduce-scatter-udma-config.csv")
    configs = read_tuned_configs(config_csv)
    selected = select_cases(configs)
    if pe == 0:
        print(
            f"[INFO] Selected test cases: {len(selected)}/{len(configs)} "
            f"from {config_csv}",
            flush=True,
        )

    # Size the heap for the worst (case, config) pair: recv_mem + C_local + signal.
    max_required = 0
    for M, K, N, template, block_m, block_n, _, pvalue, _, _ in selected:
        elements = _buffer_elements(M, N, block_m, block_n, world_size)
        itemsize = _staging_dtype(template).itemsize
        signal_bytes = (
            _signal_elements(M, K, N, block_m, block_n, world_size, pvalue, template)
            * SIGNAL_DTYPE.itemsize
        )
        max_required = max(max_required, 2 * elements * itemsize + signal_bytes)
    init_aclshmem(
        pe, world_size, tut._ash_pool_bytes(max_required), ash.OpEngineType.UDMA
    )
    dist.barrier()
    try:
        for config in selected:
            run_test_case(config, pe, world_size, local_pe)
    finally:
        _ = ash.aclshmem_finalize()


if __name__ == "__main__":
    run_options()
    local_pe = int(os.environ["LOCAL_RANK"])
    pe = int(os.environ["RANK"])
    torch.npu.set_device(local_pe)
    dist.init_process_group(backend="hccl", rank=pe)

    print(f"[INFO] Rank {local_pe} of {dist.get_world_size()} initialized")
    dist.barrier()
    main()
    if local_pe == 0:
        print(f"[INFO] Perf run passed successfully for {dist.get_world_size()} ranks!")
