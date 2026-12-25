# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Verify and benchmark CCU Transpose All-to-All with NPU event timing.

    ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=python \
        torchrun --standalone --nproc_per_node=4 \
        python/triton_dist/test/ascend/transpose-all2all-ccu.py --mode both --case full
"""

import gc
import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from prof import check_all_ranks_close, load_tutorial, prof, prof_report, run_options, select_cases
from triton.language.extra.ccu import CcuContext


def main():
    run_options(strict=False, description=__doc__)
    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        tut = load_tutorial("transpose-all2all-ccu")
        bench_s, bench_h = tut.bench_shapes()
        cases = select_cases([(s, h) for s in bench_s for h in bench_h])
        ctx = CcuContext.get()
        for idx, (s, h) in enumerate(cases):
            dist.barrier()
            torch.manual_seed(42 + idx * world + rank)
            a = torch.randn([s, h * world, tut.D], dtype=torch.bfloat16, device="npu")
            launch = tut.prepare_transpose_a2a(a, world)

            @prof(label="transpose_all2all_ccu")
            def run_golden():
                return tut.torch_transpose_a2a(a, world)

            @prof(label="transpose_all2all_ccu")
            def run_kernel():
                return launch()

            c_golden = run_golden()
            c_local = run_kernel()
            prof_report(run_golden, run_kernel, context=f"S={s} H={h}")
            check_all_ranks_close(c_local, c_golden, rtol=5e-3, atol=5e-3, context=f"S={s}, H={h}")
            del a, launch, c_golden, c_local
            ctx.clear_caches()
            gc.collect()
            torch.npu.empty_cache()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
