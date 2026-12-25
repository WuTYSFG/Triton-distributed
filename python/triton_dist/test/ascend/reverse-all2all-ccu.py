# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

r"""Profile CCU reverse A2A with the same shapes and NPU events as the UDMA test.

    ASCEND_RT_VISIBLE_DEVICES=0,1 PYTHONPATH=python \
        torchrun --standalone --nproc_per_node=2 \
        python/triton_dist/test/ascend/reverse-all2all-ccu.py --mode both --case random

The default sweep covers 495 cases. Use --mode verify, perf or both and
--case full or random. Set ASCEND_CASE_SEED to repeat the same sample on UDMA.
"""

import argparse
import gc
import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from triton.runtime import driver

from prof import (
    check_all_ranks_close,
    load_tutorial,
    prof,
    prof_report,
    run_options,
    select_cases,
)


def run_case(tut, rank, world_size, S, H, num_chunks):
    torch.manual_seed(42 + rank)
    A_local = torch.randn([S * world_size, H, tut.D], dtype=torch.bfloat16, device="npu")
    # Register the workspace once. Each timed launch includes the CCU stream wait.
    launch = tut.prepare_reverse_a2a(A_local, world_size, num_chunks=num_chunks)

    @prof(label="reverse_all2all_ccu")
    def run_golden():
        return tut.torch_reverse_a2a(A_local, world_size)

    @prof(label="reverse_all2all_ccu")
    def run_kernel():
        return launch()

    C_golden = run_golden()
    C_local = run_kernel()
    prof_report(run_golden, run_kernel, context=f"S={S} H={H}")
    check_all_ranks_close(C_local, C_golden, rtol=5e-3, atol=5e-3, context=f"S={S}, H={H}")


def run_ccu(seq_lens, heads, num_chunks):
    from triton.language.extra.ccu import CcuContext

    tut = load_tutorial("reverse-all2all-ccu")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    # The UDMA performance sweep adds nine long sequences to the tutorial cases.
    S_ranges = seq_lens or (tut.S_RANGES + list(range(131064, 131073)))
    H_list = heads or tut.H_LIST
    if rank == 0:
        print(
            f"CONFIG engine=reverse-a2a-ccu-event ranks={world_size} "
            f"aicore_num={driver.active.utils.get_aicore_num()} "
            f"vector_cores={driver.active.utils.get_aivector_core_num()} "
            f"block_d={tut.D} cases={len(S_ranges) * len(H_list)}",
            flush=True,
        )

    ctx = CcuContext.get()
    for S, H in select_cases((S, H) for S in S_ranges for H in H_list):
        run_case(tut, rank, world_size, S, H, num_chunks)
        # Discard cached memory tokens before releasing each case's allocations.
        ctx.clear_caches()
        gc.collect()
        torch.npu.empty_cache()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seq-lens", type=int, nargs="+")
    parser.add_argument("--heads", type=int, nargs="+")
    parser.add_argument("--num-chunks", type=int, choices=range(1, 9))
    parser.add_argument(
        "--backend",
        choices=("ccu", "udma", "mte", "compare"),
        help="Use the optional max-rank median benchmark instead of the standard EVENT_TIMING sweep",
    )
    args, remaining = parser.parse_known_args()
    run_options(remaining, strict=True)
    if any(x < 1 for x in (args.seq_lens or []) + (args.heads or [])):
        parser.error("S and H must be positive")
    if args.num_chunks is not None and args.backend in ("udma", "mte"):
        parser.error("--num-chunks requires CCU")

    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    if args.backend != "mte" and "950" not in torch.npu.get_device_name(local_rank):
        if local_rank == 0:
            print("[SKIP] This benchmark requires Ascend 950")
        return
    dist.init_process_group(backend="hccl")
    try:
        world_size = dist.get_world_size()
        print(f"[INFO] Rank {local_rank} of {world_size} initialized")
        dist.barrier()
        if args.backend is None:
            run_ccu(args.seq_lens, args.heads, args.num_chunks)
        else:
            import reverse_all2all_compare

            reverse_all2all_compare.run(args.backend, args.seq_lens, args.heads, args.num_chunks)
        if dist.get_rank() == 0:
            print(f"[INFO] Perf run passed successfully for {world_size} ranks!")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
