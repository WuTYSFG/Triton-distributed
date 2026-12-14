# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Device regression for bounded gradient windows, including repeated reuse."""

import pytest
import torch
import torch.distributed as dist
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton.language.extra.cann.extension import sub_vec_id
from triton_dist.language.extra import libshmem_device

from triton_dist.function.ascend.mega_moe.runtime.backward_config import (
    DEFAULT_GRAD_PULL_BUFFER_DEPTH,
)
from triton_dist.kernels.ascend.mega_moe.common import ncore
from triton_dist.kernels.ascend.mega_moe.replica_grad_reduce import (
    consume_grad_pull_ring,
    produce_grad_pull_ring,
    reset_grad_pull_ring,
)
from triton_dist.test.ascend.mega_moe_full import _moe_dist_testkit as kit


@triton.jit
def _pull_probe(source, acc, stage, ready, consumed, peers, slots, offsets,
                elems, BUFFER_DEPTH: tl.constexpr, CHUNK: tl.constexpr,
                LOCAL_RANK: tl.constexpr, ACTIVE_CORES: tl.constexpr):
    pid = tl.program_id(0)
    with al.scope(core_mode="vector", disable_auto_sync=True):
        if sub_vec_id() == 1 and pid < ACTIVE_CORES:
            reset_grad_pull_ring(pid, ready, consumed, BUFFER_DEPTH)
    libshmem_device.barrier_all()
    with al.scope(core_mode="vector", disable_auto_sync=True):
        if sub_vec_id() == 0 and pid < ACTIVE_CORES:
            consume_grad_pull_ring(
                pid, ACTIVE_CORES, acc, stage, ready, consumed, offsets,
                elems, 2, CHUNK, BUFFER_DEPTH, 8192, LOCAL_RANK)
        elif sub_vec_id() == 1 and pid < ACTIVE_CORES:
            produce_grad_pull_ring(
                pid, ACTIVE_CORES, source, stage, ready, consumed,
                peers, slots, offsets, elems, 2, CHUNK, BUFFER_DEPTH, LOCAL_RANK)
    libshmem_device.barrier_all()


def _worker(rank, world_size):
    with kit.aclshmem_session(
            rank, world_size, kit.get_ash_size_bytes(default_gb=2), enable_udma=True):
        cores, chunk, elems = ncore(), 8192, 65 * 8192 + 13
        device = f"npu:{rank}"
        source = kit.ash.aclshmem_create_tensor(
            [2 * elems], dtype=torch.bfloat16, device_id=rank)
        stage = kit.ash.aclshmem_create_tensor(
            [cores * DEFAULT_GRAD_PULL_BUFFER_DEPTH * chunk], dtype=torch.bfloat16, device_id=rank)
        ready = kit.ash.aclshmem_create_tensor(
            [16 * cores * DEFAULT_GRAD_PULL_BUFFER_DEPTH], dtype=torch.int32, device_id=rank)
        consumed = kit.ash.aclshmem_create_tensor(
            [16 * cores * DEFAULT_GRAD_PULL_BUFFER_DEPTH], dtype=torch.int32, device_id=rank)
        try:
            for active in (min(2, cores), cores):
                for buffer_depth in (1, DEFAULT_GRAD_PULL_BUFFER_DEPTH):
                    for epoch in range(6):
                        # Two issuers exercise several peers per issuer, as
                        # EP>ncore does. Also cover local descriptors, empty
                        # homes/ranks, partial chunks and changed fan-in.
                        peers = [p for p in range(world_size) if p != rank]
                        groups = [peers, peers[:epoch % 4]]
                        if epoch == 2:
                            groups = [list(range(world_size)), [rank]]
                        if epoch == 5 and rank == world_size - 1:
                            groups = [[], []]
                        flat = [p for group in groups for p in group]
                        slots = [home for home, group in enumerate(groups)
                                 for _ in group]
                        offsets = [0, len(groups[0]), len(flat)]
                        metadata = [torch.tensor(x, dtype=torch.int32, device=device)
                                    for x in (flat, slots, offsets)]
                        torch.manual_seed(6300 + epoch * world_size + rank)
                        source.copy_(torch.randn_like(source))
                        copies = [torch.empty_like(source) for _ in range(world_size)]
                        dist.all_gather(copies, source)
                        seed = torch.randn(2, elems, dtype=torch.float32, device=device)
                        expected = seed.clone()
                        for home, group in enumerate(groups):
                            for peer in group:
                                expected[home].add_(copies[peer].view(2, elems)[home].float())
                        actual = seed.clone()
                        _pull_probe[(cores, 1, 1)](
                            source, actual, stage, ready, consumed, *metadata, elems,
                            BUFFER_DEPTH=buffer_depth, CHUNK=chunk, LOCAL_RANK=rank,
                            ACTIVE_CORES=active)
                        torch.npu.synchronize()
                        assert torch.equal(actual, expected), (
                            rank, active, buffer_depth, epoch,
                            (actual - expected).abs().max().item())
        finally:
            for tensor in (consumed, ready, stage, source):
                kit.ash.aclshmem_free_tensor(tensor)


@pytest.mark.dist
@pytest.mark.functional
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_bounded_replica_grad_pull(dist_test, world_size):
    dist_test(_worker, world_size=world_size)
