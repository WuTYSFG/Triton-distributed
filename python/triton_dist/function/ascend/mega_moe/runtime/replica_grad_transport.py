# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
'Symmetric-slot transport for MoonEP replica expert weight gradients.'

from dataclasses import dataclass
from typing import Optional

import torch

from .replica_weight_prefetch import (
    ReplicaWeightBuffers,
    _validate_barrier_grid,
)


def _validate_descriptor_inputs(experts_to_copy_cpu, experts_per_rank):
    """Validate the CPU replica table shared by descriptor builders."""
    if experts_to_copy_cpu.device.type != "cpu":
        raise ValueError("experts_to_copy_cpu must be a CPU tensor")
    if experts_to_copy_cpu.dtype != torch.int32:
        raise ValueError("experts_to_copy_cpu must use torch.int32")
    if experts_to_copy_cpu.ndim != 2:
        raise ValueError("experts_to_copy_cpu must have shape [world_size, B]")
    _, replica_slots = experts_to_copy_cpu.shape
    if replica_slots != experts_per_rank:
        raise ValueError(
            "the replica budget must equal experts_per_rank, got "
            f"{replica_slots} slots for {experts_per_rank} home experts"
        )


def _int32_tensor(values):
    """Return a one-dimensional CPU descriptor tensor, including empty buckets."""
    if values:
        return torch.tensor(values, dtype=torch.int32)
    return torch.empty(0, dtype=torch.int32)


def build_owner_pull_descriptors_by_home(experts_to_copy_cpu, rank, experts_per_rank):
    """Build pull descriptors grouped by home expert for the fused kernel."""
    _validate_descriptor_inputs(experts_to_copy_cpu, experts_per_rank)
    owner_start = rank * experts_per_rank
    owner_end = owner_start + experts_per_rank
    buckets = [[] for _ in range(experts_per_rank)]
    for peer, row in enumerate(experts_to_copy_cpu.tolist()):
        for slot, expert in enumerate(row):
            if owner_start <= expert < owner_end:
                buckets[expert - owner_start].append((peer, slot))
    peers, slots, homes = [], [], []
    home_offsets = [0]
    for local_expert, bucket in enumerate(buckets):
        for peer, slot in bucket:
            peers.append(peer)
            slots.append(slot)
            homes.append(local_expert)
        home_offsets.append(len(peers))
    return (
        _int32_tensor(peers), _int32_tensor(slots), _int32_tensor(homes),
        torch.tensor(home_offsets, dtype=torch.int32),
    )


def grad_push_replica_layout(experts_to_copy_cpu, rank, *, planner_bound):
    'Return a fixed capacity and (dest, home, descriptor, slot) push rows.'
    world_size, epn = experts_to_copy_cpu.shape
    by_owner = [[] for _ in range(world_size)]
    for peer, row in enumerate(experts_to_copy_cpu.tolist()):
        for slot, expert in enumerate(row):
            if expert >= 0:
                owner, home = divmod(expert, epn)
                if owner >= world_size:
                    raise ValueError("grad push replica expert is outside the EP world")
                by_owner[owner].append((home, peer, slot))

    if planner_bound:
        capacity = max(1, min(epn * (world_size - 1), epn + world_size - 2))
    else:
        capacity = world_size * epn
    if any(len(replicas) > capacity for replicas in by_owner):
        raise ValueError("MoonEP compact grad replica bound exceeded")

    rows = []
    for owner, replicas in enumerate(by_owner):
        for descriptor, (home, peer, slot) in enumerate(sorted(replicas)):
            if peer == rank and owner != rank:
                rows.append((owner, home, descriptor, slot))
    schedule = torch.full((epn, 4), -1, dtype=torch.int32)
    if rows:
        schedule[:len(rows)] = torch.tensor(rows, dtype=torch.int32)
    return capacity, schedule


@dataclass
class ReplicaGradTransport:
    "One backward's handle on the forward's symmetric replica weight tables."

    buffers: ReplicaWeightBuffers
    experts_to_copy_cpu: torch.Tensor
    experts_to_copy_device: Optional[torch.Tensor]
    rank: int
    world_size: int
    experts_per_rank: int
    num_barrier_programs: int
    gate_up_chunk_bytes: int = 16 * 1024 * 1024
    down_chunk_bytes: int = 4 * 1024 * 1024
    transport_staging_chunk_bytes: int = 256 * 1024
    acc_block: int = 4096

    def __post_init__(self):
        if self.buffers.closed:
            raise RuntimeError("the borrowed replica weight buffers were finalized")
        if self.buffers.experts_per_rank != self.experts_per_rank:
            raise ValueError("the borrowed tables do not match experts_per_rank")
        if self.buffers.rank != self.rank:
            raise ValueError("the borrowed tables belong to another rank")
        if self.experts_to_copy_cpu.device.type != "cpu":
            raise ValueError("experts_to_copy_cpu must be a CPU tensor")
        if tuple(self.experts_to_copy_cpu.shape) != (
            self.world_size, self.experts_per_rank
        ):
            raise ValueError(
                "experts_to_copy_cpu must have shape "
                f"{(self.world_size, self.experts_per_rank)}"
            )
        _validate_barrier_grid(self.num_barrier_programs)

    @property
    def gate_up_expert_shape(self) -> tuple[int, int]:
        """Per-expert ``[H, 2F]`` shape of the borrowed gate/up table."""
        return self.buffers.gate_up_expert_shape

    @property
    def down_expert_shape(self) -> tuple[int, int]:
        """Per-expert ``[H, F]`` shape of the borrowed down table."""
        return self.buffers.down_expert_shape

    @property
    def local_experts_to_copy(self) -> torch.Tensor:
        """This rank's replica row of the global ``experts_to_copy`` table."""
        return self.experts_to_copy_cpu[self.rank]

    def consumed_slots(self) -> list[int]:
        """Replica slots this rank owns, i.e. the ones its backward writes."""
        return [
            slot
            for slot, expert in enumerate(self.local_experts_to_copy.tolist())
            if expert >= 0
        ]


__all__ = ["ReplicaGradTransport"]
