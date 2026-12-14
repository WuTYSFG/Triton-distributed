# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Lifecycle and synchronous owner-push prefetch for replica expert weights."""

import os
from dataclasses import dataclass
from math import prod
from typing import Optional

import torch

from triton_dist.function.ascend.mega_moe.runtime.device import ncore
from triton_dist.function.ascend.mega_moe.runtime.putmem import (
    _ACLSHMEM_PUTMEM_MAX_BYTES,
)


_BF16_BYTES = 2
_MAX_WEIGHT_CHUNKS = 4096


def _partial_gradient_dtype(*, single_kernel=False):
    'Keep mega-recompute UDMA-pull partials in FP32 until owner reduction.'
    transport = os.environ.get(
        "MOE_MEGA_GRAD_TRANSPORT", "udma_pull" if single_kernel else "udma")
    if (os.environ.get("MOE_SAVED_RECOMPUTE", "1") == "1"
            and transport == "udma_pull"):
        return torch.float32
    return torch.bfloat16


def _require_positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_barrier_grid(num_barrier_programs: int) -> None:
    _require_positive_int("num_barrier_programs", num_barrier_programs)
    physical_aicore_count = ncore()
    if num_barrier_programs != physical_aicore_count:
        raise ValueError(
            "num_barrier_programs must equal the physical AICore count "
            f"{physical_aicore_count}, got {num_barrier_programs}"
        )


def _validate_chunk_bytes(chunk_bytes: int) -> int:
    """Return BF16 elements per RMA chunk after checking the putmem limit."""
    _require_positive_int("chunk_bytes", chunk_bytes)
    if chunk_bytes >= _ACLSHMEM_PUTMEM_MAX_BYTES:
        raise ValueError("chunk_bytes must be smaller than 256 MiB")
    if chunk_bytes % _BF16_BYTES:
        raise ValueError("chunk_bytes must be aligned to the BF16 element size")
    return chunk_bytes // _BF16_BYTES


def _num_chunks(elements_per_expert: int, chunk_elements: int) -> int:
    _require_positive_int("elements_per_expert", elements_per_expert)
    _require_positive_int("chunk_elements", chunk_elements)
    chunks = (elements_per_expert + chunk_elements - 1) // chunk_elements
    if chunks > _MAX_WEIGHT_CHUNKS:
        raise ValueError(
            "chunk_bytes would require too many compile-time RMA chunks; "
            "use a larger chunk size"
        )
    return chunks


def replica_weight_push_geometry(
    elements_per_expert: int,
    *,
    chunk_bytes: int,
) -> tuple[int, int]:
    """Return ``(chunk_elements, num_chunks)`` for an in-kernel push."""
    chunk_elements = _validate_chunk_bytes(chunk_bytes)
    return chunk_elements, _num_chunks(elements_per_expert, chunk_elements)


def _validate_local_weight_pair(
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> tuple[int, int, int]:
    named_weights = {
        "gate_up_weight": gate_up_weight,
        "down_weight": down_weight,
    }
    for name, weight in named_weights.items():
        if weight.ndim != 3:
            raise ValueError(f"{name} must have [expert, K, N] layout")
        if weight.dtype != torch.bfloat16:
            raise TypeError(f"{name} must use torch.bfloat16, got {weight.dtype}")
        dense = (is_dense_gate_up(weight) if name == "gate_up_weight"
                 else weight.is_contiguous())
        if not dense:
            raise ValueError(f"{name} must be contiguous")
        if any(dimension <= 0 for dimension in weight.shape):
            raise ValueError(f"{name} dimensions must all be positive")

    if gate_up_weight.device != down_weight.device:
        raise ValueError("gate_up_weight and down_weight must be on one device")
    if gate_up_weight.shape[0] != down_weight.shape[0]:
        raise ValueError("gate_up_weight and down_weight expert counts differ")
    if gate_up_weight.shape[1] != down_weight.shape[1]:
        raise ValueError("gate_up_weight and down_weight hidden sizes differ")
    if gate_up_weight.shape[2] != 2 * down_weight.shape[2]:
        raise ValueError(
            "gate_up_weight output size must be twice down_weight's FFN size"
        )

    experts_per_rank = gate_up_weight.shape[0]
    gate_up_elements = prod(gate_up_weight.shape[1:])
    down_elements = prod(down_weight.shape[1:])
    return experts_per_rank, gate_up_elements, down_elements


def is_dense_gate_up(weight):
    """Logical [E,H,2F], backed by either dense [E,H,2F] or [E,2F,H]."""
    return (weight.ndim == 3 and
            (weight.is_contiguous() or weight.transpose(1, 2).is_contiguous()))


def gate_up_layout_matches(home, replica):
    """Flat RMA needs identical per-expert physical ordering at both ends."""
    return (is_dense_gate_up(home) and is_dense_gate_up(replica)
            and home.shape[1:] == replica.shape[1:]
            and ((home.is_contiguous() and replica.is_contiguous())
                 or (home.transpose(1, 2).is_contiguous()
                     and replica.transpose(1, 2).is_contiguous())))


@dataclass
class ReplicaWeightBuffers:
    """Two fixed-``B=epn`` symmetric replica tables owned by one operator."""

    gate_up_mem: Optional[torch.Tensor]
    down_mem: Optional[torch.Tensor]
    experts_per_rank: int
    gate_up_expert_shape: tuple[int, int]
    down_expert_shape: tuple[int, int]
    rank: int
    local_device: Optional[int] = None
    push_epoch: int = 0
    grad_push_scratch: Optional[dict] = None
    grad_pull_scratch: Optional[dict] = None
    gate_up_native_layout: bool = False
    partial_gradient_dtype: torch.dtype = torch.bfloat16

    def ensure_grad_pull_scratch(
            self, num_cores, buffer_depth, gu_chunk, dn_chunk) -> dict:
        'Fixed-size symmetric UDMA read windows, independent of EP/fan-in.'
        for name, value in (("num_cores", num_cores),
                            ("buffer_depth", buffer_depth),
                            ("gu_chunk", gu_chunk), ("dn_chunk", dn_chunk)):
            _require_positive_int(name, value)
        if buffer_depth & (buffer_depth - 1):
            raise ValueError("gradient pull buffer depth must be a power of two")
        key = (
            num_cores, buffer_depth, gu_chunk, dn_chunk,
            self.partial_gradient_dtype,
        )
        if self.grad_pull_scratch is not None:
            if self.grad_pull_scratch["key"] != key:
                raise ValueError("gradient pull geometry changed on live buffers")
            return self.grad_pull_scratch
        import shmem as ash

        dev = self.rank if self.local_device is None else self.local_device
        cells = num_cores * buffer_depth
        scratch = {"key": key}
        for name, count, dtype in (
            ("staging_gu", cells * gu_chunk, self.partial_gradient_dtype),
            ("staging_dn", cells * dn_chunk, self.partial_gradient_dtype),
            ("arr_gu", 16 * cells, torch.int32),
            ("arr_dn", 16 * cells, torch.int32),
            ("cred_gu", 16 * cells, torch.int32),
            ("cred_dn", 16 * cells, torch.int32),
        ):
            scratch[name] = ash.aclshmem_create_tensor([count], dtype=dtype, device_id=dev)
        self.grad_pull_scratch = scratch
        return scratch

    def ensure_grad_push_scratch(
        self, gu_tasks, gu_chunk, dn_tasks, dn_chunk, device,
    ) -> dict:
        'Allocate (once) the symmetric grad-push staging and word slabs.'
        key = (gu_tasks, gu_chunk, dn_tasks, dn_chunk)
        cached = self.grad_push_scratch
        if cached is not None:
            if cached["key"] != key:
                raise ValueError(
                    "grad push scratch geometry changed on live buffers: "
                    f"{cached['key']} -> {key}"
                )
            return cached
        import shmem as ash

        dev = self.rank if self.local_device is None else self.local_device

        def _alloc(count, dtype):
            tensor = ash.aclshmem_create_tensor(
                [count], dtype=dtype, device_id=dev)
            tensor.zero_()
            return tensor

        gu_cells = gu_tasks
        dn_cells = dn_tasks
        gu_elements = gu_cells * gu_chunk
        dn_elements = dn_cells * dn_chunk
        staging = _alloc(max(gu_elements, dn_elements), torch.bfloat16)
        scratch = {
            "key": key,
            "staging": staging,
            "staging_gu": staging[:gu_elements],
            "staging_dn": staging[:dn_elements],
            "arr_gu": _alloc(2 * gu_cells, torch.int32),
            "arr_dn": _alloc(2 * dn_cells, torch.int32),
        }
        self.grad_push_scratch = scratch
        return scratch

    def next_push_epoch(self, floor: int = 0) -> int:
        'Mint the next push epoch, never at or below ``floor``.'
        value = max(self.push_epoch, floor) + 1
        if value >= torch.iinfo(torch.int32).max:
            raise RuntimeError(
                "replica weight push epoch exhausted; recreate the operator "
                "(or pool)")
        self.push_epoch = value
        return value

    @property
    def closed(self) -> bool:
        return self.gate_up_mem is None or self.down_mem is None

    @property
    def gate_up(self) -> torch.Tensor:
        table = self.gate_up_grad_slots
        if self.gate_up_native_layout:
            hidden, packed = self.gate_up_expert_shape
            return table.view(self.experts_per_rank, packed, hidden).transpose(1, 2)
        return table

    @property
    def gate_up_grad_slots(self) -> torch.Tensor:
        if self.gate_up_mem is None:
            raise RuntimeError("replica weight buffers have been finalized")
        count = self.experts_per_rank * prod(self.gate_up_expert_shape)
        return self.gate_up_mem[:count].view(
            self.experts_per_rank, *self.gate_up_expert_shape
        )

    @property
    def down(self) -> torch.Tensor:
        if self.down_mem is None:
            raise RuntimeError("replica weight buffers have been finalized")
        count = self.experts_per_rank * prod(self.down_expert_shape)
        return self.down_mem[:count].view(
            self.experts_per_rank, *self.down_expert_shape
        )

    @property
    def gate_up_partial_grad_slots(self) -> torch.Tensor:
        if self.gate_up_mem is None:
            raise RuntimeError("replica weight buffers have been finalized")
        return self.gate_up_mem.view(self.partial_gradient_dtype).view(
            self.experts_per_rank, *self.gate_up_expert_shape)

    @property
    def down_partial_grad_slots(self) -> torch.Tensor:
        if self.down_mem is None:
            raise RuntimeError("replica weight buffers have been finalized")
        return self.down_mem.view(self.partial_gradient_dtype).view(
            self.experts_per_rank, *self.down_expert_shape)

    def finalize(self) -> None:
        """Collectively release both symmetric tables; the call is idempotent."""
        import shmem as ash

        if self.grad_pull_scratch is not None:
            for name in ("cred_dn", "cred_gu", "arr_dn", "arr_gu",
                         "staging_dn", "staging_gu"):
                ash.aclshmem_free_tensor(self.grad_pull_scratch[name])
            self.grad_pull_scratch = None
        if self.grad_push_scratch is not None:
            for name in ("arr_dn", "arr_gu", "staging"):
                ash.aclshmem_free_tensor(self.grad_push_scratch[name])
            self.grad_push_scratch = None
        if self.down_mem is not None:
            ash.aclshmem_free_tensor(self.down_mem)
            self.down_mem = None
        if self.gate_up_mem is not None:
            ash.aclshmem_free_tensor(self.gate_up_mem)
            self.gate_up_mem = None


def allocate_replica_weight_buffers(
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    local_device: Optional[int] = None,
    single_kernel: bool = False,
) -> ReplicaWeightBuffers:
    'Allocate equal-shaped symmetric replica tables on every EP rank.'
    _require_positive_int("world_size", world_size)
    if type(rank) is not int or not 0 <= rank < world_size:
        raise ValueError("rank must be an integer in [0, world_size)")
    experts_per_rank, gate_up_elements, down_elements = (
        _validate_local_weight_pair(gate_up_weight, down_weight)
    )

    import shmem as ash

    if ash.my_pe() != rank or ash.pe_count() != world_size:
        raise ValueError(
            "replica prefetch requires the EP group to match the ACLSHMEM world"
        )

    partial_dtype = _partial_gradient_dtype(single_kernel=single_kernel)
    storage_factor = 2 if partial_dtype == torch.float32 else 1
    dev = rank if local_device is None else local_device
    gate_up_mem = ash.aclshmem_create_tensor(
        [experts_per_rank * gate_up_elements * storage_factor],
        dtype=torch.bfloat16,
        device_id=dev,
    )
    try:
        down_mem = ash.aclshmem_create_tensor(
            [experts_per_rank * down_elements * storage_factor],
            dtype=torch.bfloat16,
            device_id=dev,
        )
    except Exception:
        ash.aclshmem_free_tensor(gate_up_mem)
        raise

    return ReplicaWeightBuffers(
        gate_up_mem=gate_up_mem,
        down_mem=down_mem,
        experts_per_rank=experts_per_rank,
        gate_up_expert_shape=tuple(gate_up_weight.shape[1:]),
        down_expert_shape=tuple(down_weight.shape[1:]),
        rank=rank,
        local_device=dev,
        gate_up_native_layout=not gate_up_weight.is_contiguous(),
        partial_gradient_dtype=partial_dtype,
    )


_REPLICA_POOL: dict[tuple, list] = {}


def acquire_replica_weight_buffers(
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    local_device: Optional[int] = None,
    scope=None,
    single_kernel: bool = False,
) -> tuple[ReplicaWeightBuffers, bool]:
    'Take a pooled handle; returns ``(buffers, fresh)``.'
    experts_per_rank, _, _ = _validate_local_weight_pair(
        gate_up_weight, down_weight
    )
    key = (
        scope,
        local_device,
        world_size,
        experts_per_rank,
        tuple(gate_up_weight.shape[1:]),
        tuple(down_weight.shape[1:]),
        not gate_up_weight.is_contiguous(),
        _partial_gradient_dtype(single_kernel=single_kernel),
    )
    entry = _REPLICA_POOL.get(key)
    if entry is not None and not entry[0].closed:
        entry[1] += 1
        return entry[0], False
    buffers = allocate_replica_weight_buffers(
        gate_up_weight, down_weight, rank=rank, world_size=world_size,
        local_device=local_device,
        single_kernel=single_kernel,
    )
    _REPLICA_POOL[key] = [buffers, 1]
    return buffers, True


def release_replica_weight_buffers(buffers: ReplicaWeightBuffers) -> None:
    """Drop one pooled reference; the last one frees the symmetric tables."""
    for key, entry in _REPLICA_POOL.items():
        if entry[0] is buffers:
            entry[1] -= 1
            if entry[1] <= 0:
                del _REPLICA_POOL[key]
                buffers.finalize()
            return
    buffers.finalize()


__all__ = [
    "ReplicaWeightBuffers",
    "allocate_replica_weight_buffers",
    "acquire_replica_weight_buffers",
    "release_replica_weight_buffers",
]
