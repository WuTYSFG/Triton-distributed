# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Reusable backward storage, epochs and their ownership boundaries."""

import torch

from triton_dist.function.ascend.mega_moe.runtime.device import saved_device_id


_PERSISTENT_KEYS = (
    "_mega_redispatch_buf",  # Symmetric hidden-state redispatch buffer.
    "_mega_combine_buf",  # Symmetric combine-return buffer.
    "_bwd_tile_signal_mem",  # Shared backward tile-readiness signals.
    "_bwd_tile_signal_epoch",  # Epoch for backward tile-readiness signals.
    "_mega_rref_rb",  # Scratch space for replica weight reprefetch.
    "_mega_repref_desc_ids",  # Descriptor IDs for replica weight reprefetch.
)

_SYMMETRIC_KEYS = {
    "_mega_redispatch_buf",  # Symmetric hidden-state redispatch buffer.
    "_mega_combine_buf",  # Symmetric combine-return buffer.
    "_bwd_tile_signal_mem",  # Shared backward tile-readiness signals.
}


class BackwardWorkspace:
    """Own reusable buffers and epochs for serialized backward calls."""

    def __init__(self, local_device):
        self.local_device = local_device
        self.entries = {}

    def bind(self, saved):
        """Attach reusable entries to one per-forward saved snapshot."""
        saved["_backward_workspace"] = self
        for key, value in self.entries.items():
            saved[key] = value

    def retain(self, saved):
        """Retain entries produced by a completed backward call."""
        for key in _PERSISTENT_KEYS:
            if key in saved:
                self.entries[key] = saved[key]

    def release(self):
        """Release symmetric buffers after the operator has synchronized its ranks."""
        import shmem as ash

        released = set()
        for key in _SYMMETRIC_KEYS:
            tensor = self.entries.get(key)
            if tensor is not None and id(tensor) not in released:
                ash.aclshmem_free_tensor(tensor)
                released.add(id(tensor))
        self.entries.clear()


def _ensure_bwd_signal(saved, key, world, experts_per_rank, max_bwd_tiles):
    """Allocate a named backward signal buffer on first use."""
    import shmem as ash

    try:
        bound = max(
            1, -(-int(saved["batch_size"]) * int(saved["topk"]) // 64)
        )
    except (KeyError, TypeError, ValueError):
        bound = max_bwd_tiles
    signal_mem = saved.get(key)
    if signal_mem is None:
        signal_mem = ash.aclshmem_create_tensor(
            [world * experts_per_rank * max(max_bwd_tiles, bound) * 16],
            dtype=torch.int32,
            device_id=saved_device_id(saved),
        )
        signal_mem.zero_()
        saved[key] = signal_mem
    return signal_mem


def _ensure_bwd_signal_mem(saved, world, experts_per_rank, max_bwd_tiles):
    """Allocate the shared backward tile-signal buffer on first use."""
    return _ensure_bwd_signal(
        saved, "_bwd_tile_signal_mem", world, experts_per_rank, max_bwd_tiles)


def _ensure_bwd_x_signal_mem(saved, world, experts_per_rank, max_bwd_tiles):
    """Allocate the independent X-ready signal buffer on first use."""
    return _ensure_bwd_signal(
        saved, "_bwd_x_signal_mem", world, experts_per_rank, max_bwd_tiles)


def _ensure_mega_combine_buf(saved, elems, gate_pad):
    """Return the dedicated symmetric combine-return buffer."""
    import shmem as ash

    workspace = saved.get("_single_kernel_workspace")
    if workspace is not None:
        capacity = workspace.max_routes * (int(saved["hidden_dim"]) + gate_pad)
        if elems > capacity:
            raise ValueError("shared backward combine capacity exceeded")
        return workspace.tensor("backward_combine", capacity)
    mem = saved.get("_mega_combine_buf")
    if mem is not None and mem.numel() >= elems:
        return mem
    if mem is not None:
        ash.aclshmem_free_tensor(mem)
    mem = ash.aclshmem_create_tensor(
        [elems], dtype=torch.bfloat16, device_id=saved_device_id(saved)
    )
    mem.zero_()
    saved["_mega_combine_buf"] = mem
    return mem


def _ensure_mega_redispatch_buf(saved, elems):
    """Return the symmetric hidden-state re-dispatch buffer."""
    import shmem as ash

    workspace = saved.get("_single_kernel_workspace")
    if workspace is not None:
        factor = 2 if saved.get("use_moonep") else int(saved["world_size"]) + 1
        capacity = workspace.max_routes * factor * int(saved["hidden_dim"])
        if elems > capacity:
            raise ValueError("shared backward redispatch capacity exceeded")
        return workspace.tensor("backward_redispatch", capacity)
    mem = saved.get("_mega_redispatch_buf")
    if mem is not None and mem.numel() >= elems:
        return mem
    if mem is not None:
        ash.aclshmem_free_tensor(mem)
    mem = ash.aclshmem_create_tensor(
        [elems], dtype=torch.bfloat16, device_id=saved_device_id(saved)
    )
    mem.zero_()
    saved["_mega_redispatch_buf"] = mem
    return mem


def _ensure_mega_signal_local(saved, key, slots):
    """Return a local readiness signal buffer with the requested capacity."""
    import shmem as ash

    mem = saved.get(key)
    if mem is not None and mem.numel() >= slots * 16:
        return mem
    if mem is not None:
        ash.aclshmem_free_tensor(mem)
    mem = ash.aclshmem_create_tensor(
        [slots * 16], dtype=torch.int32, device_id=saved_device_id(saved)
    )
    mem.zero_()
    saved[key] = mem
    return mem


def _allocate_mega_phase_scratch(rows, hidden, ffn, dtype, device, *, reuse):
    """Allocate phase temporaries, sharing storage when their lifetimes disjoint."""
    if not reuse:
        return (
            torch.empty(rows, ffn, dtype=dtype, device=device),
            torch.empty(rows, ffn, dtype=dtype, device=device),
            torch.empty(rows, hidden, dtype=dtype, device=device),
        )
    storage = torch.empty(rows * max(2 * ffn, hidden), dtype=dtype, device=device)
    early_elements = rows * ffn
    return (
        storage[:early_elements].view(rows, ffn),
        storage[early_elements:2 * early_elements].view(rows, ffn),
        storage[:rows * hidden].view(rows, hidden),
    )


def _allocate_mega_weight_grads(
    experts, home_experts, hidden, ffn, dtype, device,
    *, split, forward_workspace=None,
):
    """Allocate home gradients and borrow compatible replica-gradient scratch."""
    home = home_experts if split else experts
    gate_up = torch.empty((home, 2 * ffn, hidden), dtype=dtype, device=device)
    down = torch.empty((home, hidden, ffn), dtype=dtype, device=device)
    if not split:
        return gate_up, down, gate_up, down
    workspace = forward_workspace
    if (
        workspace is not None
        and workspace.stream_id != torch.npu.current_stream(device).npu_stream
    ):
        workspace = None

    def borrow(name, shape):
        count = shape[0] * shape[1] * shape[2]
        storage = getattr(workspace, name, None)
        if (
            storage is not None
            and storage.dtype == dtype
            and storage.device == torch.device(device)
            and storage.is_contiguous()
            and storage.numel() >= count
        ):
            return storage.view(-1)[:count].view(shape)
        return torch.empty(shape, dtype=dtype, device=device)

    replicas = experts - home_experts
    return (
        gate_up, down,
        borrow("fc2_output", (replicas, 2 * ffn, hidden)),
        borrow("weighted_activation", (replicas, hidden, ffn)),
    )


__all__ = ["BackwardWorkspace"]
