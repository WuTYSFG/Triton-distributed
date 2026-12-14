# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
'Large symmetric payloads shared by serialized single-kernel layers.'

import torch


class SingleKernelWorkspace:
    def __init__(self, key, local_device, stream_id, max_routes):
        self.key = key
        self.local_device = local_device
        self.stream_id = stream_id
        self.max_routes = max_routes
        self.buffers = {}

    def check_stream(self):
        if torch.npu.current_stream(self.local_device).npu_stream != self.stream_id:
            raise RuntimeError(
                "shared single-kernel workspaces must be constructed and used "
                "on the same stream; create an operator on the caller stream")

    def tensor(self, name, elements, dtype=torch.bfloat16):
        """Allocate once at rank-uniform capacity; never regrow a live slab."""
        self.check_stream()
        mem = self.buffers.get(name)
        if mem is not None:
            if mem.numel() != elements or mem.dtype != dtype:
                raise ValueError(f"shared {name} workspace geometry changed")
            return mem
        import shmem as ash

        mem = ash.aclshmem_create_tensor(
            [elements], dtype=dtype, device_id=self.local_device)
        mem.zero_()
        self.buffers[name] = mem
        return mem


_SINGLE_KERNEL_WORKSPACES = {}


def acquire_single_kernel_workspace(*, ep_group, local_device, geometry, max_routes):
    stream_id = torch.npu.current_stream(local_device).npu_stream
    key = (ep_group, local_device, stream_id, geometry, max_routes)
    entry = _SINGLE_KERNEL_WORKSPACES.get(key)
    if entry is None:
        entry = [SingleKernelWorkspace(key, local_device, stream_id, max_routes), 0]
        _SINGLE_KERNEL_WORKSPACES[key] = entry
    entry[1] += 1
    return entry[0]


def release_single_kernel_workspace(workspace):
    entry = _SINGLE_KERNEL_WORKSPACES.get(workspace.key)
    if entry is None or entry[0] is not workspace:
        return
    entry[1] -= 1
    if entry[1]:
        return
    import shmem as ash

    for mem in reversed(list(workspace.buffers.values())):
        ash.aclshmem_free_tensor(mem)
    workspace.buffers.clear()
    del _SINGLE_KERNEL_WORKSPACES[workspace.key]
