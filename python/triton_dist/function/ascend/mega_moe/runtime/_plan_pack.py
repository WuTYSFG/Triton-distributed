# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Pooled pinned-host buffers for asynchronous plan and descriptor transfers."""

import threading

import torch


class _PinnedEntry:
    """One reusable pinned allocation and its latest transfer event."""

    __slots__ = ("buf", "event", "in_use")

    def __init__(self, numel, dtype):
        self.buf = torch.empty(numel, dtype=dtype, pin_memory=True, device="cpu")
        self.event = None
        self.in_use = False

    def is_reusable(self, numel):
        return (
            not self.in_use
            and self.buf.numel() >= numel
            and (self.event is None or self.event.query())
        )


class _PinnedBufferPool:
    """Allocate or recycle pinned entries for one device/dtype pair."""

    def __init__(self):
        self.entries = []

    def acquire(self, numel, dtype):
        with _POOLS_LOCK:
            for entry in self.entries:
                if entry.is_reusable(numel):
                    entry.in_use = True
                    return entry
            entry = _PinnedEntry(max(numel, 64), dtype)
            entry.in_use = True
            self.entries.append(entry)
            return entry


_POOLS = {}
_POOLS_LOCK = threading.Lock()


def _get_pool(device, dtype):
    key = (str(device), dtype)
    with _POOLS_LOCK:
        pool = _POOLS.get(key)
        if pool is None:
            pool = _PinnedBufferPool()
            _POOLS[key] = pool
        return pool


def _record_transfer(entry):
    event = torch.npu.Event()
    event.record()
    entry.event = event
    return event


class PlanPackHolder:
    """One staged D2H transfer and its pinned-buffer lifetime."""

    __slots__ = ("buf", "event", "entry", "layout")

    def __init__(self, buf, event, entry, layout):
        self.buf = buf
        self.event = event
        self.entry = entry
        self.layout = layout

    def read(self):
        """Block until the copy retires, then return the pinned flat tensor."""
        self.event.synchronize()
        return self.buf

    def value(self, name):
        offset, length = self.layout[name]
        if length == 1:
            return int(self.buf[offset])
        values = self.buf[offset:offset + length].tolist()
        return [int(value) for value in values]

    def release(self):
        entry = getattr(self, "entry", None)
        if entry is not None:
            self.entry = None
            with _POOLS_LOCK:
                entry.in_use = False

    def __del__(self):
        self.release()


def pinned_d2h(flat_dev, layout):
    """Asynchronously copy one flat device tensor into pinned host memory."""
    if flat_dev.dim() != 1:
        raise ValueError("pinned_d2h takes a flat 1D device tensor")
    entry = _get_pool(flat_dev.device, flat_dev.dtype).acquire(
        flat_dev.numel(), flat_dev.dtype
    )
    try:
        view = entry.buf[:flat_dev.numel()]
        view.copy_(flat_dev, non_blocking=True)
        event = _record_transfer(entry)
        return PlanPackHolder(view, event, entry, layout)
    except Exception:
        torch.npu.synchronize(flat_dev.device)
        with _POOLS_LOCK:
            entry.in_use = False
        raise


def pinned_h2d(host, device):
    """Copy host data to a device through a pooled pinned staging buffer."""
    shape = host.shape
    if host.dim() != 1:
        host = host.reshape(-1)
    host = host.contiguous()
    entry = _get_pool(device, host.dtype).acquire(host.numel(), host.dtype)
    pinned = entry.buf[:host.numel()]
    pinned.copy_(host)
    dev = torch.empty(host.numel(), dtype=host.dtype, device=device)
    dev.copy_(pinned, non_blocking=True)
    _record_transfer(entry)
    with _POOLS_LOCK:
        entry.in_use = False
    return dev.view(shape)


__all__ = ["PlanPackHolder", "pinned_h2d", "pinned_d2h"]
