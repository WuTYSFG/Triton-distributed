# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Local NPU selection and cached device-capability queries."""

from functools import lru_cache
import os
from typing import Optional


def multi_node_enabled() -> bool:
    """Whether multi-node device resolution is active (default off)."""
    return os.environ.get("MEGAMOE_MULTI_NODE", "0") == "1"


def resolve_local_device(pe_rank: int) -> int:
    """Return the local NPU ordinal for symmetric allocation and device selection."""
    if multi_node_enabled():
        import torch
        import torch_npu  # noqa: F401

        return int(torch.npu.current_device())
    return pe_rank


def saved_device_id(saved: Optional[dict]) -> int:
    """Return a saved context's local device, falling back to its PE rank."""
    if saved is not None and saved.get("local_device") is not None:
        return int(saved["local_device"])
    if saved is None:
        raise ValueError("saved contract dict is required")
    return resolve_local_device(int(saved["ep_rank"]))


def device_str(dev: int) -> str:
    """Return the canonical torch device spelling for a local ordinal."""
    return f"npu:{dev}"


@lru_cache(maxsize=1)
def _reused_device_utils():
    from triton.backends.ascend.driver import NPUUtils

    return NPUUtils()


def device_utils():
    """Query device properties through a reusable driver object."""
    return _reused_device_utils()


def validate_physical_aicore_count(value):
    """Require an exact positive device-reported physical AICore count."""
    if type(value) is not int or value <= 0:
        raise RuntimeError(
            f"physical AICore count must be a positive integer, got {value!r}"
        )
    return value


def ncore():
    """Return the device-reported physical AICore count."""
    return validate_physical_aicore_count(device_utils().get_aicore_num())


def nvec():
    """Return the device-reported physical AIVector core count."""
    value = device_utils().get_aivector_core_num()
    if type(value) is not int or value <= 0:
        return ncore()
    return value


__all__ = [
    "multi_node_enabled",
    "resolve_local_device",
    "saved_device_id",
    "device_str",
    "device_utils",
    "validate_physical_aicore_count",
    "ncore",
    "nvec",
]
