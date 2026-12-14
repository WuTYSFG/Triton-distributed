# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compatibility exports for the shared Ascend device helpers."""

from triton_dist.function.ascend.device import (  # noqa: F401
    device_str,
    device_utils,
    multi_node_enabled,
    ncore,
    nvec,
    resolve_local_device,
    saved_device_id,
    validate_physical_aicore_count,
)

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
