# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side weight layout helpers for Ascend Mega-MoE."""

import torch


def pack_gate_up_weights(
    gate_weight_local: torch.Tensor,
    up_weight_local: torch.Tensor,
) -> torch.Tensor:
    """Pack local BF16 gate/up projections as contiguous ``[E, H, 2F]``."""
    if gate_weight_local.ndim != 3 or up_weight_local.ndim != 3:
        raise ValueError(
            "gate and up weights must have shape "
            "[experts_per_rank, ffn_size, hidden_size]"
        )
    if gate_weight_local.shape != up_weight_local.shape:
        raise ValueError(
            "gate and up weight shapes must match, got "
            f"{gate_weight_local.shape} and {up_weight_local.shape}"
        )
    if (
        gate_weight_local.dtype != torch.bfloat16
        or up_weight_local.dtype != torch.bfloat16
    ):
        raise TypeError("gate and up weights must both use torch.bfloat16")
    if gate_weight_local.device != up_weight_local.device:
        raise ValueError("gate and up weights must be on the same device")
    return torch.cat(
        (gate_weight_local.transpose(1, 2), up_weight_local.transpose(1, 2)),
        dim=2,
    ).contiguous()


__all__ = ["pack_gate_up_weights"]
