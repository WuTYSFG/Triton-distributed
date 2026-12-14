# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Public operators for Ascend Mega-MoE."""

from .backward import moe_backward_triton
from .forward import FusedMoEForward
from ..runtime.weight_layout import pack_gate_up_weights
from .function import MegaMoEFunction

__all__ = [
    "FusedMoEForward",
    "pack_gate_up_weights",
    "MegaMoEFunction",
    "moe_backward_triton",
]
