"""Public API for Ascend Mega-MoE forward and backward operators."""

from .config import MoEForwardConfig
from .ops.backward import moe_backward_triton
from .ops.forward import FusedMoEForward
from .runtime.weight_layout import pack_gate_up_weights
from .ops.function import MegaMoEFunction

__all__ = [
    "FusedMoEForward",
    "pack_gate_up_weights",
    "MegaMoEFunction",
    "moe_backward_triton",
    "MoEForwardConfig",
]
