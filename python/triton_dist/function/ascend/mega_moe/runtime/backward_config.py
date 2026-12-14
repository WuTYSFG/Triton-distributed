# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Resolved execution policies for fused backward launches."""

from dataclasses import dataclass
import os

from triton_dist.function.ascend.mega_moe import config as _config
from triton_dist.function.ascend.mega_moe.config import resolve_overlap_prefetch


# Default tiles for the fused weight-gradient GEMM.  The left operand is
# [N, M], the right operand is [M, K], and the FP32 accumulator is [N, K]:
# N=256 and K=128 fill the 128 KiB L0C accumulator, while M=128 and N=256
# fill the 64 KiB L0A tile with BF16 operands.
WGRAD_BLOCK_M = 128
WGRAD_BLOCK_N = 256
WGRAD_BLOCK_K = 128
WGRAD_STAGES = 2
DEFAULT_GRAD_PULL_BUFFER_DEPTH = 8


def resolve_grad_pull_buffer_depth() -> int:
    value = int(os.environ.get(
        "MOE_MEGA_GRAD_PULL_BUFFER_DEPTH",
        str(DEFAULT_GRAD_PULL_BUFFER_DEPTH),
    ))
    if value < 1 or value & (value - 1):
        raise ValueError(
            "MOE_MEGA_GRAD_PULL_BUFFER_DEPTH must be a positive power of two")
    return value


def fc1_recompute_default() -> bool:
    'True when the backward should re-derive fc1 instead of reading a save.'
    if os.environ.get("MOE_SAVED_RECOMPUTE", "1") != "1":
        return False
    explicit = os.environ.get("MEGAMOE_BWD_FC1_RECOMPUTE")
    if explicit is not None:
        return explicit == "1"
    return True


def single_metadata_reuse_enabled():
    return os.environ.get("MOE_SAVED_RECOMPUTE", "1") == "1"


def resolve_wgrad_tiles():
    """Return ``(block_m, block_n, block_k, num_stages)`` for the wgrad GEMM.

    The left operand tile is ``[block_n, block_m]`` and the right operand tile
    is ``[block_m, block_k]``, so validate the resolved tiles against the
    device's L0A/L0B and accumulator budgets instead of trusting the tuning
    defaults blindly.
    """
    block_m = int(os.environ.get("MOE_FUSED_WGRAD_BLOCK_M", WGRAD_BLOCK_M))
    block_k = int(os.environ.get("MOE_MEGA_WGRAD_BK", WGRAD_BLOCK_K))
    num_stages = int(os.environ.get("MOE_MEGA_WGRAD_NS", WGRAD_STAGES))
    for name, value in (
        ("MOE_FUSED_WGRAD_BLOCK_M", block_m),
        ("MOE_MEGA_WGRAD_BK", block_k),
        ("MOE_MEGA_WGRAD_NS", num_stages),
    ):
        if value < 1:
            raise ValueError(f"{name} must be positive")

    l0a_budget, l0b_budget = _config._detect_gemm_l0_buffer_budgets()
    # The wgrad left operand is [N, M] and the right operand is [M, K]; pass
    # the transposed view so the shared validator checks L0A=N*M*2 and
    # L0B=M*K*2.
    _config._validate_gemm_l0_usage(
        "WGRAD GEMM", WGRAD_BLOCK_N, block_m, block_k, l0a_budget, l0b_budget
    )
    accumulator_budget = _config._detect_fc_gemm_accumulator_budget()
    if (accumulator_budget is not None
            and WGRAD_BLOCK_N * block_k > accumulator_budget):
        raise ValueError(
            "WGRAD GEMM accumulator tile requires "
            f"{WGRAD_BLOCK_N * block_k} FP32 elements "
            f"(N={WGRAD_BLOCK_N}, K={block_k}), exceeding the "
            f"{accumulator_budget}-element capacity"
        )
    return block_m, WGRAD_BLOCK_N, block_k, num_stages


def backward_token_transports():
    'Return (P1 UDMA, input re-dispatch UDMA) before any device submission.'
    value = os.environ.get("MOE_MEGA_TOKEN_TRANSPORT", "udma").strip().lower()
    if value not in ("store", "udma"):
        raise ValueError("MOE_MEGA_TOKEN_TRANSPORT must be store or udma")
    enabled = value == "udma"
    if enabled:
        if os.environ.get("MOE_ASH_ENGINE", "").strip().lower() in ("mte", "roce"):
            raise ValueError("backward token UDMA requires a UDMA-capable ACLSHMEM session")
        if os.environ.get("MOE_SAVED_RECOMPUTE", "1") != "1":
            raise ValueError("UDMA re-dispatch requires MOE_SAVED_RECOMPUTE=1")
    return enabled, enabled


@dataclass(frozen=True)
class BackwardSchedule:
    name: str
    external_panels: int


_NAMES = ("legacy", "external_prepare")


def resolve_backward_schedule(*, overlap_prefetch, fc1_recompute,
                              pipeline_reprefetch=True):
    """Return the resolved schedule; raise on unsupported combinations."""
    name = os.environ.get("MOE_BWD_PREFETCH_SCHEDULE")
    if name is None:
        name = "external_prepare" if overlap_prefetch and pipeline_reprefetch else "legacy"
    else:
        name = name.strip().lower()
    if name not in _NAMES:
        raise ValueError(
            "MOE_BWD_PREFETCH_SCHEDULE must be one of " + ", ".join(_NAMES)
            + f", got {name!r}")
    if name != "legacy" and not pipeline_reprefetch:
        raise ValueError(
            f"MOE_BWD_PREFETCH_SCHEDULE={name} requires pipelined reprefetch")
    if name == "legacy":
        return BackwardSchedule("legacy", 0)
    if not overlap_prefetch:
        raise ValueError(
            f"MOE_BWD_PREFETCH_SCHEDULE={name} conflicts with "
            "overlap_prefetch=False (the in-kernel serial prefetch path)")
    return BackwardSchedule(name, 3)


def _resolve_reprefetch_options(saved):
    """Resolve re-prefetch policy before any early device submission."""
    use_moonep = bool(saved.get("use_moonep"))
    overlap = resolve_overlap_prefetch(saved.get("overlap_prefetch"))
    fused = os.environ.get("MOE_MEGA_REPREFETCH_FUSED", "1") == "1"
    pipeline = True
    if use_moonep and not overlap:
        if os.environ.get("MOE_MEGA_REPREFETCH", "1") != "1":
            raise ValueError("overlap_prefetch=False requires MOE_MEGA_REPREFETCH=1")
        fused, pipeline = True, False
    return "udma", fused, pipeline


@dataclass(frozen=True)
class BackwardExecutionConfig:
    """Validated scheduling, transport and gradient-reduction launch policy."""

    reprefetch_transport: str
    fused_reprefetch: bool
    pipeline_reprefetch: bool
    schedule: BackwardSchedule
    dispatch_udma: bool
    redispatch_udma: bool
    grad_reduce: bool
    grad_transport_mode: str

    @classmethod
    def resolve(cls, saved, grad_transport):
        """Read and validate the process policy at backward initialization."""
        transport, fused, pipeline = _resolve_reprefetch_options(saved)
        schedule = resolve_backward_schedule(
            overlap_prefetch=resolve_overlap_prefetch(saved.get("overlap_prefetch")),
            fc1_recompute=fc1_recompute_default(),
            pipeline_reprefetch=pipeline,
        )
        dispatch_udma, redispatch_udma = backward_token_transports()
        use_moonep = bool(saved.get("use_moonep"))
        grad_reduce = use_moonep and grad_transport is not None
        grad_transport_mode = os.environ.get(
            "MOE_MEGA_GRAD_TRANSPORT",
            "udma_pull" if use_moonep and saved.get("_single_kernel_snapshot") else "udma",
        )
        if grad_transport_mode not in ("udma", "udma_pull"):
            raise ValueError("MOE_MEGA_GRAD_TRANSPORT must be udma or udma_pull")
        return cls(
            reprefetch_transport=transport,
            fused_reprefetch=fused,
            pipeline_reprefetch=pipeline,
            schedule=schedule,
            dispatch_udma=dispatch_udma,
            redispatch_udma=redispatch_udma,
            grad_reduce=grad_reduce,
            grad_transport_mode=grad_transport_mode,
        )


__all__ = [
    "BackwardExecutionConfig",
    "BackwardSchedule",
    "DEFAULT_GRAD_PULL_BUFFER_DEPTH",
    "backward_token_transports",
    "fc1_recompute_default",
    "resolve_backward_schedule",
    "resolve_grad_pull_buffer_depth",
    "resolve_wgrad_tiles",
    "single_metadata_reuse_enabled",
]
