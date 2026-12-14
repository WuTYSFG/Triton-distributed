# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Configuration for the standalone Ascend Mega-MoE forward."""

from dataclasses import dataclass, field
import math
from typing import Optional


def resolve_overlap_prefetch(value=None) -> bool:
    """Explicit/saved policy wins; otherwise read the process default once."""
    if value is not None:
        if type(value) is not bool:
            raise TypeError("overlap_prefetch must be a bool")
        return value
    return True


_MAX_FC1_GEMM_ACCUMULATOR_ELEMENTS = 256 * 256
_MAX_FC2_GEMM_ACCUMULATOR_ELEMENTS = 256 * 256
_GEMM_DTYPE_NAME = "BF16"
_GEMM_DTYPE_BYTES = 2
_DEFAULT_L0_BUFFER_BYTES = 64 * 1024
_REGISTER_BASED_L0_BUFFER_BYTES = 512 * 1024

_ACTIVATIONS = (
    "swiglu",
    "situglu",
    "clamp_swiglu",
)

_MAX_REPLICA_PREFETCH_CHUNK_BYTES = 256 * 1024 * 1024


def _detect_physical_aicore_count() -> Optional[int]:
    "Return the active device's physical AICore count when available."
    try:
        from triton.backends.ascend.driver import NPUUtils

        count = NPUUtils().get_aicore_num()
    except (ImportError, AttributeError):
        return None
    return count if type(count) is int and count > 0 else None


def _default_num_aicore_programs() -> int:
    """Resolve the launch grid from CANN's active-device report."""
    count = _detect_physical_aicore_count()
    if count is None:
        raise RuntimeError(
            "cannot determine the NPU AICore count; initialize CANN before "
            "creating MoEForwardConfig"
        )
    return count


def _detect_physical_aivector_core_count() -> Optional[int]:
    """Return the active device's physical Vector-core count when available."""
    try:
        from triton.backends.ascend.driver import NPUUtils

        count = NPUUtils().get_aivector_core_num()
    except (ImportError, AttributeError):
        return None
    return count if type(count) is int and count > 0 else None


def _detect_fc_gemm_accumulator_budget() -> Optional[int]:
    "Return the active device's FP32 Cube-accumulator element budget."
    try:
        from triton.backends.ascend.driver import NPUUtils

        arch = NPUUtils().get_arch()
    except (ImportError, AttributeError):
        return None
    if isinstance(arch, str) and arch.startswith("Ascend950"):
        return 65536
    if isinstance(arch, str) and arch.startswith("Ascend910B"):
        return 32768
    return None


def _detect_gemm_l0_buffer_budgets() -> tuple[int, int]:
    "Return the active architecture's L0A and L0B capacities in bytes."
    try:
        from triton.backends.ascend.driver import NPUUtils

        arch = NPUUtils().get_arch()
    except (ImportError, AttributeError):
        arch = None
    size = (
        _REGISTER_BASED_L0_BUFFER_BYTES
        if isinstance(arch, str)
        and arch.startswith(("Ascend910_95", "Ascend950"))
        else _DEFAULT_L0_BUFFER_BYTES
    )
    return size, size


def _validate_gemm_l0_usage(
    gemm_name: str,
    block_m: int,
    block_k: int,
    block_n: int,
    l0a_budget: int,
    l0b_budget: int,
) -> None:
    "Validate BF16 GEMM operand tiles against the physical L0 buffers."
    operands = (
        ("L0A", block_m * block_k * _GEMM_DTYPE_BYTES, l0a_budget,
         f"M={block_m}, K={block_k}"),
        ("L0B", block_k * block_n * _GEMM_DTYPE_BYTES, l0b_budget,
         f"K={block_k}, N={block_n}"),
    )
    for buffer_name, used_bytes, budget_bytes, tile in operands:
        if used_bytes > budget_bytes:
            raise ValueError(
                f"{gemm_name} {buffer_name} tile requires {used_bytes} bytes "
                f"({tile}, {_GEMM_DTYPE_NAME}={_GEMM_DTYPE_BYTES} bytes per "
                f"element), exceeding the {budget_bytes}-byte capacity"
            )


@dataclass(frozen=True)
class MoEForwardConfig:
    'Stage-specific launch and tiling parameters.'

    num_aicore_programs: int = field(init=False)
    num_aivector_programs: int = field(init=False)
    receive_capacity_factor: Optional[float] = None
    dispatch_fc1_block_size_m: int = 128
    fc1_gemm_block_size_n: int = 256
    fc1_gemm_block_size_k: int = 128
    fc2_combine_block_size_m: int = 256
    fc2_gemm_block_size_n: int = 256
    fc2_gemm_block_size_k: int = 128

    activation: str = "swiglu"
    situ_beta: float = 1.0
    situ_linear_beta: Optional[float] = None
    clamp_limit: float = 7.0
    fc1_gemm_block_size_m: int = 256
    enable_moonep: bool = False
    moonep_replica_gate_up_chunk_bytes: int = 16 * 1024 * 1024
    moonep_replica_down_chunk_bytes: int = 4 * 1024 * 1024
    save_fc1_dtype: str = "bf16"
    moonep_udma_chunk_bytes: int = 64 * 1024 * 1024
    single_kernel_group_windows: Optional[int] = None
    single_kernel_dispatch_block_size_m: Optional[int] = 256
    overlap_prefetch: bool = field(default_factory=resolve_overlap_prefetch)

    def __post_init__(self):
        """Validate fused-forward settings and detect device launch limits."""
        if type(self.overlap_prefetch) is not bool:
            raise TypeError("overlap_prefetch must be a bool")
        object.__setattr__(
            self, "num_aicore_programs", _default_num_aicore_programs()
        )
        vector_count = _detect_physical_aivector_core_count()
        if vector_count is None:
            vector_count = self.num_aicore_programs
        object.__setattr__(self, "num_aivector_programs", vector_count)
        if self.num_aicore_programs < 2:
            raise ValueError("num_aicore_programs must be at least 2")

        for name, value in (
            ("dispatch_fc1_block_size_m", self.dispatch_fc1_block_size_m),
            ("fc1_gemm_block_size_m", self.fc1_gemm_block_size_m),
            ("fc1_gemm_block_size_n", self.fc1_gemm_block_size_n),
            ("fc1_gemm_block_size_k", self.fc1_gemm_block_size_k),
            ("fc2_combine_block_size_m", self.fc2_combine_block_size_m),
            ("fc2_gemm_block_size_n", self.fc2_gemm_block_size_n),
            ("fc2_gemm_block_size_k", self.fc2_gemm_block_size_k),
        ):
            if value < 16 or value & (value - 1):
                raise ValueError(f"{name} must be a power of two no smaller than 16")

        single_dispatch_m = self.single_kernel_dispatch_block_size_m
        if single_dispatch_m is None:
            object.__setattr__(
                self, "single_kernel_dispatch_block_size_m",
                self.dispatch_fc1_block_size_m,
            )
        elif (single_dispatch_m < 16
              or single_dispatch_m & (single_dispatch_m - 1)):
            raise ValueError(
                "single_kernel_dispatch_block_size_m must be None or a power "
                "of two no smaller than 16"
            )

        budget = _detect_fc_gemm_accumulator_budget()
        if budget is not None:
            for m_name, n_name in (
                ("fc1_gemm_block_size_m", "fc1_gemm_block_size_n"),
                ("fc2_combine_block_size_m", "fc2_gemm_block_size_n"),
            ):
                n_tile = getattr(self, n_name)
                m_tile = getattr(self, m_name)
                while m_tile * n_tile > budget and n_tile > 16:
                    n_tile //= 2
                if n_tile != getattr(self, n_name):
                    object.__setattr__(self, n_name, n_tile)

        if (
            self.fc1_gemm_block_size_m * self.fc1_gemm_block_size_n
            > _MAX_FC1_GEMM_ACCUMULATOR_ELEMENTS
        ):
            raise ValueError(
                "fc1 GEMM M*N tile must be no larger than "
                f"{_MAX_FC1_GEMM_ACCUMULATOR_ELEMENTS} elements on the current "
                "Ascend backend"
            )

        if (
            self.fc2_combine_block_size_m * self.fc2_gemm_block_size_n
            > _MAX_FC2_GEMM_ACCUMULATOR_ELEMENTS
        ):
            raise ValueError(
                "FC2 GEMM M*N tile must be no larger than "
                f"{_MAX_FC2_GEMM_ACCUMULATOR_ELEMENTS} elements on the current "
                "Ascend backend"
            )

        l0a_budget, l0b_budget = _detect_gemm_l0_buffer_budgets()
        _validate_gemm_l0_usage(
            "FC1 GEMM",
            self.fc1_gemm_block_size_m,
            self.fc1_gemm_block_size_k,
            self.fc1_gemm_block_size_n,
            l0a_budget,
            l0b_budget,
        )
        _validate_gemm_l0_usage(
            "FC2 GEMM",
            self.fc2_combine_block_size_m,
            self.fc2_gemm_block_size_k,
            self.fc2_gemm_block_size_n,
            l0a_budget,
            l0b_budget,
        )

        if self.receive_capacity_factor is not None:
            if (type(self.receive_capacity_factor) not in (int, float)
                    or not math.isfinite(self.receive_capacity_factor)):
                raise TypeError("receive_capacity_factor must be a finite float or None")
            if self.receive_capacity_factor < 1.0:
                raise ValueError("receive_capacity_factor must be at least 1")
        if self.activation not in _ACTIVATIONS:
            raise ValueError(
                "activation must be one of "
                + ", ".join(repr(value) for value in _ACTIVATIONS)
            )
        if not (type(self.situ_beta) is float or type(self.situ_beta) is int):
            raise TypeError("situ_beta must be a float")
        if not math.isfinite(self.situ_beta):
            raise ValueError("situ_beta must be finite")
        if float(self.situ_beta) <= 0.0:
            raise ValueError("situ_beta must be positive")
        if self.situ_linear_beta is not None:
            if not (
                type(self.situ_linear_beta) is float
                or type(self.situ_linear_beta) is int
            ):
                raise TypeError("situ_linear_beta must be a float or None")
            if not math.isfinite(self.situ_linear_beta):
                raise ValueError("situ_linear_beta must be finite when set")
            if float(self.situ_linear_beta) <= 0.0:
                raise ValueError("situ_linear_beta must be positive when set")
        if not (type(self.clamp_limit) is float or type(self.clamp_limit) is int):
            raise TypeError("clamp_limit must be a float")
        if not math.isfinite(self.clamp_limit):
            raise ValueError("clamp_limit must be finite")
        if float(self.clamp_limit) <= 0.0:
            raise ValueError("clamp_limit must be positive")
        if type(self.enable_moonep) is not bool:
            raise TypeError("enable_moonep must be a bool")
        if self.save_fc1_dtype not in ("bf16", "fp8", "fp16"):
            raise ValueError(
                'save_fc1_dtype must be "bf16", "fp8" or "fp16"')
        windows = self.single_kernel_group_windows
        if windows is not None and (type(windows) is not int or not 1 <= windows <= 64
                                    or windows & (windows - 1)):
            raise ValueError("single_kernel_group_windows must be None or a power of two in [1, 64]")
        if windows is None:
            object.__setattr__(self, "single_kernel_group_windows", 32)
        if self.fc1_gemm_block_size_m != self.fc2_combine_block_size_m:
            raise ValueError("single-kernel forward requires matching FC1 and FC2 M tiles")
        if (type(self.moonep_udma_chunk_bytes) is not int
                or not 0 < self.moonep_udma_chunk_bytes < 256 * 1024 * 1024
                or self.moonep_udma_chunk_bytes % 2):
            raise ValueError("moonep_udma_chunk_bytes must be even and in (0, 256 MiB)")
        if (
            type(self.moonep_replica_gate_up_chunk_bytes) is not int
            or self.moonep_replica_gate_up_chunk_bytes <= 0
            or self.moonep_replica_gate_up_chunk_bytes
            >= _MAX_REPLICA_PREFETCH_CHUNK_BYTES
            or self.moonep_replica_gate_up_chunk_bytes % 2
        ):
            raise ValueError(
                "moonep_replica_gate_up_chunk_bytes must be a positive even "
                "integer smaller than 256 MiB"
            )
        if (
            type(self.moonep_replica_down_chunk_bytes) is not int
            or self.moonep_replica_down_chunk_bytes <= 0
            or self.moonep_replica_down_chunk_bytes
            >= _MAX_REPLICA_PREFETCH_CHUNK_BYTES
            or self.moonep_replica_down_chunk_bytes % 2
        ):
            raise ValueError(
                "moonep_replica_down_chunk_bytes must be a positive even "
                "integer smaller than 256 MiB"
            )

    def resolved_receive_capacity_factor(self, world_size: int) -> float:
        'Return the configured capacity, or the safe default.'
        if self.receive_capacity_factor is None:
            if self.enable_moonep:
                return 2.0
            return float(world_size)
        return float(self.receive_capacity_factor)


__all__ = ["MoEForwardConfig"]
