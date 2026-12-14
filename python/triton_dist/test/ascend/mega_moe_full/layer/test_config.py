# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

from types import SimpleNamespace

import pytest

import triton_dist.function.ascend.mega_moe as mega_moe
from triton_dist.function.ascend.mega_moe import MoEForwardConfig
from triton_dist.function.ascend.mega_moe import config as config_module
from triton_dist.function.ascend.mega_moe.runtime import (
    backward_config as backward_config_module,
)
from triton_dist.function.ascend.mega_moe.runtime.putmem import (
    _validate_putmem_descriptor_capacity,
)
from triton_dist.function.ascend.mega_moe.runtime.replica_weight_prefetch import (
    _validate_chunk_bytes,
)


_PUTMEM_LIMIT_BYTES = 256 * 1024 * 1024
_L0_BUFFER_BYTES = 64 * 1024


@pytest.fixture
def config_factory(monkeypatch):
    monkeypatch.setattr(config_module, "_default_num_aicore_programs", lambda: 24)
    monkeypatch.setattr(
        config_module, "_detect_physical_aivector_core_count", lambda: 48
    )
    monkeypatch.setattr(
        config_module, "_detect_fc_gemm_accumulator_budget", lambda: None
    )
    monkeypatch.setattr(
        config_module,
        "_detect_gemm_l0_buffer_budgets",
        lambda: (_L0_BUFFER_BYTES, _L0_BUFFER_BYTES),
    )
    return MoEForwardConfig


def test_public_operators_use_static_imports():
    assert mega_moe.FusedMoEForward is not None
    assert mega_moe.MegaMoEFunction is not None
    assert mega_moe.moe_backward_triton is not None
    assert not hasattr(mega_moe, "_EXPORTS")


def test_single_kernel_switch_is_not_a_config_option(config_factory):
    assert "enable_single_kernel_forward" not in config_factory.__dataclass_fields__


def test_unused_moonep_options_are_not_config_options(config_factory):
    removed_options = {
        "moonep_fused_balanced_count",
        "moonep_fused_route_mapping",
        "moonep_enable_replica_cache",
        "moonep_replica_down_early_programs",
        "moonep_replica_down_early_descriptors_per_program",
    }
    assert removed_options.isdisjoint(config_factory.__dataclass_fields__)


@pytest.mark.parametrize(
    "option",
    (
        "moonep_udma_chunk_bytes",
        "moonep_replica_gate_up_chunk_bytes",
        "moonep_replica_down_chunk_bytes",
    ),
)
def test_putmem_chunk_config_rejects_256_mib(config_factory, option):
    with pytest.raises(ValueError, match="256 MiB"):
        config_factory(**{option: _PUTMEM_LIMIT_BYTES})


def test_putmem_chunk_config_accepts_less_than_256_mib(config_factory):
    chunk_bytes = _PUTMEM_LIMIT_BYTES - 2
    config = config_factory(
        moonep_udma_chunk_bytes=chunk_bytes,
        moonep_replica_gate_up_chunk_bytes=chunk_bytes,
        moonep_replica_down_chunk_bytes=chunk_bytes,
    )
    assert config.moonep_udma_chunk_bytes == chunk_bytes


def test_replica_weight_geometry_enforces_putmem_limit():
    with pytest.raises(ValueError, match="smaller than 256 MiB"):
        _validate_chunk_bytes(_PUTMEM_LIMIT_BYTES)
    assert _validate_chunk_bytes(_PUTMEM_LIMIT_BYTES - 2) == (
        _PUTMEM_LIMIT_BYTES - 2
    ) // 2


def test_dispatch_putmem_limit_is_per_call_not_total_buffer_size():
    row_width = _PUTMEM_LIMIT_BYTES // 2
    with pytest.raises(ValueError, match="single putmem"):
        _validate_putmem_descriptor_capacity(1, row_width)

    _validate_putmem_descriptor_capacity(1, row_width - 1)
    _validate_putmem_descriptor_capacity(2, row_width - 1, max_rows_per_put=1)


def test_fc1_l0a_validation_uses_m_k_and_dtype_bytes(config_factory):
    with pytest.raises(
        ValueError,
        match=r"FC1 GEMM L0A.*M=256, K=256.*BF16=2 bytes per element",
    ):
        config_factory(fc1_gemm_block_size_k=256)


def test_fc1_l0b_validation_uses_k_n_and_dtype_bytes(config_factory):
    with pytest.raises(
        ValueError,
        match=r"FC1 GEMM L0B.*K=128, N=512.*BF16=2 bytes per element",
    ):
        config_factory(
            fc1_gemm_block_size_m=128,
            fc2_combine_block_size_m=128,
            fc1_gemm_block_size_n=512,
        )


def test_fc2_l0a_validation_uses_fc2_tile(config_factory):
    with pytest.raises(
        ValueError,
        match=r"FC2 GEMM L0A.*M=256, K=256.*BF16=2 bytes per element",
    ):
        config_factory(fc2_gemm_block_size_k=256)


def test_l0_validation_replaces_fixed_m_limit(config_factory):
    config = config_factory(
        fc1_gemm_block_size_m=512,
        fc2_combine_block_size_m=512,
        fc1_gemm_block_size_n=16,
        fc2_gemm_block_size_n=16,
        fc1_gemm_block_size_k=16,
        fc2_gemm_block_size_k=16,
    )
    assert config.fc1_gemm_block_size_m == 512


def test_register_based_l0_capacity_allows_larger_tiles(config_factory, monkeypatch):
    monkeypatch.setattr(
        config_module,
        "_detect_gemm_l0_buffer_budgets",
        lambda: (512 * 1024, 512 * 1024),
    )
    config = config_factory(
        fc1_gemm_block_size_k=256,
        fc2_gemm_block_size_k=256,
    )
    assert config.fc1_gemm_block_size_k == 256


def test_grad_pull_buffer_depth_defaults_and_reads_override(monkeypatch):
    monkeypatch.delenv("MOE_MEGA_GRAD_PULL_BUFFER_DEPTH", raising=False)
    assert (
        backward_config_module.resolve_grad_pull_buffer_depth()
        == backward_config_module.DEFAULT_GRAD_PULL_BUFFER_DEPTH
    )
    monkeypatch.setenv("MOE_MEGA_GRAD_PULL_BUFFER_DEPTH", "16")
    assert backward_config_module.resolve_grad_pull_buffer_depth() == 16


@pytest.mark.parametrize("value", ("0", "3"))
def test_grad_pull_buffer_depth_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("MOE_MEGA_GRAD_PULL_BUFFER_DEPTH", value)
    with pytest.raises(ValueError, match="positive power of two"):
        backward_config_module.resolve_grad_pull_buffer_depth()


def test_wgrad_tiles_default_to_l0_safe_blocks(config_factory, monkeypatch):
    for name in (
        "MOE_FUSED_WGRAD_BLOCK_M",
        "MOE_MEGA_WGRAD_BK",
        "MOE_MEGA_WGRAD_NS",
    ):
        monkeypatch.delenv(name, raising=False)
    assert backward_config_module.resolve_wgrad_tiles() == (128, 256, 128, 2)


def test_wgrad_tiles_read_tuning_overrides(config_factory, monkeypatch):
    monkeypatch.setenv("MOE_FUSED_WGRAD_BLOCK_M", "64")
    monkeypatch.setenv("MOE_MEGA_WGRAD_BK", "128")
    monkeypatch.setenv("MOE_MEGA_WGRAD_NS", "3")
    assert backward_config_module.resolve_wgrad_tiles() == (64, 256, 128, 3)


def test_wgrad_tiles_reject_oversized_l0b(config_factory, monkeypatch):
    monkeypatch.delenv("MOE_FUSED_WGRAD_BLOCK_M", raising=False)
    monkeypatch.setenv("MOE_MEGA_WGRAD_BK", "512")
    with pytest.raises(ValueError, match=r"WGRAD GEMM L0B.*K=128, N=512"):
        backward_config_module.resolve_wgrad_tiles()


@pytest.mark.parametrize(
    "arch,expected",
    (
        ("Ascend910B", 32768),
        ("Ascend950DT", 65536),
        ("Ascend950PR", 65536),
        ("Ascend910_95", None),
    ),
)
def test_accumulator_budget_depends_on_arch(monkeypatch, arch, expected):
    monkeypatch.setattr(
        "triton.backends.ascend.driver.NPUUtils",
        lambda: SimpleNamespace(get_arch=lambda: arch),
    )
    assert config_module._detect_fc_gemm_accumulator_budget() == expected


def test_wgrad_tiles_allow_256_kib_accumulator(config_factory, monkeypatch):
    monkeypatch.setattr(
        config_module,
        "_detect_fc_gemm_accumulator_budget",
        lambda: 256 * 256,
    )
    monkeypatch.delenv("MOE_FUSED_WGRAD_BLOCK_M", raising=False)
    monkeypatch.delenv("MOE_MEGA_WGRAD_NS", raising=False)
    monkeypatch.setenv("MOE_MEGA_WGRAD_BK", "256")
    assert backward_config_module.resolve_wgrad_tiles() == (128, 256, 256, 2)


def test_wgrad_tiles_reject_oversized_accumulator(config_factory, monkeypatch):
    monkeypatch.setattr(
        config_module,
        "_detect_fc_gemm_accumulator_budget",
        lambda: 256 * 128,
    )
    monkeypatch.delenv("MOE_FUSED_WGRAD_BLOCK_M", raising=False)
    monkeypatch.delenv("MOE_MEGA_WGRAD_NS", raising=False)
    monkeypatch.setenv("MOE_MEGA_WGRAD_BK", "256")
    with pytest.raises(ValueError, match="accumulator tile requires 65536"):
        backward_config_module.resolve_wgrad_tiles()


def test_wgrad_tiles_reject_non_positive_override(config_factory, monkeypatch):
    monkeypatch.setenv("MOE_MEGA_WGRAD_NS", "0")
    with pytest.raises(ValueError, match="must be positive"):
        backward_config_module.resolve_wgrad_tiles()
