# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Pytest fixtures for Mega-MoE distributed tests."""

import pytest

from triton_dist.test.ascend.mega_moe_full._moe_dist_runner import run_dist_test


@pytest.fixture
def dist_test():
    return run_dist_test
