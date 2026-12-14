# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Unit tests for saved-contract tile units."""

import pytest
import torch

from triton_dist.function.ascend.mega_moe.runtime import routing_layout


def _moonep_dispatch_saved(tiles_hint, max_rows=0):
    return {
        "ep_rank": 0,
        "local_device": 0,
        "ep_group": None,
        "physical_experts_per_rank": 1,
        "plan_send_counts_by_rank_expert": torch.tensor([max_rows]),
        "max_bwd_tiles_hint": tiles_hint,
        "M": 0,
        "ffn_dim": 1,
        "hidden_dim": 1,
        "fc2": torch.empty(1),
        "replica_down": torch.empty(1),
        "home_experts_per_rank": 1,
        "active_physical_experts_per_rank": 1,
        "total_send": 0,
        "total_recv": 0,
        "plan_send_bucket_starts": torch.tensor([0]),
        "plan_send_bucket_dst_starts": torch.tensor([0]),
        "expert_counts": torch.tensor([0]),
        "plan_received_expert_offsets": torch.tensor([0, 0]),
        "sort_idxs": torch.empty(0, dtype=torch.int64),
        "plan_recv_counts_by_source_expert": torch.tensor([[0]]),
    }


@pytest.mark.parametrize("cube_max,expected_tiles", ((65, 2), (4096, 64), (4097, 65)))
def test_moonep_tile_hint_preserves_tile_units(monkeypatch, cube_max, expected_tiles):
    monkeypatch.setattr(routing_layout, "device_str", lambda _: "cpu")
    tiles_hint = max(1, (cube_max + 63) // 64)
    saved = _moonep_dispatch_saved(tiles_hint)

    maps = routing_layout._dispatch_static_maps_moonep(saved)

    assert maps["max_bwd_tiles"] == expected_tiles


@pytest.mark.parametrize("cube_max,expected_tiles", ((65, 2), (4096, 64), (4097, 65)))
def test_moonep_send_counts_convert_rows_to_tiles(monkeypatch, cube_max, expected_tiles):
    monkeypatch.setattr(routing_layout, "device_str", lambda _: "cpu")
    monkeypatch.setattr(routing_layout.dist, "all_reduce", lambda tensor, op, group: None)
    saved = _moonep_dispatch_saved(None, max_rows=cube_max)

    maps = routing_layout._dispatch_static_maps_moonep(saved)

    assert maps["max_bwd_tiles"] == expected_tiles
