# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"Backward-contract enrichment for the single-kernel forward's saved dict."

from dataclasses import dataclass

import torch

from triton_dist.function.ascend.mega_moe.runtime.backward_config import (
    fc1_recompute_default,
    single_metadata_reuse_enabled,
)
from triton_dist.function.ascend.mega_moe.runtime.routing_layout import _arrival_to_slot_permutation


@dataclass
class _RouteContext:
    device: torch.device
    world_size: int
    home_experts_per_rank: int
    physical_experts_per_rank: int
    total_send: int
    total_recv: int
    flat_experts: torch.Tensor
    send_route: torch.Tensor
    inverse: torch.Tensor
    receive_counts: torch.Tensor
    receive_offsets: torch.Tensor


def _weight_reference_section(gate_up_weight, down_weight, ffn_dim: int) -> dict:
    """Expose zero-copy FC1 and FC2 weight views for backward."""
    return {
        "fc2": down_weight,
        "fc1_combined": gate_up_weight.transpose(1, 2),
        "fc1_1": gate_up_weight[:, :, :ffn_dim].transpose(1, 2),
        "fc1_2": gate_up_weight[:, :, ffn_dim:].transpose(1, 2),
    }


def _runtime_reference_section(op, hidden_states, gate_up_weight) -> dict:
    """Expose shape, EP and activation settings required by backward."""
    situ_beta = getattr(op, "situ_beta", None)
    situ_linear_beta = getattr(op, "situ_linear_beta", None)
    clamp_limit = getattr(op, "clamp_limit", None)
    return dict(
        batch_size=int(hidden_states.shape[0]),
        hidden_dim=int(hidden_states.shape[1]),
        ffn_dim=int(gate_up_weight.shape[2] // 2),
        topk=int(op.top_k),
        world_size=int(op.world_size),
        ep_rank=int(op.rank),
        local_device=int(getattr(op, "local_device", op.rank)),
        ep_group=op.ep_group,
        experts_per_rank=int(op.experts_per_rank),
        activation=str(getattr(op, "activation", None) or "swiglu"),
        clamp_limit=7.0 if clamp_limit is None else float(clamp_limit),
        situ_beta=1.0 if situ_beta is None else float(situ_beta),
        situ_linear_beta=(
            None if situ_linear_beta is None else float(situ_linear_beta)
        ),
    )


_REQUIRED_CONTRACT_KEYS = (
    "fc1_output",  # Saved gate/up activations unless FC1 is recomputed.
    "recv_weights_sorted",  # Routing weights aligned with received expert rows.
    "selected_experts",  # Original expert IDs with shape [B, top_k].
    "routing_weights",  # Original routing weights with shape [B, top_k].
    "hidden_states",  # Original NPU input tokens with shape [B, H].
    "recv_expert_offsets",  # Expert-row prefix offsets in the receive buffer.
    "recv_counts_by_source_expert",  # Counts per source rank and expert slot.
    "send_route_indices",  # Send position -> original route ID.
    "route_to_send_indices",  # Original route ID -> send position.
    "_plan_pack",  # Staged host copy of routing control metadata.
)

# Keep in sync with forward._stage_single_kernel_plan_pack.
_PLAN_PACK_COMMON_KEYS = (
    "num_sent",  # Number of live routes sent by this rank.
    "num_recv",  # Number of live routes received by this rank.
    "required_recv",  # Required receive-buffer capacity in routes.
    "max_rows_w",  # Maximum row count of one expert.
    "splits_send",  # Routes sent to each destination rank.
    "splits_recv",  # Routes received from each source rank.
    "tiles_total",  # Total combine GEMM tiles at the configured block size.
    "tile_home_bound",  # Combine tile boundary between home and replica experts.
)
_PLAN_PACK_MOONEP_KEYS = (
    "replica_max",  # Maximum active replica count across ranks.
    "cube_max",  # Largest send bucket in the MoonEP plan.
    "etc",  # Flattened experts_to_copy table.
)


def _read_route_context(op, saved, hidden_states, holder) -> _RouteContext:
    """Validate basic shapes and trim fixed-capacity buffers to live routes."""
    device = hidden_states.device
    world_size = int(op.world_size)
    home_experts = int(op.experts_per_rank)
    use_moonep = bool(op.enable_moonep)
    physical_experts = (
        int(op.physical_experts_per_rank) if use_moonep else home_experts
    )

    selected = saved["selected_experts"]
    expected_topk = int(op.top_k)
    if selected.ndim != 2 or int(selected.shape[1]) != expected_topk:
        raise ValueError(
            "single-kernel backward Top-K mismatch: selected_experts has "
            f"shape {tuple(selected.shape)}, operator top_k={expected_topk}"
        )
    if int(hidden_states.shape[0]) * expected_topk != int(selected.numel()):
        raise ValueError(
            "single-kernel backward route shape is inconsistent with Top-K: "
            f"tokens={int(hidden_states.shape[0])}, top_k={expected_topk}, "
            f"selected_experts.numel={int(selected.numel())}"
        )

    required_recv = holder.value("required_recv")
    capacity_tensor = saved.get("fc1_output")
    if capacity_tensor is None:
        capacity_tensor = saved["recv_weights_sorted"]
    capacity_rows = int(capacity_tensor.shape[0])
    if required_recv > capacity_rows:
        raise ValueError(
            f"forward buffer capacity {capacity_rows} routes is smaller than "
            f"the required receive size {required_recv}"
        )

    total_send = holder.value("num_sent")
    total_recv = holder.value("num_recv")
    saved["total_send"] = total_send
    saved["total_recv"] = total_recv
    saved["M"] = total_recv
    if "fc1_output" in saved:
        saved["fc1_output"] = saved["fc1_output"][:total_recv]
        if int(saved["fc1_output"].shape[0]) < total_recv:
            raise RuntimeError(
                "fc1_output rows cannot cover the contract's receive count: "
                f"{int(saved['fc1_output'].shape[0])} < {total_recv}"
            )
    if "fc1_output_scale" in saved:
        saved["fc1_output_scale"] = saved["fc1_output_scale"][:total_recv]
    saved["recv_weights_sorted"] = saved["recv_weights_sorted"][:total_recv]
    saved["send_token_indices"] = saved["send_token_indices"][:total_send]
    saved["send_route_indices"] = saved["send_route_indices"][:total_send]

    flat_experts = saved["selected_experts"].to(torch.int64).reshape(-1)
    if total_send != flat_experts.numel():
        raise ValueError(
            "drop-free routing is required for the single-kernel backward "
            f"contract: {total_send} routes kept of {flat_experts.numel()}; "
            "remove dropped expert IDs before requesting a backward snapshot"
        )
    saved["route_to_send_indices"] = saved["route_to_send_indices"][:total_send]

    return _RouteContext(
        device=device,
        world_size=world_size,
        home_experts_per_rank=home_experts,
        physical_experts_per_rank=physical_experts,
        total_send=total_send,
        total_recv=total_recv,
        flat_experts=flat_experts,
        send_route=saved["send_route_indices"].to(torch.int64),
        inverse=saved["route_to_send_indices"].to(torch.int64),
        receive_counts=saved["recv_counts_by_source_expert"].to(torch.int64),
        receive_offsets=saved["recv_expert_offsets"].to(torch.int64),
    )


def _read_moonep_route_tables(op, saved, holder, route):
    """Read physical-slot tables for the MoonEP backward contract."""
    if op._replica_weight_buffers is None:
        raise RuntimeError(
            "single-kernel MoonEP forward returned without replica weight "
            "buffers; cannot build the physical backward contract"
        )
    experts_to_copy = saved["experts_to_copy"]
    etc_offset, etc_length = holder.layout["etc"]
    experts_to_copy_cpu = (
        holder.buf[etc_offset:etc_offset + etc_length]
        .to(torch.int32)
        .contiguous()
        .view(route.world_size, route.home_experts_per_rank)
    )
    replica_budget = int(experts_to_copy.shape[1])
    if route.physical_experts_per_rank != route.home_experts_per_rank + replica_budget:
        raise RuntimeError(
            "physical expert stride disagrees with the plan table: "
            f"EPR={route.physical_experts_per_rank} != "
            f"epn({route.home_experts_per_rank}) + budget({replica_budget})"
        )
    send_counts = saved["plan_all_send_counts"][op.rank]
    return experts_to_copy, experts_to_copy_cpu, send_counts


def _expert_layout_section(saved, holder, route, reuse_metadata,
                           use_moonep, moonep_send_counts):
    """Build expert-row, send-count and GEMM-tile metadata."""
    if reuse_metadata:
        expert_counts = saved["bwd_expert_counts"]
        split_size_cum_per_expert = saved["recv_expert_offsets"]
    else:
        expert_counts64 = route.receive_counts.sum(0)
        expert_counts = expert_counts64.to(torch.int32)
        split_size_cum_per_expert = torch.zeros(
            route.physical_experts_per_rank + 1,
            dtype=torch.int32,
            device=route.device,
        )
        split_size_cum_per_expert[1:] = expert_counts64.cumsum(0)

    if use_moonep:
        send_counts = moonep_send_counts.reshape(
            route.world_size, route.physical_experts_per_rank
        )
        active_physical_experts = (
            route.home_experts_per_rank + holder.value("replica_max")
        )
        saved["max_bwd_tiles_hint"] = max(
            1, (holder.value("cube_max") + 63) // 64
        )
    else:
        send_counts = torch.bincount(
            route.flat_experts,
            minlength=route.world_size * route.physical_experts_per_rank,
        ).to(torch.int64).reshape(
            route.world_size, route.physical_experts_per_rank
        )
        active_physical_experts = 0

    max_rows_w_bound = max(1, holder.value("max_rows_w"))
    splits_send_list = holder.value("splits_send")
    splits_recv_list = holder.value("splits_recv")
    if isinstance(splits_send_list, int):
        splits_send_list = [splits_send_list]
    if isinstance(splits_recv_list, int):
        splits_recv_list = [splits_recv_list]
    saved["tiles_pair_hint"] = (
        saved.pop("_tiles_pair_cbm"),
        holder.value("tiles_total"),
        holder.value("tile_home_bound"),
    )
    if not reuse_metadata:
        saved["splits_recv_dev"] = route.receive_counts.sum(dim=1)

    if sum(splits_send_list) != route.total_send:
        raise RuntimeError(
            "send counts disagree with the contract's send size: "
            f"{sum(splits_send_list)} != {route.total_send}"
        )
    if sum(splits_recv_list) != route.total_recv:
        raise RuntimeError(
            "receive counts disagree with the contract's receive size: "
            f"{sum(splits_recv_list)} != {route.total_recv}"
        )

    section = dict(
        expert_counts=expert_counts,
        split_size_cum_per_expert=split_size_cum_per_expert,
        max_rows_w_bound=max_rows_w_bound,
        sort_idxs=route.send_route.contiguous(),
        inv_sort=route.inverse,
        splits_send_list=splits_send_list,
        splits_recv_list=splits_recv_list,
    )
    return section, send_counts, active_physical_experts


def _local_permutation_section(route) -> dict:
    """Map source-major receive rows onto expert-major rows and back."""
    local_sort_idxs = _arrival_to_slot_permutation(
        route.receive_counts,
        route.receive_offsets[:-1],
        total=route.total_recv,
    )
    inv_local = torch.empty_like(local_sort_idxs)
    inv_local[local_sort_idxs] = torch.arange(
        local_sort_idxs.numel(), dtype=torch.int64, device=route.device
    )
    return dict(local_sort_idxs=local_sort_idxs, inv_local=inv_local)


def _moonep_reference_section(op, saved, route, send_counts,
                              active_physical_experts, experts_to_copy,
                              experts_to_copy_cpu) -> dict:
    """Expose physical expert and replica state for MoonEP backward."""
    return dict(
        use_moonep=True,
        num_experts=route.home_experts_per_rank * route.world_size,
        home_experts_per_rank=route.home_experts_per_rank,
        physical_experts_per_rank=route.physical_experts_per_rank,
        active_physical_experts_per_rank=active_physical_experts,
        experts_to_copy=experts_to_copy,
        experts_to_copy_cpu=experts_to_copy_cpu,
        replica_gate_up=op._replica_weight_buffers.gate_up,
        replica_down=op._replica_weight_buffers.down,
        replica_buffers=op._replica_weight_buffers,
        replica_gate_ready=op.context.replica_gate_ready,
        replica_down_ready=op.context.replica_down_ready,
        plan_send_counts_by_rank_expert=(
            send_counts.to(torch.int32).contiguous()
        ),
        plan_send_bucket_starts=saved["plan_send_bucket_starts"],
        plan_send_bucket_dst_starts=saved["plan_send_bucket_dst_starts"],
        plan_recv_counts_by_source_expert=saved["recv_counts_by_source_expert"],
        plan_received_expert_offsets=saved["recv_expert_offsets"],
    )


def enrich_backward_saved(op, saved, *, hidden_states, gate_up_weight,
                          down_weight, for_mega=False):
    "Expand the single-kernel minimal contract into the backward's saved dict."
    use_moonep = bool(op.enable_moonep)
    reuse_metadata = (
        for_mega
        and use_moonep
        and single_metadata_reuse_enabled()
        and all(key in saved for key in (
            "bwd_recv_seg_starts", "bwd_return_dst_starts",
            "bwd_expert_counts", "send_token_indices"
        ))
    )
    saved["_mega_metadata_reuse"] = reuse_metadata

    holder = saved.get("_plan_pack")
    if holder is None:
        raise ValueError(
            "the single-kernel saved contract is missing its staged plan "
            "pack (_plan_pack); re-run the forward on a release_v4 operator"
        )
    plan_pack_keys = _PLAN_PACK_COMMON_KEYS + (
        _PLAN_PACK_MOONEP_KEYS if use_moonep else ()
    )
    missing_plan_pack_keys = [
        key for key in plan_pack_keys if key not in holder.layout
    ]
    if missing_plan_pack_keys:
        raise ValueError(
            "the single-kernel plan pack is missing keys: "
            f"{missing_plan_pack_keys}"
        )
    holder.read()
    required_keys = _REQUIRED_CONTRACT_KEYS
    if fc1_recompute_default():
        required_keys = tuple(
            key for key in required_keys if key != "fc1_output"
        )
    missing = [key for key in required_keys if key not in saved]
    if missing:
        raise ValueError(
            f"the single-kernel saved contract is missing keys: {missing}"
        )

    # Backward enrichment covers route snapshots, expert metadata, receive
    # permutations, and weight/runtime/replica references.
    # Read and trim the saved route snapshot.
    route = _read_route_context(op, saved, hidden_states, holder)
    experts_to_copy = experts_to_copy_cpu = moonep_send_counts = None
    if use_moonep:
        # Read MoonEP physical-slot tables.
        experts_to_copy, experts_to_copy_cpu, moonep_send_counts = (
            _read_moonep_route_tables(op, saved, holder, route)
        )
    saved["forward_send_route"] = route.send_route.to(torch.int32).contiguous()

    # Build expert counts and GEMM tile metadata.
    expert_section, send_counts, active_physical_experts = (
        _expert_layout_section(
            saved, holder, route, reuse_metadata,
            use_moonep, moonep_send_counts,
        )
    )
    saved.update(expert_section)
    if not reuse_metadata:
        # Build receive-side permutations.
        saved.update(_local_permutation_section(route))

    # Attach weight views for backward.
    saved.update(_weight_reference_section(
        gate_up_weight, down_weight, int(gate_up_weight.shape[2] // 2)
    ))
    # Attach shape and runtime settings.
    saved.update(_runtime_reference_section(op, hidden_states, gate_up_weight))
    saved["_single_kernel_snapshot"] = True

    if use_moonep:
        # Attach MoonEP replica state.
        saved.update(_moonep_reference_section(
            op, saved, route, send_counts, active_physical_experts,
            experts_to_copy, experts_to_copy_cpu,
        ))
        op._replica_experts_cache = experts_to_copy_cpu.clone()

    holder.release()
    return saved


__all__ = ["enrich_backward_saved"]
