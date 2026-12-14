# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
'Standalone BF16 Ascend Mega-MoE post-routing forward.'

from dataclasses import dataclass
from typing import Optional

import math
import os
import weakref

import torch
import torch.distributed

from triton_dist.function.ascend.mega_moe.config import MoEForwardConfig
from triton_dist.kernels.ascend.mega_moe.fused_forward import _kernel_fused_forward
from triton_dist.function.ascend.mega_moe.runtime.replica_weight_prefetch import (
    acquire_replica_weight_buffers,
    gate_up_layout_matches,
    is_dense_gate_up,
    release_replica_weight_buffers,
    replica_weight_push_geometry,
)
from triton_dist.function.ascend.mega_moe.runtime.backward_workspace import (
    BackwardWorkspace,
)
from triton_dist.function.ascend.mega_moe.runtime.device import resolve_local_device
from triton_dist.function.ascend.mega_moe.runtime.putmem import (
    _validate_putmem_descriptor_capacity,
)
from triton_dist.function.ascend.mega_moe.runtime.backward_config import fc1_recompute_default
from triton_dist.function.ascend.mega_moe.runtime.forward_workspace import create_moe_forward_context
from triton_dist.function.ascend.mega_moe.runtime.single_kernel_workspace import (
    acquire_single_kernel_workspace,
    release_single_kernel_workspace,
)


@dataclass
class _SingleForwardWorkspace:
    fc2_output: torch.Tensor
    weighted_activation: torch.Tensor
    stream_id: int


_SINGLE_FORWARD_WORKSPACES = weakref.WeakValueDictionary()


def _env_flag(name, default):
    value = os.environ.get(name, "1" if default else "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be '0' or '1', got {value!r}")
    return value == "1"


def _get_single_forward_workspace(rows, hidden, ffn, dtype, device, stream):
    """Reuse stream-owned activation buffers with matching geometry."""
    key = (torch.device(device), stream.npu_stream, rows, hidden, ffn, dtype)
    workspace = _SINGLE_FORWARD_WORKSPACES.get(key)
    if workspace is None:
        workspace = _SingleForwardWorkspace(
            torch.empty((rows, hidden), dtype=dtype, device=device),
            torch.empty((rows, ffn), dtype=dtype, device=device),
            stream.npu_stream,
        )
        _SINGLE_FORWARD_WORKSPACES[key] = workspace
    return workspace


def _keepalive_storage(tensor):
    'Retain async-kernel storage without retaining an unused replay graph.'
    if tensor is None:
        return tensor
    return tensor.detach()


class FusedMoEForward(torch.nn.Module):
    'Optimized fused EP All-to-All + grouped GEMM MoE op for Ascend NPU.'

    def __init__(
        self,
        ep_group: Optional[torch.distributed.ProcessGroup],
        *,
        max_tokens_per_rank: int,
        hidden_size: int,
        top_k: int,
        num_experts: int,
        config: Optional[MoEForwardConfig] = None,
    ):
        'Create one BF16-only post-routing MoE forward instance.'
        super().__init__()
        for name, value in (
            ("max_tokens_per_rank", max_tokens_per_rank),
            ("hidden_size", hidden_size),
            ("top_k", top_k),
            ("num_experts", num_experts),
        ):
            if type(value) is not int:
                raise TypeError(f"{name} must be an int")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if config is not None and not isinstance(config, MoEForwardConfig):
            raise TypeError("config must be a MoEForwardConfig instance or None")

        self.ep_group = ep_group
        if ep_group is not None:
            self.rank = ep_group.rank()
            self.world_size = ep_group.size()
        else:
            self.rank = torch.distributed.get_rank()
            self.world_size = torch.distributed.get_world_size()
        if num_experts % self.world_size:
            raise ValueError("num_experts must be divisible by the EP world size")
        self.local_device = resolve_local_device(self.rank)
        self._backward_workspace = BackwardWorkspace(self.local_device)

        self.max_tokens_per_rank = max_tokens_per_rank
        self.hidden_size = hidden_size
        self.top_k = top_k
        self.experts_per_rank = num_experts // self.world_size
        self.activation_dtype = torch.bfloat16
        self.config = config if config is not None else MoEForwardConfig()
        self.enable_moonep = self.config.enable_moonep
        if self.enable_moonep and self.world_size & (self.world_size - 1):
            raise ValueError(
                "MoonEP Triton planning requires a power-of-two EP world size"
            )
        self.replica_budget = self.experts_per_rank if self.enable_moonep else 0
        self.physical_experts_per_rank = (
            self.experts_per_rank + self.replica_budget
        )
        self.receive_capacity_factor = (
            self.config.resolved_receive_capacity_factor(self.world_size)
        )
        max_routes = max_tokens_per_rank * top_k
        max_received_routes = math.ceil(
            max_routes * self.receive_capacity_factor
        )
        if (max_routes >= torch.iinfo(torch.int32).max
                or max_received_routes >= torch.iinfo(torch.int32).max):
            raise ValueError("dispatch send/receive offsets exceed int32 range")
        self.num_aicore_programs = self.config.num_aicore_programs
        self.num_aivector_programs = self.config.num_aivector_programs
        self._save_fc1_dtype = self.config.save_fc1_dtype
        self.activation = self.config.activation
        self.situ_beta = self.config.situ_beta
        self.situ_linear_beta = self.config.situ_linear_beta
        self.clamp_limit = self.config.clamp_limit

        self._tile_signal_epoch = 1
        self._routing_owner_token = object()
        self._routing_generation = 0
        self._single_kernel_workspace = acquire_single_kernel_workspace(
            ep_group=self.ep_group, local_device=self.local_device,
            max_routes=max_routes,
            geometry=(self.world_size, self.rank, max_tokens_per_rank,
                      hidden_size, top_k, num_experts,
                      self.receive_capacity_factor, self.enable_moonep),
        )
        try:
            self.context = create_moe_forward_context(
                max_tokens_per_rank=max_tokens_per_rank,
                hidden_size=hidden_size,
                top_k=top_k,
                num_experts=num_experts,
                rank=self.rank,
                world_size=self.world_size,
                receive_capacity_factor=self.receive_capacity_factor,
                dispatch_fc1_block_size_m=self.config.dispatch_fc1_block_size_m,
                single_kernel_dispatch_block_size_m=(
                    self.config.single_kernel_dispatch_block_size_m
                ),
                enable_moonep=self.enable_moonep,
                ep_group=self.ep_group,
                local_device=self.local_device,
                shared_workspace=self._single_kernel_workspace,
            )
        except Exception:
            release_single_kernel_workspace(self._single_kernel_workspace)
            self._single_kernel_workspace = None
            raise

        self._combine_fc2_buf = None
        self._combine_fc2_storage = None
        self._route_to_send = None
        self._pull_tile_dst_start = None
        self._single_fc2_output = None
        self._udma_dispatch_hidden = None
        self._udma_dispatch_weights = None
        self._single_weighted_activation = None
        self._single_forward_workspace = None
        self._single_fc1_output = None
        self._single_fc1_scale = None
        self._single_pipeline_signal_storage = None
        self._single_pipeline_max_groups = 0
        self._single_core_bucket_cursors = None
        self._single_send_token_indices = None
        self._single_send_route_indices = None
        self._single_wave_expert_offsets = None
        self._single_wave_task_offsets = None
        self._single_wave_tasks = None
        self._routing_weights_keepalive = None
        self._replica_weight_buffers = None
        self._replica_weight_pooled = False
        self._replica_experts_cache = None
        self._replica_weight_epoch = 1
        self._forward_stream = None
        self._finalized = False

        torch.npu.synchronize(self.local_device)
        torch.distributed.barrier(group=self.ep_group)


    def sync(self):
        """Wait for queued NPU work to complete."""
        torch.npu.synchronize(self.local_device)

    def finalize(self):
        """Release symmetric buffers and the shared single-kernel workspace."""
        if self._finalized:
            return
        if self.context.peer_mem is not None:
            torch.npu.synchronize(self.context.peer_mem.device)
        torch.distributed.barrier(group=self.ep_group)
        if self._single_pipeline_signal_storage is not None:
            import shmem as ash

            ash.aclshmem_free_tensor(self._single_pipeline_signal_storage)
            self._single_pipeline_signal_storage = None
        if self._combine_fc2_storage is not None:
            import shmem as ash

            if self._single_kernel_workspace is None:
                ash.aclshmem_free_tensor(self._combine_fc2_storage)
            self._combine_fc2_storage = None
        if self._replica_weight_buffers is not None:
            if self._replica_weight_pooled:
                release_replica_weight_buffers(self._replica_weight_buffers)
            else:
                self._replica_weight_buffers.finalize()
            self._replica_weight_buffers = None
        self._replica_weight_pooled = False
        self._replica_experts_cache = None
        self._replica_weight_epoch = 1
        self._forward_stream = None
        self._routing_weights_keepalive = None
        self._single_weight_sources = None
        self._combine_fc2_buf = None
        self._route_to_send = None
        self._pull_tile_dst_start = None
        self._single_fc2_output = None
        self._udma_dispatch_hidden = None
        self._udma_dispatch_weights = None
        self._single_weighted_activation = None
        self._single_forward_workspace = None
        self._single_fc1_output = None
        self._single_fc1_scale = None
        self._single_pipeline_max_groups = 0
        self._single_core_bucket_cursors = None
        self._single_send_token_indices = None
        self._single_send_route_indices = None
        self._single_wave_expert_offsets = None
        self._single_wave_task_offsets = None
        self._single_wave_tasks = None
        if self._backward_workspace is not None:
            self._backward_workspace.release()
            self._backward_workspace = None
        self.context.finalize()
        if self._single_kernel_workspace is not None:
            release_single_kernel_workspace(self._single_kernel_workspace)
            self._single_kernel_workspace = None
        self._finalized = True

    def _reserve_single_signal_epoch(self) -> int:
        'Reserve the shared ready value before a single-kernel push.'
        if self.enable_moonep:
            self._tile_signal_epoch = self._replica_weight_buffers.next_push_epoch(
                floor=max(self._tile_signal_epoch, self._replica_weight_epoch) - 1
            )
            self._replica_weight_epoch = self._tile_signal_epoch + 1
        if self._tile_signal_epoch >= torch.iinfo(torch.int32).max:
            raise RuntimeError("forward readiness epoch exhausted; recreate the operator")
        return self._tile_signal_epoch

    def _ensure_replica_weight_buffers(
        self,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
    ) -> None:
        'Allocate fixed-B symmetric tables before routing collectives.'
        if not self.enable_moonep:
            return
        if self._replica_weight_buffers is None:
            self._replica_weight_buffers, fresh = acquire_replica_weight_buffers(
                gate_up_weight,
                down_weight,
                rank=self.rank,
                world_size=self.world_size,
                local_device=self.local_device,
                scope=self._single_kernel_workspace,
                single_kernel=True,
            )
            self._replica_weight_pooled = True
            if fresh:
                torch.npu.synchronize(gate_up_weight.device)
                torch.distributed.barrier(group=self.ep_group)
        if not gate_up_layout_matches(gate_up_weight, self._replica_weight_buffers.gate_up):
            raise ValueError("gate/up physical layout changed on live replica buffers")

    def _ensure_combine_buffers(self):
        """Allocate reusable local workspaces for FC2 and route restoration."""
        if self._combine_fc2_buf is not None:
            return

        max_send = self.max_tokens_per_rank * self.top_k
        _validate_putmem_descriptor_capacity(
            max_send,
            self.hidden_size,
            self.config.single_kernel_dispatch_block_size_m,
        )

        import shmem as ash

        descriptor_slots = self.world_size * self.physical_experts_per_rank
        device = self.context.peer_mem.device
        if self._single_kernel_workspace is not None:
            self._combine_fc2_storage = self._single_kernel_workspace.tensor(
                "forward_combine", max_send * self.hidden_size,
                self.activation_dtype)
        else:
            self._combine_fc2_storage = ash.aclshmem_create_tensor(
                [max_send * self.hidden_size],
                dtype=self.activation_dtype,
                device_id=self.local_device,
            )
        self._combine_fc2_buf = self._combine_fc2_storage.view(
            max_send, self.hidden_size
        )
        self._route_to_send = torch.empty(
            max_send, dtype=torch.int32, device=device)
        self._pull_tile_dst_start = torch.empty(
            descriptor_slots, dtype=torch.int32, device=device)

    def _single_forward_rows(self):
        """Forward rows; backward's masked-load padding stays in peer_mem."""
        rows = self.context.peer_mem.numel() // self.hidden_size
        if self.enable_moonep:
            rows = min(rows, self.max_tokens_per_rank * self.top_k)
        return rows

    def _new_single_fc1_output(self, gate_up_weight: torch.Tensor):
        """One saved FC1, owned by a call or legacy staging."""
        save_fc1 = self.config.save_fc1_dtype
        return torch.empty(
            (self._single_forward_rows(), gate_up_weight.shape[2]),
            dtype=(torch.float8_e4m3fn if save_fc1 == "fp8"
                   else torch.float16 if save_fc1 == "fp16"
                   else self.activation_dtype),
            device=self.context.peer_mem.device,
        )

    def _new_single_fc1_scale(self, gate_up_weight: torch.Tensor):
        """Allocate FP8 scales only when the current call will save them."""
        ffn_size = gate_up_weight.shape[2] // 2
        group_n = self.config.fc1_gemm_block_size_n // 2
        return torch.empty(
            (self._single_forward_rows(), 2 * ffn_size // group_n),
            dtype=torch.float32,
            device=self.context.peer_mem.device,
        )

    def _ensure_single_kernel_buffers(self, gate_up_weight: torch.Tensor,
                                      *, allocate_fc1_staging: bool = True):
        """Allocate fixed-capacity ordinary buffers for the fused launch."""
        self._ensure_combine_buffers()
        max_recv = self._single_forward_rows()
        max_send = self.max_tokens_per_rank * self.top_k
        ffn_size = gate_up_weight.shape[2] // 2
        device = self.context.peer_mem.device

        expected_activation = (max_recv, ffn_size)
        expected_fc1_output = (max_recv, 2 * ffn_size)
        fc1_scale_group_n = self.config.fc1_gemm_block_size_n // 2
        expected_fc1_scale = (max_recv, 2 * ffn_size // fc1_scale_group_n)
        if self._single_fc2_output is None:
            self._single_forward_workspace = _get_single_forward_workspace(
                max_recv, self.hidden_size, ffn_size, self.activation_dtype,
                device, torch.npu.current_stream(device),
            )
            self._single_fc2_output = self._single_forward_workspace.fc2_output
            self._single_weighted_activation = (
                self._single_forward_workspace.weighted_activation
            )
            if allocate_fc1_staging:
                self._single_fc1_output = self._new_single_fc1_output(gate_up_weight)
            if allocate_fc1_staging and self._save_fc1_dtype == "fp8":
                self._single_fc1_scale = self._new_single_fc1_scale(gate_up_weight)
            self._single_core_bucket_cursors = torch.empty(
                (self.num_aicore_programs, self.context.metadata_num_bins),
                dtype=torch.int32,
                device=device,
            )
            self._single_send_token_indices = torch.empty(
                max_send,
                dtype=torch.int32,
                device=device,
            )
            self._single_send_route_indices = torch.empty(
                max_send,
                dtype=torch.int32,
                device=device,
            )
            self._single_wave_expert_offsets = torch.zeros(
                (self.world_size, self.physical_experts_per_rank + 1, 2),
                dtype=torch.int32, device=device,
            )
            pipeline_group_rows = (
                self.config.single_kernel_group_windows * self.config.fc1_gemm_block_size_m
            )
            self._single_pipeline_max_groups = (
                max_recv + pipeline_group_rows - 1
                + self.physical_experts_per_rank * (self.config.fc1_gemm_block_size_m - 1)
            ) // pipeline_group_rows
            self._single_wave_task_offsets = torch.empty(
                (self.world_size, self._single_pipeline_max_groups + 1),
                dtype=torch.int32, device=device,
            )
            self._single_wave_tasks = torch.empty(
                (self.world_size,
                 self._single_pipeline_max_groups + self.physical_experts_per_rank, 5),
                dtype=torch.int32, device=device,
            )
            import shmem as ash

            pipeline_slots = self._single_pipeline_max_groups * (
                2 * self.num_aicore_programs + self.world_size) + min(
                    2 * self.num_aicore_programs, self.world_size)
            return_rows_per_chunk = max(1, (32 * 1024 * 1024) // self.hidden_size)
            return_chunks = (pipeline_group_rows + return_rows_per_chunk - 1) // return_rows_per_chunk
            pipeline_slots += (self.world_size * self.physical_experts_per_rank
                               * self._single_pipeline_max_groups * return_chunks)
            return_local_lanes = (max(2 * self.num_aicore_programs, self.world_size)
                                  + self.world_size - 1) // self.world_size
            pipeline_slots += (self.physical_experts_per_rank
                               * self._single_pipeline_max_groups * return_chunks
                               * return_local_lanes)
            self._single_pipeline_signal_storage = ash.aclshmem_create_tensor(
                [pipeline_slots * 16],
                dtype=torch.int32,
                device_id=self.local_device,
            )
            self._single_pipeline_signal_storage.zero_()
        elif (
            tuple(self._single_weighted_activation.shape) != expected_activation
            or (self._single_fc1_output is not None
                and tuple(self._single_fc1_output.shape) != expected_fc1_output)
            or (self._single_fc1_scale is not None
                and tuple(self._single_fc1_scale.shape) != expected_fc1_scale)
        ):
            raise ValueError(
                "single-kernel workspaces were initialized for a different "
                "FFN size; recreate the operator"
            )
        if allocate_fc1_staging and self._single_fc1_output is None:
            self._single_fc1_output = self._new_single_fc1_output(gate_up_weight)
        if (allocate_fc1_staging and self._save_fc1_dtype == "fp8"
                and self._single_fc1_scale is None):
            self._single_fc1_scale = self._new_single_fc1_scale(gate_up_weight)


    def _validate_topk_indices(self, selected_experts: torch.Tensor):
        """Check expert indices against the operator top-k contract."""
        if selected_experts.ndim != 2:
            raise ValueError(
                "selected_experts must have shape [tokens, top_k], got "
                f"{tuple(selected_experts.shape)}"
            )
        if selected_experts.shape[1] != self.top_k:
            raise ValueError(
                f"selected_experts must have top_k={self.top_k}, got shape "
                f"{tuple(selected_experts.shape)}"
            )
        if selected_experts.dtype != torch.int32:
            raise TypeError(
                "selected_experts must use torch.int32, got "
                f"{selected_experts.dtype}"
            )
        if selected_experts.device != self.context.peer_mem.device:
            raise ValueError("selected_experts must be on the operator's NPU device")
        if not selected_experts.is_contiguous():
            raise ValueError("selected_experts must be contiguous")
        if selected_experts.shape[0] > self.max_tokens_per_rank:
            raise ValueError(
                f"input has {selected_experts.shape[0]} tokens, exceeding "
                f"max_tokens_per_rank={self.max_tokens_per_rank}"
            )

    def _validate_dispatch_inputs(
        self,
        hidden_states: torch.Tensor,
        selected_experts: torch.Tensor,
    ):
        """Check token and route shapes, dtypes and device placement."""
        self._validate_topk_indices(selected_experts)
        if hidden_states.ndim != 2:
            raise ValueError(
                f"hidden_states must have shape [tokens, hidden], got {tuple(hidden_states.shape)}"
            )
        expected_shape = (selected_experts.shape[0], self.hidden_size)
        if hidden_states.shape != expected_shape:
            raise ValueError(
                f"hidden_states must have shape {expected_shape}, got {tuple(hidden_states.shape)}"
            )
        if hidden_states.dtype != self.activation_dtype:
            raise TypeError(f"hidden_states must use {self.activation_dtype}, got {hidden_states.dtype}")
        if hidden_states.device != selected_experts.device:
            raise ValueError(
                "hidden_states and selected_experts must be on the same device"
            )
        if not hidden_states.is_contiguous():
            raise ValueError("hidden_states must be contiguous")

    def _validate_gate_up_weight(
        self,
        gate_up_weight: torch.Tensor,
        device: torch.device,
    ):
        """Check packed gate/up weights against the fused launch layout."""
        if gate_up_weight.ndim != 3:
            raise ValueError(
                "gate_up_weight must have shape [experts_per_rank, hidden, 2F]"
            )
        if gate_up_weight.shape[0] != self.experts_per_rank:
            raise ValueError(
                f"gate_up_weight has {gate_up_weight.shape[0]} local experts, "
                f"expected {self.experts_per_rank}"
            )
        if gate_up_weight.shape[1] != self.hidden_size:
            raise ValueError(
                "gate_up_weight must use [experts_per_rank, hidden, 2F] layout "
                f"with hidden_size={self.hidden_size}, got {tuple(gate_up_weight.shape)}"
            )
        packed_output_size = gate_up_weight.shape[2]
        if packed_output_size <= 0 or packed_output_size % 2:
            raise ValueError(
                "gate_up_weight output dimension must be a positive even value (2F)"
            )
        if gate_up_weight.dtype != self.activation_dtype:
            raise TypeError(
                f"gate_up_weight must use {self.activation_dtype}, "
                f"got {gate_up_weight.dtype}"
            )
        if gate_up_weight.device != device:
            raise ValueError("gate_up_weight and hidden_states must be on the same device")
        if not (gate_up_weight.is_contiguous() or
                is_dense_gate_up(gate_up_weight)):
            raise ValueError(
                "gate_up_weight must be dense; transposed [E,2F,H] storage "
                "is supported by the single-kernel path"
            )




    def lend_replica_weight_tables_for_grad(
        self, *, experts_to_copy_cpu=None, experts_to_copy_device=None
    ):
        'Hand the symmetric replica weight tables to a physical backward.'
        if not self.enable_moonep:
            raise RuntimeError("replica grad transport requires MoonEP")
        if self._replica_weight_buffers is None:
            raise RuntimeError("replica weight buffers have not been allocated")
        if self._replica_experts_cache is None:
            raise RuntimeError(
                "no replica layout snapshot is available; run a full forward "
                "before lending the tables"
            )

        from triton_dist.function.ascend.mega_moe.runtime.replica_grad_transport import ReplicaGradTransport

        if experts_to_copy_cpu is not None:
            experts_to_copy_cpu = experts_to_copy_cpu.clone().cpu().contiguous()
        else:
            experts_to_copy_cpu = self._replica_experts_cache.clone()
        if experts_to_copy_device is None:
            experts_to_copy_device = experts_to_copy_cpu.to(
                self.context.peer_mem.device
            )
        return ReplicaGradTransport(
            buffers=self._replica_weight_buffers,
            experts_to_copy_cpu=experts_to_copy_cpu,
            experts_to_copy_device=experts_to_copy_device,
            rank=self.rank,
            world_size=self.world_size,
            experts_per_rank=self.experts_per_rank,
            num_barrier_programs=self.num_aicore_programs,
            gate_up_chunk_bytes=self.config.moonep_replica_gate_up_chunk_bytes,
            down_chunk_bytes=self.config.moonep_replica_down_chunk_bytes,
        )


    def _stage_single_kernel_plan_pack(self, saved, num_routes):
        'release_v4 forward tail: stage the ONE async pinned D2H.'
        from ..runtime._plan_pack import pinned_d2h
        from triton_dist.function.ascend.mega_moe.runtime.routing_layout import (
            resolve_combine_gemm_bm,
        )

        W = self.world_size
        EPR = self.physical_experts_per_rank
        rows = []          # (name, flat int64 device tensor)
        recv_counts64 = self.context.metadata_recv_counts_re.to(torch.int64)
        expert_counts64 = recv_counts64.sum(0)
        from triton_dist.function.ascend.mega_moe.runtime.backward_config import single_metadata_reuse_enabled
        if self.enable_moonep and single_metadata_reuse_enabled():
            saved["bwd_recv_seg_starts"] = self.context.metadata_recv_seg_starts.clone()
            saved["bwd_return_dst_starts"] = self._pull_tile_dst_start.clone()
            saved["bwd_expert_counts"] = self.context.metadata_recv_per_expert.clone()
        counts_cube = None
        if self.enable_moonep:
            counts_cube = self.context.metadata_counts_mem.view(
                W, self.context.metadata_num_bins
            )[:, : W * EPR].clone().reshape(W, W * EPR)
            saved["plan_all_send_counts"] = counts_cube
            saved["experts_to_copy"] = self.context.planning_experts_to_copy.clone()
            saved["plan_send_bucket_starts"] = (
                self.context.metadata_send_bucket_starts.clone()
            )
            saved["plan_send_bucket_dst_starts"] = (
                self.context.metadata_send_bucket_dst_starts.clone()
            )
        stats64 = self.context.metadata_stats[:2].to(torch.int64)
        rows.append(("num_recv", stats64[0:1]))
        rows.append(("required_recv", stats64[1:2]))
        rows.append((
            "num_sent",
            (self._route_to_send[:num_routes] >= 0)
            .sum()
            .reshape(1)
            .to(torch.int64),
        ))
        rows.append(("max_rows_w", expert_counts64.max().reshape(1)))
        rows.append(("splits_recv", recv_counts64.sum(1)))
        if self.enable_moonep:
            counts_row = counts_cube[self.rank]
            rows.append(("splits_send", counts_row.reshape(W, EPR).sum(1)))
            rows.append((
                "replica_max",
                self.context.planning_replica_counts.max()
                .reshape(1)
                .to(torch.int64),
            ))
            rows.append(("cube_max", counts_cube.max().reshape(1)))
            rows.append((
                "etc",
                self.context.planning_experts_to_copy.reshape(-1).to(torch.int64),
            ))
        else:
            counts_row = self.context.metadata_counts_mem.view(
                W, self.context.metadata_num_bins
            )[self.rank, : W * EPR].to(torch.int64)
            rows.append((
                "splits_send",
                counts_row.reshape(W, EPR)
                .sum(1),
            ))
        cbm = resolve_combine_gemm_bm()
        tiles_cbm = (expert_counts64 + (cbm - 1)) // cbm
        rows.append(("tiles_total", tiles_cbm.sum().reshape(1)))
        rows.append((
            "tile_home_bound",
            tiles_cbm[: self.experts_per_rank].sum().reshape(1),
        ))
        layout = {}
        offset = 0
        flat_rows = []
        for name, t in rows:
            layout[name] = (offset, int(t.numel()))
            offset += int(t.numel())
            flat_rows.append(t.reshape(-1))
        saved["_tiles_pair_cbm"] = cbm
        return pinned_d2h(torch.cat(flat_rows), layout)

    def _forward_single_kernel(
        self,
        hidden_states: torch.Tensor,
        selected_experts: torch.Tensor,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        routing_weights: torch.Tensor,
        *,
        return_saved: bool = False,
        defer_enrich: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        'Launch routing, optional UDMA MoonEP, and compute exactly once.'
        self._single_kernel_workspace.check_stream()
        from triton_dist.language.extra import libshmem_device
        if not all(callable(getattr(libshmem_device, name, None)) for name in
                   ("putmem_signal_nbi_lowlevel", "quiet_lowlevel")):
            raise RuntimeError("dispatch UDMA requires the upstream low-level UDMA bindings")
        if hidden_states.stride(0) != self.hidden_size or hidden_states.stride(1) != 1:
            raise ValueError("dispatch UDMA requires contiguous hidden rows")
        if self._udma_dispatch_hidden is None:
            max_send = self.max_tokens_per_rank * self.top_k
            self._udma_dispatch_hidden = torch.empty(
                (max_send, self.hidden_size), dtype=self.activation_dtype,
                device=hidden_states.device)
            self._udma_dispatch_weights = torch.empty(
                max_send, dtype=self.context.routing_weight_mem.dtype,
                device=hidden_states.device)
        if (return_saved and self.enable_moonep
                and not _env_flag("MOE_MEGA_REPREFETCH", True)):
            raise ValueError(
                "shared single-kernel replica tables require MOE_MEGA_REPREFETCH=1")
        if self.enable_moonep:
            if self._replica_weight_buffers is None:
                from triton_dist.language.extra import libshmem_device

                if not all(callable(getattr(libshmem_device, name, None)) for name in
                           ("putmem_nbi_lowlevel", "putmem_signal_nbi_lowlevel",
                            "quiet_lowlevel")):
                    raise RuntimeError(
                        "single-kernel MoonEP requires upstream low-level UDMA Triton/SHMEM wheels "
                        "and ACLSHMEM initialized with MTE | UDMA")
            if self.hidden_size % 2:
                raise ValueError("single-kernel UDMA MoonEP requires even hidden_size")
            replica_weight_push_geometry(
                2 * self.hidden_size * (gate_up_weight.shape[2] // 2),
                chunk_bytes=self.config.moonep_udma_chunk_bytes,
            )
            self._ensure_replica_weight_buffers(gate_up_weight, down_weight)
        _fc1_recompute = fc1_recompute_default()
        save_fc1_for_bwd = return_saved and not _fc1_recompute
        direct_fc1_save = (
            save_fc1_for_bwd and _env_flag("MOE_FWD_DIRECT_SAVED_FC1", True)
        )
        lazy_fc1_staging = True
        self._ensure_single_kernel_buffers(
            gate_up_weight,
            allocate_fc1_staging=(not lazy_fc1_staging
                                  or (save_fc1_for_bwd and not direct_fc1_save)),
        )
        fc1_save = self._single_fc1_output
        fc1_scale_save = self._single_fc1_scale
        if direct_fc1_save:
            fc1_save = self._new_single_fc1_output(gate_up_weight)
            if self._save_fc1_dtype == "fp8":
                fc1_scale_save = self._new_single_fc1_scale(gate_up_weight)
        num_tokens = hidden_states.shape[0]
        num_routes = selected_experts.numel()
        ffn_size = gate_up_weight.shape[2] // 2
        max_received_routes = self._single_forward_rows()
        if max_received_routes >= torch.iinfo(torch.int32).max:
            raise ValueError("dispatch receive offsets exceed int32 range")
        gate_up_for_gemm = gate_up_weight.transpose(-1, -2)
        output = torch.empty(
            (num_tokens, self.hidden_size),
            dtype=self.activation_dtype,
            device=hidden_states.device,
        )
        signal_epoch = self._reserve_single_signal_epoch()
        launch_options = (
            {"limit_auto_multi_buffer_of_local_buffer": "no-l0c"}
            if max(
                self.config.fc1_gemm_block_size_m
                * self.config.fc1_gemm_block_size_n,
                self.config.fc2_combine_block_size_m
                * self.config.fc2_gemm_block_size_n,
            )
            > 128 * 256
            else {}
        )
        launch_options["has_auto_blockify_blacklist_op"] = False
        launch_options.update(
            enable_dynamic_cv_pipeline=False, enable_mixed_cv=True,
            disable_auto_inject_block_sync=True, set_workspace_multibuffer=0,
            limit_auto_multi_buffer_buffer="only-cube")
        self._route_to_send[:num_routes].fill_(-1)
        _kernel_fused_forward[self.num_aicore_programs, 1, 1](
            hidden_states,
            selected_experts,
            routing_weights,
            gate_up_for_gemm,
            down_weight,
            self.context.peer_mem,
            self.context.routing_weight_mem,
            self.context.signal_mem,
            self._single_pipeline_signal_storage,
            self.context.signal_mem.view(torch.uint64),
            self._single_pipeline_signal_storage.view(torch.uint64),
            self._udma_dispatch_hidden,
            self._udma_dispatch_weights,
            self._combine_fc2_buf,
            self._single_fc2_output,
            self._single_weighted_activation,
            fc1_save if save_fc1_for_bwd else None,
            fc1_scale_save if save_fc1_for_bwd else None,
            output,
            self.context.metadata_counts_mem,
            self.context.metadata_send_bucket_starts,
            self.context.metadata_send_bucket_dst_starts,
            self.context.metadata_recv_counts_re,
            self.context.metadata_recv_seg_starts,
            self.context.metadata_recv_per_expert,
            self.context.metadata_recv_expert_offs,
            self.context.metadata_stats,
            self._single_core_bucket_cursors,
            self._single_send_token_indices,
            self._single_send_route_indices,
            self._route_to_send,
            self._pull_tile_dst_start,
            self._single_wave_expert_offsets,
            self._single_wave_task_offsets,
            self._single_wave_tasks,
            self.context.planning_counts_mem if self.enable_moonep else self.context.metadata_counts_mem,
            self.context.planning_expert_count,
            self.context.planning_transfers,
            self.context.planning_allocation,
            self.context.planning_alloc_cumsum,
            self.context.planning_experts_to_copy,
            self.context.planning_inverse_experts_to_copy,
            self.context.planning_replica_counts,
            self.context.planning_source_prefix
            if self.enable_moonep
            else None,
            self._replica_weight_buffers.gate_up if self.enable_moonep else gate_up_for_gemm,
            self._replica_weight_buffers.down if self.enable_moonep else down_weight,
            self.context.replica_gate_ready if self.enable_moonep else self.context.signal_mem,
            self.context.replica_down_ready if self.enable_moonep else self.context.signal_mem,
            self.context.replica_gate_ready.view(torch.uint64) if self.enable_moonep else None,
            self.context.replica_down_ready.view(torch.uint64) if self.enable_moonep else None,
            num_routes,
            signal_epoch,
            float(self.situ_beta),
            (
                float(self.situ_linear_beta)
                if self.situ_linear_beta is not None
                else 0.0
            ),
float(self.clamp_limit),
            self.context.signal_mem,
            self.context.signal_mem,
            self.context.signal_mem,
            self.context.signal_mem,
            hidden_states.stride(0),
            hidden_states.stride(1),
            gate_up_for_gemm.stride(0),
            gate_up_for_gemm.stride(1),
            gate_up_for_gemm.stride(2),
            down_weight.stride(0),
            down_weight.stride(1),
            down_weight.stride(2),
            NUM_PROGRAM_CORES=self.num_aicore_programs,
            LOCAL_RANK=self.rank,
            WORLD_SIZE=self.world_size,
            NUM_EXPERTS=self.world_size * self.experts_per_rank,
            EXPERTS_PER_RANK=self.experts_per_rank,
            TOPK=self.top_k,
            HIDDEN=self.hidden_size,
            FFN=ffn_size,
            MAX_RECEIVED_ROUTES=max_received_routes,
            NUM_BINS_PAD=self.context.metadata_num_bins,
            COUNTS_GATE=1000000,
            MAX_SOURCE_TILES=self.context.max_source_tiles,
            MAX_PIPELINE_GROUPS=self._single_pipeline_max_groups,
            DISPATCH_BLOCK_M=self.config.single_kernel_dispatch_block_size_m,
            FC1_BLOCK_M=self.config.fc1_gemm_block_size_m,
            FC1_BLOCK_N=self.config.fc1_gemm_block_size_n,
            FC1_BLOCK_K=self.config.fc1_gemm_block_size_k,
            FC2_BLOCK_N=self.config.fc2_gemm_block_size_n,
            FC2_BLOCK_K=self.config.fc2_gemm_block_size_k,
            ACTIVATION={"swiglu": 0, "situglu": 1, "clamp_swiglu": 2}[self.activation],
            HAS_LINEAR_BETA=self.situ_linear_beta is not None,
            SAVE_FC1=save_fc1_for_bwd,
            FC1_FP8=self._save_fc1_dtype == "fp8",
            FC1_SAVE_FP16=self._save_fc1_dtype == "fp16",
            PIPELINE_GROUP_WINDOWS=self.config.single_kernel_group_windows,
            MOONEP=self.enable_moonep,
            OVERLAP_PREFETCH=self.config.overlap_prefetch,
            RAW_NUM_BINS=self.context.planning_num_bins,
            UDMA_CHUNK_ELEMENTS=self.config.moonep_udma_chunk_bytes // 2,
            TS_SLOTS=0,
            ACC_SLOTS=0,
            RING_SLOTS=0,
            TIMING=False,
            fc1_progress_ptr=None,
            FC1_PROGRESS=0,
            wait_dbg_ptr=self.context.signal_mem,
            WAIT_DEBUG=0,
            WORLD_SEARCH_STEPS=self.world_size.bit_length(),
            **launch_options,
        )
        self._tile_signal_epoch += 1
        self._routing_generation += 1
        self._routing_weights_keepalive = _keepalive_storage(routing_weights)
        if self.enable_moonep:
            self._single_weight_sources = (
                _keepalive_storage(gate_up_weight), _keepalive_storage(down_weight))
        if not return_saved:
            if self.receive_capacity_factor < self.world_size:
                required_received_routes = int(
                    self.context.metadata_stats[1].cpu()
                )
                if required_received_routes > max_received_routes:
                    raise ValueError(
                        f"peer buffer capacity {max_received_routes} routes is "
                        "smaller than the required receive size "
                        f"{required_received_routes}"
                    )
            return output
        saved = {
            **({} if _fc1_recompute else
               {"fc1_output": fc1_save if direct_fc1_save else fc1_save.clone()}),
            "recv_weights_sorted": self.context.routing_weight_mem.to(
                torch.bfloat16
            ),
            "hidden_states": hidden_states,
            "selected_experts": selected_experts,
            "routing_weights": routing_weights,
            "recv_expert_offsets": (
                self.context.metadata_recv_expert_offs.clone()
            ),
            "recv_counts_by_source_expert": (
                self.context.metadata_recv_counts_re.clone()
            ),
            "send_token_indices": self._single_send_token_indices.clone(),
            "send_route_indices": self._single_send_route_indices.clone(),
            "route_to_send_indices": self._route_to_send[:num_routes].clone(),
            "_routing_generation": self._routing_generation,
            "_owner_token": id(self._routing_owner_token),
            "_single_kernel_snapshot": True,
            "overlap_prefetch": self.config.overlap_prefetch,
            "_single_kernel_workspace": self._single_kernel_workspace,
            "_single_forward_workspace": self._single_forward_workspace,
            "_backward_workspace": self._backward_workspace,
        }
        if self._save_fc1_dtype == "fp8" and save_fc1_for_bwd:
            saved["fc1_output_scale"] = (
                fc1_scale_save if direct_fc1_save else fc1_scale_save.clone()
            )
            saved["fc1_scale_group_size"] = (
                self.config.fc1_gemm_block_size_n // 2
            )
        saved["_plan_pack"] = self._stage_single_kernel_plan_pack(
            saved, num_routes
        )
        if not defer_enrich:
            from ._enrich_backward_saved import enrich_backward_saved

            saved = enrich_backward_saved(
                self, saved,
                hidden_states=hidden_states,
                gate_up_weight=gate_up_weight,
                down_weight=down_weight,
            )
        return output, saved
    def forward(
        self,
        hidden_states: torch.Tensor,
        selected_experts: torch.Tensor,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        routing_weights: torch.Tensor,
        *,
        return_saved: bool = False,
        defer_enrich: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        'Run the complete BF16 post-routing MoE forward.'
        if self._finalized:
            raise RuntimeError("FusedMoEForward has been finalized")
        if type(return_saved) is not bool or type(defer_enrich) is not bool:
            raise TypeError("return_saved and defer_enrich must be bool")
        if defer_enrich and not return_saved:
            raise ValueError("defer_enrich=True requires return_saved=True")
        self._validate_dispatch_inputs(hidden_states, selected_experts)
        self._validate_gate_up_weight(gate_up_weight, hidden_states.device)
        current_stream = torch.npu.current_stream(hidden_states.device)
        if self._forward_stream is None:
            self._forward_stream = current_stream
        elif self._forward_stream != current_stream:
            raise RuntimeError(
                "FusedMoEForward is single-stream; recreate the operator for "
                "a different caller stream"
            )
        if (
            routing_weights.shape != selected_experts.shape
            or routing_weights.dtype != torch.float32
            or routing_weights.device != hidden_states.device
            or not routing_weights.is_contiguous()
        ):
            raise ValueError(
                "routing_weights must be contiguous FP32 with the same shape "
                "and device as selected_experts"
            )
        expected_down_shape = (
            self.experts_per_rank,
            self.hidden_size,
            gate_up_weight.shape[2] // 2,
        )
        if (
            down_weight.ndim != 3
            or tuple(down_weight.shape) != expected_down_shape
            or down_weight.dtype != self.activation_dtype
            or down_weight.device != hidden_states.device
        ):
            raise ValueError(
                "down_weight must be BF16 with shape "
                f"{expected_down_shape} on the input device (a strided "
                "natural-layout [E, F, H] view flows through unstaged)"
            )
        if self.enable_moonep and not down_weight.is_contiguous():
            down_weight = down_weight.contiguous()
        ffn_size = gate_up_weight.shape[2] // 2
        if (
            gate_up_weight.shape[2] % self.config.fc1_gemm_block_size_n
            or self.hidden_size % self.config.fc1_gemm_block_size_k
            or self.hidden_size % self.config.fc2_gemm_block_size_n
            or ffn_size % self.config.fc2_gemm_block_size_k
        ):
            raise ValueError(
                "configured FC1/FC2 N and K tiles must divide the weight dimensions"
            )
        return self._forward_single_kernel(
            hidden_states,
            selected_experts,
            gate_up_weight,
            down_weight,
            routing_weights,
            return_saved=return_saved,
            defer_enrich=defer_enrich,
        )

    def backward(self, saved, dy, peer_mem, grad_transport=None,
                 hidden_states=None, *, return_intermediates=True):
        """Run fused backward on a single-kernel saved contract."""
        from .backward import moe_backward_triton

        return moe_backward_triton(
            saved, dy, peer_mem, grad_transport,
            hidden_states=hidden_states,
            return_intermediates=return_intermediates,
        )


__all__ = ["FusedMoEForward"]
