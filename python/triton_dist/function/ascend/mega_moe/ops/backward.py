# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import os

import torch
import torch_npu  # noqa: F401
import triton

from triton_dist.function.ascend.mega_moe.runtime.backward_config import (
    BackwardExecutionConfig,
    fc1_recompute_default,
    resolve_grad_pull_buffer_depth,
    resolve_wgrad_tiles,
)
from triton_dist.function.ascend.mega_moe.runtime.backward_workspace import (
    _allocate_mega_phase_scratch,
    _allocate_mega_weight_grads,
    _ensure_bwd_signal_mem,
    _ensure_mega_combine_buf,
    _ensure_mega_redispatch_buf,
    _ensure_mega_signal_local,
)
from triton_dist.function.ascend.mega_moe.runtime.device import device_utils, ncore
from triton_dist.function.ascend.mega_moe.runtime.replica_grad_transport import (
    build_owner_pull_descriptors_by_home,
    grad_push_replica_layout,
)
from triton_dist.function.ascend.mega_moe.runtime.replica_weight_prefetch import (
    gate_up_layout_matches,
    replica_weight_push_geometry,
)
from triton_dist.function.ascend.mega_moe.runtime.routing_layout import (
    _allocate_snapshot_gemm_tiles,
    _combine_gemm_tile,
    _combine_snapshot_maps,
    _combine_static_maps,
    _dispatch_gemm_tile,
    _gemm_tile_maps,
    _prepare_dispatch_fc2_bwd,
    _push_block,
    resolve_combine_gemm_bm,
)
from triton_dist.kernels.ascend.mega_moe.backward_udma import (
    GATE_PAD,
    require_backward_token_udma,
)
from triton_dist.kernels.ascend.mega_moe import fused_backward as _fused_backward
from triton_dist.kernels.ascend.mega_moe.replica_grad_reduce import (
    launch_replica_grad_barrier,
    zero_consumed_replica_slots,
)
from triton_dist.kernels.ascend.mega_moe.replica_weight_prefetch import (
    _kernel_compact_local_replica_descriptors,
    _kernel_replica_repush_store,
    _kernel_replica_repush_udma,
    _kernel_replica_weight_prefetch_barrier,
)


class _MegaBackwardLaunch:
    """Prepare and execute one fused backward launch in ordered phases."""

    def __init__(self, saved, dy, peer_mem, grad_transport, hidden_states,
                 return_intermediates):
        self.saved = saved
        self.dy = dy
        self.peer_mem = peer_mem
        self.grad_transport = grad_transport
        self.hidden_states = hidden_states
        self.return_intermediates = return_intermediates

    def run(self):
        # Resolve schedule, transport and gradient-reduction policy.
        self._resolve_execution()
        # Start the MoonEP replica-weight push early to overlap setup.
        self._launch_early_reprefetch()
        # Build dispatch/FC2 layouts, signals and capacity bounds.
        self._prepare_layout()
        # Choose saved vs recomputed FC1 and resolve FP8 scale metadata.
        self._prepare_saved_fc1()
        # Allocate phase scratch, weight gradients and redispatch buffers.
        self._prepare_backward_buffers()
        # Resolve combine/wgrad/dispatch tiles and task counts.
        self._resolve_launch_geometry()
        # Resolve activation parameters and pipeline/prefetch flags.
        self._resolve_activation_and_pipeline()
        # Prepare MoonEP replica-gradient descriptors and scratch buffers.
        self._prepare_grad_reduce()
        # Prepare replica-weight reprefetch (fused or external transport).
        self._prepare_replica_reprefetch()
        # Assemble positional and keyword arguments for the fused kernel.
        self._assemble_launch_arguments()
        # Launch the recompute or saved-mode backward kernel.
        self._launch_kernel()
        # Collect reduced and per-rank gradients into the result dict.
        return self._collect_gradients()

    def _resolve_execution(self):
        saved = self.saved
        execution = BackwardExecutionConfig.resolve(saved, self.grad_transport)
        self.reprefetch_transport = execution.reprefetch_transport
        self.fused_reprefetch_requested = execution.fused_reprefetch
        self.pipeline_reprefetch_requested = execution.pipeline_reprefetch
        self.backward_schedule = execution.schedule
        self.dispatch_udma = execution.dispatch_udma
        self.redispatch_udma = execution.redispatch_udma
        self.grad_reduce = execution.grad_reduce
        self.grad_transport_mode = execution.grad_transport_mode
        if self.dispatch_udma or self.redispatch_udma:
            require_backward_token_udma()
        self.use_moonep = bool(saved.get("use_moonep"))
        workspace = saved.get("_single_kernel_workspace")
        if workspace is not None:
            workspace.check_stream()
            if self.use_moonep and os.environ.get("MOE_MEGA_REPREFETCH", "1") != "1":
                raise ValueError(
                    "shared single-kernel replica tables require MOE_MEGA_REPREFETCH=1")
            if int(saved["world_size"]) > 1:
                launch_replica_grad_barrier(ncore())
        self.grad_pull = self.grad_reduce and self.grad_transport_mode == "udma_pull"
        self.grad_pull_buffer_depth = (
            resolve_grad_pull_buffer_depth() if self.grad_pull else 1
        )
        self.partial_dtype = (
            self.grad_transport.buffers.partial_gradient_dtype
            if self.grad_transport is not None else self.dy.dtype
        )
        if self.partial_dtype == torch.float32 and not self.grad_pull:
            raise ValueError("FP32 replica gradients require udma_pull")
        self.direct_grad_reduce = self.grad_reduce and self.grad_transport_mode == "udma"
        self.split_wgrad = self.direct_grad_reduce and not self.return_intermediates
        self.device = self.dy.device
        self.rank = saved["ep_rank"]
        self.W = saved["world_size"]

    def _launch_early_reprefetch(self):
        saved = self.saved
        self.early_reprefetch_epoch = None
        if not (
            self.use_moonep
            and self.backward_schedule.external_panels
            and os.environ.get("MOE_MEGA_REPREFETCH", "1") == "1"
            and int(saved["active_physical_experts_per_rank"])
            > int(saved["home_experts_per_rank"])
        ):
            return
        if not (
            self.reprefetch_transport == "udma"
            and self.fused_reprefetch_requested
            and self.pipeline_reprefetch_requested
        ):
            raise ValueError("external prefetch requires fused UDMA and PIPELINE=1")
        if not (
            saved["fc2"].is_contiguous()
            and saved["replica_down"].is_contiguous()
            and gate_up_layout_matches(
                saved["fc1_combined"].transpose(1, 2), saved["replica_gate_up"])
        ):
            raise ValueError(
                "external prefetch requires matching dense home and replica weight storage")
        self.early_reprefetch_epoch = saved["replica_buffers"].next_push_epoch()
        early_h, early_f = int(saved["hidden_dim"]), int(saved["ffn_dim"])
        early_chunk = int(
            os.environ.get("MEGAMOE_UDMA_CHUNK_BYTES", 64 * 1024 * 1024)) // 2
        _kernel_replica_repush_udma[(ncore(), 1, 1)](
            saved["fc1_combined"], saved["fc2"],
            saved["replica_gate_up"], saved["replica_down"],
            saved["replica_gate_ready"].view(torch.uint64),
            saved["replica_down_ready"].view(torch.uint64),
            saved["experts_to_copy"], self.early_reprefetch_epoch,
            LOCAL_RANK=self.rank, WORLD_SIZE=self.W,
            EPR=int(saved["home_experts_per_rank"]),
            GU_ELEMS=2 * early_h * early_f, GU_CHUNK=early_chunk,
            DN_ELEMS=early_h * early_f, DN_CHUNK=early_chunk,
            WAIT_COMPLETION=False, PANEL_MASK=3,
            DOWN_FIRST_ALL_SLOTS=True, submit=1)

    def _prepare_layout(self):
        saved = self.saved
        self.dispatch_fc2_metadata = _prepare_dispatch_fc2_bwd(saved, self.dy)
        dispatch_fc2_metadata = self.dispatch_fc2_metadata
        self.physical_experts_per_rank = dispatch_fc2_metadata["E"]
        self.H = dispatch_fc2_metadata["H"]
        self.N1 = dispatch_fc2_metadata["N"]
        self.K1 = dispatch_fc2_metadata["K"]
        self.M = dispatch_fc2_metadata["M"]
        self.ffn = self.N1
        self.replica_fc2 = dispatch_fc2_metadata.get(
            "replica_fc2", dispatch_fc2_metadata["fc2"])
        self.home_e = int(dispatch_fc2_metadata.get("home_experts", self.physical_experts_per_rank))
        self.active_e = int(dispatch_fc2_metadata.get("active_experts", self.physical_experts_per_rank))
        self.sig_tiles_bound = max(
            1, -(-int(saved["batch_size"]) * int(saved["topk"]) // 64))
        self.signal_mem = _ensure_bwd_signal_mem(
            saved, self.W, self.physical_experts_per_rank, self.sig_tiles_bound)
        self.signal_epoch = saved.get("_bwd_tile_signal_epoch", 1)
        saved["_bwd_tile_signal_epoch"] = self.signal_epoch + 1
        self.x_signal_mem = self.signal_mem
        self.x_signal_epoch = 0
        self.reprefetch_fused = (
            self.use_moonep
            and self.active_e > self.home_e
            and os.environ.get("MOE_MEGA_REPREFETCH", "1") == "1"
            and self.reprefetch_transport == "udma"
            and self.fused_reprefetch_requested
        )
        self.compact_metadata = bool(saved.get("_mega_metadata_reuse"))
        if self.compact_metadata and os.environ.get("MOE_SAVED_RECOMPUTE", "1") != "1":
            raise ValueError("metadata reuse requires the saved-recompute contract")
        self.combine_metadata = (
            _combine_snapshot_maps(saved)
            if self.compact_metadata else _combine_static_maps(saved)
        )
        max_rows_w_bound = saved.get("max_rows_w_bound")
        self.max_rows_w = (
            max(1, int(max_rows_w_bound)) if isinstance(max_rows_w_bound, int)
            else max(1, int(self.combine_metadata["expert_counts"].max().item()))
        )
        try:
            arch = str(device_utils().get_arch())
            self.return_udma_arch = arch.startswith(("Ascend950DT", "Ascend950PR"))
        except Exception:
            self.return_udma_arch = False
        self.pad_rows_w = self.max_rows_w
        peer_budget_rows = self.peer_mem.numel() // self.H
        if self.M + self.pad_rows_w > peer_budget_rows:
            raise ValueError(
                f"mega backward wgrad pad overruns peer_mem: needs "
                f"{self.M} + {self.pad_rows_w} = {self.M + self.pad_rows_w} rows, "
                f"window has {peer_budget_rows} — raise ep_plan."
                "megamoe_receive_capacity_factor (the MoonEP default 2.0 "
                "covers the bound; smaller explicit values fail here loudly)")
        self.saved_recompute = os.environ.get("MOE_SAVED_RECOMPUTE", "1") == "1"
        self.fc1_recompute = fc1_recompute_default()

    def _prepare_saved_fc1(self):
        saved = self.saved
        if (
            not self.fc1_recompute
            and os.environ.get("MEGAMOE_BWD_FC1_RECOMPUTE") == "1"
            and not self.saved_recompute
        ):
            print(
                f"[mega r{self.rank}] MEGAMOE_BWD_FC1_RECOMPUTE=1 ignored: it "
                "rides the MOE_SAVED_RECOMPUTE=1 kernel (its re-dispatch "
                "slab is the recompute GEMM's A matrix)",
                flush=True,
            )
        if self.fc1_recompute:
            self.fc1_output = torch.empty(
                self.M, 2 * self.ffn, dtype=torch.bfloat16, device=self.device)
            self.fc1_fp8 = False
            self.fc1_scale = self.fc1_output
            self.fc1_group_n = 1
        else:
            self.fc1_output = saved["fc1_output"].contiguous()
            self.fc1_fp8 = self.fc1_output.dtype == torch.float8_e4m3fn
        if self.fc1_fp8:
            self.fc1_scale = saved["fc1_output_scale"].contiguous()
            self.fc1_group_n = int(saved["fc1_scale_group_size"])
            if (
                self.fc1_scale.dtype != torch.float32
                or self.fc1_output.shape[1] % self.fc1_group_n
                or tuple(self.fc1_scale.shape)
                != (self.M, self.fc1_output.shape[1] // self.fc1_group_n)
            ):
                raise ValueError(
                    "fc1_output_scale must be FP32 [rows, 2F // "
                    "fc1_scale_group_size] matching the FP8 fc1_output")
        else:
            self.fc1_scale = self.fc1_output
            self.fc1_group_n = 1
        if self.saved_recompute:
            if self.hidden_states is None:
                raise ValueError(
                    "MOE_SAVED_RECOMPUTE=1 needs the forward input hidden_states "
                    "(the saved pre-dispatch token copy) passed into the backward")
            if tuple(self.hidden_states.shape) != (saved["batch_size"], self.H):
                raise ValueError(
                    f"hidden_states {tuple(self.hidden_states.shape)} does not match "
                    f"the saved forward input {(saved['batch_size'], self.H)}")
        return_transport = os.environ.get("MOE_MEGA_TOKEN_TRANSPORT", "udma").lower()
        if return_transport not in ("store", "udma"):
            raise ValueError("MOE_MEGA_TOKEN_TRANSPORT must be store or udma")
        self.return_udma = (
            return_transport == "udma"
            and self.saved_recompute
            and self.return_udma_arch
            and not self.return_intermediates
        )
        if self.return_udma:
            require_backward_token_udma()

    def _prepare_backward_buffers(self):
        saved = self.saved
        reuse_phase_scratch = not self.return_intermediates
        self.grad_swiglu, self.orig_in3, self.hidden_buf = _allocate_mega_phase_scratch(
            self.M + self.pad_rows_w,
            self.H + (GATE_PAD if self.return_udma else 0),
            self.ffn, self.dy.dtype, self.device,
            reuse=reuse_phase_scratch,
        )
        self.grad_swiglu = self.grad_swiglu[:self.M]
        self.grad_fc1_output = torch.empty(
            self.M + self.pad_rows_w, 2 * self.ffn,
            dtype=torch.bfloat16, device=self.device)[:self.M]
        self.grad_gate = torch.empty(self.M, dtype=torch.float32, device=self.device)
        if not self.saved_recompute:
            self.orig_in3[:self.M].copy_(saved["swiglu_out_weighted"])
        (
            self.grad_fc1,
            self.grad_fc2,
            self.replica_grad_fc1,
            self.replica_grad_fc2,
        ) = _allocate_mega_weight_grads(
            self.physical_experts_per_rank, self.home_e, self.H, self.ffn,
            self.partial_dtype, self.device, split=self.split_wgrad,
            forward_workspace=saved.get("_single_forward_workspace"),
        )
        if self.saved_recompute:
            rows_bound = int(saved["batch_size"]) * int(saved["topk"]) * (self.W + 1)
            if self.use_moonep and saved.get("_single_kernel_snapshot"):
                rows_bound = 2 * max(
                    1, int(saved["batch_size"]) * int(saved["topk"]))
                if self.M + self.pad_rows_w > rows_bound:
                    raise ValueError(
                        "MoonEP redispatch bound exceeded: needs "
                        f"{self.M} + {self.pad_rows_w} rows, capacity is {rows_bound}")
            self.orig_in5 = _ensure_mega_redispatch_buf(saved, rows_bound * self.H)
            self.in5_sm, self.in5_sk = self.H, 1
            if self.redispatch_udma:
                self.send_src_idx = self.dispatch_fc2_metadata["bwd_expert_sort"]
            elif self.compact_metadata:
                self.send_src_idx = saved["send_token_indices"]
            else:
                self.send_src_idx = (
                    self.dispatch_fc2_metadata["bwd_expert_sort"].to(torch.int64)
                    // saved["topk"]
                ).to(torch.int32).contiguous()
            self.redis_src = self.hidden_states.to(self.dy.dtype).contiguous()
        else:
            self.orig_in5 = torch.empty(
                self.M + self.pad_rows_w, self.H,
                dtype=self.dy.dtype, device=self.device)
            self.orig_in5[:self.M].copy_(saved["recv_hidden_sorted"])
            self.in5_sm, self.in5_sk = self.orig_in5.stride(0), self.orig_in5.stride(1)
            self.send_src_idx = self.dispatch_fc2_metadata["send_counts_re"]
            self.redis_src = self.fc1_output
        packed_rows = max(
            1, triton.cdiv(int(self.dispatch_fc2_metadata["total_send"]), 64)
        ) * 64
        self.dispatch_packed = (
            torch.empty(packed_rows, self.H, dtype=self.peer_mem.dtype, device=self.device)
            if self.dispatch_udma else self.dispatch_fc2_metadata["gco"]
        )
        self.redispatch_packed = (
            torch.empty(packed_rows, self.H, dtype=self.orig_in5.dtype, device=self.device)
            if self.redispatch_udma else self.redis_src
        )
        self.dispatch_signal_u64 = (
            self.signal_mem.view(torch.uint64)
            if self.dispatch_udma or self.redispatch_udma else self.signal_mem
        )

    def _resolve_launch_geometry(self):
        try:
            l0c_128k = str(device_utils().get_arch()).startswith("Ascend910")
        except Exception:
            l0c_128k = False
        self.cbm, self.cbn, self.cbk, self.cns = _combine_gemm_tile()
        self.cbm = resolve_combine_gemm_bm()
        self.tiles = (
            _allocate_snapshot_gemm_tiles(self.saved, self.cbm)
            if self.compact_metadata else _gemm_tile_maps(self.saved, self.cbm)
        )
        self.x_seen = self.signal_mem
        self.x_seen_stride = 1
        self.num_tn4 = (self.H + self.cbn - 1) // self.cbn
        self.grad_hidden = torch.empty(
            self.combine_metadata["B"], self.H, dtype=self.dy.dtype, device=self.device)
        self.grad_routing = torch.empty(
            self.combine_metadata["B"] * self.combine_metadata["topk"], dtype=torch.float32, device=self.device)
        self.wbm, self.wbn, self.wbk, self.wns = resolve_wgrad_tiles()
        self.dbm, self.dbn, self.dbk = _dispatch_gemm_tile()
        self.dispatch_m_split = int(os.environ.get("MOE_MEGA_DISPATCH_M_SPLIT", "4"))
        if self.dispatch_m_split not in (1, 2, 4, 8):
            raise ValueError("MOE_MEGA_DISPATCH_M_SPLIT must be 1, 2, 4, or 8")
        self.dispatch_rotate_parts = (
            os.environ.get("MOE_MEGA_DISPATCH_ROTATE_PARTS", "1") == "1")
        self.dispatch_tile_split = int(os.environ.get("MOE_MEGA_DISPATCH_TILE_SPLIT", "4"))
        if self.dispatch_tile_split not in (1, 2, 4, 8):
            raise ValueError("MOE_MEGA_DISPATCH_TILE_SPLIT must be 1, 2, 4, or 8")
        self.dispatch_copy_elements = int(
            os.environ.get("MOE_DISPATCH_COPY_ELEMENTS", "65536"))
        if self.dispatch_copy_elements not in (4096, 8192, 16384, 32768, 65536):
            raise ValueError(
                "MOE_DISPATCH_COPY_ELEMENTS must be 4096, 8192, 16384, 32768, or 65536")
        self.dbm = int(os.environ.get(
            "MOE_DISPATCH_GEMM_BM",
            "128" if l0c_128k or not self.fc1_recompute else str(self.cbm)))
        self.num_tn3 = (self.H + self.wbn - 1) // self.wbn
        self.num_tk3 = (self.ffn + self.wbk - 1) // self.wbk
        self.num_tn5 = (2 * self.ffn + self.wbn - 1) // self.wbn
        self.num_tk5 = (self.H + self.wbk - 1) // self.wbk
        self.w3_total = self.physical_experts_per_rank * self.num_tn3 * self.num_tk3
        self.w5_total = self.physical_experts_per_rank * self.num_tn5 * self.num_tk5
        self.w5_split = (
            self.physical_experts_per_rank * ((self.num_tn5 * self.num_tk5 + 1) // 2)
            if self.saved_recompute else self.w5_total // 2
        )

    def _resolve_activation_and_pipeline(self):
        saved = self.saved
        activation = saved.get("activation", "swiglu")
        if activation in (None, "swiglu"):
            self.act, self.beta, self.lbeta = 0, 1.0, 1.0
            self.has_lb, self.clamp_lim = False, 7.0
        elif activation == "situglu":
            self.act = 1
            self.beta = 1.0 if saved.get("situ_beta") is None else float(saved["situ_beta"])
            self.lbeta = (
                1.0 if saved.get("situ_linear_beta") is None
                else float(saved["situ_linear_beta"])
            )
            self.has_lb = saved.get("situ_linear_beta") is not None
            self.clamp_lim = 7.0
        elif activation == "clamp_swiglu":
            self.act = 2
            self.beta, self.lbeta, self.has_lb = 1.0, 1.0, False
            self.clamp_lim = (
                7.0 if saved.get("clamp_limit") is None
                else float(saved["clamp_limit"])
            )
        else:
            raise ValueError(f"unknown activation for the backward: {activation!r}")

        # NOTE: this discipline is hardening only — the symmetric hot-expert gate
        self.reprefetch = (
            self.use_moonep
            and self.active_e > self.home_e
            and os.environ.get("MOE_MEGA_REPREFETCH", "1") == "1"
        )
        self.early_down_pull = self.saved_recompute and self.grad_pull
        self.grad_wave_pull = (
            self.early_down_pull
            and self.partial_dtype == torch.float32
            and self.saved_recompute
            and not self.return_intermediates
            and self.ffn % self.wbn == 0
        )
        self.combine_buf = _ensure_mega_combine_buf(
            saved, self.combine_metadata["B"] * self.combine_metadata["topk"] * (self.H + GATE_PAD), GATE_PAD)
        self.replica_w4 = self.combine_metadata["replica_weight"]
        self.tile_home_bound4 = self.tiles["tile_home_bound"]
        self.home_base4 = int(self.combine_metadata["home_experts"])

    def _prepare_grad_reduce(self):
        saved = self.saved
        dispatch_fc2_metadata = self.dispatch_fc2_metadata
        grad_transport = self.grad_transport
        if self.grad_reduce:
            home_experts_per_rank = grad_transport.experts_per_rank
            if self.physical_experts_per_rank != 2 * home_experts_per_rank:
                raise ValueError(
                    "the in-kernel grad_reduce assumes the full replica budget "
                    "physical_experts_per_rank must equal 2 * home_experts_per_rank, "
                    f"got {self.physical_experts_per_rank} and {home_experts_per_rank}")
            if (
                grad_transport.gate_up_expert_shape != (self.H, 2 * self.ffn)
                or grad_transport.down_expert_shape != (self.H, self.ffn)
            ):
                raise ValueError(
                    "the borrowed replica tables "
                    f"{grad_transport.gate_up_expert_shape}/"
                    f"{grad_transport.down_expert_shape} disagree with the mega "
                    f"shapes {(self.H, 2 * self.ffn)}/{(self.H, self.ffn)}")
            from triton_dist.function.ascend.mega_moe.runtime._plan_pack import pinned_h2d

            grad_desc_peer, grad_desc_slot, _grad_desc_home, grad_home_offsets = (
                build_owner_pull_descriptors_by_home(
                    grad_transport.experts_to_copy_cpu, self.rank, home_experts_per_rank))
            grad_desc_peer = pinned_h2d(grad_desc_peer, self.device)
            grad_desc_slot = pinned_h2d(grad_desc_slot, self.device)
            grad_home_offsets = pinned_h2d(grad_home_offsets, self.device)
            self.consumed = grad_transport.consumed_slots()
            grad_consumed_slots = (
                pinned_h2d(torch.tensor(self.consumed, dtype=torch.int32), self.device)
                if self.consumed
                else torch.empty(0, dtype=torch.int32, device=self.device)
            )
            grad_consumed_count = len(self.consumed)
            reduction_dtype = self.dy.dtype if self.direct_grad_reduce else torch.float32
            if self.split_wgrad:
                acc_gate_up, acc_down = self.grad_fc1, self.grad_fc2
            else:
                if self.grad_wave_pull:
                    acc_gate_up = self.grad_fc1[:home_experts_per_rank]
                else:
                    acc_gate_up = torch.empty(
                        (home_experts_per_rank, 2 * self.ffn, self.H),
                        dtype=reduction_dtype, device=self.device)
                acc_down = torch.empty(
                    (home_experts_per_rank, self.H, self.ffn),
                    dtype=reduction_dtype, device=self.device)
            gate_up_slot = grad_transport.buffers.gate_up_partial_grad_slots
            down_slot = grad_transport.buffers.down_partial_grad_slots
            if self.grad_wave_pull:
                self.replica_grad_fc1 = gate_up_slot.view(home_experts_per_rank, 2 * self.ffn, self.H)
            gate_up_elems = self.H * 2 * self.ffn
            down_elems = self.H * self.ffn
            grad_chunk_bytes = grad_transport.transport_staging_chunk_bytes
            grad_chunk_override = os.environ.get(
                "MOE_MEGA_GRAD_CHUNK_BYTES",
                str(1024 * 1024) if self.grad_pull else None)
            if grad_chunk_override is not None:
                grad_chunk_bytes = int(grad_chunk_override)
                if grad_chunk_bytes not in (256 * 1024, 512 * 1024, 1024 * 1024):
                    raise ValueError(
                        "MOE_MEGA_GRAD_CHUNK_BYTES requires UDMA and "
                        "256, 512, or 1024 KiB")
            element_bytes = gate_up_slot.element_size()
            grad_chunk_elems = min(grad_chunk_bytes // element_bytes, gate_up_elems, down_elems)
            grad_accum_block = int(grad_transport.acc_block)
            grad_udma = self.grad_transport_mode == "udma"
            if self.grad_pull:
                max_steps = grad_desc_peer.numel() * max(
                    triton.cdiv(triton.cdiv(gate_up_elems, grad_chunk_elems), ncore()),
                    triton.cdiv(triton.cdiv(down_elems, grad_chunk_elems), ncore()))
                if max_steps >= (1 << 31):
                    raise ValueError("gradient pull ring sequence exceeds int32")
                scratch = grad_transport.buffers.ensure_grad_pull_scratch(
                    ncore(), self.grad_pull_buffer_depth, grad_chunk_elems, grad_chunk_elems)
                staging_gu, staging_dn = scratch["staging_gu"], scratch["staging_dn"]
                grad_arr_gu, grad_arr_dn = scratch["arr_gu"], scratch["arr_dn"]
                grad_arr_gu_u64 = grad_arr_gu.view(torch.uint64)
                grad_arr_dn_u64 = grad_arr_dn.view(torch.uint64)
                grad_cred_gu, grad_cred_dn = scratch["cred_gu"], scratch["cred_dn"]
                grad_push_sched = torch.empty(0, dtype=torch.int32, device=self.device)
                gtrans_epoch = 0
            else:
                replica_capacity, grad_push_sched = grad_push_replica_layout(
                    grad_transport.experts_to_copy_cpu, self.rank,
                    planner_bound=bool(saved.get("_single_kernel_snapshot")))
                gu_tasks = replica_capacity * triton.cdiv(gate_up_elems, grad_chunk_elems)
                dn_tasks = replica_capacity * triton.cdiv(down_elems, grad_chunk_elems)
                scratch = grad_transport.buffers.ensure_grad_push_scratch(
                    gu_tasks, grad_chunk_elems, dn_tasks, grad_chunk_elems, self.device)
                staging_gu = scratch["staging_gu"]
                staging_dn = scratch["staging_dn"]
                grad_arr_gu = scratch["arr_gu"]
                grad_arr_dn = scratch["arr_dn"]
                grad_arr_gu_u64 = scratch["arr_gu"].view(torch.uint64)
                grad_arr_dn_u64 = scratch["arr_dn"].view(torch.uint64)
                grad_cred_gu = grad_cred_dn = self.signal_mem
                gtrans_epoch = grad_transport.buffers.next_push_epoch(floor=1)
                grad_push_sched = pinned_h2d(grad_push_sched, self.device)
        else:
            self.consumed = None
            home_experts_per_rank = self.home_e
            grad_consumed_count = 0
            dead_i32 = torch.empty(0, dtype=torch.int32, device=self.device)
            acc_gate_up = self.grad_fc1
            acc_down = self.grad_fc2
            gate_up_slot = self.grad_fc1
            down_slot = self.grad_fc2
            grad_desc_peer = grad_desc_slot = grad_home_offsets = grad_consumed_slots = dead_i32
            staging_gu = staging_dn = self.grad_hidden
            gate_up_elems = down_elems = 1
            grad_chunk_elems = 1
            grad_accum_block = 1
            grad_udma = False
            grad_arr_gu = grad_arr_dn = grad_cred_gu = grad_cred_dn = self.signal_mem
            grad_arr_gu_u64 = grad_arr_dn_u64 = self.signal_mem[:2].view(
                torch.uint64)
            grad_push_sched = dead_i32
            gtrans_epoch = 0
        self.acc_gate_up = acc_gate_up
        self.acc_down = acc_down
        self.grad_reduce_kwargs = dict(
            acc_gate_up_ptr=acc_gate_up,
            acc_down_ptr=acc_down,
            gate_up_slot_ptr=gate_up_slot,
            down_slot_ptr=down_slot,
            grad_desc_peer_ptr=grad_desc_peer,
            grad_desc_slot_ptr=grad_desc_slot,
            grad_home_offsets_ptr=grad_home_offsets,
            grad_arr_gu_ptr=grad_arr_gu_u64,
            grad_arr_dn_ptr=grad_arr_dn_u64,
            grad_arr_gu_i32_ptr=grad_arr_gu,
            grad_arr_dn_i32_ptr=grad_arr_dn,
            grad_cred_gu_ptr=grad_cred_gu,
            grad_cred_dn_ptr=grad_cred_dn,
            grad_push_sched_ptr=grad_push_sched,
            gtrans_epoch=gtrans_epoch,
            GRAD_UDMA=grad_udma,
            GRAD_PULL=self.grad_pull,
            GRAD_PULL_BUFFER_DEPTH=self.grad_pull_buffer_depth,
            grad_consumed_slots_ptr=grad_consumed_slots,
            grad_consumed_count=grad_consumed_count,
            staging_gu_ptr=staging_gu,
            staging_dn_ptr=staging_dn,
            gate_up_elems=gate_up_elems,
            down_elems=down_elems,
            GRAD_REDUCE=self.grad_reduce,
            GRAD_CHUNK=grad_chunk_elems,
            ACC_BLK=grad_accum_block,
            GRAD_ACCUM_BLOCK=grad_accum_block,
        )

    def _prepare_replica_reprefetch(self):
        saved = self.saved
        self.rref_rb = saved.get("_mega_rref_rb")
        if self.rref_rb is None or self.rref_rb.numel() < ncore() * 64:
            self.rref_rb = torch.zeros(
                ncore() * 64, dtype=torch.bfloat16, device=self.device)
            saved["_mega_rref_rb"] = self.rref_rb
        self.gu_elems = 2 * self.ffn * self.H
        self.dn_elems = self.ffn * self.H
        self.gu_chunk, self.gu_nchunk = replica_weight_push_geometry(
            self.gu_elems, chunk_bytes=16 * 1024 * 1024)
        self.dn_chunk, self.dn_nchunk = replica_weight_push_geometry(
            self.dn_elems, chunk_bytes=4 * 1024 * 1024)
        self.rref_gu_src = self.combine_metadata["weight"]
        self.rref_dn_src = self.dispatch_fc2_metadata["fc2"]
        if self.reprefetch:
            try:
                repref_buffers = saved["replica_buffers"]
                self.repref_gate_ready = saved["replica_gate_ready"]
                self.repref_down_ready = saved["replica_down_ready"]
            except KeyError as exc:
                raise RuntimeError(
                    "MOE_MEGA_REPREFETCH=1 needs the pooling-era saved contract "
                    "(replica_buffers / replica_gate_ready / replica_down_ready); "
                    "re-run the forward on a current operator") from exc
            self.repref_epoch = (
                self.early_reprefetch_epoch
                if self.early_reprefetch_epoch is not None
                else repref_buffers.next_push_epoch()
            )
            if not gate_up_layout_matches(
                saved["fc1_combined"].transpose(1, 2), saved["replica_gate_up"]
            ):
                raise ValueError(
                    "MOE_MEGA_REPREFETCH=1 requires matching dense gate/up layouts")
            self.repref_etc = saved["experts_to_copy"]
            repref_etc_cpu = saved["experts_to_copy_cpu"]
            lo = self.rank * self.home_e
            owned = (repref_etc_cpu >= lo) & (repref_etc_cpu < lo + self.home_e)
            self.repref_desc_count = int(
                owned.sum().item() - owned[self.rank].sum().item())
            self.repref_gate_ready_u64 = self.repref_gate_ready.view(torch.uint64)
            self.repref_down_ready_u64 = self.repref_down_ready.view(torch.uint64)
            self.desc_ids = saved.get("_mega_repref_desc_ids")
            if self.desc_ids is None or self.desc_ids.numel() < self.W * self.home_e:
                self.desc_ids = torch.empty(
                    self.W * self.home_e, dtype=torch.int32, device=self.device)
                saved["_mega_repref_desc_ids"] = self.desc_ids
            if not self.reprefetch_fused:
                _kernel_compact_local_replica_descriptors[1, 1, 1](
                    self.repref_etc, self.desc_ids,
                    LOCAL_RANK=self.rank, WORLD_SIZE=self.W,
                    EXPERTS_PER_RANK=self.home_e)
            if self.reprefetch_fused:
                udma_chunk = int(os.environ.get(
                    "MEGAMOE_UDMA_CHUNK_BYTES", 64 * 1024 * 1024)) // 2
                self.gu_chunk = udma_chunk
                self.gu_nchunk = triton.cdiv(self.gu_elems, udma_chunk)
                self.dn_chunk = udma_chunk
                self.dn_nchunk = triton.cdiv(self.dn_elems, udma_chunk)
            elif self.reprefetch_transport == "udma":
                udma_chunk_elems = int(os.environ.get(
                    "MEGAMOE_UDMA_CHUNK_BYTES", 64 * 1024 * 1024)) // 2
                _kernel_replica_repush_udma[(ncore(), 1, 1)](
                    self.rref_gu_src, self.rref_dn_src,
                    self.replica_w4, self.replica_fc2,
                    self.repref_gate_ready_u64, self.repref_down_ready_u64,
                    self.repref_etc, self.repref_epoch,
                    LOCAL_RANK=self.rank, WORLD_SIZE=self.W, EPR=self.home_e,
                    GU_ELEMS=self.gu_elems, GU_CHUNK=udma_chunk_elems,
                    DN_ELEMS=self.dn_elems, DN_CHUNK=udma_chunk_elems)
            else:
                _kernel_replica_repush_store[(ncore(), 1, 1)](
                    self.rref_gu_src, self.rref_dn_src,
                    self.replica_w4, self.replica_fc2,
                    self.repref_gate_ready, self.repref_down_ready,
                    self.repref_etc, self.desc_ids, self.repref_desc_count,
                    self.repref_epoch,
                    LOCAL_RANK=self.rank, EPR=self.home_e,
                    GU_ELEMS=self.gu_elems, DN_ELEMS=self.dn_elems,
                    rb_ptr=self.rref_rb)
            if not self.reprefetch_fused and self.W > 1:
                launch_replica_grad_barrier(ncore())
        else:
            self.repref_epoch = 0
            self.repref_desc_count = 0
            self.repref_etc = self.desc_ids = self.dispatch_fc2_metadata["recv_per_expert"]
            self.repref_gate_ready = self.repref_down_ready = self.signal_mem
            self.repref_gate_ready_u64 = self.repref_down_ready_u64 = (
                self.signal_mem[:2].view(torch.uint64))

    def _assemble_launch_arguments(self):
        saved = self.saved
        dispatch_fc2_metadata = self.dispatch_fc2_metadata
        combine_metadata = self.combine_metadata
        self.launch_options = {
            "limit_auto_multi_buffer_of_local_buffer": "no-l0c",
            "disable_auto_inject_block_sync": True,
        }
        self.w1_home = combine_metadata["weight"].transpose(1, 2)
        self.w1_rep = self.replica_w4.transpose(1, 2)
        self.num_tn_fc1r = (2 * self.ffn + self.cbn - 1) // self.cbn
        self.mega_args = (
            dispatch_fc2_metadata["gco"], self.peer_mem, self.signal_mem,
            dispatch_fc2_metadata["send_bucket_starts"],
            dispatch_fc2_metadata["send_counts_re"],
            dispatch_fc2_metadata["send_bucket_dst_starts"],
            self.H,
            dispatch_fc2_metadata["gco"].stride(0),
            dispatch_fc2_metadata["gco"].stride(1),
            dispatch_fc2_metadata["bwd_expert_sort"], saved["topk"],
            dispatch_fc2_metadata["fc2"], self.grad_swiglu,
            dispatch_fc2_metadata["recv_per_expert"],
            dispatch_fc2_metadata["recv_expert_offs"],
            dispatch_fc2_metadata["recv_counts_re"],
            self.N1, self.K1,
            dispatch_fc2_metadata["fc2"].stride(0),
            dispatch_fc2_metadata["fc2"].stride(1),
            dispatch_fc2_metadata["fc2"].stride(2),
            self.signal_epoch,
            self.fc1_output,
            saved["recv_weights_sorted"],
            self.grad_fc1_output,
            self.grad_gate,
            self.ffn, self.M, self.beta, self.lbeta, self.clamp_lim,
            self.orig_in3, self.orig_in3.stride(0), self.orig_in3.stride(1),
            self.grad_fc2, self.grad_fc2.stride(0), self.grad_fc2.stride(1),
            self.grad_fc2.stride(2),
            combine_metadata["split_size_cum_per_expert"],
            combine_metadata["expert_counts"],
            self.H, self.ffn, self.num_tn3, self.num_tk3, self.w3_total,
            combine_metadata["weight"], combine_metadata["we"],
            combine_metadata["wk"], combine_metadata["wn"],
            self.hidden_buf,
            self.tiles["tile_expert"], self.tiles["tile_row0"], self.tiles["tile_rows"],
            self.H, 2 * self.ffn, self.num_tn4, self.tiles["num_tiles_m"],
            self.grad_fc1_output.stride(0), self.grad_fc1_output.stride(1),
            combine_metadata["write_rank_by_src"], combine_metadata["write_off_by_src"],
            self.M,
            combine_metadata["inv_sort"], self.grad_hidden, self.grad_routing,
            combine_metadata["B"], combine_metadata["topk"],
            self.orig_in5, self.in5_sm, self.in5_sk,
            self.grad_fc1, self.grad_fc1.stride(0), self.grad_fc1.stride(1),
            self.grad_fc1.stride(2),
            2 * self.ffn, self.H, self.num_tn5, self.num_tk5,
            self.w5_split, self.w5_total,
        )
        self.mega_kwargs = dict(
            x_signal_ptr=self.x_signal_mem,
            x_signal_u64_ptr=self.x_signal_mem.view(torch.uint64),
            x_signal_epoch=self.x_signal_epoch,
            x_seen_ptr=self.x_seen,
            x_seen_stride=self.x_seen_stride,
            X_READY_PIPELINE=False,
            dispatch_packed_ptr=self.dispatch_packed,
            dispatch_signal_u64_ptr=self.dispatch_signal_u64,
            DISPATCH_UDMA=self.dispatch_udma,
            replica_grad_fc1_ptr=self.replica_grad_fc1,
            replica_grad_fc2_ptr=self.replica_grad_fc2,
            SPLIT_WGRAD=self.split_wgrad,
            fc1_scale_ptr=self.fc1_scale,
            replica_fc2_ptr=self.replica_fc2,
            stride_rwe1=self.replica_fc2.stride(0),
            stride_rwk1=self.replica_fc2.stride(1),
            stride_rwn1=self.replica_fc2.stride(2),
            replica_w4_ptr=self.replica_w4,
            stride_rwe4=combine_metadata["rwe"],
            stride_rwk4=combine_metadata["rwk"],
            stride_rwn4=combine_metadata["rwn"],
            tile_home_bound4=self.tile_home_bound4,
            home_base4=self.home_base4,
            **self.grad_reduce_kwargs,
            D_BM=self.dbm,
            D_BN=self.dbn,
            D_BK=self.dbk,
            PUSH_BLOCK_M=64,
            DISPATCH_COPY_ELEMENTS=self.dispatch_copy_elements,
            WORLD_SIZE=self.W,
            PHYSICAL_EXPERTS=self.physical_experts_per_rank,
            MAX_BWD_TILES=self.sig_tiles_bound,
            LOCAL_RANK=self.rank,
            BLOCK_H_PUSH=256,
            BLOCK_SIZE=triton.next_power_of_2(self.ffn),
            ACTIVATION=self.act,
            HAS_LINEAR_BETA=self.has_lb,
            FC1_FP8=self.fc1_fp8,
            FC1_GROUP_N=self.fc1_group_n,
            W_BM=self.wbm,
            W_BN=self.wbn,
            W_BK=self.wbk,
            W_NS=self.wns,
            C_BM=self.cbm,
            C_BN=self.cbn,
            C_BK=self.cbk,
            C_NS=max(self.cns, 1),
            BLOCK_N_PUSH=_push_block(),
            GATE_PAD_C=GATE_PAD,
            P1_ON=True,
            P23_ON=True,
            P4_ON=True,
            P5_ON=True,
            combine_buf_ptr=self.combine_buf,
            HOME_EXPERTS=self.home_e,
            ACTIVE_E=self.active_e,
            repref_etc_ptr=self.repref_etc,
            repref_desc_ids_ptr=self.desc_ids,
            repref_desc_count=(
                0 if self.early_reprefetch_epoch is not None
                else self.repref_desc_count
            ),
            repref_gate_ready_ptr=self.repref_gate_ready,
            repref_down_ready_ptr=self.repref_down_ready,
            repref_epoch=self.repref_epoch,
            REPREFETCH=self.reprefetch,
            REPREFETCH_FUSED=self.reprefetch_fused,
            wait_dbg_ptr=self.signal_mem,
            WAIT_DEBUG=0,
            DEFERRED_WAIT=0,
            DEFER_SPINS=0,
            rref_rb_ptr=self.rref_rb,
            rref_gu_src_ptr=self.rref_gu_src,
            rref_dn_src_ptr=self.rref_dn_src,
            repref_gate_ready_u64_ptr=self.repref_gate_ready_u64,
            repref_down_ready_u64_ptr=self.repref_down_ready_u64,
            RREF_GU_ELEMS=self.gu_elems,
            RREF_GU_CHUNK=self.gu_chunk,
            RREF_GU_NCHUNK=self.gu_nchunk,
            RREF_DN_ELEMS=self.dn_elems,
            RREF_DN_CHUNK=self.dn_chunk,
            RREF_DN_NCHUNK=self.dn_nchunk,
        )

    def _launch_kernel(self):
        if self.saved_recompute:
            if self.backward_schedule.external_panels:
                _kernel_replica_repush_udma[(ncore(), 1, 1)](
                    self.rref_gu_src, self.rref_dn_src,
                    self.replica_w4, self.replica_fc2,
                    self.repref_gate_ready.view(torch.uint64),
                    self.repref_down_ready.view(torch.uint64),
                    self.repref_etc,
                    self.early_reprefetch_epoch
                    if self.early_reprefetch_epoch is not None else 0,
                    LOCAL_RANK=self.rank, WORLD_SIZE=self.W, EPR=self.home_e,
                    GU_ELEMS=self.gu_elems, GU_CHUNK=self.gu_chunk,
                    DN_ELEMS=self.dn_elems, DN_CHUNK=self.dn_chunk,
                    WAIT_COMPLETION=True,
                    PANEL_MASK=0,
                    DOWN_FIRST_ALL_SLOTS=True, submit=1)
                _kernel_replica_weight_prefetch_barrier[(ncore(), 1, 1)]()
            _fused_backward.kernel_moe_backward_mega_recompute[(ncore(), 1, 1)](
                *self.mega_args, **self.mega_kwargs,
                redis_src_ptr=self.redis_src,
                stride_rm=self.redis_src.stride(0),
                send_src_idx_ptr=self.send_src_idx,
                redis_buf_ptr=self.orig_in5,
                SAVED_RECOMPUTE=True,
                REDIS_BM=64,
                REDIS_BN=1024,
                w1_home_ptr=self.w1_home,
                w1_he=self.w1_home.stride(0),
                w1_hk=self.w1_home.stride(1),
                w1_hn=self.w1_home.stride(2),
                w1_rep_ptr=self.w1_rep,
                w1_re=self.w1_rep.stride(0),
                w1_rk=self.w1_rep.stride(1),
                w1_rn=self.w1_rep.stride(2),
                num_tn_fc1r=self.num_tn_fc1r,
                FC1_RECOMPUTE=self.fc1_recompute,
                redispatch_packed_ptr=self.redispatch_packed,
                REDISPATCH_UDMA=self.redispatch_udma,
                DISPATCH_M_SPLIT=self.dispatch_m_split,
                DISPATCH_ROTATE_PARTS=self.dispatch_rotate_parts,
                RETURN_UDMA=self.return_udma,
                recv_seg_starts_ptr=self.combine_metadata.get(
                    "recv_seg_starts", self.dispatch_fc2_metadata["recv_counts_re"]),
                return_dst_starts_ptr=self.combine_metadata.get(
                    "return_dst_starts", self.combine_metadata["write_off_by_src"]),
                COMPACT_METADATA=self.compact_metadata,
                BUILD_TILE_METADATA=self.tiles.get("build_in_kernel", False),
                DISPATCH_TILE_SPLIT=self.dispatch_tile_split,
                EARLY_DOWN_PULL=self.early_down_pull,
                GRAD_WAVE_PULL=self.grad_wave_pull,
                REDUCE_DUALVEC=True,
                num_warps=8,
                **self.launch_options)
        else:
            _fused_backward.kernel_moe_backward_mega[(ncore(), 1, 1)](
                *self.mega_args, **self.mega_kwargs,
                num_warps=8, **self.launch_options)
        del self.mega_args, self.mega_kwargs, self.dispatch_packed, self.redispatch_packed

    def _collect_gradients(self):
        total_recv = self.dispatch_fc2_metadata["total_recv"]
        grad_fc2_out_sorted = self.peer_mem.view(-1)[:total_recv * self.H].view(
            total_recv, self.H).contiguous()
        if self.use_moonep:
            if self.grad_reduce:
                zero_consumed_replica_slots(self.grad_transport.buffers, self.consumed)
                if self.W > 1:
                    launch_replica_grad_barrier(self.grad_transport.num_barrier_programs)
                grad_fc1_reduced = self.acc_gate_up.to(self.dy.dtype)
                del self.acc_gate_up
                grad_fc2_reduced = self.acc_down.to(self.dy.dtype)
                grad_fc1_1, grad_fc1_2 = torch.chunk(grad_fc1_reduced, 2, dim=1)
                return dict(
                    grad_gate_up_packed=grad_fc1_reduced.transpose(1, 2),
                    grad_hidden=self.grad_hidden,
                    grad_routing_weights=self.grad_routing.view(
                        self.combine_metadata["B"], self.combine_metadata["topk"]),
                    grad_fc1_1=grad_fc1_1,
                    grad_fc1_2=grad_fc1_2,
                    grad_fc2=grad_fc2_reduced,
                    **(dict(
                        grad_swiglu=self.grad_swiglu,
                        grad_fc1_output=self.grad_fc1_output,
                        grad_gate=self.grad_gate,
                        grad_fc2_out_sorted=grad_fc2_out_sorted,
                        grad_fc1=self.grad_fc1,
                        _replica_grad_gate_up=self.grad_fc1[self.home_e:],
                        _replica_grad_down=self.grad_fc2[self.home_e:],
                        _home_grad_fc1=self.grad_fc1[:self.home_e],
                        _home_grad_fc2=self.grad_fc2[:self.home_e],
                    ) if self.return_intermediates else {}),
                )
            grad_fc1_1, grad_fc1_2 = torch.chunk(self.grad_fc1[:self.home_e], 2, dim=1)
            return dict(
                grad_hidden=self.grad_hidden,
                grad_routing_weights=self.grad_routing.view(
                    self.combine_metadata["B"], self.combine_metadata["topk"]),
                grad_fc1_1=grad_fc1_1,
                grad_fc1_2=grad_fc1_2,
                grad_fc2=self.grad_fc2[:self.home_e],
                **(dict(
                    grad_swiglu=self.grad_swiglu,
                    grad_fc1_output=self.grad_fc1_output,
                    grad_gate=self.grad_gate,
                    grad_fc2_out_sorted=grad_fc2_out_sorted,
                    grad_fc1=self.grad_fc1,
                    _replica_grad_gate_up=self.grad_fc1[self.home_e:],
                    _replica_grad_down=self.grad_fc2[self.home_e:],
                ) if self.return_intermediates else {}),
            )
        grad_fc1_1, grad_fc1_2 = torch.chunk(self.grad_fc1, 2, dim=1)
        return dict(
            grad_hidden=self.grad_hidden,
            grad_routing_weights=self.grad_routing.view(
                self.combine_metadata["B"], self.combine_metadata["topk"]),
            grad_fc1_1=grad_fc1_1,
            grad_fc1_2=grad_fc1_2,
            grad_fc2=self.grad_fc2,
            **(dict(
                grad_swiglu=self.grad_swiglu,
                grad_fc1_output=self.grad_fc1_output,
                grad_gate=self.grad_gate,
                grad_fc2_out_sorted=grad_fc2_out_sorted,
                grad_fc1=self.grad_fc1,
            ) if self.return_intermediates else {}),
        )


def moe_backward_triton(saved, dy, peer_mem, grad_transport=None,
                        hidden_states=None, *, return_intermediates=True):
    """Run fused backward on a single-kernel saved contract."""
    recv_hidden_sorted = saved.get("recv_hidden_sorted")
    if recv_hidden_sorted is None:
        single_kernel_recompute = (
            "recv_counts_by_source_expert" in saved
            and ("fc1_output" in saved or fc1_recompute_default())
            and "recv_weights_sorted" in saved
            and os.environ.get("MOE_SAVED_RECOMPUTE", "1") == "1"
        )
        if not single_kernel_recompute:
            raise ValueError(
                "saved is missing recv_hidden_sorted; the fused backward requires "
                "the single-kernel saved contract with FC1 save or recompute"
            )
    if (recv_hidden_sorted is not None
            and recv_hidden_sorted.data_ptr() == peer_mem.data_ptr()):
        raise ValueError(
            "saved['recv_hidden_sorted'] aliases peer_mem; the receive buffer "
            "is single-in-flight and was overwritten after dispatch"
        )
    if grad_transport is not None and not saved.get("use_moonep"):
        raise ValueError("grad_transport requires a MoonEP saved_phys")
    workspace = saved.get("_backward_workspace")
    if workspace is not None:
        workspace.bind(saved)
    dy = dy.to(saved["fc1_1"].dtype)
    grads = _MegaBackwardLaunch(
        saved, dy, peer_mem, grad_transport, hidden_states,
        return_intermediates,
    ).run()
    if workspace is not None:
        workspace.retain(saved)
    return grads
