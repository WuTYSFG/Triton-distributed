# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Autograd integration for the fused Ascend Mega-MoE operator."""


import torch


def moe_backward_triton(*args, **kwargs):
    """Load the device backward only when an autograd backward is executed."""
    from .backward import moe_backward_triton as launch

    return launch(*args, **kwargs)


class MegaMoEFunction(torch.autograd.Function):
    """Run fused forward and backward with an explicit per-call snapshot."""

    @staticmethod
    def forward(ctx, op, hidden_states, routing_weights, selected_experts,
                gate_up_weight, down_weight, peer_mem, state):
        """Run fused forward and retain the state required by backward."""
        if peer_mem is None:
            raise ValueError(
                "peer_mem must be passed explicitly: the backward symmetric "
                "buffer must be the session's first ACLSHMEM allocation and "
                "cannot default to op.context.peer_mem"
            )
        with torch.no_grad():
            output, saved = op.forward(
                hidden_states,
                selected_experts,
                gate_up_weight,
                down_weight,
                routing_weights,
                return_saved=True,
                defer_enrich=True,
            )
        ctx.op = op
        ctx.peer_mem = peer_mem
        ctx._autograd_saved_tensors = True
        values = (saved, hidden_states, (gate_up_weight, down_weight))
        if ctx._autograd_saved_tensors:
            from ._saved_tensor_tree import pack_saved_tensors

            values, tensors = pack_saved_tensors(values)
            ctx.save_for_backward(*tensors)
        ctx.saved, ctx.hidden_states, ctx.fwd_weight_inputs = values
        return output

    @staticmethod
    def backward(ctx, dy):
        """Compute input and expert-weight gradients with fused backward."""
        op = ctx.op
        saved = ctx.saved
        if saved.get("_owner_token") != id(op._routing_owner_token):
            raise RuntimeError(
                "the saved dict belongs to another operator instance; run "
                "the forward and backward on the same operator"
            )
        if (
            saved.get("_routing_generation") != op._routing_generation
            and not saved.get("_single_kernel_snapshot")
        ):
            raise RuntimeError(
                "the saved dict belongs to a routing plan this operator "
                "has already superseded; run backward before the next "
                "forward on the operator"
            )
        hidden_states = ctx.hidden_states
        fwd_weight_inputs = ctx.fwd_weight_inputs
        if ctx._autograd_saved_tensors:
            from ._saved_tensor_tree import unpack_saved_tensors

            saved, hidden_states, fwd_weight_inputs = unpack_saved_tensors(
                (saved, hidden_states, fwd_weight_inputs), ctx.saved_tensors)
        if "recv_counts_by_source_expert" in saved:
            from ._enrich_backward_saved import enrich_backward_saved

            gate_up, down = fwd_weight_inputs
            saved = enrich_backward_saved(
                op, saved,
                hidden_states=hidden_states,
                gate_up_weight=gate_up,
                down_weight=down,
                for_mega=True,
            )
        workspace = saved.get("_backward_workspace")
        if workspace is None:
            workspace = getattr(op, "_backward_workspace", None)
        if workspace is not None:
            saved["_backward_workspace"] = workspace
        grad_transport = None
        if saved.get("use_moonep"):
            grad_transport = op.lend_replica_weight_tables_for_grad(
                experts_to_copy_cpu=saved.get("experts_to_copy_cpu"),
                experts_to_copy_device=saved.get("experts_to_copy"),
            )
        grads = op.backward(
            saved, dy, ctx.peer_mem,
            grad_transport=grad_transport,
            hidden_states=hidden_states,
            return_intermediates=False,
        )
        grad_gate_up = grads.get("grad_gate_up_packed")
        if grad_gate_up is None:
            grad_gate_up = torch.cat(
                (grads["grad_fc1_1"], grads["grad_fc1_2"]), dim=1
            ).transpose(1, 2)
        ctx.saved = None
        ctx.hidden_states = None
        ctx.fwd_weight_inputs = None
        ctx.op = None
        ctx.peer_mem = None
        return (
            None,
            grads["grad_hidden"],
            grads["grad_routing_weights"],
            None,
            grad_gate_up,
            grads["grad_fc2"],
            None,
            None,
        )
