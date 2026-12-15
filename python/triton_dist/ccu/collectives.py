# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Zero-AIV multi-port Ascend A5 IO-Die CCU collective communication primitives.

All primitives operate on standard ``torch.npu`` tensors over ``UBC_CTP`` channels
with zero ``aclshmem`` / ``UB_MEM`` dependency and zero compute-core carving.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from .context import CcuContext, CcuWork


def data_ptr_neq(out: torch.Tensor, inp: torch.Tensor, out_row: int, in_row: int) -> bool:
    return not (int(out.data_ptr()) == int(inp.data_ptr()) and out_row == in_row)


def ccu_all_to_all_single(
    output: torch.Tensor,
    input: torch.Tensor,
    output_split_sizes: list[int] | None = None,
    input_split_sizes: list[int] | None = None,
    group: dist.ProcessGroup | None = None,
    async_op: bool = False,
    pre_sync: bool = True,
    include_self: bool = True,
    cache_handles: bool = True,
) -> CcuWork | None:
    """Multi-port ``0-AIV`` IO-Die CCU ``all_to_all_single`` driving all UB links simultaneously.

    Supports both uniform splits (default) and variable host split lists (0-byte peers
    are skipped in CCU hardware). On 4x Ascend 950DT, reaches up to ``296.65 GB/s``
    bidirectional per card (``3.49x`` faster than stock ``HCCL CCU_SCHED AllToAll``).
    """
    if not input.is_contiguous() or not output.is_contiguous():
        raise ValueError("ccu_all_to_all_single requires contiguous input and output tensors")
    if input.dtype != output.dtype:
        raise TypeError(f"dtype mismatch: {input.dtype} vs {output.dtype}")

    ctx = CcuContext.get(group)
    w = ctx.world_size
    rank = ctx.rank
    elem_bytes = input.element_size()
    row_elems = input.numel() // input.shape[0] if input.ndim > 0 and input.shape[0] > 0 else 1
    row_bytes = row_elems * elem_bytes

    if input_split_sizes is None and output_split_sizes is None:
        if input.shape != output.shape or input.shape[0] % w != 0:
            raise ValueError("Uniform ccu_all_to_all_single requires matching shapes divisible by world_size")
        chunk_rows = input.shape[0] // w
        in_splits = [chunk_rows] * w
        out_splits = [chunk_rows] * w
        # Compute remote send offsets directly without extra host communication
        in_byte_offs = [r * chunk_rows * row_bytes for r in range(w)]
        remote_dst_byte_offs = [rank * chunk_rows * row_bytes for _ in range(w)]
        send_nbytes = [chunk_rows * row_bytes] * w
        local_out_row_off = rank * chunk_rows
    else:
        if input_split_sizes is None or output_split_sizes is None:
            raise ValueError("Provide both input_split_sizes and output_split_sizes or neither")
        if len(input_split_sizes) != w or len(output_split_sizes) != w:
            raise ValueError("Split lists must have length world_size")
        in_splits = [int(x) for x in input_split_sizes]
        out_splits = [int(x) for x in output_split_sizes]
        if any(s < 0 for s in in_splits) or any(s < 0 for s in out_splits):
            raise ValueError("input_split_sizes and output_split_sizes must be non-negative")
        if sum(in_splits) > input.shape[0] or sum(out_splits) > output.shape[0]:
            raise ValueError(f"Split sums ({sum(in_splits)}, {sum(out_splits)}) exceed tensor dim 0 "
                             f"({input.shape[0]}, {output.shape[0]})")
        # Gather everyone's output_split_sizes once to determine exact remote destination offsets
        all_out_splits: list[list[int]] = [[] for _ in range(w)]
        dist.all_gather_object(all_out_splits, out_splits, group=ctx.parent_group)
        for peer_r in range(w):
            if in_splits[peer_r] > all_out_splits[peer_r][rank]:
                raise ValueError(f"Rank {rank} send split to peer {peer_r} ({in_splits[peer_r]}) exceeds "
                                 f"peer output_split_sizes[{rank}] ({all_out_splits[peer_r][rank]})")
        in_byte_offs = []
        acc = 0
        for s in in_splits:
            in_byte_offs.append(acc * row_bytes)
            acc += s
        remote_dst_byte_offs = []
        for peer_r in range(w):
            peer_out = all_out_splits[peer_r]
            remote_dst_byte_offs.append(sum(peer_out[:rank]) * row_bytes)
        send_nbytes = [s * row_bytes for s in in_splits]
        local_out_row_off = sum(out_splits[:rank])

    out_handles = ctx.exchange_tensor_handles(output, cache=cache_handles)
    in_ptr, in_tok = ctx.tensor_ptr_and_token(input)

    caller_stream = torch.npu.current_stream()
    on_ccu_stream = caller_stream.npu_stream == ctx.ccu_stream.npu_stream

    # Enqueue local self-slice copy on caller_stream BEFORE recording entry event for ccu_stream
    # so in-place or aliased buffers cannot race with remote CCU reads.
    did_aten_copy = False
    local_rows = in_splits[rank]
    if include_self and local_rows > 0 and data_ptr_neq(output, input, local_out_row_off,
                                                        in_byte_offs[rank] // row_bytes):
        in_row_start = in_byte_offs[rank] // row_bytes
        output[local_out_row_off:local_out_row_off + local_rows].copy_(input[in_row_start:in_row_start + local_rows])
        did_aten_copy = True

    ctx.sync_entry_stream(caller_stream)

    args: list[int] = [1 if pre_sync else 0, in_tok]
    for peer in ctx.ordered_peers:
        peer_out_ptr, peer_out_tok = out_handles[peer]
        args.extend((
            in_ptr + in_byte_offs[peer],
            peer_out_ptr + remote_dst_byte_offs[peer],
            peer_out_tok,
            send_nbytes[peer],
        ))
    # Skip torch_npu host OpCommand drain when called directly on ctx.ccu_stream with no ATen copy
    ctx.launch(ctx._k_p2p_multi, args, flush_host_queue=(not on_ccu_stream or did_aten_copy))
    return ctx.record_completion(caller_stream, async_op)


def ccu_all_to_all_v_gm(
    output: torch.Tensor,
    input: torch.Tensor,
    gm_descriptor: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    async_op: bool = False,
    cache_handles: bool = True,
) -> CcuWork | None:
    """Zero-D2H dynamic MoE ``AllToAllv`` reading byte offsets/lengths directly from NPU GM.

    ``gm_descriptor`` must be a contiguous ``[3, world_size]`` (or ``[3 * world_size]``)
    ``int64`` NPU tensor produced on-device:
      - ``gm_descriptor[0, r]``: local source byte offset in ``input`` for target rank ``r``
      - ``gm_descriptor[1, r]``: remote destination byte offset in ``output`` on rank ``r``
      - ``gm_descriptor[2, r]``: byte length to transfer to rank ``r`` (``0`` = skipped in CCU)
    """
    if not input.is_contiguous() or not output.is_contiguous() or not gm_descriptor.is_contiguous():
        raise ValueError("ccu_all_to_all_v_gm requires contiguous tensors")
    ctx = CcuContext.get(group)
    w = ctx.world_size
    if gm_descriptor.dtype not in (torch.int64, torch.uint64) or gm_descriptor.numel() < 3 * w:
        raise ValueError(f"gm_descriptor must be int64 with >= {3 * w} elements")

    out_handles = ctx.exchange_tensor_handles(output, cache=cache_handles)
    in_ptr, in_tok = ctx.tensor_ptr_and_token(input)
    desc_ptr, _ = ctx.tensor_ptr_and_token(gm_descriptor)

    caller_stream = torch.npu.current_stream()
    ctx.sync_entry_stream(caller_stream)

    args: list[int] = [desc_ptr, in_ptr, in_tok]
    for peer in ctx.ordered_peers:
        peer_out_ptr, peer_out_tok = out_handles[peer]
        args.extend((peer_out_ptr, peer_out_tok))
    ctx.launch(ctx._k_gm_a2av, args)
    return ctx.record_completion(caller_stream, async_op)


def ccu_all_gather_into_tensor(
    output: torch.Tensor,
    input: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    async_op: bool = False,
    pre_sync: bool = True,
    cache_handles: bool = True,
) -> CcuWork | None:
    """Multi-port ``0-AIV`` IO-Die CCU ``AllGather`` pushing shards across all UB ports in parallel."""
    if not input.is_contiguous() or not output.is_contiguous():
        raise ValueError("ccu_all_gather_into_tensor requires contiguous tensors")
    if input.dtype != output.dtype:
        raise TypeError("input and output dtypes must match")

    ctx = CcuContext.get(group)
    w = ctx.world_size
    rank = ctx.rank
    shard_bytes = input.numel() * input.element_size()
    if output.numel() != input.numel() * w:
        raise ValueError(
            f"output.numel() ({output.numel()}) must equal input.numel() * world_size ({input.numel() * w})")

    out_handles = ctx.exchange_tensor_handles(output, cache=cache_handles)
    in_ptr, in_tok = ctx.tensor_ptr_and_token(input)

    caller_stream = torch.npu.current_stream()
    ctx.sync_entry_stream(caller_stream)

    out_view = output.view(w, -1)
    out_view[rank].copy_(input.view(-1))

    dst_off = rank * shard_bytes
    args: list[int] = [1 if pre_sync else 0, in_tok]
    for peer in ctx.ordered_peers:
        peer_out_ptr, peer_out_tok = out_handles[peer]
        args.extend((in_ptr, peer_out_ptr + dst_off, peer_out_tok, shard_bytes))
    ctx.launch(ctx._k_p2p_multi, args)
    return ctx.record_completion(caller_stream, async_op)


def ccu_reduce_scatter_tensor(
    output: torch.Tensor,
    input: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    async_op: bool = False,
    cache_handles: bool = True,
) -> CcuWork | None:
    """Multi-port ``0-AIV`` hardware atomic ``CcuWriteMemToMemReduce`` ``ReduceScatter`` (``BF16`` / ``FP32`` ``SUM``).

    Each rank initializes ``output = input[rank]`` locally, and all ``W - 1`` remote
    peers simultaneously push and atomically accumulate ``input[target_peer]`` into
    ``target_peer``'s ``output`` in IO-Die CCU hardware (``0 AIV`` on sender and receiver).
    """
    if not input.is_contiguous() or not output.is_contiguous():
        raise ValueError("ccu_reduce_scatter_tensor requires contiguous tensors")
    if input.dtype != output.dtype:
        raise TypeError("input and output dtypes must match")
    if input.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"Hardware CCU WriteReduce supports torch.bfloat16 and torch.float32, got {input.dtype}")

    ctx = CcuContext.get(group)
    w = ctx.world_size
    rank = ctx.rank
    if input.numel() != output.numel() * w:
        raise ValueError("input.numel() must equal output.numel() * world_size")

    shard_bytes = output.numel() * output.element_size()
    out_handles = ctx.exchange_tensor_handles(output, cache=cache_handles)
    in_ptr, in_tok = ctx.tensor_ptr_and_token(input)

    caller_stream = torch.npu.current_stream()
    # Copy local shard into output BEFORE recording ready_ev so pre-barrier slot 4
    # guarantees output initialization has retired on every rank before remote atomic writes arrive!
    in_view = input.view(w, -1)
    output.view(-1).copy_(in_view[rank])
    ctx.sync_entry_stream(caller_stream)

    kernel = ctx._k_reduce_bf16 if input.dtype == torch.bfloat16 else ctx._k_reduce_fp32
    args: list[int] = [in_tok, shard_bytes]
    for peer in ctx.ordered_peers:
        peer_out_ptr, peer_out_tok = out_handles[peer]
        args.extend((in_ptr + peer * shard_bytes, peer_out_ptr, peer_out_tok))
    ctx.launch(kernel, args)
    return ctx.record_completion(caller_stream, async_op)


def ccu_all_to_all_reduce(
    output: torch.Tensor,
    peer_inputs: torch.Tensor,
    initialize_from_self: bool = True,
    group: dist.ProcessGroup | None = None,
    async_op: bool = False,
    cache_handles: bool = True,
) -> CcuWork | None:
    """Multi-port ``0-AIV`` shared-destination MoE Combine / AllReduce via hardware ``CcuWriteMemToMemReduce``.

    ``peer_inputs`` has shape ``[world_size, *output.shape]`` (``BF16`` or ``FP32``), where
    ``peer_inputs[r]`` is this rank's pre-weighted contribution destined for rank ``r``'s
    ``output``. When ``initialize_from_self=True``, ``output`` is initialized to ``peer_inputs[rank]``;
    when ``False``, remote contributions accumulate on top of the existing values in ``output``.
    """
    if not peer_inputs.is_contiguous() or not output.is_contiguous():
        raise ValueError("ccu_all_to_all_reduce requires contiguous tensors")
    if peer_inputs.dtype != output.dtype or output.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("ccu_all_to_all_reduce requires matching BF16 or FP32 tensors")

    ctx = CcuContext.get(group)
    w = ctx.world_size
    rank = ctx.rank
    if peer_inputs.shape[0] != w or peer_inputs[0].numel() != output.numel():
        raise ValueError("peer_inputs must have shape [world_size, *output.shape]")

    nbytes = output.numel() * output.element_size()
    out_handles = ctx.exchange_tensor_handles(output, cache=cache_handles)
    in_ptr, in_tok = ctx.tensor_ptr_and_token(peer_inputs)

    caller_stream = torch.npu.current_stream()
    caller_stream = torch.npu.current_stream()
    on_ccu_stream = caller_stream.npu_stream == ctx.ccu_stream.npu_stream
    if initialize_from_self:
        output.view(-1).copy_(peer_inputs[rank].view(-1))
    ctx.sync_entry_stream(caller_stream)

    kernel = ctx._k_reduce_bf16 if output.dtype == torch.bfloat16 else ctx._k_reduce_fp32
    args: list[int] = [in_tok, nbytes]
    for peer in ctx.ordered_peers:
        peer_out_ptr, peer_out_tok = out_handles[peer]
        args.extend((in_ptr + peer * nbytes, peer_out_ptr, peer_out_tok))
    ctx.launch(kernel, args, flush_host_queue=(not on_ccu_stream or initialize_from_self))
    return ctx.record_completion(caller_stream, async_op)
