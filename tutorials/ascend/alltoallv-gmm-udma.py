# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Fused AllToAllV-GMM using Ascend950 UDMA communication.

TRITON_M/K/N select one example (defaults: 4096/4096/4096). One mixed kernel handles
remote dispatch, local copy, ready waits and grouped GEMM. The caller initializes
the unused output tail once for each fixed route.
The caller resets signals between globally completed invocations. GEMM uses
expert-local gemm_swizzle2d scheduling with a default offset of 7.
The kernel splits into a Vector scope (dispatch) and a Cube scope (GEMM on every program).
Batch verification and event timing live in python/triton_dist/test/ascend/alltoallv-gmm-udma.py.
"""

from __future__ import annotations

import argparse
import math
import os
import warnings
from dataclasses import dataclass
from types import SimpleNamespace

from utils import ACLSHMEM_MAX_LOCAL_SIZE, SHMEM_PAGE_SIZE, init_aclshmem

warnings.filterwarnings("ignore")

import torch
import torch.distributed as dist
import torch_npu
import triton
import triton.language as tl
from triton.runtime import driver
import triton.language.extra.cann.extension as al
import triton_dist
import triton_dist.language as dl
from triton_dist.language.extra.ascend import libaclshmem_device

import shmem as ash


# Readiness signals live in symmetric memory. A slot is one uint64, and
# SIGNAL_STRIDE keeps neighbouring source ranks on different 64-byte cache
# lines so their signals do not false-share.
SIGNAL_DTYPE = torch.uint64
SIGNAL_STRIDE = 8
SIGNAL_ZERO_BLOCK = 128

# Read a positive integer knob from the environment.
def _env_positive(name: str, default: int) -> int:
    """Read a positive integer from the environment."""
    raw = os.environ.get(name)
    value = default if raw is None else int(raw)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


# How many experts are shipped before the sender drains UDMA and publishes
# readiness. Bigger groups mean fewer drains, but the receiver's first GEMM
# tile cannot start until the whole group has landed.
PUBLISH_GROUP = _env_positive("TRITON_GMM_PUBLISH_GROUP", 32)

# Target number of publish rounds per destination. The actual group width is
# derived from the expert count, so every destination is shipped in about this
# many rounds no matter how many experts it owns.
PUBLISH_ROUNDS = _env_positive("TRITON_GMM_PUBLISH_ROUNDS", 5)

# Width of the first publish group. Shipping a small group first lets the
# earliest GEMM tiles start sooner; the remaining experts follow in larger
# groups.
FIRST_GROUP = min(_env_positive("TRITON_GMM_FIRST_GROUP", 256), PUBLISH_GROUP)


# Host-side publish plan. The sender's drain boundaries and the receiver's
# wait groups must agree, so both sides derive them from this one function.
def publish_plan(experts_per_rank: int) -> tuple[int, int, int]:
    """Return (publish_group, first_group, num_groups) for one expert width.

    The sender's drain boundaries and the consumer's per-group wait derive the
    group from the same three numbers, so both sides must use this function.
    """
    group = min(PUBLISH_GROUP, max(1, -(-experts_per_rank // PUBLISH_ROUNDS)))
    first = min(FIRST_GROUP, group)
    return group, first, 1 + -(-(experts_per_rank - first) // group)


# Bytes of the symmetric heap: one activation buffer per rank plus optional
# extra space for the signal slots, rounded up to a page.
def symmetric_memory_size(
    world_size: int,
    m: int,
    k: int,
    buffer_count: int = 1,
    extra_bytes: int = 0,
) -> int:
    """Return aligned ACLSHMEM capacity for all symmetric allocations."""
    dtype_bytes = 2
    required_bytes = buffer_count * world_size * m * k * dtype_bytes + extra_bytes
    pool_bytes = (
        (required_bytes + SHMEM_PAGE_SIZE - 1) // SHMEM_PAGE_SIZE
    ) * SHMEM_PAGE_SIZE
    if pool_bytes > ACLSHMEM_MAX_LOCAL_SIZE:
        raise ValueError(
            f"symmetric heap of {pool_bytes / 2**30:.2f} GB exceeds the "
            "40 GB ACLSHMEM_MAX_LOCAL_SIZE cap; shrink the swept cases"
        )
    return pool_bytes


ROUTE_SEED = 20260828
ROUTE_MODES = ("random", "hot", "skewed", "static")


# One routing snapshot: activation rows already sorted by expert, plus the
# global (source rank, expert) token-count matrix.
@dataclass(frozen=True)
class RouteSample:
    """One expert-major activation tensor and its global count matrix."""

    activations: torch.Tensor
    token_counts: torch.Tensor


# Deterministic count matrix used by the "static" benchmark route.
def _static_token_counts(
    m: int, world_size: int, experts_per_rank: int, sparse: bool
) -> torch.Tensor:
    """Build the fixed static route for one snapshot."""
    total_experts = world_size * experts_per_rank
    if not sparse:
        counts = torch.full(
            (world_size, total_experts), m // total_experts, dtype=torch.int32
        )
        for source_rank in range(world_size):
            for index in range(m % total_experts):
                counts[source_rank, (source_rank + index) % total_experts] += 1
        return counts
    counts = torch.zeros((world_size, total_experts), dtype=torch.int32)
    for source_rank in range(world_size):
        first = (source_rank * experts_per_rank + 1) % total_experts
        second = (first + 1) % total_experts
        counts[source_rank, first] = m // 2
        counts[source_rank, second] = m - m // 2
    return counts


# Deterministic top-1 expert ids for the random / hot / skewed routes.
def _expert_ids(
    m: int, total_experts: int, rank: int, epoch: int, mode: str
) -> torch.Tensor:
    """Generate a fixed-seed top-1 route with controllable skew."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(ROUTE_SEED + rank * 1000003 + epoch * 10007)
    if mode == "random":
        return torch.randint(
            total_experts, (m,), generator=generator, dtype=torch.int64
        )
    if mode == "hot":
        return torch.zeros((m,), dtype=torch.int64)
    if mode == "skewed":
        ids = torch.randint(total_experts, (m,), generator=generator, dtype=torch.int64)
        ids[: (m * 3) // 4] = 0
        return ids
    raise ValueError(f"unsupported dynamic route mode: {mode}")


# Every rank needs the global count matrix, so gather the local rows over HCCL
# and keep the result on the CPU for metadata building.
def _exchange_counts(
    local_counts: torch.Tensor, world_size: int
) -> torch.Tensor:
    """Gather token counts through HCCL and return the CPU matrix in rank order."""
    local = local_counts.npu()
    rows = [torch.empty_like(local) for _ in range(world_size)]
    dist.all_gather(rows, local)
    return torch.stack(rows).cpu()


def parse_dtype():
    """Select the same floating dtype for inputs, weights and all data buffers."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--dtype', choices=('bf16', 'fp16'), default='fp16')
    args, _ = parser.parse_known_args()
    return torch.bfloat16 if args.dtype == 'bf16' else torch.float16


# Build one route: draw activations, sort them by expert, and publish the
# global token-count matrix.
def prepare_route(
    m: int,
    k: int,
    world_size: int,
    experts_per_rank: int,
    rank: int,
    epoch: int,
    mode: str,
    sparse: bool,
    dtype: torch.dtype = torch.float16,
) -> RouteSample:
    """Create one route epoch and return expert-major activations plus global counts."""
    if mode not in ROUTE_MODES:
        raise ValueError(
            f"TRITON_ROUTE_MODES must contain only: {', '.join(ROUTE_MODES)}"
        )
    total_experts = world_size * experts_per_rank
    generator = torch.Generator(device="cpu")
    generator.manual_seed(ROUTE_SEED + rank * 1000003 + epoch * 10007 + 1)
    activations = torch.randn((m, k), generator=generator, dtype=dtype)
    if mode == "static":
        token_counts = _static_token_counts(m, world_size, experts_per_rank, sparse)
    else:
        expert_ids = _expert_ids(m, total_experts, rank, epoch, mode)
        order = torch.argsort(expert_ids, stable=True)
        activations = activations[order]
        local_counts = torch.bincount(expert_ids, minlength=total_experts).to(
            torch.int32
        )
        token_counts = _exchange_counts(local_counts, world_size)
    if token_counts.shape != (world_size, total_experts) or torch.any(token_counts < 0):
        raise ValueError("invalid global token-count matrix")
    if not torch.equal(
        token_counts.sum(dim=1), torch.full((world_size,), m, dtype=torch.int32)
    ):
        raise ValueError("every source rank must route exactly M tokens")
    return RouteSample(activations=activations.npu(), token_counts=token_counts)


# Torch golden: all_to_all_single followed by npu_grouped_matmul, that is, the
# same math without fusion.
def _reference_output(
    activations: torch.Tensor,
    weights: torch.Tensor,
    token_counts: torch.Tensor,
    rank: int,
    world_size: int,
    experts_per_rank: int,
) -> torch.Tensor:
    """Build the torch golden output with all_to_all_single and a fused grouped GEMM."""
    counts = token_counts.to(torch.int64)
    local_expert_start = rank * experts_per_rank
    send_splits = counts[rank].reshape(world_size, experts_per_rank).sum(dim=1)
    receive_splits = counts[
        :, local_expert_start : local_expert_start + experts_per_rank
    ].sum(dim=1)
    received = torch.empty(
        (int(receive_splits.sum().item()), activations.shape[1]),
        dtype=activations.dtype,
        device=activations.device,
    )
    dist.all_to_all_single(
        received,
        activations,
        output_split_sizes=receive_splits.tolist(),
        input_split_sizes=send_splits.tolist(),
    )
    source_chunks = []
    source_offset = 0
    for source_rank in range(world_size):
        expert_offset = source_offset
        expert_chunks = []
        for local_expert in range(experts_per_rank):
            count = int(counts[source_rank, local_expert_start + local_expert].item())
            expert_chunks.append(received[expert_offset : expert_offset + count])
            expert_offset += count
        source_chunks.append(expert_chunks)
        source_offset += int(receive_splits[source_rank].item())
    x_list = []
    for local_expert in range(experts_per_rank):
        expert_input = torch.cat(
            [
                source_chunks[source_rank][local_expert]
                for source_rank in range(world_size)
            ],
            dim=0,
        )
        x_list.append(expert_input)
    out_list = torch_npu.npu_grouped_matmul(
        x=x_list,
        weight=[weights[local_expert] for local_expert in range(experts_per_rank)],
        group_type=0,
        split_item=2,
    )
    output = out_list[0]
    padded = torch.zeros(
        (world_size * activations.shape[0], weights.shape[-1]),
        dtype=output.dtype,
        device=output.device,
    )
    padded[: output.shape[0]] = output
    return padded


# Device kernel used to zero the readiness slots before the first round.
@triton.jit
def _zero_ready_signals_kernel(
    ready_signals,
    signal_elements: tl.constexpr,
    block: tl.constexpr,
):
    """Clear ACLSHMEM signal slots without invoking an unsupported ACLNN op."""
    offsets = tl.program_id(axis=0) * block + tl.arange(0, block)
    tl.store(ready_signals + offsets, 0, mask=offsets < signal_elements)


def _clear_ready_signals(ready_signals: torch.Tensor) -> None:
    """Clear the symmetric ready slots through a pure Vector Triton kernel."""
    signal_elements = ready_signals.numel()
    _zero_ready_signals_kernel[(triton.cdiv(signal_elements, SIGNAL_ZERO_BLOCK),)](
        ready_signals,
        signal_elements=signal_elements,
        block=SIGNAL_ZERO_BLOCK,
    )

# Maximum bytes per UDMA request; longer runs are split into several
# putmem_nbi calls.
UDMA_MAX_BYTES = 256 * 1024 * 1024

# Compile options of the fused kernel. The Cube and the Vector sub-cores run
# concurrently and hand data over through the readiness protocol only, so the
# compiler must not inject automatic Cube/Vector block syncs between them.
KERNEL_OPTIONS = dict(
    enable_dynamic_cv_pipeline=False,
    enable_mixed_cv=True,
    compile_mode="simd",
    disable_auto_inject_block_sync=True,
)


@triton.jit
def _alltoallv_copy_local(
    activations,
    grouped_input,
    source_rows,
    dst_rows,
    expert_rows,
    ready_signals,
    rank_id: tl.constexpr,
    world_size: tl.constexpr,
    experts_per_rank: tl.constexpr,
    publish_group: tl.constexpr,
    first_group: tl.constexpr,
    num_groups: tl.constexpr,
    k: tl.constexpr,
    signal_stride: tl.constexpr,
    copy_chunk: tl.constexpr,
):
    """AIV0: copy this rank's own rows into the GEMM layout, one publish group per program.

    Program g copies publish group g (strided by the program count) straight into
    the [expert][source] GEMM layout.  A rank cannot write to itself over UDMA,
    so this is the vector path.  Exactly one program owns a group, so the program
    that copied a group is also the only one that announces it.
    """
    program = tl.program_id(0)
    for group in range(program, num_groups, tl.num_programs(0)):
        first = tl.where(group == 0, 0, first_group + (group - 1) * publish_group)
        end = tl.where(group == 0, first_group, first + publish_group)
        end = tl.minimum(end, experts_per_rank)
        for offset in range(publish_group):
            local_expert = first + offset
            if local_expert < end:
                table = rank_id * experts_per_rank + local_expert
                rows = tl.load(expert_rows + table)
                if rows > 0:
                    total = rows * k
                    source_base = tl.load(source_rows + table) * k
                    direct_base = tl.load(dst_rows + table) * k
                    full = (total // copy_chunk) * copy_chunk
                    for begin in range(0, full, copy_chunk):
                        offsets = begin + tl.arange(0, copy_chunk)
                        values = tl.load(activations + source_base + offsets)
                        tl.store(grouped_input + direct_base + offsets, values)
                    if full < total:
                        offsets = full + tl.arange(0, copy_chunk)
                        copy_mask = offsets < total
                        values = tl.load(
                            activations + source_base + offsets,
                            mask=copy_mask, other=0.0,
                        )
                        tl.store(
                            grouped_input + direct_base + offsets,
                            values, mask=copy_mask,
                        )
        # The copied rows must be complete before the readiness signal is set.
        libaclshmem_device.quiet_lowlevel(
            transport=libaclshmem_device.ACLSHMEMTransport.MTE
        )
        # This group's own-source slot: setting it releases the receiver's tiles.
        dl.notify(
            ready_signals
            + ((rank_id * num_groups + group) * world_size + rank_id)
            * signal_stride,
            rank_id,
            1, sig_op="set", comm_scope="intra_node",
        )


@triton.jit
def _alltoallv_send_peer(
    activations,
    grouped_input,
    source_rows,
    dst_rows,
    expert_rows,
    ready_signals,
    rank_id: tl.constexpr,
    world_size: tl.constexpr,
    experts_per_rank: tl.constexpr,
    publish_group: tl.constexpr,
    first_group: tl.constexpr,
    num_groups: tl.constexpr,
    k: tl.constexpr,
    signal_stride: tl.constexpr,
    element_bytes: tl.constexpr,
    max_put_elements: tl.constexpr,
):
    """AIV1: one issuer per remote rank, shipping publish groups in order.

    Program p owns the p-th remote rank (this rank is skipped), which keeps
    exactly one issuer per (source, destination).  Each group's runs are put
    over UDMA, ONE quiet drains them, and only then is that group's readiness
    slot set, so the receiver never observes a half-landed group.
    """
    program = tl.program_id(0)
    destination_rank = program + (program >= rank_id)
    for group in range(num_groups):
        first = tl.where(group == 0, 0, first_group + (group - 1) * publish_group)
        end = tl.where(group == 0, first_group, first + publish_group)
        end = tl.minimum(end, experts_per_rank)
        for offset in range(publish_group):
            local_expert = first + offset
            if local_expert < end:
                table = destination_rank * experts_per_rank + local_expert
                rows = tl.load(expert_rows + table)
                if rows > 0:
                    total = rows * k
                    source_base = tl.load(source_rows + table) * k
                    direct_base = tl.load(dst_rows + table) * k
                    # Long runs are split into bounded UDMA requests.
                    # TODO: add multi-qp optimization
                    for begin in range(0, total, max_put_elements):
                        count = tl.minimum(total - begin, max_put_elements)
                        libaclshmem_device.putmem_nbi(
                            grouped_input + direct_base + begin,
                            activations + source_base + begin,
                            count * element_bytes,
                            destination_rank,
                        )
        # Drain this group before announcing it: the UDMA writes must be
        # complete before the ready signal becomes visible to the receiver.
        libaclshmem_device.quiet_lowlevel(
            destination_rank,
            transport=libaclshmem_device.ACLSHMEMTransport.UDMA,
        )
        # One readiness slot per (group, source rank). Setting it releases the
        # receiver's tiles that belong to this group.
        dl.notify(
            ready_signals
            + ((destination_rank * num_groups + group) * world_size + rank_id)
            * signal_stride,
            destination_rank,
            1, sig_op="set", comm_scope="intra_node",
        )


@triton.jit
def _alltoallv_gemm_cube(
    grouped_input,
    weights,
    output,
    expert_of_tile,
    tile_start_of_tile,
    row_start_of_tile,
    row_end_of_tile,
    tile_row_of_tile,
    tile_col_of_tile,
    ready_signals,
    total_tiles,
    rank_id: tl.constexpr,
    first_group: tl.constexpr,
    publish_group: tl.constexpr,
    num_groups: tl.constexpr,
    world_size: tl.constexpr,
    k: tl.constexpr,
    n: tl.constexpr,
    signal_stride: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    num_n_tiles: tl.constexpr,
):
    """Cube: persistent grouped GEMM over the whole tile space of every program.

    Each program walks every ``num_programs``-th tile, so together the programs
    cover the tile space exactly once.  A tile waits only on its expert's
    publish group; the wait does not clear the slot, so several programs can
    wait on the same slot.
    """
    program = tl.program_id(0)
    gemm_programs = tl.num_programs(0)
    for tile_idx in range(program, total_tiles, gemm_programs):
        tile_m = tile_idx // num_n_tiles
        # Host-precomputed tables describe this tile: owning expert, expert-local row
        # range, and the swizzled (row, column) tile coordinates.
        expert = tl.load(expert_of_tile + tile_m)
        expert_tile_start = tl.load(tile_start_of_tile + tile_m)
        group_start = tl.load(row_start_of_tile + tile_m)
        group_end = tl.load(row_end_of_tile + tile_m)
        local_tile_m = tl.load(tile_row_of_tile + tile_idx)
        tile_n = tl.load(tile_col_of_tile + tile_idx)
        local_task = tile_idx - expert_tile_start * num_n_tiles
        range_start = expert_tile_start * num_n_tiles
        first_delta = (program - range_start) % gemm_programs
        first_delta = (first_delta + gemm_programs) % gemm_programs
        # Wait once per (program, expert) on that expert's readiness row; later tiles
        # of the same expert reuse the data that is already visible.
        if local_task == first_delta:
            wait_group = tl.where(
                expert < first_group, 0,
                1 + (expert - first_group) // publish_group,
            )
            # System-scope acquire: the rows were written by another rank, so a
            # device-scope acquire would not make them visible.
            expert_token = dl.wait(
                ready_signals
                + (rank_id * num_groups + wait_group) * world_size * signal_stride,
                world_size, "sys", "acquire", waitValue=1,
            )
            ready_grouped_input = dl.consume_token(grouped_input, expert_token)
        else:
            ready_grouped_input = grouped_input
        # Tile coordinates, masks and scalar bases depend only on the tile, so they are
        # computed once, outside the k-loop.
        rows = local_tile_m * block_m + tl.arange(0, block_m)
        columns = tile_n * block_n + tl.arange(0, block_n)
        m_valid = rows < group_end - group_start
        n_valid = columns < n
        row_base = (group_start + rows).to(tl.int64)
        expert_b_off = expert.to(tl.int64) * k * n
        lhs_row_base = row_base[:, None] * k
        accumulator = tl.zeros((block_m, block_n), dtype=tl.float32)
        rhs_row_base = weights + expert_b_off
        # Tiled GEMM over K: accumulate in fp32, masking the padded tile edges to zero.
        for k_tile in range(tl.cdiv(k, block_k)):
            k_offsets = k_tile * block_k + tl.arange(0, block_k)
            rhs_ptrs = (
                rhs_row_base + k_offsets[:, None] * n + columns[None, :]
            )
            lhs = tl.load(
                ready_grouped_input + lhs_row_base + k_offsets[None, :],
                mask=m_valid[:, None] & (k_offsets[None, :] < k),
                other=0.0,
            )
            rhs = tl.load(
                rhs_ptrs,
                mask=(k_offsets[:, None] < k) & n_valid[None, :],
                other=0.0,
            )
            accumulator = tl.dot(lhs, rhs, accumulator)
        tl.store(
            output + row_base[:, None] * n + columns[None, :],
            accumulator.to(output.dtype.element_ty),
            mask=m_valid[:, None] & n_valid[None, :],
        )


@triton.jit(do_not_specialize=["total_tiles"])
def _alltoallv_gmm_single_kernel(
    activations,
    grouped_input,
    weights,
    output,
    source_rows,
    dst_rows,
    expert_rows,
    expert_of_tile,
    tile_start_of_tile,
    row_start_of_tile,
    row_end_of_tile,
    tile_row_of_tile,
    tile_col_of_tile,
    ready_signals,
    total_tiles,
    rank_id: tl.constexpr,
    world_size: tl.constexpr,
    experts_per_rank: tl.constexpr,
    publish_group: tl.constexpr,
    first_group: tl.constexpr,
    num_groups: tl.constexpr,
    k: tl.constexpr,
    n: tl.constexpr,
    signal_stride: tl.constexpr,
    element_bytes: tl.constexpr,
    dispatch_block_m: tl.constexpr,
    dispatch_block_k: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    num_n_tiles: tl.constexpr,
    max_put_elements: tl.constexpr,
):
    """Vector dispatch and Cube grouped GEMM in separate, concurrent scopes.

    The protocol: payload is issued in publish groups, there is one readiness
    slot per (group, source rank), and every GEMM tile waits only on its own
    expert's group.  The work is structured like the one-shot kernel of
    ``gmm-alltoallv-udma-analysis-refer.py``:

    * Vector scope, AIV1 of program ``p`` (``p < world_size - 1``): the single
      UDMA issuer for the p-th remote rank (``_alltoallv_send_peer``).
    * Vector scope, AIV0: the vector copy of this rank's own rows, one publish
      group per program (``_alltoallv_copy_local``).
    * Cube scope, every program: the persistent grouped GEMM
      (``_alltoallv_gemm_cube``), split over ALL ``num_programs`` cores.

    Because the dispatch does not precede the GEMM in program order, the cores
    that own a destination take GEMM tiles too.  The caller must finish the
    previous round on all ranks before resetting or reusing any signal/input
    storage.
    """
    copy_chunk: tl.constexpr = dispatch_block_m * dispatch_block_k
    with al.scope(core_mode="vector"):
        lane = al.sub_vec_id()
        if lane == 0:
            _alltoallv_copy_local(
                activations,
                grouped_input,
                source_rows,
                dst_rows,
                expert_rows,
                ready_signals,
                rank_id,
                world_size,
                experts_per_rank,
                publish_group,
                first_group,
                num_groups,
                k,
                signal_stride,
                copy_chunk,
            )
        elif tl.program_id(0) < world_size - 1:
            _alltoallv_send_peer(
                activations,
                grouped_input,
                source_rows,
                dst_rows,
                expert_rows,
                ready_signals,
                rank_id,
                world_size,
                experts_per_rank,
                publish_group,
                first_group,
                num_groups,
                k,
                signal_stride,
                element_bytes,
                max_put_elements,
            )
    with al.scope(core_mode="cube"):
        _alltoallv_gemm_cube(
            grouped_input,
            weights,
            output,
            expert_of_tile,
            tile_start_of_tile,
            row_start_of_tile,
            row_end_of_tile,
            tile_row_of_tile,
            tile_col_of_tile,
            ready_signals,
            total_tiles,
            rank_id,
            first_group,
            publish_group,
            num_groups,
            world_size,
            k,
            n,
            signal_stride,
            block_m,
            block_n,
            block_k,
            num_n_tiles,
        )


# Build the route-dependent lookup tables once per route. The kernel then
# decodes a tile with a few scalar loads instead of recomputing expert
# boundaries in every iteration.
def _build_gmm_metadata(
    token_counts,
    rank,
    experts_per_rank,
    block_m,
    n,
    block_n,
    swizzle_offset,
):
    """Build the flat tables consumed by the fused kernel, once per route.

    Three index spaces live side by side: the (L+1)-entry boundary tables
    sliced into one entry PER M-TILE for the expert decode, and one entry
    PER GLOBAL TILE (total_m_tiles * num_n_tiles) for the precomputed
    gemm_swizzle2d coordinates.  Everything here is route-invariant, so the
    bench loop reuses the tables for every invocation.
    """
    start = rank * experts_per_rank
    sizes = token_counts[:, start : start + experts_per_rank].sum(dim=0)
    offsets = torch.zeros(experts_per_rank + 1, dtype=torch.int32)
    offsets[1:] = torch.cumsum(sizes, dim=0)
    tile_offsets = torch.zeros_like(offsets)
    tile_offsets[1:] = torch.cumsum((sizes + block_m - 1) // block_m, dim=0)
    m_tiles_per_expert = ((sizes + block_m - 1) // block_m).to(torch.int64)
    total_m_tiles = int(tile_offsets[-1].item())
    num_n_tiles = triton.cdiv(n, block_n)

    def _expand_per_tile(values: torch.Tensor) -> torch.Tensor:
        return torch.repeat_interleave(values.contiguous(), m_tiles_per_expert)

    expert_of_tile = _expand_per_tile(
        torch.arange(experts_per_rank, dtype=torch.int32)
    )
    tile_start_of_tile = _expand_per_tile(tile_offsets[:-1])
    row_start_of_tile = _expand_per_tile(offsets[:-1])
    row_end_of_tile = _expand_per_tile(offsets[1:])

    total_tiles = total_m_tiles * num_n_tiles
    tile_range = torch.arange(total_tiles, dtype=torch.int64)
    m_tile_rows = torch.arange(total_m_tiles, dtype=torch.int64)
    local_m_per_tile = m_tile_rows - tile_start_of_tile.to(torch.int64)
    expert_idx = expert_of_tile.to(torch.int64)
    local_task = (
        torch.repeat_interleave(local_m_per_tile, num_n_tiles)
    ) * num_n_tiles + tile_range % num_n_tiles
    if swizzle_offset:
        row_loop = m_tiles_per_expert[
            torch.repeat_interleave(expert_idx, num_n_tiles)
        ]
        group_size = swizzle_offset * num_n_tiles
        group_idx = local_task // group_size
        group_offset = local_task - group_idx * group_size
        in_group_size = torch.minimum(
            torch.tensor(swizzle_offset, dtype=torch.int64),
            row_loop - group_idx * swizzle_offset,
        )
        traversed_idx = group_offset // in_group_size
        grouped_idx = group_idx * swizzle_offset + group_offset % in_group_size
        traversed_idx = torch.where(
            group_idx % 2 == 1, num_n_tiles - traversed_idx - 1, traversed_idx
        )
        tile_row_of_tile = grouped_idx
        tile_col_of_tile = traversed_idx
    else:
        tile_row_of_tile = local_task // num_n_tiles
        tile_col_of_tile = tile_range % num_n_tiles
    return GmmMetadata(
        expert_of_tile.npu(),
        tile_start_of_tile.npu(),
        row_start_of_tile.npu(),
        row_end_of_tile.npu(),
        tile_row_of_tile.to(torch.int32).npu(),
        tile_col_of_tile.to(torch.int32).npu(),
        int(offsets[-1].item()),
        total_m_tiles,
    )


# Slow FP64 CPU reference, streamed in small chunks. It runs only after the
# fast comparison has failed.
def _cpu_reference(
    activations: torch.Tensor,
    weights: torch.Tensor,
    token_counts: torch.Tensor,
    rank: int,
    world_size: int,
    experts_per_rank: int,
    compute: bool = True,
):
    """Stream source-rank FP64 grouped-GEMM references; every rank joins broadcasts.

    Golden semantics: each source dispatches its expert-major tokens to
    the rank that owns the expert, the rows are grouped per local expert in
    source order and multiplied by that expert's weight. Only the receiving
    rank's local experts are multiplied, in 64-row CPU chunks. Passing ranks
    join the same broadcasts without computing a reference.
    """
    counts = token_counts.to(torch.int64).tolist()
    local_start = rank * experts_per_rank
    group_starts = [0]
    for local_expert in range(experts_per_rank):
        global_expert = local_start + local_expert
        group_starts.append(
            group_starts[-1]
            + sum(counts[source][global_expert] for source in range(world_size))
        )
    local_weights = [weight.detach().cpu().double() for weight in weights] if compute else None
    source_x = torch.empty_like(activations)
    for source in range(world_size):
        if rank == source:
            source_x.copy_(activations)
        dist.broadcast(source_x, src=source)
        if not compute:
            continue
        offsets = [0]
        for global_expert in range(local_start + experts_per_rank):
            offsets.append(offsets[-1] + counts[source][global_expert])
        for local_expert in range(experts_per_rank):
            global_expert = local_start + local_expert
            count = counts[source][global_expert]
            if not count:
                continue
            start = group_starts[local_expert] + sum(
                counts[previous][global_expert] for previous in range(source)
            )
            row = offsets[global_expert]
            for offset in range(0, count, 64):
                rows = source_x[row + offset:row + min(offset + 64, count)].detach().cpu().double()
                yield start + offset, torch.matmul(rows, local_weights[local_expert])


# Compare kernel and golden against the FP64 truth using ratios of error
# metrics instead of a single fixed tolerance.
def _check_cpu_reference(
    actual: torch.Tensor,
    expected: torch.Tensor,
    chunks,
    small_threshold: float,
    error_threshold: float,
) -> tuple[bool, str]:
    """Compare full-output error metrics with golden against CPU FP64 truth."""
    statistics = [
        dict(max_relative=0.0, sum_relative=0.0, sum_squared=0.0, small_errors=0)
        for _ in range(2)
    ]
    normal_count = small_count = covered_rows = 0
    finite = True
    for start, truth in chunks:
        end = start + truth.shape[0]
        covered_rows += truth.shape[0]
        values = [result[start:end].detach().cpu().double() for result in (actual, expected)]
        if not torch.isfinite(truth).all() or any(
            not torch.isfinite(value).all() for value in values
        ):
            finite = False
            continue
        small = truth.abs() < small_threshold
        normal = ~small
        normal_count += int(normal.sum())
        small_count += int(small.sum())
        for value, stats in zip(values, statistics):
            difference = value - truth
            relative = difference[normal].abs() / (truth[normal].abs() + 1e-7)
            if relative.numel():
                stats["max_relative"] = max(stats["max_relative"], float(relative.max()))
                stats["sum_relative"] += float(relative.sum())
                stats["sum_squared"] += float(difference[normal].square().sum())
            stats["small_errors"] += int((difference[small].abs() > error_threshold).sum())
    if not finite or covered_rows != actual.shape[0]:
        return False, "CPU FP64 check failed: non-finite values or incomplete reference"

    def ratio(custom, reference):
        return custom / reference if reference else (1.0 if custom == 0 else float("inf"))

    def within(value, limit):
        return value <= limit or math.isclose(value, limit, rel_tol=1e-12, abs_tol=1e-12)

    metrics = [
        dict(
            mare=stats["max_relative"],
            mere=stats["sum_relative"] / max(normal_count, 1),
            rmse=math.sqrt(stats["sum_squared"] / max(normal_count, 1)),
        )
        for stats in statistics
    ]
    ratios = {name: ratio(metrics[0][name], metrics[1][name]) for name in metrics[0]}
    small_ratio = statistics[0]["small_errors"] / max(statistics[1]["small_errors"], 1)
    passed = (
        all(
            within(ratios[name], limit)
            for name, limit in (("mare", 2.0), ("mere", 1.2), ("rmse", 1.2))
        )
        and within(small_ratio, 2.0)
    )
    return passed, (
        f"CPU FP64: normal_count={normal_count}, small_count={small_count}, "
        f"small_threshold={small_threshold}, error_threshold={error_threshold}, "
        f"kernel_metrics={metrics[0]}, torch_metrics={metrics[1]}, ratios={ratios} "
        f"(limits: mare=2.0, mere=1.2, rmse=1.2), "
        f"small_errors={statistics[0]['small_errors']}/{statistics[1]['small_errors']}, "
        f"small_count_ratio={small_ratio} (limit=2.0)"
    )


# Compare with dtype tolerances first. Only failing ranks compute the FP64
# reference, and an all-reduce makes every rank agree on the verdict.
def validate_against_torch_npu(
    actual: torch.Tensor,
    expected: torch.Tensor,
    activations: torch.Tensor,
    weights: torch.Tensor,
    token_counts: torch.Tensor,
    rank: int,
    world_size: int,
    experts_per_rank: int,
    valid_rows: int,
    context: str = "result",
) -> None:
    """Check the output with dtype tolerances, then FP64 error-ratio metrics.

    All ranks must call this function. Direct comparison runs first; only
    failing ranks compute CPU references, after all ranks exchange reference
    inputs. The tolerance follows the output dtype.
    """
    if actual.dtype == torch.bfloat16:
        tolerance, small_threshold = 5e-3, 2 ** (-8)
    else:
        tolerance, small_threshold = 1e-3, 2 ** (-11)
    error_threshold = 2 ** (-16)
    passed = torch.ones(1, dtype=torch.int32, device=actual.device)
    error_msg = cpu_details = ""
    try:
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    except AssertionError as err:
        passed[0] = 0
        error_msg = str(err)
    all_passed = passed.clone()
    dist.all_reduce(all_passed, op=dist.ReduceOp.MIN)
    if not all_passed.item():
        chunks = _cpu_reference(
            activations,
            weights,
            token_counts,
            rank,
            world_size,
            experts_per_rank,
            compute=not bool(passed.item()),
        )
        if passed.item():
            for _ in chunks:
                pass
        else:
            cpu_passed, cpu_details = _check_cpu_reference(
                actual[:valid_rows], expected[:valid_rows], chunks,
                small_threshold, error_threshold,
            )
            passed[0] = int(cpu_passed)
        all_passed = passed.clone()
        dist.all_reduce(all_passed, op=dist.ReduceOp.MIN)
    for rank_id in range(world_size):
        if rank == rank_id:
            if passed.item():
                detail = (
                    f"passed CPU fallback. {cpu_details}"
                    if cpu_details
                    else f"matches golden (rtol={tolerance}, atol={tolerance})."
                )
                print(f"[PASS] Rank {rank}: {context} {detail}", flush=True)
            else:
                print(f"[FAIL] Rank {rank}: {context}\n{error_msg}\n{cpu_details}", flush=True)
        dist.barrier()
    if not all_passed.item():
        raise AssertionError(f"{context} correctness check failed")


# Per-(destination, expert) dispatch tables: start row in the sender, start row
# on the destination, and the number of rows to move.
@dataclass(frozen=True)
class DispatchRoutes:
    """Device tables for direct UDMA dispatch, one entry per (destination, expert).

    ``source_rows`` / ``dst_rows`` are row offsets into the writer's activations
    and the destination's ``grouped_input``; ``expert_rows`` is the run length.
    ``num_groups`` only says how many experts share one UDMA drain and one
    readiness publication round; ``first_group`` is the size of the first
    (published earliest) round.
    """

    source_rows: torch.Tensor
    dst_rows: torch.Tensor
    expert_rows: torch.Tensor
    publish_group: int
    first_group: int
    num_groups: int
    experts_per_rank: int


# Route-dependent GEMM tables: one entry per m-tile, plus one entry per global
# tile for the swizzled schedule.
@dataclass(frozen=True)
class GmmMetadata:
    """Route-invariant flat tables consumed by the fused kernel.

    ``expert_of_tile`` / ``tile_start_of_tile`` / ``row_start_of_tile`` /
    ``row_end_of_tile`` are one entry per m-tile (total_m_tiles entries);
    ``tile_row_of_tile`` / ``tile_col_of_tile`` are the precomputed
    gemm_swizzle2d coordinates, one entry per global tile
    (total_m_tiles * num_n_tiles entries).
    """

    expert_of_tile: torch.Tensor
    tile_start_of_tile: torch.Tensor
    row_start_of_tile: torch.Tensor
    row_end_of_tile: torch.Tensor
    tile_row_of_tile: torch.Tensor
    tile_col_of_tile: torch.Tensor
    valid_rows: int
    total_m_tiles: int


# Translate the global count matrix into the index tables that let every rank
# write directly into the destination's [expert][source] layout, with no
# staging buffer and no receive-side copy.
def _build_dispatch_routes(host_token_counts, rank, world_size, experts_per_rank):
    """Build the direct per-(destination, expert) write tables.

    A writer's rows for ONE (destination, expert) are contiguous in its
    expert-major activations and land in one contiguous run of the destination's
    ``[expert][source]`` GEMM layout, so the whole payload goes straight into
    ``grouped_input`` with no staging buffer and no receive-side copy.
    ``publish_group`` only lumps experts together for the UDMA drain and the
    readiness publication, and comes from ``publish_plan`` so that the expert
    width selects the round count instead of the flat group size.
    """
    counts = host_token_counts.to(device="cpu", dtype=torch.int64)
    publish_group, first_group, num_groups = publish_plan(experts_per_rank)
    own = counts[rank]
    own_prefix = torch.cumsum(own, 0) - own
    source_rows: list[int] = []
    dst_rows: list[int] = []
    expert_rows: list[int] = []
    for destination in range(world_size):
        block = counts[:, destination * experts_per_rank:(destination + 1) * experts_per_rank]
        block_expert_rows = block.sum(0)
        block_expert_prefix = torch.cumsum(block_expert_rows, 0) - block_expert_rows
        block_source_prefix = torch.cumsum(block, 0) - block
        for local_expert in range(experts_per_rank):
            global_expert = destination * experts_per_rank + local_expert
            source_rows.append(int(own_prefix[global_expert]))
            dst_rows.append(
                int(block_expert_prefix[local_expert]
                    + block_source_prefix[rank][local_expert])
            )
            expert_rows.append(int(own[global_expert]))

    def tag(values, dtype):
        return torch.tensor(values, dtype=dtype).npu()

    return DispatchRoutes(
        tag(source_rows, torch.int64),
        tag(dst_rows, torch.int64),
        tag(expert_rows, torch.int64),
        publish_group,
        first_group,
        num_groups,
        experts_per_rank,
    )


# Validate the buffers and launch the single fused kernel with one AIV program
# per core.
def launch_alltoallv_gmm_udma(
    activations: torch.Tensor,
    weights: torch.Tensor,
    ready_signals: torch.Tensor,
    grouped_input: torch.Tensor,
    output: torch.Tensor,
    rank: int,
    world_size: int,
    dispatch_block_m: int,
    dispatch_block_k: int,
    gmm_block_m: int,
    gmm_block_n: int,
    gmm_block_k: int,
    routes: DispatchRoutes,
    metadata: GmmMetadata,
    ncore: int,
) -> None:
    """Launch fused dispatch, acquire and grouped GEMM.

    The caller must finish work on every rank before resetting ready signals.
    Route and GEMM metadata (including the swizzle schedule) are prepared
    once, outside the timed invocation.
    The caller must zero output[metadata.valid_rows:] once when preparing each route.
    """
    if activations.dtype not in (torch.bfloat16, torch.float16) or any(
        tensor.dtype != activations.dtype for tensor in (weights, grouped_input, output)
    ):
        raise TypeError(
            "activations, weights, grouped_input and output must use matching BF16 or FP16"
        )
    valid_rows = metadata.valid_rows
    if not 0 <= valid_rows <= output.shape[0]:
        raise ValueError(
            f"invalid valid_rows={valid_rows}, capacity={output.shape[0]}"
        )
    _, k = activations.shape
    n = output.shape[-1]
    num_n_tiles = triton.cdiv(n, gmm_block_n)
    total_tiles = metadata.total_m_tiles * num_n_tiles
    # Every remote rank needs its own issuer program, so the grid must cover
    # at least world_size - 1 programs.
    if ncore <= world_size:
        raise ValueError(
            f"ncore={ncore} must exceed world_size={world_size}: the kernel "
            "runs one issuer program per remote rank"
        )
    total_experts = world_size * routes.experts_per_rank
    # The readiness buffer must hold one slot per (group, source rank); a shorter
    # buffer makes the kernel access memory outside the symmetric heap.
    required_signal_elements = total_experts * world_size * SIGNAL_STRIDE
    if ready_signals.numel() < required_signal_elements:
        raise ValueError(
            f"ready_signals has {ready_signals.numel()} elements but the "
            f"[global_group][source] layout needs "
            f"{required_signal_elements}; allocate via shmem_init with "
            "experts_per_rank * world_size * world_size * SIGNAL_STRIDE"
        )
    for name, table in (
        ("source_rows", routes.source_rows),
        ("dst_rows", routes.dst_rows),
        ("expert_rows", routes.expert_rows),
    ):
        if table.numel() != world_size * routes.experts_per_rank:
            raise ValueError(
                f"{name} has {table.numel()} entries but "
                f"world_size * experts_per_rank = "
                f"{world_size * routes.experts_per_rank}"
            )

    _alltoallv_gmm_single_kernel[(ncore, 1, 1)](
        activations,
        grouped_input,
        weights,
        output,
        routes.source_rows,
        routes.dst_rows,
        routes.expert_rows,
        metadata.expert_of_tile,
        metadata.tile_start_of_tile,
        metadata.row_start_of_tile,
        metadata.row_end_of_tile,
        metadata.tile_row_of_tile,
        metadata.tile_col_of_tile,
        ready_signals,
        rank_id=rank,
        world_size=world_size,
        experts_per_rank=routes.experts_per_rank,
        publish_group=routes.publish_group,
        first_group=routes.first_group,
        num_groups=routes.num_groups,
        k=k,
        n=n,
        signal_stride=SIGNAL_STRIDE,
        element_bytes=activations.element_size(),
        dispatch_block_m=dispatch_block_m,
        dispatch_block_k=dispatch_block_k,
        block_m=gmm_block_m,
        block_n=gmm_block_n,
        block_k=gmm_block_k,
        num_n_tiles=num_n_tiles,
        total_tiles=total_tiles,
        max_put_elements=UDMA_MAX_BYTES // activations.element_size(),
        **KERNEL_OPTIONS,
    )


# UDMA dispatch exists only on Ascend 950; fail fast instead of running an
# unsupported path.
def require_udma_device(local_rank: int) -> None:
    """Reject non-950 systems instead of silently running an unsupported path."""
    name = os.environ.get("ASCEND_SOC_VERSION", "")
    get_device_name = getattr(torch.npu, "get_device_name", None)
    if get_device_name is not None:
        name = str(get_device_name(local_rank)) or name
    if "950" not in name:
        raise RuntimeError(
            "AllToAllV-GMM UDMA requires Ascend 950; detected "
            f"{name or 'an unknown SoC'}. Use alltoallv-gmm.py for the MTE path."
        )


def _prepare_inputs(args, case, route, rank, world_size):
    m, k, n = map(int, case)
    torch.manual_seed(20260811 + rank)
    weights = torch.randn((args.experts_per_rank, k, n), dtype=args.dtype).npu()
    sample = prepare_route(
        m,
        k,
        world_size,
        args.experts_per_rank,
        rank,
        args.epoch,
        route,
        bool(args.sparse),
        dtype=args.dtype,
    )
    return sample, weights


def _prepare_dispatch(args, sample, rank, world_size, tiles, n, swizzle_offset):
    """Build the local sender's route and the fused-kernel metadata once.

    ``swizzle_offset`` is consumed at build time: the gemm_swizzle2d
    schedule is baked into the metadata tables, so it must be selected
    before this call and can no longer be changed at launch.  Dispatch writes
    each (destination, expert) run straight into the destination's
    [expert][source] GEMM layout, split into bounded UDMA requests.
    """
    dispatch = _build_dispatch_routes(
        sample.token_counts,
        rank,
        world_size,
        args.experts_per_rank,
    )
    metadata = _build_gmm_metadata(
        sample.token_counts,
        rank,
        args.experts_per_rank,
        tiles[2],
        n,
        tiles[3],
        swizzle_offset,
    )
    return dispatch, metadata


# One-time symmetric heap setup: the shared input buffer and the readiness
# slots.
def shmem_init(local_rank, rank, world_size, experts_per_rank, max_elements, dtype=torch.float16):
    """PyTorch-style init: one symmetric input buffer plus the ready slots."""
    # One uint64 slot per (group, source rank). A group never spans more than one
    # expert, so experts_per_rank bounds the slot count.
    signal_elements = (
        world_size * world_size * experts_per_rank * SIGNAL_STRIDE
    )
    local_mem_size = symmetric_memory_size(
        1,
        max_elements,
        1,
        extra_bytes=signal_elements * 8 + SHMEM_PAGE_SIZE,
    )
    if rank == 0:
        print(
            f"SHMEM_INIT_ONCE bytes={local_mem_size} input_buffer_elements={max_elements}",
            flush=True,
        )
    init_aclshmem(rank, world_size, local_mem_size, ash.OpEngineType.UDMA)
    input_buffer = None
    ready_signals = None
    try:
        input_buffer = ash.aclshmem_create_tensor(
            [max_elements], dtype=dtype, device_id=local_rank
        )
        ready_signals = ash.aclshmem_create_tensor(
            [signal_elements], dtype=SIGNAL_DTYPE, device_id=local_rank
        )
    except Exception:
        for tensor in (input_buffer, ready_signals):
            if tensor is not None:
                ash.aclshmem_free_tensor(tensor)
        ash.aclshmem_finalize()
        raise
    return input_buffer, ready_signals


# Route settings shared by this tutorial and its benchmark script.
def case_options():
    """Read the route settings shared by the tutorial and its test script."""
    options = SimpleNamespace(
        dtype=parse_dtype(),
        experts_per_rank=int(os.environ.get("TRITON_EXPERTS_PER_RANK", "2")),
        epoch=int(os.environ.get("TRITON_BENCHMARK_EPOCH", "1")),
        sparse=int(os.environ.get("TRITON_SPARSE", "1")),
        routes=tuple(
            dict.fromkeys(
                mode.strip()
                for mode in os.environ.get("TRITON_ROUTE_MODES", "random").split(",")
                if mode.strip()
            )
        ),
    )
    if options.experts_per_rank <= 0 or options.epoch < 0:
        raise ValueError("expert count must be positive and epoch must be non-negative")
    if options.sparse not in (0, 1):
        raise ValueError("TRITON_SPARSE must be 0 or 1")
    if not options.routes or any(mode not in ROUTE_MODES for mode in options.routes):
        raise ValueError(f"TRITON_ROUTE_MODES must contain modes from {ROUTE_MODES}")
    return options


# Self-test path: one fixed shape, checked against the torch reference.
def run():
    """Run one shape, with HCCL reference work completed before UDMA starts."""
    options = case_options()
    if len(options.routes) != 1:
        raise ValueError("the tutorial requires exactly one TRITON_ROUTE_MODES value")
    case = tuple(
        int(os.environ.get(name, default))
        for name, default in (
            ("TRITON_M", "4096"),
            ("TRITON_K", "4096"),
            ("TRITON_N", "4096"),
        )
    )
    if min(case) <= 0:
        raise ValueError("M/K/N must be positive")
    # (dispatch M, dispatch K, GEMM M, GEMM N, GEMM K) for the default 4096-cube
    # example.
    tiles = (128, 512, 128, 256, 256)
    m, k, n = case
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    ncore = driver.active.utils.get_aicore_num()
    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
    require_udma_device(local_rank)
    dist.init_process_group("hccl")
    try:
        rank, world_size = dist.get_rank(), dist.get_world_size()
        if rank == 0:
            print(f"[CONFIG] ranks={world_size} dtype={options.dtype}", flush=True)
        dist.barrier()
        sample, weights = _prepare_inputs(
            options, case, options.routes[0], rank, world_size
        )
        dispatch, metadata = _prepare_dispatch(
            options, sample, rank, world_size, tiles, n, 7
        )
        expected = _reference_output(
            sample.activations,
            weights,
            sample.token_counts,
            rank,
            world_size,
            options.experts_per_rank,
        )
        torch.npu.synchronize()
        dist.barrier()
        input_buffer, ready_signals = shmem_init(
            local_rank, rank, world_size, options.experts_per_rank,
            world_size * m * k, options.dtype
        )
        try:
            grouped_input = input_buffer.view(world_size * m, k)
            output = torch.empty((world_size * m, n), dtype=options.dtype).npu()
            # The kernel never writes rows past valid_rows, so that tail is zeroed once
            # here.
            output[metadata.valid_rows:].zero_()
            # Signals must start from zero before the first launch.
            _clear_ready_signals(ready_signals)
            torch.npu.synchronize()
            dist.barrier()
            launch_alltoallv_gmm_udma(
                sample.activations,
                weights,
                ready_signals,
                grouped_input,
                output,
                rank,
                world_size,
                *tiles,
                routes=dispatch,
                metadata=metadata,
                ncore=ncore,
            )
            torch.npu.synchronize()
            validate_against_torch_npu(
                output,
                expected,
                sample.activations,
                weights,
                sample.token_counts,
                rank,
                world_size,
                options.experts_per_rank,
                metadata.valid_rows,
                context=(
                    f"AllToAllV-GMM M={m} K={k} N={n} "
                    f"dtype={'bf16' if options.dtype == torch.bfloat16 else 'fp16'}"
                ),
            )
            dist.barrier()
            if rank == 0:
                print(
                    f"AllToAllV-GMM single-kernel verification passed: M={m} K={k} N={n}",
                    flush=True,
                )
        finally:
            torch.npu.synchronize()
            ash.aclshmem_free_tensor(ready_signals)
            ash.aclshmem_free_tensor(input_buffer)
            ash.aclshmem_finalize()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    run()
