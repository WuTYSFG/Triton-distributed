# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Grouped-MatMul fused with AllToAllV on the UDMA engine (Ascend 950).

The one-shot kernel overlaps the result all-to-all with the grouped GEMM: a
per-(expert, source) readiness-slot protocol lets each destination's issuer put
finished segments while the compute pool is still multiplying later m-tiles,
keeping one RMA issuer per destination (the device-validated constraint).
This file is the correctness path: kernels, host-side metadata, the fp32 golden
and the same-semantics torch_npu reference, plus a fixed-shape self-test under
``__main__``.  For event timing and speedup numbers run the matching script in
python/triton_dist/test/ascend/gmm-alltoallv-udma.py.
"""

import math
import os
import argparse
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch_npu
import triton
import triton.language as tl
from triton.runtime import driver
import triton_dist.language as dl
from triton_dist.language.extra.ascend import libaclshmem_device
from utils import ACLSHMEM_MAX_LOCAL_SIZE, SHMEM_PAGE_SIZE, init_aclshmem

import shmem as ash


# Readiness slots are int32 because the one-time buffer clear uses a torch op
# that has no uint64 kernel, and SIGNAL_STRIDE keeps each slot on its own
# 64-byte cache line.
SIGNAL_DTYPE = torch.int32
SIGNAL_STRIDE = tl.constexpr(16)


# Read a byte-size knob from the environment and keep it inside the int32-safe
# range.
def _env_bytes(name: str, default: int) -> int:
    """Read a byte limit from the environment and keep it int32-safe."""
    raw = os.environ.get(name)
    value = default if raw is None else int(raw)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return min(value, 1 << 30)


# Largest payload one UDMA put may carry; bigger segments are split into
# row-aligned pieces.
MAX_PUT_BYTES = _env_bytes("TRITON_UDMA_PUT_MAX_BYTES", 256 * 1024 * 1024)
PUT_CHUNK_BYTES = _env_bytes("TRITON_UDMA_PUT_CHUNK_BYTES", MAX_PUT_BYTES)

# How many non-blocking puts may stay in flight before the issuer drains its
# destination queue.
PUTS_PER_DRAIN = 8


# Core counts never change during a process, so the driver is queried once and
# the result is cached.
_CORE_COUNTS: dict[str, int] = {}


def _aicore_num() -> int:
    """Return the Cube core count for this process."""
    if "aicore" not in _CORE_COUNTS:
        _CORE_COUNTS["aicore"] = driver.active.utils.get_aicore_num()
    return _CORE_COUNTS["aicore"]


def _aivector_core_num() -> int:
    """Return the Vector core count for this process."""
    if "aivector" not in _CORE_COUNTS:
        _CORE_COUNTS["aivector"] = driver.active.utils.get_aivector_core_num()
    return _CORE_COUNTS["aivector"]


def _env_flag(name: str, default: str) -> bool:
    """Read a documented 0/1 environment flag and reject any other value."""
    raw = os.environ.get(name, default)
    if raw not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {raw!r}")
    return raw == "1"


# Compile once and reuse the compiled runner instead of letting kernel[grid]
# re-bind arguments and look up the JIT cache on every launch.
class KernelLauncher:
    """Launch one compiled Triton kernel without re-binding arguments per call.

    ``kernel[grid](...)`` re-runs the argument binder, rebuilds the
    specialization key and looks the kernel up in the JIT cache on every launch,
    which costs about 0.13 ms of host time for the kernels used here.  Compiling
    the kernel once and calling the compiled runner skips that work (about
    0.06 ms), and reusing a stream captured once per round also skips the two
    driver queries per launch (about 0.04 ms).

    Only kernels whose runtime arguments are tensors may use this path: a
    scalar argument that happens to equal ``1`` would be baked into the compiled
    code, and the runner cannot re-specialize it.  Scalars that must vary per
    round therefore have to be marked ``do_not_specialize`` on the kernel.
    """

    def __init__(self, kernel) -> None:
        self._kernel = kernel
        self._compiled = None
        self._signature = None
        self._runners: dict[tuple, object] = {}
        self._stream = None

    def set_stream(self, stream) -> None:
        """Pin the stream captured for the current round."""
        self._stream = stream

    def launch(
        self,
        grid: tuple[int, int, int],
        constexprs: tuple,
        runtime_args: tuple,
        options: dict | None = None,
    ) -> None:
        """Launch on ``grid`` with the specialization compiled on first use."""
        signature = (constexprs, tuple(sorted(dict(options or {}).items())))
        key = (grid, signature)
        runner = self._runners.get(key)
        if runner is None:
            if self._stream is None:
                device = driver.active.get_current_device()
                self._stream = driver.active.get_current_stream(device)
            if self._compiled is None or self._signature != signature:
                self._compiled = self._kernel.warmup(
                    *runtime_args, *constexprs, grid=grid, **dict(options or {})
                )
                self._signature = signature
            runner = self._compiled[grid]
            self._runners[key] = runner
        runner(*runtime_args, *constexprs, stream=self._stream)


@dataclass
class RoundLaunchers:
    """Compiled runner of the one-shot UDMA kernel launched per round."""

    oneshot: KernelLauncher

    def start_round(self) -> None:
        """Refresh the cached stream once for every per-round kernel."""
        device = driver.active.get_current_device()
        stream = driver.active.get_current_stream(device)
        self.oneshot.set_stream(stream)


# Candidate m-tile heights, largest first.
_TILE_M_CANDIDATES = (128, 64, 32)


# A group of few rows is padded up to a whole m-tile, so a large block_m wastes
# MMA rows when local experts are small. This picks the largest tile that is at
# most twice the average rows per local expert.
def _pick_block_m(m: int, experts_per_rank: int) -> int:
    """Choose the m-tile height from the average rows of one local expert.

    Every local expert is rounded up to a whole m-tile, so a group of ``rows``
    rows costs ``ceil(rows / block_m) * block_m`` MMA rows.  An E_local=160
    route with ~13 rows per expert therefore multiplies ten times the useful
    work at block_m=128.  The heuristic keeps the largest tile whose height is
    at most twice the average group -- a group then spans at least half a tile,
    so its padding stays bounded -- and falls back to the narrowest tile when
    every group is smaller than that.  A single local expert keeps the previous
    ``min(128, m)`` choice exactly, so the common route is untouched.
    """
    cap = max(1, int(m))
    if experts_per_rank <= 1:
        return min(_TILE_M_CANDIDATES[0], cap)
    candidates = [candidate for candidate in _TILE_M_CANDIDATES if candidate <= cap]
    if not candidates:
        return cap
    rows = max(1, cap // int(experts_per_rank))
    for candidate in candidates:
        if candidate <= 2 * rows:
            return candidate
    return candidates[-1]


# Resolve the GEMM tile sizes: environment overrides first, then shrink the
# tiles when the shape produces too few of them to fill the cube cores.
def _effective_tiles(
    m: int, k: int, n: int, experts_per_rank: int = 1,
) -> tuple[int, int, int]:
    """Return grouped-GEMM tiles for the current shape."""
    # Validated on the E_local=160 / K=1536 / N=480 sweep (61 cases,
    # M=2040..32775): 32x256x448 beats the default. large number of experts -> the
    # narrowest m-tile (least padding); large K -> the largest k-tile that
    # still fits L1 double-buffered: (32+256)*448*2*2 = 504 KiB < 512 KiB.
    if experts_per_rank >= 128 and k >= 1024:
        return min(32, m), min(256, n), min(448, k)

    # Every other case keeps the fixed 256x256x128 tile.
    return min(256, m), min(256, n), min(128, k)


# Size the symmetric heap: the output buffer, the persistent readiness slots,
# and one spare page for the allocator's own bookkeeping.
def symmetric_memory_size(
    world_size: int,
    m: int,
    n: int,
    reserve_bytes: int = 0,
) -> int:
    """Return aligned ACLSHMEM capacity for the symmetric output and signals.

    ``reserve_bytes`` must cover every other symmetric allocation the run makes
    on top of the output buffer -- currently the readiness-slot buffer.  The
    heap is sized once and a first-fit allocator cannot hand out a contiguous
    block for the output if a persistent allocation (the slots) already split
    the free space, so the reservation has to be part of the size request.
    """
    dtype_bytes = 2
    output_bytes = world_size * m * n * dtype_bytes + reserve_bytes
    pool_bytes = (
        (output_bytes + SHMEM_PAGE_SIZE - 1) // SHMEM_PAGE_SIZE + 1
    ) * SHMEM_PAGE_SIZE
    if pool_bytes > ACLSHMEM_MAX_LOCAL_SIZE:
        raise ValueError(
            f"symmetric heap of {pool_bytes / 2**30:.2f} GB exceeds the "
            "40 GB ACLSHMEM_MAX_LOCAL_SIZE cap; shrink the swept cases"
        )
    return pool_bytes


ROUTE_SEED = 20260828
ROUTE_MODES = ("random", "hot", "skewed", "static")


# One routing snapshot: activation rows sorted by expert, plus the global
# (source rank, expert) token-count matrix.
@dataclass(frozen=True)
class RouteSample:
    """One expert-major activation tensor and its global count matrix."""

    activations: torch.Tensor
    token_counts: torch.Tensor


def _static_token_counts(m: int, world_size: int, experts_per_rank: int, sparse: bool) -> torch.Tensor:
    """Build the fixed static route for one snapshot."""
    total_experts = world_size * experts_per_rank
    if not sparse:
        counts = torch.full((world_size, total_experts), m // total_experts, dtype=torch.int32)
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


def _expert_ids(m: int, total_experts: int, rank: int, epoch: int, mode: str) -> torch.Tensor:
    """Generate a fixed-seed top-1 route with controllable skew."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(ROUTE_SEED + rank * 1000003 + epoch * 10007)
    if mode == "random":
        return torch.randint(total_experts, (m,), generator=generator, dtype=torch.int64)
    if mode == "hot":
        return torch.zeros((m,), dtype=torch.int64)
    if mode == "skewed":
        ids = torch.randint(total_experts, (m,), generator=generator, dtype=torch.int64)
        ids[: (m * 3) // 4] = 0
        return ids
    raise ValueError(f"unsupported dynamic route mode: {mode}")


def _exchange_counts(local_counts: torch.Tensor, world_size: int) -> torch.Tensor:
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
        raise ValueError(f"TRITON_ROUTE_MODES must contain only: {', '.join(ROUTE_MODES)}")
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
        local_counts = torch.bincount(expert_ids, minlength=total_experts).to(torch.int32)
        token_counts = _exchange_counts(local_counts, world_size)
    if token_counts.shape != (world_size, total_experts) or torch.any(token_counts < 0):
        raise ValueError("invalid global token-count matrix")
    if not torch.equal(token_counts.sum(dim=1), torch.full((world_size,), m, dtype=torch.int32)):
        raise ValueError("every source rank must route exactly M tokens")
    return RouteSample(activations=activations.npu(), token_counts=token_counts)


# Rebuild this rank's GEMM input: for each local expert, concatenate that
# expert's rows from every source rank in source order.
def build_receive_buffer(
    own_activations: torch.Tensor,
    token_counts: torch.Tensor,
    rank: int,
    world_size: int,
    experts_per_rank: int,
) -> torch.Tensor:
    """Assemble this rank's receive buffer (local experts from every source)."""
    gathered = [torch.empty_like(own_activations) for _ in range(world_size)]
    dist.all_gather(gathered, own_activations)
    local_expert_start = rank * experts_per_rank
    chunks = []
    for local_expert in range(experts_per_rank):
        global_expert = local_expert_start + local_expert
        for source_rank in range(world_size):
            start = int(token_counts[source_rank, :global_expert].sum().item())
            count = int(token_counts[source_rank, global_expert].item())
            chunks.append(gathered[source_rank][start:start + count])
    if chunks:
        return torch.cat(chunks, dim=0)
    return torch.empty(
        (0, own_activations.shape[1]), dtype=own_activations.dtype, device=own_activations.device
    )


# Host tables describing the torch_npu baseline: GEMM group sizes, send and
# receive splits, and where each received chunk lands in the output.
@dataclass(frozen=True)
class BaselinePlan:
    """Host tables for the same-semantics torch_npu performance baseline."""

    gemm_sizes: tuple[int, ...]
    payload_slices: tuple[tuple[tuple[int, int], ...], ...]
    input_split_sizes: tuple[int, ...]
    receive_split_sizes: tuple[int, ...]
    placement: tuple[tuple[int, int, int], ...]


# Prefix sums used only by the baseline to slice its GEMM result back into
# per-source payloads.
def _baseline_offsets(token_counts, rank: int, world_size: int, experts_per_rank: int):
    """Build host offsets needed only by the torch_npu reference."""
    total_experts = world_size * experts_per_rank
    local_expert_start = rank * experts_per_rank
    ws_offsets = []
    running_local = 0
    for local_expert in range(experts_per_rank):
        running_source = 0
        for source_rank in range(world_size):
            ws_offsets.append(running_local + running_source)
            running_source += int(token_counts[source_rank, local_expert_start + local_expert])
        running_local += running_source
    dst_offsets = []
    for source_rank in range(world_size):
        running_expert = 0
        for global_expert in range(total_experts):
            dst_offsets.append(running_expert)
            running_expert += int(token_counts[source_rank, global_expert])
    return tuple(ws_offsets), tuple(dst_offsets)


# Translate the count matrix into the split sizes and copy ranges the baseline
# needs.
def build_baseline_plan(
    token_counts: torch.Tensor,
    rank: int,
    world_size: int,
    experts_per_rank: int,
    ws_offsets_host: tuple[int, ...],
    dst_offsets_host: tuple[int, ...],
) -> BaselinePlan:
    """Build the GEMM, exchange and placement tables of the torch baseline."""
    total_experts = world_size * experts_per_rank
    local_expert_start = rank * experts_per_rank
    gemm_sizes = tuple(
        int(token_counts[:, local_expert_start + local_expert].sum().item())
        for local_expert in range(experts_per_rank)
    )
    payload_slices = []
    input_split_sizes = []
    for source_rank in range(world_size):
        slices = []
        total = 0
        for local_expert in range(experts_per_rank):
            count = int(token_counts[source_rank, local_expert_start + local_expert].item())
            start = ws_offsets_host[local_expert * world_size + source_rank]
            slices.append((start, count))
            total += count
        payload_slices.append(tuple(slices))
        input_split_sizes.append(total)
    receive_split_sizes = [
        sum(
            int(token_counts[rank, writer * experts_per_rank + local_expert].item())
            for local_expert in range(experts_per_rank)
        )
        for writer in range(world_size)
    ]
    placement = []
    cursor = 0
    for writer in range(world_size):
        for local_expert in range(experts_per_rank):
            global_expert = writer * experts_per_rank + local_expert
            count = int(token_counts[rank, global_expert].item())
            placement.append((dst_offsets_host[rank * total_experts + global_expert], cursor, count))
            cursor += count
    return BaselinePlan(
        gemm_sizes=gemm_sizes,
        payload_slices=tuple(payload_slices),
        input_split_sizes=tuple(input_split_sizes),
        receive_split_sizes=tuple(receive_split_sizes),
        placement=tuple(placement),
    )


# The reference computation: grouped GEMM, one all_to_all_single of the packed
# result, then a scatter into the padded output.
def baseline_output(
    receive_buffer: torch.Tensor,
    weights: torch.Tensor,
    output: torch.Tensor,
    plan: BaselinePlan,
) -> torch.Tensor:
    """Run the same-semantics torch_npu baseline: GEMM, result exchange, placement."""
    columns = output.shape[-1]
    x_list = []
    running = 0
    for size in plan.gemm_sizes:
        x_list.append(receive_buffer[running:running + size])
        running += size
    local_result = torch_npu.npu_grouped_matmul(
        x=x_list,
        weight=[weights[local_expert] for local_expert in range(len(plan.gemm_sizes))],
        group_type=0,
        split_item=2,
    )[0]
    payloads = []
    for source_slices in plan.payload_slices:
        parts = [local_result[start:start + count] for start, count in source_slices if count]
        if parts:
            payloads.append(torch.cat(parts, dim=0))
        else:
            payloads.append(torch.empty((0, columns), dtype=local_result.dtype, device=local_result.device))
    packed = torch.cat(payloads, dim=0)
    incoming = torch.empty(
        (sum(plan.receive_split_sizes), columns), dtype=local_result.dtype, device=local_result.device
    )
    if packed.shape[0] or incoming.shape[0]:
        dist.all_to_all_single(
            incoming,
            packed,
            output_split_sizes=list(plan.receive_split_sizes),
            input_split_sizes=list(plan.input_split_sizes),
        )
    for dst_offset, incoming_offset, count in plan.placement:
        if count:
            output[dst_offset:dst_offset + count].copy_(incoming[incoming_offset:incoming_offset + count])
    return output


# Remembers how many rows the previous launch wrote, so the unused tail only
# needs clearing when the route shrinks.
@dataclass
class OutputTailGuard:
    """Keep the unused output tail zero while avoiding per-round clear launches.

    ``valid_rows`` is the row count written by the previous invocation, and
    every row at or beyond it is guaranteed to be zero.  Only a shrinking route
    makes rows dirty, so a fixed route needs clearing only during output preparation.
    """

    valid_rows: int

    @classmethod
    def create(cls, capacity_rows: int) -> "OutputTailGuard":
        """Treat the initial buffer as dirty until prepare() clears its unused rows."""
        return cls(valid_rows=capacity_rows)

    def prepare(self, output: torch.Tensor, valid_rows: int) -> None:
        """Clear a new or shrinking output tail on the current stream.

        Benchmarks call this before warmup/events. Calls with an unchanged
        route issue no device work. Previous uses must have completed before
        reusing the output for a different route.
        """
        if valid_rows < self.valid_rows:
            output[valid_rows:].zero_()
        self.valid_rows = valid_rows

@triton.jit(do_not_specialize=["total_m_tiles", "round_index"])
def _gmm_alltoallv_oneshot_kernel(
    receive_buffer,
    weights,
    output,
    workspace,
    ready_signals,
    group_offsets,
    group_tile_offsets,
    expert_of_tile,
    ws_offsets,
    dst_offsets,
    token_counts,
    seg_slot_base,
    seg_tile_start,
    seg_tile_count,
    local_ws_offsets,
    local_dst_offsets,
    local_counts,
    total_m_tiles,
    round_index,
    rank_id: tl.constexpr,
    world_size: tl.constexpr,
    experts_per_rank: tl.constexpr,
    k: tl.constexpr,
    n: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    element_bytes: tl.constexpr,
    max_put_bytes: tl.constexpr,
    put_chunk_bytes: tl.constexpr,
    puts_per_drain: tl.constexpr,
    merged_store: tl.constexpr,
):
    """Overlap the result scatter with the grouped GEMM.

    Programs split into two roles.  Programs ``>= world_size - 1`` form the
    compute pool: each owns whole m-tiles (every n-tile of one m-tile) through
    a strided loop, multiplies them into ``workspace`` and stores
    this rank's own source-segment rows straight into the symmetric ``output``
    from registers.  A finished m-tile drains its stores (MTE quiet, the
    transport the stores travelled on) and only then sets one readiness slot
    per (expert, source) segment its rows touch, so a slot never overtakes the
    tile's stores.

    Programs ``< world_size - 1`` are the issuers: one program per remote
    destination, which keeps the DEVICE-VALIDATED single-issuer-per-destination
    constraint (concurrent RMA into one peer connection corrupts data).  Each
    issuer walks the (expert, source) segments of one destination, waits for
    every m-tile of a segment, then puts the finished rows.  Waiting per
    segment instead of on one global barrier is what lets early experts fly
    while later m-tiles are still multiplying -- communication and computation
    overlap.

    Slot protocol: one slot per (segment, m-tile), at
    ``seg_slot_base + (tile - seg_tile_start)``.  A tile sets its own slot to
    the launch sequence -- a plain store (``sig_op="set"``), so nothing can be
    lost and a duplicated or late store is harmless, unlike the
    one-slot-per-segment atomic counter this replaces: that layout needed
    exactly ``tile_target`` successful adds per round, which held for the small
    topk=4 segments but not for topk=8, where lost adds hang the issuer and a
    signal landing after the round boundary releases the next round early.
    The host sequence only ever increases and the buffer is cleared once, when
    it is allocated, so a slot left over from an earlier round or an earlier
    route always holds a SMALLER value than the one this round waits for.
    """
    program = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    peer_programs: tl.constexpr = world_size - 1
    total_experts: tl.constexpr = world_size * experts_per_rank

    # Role split: the first world_size - 1 programs are issuers, one per remote
    # destination; the remaining programs form the GEMM pool.
    if program < peer_programs:
        # Map program p to the p-th remote rank, skipping this rank. Exactly one
        # issuer per peer is a device-validated requirement.
        destination_rank = program + (program >= rank_id)
        expert_start: tl.constexpr = rank_id * experts_per_rank
        # Rows that fit into one UDMA request, so a long segment is sent as several
        # requests.
        rows_per_chunk = max(1, min(put_chunk_bytes, max_put_bytes) // (n * element_bytes))
        # Walk this destination's (expert, source) segments and ship each one as soon
        # as its tiles are finished.
        peer_rows = 0
        pending = 0
        for expert in range(experts_per_rank):
            global_expert = expert_start + expert
            rows = tl.load(
                token_counts + destination_rank * total_experts + global_expert
            )
            peer_rows += rows
            if rows > 0:
                slot_base = tl.load(
                    seg_slot_base + expert * world_size + destination_rank
                )
                tile_target = tl.load(
                    seg_tile_count + expert * world_size + destination_rank
                )
                chain = tl.full((), 0, tl.int32)
                # Wait for every m-tile of this segment. Each tile publishes its own slot once
                # its rows are stored and drained, so the wait is exact.
                # TODO: Try out of order submission, with some sort of lookahead to check
                # which experts are ready
                for tile in range(tile_target):
                    tile_token = dl.wait(
                        ready_signals + (slot_base + tile) * SIGNAL_STRIDE,
                        1,
                        "sys",
                        "acquire",
                        waitValue=round_index,
                    )
                    chain = dl.consume_token(chain, tile_token)
                ws_ready = dl.consume_token(workspace, chain)
                source_offset = tl.load(
                    ws_offsets + expert * world_size + destination_rank
                )
                destination_offset = tl.load(
                    dst_offsets + destination_rank * total_experts + global_expert
                )
                # One request when the segment fits, otherwise one request per row-aligned
                # chunk.
                if rows <= rows_per_chunk:
                    libaclshmem_device.putmem_nbi(
                        output + destination_offset * n,
                        ws_ready + source_offset * n,
                        rows.to(tl.int64) * n * element_bytes,
                        destination_rank.to(tl.int32),
                    )
                    pending += 1
                else:
                    for chunk in range(tl.cdiv(rows, rows_per_chunk)):
                        row_start = chunk * rows_per_chunk
                        chunk_rows = tl.minimum(rows_per_chunk, rows - row_start)
                        # TODO: add multi-qp optimization
                        libaclshmem_device.putmem_nbi(
                            output + (destination_offset + row_start) * n,
                            ws_ready + (source_offset + row_start) * n,
                            chunk_rows * n * element_bytes,
                            destination_rank.to(tl.int32),
                        )
                        pending += 1
                        # A long segment can issue many chunks in a row, so the
                        # drain must run inside this loop, not once per segment.
                        if pending >= puts_per_drain:
                            libaclshmem_device.quiet_lowlevel(
                                destination_rank.to(tl.int32),
                                transport=libaclshmem_device.ACLSHMEMTransport.UDMA,
                            )
                            pending = 0
                # Same pacing for the single-request path, where one segment
                # adds at most one request; the drain waits for this
                # destination's UDMA queue.
                if pending >= puts_per_drain:
                    libaclshmem_device.quiet_lowlevel(
                        destination_rank.to(tl.int32),
                        transport=libaclshmem_device.ACLSHMEMTransport.UDMA,
                    )
                    pending = 0
        # Drain this program's UDMA writes before exiting, otherwise the next reader
        # can observe a half-written row.
        if peer_rows > 0:
            libaclshmem_device.quiet_lowlevel(
                destination_rank.to(tl.int32),
                transport=libaclshmem_device.ACLSHMEMTransport.UDMA,
            )
    else:
        # Compute role: each program owns whole m-tiles, every n-tile of them, and
        # strides over the m-tile space.
        for tile_m in range(program - peer_programs, total_m_tiles,
                            num_programs - peer_programs):
            # Host-precomputed table: owning expert of this m-tile, so the decode
            # is one scalar load instead of a walk over the per-expert tile offsets.
            expert = tl.load(expert_of_tile + tile_m)
            local_tile_m = tile_m - tl.load(group_tile_offsets + expert)
            group_start = tl.load(group_offsets + expert)
            group_end = tl.load(group_offsets + expert + 1)
            m_valid = local_tile_m * block_m + tl.arange(0, block_m) < group_end - group_start
            row_base = (group_start + local_tile_m * block_m + tl.arange(0, block_m)).to(tl.int64)
            expert_b_off = expert.to(tl.int64) * k * n
            # Rows of this tile that belong to this rank's own segment go straight
            # into the symmetric output; no issuer serves this rank, so only the
            # remote-source rows need to be staged in the workspace.
            own_start = tl.load(local_ws_offsets + expert)
            own_count = tl.load(local_counts + expert)
            own_dst = tl.load(local_dst_offsets + expert)
            local_rows = (row_base >= own_start) & (row_base < own_start + own_count)
            remote_rows = (row_base < own_start) | (row_base >= own_start + own_count)
            tile_row_lo = (group_start + local_tile_m * block_m).to(tl.int64)
            has_local = (tile_row_lo < own_start + own_count) & (tile_row_lo + block_m > own_start)
            local_out_row = own_dst + (row_base - own_start)
            for n_tile in range(tl.cdiv(n, block_n)):
                columns = n_tile * block_n + tl.arange(0, block_n)
                n_valid = columns < n
                accumulator = tl.zeros((block_m, block_n), dtype=tl.float32)
                for k_tile in range(tl.cdiv(k, block_k)):
                    k_offsets = k_tile * block_k + tl.arange(0, block_k)
                    lhs = tl.load(
                        receive_buffer + row_base[:, None] * k + k_offsets[None, :],
                        mask=m_valid[:, None] & (k_offsets[None, :] < k),
                        other=0.0,
                    )
                    rhs = tl.load(
                        weights + expert_b_off + k_offsets[:, None] * n + columns[None, :],
                        mask=(k_offsets[:, None] < k) & n_valid[None, :],
                        other=0.0,
                    )
                    accumulator = tl.dot(lhs, rhs, accumulator)
                if merged_store:
                    # One contiguous store for every row -- the issuer only ships the
                    # remote segments, so staging a local row costs one harmless write
                    # -- plus a range-masked store for the rows this rank owns.  No
                    # data-dependent branch around a store, and only the local
                    # 1/world_size of the rows takes a row mask.  This is what lets the
                    # epilogue keep a 256x256 tile without overflowing UB.
                    tl.store(
                        workspace + row_base[:, None] * n + columns[None, :],
                        accumulator.to(workspace.dtype.element_ty),
                        mask=m_valid[:, None] & n_valid[None, :],
                    )
                    tl.store(
                        output + local_out_row[:, None] * n + columns[None, :],
                        accumulator.to(output.dtype.element_ty),
                        mask=m_valid[:, None] & n_valid[None, :] & local_rows[:, None],
                    )
                else:
                    # Stage only the remote-source rows in the workspace, and write the
                    # rows this rank owns straight into the output.
                    if (
                        group_end - group_start > (local_tile_m + 1) * block_m
                        and (n_tile + 1) * block_n <= n
                    ):
                        tl.store(
                            workspace + row_base[:, None] * n + columns[None, :],
                            accumulator.to(workspace.dtype.element_ty),
                        )
                    else:
                        tl.store(
                            workspace + row_base[:, None] * n + columns[None, :],
                            accumulator.to(workspace.dtype.element_ty),
                            mask=m_valid[:, None]
                            & n_valid[None, :]
                            & remote_rows[:, None],
                        )
                    if has_local:
                        tl.store(
                            output + local_out_row[:, None] * n + columns[None, :],
                            accumulator.to(output.dtype.element_ty),
                            mask=local_rows[:, None] & n_valid[None, :],
                        )
            # Drain this tile's stores before publishing readiness, so a consumer never
            # reads a partially written tile.
            libaclshmem_device.quiet_lowlevel(
                transport=libaclshmem_device.ACLSHMEMTransport.MTE
            )
            for source in range(world_size):
                seg_first = tl.load(seg_tile_start + expert * world_size + source)
                seg_tiles = tl.load(seg_tile_count + expert * world_size + source)
                if (local_tile_m >= seg_first) & (local_tile_m < seg_first + seg_tiles):
                    if source != rank_id:
                        seg_base = tl.load(seg_slot_base + expert * world_size + source)
                        # A tile can straddle a source boundary, so every segment its rows touch gets a
                        # slot. The value is the launch sequence: set-only writes cannot be lost, and a
                        # stale value from an older round is always smaller.
                        dl.notify(
                            ready_signals
                            + (seg_base + local_tile_m - seg_first) * SIGNAL_STRIDE,
                            rank_id,
                            round_index,
                            sig_op="set",
                            comm_scope="intra_node",
                        )


# Build the route tables on the host once per route and move them to the
# device.
def _build_oneshot_metadata(
    token_counts: torch.Tensor,
    rank: int,
    world_size: int,
    experts_per_rank: int,
    block_m: int,
) -> "OneshotMetadata":
    """Move the expert and source segment tables to device tensors."""
    plan = _oneshot_plan_lists(
        token_counts.tolist(), rank, world_size, experts_per_rank, block_m
    )
    return OneshotMetadata(
        group_offsets=torch.tensor(plan["group_offsets"], dtype=torch.int32).npu(),
        group_tile_offsets=torch.tensor(plan["group_tile_offsets"], dtype=torch.int32).npu(),
        expert_of_tile=torch.tensor(plan["expert_of_tile"], dtype=torch.int32).npu(),
        ws_offsets=torch.tensor(plan["ws_offsets"], dtype=torch.int64).npu(),
        dst_offsets=torch.tensor(plan["dst_offsets"], dtype=torch.int64).npu(),
        token_counts=token_counts.npu(),
        seg_slot_base=torch.tensor(plan["seg_slot_base"], dtype=torch.int32).npu(),
        seg_tile_start=torch.tensor(plan["seg_tile_start"], dtype=torch.int32).npu(),
        seg_tile_count=torch.tensor(plan["seg_tile_count"], dtype=torch.int32).npu(),
        local_ws_offsets=torch.tensor(
            plan["local_ws_offsets"], dtype=torch.int64
        ).npu(),
        local_dst_offsets=torch.tensor(
            plan["local_dst_offsets"], dtype=torch.int64
        ).npu(),
        local_counts=torch.tensor(plan["local_counts"], dtype=torch.int32).npu(),
        experts_per_rank=experts_per_rank,
        total_m_tiles=plan["group_tile_offsets"][-1],
        ready_slots=plan["ready_slots"],
        valid_rows=plan["valid_rows"],
    )


def _cpu_reference(
    activations: torch.Tensor,
    weights: torch.Tensor,
    token_counts: torch.Tensor,
    rank: int,
    world_size: int,
    experts_per_rank: int,
    compute: bool = True,
):
    """Stream this rank's FP64 GMM-AllToAllV references; every rank joins broadcasts.

    Golden semantics: the grouped GEMM runs over the expert-major
    receive buffer and the result is unpermuted to the source token order, so a
    chunk of one global expert is exactly one slice of this rank's output. Only
    the failing rank multiplies, in 64-row CPU chunks; the other ranks join the
    same weight broadcasts without computing.
    """
    full_weights = torch.empty(
        (world_size * experts_per_rank, *weights.shape[1:]),
        dtype=weights.dtype,
        device=weights.device,
    )
    for owner in range(world_size):
        block = full_weights[owner * experts_per_rank:(owner + 1) * experts_per_rank]
        if rank == owner:
            block.copy_(weights)
        dist.broadcast(block, src=owner)
    counts = token_counts.to(torch.int64).tolist()
    start = 0
    for global_expert in range(world_size * experts_per_rank):
        count = counts[rank][global_expert]
        if compute and count:
            weight = full_weights[global_expert].detach().cpu().double()
            for offset in range(0, count, 64):
                rows = activations[start + offset:start + min(offset + 64, count)].detach().cpu().double()
                yield start + offset, torch.matmul(rows, weight)
        start += count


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
    context: str,
) -> None:
    """Check the output with dtype tolerances, then FP64 error-ratio metrics.

    All ranks must call this function. Direct comparison runs first; only
    failing ranks compute CPU references, after all ranks join the reference
    broadcasts. Both verdict rendezvous reduce a single pass/fail flag, so
    every rank ends with the same decision.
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
    except AssertionError as exception:
        passed[0] = 0
        error_msg = str(exception)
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


# Host-side plan: per-expert row ranges, per-(expert, source) segments, and the
# readiness-slot layout.
def _oneshot_plan_lists(
    token_counts,
    rank: int,
    world_size: int,
    experts_per_rank: int,
    block_m: int,
):
    """Build complete expert and source segments without splitting GEMM rows."""
    if block_m <= 0:
        raise ValueError("block_m must be positive")
    total_experts = world_size * experts_per_rank
    if len(token_counts) != world_size or any(len(row) != total_experts for row in token_counts):
        raise ValueError("token_counts has an invalid shape")

    group_offsets = [0]
    group_tile_offsets = [0]
    expert_of_tile = []
    ws_offsets = []
    local_ws_offsets = []
    local_dst_offsets = []
    local_counts = []
    for expert in range(experts_per_rank):
        global_expert = rank * experts_per_rank + expert
        group_rows = 0
        for source in range(world_size):
            ws_offsets.append(group_offsets[-1] + group_rows)
            group_rows += int(token_counts[source][global_expert])
        group_offsets.append(group_offsets[-1] + group_rows)
        expert_tiles = (group_rows + block_m - 1) // block_m
        group_tile_offsets.append(group_tile_offsets[-1] + expert_tiles)
        expert_of_tile.extend([expert] * expert_tiles)
        local_ws_offsets.append(ws_offsets[expert * world_size + rank])
        local_dst_offsets.append(sum(int(value) for value in token_counts[rank][:global_expert]))
        local_counts.append(int(token_counts[rank][global_expert]))

    dst_offsets = []
    for source in range(world_size):
        source_prefix = 0
        for expert in range(total_experts):
            dst_offsets.append(source_prefix)
            source_prefix += int(token_counts[source][expert])

    # One readiness slot per (expert, source, m-tile). A tile that spans two
    # sources sets one slot in each, and no slot is ever shared between tiles.
    seg_slot_base = []
    seg_tile_start = []
    seg_tile_count = []
    slot_cursor = 0
    for expert in range(experts_per_rank):
        global_expert = rank * experts_per_rank + expert
        for source in range(world_size):
            count = int(token_counts[source][global_expert])
            if count > 0:
                segment_lo = ws_offsets[expert * world_size + source] - group_offsets[expert]
                first_tile = segment_lo // block_m
                last_tile = (segment_lo + count - 1) // block_m
                tile_count = last_tile - first_tile + 1
                seg_tile_start.append(first_tile)
                seg_tile_count.append(tile_count)
                seg_slot_base.append(slot_cursor)
                slot_cursor += tile_count
            else:
                seg_tile_start.append(0)
                seg_tile_count.append(0)
                seg_slot_base.append(0)
    return {
        "group_offsets": group_offsets,
        "group_tile_offsets": group_tile_offsets,
        "expert_of_tile": expert_of_tile,
        "ws_offsets": ws_offsets,
        "dst_offsets": dst_offsets,
        "seg_slot_base": seg_slot_base,
        "seg_tile_start": seg_tile_start,
        "seg_tile_count": seg_tile_count,
        "ready_slots": slot_cursor,
        "local_ws_offsets": local_ws_offsets,
        "local_dst_offsets": local_dst_offsets,
        "local_counts": local_counts,
        "valid_rows": sum(int(value) for value in token_counts[rank]),
    }


# Device copy of the plan, plus the scalars the launcher needs.
@dataclass(frozen=True)
class OneshotMetadata:
    """Device grouped-GEMM and scatter tables for a complete round."""

    group_offsets: torch.Tensor
    group_tile_offsets: torch.Tensor
    expert_of_tile: torch.Tensor
    ws_offsets: torch.Tensor
    dst_offsets: torch.Tensor
    token_counts: torch.Tensor
    seg_slot_base: torch.Tensor
    seg_tile_start: torch.Tensor
    seg_tile_count: torch.Tensor
    local_ws_offsets: torch.Tensor
    local_dst_offsets: torch.Tensor
    local_counts: torch.Tensor
    experts_per_rank: int
    total_m_tiles: int
    ready_slots: int
    valid_rows: int


# Validate the buffers and launch the single kernel; all route tables are
# prebuilt, so this only passes arguments.
def launch_gmm_alltoallv_udma(
    receive_buffer: torch.Tensor,
    weights: torch.Tensor,
    workspace: torch.Tensor,
    output: torch.Tensor,
    rank: int,
    world_size: int,
    gmm_block_m: int,
    gmm_block_n: int,
    gmm_block_k: int,
    metadata: OneshotMetadata,
    tail_guard: OutputTailGuard,
    launchers: RoundLaunchers,
    merged_store: bool = False,
) -> None:
    """Compute every local expert and scatter its results in one launch.

    Precondition: call ``reserve_ready_signals(...)`` with this case's shape
    before allocating the case's symmetric output, and include
    ``readiness_reservation_bytes(...)`` in the heap size.  The readiness
    buffer is persistent symmetric memory reused by every round; it may only
    grow between cases, never after the output block; see
    ``reserve_ready_signals`` for why the allocation order matters.  An
    unreserved or undersized launch fails fast in ``_ready_signals``.
    """
    if receive_buffer.dtype not in (torch.bfloat16, torch.float16) or any(
        tensor.dtype != receive_buffer.dtype for tensor in (weights, workspace, output)
    ):
        raise TypeError("receive_buffer, weights, workspace and output must use matching BF16 or FP16")
    launchers.start_round()
    if world_size <= 1 or world_size > _aicore_num():
        raise ValueError("UDMA one-shot requires 2..aicore_num ranks")
    if workspace.shape[0] < receive_buffer.shape[0]:
        raise ValueError("one-shot workspace must hold the complete grouped result")
    tail_guard.prepare(output, metadata.valid_rows)
    # Every launch gets a fresh, strictly increasing sequence number, used as the
    # value written into the readiness slots.
    ready_signals, round_index = _ready_signals(metadata.ready_slots)

    if merged_store:
        options = dict(limit_auto_multi_buffer_of_local_buffer="no-l0c")
    else:
        options = {}

    launchers.oneshot.launch(
        (_aicore_num(), 1, 1),
        (
            rank,
            world_size,
            metadata.experts_per_rank,
            receive_buffer.shape[1],
            output.shape[1],
            gmm_block_m,
            gmm_block_n,
            gmm_block_k,
            output.element_size(),
            MAX_PUT_BYTES,
            PUT_CHUNK_BYTES,
            PUTS_PER_DRAIN,
            merged_store,
        ),
        (
            receive_buffer, weights, output, workspace, ready_signals,
            metadata.group_offsets, metadata.group_tile_offsets,
            metadata.expert_of_tile, metadata.ws_offsets,
            metadata.dst_offsets, metadata.token_counts, metadata.seg_slot_base,
            metadata.seg_tile_start, metadata.seg_tile_count, metadata.local_ws_offsets,
            metadata.local_dst_offsets, metadata.local_counts, metadata.total_m_tiles,
            round_index,
        ),
        options=options,
    )


# The readiness buffer lives in symmetric memory and is reused by every round,
# because allocating it needs a live ACLSHMEM context.
_READY_SIGNALS: torch.Tensor | None = None
_LAUNCH_SEQUENCE = 0


# Upper bound on the slot count for one shape. All PEs must request the same
# byte count, so the size cannot depend on the actual route.
def readiness_slots(m: int, block_m: int, world_size: int, experts_per_rank: int) -> int:
    """Rank-independent upper bound of the one-shot readiness-slot count.

    The exact count comes from the local route (``seg_slot_base`` is filled per
    (expert, source, m-tile)), but ACLSHMEM requires every PE to allocate the
    symmetric buffer with the SAME byte count, so the capacity cannot come from
    anything route-dependent.  The bound uses the worst case: every source
    drops all ``m`` of its rows on this rank's experts (the ``hot`` route does
    exactly that), and every (expert, source) segment adds one straddling
    tile; ``+8`` is slack.
    """
    return triton.cdiv(world_size * m, block_m) + world_size * experts_per_rank + 8


# Page-aligned byte size of that slot budget, used when sizing the heap.
def readiness_reservation_bytes(m: int, block_m: int, world_size: int, experts_per_rank: int) -> int:
    """Page-aligned symmetric bytes the readiness buffer needs for one shape."""
    slots = readiness_slots(m, block_m, world_size, experts_per_rank)
    element_bytes = torch.empty(0, dtype=SIGNAL_DTYPE).element_size()
    return triton.cdiv(slots * int(SIGNAL_STRIDE) * element_bytes, SHMEM_PAGE_SIZE) * SHMEM_PAGE_SIZE


# Reserve the slot buffer before the caller's output buffer: the symmetric
# allocator is first-fit, and a later persistent allocation would fragment the
# free space.  The buffer may only GROW between cases: the previous case's
# output must already be freed, and a collective barrier must guarantee that
# no kernel on any rank can still notify into the old buffer.
def reserve_ready_signals(m: int, block_m: int, world_size: int, experts_per_rank: int) -> None:
    """Reserve the shared readiness buffer BEFORE the caller's output buffer.

    The symmetric heap is a first-fit pool handed out in allocation order.  A
    persistent allocation made after a big output block splits the free space,
    and the next case's (bigger) output then has no contiguous run -- that is
    the ``aclshmem_malloc failed`` a sweep sees when it runs the small shapes
    before the large ones.  Reserving the slots first keeps one layout for
    every case: [slots][output].

    Growth contract: the buffer may be replaced by a larger one ONLY between
    cases -- after the previous case's output is freed (first-fit then
    re-forms the same [slots][output] layout from the heap base) and after a
    collective barrier proves no kernel on any rank can still notify into the
    old buffer; a late UDMA notify would otherwise land in freed symmetric
    memory.  All PEs must call this function in the same order with the same
    sizes, so the symmetric layout stays identical everywhere.  Within one
    case the reservation never moves: an undersized launch still fails fast
    in ``_ready_signals`` instead of allocating after the output block.
    """
    global _READY_SIGNALS
    elements = readiness_slots(m, block_m, world_size, experts_per_rank) * int(SIGNAL_STRIDE)
    if _READY_SIGNALS is not None:
        if _READY_SIGNALS.numel() >= elements:
            return
        # Local quiescence: our own kernels are done before the buffer goes
        # away.  Cross-rank quiescence is the caller's contract (barrier).
        torch.npu.synchronize()
        ash.aclshmem_free_tensor(_READY_SIGNALS)
        _READY_SIGNALS = None
    _READY_SIGNALS = ash.aclshmem_create_tensor(
        [elements], dtype=SIGNAL_DTYPE, device_id=int(torch.npu.current_device())
    )
    # Clear after (re)allocation: a fresh page can hold arbitrary values, and
    # a wait cannot tell those from a published value.
    _READY_SIGNALS.zero_()
    torch.npu.synchronize()


# Return the shared buffer and bump the launch sequence.
def _ready_signals(slot_count: int) -> tuple[torch.Tensor, int]:
    """Return the shared symmetric readiness buffer and this launch's sequence.

    Every slot is written with ``sig_op="set"`` to the launch sequence, which
    never repeats a value, so a slot left over from an earlier round -- or from
    an earlier route that reused the same buffer positions -- always holds a
    SMALLER value than the one this round waits for.  Rounds therefore never
    need a clear, and a notify that lands after its round's kernel finished
    cannot release a later round.  The buffer itself is reserved up front by
    ``reserve_ready_signals`` so the capacity is identical on every PE and no
    allocation happens after the current case's output buffer carved the
    heap; the buffer may only grow between cases (see the growth contract
    there).
    """
    global _READY_SIGNALS, _LAUNCH_SEQUENCE
    elements = max(1, slot_count) * int(SIGNAL_STRIDE)
    if _READY_SIGNALS is None or _READY_SIGNALS.numel() < elements:
        held = 0 if _READY_SIGNALS is None else _READY_SIGNALS.numel()
        raise RuntimeError(
            f"readiness buffer holds {held} elements but this route needs {elements}; "
            "call reserve_ready_signals() before allocating the symmetric output"
        )
    _LAUNCH_SEQUENCE += 1
    return _READY_SIGNALS, _LAUNCH_SEQUENCE


# Free the cached buffer before the symmetric heap is finalized.
def release_ready_signals() -> None:
    """Free the cached readiness buffer before ``aclshmem_finalize``."""
    global _READY_SIGNALS
    if _READY_SIGNALS is not None:
        ash.aclshmem_free_tensor(_READY_SIGNALS)
        _READY_SIGNALS = None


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
            "GMM-AllToAllV UDMA requires Ascend 950; detected "
            f"{name or 'an unknown SoC'}. Use gmm-alltoallv.py for the MTE path."
        )


# Self-test path: one fixed shape, checked against the torch_npu baseline.
def run() -> None:
    """Initialize distributed state and run the fixed-seed self-test."""
    dtype = parse_dtype()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
    require_udma_device(local_rank)
    dist.init_process_group("hccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    dist.barrier(device_ids=[local_rank])
    m = int(os.environ.get("TRITON_M", "4096"))
    k = int(os.environ.get("TRITON_K", "4096"))
    n = int(os.environ.get("TRITON_N", "4096"))
    experts_per_rank = int(os.environ.get("TRITON_EXPERTS_PER_RANK", "2"))
    gmm_block_m, gmm_block_n, gmm_block_k = _effective_tiles(m, k, n, experts_per_rank)
    sparse = _env_flag("TRITON_SPARSE", "1")
    route_modes = tuple(
        value.strip() for value in os.environ.get("TRITON_ROUTE_MODES", "random").split(",") if value.strip()
    )
    if len(route_modes) != 1:
        raise ValueError("TRITON_ROUTE_MODES must contain exactly one mode when running the tutorial script")
    route_mode = route_modes[0]
    if min(m, k, n, experts_per_rank, gmm_block_m, gmm_block_n, gmm_block_k) <= 0:
        raise ValueError("shape and block-size variables must be positive")

    output: torch.Tensor | None = None
    seed = 20260811
    try:
        torch.manual_seed(seed + rank)
        weights = torch.randn((experts_per_rank, k, n), dtype=dtype).npu()
        # The baseline runs before ACLSHMEM starts, so it uses a plain device buffer
        # instead of a symmetric one.
        baseline_output_buffer = torch.zeros((world_size * m, n), dtype=dtype).npu()

        def prepare_invocation(
            epoch: int,
        ) -> tuple[
            RouteSample,
            torch.Tensor,
            OneshotMetadata,
            BaselinePlan,
        ]:
            sample = prepare_route(
                m, k, world_size, experts_per_rank, rank, epoch, route_mode, sparse, dtype=dtype
            )
            recv = build_receive_buffer(
                sample.activations, sample.token_counts, rank, world_size, experts_per_rank
            )
            metadata = _build_oneshot_metadata(
                sample.token_counts,
                rank,
                world_size,
                experts_per_rank,
                gmm_block_m,
            )
            ws_offsets, dst_offsets = _baseline_offsets(
                sample.token_counts, rank, world_size, experts_per_rank
            )
            baseline_plan = build_baseline_plan(
                sample.token_counts,
                rank,
                world_size,
                experts_per_rank,
                ws_offsets,
                dst_offsets,
            )
            return sample, recv, metadata, baseline_plan

        sample, recv, metadata, baseline_plan = prepare_invocation(0)
        expected = baseline_output(recv, weights, baseline_output_buffer, baseline_plan)
        torch.npu.synchronize()
        local_mem_size = symmetric_memory_size(
            world_size,
            m,
            n,
            readiness_reservation_bytes(m, gmm_block_m, world_size, experts_per_rank),
        )
        if rank == 0:
            print(f"GMM_ALLTOALLV_LOCAL_MEM_SIZE_BYTES={local_mem_size}", flush=True)
            print(
                "[CONFIG] "
                f"engine=udma ranks={world_size} dtype={dtype} shape=m{m}_k{k}_n{n} "
                f"blocks={gmm_block_m}x{gmm_block_n}x{gmm_block_k} "
                f"route={route_mode} sparse={int(sparse)} experts_per_rank={experts_per_rank} "
                f"aicore_num={_aicore_num()} vector_cores={_aivector_core_num()}",
                flush=True,
            )
        # TODO: multi-qp and multi-link optimization
        init_aclshmem(rank, world_size, local_mem_size, ash.OpEngineType.UDMA)
        # Slots first, output second: the symmetric allocator is first-fit, so the
        # persistent buffer must be carved out before the big output block.
        reserve_ready_signals(m, gmm_block_m, world_size, experts_per_rank)

        # TODO: optimize memory comsumption by multi-buffer
        output = ash.aclshmem_create_tensor(
            [world_size * m, n], dtype=dtype, device_id=local_rank
        )
        tail_guard = OutputTailGuard.create(world_size * m)
        tail_guard.prepare(output, metadata.valid_rows)
        workspace = torch.empty((world_size * m, n), dtype=dtype).npu()
        launchers = RoundLaunchers(
            oneshot=KernelLauncher(_gmm_alltoallv_oneshot_kernel),
        )
        torch.npu.synchronize()
        dist.barrier()

        def invoke(recv: torch.Tensor, metadata: OneshotMetadata) -> torch.Tensor:
            launch_gmm_alltoallv_udma(
                recv,
                weights,
                workspace,
                output,
                rank,
                world_size,
                gmm_block_m,
                gmm_block_n,
                gmm_block_k,
                metadata=metadata,
                tail_guard=tail_guard,
                launchers=launchers,
            )
            return output

        actual = invoke(recv, metadata)
        torch.npu.synchronize()
        dist.barrier()
        validate_against_torch_npu(
            actual,
            expected,
            sample.activations,
            weights,
            sample.token_counts,
            rank,
            world_size,
            experts_per_rank,
            metadata.valid_rows,
            (
                f"validation M={m} K={k} N={n} "
                f"dtype={'bf16' if dtype == torch.bfloat16 else 'fp16'}"
            ),
        )
        dist.barrier()
        if rank == 0:
            print("GMM-AllToAllV UDMA tutorial passed", flush=True)
    finally:
        release_ready_signals()
        if output is not None:
            ash.aclshmem_free_tensor(output)
        ash.aclshmem_finalize()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    run()
