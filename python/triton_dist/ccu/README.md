# `triton_dist.ccu`: Zero-AIV IO-Die `CCU` Framework Walkthrough for Ascend A5

> **[中文版完整指南 (`README_zh.md`)](./README_zh.md)**

`triton_dist.ccu` exposes the dedicated off-compute **IO-Die Communication Computing Unit (`CCU`)** on Huawei Ascend A5 (`Ascend 950DT` & `Ascend 950PR`) over direct Unified Bus (`UBC_CTP`) transport channels.

It requires **zero `aclshmem` / symmetric-memory runtime**, **zero compiler or `triton-ascend` rebuild**, and **zero AI Vector (`AIV`) compute cores or UB scratchpad (`0 AIV`, `0 B` UB)**—allowing full-chip Triton / CANN Cube GEMMs to retain **`97.0–99.0%` of `420+ TFLOPS`** while `CCU` drives all Unified Bus links concurrently at up to **`296.65 GB/s` bidirectional per card**.

---

## Table of Contents
1. [Quick Setup & 2-Minute Hardware Verification](#1-quick-setup--2-minute-hardware-verification)
2. [Architecture & When to Use `triton_dist.ccu`](#2-architecture--when-to-use-triton_distccu)
3. [Level 1 Walkthrough: Drop-In `0-AIV` Multi-Port Collectives](#3-level-1-walkthrough-drop-in-0-aiv-multi-port-collectives)
4. [Level 2 Walkthrough: Dual-Stream Full-Chip Compute + `CCU` Overlap](#4-level-2-walkthrough-dual-stream-full-chip-compute--ccu-overlap)
5. [Level 3 Walkthrough: `@triton.jit` ↔ `CCU` Coherent-L2 Mailbox (`0` D2H)](#5-level-3-walkthrough-tritonjit--ccu-coherent-l2-mailbox-0-d2h)
6. [Level 4 Walkthrough: Writing Custom IO-Die `CCU` Programs (`CcuProgramBuilder`)](#6-level-4-walkthrough-writing-custom-io-die-ccu-programs-ccuprogrambuilder)
7. [Hardware Rules & Pitfalls (Must-Read Before Writing Custom Pipelines)](#7-hardware-rules--pitfalls-must-read-before-writing-custom-pipelines)
8. [Module Map & Verified `4 × Ascend 950DT` Benchmark Summary](#8-module-map--verified-4--ascend-950dt-benchmark-summary)

---

## 1. Quick Setup & 2-Minute Hardware Verification

### Environment Setup
From the `Triton-distributed-ascend` repository root (requires an Ascend A5 `950DT` / `950PR` environment with CANN `9.1+`, `torch_npu`, and `triton-ascend`):

```bash
git clone https://gitcode.com/Ascend/Triton-distributed-ascend.git
cd Triton-distributed-ascend
export PYTHONPATH=$(pwd)/python
```

### Run Correctness Suite & Benchmark (Zero Manual C++ Build Step)
On first import, `triton_dist.ccu._ext` automatically JIT-compiles `csrc/ascend_ccu/ccu_runtime_ext.cpp` against `torch_npu` (`~/.cache/triton_dist_ccu/`, protected across `torchrun` ranks with `flock`) and dynamically loads CANN's `libhcomm.so` (compatible with both CANN `9.1.x` and `9.2.x`):

```bash
# 1. 2-rank & 4-rank correctness suite (5/5 test groups)
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  python/triton_dist/test/ascend/test_ccu_collectives.py

torchrun --standalone --nproc_per_node=4 \
  python/triton_dist/test/ascend/test_ccu_collectives.py

# 2. 4-rank multi-port throughput & full-chip 4096^3 BF16 GEMM overlap benchmark
torchrun --standalone --nproc_per_node=4 \
  python/triton_dist/benchmark/bench_ascend_ccu.py
```

---

## 2. Architecture & When to Use `triton_dist.ccu`

```text
+-------------------------------------------------------------------------+
| Compute Die (32 AIC + 64 AIV)                                           |
|  current_stream: Full-chip @triton.jit / torch.matmul (100% cores!)     |
|       |                                              ^                  |
|       | (A) Stream Event  OR  (B) PIPE_MTE3 64B      | STARS Event      |
|       v                       Coherent-L2 Wakeup     | (work.wait())    |
+-------|----------------------------------------------|------------------+
        v                                              |
+-------------------------------------------------------------------------+
| IO Die — Dedicated CCU Sequencer + Multi-Port UBC_CTP DMA Engines       |
|  ccu_stream: 16-bit pipelined WriteMem / BF16 & FP32 Atomic WriteReduce |
|              ---> 3x / 7x Unified Bus links @ up to 296.65 GB/s bidi    |
+-------------------------------------------------------------------------+
```

### When to Choose `triton_dist.ccu`
| Workload Regime | Why `triton_dist.ccu` Wins |
|---|---|
| **Dual-stream compute/comm overlap** (`AllGather + GEMM`, `GEMM + ReduceScatter`, `Shared-Expert / MLA + MoE Dispatch/Combine`) | Secondary-stream AIV communication kernels contend with full-chip GEMMs on STARS/AIV cores; off-compute IO-Die `CCU` runs in **true hardware parallel** (`97.0–99.0%` Cube TFLOPS retained). |
| **Medium/large transfers (`>= 128 KB/peer`, e.g. `M >= 128–256` MoE prefill/batch, TP collectives)** | Multi-port pipelined `UBC_CTP` saturates `98.9%` of Unified Bus wire speed (`289–297 GB/s` bidi/card on 4-card `950DT`, up to `3.49×` faster than stock `HCCL CCU_SCHED AllToAll`) with `0` AIV cores. |
| **Remote reductions (`ReduceScatter`, MoE Top-K Combine `SUM`)** | Native IO-Die hardware **`BF16` & `FP32` atomic `WriteReduce`** accumulates directly at the remote destination (`0` sender AIVs, `0` receiver AIVs, `0` extra staging read-modify-write pass). |
| **Standard PyTorch `torch.npu` tensors (no symmetric heap)** | Uses `HcommCcuGetMemToken` directly on ordinary `NPUCachingAllocator` tensors—no `aclshmem` heap reservation required. |

*(For ultra-tiny `< 64 KB` standalone latency-bound fused megakernels with no concurrent compute stream to overlap, in-kernel AIV load/store remains ~`10–12 μs` lower control latency; for concurrent overlap or `>= 128 KB/peer` payloads, `triton_dist.ccu` dominates.)*

---

## 3. Level 1 Walkthrough: Drop-In `0-AIV` Multi-Port Collectives

Import directly from `triton_dist.ccu`. `CcuContext.get(group)` lazily initializes an `hccl_op_expansion_mode=6` (`CCU_SCHED`) HCCL subgroup, acquires direct `UBC_CTP` channels to all `world_size - 1` peers, and pre-registers multi-port pipelined `CCU` programs.

```python
import torch
import torch.distributed as dist
from triton_dist.ccu import (
    CcuContext,
    ccu_all_to_all_single,
    ccu_all_to_all_v_gm,
    ccu_all_gather_into_tensor,
    ccu_reduce_scatter_tensor,
    ccu_all_to_all_reduce,
)

# Optional explicit warmup (otherwise initialized lazily on first collective call)
ctx = CcuContext.get(dist.group.WORLD)

# 1) Uniform or variable-split AllToAll (0 AIV)
#    Tip: allocate persistent workspace tensors across steps so peer (ptr, mem_token)
#    handles hit the live-tensor cache with 0 host metadata exchange!
ccu_all_to_all_single(
    output_tensor,
    input_tensor,
    output_split_sizes=out_splits,   # Optional list[int]; None = uniform
    input_split_sizes=in_splits,     # Optional list[int]; None = uniform
    include_self=True,               # Set False when self-slice is handled locally
)

# 2) Zero-D2H Dynamic MoE AllToAll-V (reads byte offsets directly from NPU GM!)
#    gm_descriptor shape: [3, world_size] int64 on NPU:
#      row 0: src_byte_offset per destination rank
#      row 1: dst_byte_offset on destination rank
#      row 2: nbytes to send (0-byte entries—including self rank—are skipped in CCU hardware!)
ccu_all_to_all_v_gm(
    output_tensor,
    input_tensor,
    gm_descriptor=desc_i64_npu,
)

# 3) Multi-port AllGather (0 AIV)
ccu_all_gather_into_tensor(ag_out, local_shard)

# 4) Hardware BF16 / FP32 Atomic WriteReduce ReduceScatter & MoE Combine (0 AIV)
#    input_tensor: [world_size, *shard_shape] (BF16 or FP32)
#    rs_out:       [*shard_shape] (accumulated in IO-Die hardware!)
ccu_reduce_scatter_tensor(rs_out, gemm_partials)
ccu_all_to_all_reduce(combined_out, per_peer_contribs)
```

---

## 4. Level 2 Walkthrough: Dual-Stream Full-Chip Compute + `CCU` Overlap

### Pattern A: Manual `async_op=True` + `work.wait()`
Every collective in `triton_dist.ccu` accepts `async_op=True` and returns a `CcuWork` handle backed by a pooled `torch.npu.Event` (zero per-call `aclrtCreateEvent` overhead, zero CPU blocking):

```python
# 1. Enqueue 0-AIV CCU collective on ctx.ccu_stream (waits for prior current_stream producer ops)
work = ccu_all_to_all_single(recv_buf, send_buf, async_op=True)

# 2. Launch full-chip Triton kernel or CANN Cube GEMM on current_stream (all 32 AIC / 64 AIV free!)
shared_expert_out = torch.matmul(hidden_states, w_shared)

# 3. Stream-ordered STARS hardware event join on current_stream (non-blocking on host CPU)
work.wait()
```

### Pattern B: Ready-to-Use Overlapped Layers (`triton_dist.layers.ascend.ccu_gemm_overlap`)
```python
from triton_dist.layers.ascend.ccu_gemm_overlap import (
    ccu_dual_stream_overlap,
    ccu_chunked_allgather_matmul,
    ccu_chunked_matmul_reduce_scatter,
    ccu_moe_shared_expert_overlap,
)

# 1. TP AllGather + GEMM: overlaps remote shard AllGather with local-shard Cube GEMM
y_ag = ccu_chunked_allgather_matmul(x_local, weight, ag_buffer=persistent_ag_buf)

# 2. TP GEMM + Hardware WriteReduce ReduceScatter (pipelined across num_chunks)
y_rs = ccu_chunked_matmul_reduce_scatter(
    x_tp, weight, gemm_buffer=persistent_gemm_buf, rs_output=persistent_rs_buf, num_chunks=2
)

# 3. MoE Shared-Expert (or MLA) compute overlapped with 0-AIV CCU Dispatch / Combine
shared_out, routed_recv = ccu_moe_shared_expert_overlap(
    shared_expert_fn=lambda: shared_mlp(x),
    routed_send=dispatch_send_buf,
    routed_recv=dispatch_recv_buf,
    gm_descriptor=gm_desc_i64,   # Or None for uniform AllToAll, or combine_reduce=True
)
```

---

## 5. Level 3 Walkthrough: `@triton.jit` ↔ `CCU` Coherent-L2 Mailbox (`0` D2H)

When a `@triton.jit` kernel computes dynamic payload sizes or finishes tiles on the NPU and wants to trigger IO-Die `CCU` **without returning to Python or doing a D2H sync**, use `CcuPipelinedMailbox`.

### How It Works
1. **Host pre-launches** the `CCU` ring-stage program on `ctx.ccu_stream` (`work = mailbox.prelaunch(stage)`). Inside the IO-Die, `CCU` spins on a 64-byte-aligned coherent-L2 flag (`CcuDoWhileBegin` + `CcuLoadGm`).
2. **`@triton.jit` kernel** on `current_stream` writes payload data to `src_tensor`, publishes `(src_byte_off, dst_byte_off, nbytes)` descriptors + ready-epoch cachelines via `32 B` / `64 B` vector `PIPE_MTE3` stores, and calls `ccu_wakeup_stage(stage_ctrl_ptr)`.
3. **IO-Die `CCU` wakes immediately via coherent L2**, reads the descriptors from GM, fires all `(slot × peer)` `UBC_CTP` DMA transfers across distinct hardware event bits `0..14` in a single burst, pushes remote ready-epoch cachelines to peers, and records completion.

### Complete Working Example
```python
import torch
import triton
import triton.language as tl
from triton_dist.ccu import (
    CcuContext,
    CcuPipelinedMailbox,
    ccu_publish_ready_value,
    ccu_publish_slice_desc,
    ccu_wakeup_stage,
)

@triton.jit
def producer_kernel(src_ptr, base_elem, val, N_ELEMS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_ELEMS
    tl.store(src_ptr + base_elem + offs, (val + offs).to(tl.bfloat16), mask=mask)

@triton.jit(do_not_specialize=["rank", "epoch", "stage_src_bytes", "stage_dst_bytes"])
def trigger_ccu_epilogue_kernel(
    stage_ctrl_ptr,          # int64* pointer from mailbox.stage_ctrl(stage)
    rank,
    epoch,                   # monotonically increasing int64 >= 1
    stage_src_bytes,
    stage_dst_bytes,
    N_PEERS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    SLOT_BYTES: tl.constexpr,
):
    # 1. Stage 64B ready-epoch cachelines & 32B [src_off, dst_off, nbytes, 0] descriptors
    for slot in tl.static_range(0, NUM_SLOTS):
        ccu_publish_ready_value(stage_ctrl_ptr, slot, epoch)
        for pi in tl.static_range(0, N_PEERS):
            slice_idx = slot * N_PEERS + pi
            src_off = stage_src_bytes + slot * SLOT_BYTES
            dst_off = stage_dst_bytes + (rank * NUM_SLOTS + slot) * SLOT_BYTES
            ccu_publish_slice_desc(stage_ctrl_ptr, slice_idx, src_off, dst_off, SLOT_BYTES)

    # 2. Drain PIPE_MTE3 and write 64B coherent-L2 wakeup flag = 1
    ccu_wakeup_stage(stage_ctrl_ptr)

# --- Setup once ---
ctx = CcuContext.get()
NUM_STAGES, NUM_SLOTS, ELEMS_PER_SLOT = 4, 3, 4096   # 3 slots * 3 peers = 9 <= 15 event bits
SLOT_BYTES = ELEMS_PER_SLOT * 2                      # BF16
STAGE_SRC_ELEMS = NUM_SLOTS * ELEMS_PER_SLOT
STAGE_DST_ELEMS = ctx.world_size * NUM_SLOTS * ELEMS_PER_SLOT

src_buf = torch.zeros(NUM_STAGES * STAGE_SRC_ELEMS, dtype=torch.bfloat16, device=ctx.device)
dst_buf = torch.zeros(NUM_STAGES * STAGE_DST_ELEMS, dtype=torch.bfloat16, device=ctx.device)
mailbox = CcuPipelinedMailbox(ctx, src_buf, dst_buf, num_local_slots=NUM_SLOTS, num_stages=NUM_STAGES)

# CRITICAL: Pre-warm @triton.jit kernels once BEFORE calling mailbox.prelaunch() so Triton's
# multi-second cold JIT compilation does not run while CCU's hardware watchdog is spinning!
dummy_ctrl = torch.zeros(136, dtype=torch.int64, device=ctx.device)
producer_kernel[(STAGE_SRC_ELEMS // 256,)](src_buf, 0, 0, STAGE_SRC_ELEMS, 256)
trigger_ccu_epilogue_kernel[(1,)](dummy_ctrl, ctx.rank, 1, 0, 0, ctx.n_peers, NUM_SLOTS, SLOT_BYTES)
torch.npu.synchronize()

# --- Hot loop (zero D2H, zero host blocking) ---
for step in range(12):
    stage = step % NUM_STAGES
    epoch = step + 1

    # 1. Pre-launch spinning IO-Die CCU sidecar on ccu_stream
    work = mailbox.prelaunch(stage)

    # 2. Produce data & wake CCU mid-stream from @triton.jit on current_stream
    producer_kernel[(STAGE_SRC_ELEMS // 256,)](
        src_buf, stage * STAGE_SRC_ELEMS, float(epoch * 10 + ctx.rank), STAGE_SRC_ELEMS, 256
    )
    trigger_ccu_epilogue_kernel[(1,)](
        mailbox.stage_ctrl(stage),
        ctx.rank,
        epoch,
        stage * STAGE_SRC_ELEMS * 2,
        stage * STAGE_DST_ELEMS * 2,
        ctx.n_peers,
        NUM_SLOTS,
        SLOT_BYTES,
    )

    # 3. Join CCU completion on current_stream (or overlap independent GEMM before wait!)
    work.wait()
```

*(Note: A consumer `@triton.jit` kernel can also poll `mailbox.stage_ready(stage)` directly on-device via `ccu_wait_slot_ready(stage_ready_ptr, owner_rank, slot, epoch, NUM_SLOTS)`.)*

---

## 6. Level 4 Walkthrough: Writing Custom IO-Die `CCU` Programs (`CcuProgramBuilder`)

If you want to design a brand-new multi-step topology (e.g., butterfly exchange, ring reduction, or custom expert routing) directly on the IO-Die `CCU` sequencer, register a program with `ctx.register_program(name, build_fn)`:

```python
import torch
from triton_dist.ccu import (
    CcuContext,
    CcuProgramBuilder,
    CCU_DTYPE_BF16,
    CCU_REDUCE_SUM,
)

ctx = CcuContext.get()

def build_custom_ring_push(b: CcuProgramBuilder):
    # Runtime scalar arguments passed at ctx.launch(kernel_id, [...])
    src_ptr, src_tok, dst_ptr, dst_tok, nbytes = b.args(5)
    ev = b.event()

    # Synchronize across all peers before writing into remote memory
    b.barrier_all(ctx.channels, slot=6)

    loc = b.local_addr(src_tok)
    rem = b.remote_addr(dst_tok)
    b.set_addr(loc, src_ptr)
    b.set_addr(rem, dst_ptr)

    # Issue remote BF16 atomic SUM over peer channel 0 (rank + 1) % world_size
    # IMPORTANT: write_reduce takes BYTE length (nbytes), NOT element count!
    mask = b.write_reduce(
        ctx.channels[0], rem, loc, nbytes, CCU_DTYPE_BF16, CCU_REDUCE_SUM, ev, bit_index=0
    )
    b.wait_event(ev, mask)

    # Ensure all peers' remote reductions have landed before consumer reads dst
    b.barrier_all(ctx.channels, slot=7)

kernel_id = ctx.register_program("custom_ring_bf16_sum", build_custom_ring_push)

# Allocate tensors & exchange (ptr, mem_token) once (cached on the Tensor objects)
src = torch.ones(65536, dtype=torch.bfloat16, device=ctx.device)
dst = torch.zeros(65536, dtype=torch.bfloat16, device=ctx.device)
src_handles = ctx.exchange_tensor_handles(src)
dst_handles = ctx.exchange_tensor_handles(dst)

my_src_ptr, my_src_tok = src_handles[ctx.rank]
next_peer = ctx.ordered_peers[0]
peer_dst_ptr, peer_dst_tok = dst_handles[next_peer]

# Stream-ordered launch on ctx.ccu_stream
caller_stream = torch.npu.current_stream()
ctx.sync_entry_stream(caller_stream)
ctx.launch(kernel_id, [my_src_ptr, my_src_tok, peer_dst_ptr, peer_dst_tok, src.numel() * 2])
ctx.record_completion(caller_stream, async_op=False)
```

---

## 7. Hardware Rules & Pitfalls (Must-Read Before Writing Custom Pipelines)

1. **Always Pre-Warm `@triton.jit` Kernels Before `mailbox.prelaunch()`:**
   Once `HcommCcuKernelLaunch` starts a `spin_wait_l2_flag` loop on `ccu_stream`, CANN's hardware watchdog starts counting. If Python blocks for 3–10 seconds compiling an uncached `@triton.jit` kernel before launching the wakeup store, `CCU` will raise CANN error `507015` (device task timeout). Pre-warm `@triton.jit` kernels once during layer setup.
2. **Reuse Persistent Workspace Tensors in Hot Loops (`0`-Comm Fast Path):**
   `ctx.exchange_tensor_handles(tensor)` attaches `_ccu_peer_handles` directly to the live `torch.Tensor` object (never a raw `(ptr, nbytes)` dict, which would collide if `NPUCachingAllocator` recycles freed addresses in different orders across ranks). Passing persistent workspace buffers (or slices/views once registered) eliminates all host `all_gather_object` metadata calls after step 0.
3. **`b.write_reduce(...)` Takes Byte Length (`nbytes`), Not Element Count:**
   Unlike some collective APIs that count elements, `CcuWriteMemToMemReduce` on Ascend A5 interprets its length operand strictly in **bytes** (`numel * element_size()`). Supported hardware atomic `SUM` types on A5: `BF16` (`CCU_DTYPE_BF16 = 11`) and `FP32` (`CCU_DTYPE_FP32 = 4`).
4. **Pipeline Multi-Peer / Multi-Slice DMAs Across Distinct Event Bits `0..15`:**
   Never call `wait_event` serially after each slice (`~5 μs` drain overhead per wait). Assign each concurrent `(peer, slice)` DMA its own `bit_index` in `0..15`, accumulate `mask |= b.write_mem(..., bit_index=i)`, and call `b.wait_event(ev, mask)` once to saturate all Unified Bus ports simultaneously.
5. **Coherent-L2 `@triton.jit` → `CCU` Stores Must Use `PIPE_MTE3` Vector Stores:**
   In `@triton.jit`, scalar stores (`tl.store(ptr, scalar)`) lower to `PIPE_S`, which sits in the AIV scalar DCache and is **not** immediately visible to IO-Die `CCU`. Always use the helpers in `triton_dist.ccu.mailbox` (`ccu_publish_slice_desc`, `ccu_publish_ready_value`, `ccu_wakeup_stage`), which enforce `32 B` / `64 B` vector `tl.arange(0, 4|8)` stores via `PIPE_MTE3` (`copy_ub_to_gm`) directly into coherent L2.
6. **`torch_npu` Host `OpCommand` Queue Ordering Is Handled by `ctx.launch()`:**
   With `TASK_QUEUE_ENABLE=1` (default), `torch_npu` enqueues ATen ops (`copy_`, `Event.record`, `Stream.wait_event`) on an async C++ host thread, whereas `HcommCcuKernelLaunch` submits directly from Python's main thread. Always launch through `ctx.launch(...)` (rather than calling `ctx.ext.launch` directly) so `torch_npu._C._npu_getCurrentRawStream` (`THNPModule_getCurrentRawStream` → `c10_npu::getCurrentNPUStream`, which invokes `NPUQueue::EmptyTaskQueue` unlike `NoWait`) drains the host `OpCommand` queue first without stalling the NPU device.

---

## 8. Module Map & Verified `4 × Ascend 950DT` Benchmark Summary

### Module Map
| File | Role |
|---|---|
| `csrc/ascend_ccu/ccu_runtime_ext.cpp` | C++17 `dlopen("libhcomm.so")` runtime (CANN `9.1` & `9.2`), `496 B` `UBC_CTP` channel builder, `(ptr, nbytes)` token cache, `< 1.5 μs` `HcommCcuKernelLaunch` |
| `python/triton_dist/ccu/_ext.py` | `flock`-guarded automatic JIT C++ extension builder (`~/.cache/triton_dist_ccu/`) + loader |
| `python/triton_dist/ccu/program.py` | `CcuProgramBuilder` bytecode DSL (`write_mem`, `write_reduce`, 16-bit event bitmasks, `spin_wait_l2_flag`) |
| `python/triton_dist/ccu/context.py` | Per-`ProcessGroup` `CcuContext` (`hccl_op_expansion_mode=6`, `UBC_CTP` channels, pooled events, live-Tensor peer handle cache, pre-registered multi-port kernels) |
| `python/triton_dist/ccu/collectives.py` | `ccu_all_to_all_single`, zero-D2H `ccu_all_to_all_v_gm`, `ccu_all_gather_into_tensor`, `ccu_reduce_scatter_tensor`, `ccu_all_to_all_reduce` |
| `python/triton_dist/ccu/mailbox.py` | `CcuPipelinedMailbox` + `@triton.jit` coherent-L2 `PIPE_MTE3` intrinsics |
| `python/triton_dist/layers/ascend/ccu_gemm_overlap.py` | `ccu_dual_stream_overlap`, `ccu_chunked_allgather_matmul`, `ccu_chunked_matmul_reduce_scatter`, `ccu_moe_shared_expert_overlap` |
| `python/triton_dist/test/ascend/test_ccu_collectives.py` | 2-rank & 4-rank end-to-end correctness suite (`5/5` groups) |
| `python/triton_dist/benchmark/bench_ascend_ccu.py` | Multi-port throughput & full-chip `4096³` BF16 GEMM overlap benchmark |

### Verified Performance on `4 × Ascend 950DT` (Full `UB` Mesh, `0 AIV`, `CANN 9.1.0`)
- **3-Port Full-Mesh Throughput (`0 AIV`):** Up to **`148.33 GB/s` unidirectional / `296.65 GB/s` bidirectional per card** (`1.187 TB/s` 4-card aggregate = **`98.9%` of `3 × 400G` wire speed**, up to **`3.49×` faster** than stock `HCCL CCU_SCHED AllToAll`).
- **Hardware `BF16` Atomic `WriteReduce` (`0 AIV`):** **`21.26 μs` (`222 GB/s` bidi)** at `786 KB/peer` (`2.36 MB/rank`) and **`289+ GB/s` bidi** at `16 MB/peer`.
- **Full-Chip Cube GEMM Overlap (`24 × 4096³` BF16 `torch.matmul`):** Retains **`98.6%` (`414.0 / 419.9 TFLOPS`)** during concurrent `16 MB/peer` 4-card `ccu_all_to_all_single` and **`97.0–98.7%` (`407.2–416.0 TFLOPS`)** during concurrent `BF16` hardware `WriteReduce` (`0%` compute-core carving tax).
