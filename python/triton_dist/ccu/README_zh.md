# `triton_dist.ccu`：Ascend A5 零 AIV 占用 IO-Die `CCU` 通信引擎完整使用指南

> **[English Walkthrough (`README.md`)](./README.md)**

`triton_dist.ccu` 将华为昇腾 A5（`Ascend 950DT` 与 `Ascend 950PR`）上独立于计算核之外的 **IO-Die 通信计算单元（`CCU`，Communication Computing Unit）** 与底层 Unified Bus（`UBC_CTP`）直连通道封装为开箱即用的 PyTorch / Triton-Distributed 通信框架。

- **零计算核与片上内存抢占（`0 AIV`、`0 B` UB）：** 在 IO-Die `CCU` 并发跑满全部 Unified Bus 端口（4 卡 `Ascend 950DT` 实测双向带宽高达 **`289.05–296.65 GB/s / 卡`**，最高比原生 `HCCL CCU_SCHED AllToAll` 快 **`3.49×`**）的同时，计算 Die 上的全芯片 Triton / CANN Cube GEMM 可保留 **`97.0%–99.0%` 的满算力（`414 / 420 TFLOPS`）**。
- **零对称内存（`aclshmem` / `UB_MEM`）与编译器重编依赖：** 基于 CANN 原生 `libhcomm.so`（`HcommCcuGetMemToken`）直接操作标准 `torch.npu` 张量，无需预分配对称内存池，也无需重新编译 `triton-ascend` 或 `bishengir-compile`。
- **硬件原生 `BF16` / `FP32` 远端原子归约（`WriteReduce`）：** IO-Die 硬件直接在远端目标地址完成多对一原子 `SUM` 累加（`ccu_reduce_scatter_tensor`、`ccu_all_to_all_reduce`），发送端与接收端均无需任何 AIV 归约核。
- **基于一致性 L2 的 `@triton.jit` ↔ `CCU` 零 D2H 流水信箱（Mailbox）：** 支持在 `@triton.jit` 计算核内通过 `PIPE_MTE3`（`32 B` / `64 B` 对齐向量写）直写一致性 L2，动态发布字节偏移并实时唤醒预启动的 IO-Die `CCU` 旁路任务，全程 `0` D2H 拷贝、`0` Host CPU 阻塞。

---

## 目录
1. [快速拉取与 2 分钟上板验证](#1-快速拉取与-2-分钟上板验证)
2. [硬件架构与适用场景边界（何时用 `CCU` vs 核内 `UB_MEM`）](#2-硬件架构与适用场景边界何时用-ccu-vs-核内-ub_mem)
3. [第 1 级教程：开箱即用 `0-AIV` 多端口集合通信算子](#3-第-1-级教程开箱即用-0-aiv-多端口集合通信算子)
4. [第 2 级教程：双流通算重叠（保留 `98%+` 全芯片 Cube 算力）](#4-第-2-级教程双流通算重叠保留-98-全芯片-cube-算力)
5. [第 3 级教程：`@triton.jit` ↔ `CCU` 一致性 L2 零 D2H 流水信箱](#5-第-3-级教程tritonjit--ccu-一致性-l2-零-d2h-流水信箱)
6. [第 4 级教程：使用 `CcuProgramBuilder` 编写自定义 IO-Die `CCU` 微码程序](#6-第-4-级教程使用-ccuprogrambuilder-编写自定义-io-die-ccu-微码程序)
7. [硬件铁律与避坑指南（编写自定义流水线必读）](#7-硬件铁律与避坑指南编写自定义流水线必读)
8. [代码目录与 `4 × Ascend 950DT` 实测性能汇总](#8-代码目录与-4--ascend-950dt-实测性能汇总)

---

## 1. 快速拉取与 2 分钟上板验证

### 环境配置
在已安装 CANN `9.1+`、`torch_npu` 与 `triton-ascend` 的昇腾 A5（`Ascend 950DT` / `Ascend 950PR`）多卡环境中，从仓库根目录设置 `PYTHONPATH` 即可直接使用：

```bash
git clone https://gitcode.com/Ascend/Triton-distributed-ascend.git
cd Triton-distributed-ascend
export PYTHONPATH=$(pwd)/python
```

### 运行功能校验与性能基准测试（无需手动 CMake 编译）
首次 `import triton_dist.ccu` 时，`triton_dist/ccu/_ext.py` 会自动调用系统编译器将 `csrc/ascend_ccu/ccu_runtime_ext.cpp` JIT 编译到 `~/.cache/triton_dist_ccu/`（内置 `flock` 文件锁，多进程 `torchrun` 并发安全），并通过 `dlopen("libhcomm.so")` 兼容 CANN `9.1.x` 与 `9.2.x`：

```bash
# 1. 2卡与4卡正确性门禁（覆盖全部 5 组核心测试，含 @triton.jit <-> CCU L2 信箱）
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  python/triton_dist/test/ascend/test_ccu_collectives.py

torchrun --standalone --nproc_per_node=4 \
  python/triton_dist/test/ascend/test_ccu_collectives.py

# 2. 4卡多端口带宽（289+ GB/s bidi/card）与全芯片 4096^3 BF16 GEMM 并行重叠基准测试
torchrun --standalone --nproc_per_node=4 \
  python/triton_dist/benchmark/bench_ascend_ccu.py
```

---

## 2. 硬件架构与适用场景边界（何时用 `CCU` vs 核内 `UB_MEM`）

```text
+-------------------------------------------------------------------------+
| Compute Die（计算 Die：32 AIC + 64 AIV 100% 留给计算核！）              |
|  current_stream: 全芯片 @triton.jit / torch.matmul 满核运行             |
|       |                                              ^                  |
|       | (A) Stream Event  或  (B) PIPE_MTE3 64B      | STARS 硬件事件   |
|       v                       一致性 L2 唤醒         | (work.wait())    |
+-------|----------------------------------------------|------------------+
        v                                              |
+-------------------------------------------------------------------------+
| IO Die — 独立 CCU 微码控制器 + 多端口 UBC_CTP 硬件 DMA / 原子归约引擎   |
|  ccu_stream: 16-bit 事件流水化 WriteMem / BF16 & FP32 硬件 WriteReduce  |
|              ---> 3x / 7x Unified Bus 物理链路 @ 最高 296.65 GB/s 双向  |
+-------------------------------------------------------------------------+
```

### 选型边界：什么场景收益最大？

| 业务与负载场景 | 推荐引擎 | 实测结论与物理原因 |
|---|---|---|
| **双流通信-计算并行重叠**（`AllGather + GEMM`、`GEMM + ReduceScatter`、`Shared-Expert / MLA + MoE Dispatch/Combine`、训练 `MoonEP` 权重预取与梯度归约） | **`triton_dist.ccu`（巨大收益）** | 若用副流跑 AIV/UDMA 通信核，会与主流全芯片 GEMM 争抢 AIV/STARS 资源并串行化；而 IO-Die `CCU` 物理独立于计算核，主流 GEMM 可保留 **`97.0%–99.0%` TFLOPS**，通信耗时几乎被计算完全掩盖。 |
| **中大包传输（`>= 128 KB/peer`，如 `M >= 128–256` MoE Prefill/大 Batch 推理、64P 训练前反向、TP/SP Ulysses 通信）** | **`triton_dist.ccu`（`1.5×–3.5×` 加速）** | 16-bit 硬件事件多端口流水可打满 `98.9%` UB 线速（4 卡 `950DT` 双向 **`289–297 GB/s / 卡`**，`0 AIV`），且不受 `aclshmem` 对称内存堆大小限制。 |
| **跨卡归约（TP `ReduceScatter`、MoE Combine `SUM`、副本梯度归约）** | **`triton_dist.ccu`（硬件 `WriteReduce`）** | IO-Die 原生支持 `BF16` 与 `FP32` 远端原子累加，收发两端 `0 AIV` 参与、无需落盘后再起归约 kernel。 |
| **孤立单算子极小包 Decode（如单测 `M <= 64` 的 `82 μs` `MegaMOE` `STAGE=1`，无 Shared-Expert 重叠）** | **保留核内 `UB_MEM` `putmem`** | 在 `M=64` 单算子 `82 μs` 用例中，每段通信仅 `< 131 KB/peer`（核内 `UB_MEM` 仅需 `~5–10 μs`），而 IO-Die `CCU` 存在 `~20–21 μs` 的固定启动/通道同步底噪，单独替换极小包不会加速；但在 `M <= 64` 整层推理中若将 `CCU` Return/Combine 与 **Shared-Expert / MLA** 双流重叠，依然可隐藏 `20–35 μs` 整层时延。 |

---

## 3. 第 1 级教程：开箱即用 `0-AIV` 多端口集合通信算子

直接从 `triton_dist.ccu` 导入即可。`CcuContext.get(group)` 会自动创建 `hccl_op_expansion_mode=6`（`CCU_SCHED`）通信子组、建立到所有对端卡的 `UBC_CTP` 硬件通道，并预注册多端口流水化 `CCU` 微码程序。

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

# 可选显式预热（若不调用，首次执行集合通信时也会自动懒加载）
ctx = CcuContext.get(dist.group.WORLD)

# 1) 等长或变长 AllToAll（0 AIV）
#    性能提示：在循环外复用持久化收发 Buffer，对端 (ptr, mem_token) 句柄会自动缓存在
#    该 Tensor 实例上，热循环内 0 Host 元数据通信开销！
ccu_all_to_all_single(
    output_tensor,
    input_tensor,
    output_split_sizes=out_splits,   # 可选 list[int]；None 表示等长切分
    input_split_sizes=in_splits,     # 可选 list[int]；None 表示等长切分
    include_self=True,               # 若本卡分片已在本地处理，设为 False 走纯跨卡快速网格路径
)

# 2) 零 D2H 动态 MoE AllToAll-V（CCU 直接从 NPU GM 读取字节偏移描述符！）
#    gm_descriptor 形状为 NPU 上的 [3, world_size] int64 张量：
#      第 0 行: 发送缓冲区针对各目标 rank 的起始字节偏移 (src_byte_offset)
#      第 1 行: 目标 rank 接收缓冲区的写入字节偏移 (dst_byte_offset)
#      第 2 行: 发送字节数 nbytes（含本卡槽位在内，凡 nbytes == 0 的通道均由 CCU 硬件自动跳过！）
ccu_all_to_all_v_gm(
    output_tensor,
    input_tensor,
    gm_descriptor=desc_i64_npu,
)

# 3) 多端口 AllGather（0 AIV）
ccu_all_gather_into_tensor(ag_out, local_shard)

# 4) 硬件原生 BF16 / FP32 原子 WriteReduce：ReduceScatter 与 MoE Combine（0 AIV）
#    gemm_partials: [world_size, *shard_shape] (支持 torch.bfloat16 或 torch.float32)
#    rs_out:        [*shard_shape]（由 IO-Die 硬件直接完成跨卡原子累加！）
ccu_reduce_scatter_tensor(rs_out, gemm_partials)
ccu_all_to_all_reduce(combined_out, per_peer_contribs)
```

---

## 4. 第 2 级教程：双流通算重叠（保留 `98%+` 全芯片 Cube 算力）

### 模式 A：手动使用 `async_op=True` + `work.wait()`
所有 `triton_dist.ccu` 集合通信函数均支持 `async_op=True`，返回基于事件池复用的 `CcuWork` 句柄（无每次调用创建 NPU Event 的开销，且不阻塞 Host CPU）：

```python
# 1. 在 ctx.ccu_stream 上提交 0-AIV CCU 通信（自动通过硬件事件等待主流前置写入完成）
work = ccu_all_to_all_single(recv_buf, send_buf, async_op=True)

# 2. 在主流上并发执行全芯片 Triton 算子或 Cube GEMM（全部 32 AIC / 64 AIV 零争抢！）
shared_expert_out = torch.matmul(hidden_states, w_shared)

# 3. 在主流上插入 STARS 硬件事件汇合（Host CPU 零阻塞）
work.wait()
```

### 模式 B：直接调用高层通算重叠封装（`triton_dist.layers.ascend.ccu_gemm_overlap`）
```python
from triton_dist.layers.ascend.ccu_gemm_overlap import (
    ccu_dual_stream_overlap,
    ccu_chunked_allgather_matmul,
    ccu_chunked_matmul_reduce_scatter,
    ccu_moe_shared_expert_overlap,
)

# 1. TP AllGather + GEMM：远端分片 CCU AllGather 与本卡分片 Cube GEMM 并行重叠
y_ag = ccu_chunked_allgather_matmul(x_local, weight, ag_buffer=persistent_ag_buf)

# 2. TP GEMM + 硬件 WriteReduce ReduceScatter 分块流水重叠
y_rs = ccu_chunked_matmul_reduce_scatter(
    x_tp, weight, gemm_buffer=persistent_gemm_buf, rs_output=persistent_rs_buf, num_chunks=2
)

# 3. MoE 共享专家（或 MLA Attention）与 0-AIV CCU Dispatch / Combine 并行重叠
shared_out, routed_recv = ccu_moe_shared_expert_overlap(
    shared_expert_fn=lambda: shared_mlp(x),
    routed_send=dispatch_send_buf,
    routed_recv=dispatch_recv_buf,
    gm_descriptor=gm_desc_i64,   # 等长 AllToAll 可传 None；归约合并可设 combine_reduce=True
)
```

---

## 5. 第 3 级教程：`@triton.jit` ↔ `CCU` 一致性 L2 零 D2H 流水信箱

当 `@triton.jit` 算子在设备端动态产出路由字节数或分块结果，希望**不回退 Python、不做任何 D2H 同步**直接触发 IO-Die `CCU` 跨卡搬运时，使用 `CcuPipelinedMailbox`。

### 工作机制
1. **Host 预启动 `CCU` 环形槽位（Ring Stage）：** 调用 `work = mailbox.prelaunch(stage)`，在 `ctx.ccu_stream` 上启动已注册的 `CCU` 程序；IO-Die `CCU` 在硬件微码循环（`CcuDoWhileBegin` + `CcuLoadGm`）中轮询 64 字节对齐的一致性 L2 唤醒标志位。
2. **主流 `@triton.jit` 核内发布描述符并唤醒 `CCU`：** 计算核将输出写入 `src_tensor` 后，调用 `@triton.jit` 辅助函数 `ccu_publish_ready_value`、`ccu_publish_slice_desc` 和 `ccu_wakeup_stage`，通过 `32 B` / `64 B` 对齐的 `PIPE_MTE3` 向量写直达一致性 L2。
3. **IO-Die `CCU` 亚微秒级唤醒并突发多端口 DMA：** `CCU` 从一致性 L2 感知 `flag == 1` 后立即读取描述符，占用最多 15 个独立硬件事件位（`bit 0..14`）一次性并发打满所有 `UBC_CTP` 通道，并在数据落盘后向对端推送 `64 B` 完成信号行。

### 完整可运行示例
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
    stage_ctrl_ptr,          # mailbox.stage_ctrl(stage) 返回的 int64* 控制区指针
    rank,
    epoch,                   # 单调递增版本号 >= 1
    stage_src_bytes,
    stage_dst_bytes,
    N_PEERS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    SLOT_BYTES: tl.constexpr,
):
    # 1. 通过 PIPE_MTE3 写入 64B 就绪 epoch 缓存行与 32B [src_off, dst_off, nbytes, 0] 切片描述符
    for slot in tl.static_range(0, NUM_SLOTS):
        ccu_publish_ready_value(stage_ctrl_ptr, slot, epoch)
        for pi in tl.static_range(0, N_PEERS):
            slice_idx = slot * N_PEERS + pi
            src_off = stage_src_bytes + slot * SLOT_BYTES
            dst_off = stage_dst_bytes + (rank * NUM_SLOTS + slot) * SLOT_BYTES
            ccu_publish_slice_desc(stage_ctrl_ptr, slice_idx, src_off, dst_off, SLOT_BYTES)

    # 2. 排空前置 PIPE_MTE3 写并置位 64B 一致性 L2 唤醒标志 flag = 1
    ccu_wakeup_stage(stage_ctrl_ptr)

# --- 初始化阶段（执行一次） ---
ctx = CcuContext.get()
NUM_STAGES, NUM_SLOTS, ELEMS_PER_SLOT = 4, 3, 4096   # 3 slots * 3 peers = 9 <= 15 个硬件事件位
SLOT_BYTES = ELEMS_PER_SLOT * 2                      # BF16
STAGE_SRC_ELEMS = NUM_SLOTS * ELEMS_PER_SLOT
STAGE_DST_ELEMS = ctx.world_size * NUM_SLOTS * ELEMS_PER_SLOT

src_buf = torch.zeros(NUM_STAGES * STAGE_SRC_ELEMS, dtype=torch.bfloat16, device=ctx.device)
dst_buf = torch.zeros(NUM_STAGES * STAGE_DST_ELEMS, dtype=torch.bfloat16, device=ctx.device)
mailbox = CcuPipelinedMailbox(ctx, src_buf, dst_buf, num_local_slots=NUM_SLOTS, num_stages=NUM_STAGES)

# 【关键铁律】：调用 mailbox.prelaunch() 前必须先预热一次 @triton.jit kernel！
# 避免 CCU 已在硬件流上自旋等待时，Python 主线程因首次 Triton JIT 编译阻塞数秒而触发 507015 超时。
dummy_ctrl = torch.zeros(136, dtype=torch.int64, device=ctx.device)
producer_kernel[(STAGE_SRC_ELEMS // 256,)](src_buf, 0, 0, STAGE_SRC_ELEMS, 256)
trigger_ccu_epilogue_kernel[(1,)](dummy_ctrl, ctx.rank, 1, 0, 0, ctx.n_peers, NUM_SLOTS, SLOT_BYTES)
torch.npu.synchronize()

# --- 稳态热循环（全程 0 D2H、0 Host 阻塞） ---
for step in range(12):
    stage = step % NUM_STAGES
    epoch = step + 1

    # 1. 在 ccu_stream 上预启动自旋等待的 IO-Die CCU 旁路任务
    work = mailbox.prelaunch(stage)

    # 2. 主流 @triton.jit 产出数据并通过一致性 L2 直接唤醒 CCU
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

    # 3. 在主流汇合 CCU 完成事件（也可在 wait() 前插入无依赖的 Shared-Expert / MLA GEMM 并行重叠！）
    work.wait()
```

*(注：下游消费端 `@triton.jit` 算子也可直接在核内调用 `ccu_wait_slot_ready(mailbox.stage_ready(stage), owner_rank, slot, epoch, NUM_SLOTS)` 按槽位轮询对端数据到达。)*

---

## 6. 第 4 级教程：使用 `CcuProgramBuilder` 编写自定义 IO-Die `CCU` 微码程序

当你需要定制全新的通信拓扑（如自定义专家蝶形交换、多步 Ring 归约等）时，可通过 `ctx.register_program(name, build_fn)` 直接编排 IO-Die `CCU` 微码指令序列：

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
    # 声明 ctx.launch(kernel_id, [...]) 传入的运行时标量参数
    src_ptr, src_tok, dst_ptr, dst_tok, nbytes = b.args(5)
    ev = b.event()

    # 写入远端内存前先做跨卡硬件通道握手同步
    b.barrier_all(ctx.channels, slot=6)

    loc = b.local_addr(src_tok)
    rem = b.remote_addr(dst_tok)
    b.set_addr(loc, src_ptr)
    b.set_addr(rem, dst_ptr)

    # 通过通道 0 ((rank + 1) % world_size) 发起远端 BF16 硬件原子 SUM 归约写
    # 【注意】：write_reduce 的长度参数必须是字节数 (nbytes)，不是元素个数！
    mask = b.write_reduce(
        ctx.channels[0], rem, loc, nbytes, CCU_DTYPE_BF16, CCU_REDUCE_SUM, ev, bit_index=0
    )
    b.wait_event(ev, mask)

    # 确保所有对端的远端归约落盘后再允许下游读取 dst
    b.barrier_all(ctx.channels, slot=7)

kernel_id = ctx.register_program("custom_ring_bf16_sum", build_custom_ring_push)

# 分配张量并交换一次 (ptr, mem_token)（自动缓存于 Tensor 对象上）
src = torch.ones(65536, dtype=torch.bfloat16, device=ctx.device)
dst = torch.zeros(65536, dtype=torch.bfloat16, device=ctx.device)
src_handles = ctx.exchange_tensor_handles(src)
dst_handles = ctx.exchange_tensor_handles(dst)

my_src_ptr, my_src_tok = src_handles[ctx.rank]
next_peer = ctx.ordered_peers[0]
peer_dst_ptr, peer_dst_tok = dst_handles[next_peer]

# 与当前计算流保持严格流序的 CCU 启动
caller_stream = torch.npu.current_stream()
ctx.sync_entry_stream(caller_stream)
ctx.launch(kernel_id, [my_src_ptr, my_src_tok, peer_dst_ptr, peer_dst_tok, src.numel() * 2])
ctx.record_completion(caller_stream, async_op=False)
```

---

## 7. 硬件铁律与避坑指南（编写自定义流水线必读）

1. **在 `mailbox.prelaunch()` 之前必须先预热 `@triton.jit` 算子：**
   一旦 `HcommCcuKernelLaunch` 将包含 `spin_wait_l2_flag` 自旋等待的 `CCU` 任务提交到 `ccu_stream`，CANN 硬件看门狗即开始计时。若此时 Python 首次触发未命中的 Triton JIT 编译并阻塞数秒，必然触发 CANN 错误码 `507015`（设备任务超时）。请务必在初始化阶段先跑一次预热编译。
2. **热循环内尽量复用持久化 Workspace Tensor（零 Host 通信快路径）：**
   `ctx.exchange_tensor_handles(tensor)` 会将对端句柄直接绑定在存活的 `torch.Tensor` Python 对象上（而非按裸指针地址做全局字典缓存——否则 `NPUCachingAllocator` 在不同卡上以不同顺序复用已释放地址时会产生脏指针碰撞）。复用持久化 Buffer 后，第 2 步起完全没有 Host `all_gather_object` 开销。
3. **`b.write_reduce(...)` 的长度参数是字节数（`nbytes`），而非元素个数：**
   昇腾 A5 底层 `CcuWriteMemToMemReduce` 严格按**字节长度**（`numel * element_size()`）解析传输大小。目前 A5 IO-Die 硬件原生支持 `BF16`（`CCU_DTYPE_BF16 = 11`）和 `FP32`（`CCU_DTYPE_FP32 = 4`）的 `CCU_REDUCE_SUM`。
4. **多端口 / 多切片并发必须分配独立的事件位 `0..15` 并一次性 `wait_event`：**
   切勿每发一个切片就调一次 `wait_event`（每次串行排空约增加 `~5 μs` 控制开销）。应为并发切片依次分配 `bit_index = 0..15`，累加掩码 `mask |= b.write_mem(..., bit_index=i)`，最后调用一次 `b.wait_event(ev, mask)` 才能同时跑满所有 Unified Bus 端口。
5. **`@triton.jit` 向 `CCU` 写唤醒标志与描述符必须走 `PIPE_MTE3` 向量写：**
   Triton 核内的标量写（`tl.store(ptr, scalar)`）在昇腾上会降级到 `PIPE_S`，停留在 AIV 标量 DCache 中，IO-Die `CCU` 无法及时看到更新。请始终使用 `triton_dist.ccu.mailbox` 中的 `ccu_publish_slice_desc`、`ccu_publish_ready_value` 与 `ccu_wakeup_stage`（强制走 `32 B` / `64 B` `PIPE_MTE3` `copy_ub_to_gm` 直写一致性 L2）。
6. **始终通过 `ctx.launch(...)` 提交 `CCU` 任务以保证与 `torch_npu` 异步队列保序：**
   默认 `TASK_QUEUE_ENABLE=1` 下，`torch_npu` 的常规算子（`copy_`、`Event.record`、`Stream.wait_event`）由后台 C++ 异步线程下发，而 `HcommCcuKernelLaunch` 从 Python 主线程直接下发到底层 CANN Stream。`ctx.launch(...)` 内部会自动调用 `torch_npu._C._npu_getCurrentRawStream`（对应 `THNPModule_getCurrentRawStream` → `c10_npu::getCurrentNPUStream`，在返回底层 `aclrtStream` 前显式执行 `NPUQueue::EmptyTaskQueue` 排空 Host 异步队列，且不阻塞 NPU 设备流执行），避免乱序竞态。

---

## 8. 代码目录与 `4 × Ascend 950DT` 实测性能汇总

### 核心文件说明
| 文件路径 | 功能职责 |
|---|---|
| `csrc/ascend_ccu/ccu_runtime_ext.cpp` | C++17 `dlopen("libhcomm.so")` 动态加载器（兼容 CANN `9.1` & `9.2`）、`496 B` `UBC_CTP` 通道构建、`(ptr, nbytes)` 内存 Token 缓存、`< 1.5 μs` `HcommCcuKernelLaunch` |
| `python/triton_dist/ccu/_ext.py` | 基于 `flock` 并发保护的自动 JIT C++ 扩展构建与加载器（`~/.cache/triton_dist_ccu/`） |
| `python/triton_dist/ccu/program.py` | `CcuProgramBuilder` 微码构建 DSL（`write_mem`、字节寻址 `write_reduce`、16-bit 事件掩码、`spin_wait_l2_flag`） |
| `python/triton_dist/ccu/context.py` | 每通信组单例 `CcuContext`（`hccl_op_expansion_mode=6` 子组、`UBC_CTP` 通道、NPU 事件池、Tensor 绑定句柄缓存、预注册多端口微码） |
| `python/triton_dist/ccu/collectives.py` | `ccu_all_to_all_single`、零 D2H `ccu_all_to_all_v_gm`、`ccu_all_gather_into_tensor`、硬件 `BF16`/`FP32` `WriteReduce` `ccu_reduce_scatter_tensor` 与 `ccu_all_to_all_reduce` |
| `python/triton_dist/ccu/mailbox.py` | `CcuPipelinedMailbox` 及 `@triton.jit` 一致性 L2 `PIPE_MTE3` 辅助函数 |
| `python/triton_dist/layers/ascend/ccu_gemm_overlap.py` | `ccu_dual_stream_overlap`、`ccu_chunked_allgather_matmul`、`ccu_chunked_matmul_reduce_scatter`、`ccu_moe_shared_expert_overlap` |
| `python/triton_dist/test/ascend/test_ccu_collectives.py` | 2 卡与 4 卡端到端正确性验证套件（覆盖全部 `5/5` 组测试） |
| `python/triton_dist/benchmark/bench_ascend_ccu.py` | 我们编写的多端口带宽扫描与全芯片 `4096³` BF16 Cube GEMM 通算重叠基准测试脚本 |

### `4 × Ascend 950DT`（全互联 `UB` Mesh，`0 AIV`，`CANN 9.1.0`）实测数据
- **3 端口全互联网格吞吐（`0 AIV`）：** 单卡单向高达 **`148.33 GB/s`** / **单卡双向高达 `289.05–296.65 GB/s`**（4 卡聚合 **`1.187 TB/s`** = **`3 × 400G` 物理线速的 `98.9%`**，最高比原生 `HCCL CCU_SCHED AllToAll` 快 **`3.49×`**）。
- **硬件原生 `BF16` 原子 `WriteReduce`（`0 AIV`）：** `786 KB/peer`（`2.36 MB/rank`）仅需 **`21.26 μs`（`222 GB/s` 双向）**，`16 MB/peer`（`48 MB/rank` 跨卡原子累加）达 **`289+ GB/s` 双向线速**（`346.6 μs`）。
- **全芯片 Cube GEMM 并行重叠（`24 × 4096³` BF16 `torch.matmul`）：** 单独运行算力为 `419.9 TFLOPS`（`7.85 ms`）；并发传输 `16 MB/peer`（`48 MB/卡`）`ccu_all_to_all_single` 时算力达 **`414.0 TFLOPS`（保留 `98.6%` 算力，`48 MB` 跨卡通信仅暴露 `0.12 ms`）**；并发执行 `16 MB/peer` `BF16` 硬件 `WriteReduce` 时算力达 **`407.2–416.0 TFLOPS`（保留 `97.0%–98.7%` 算力）**。
