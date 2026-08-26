# Triton-Dist 架构、昇腾适配、并行模式与 MoE 实现

> 本文基于社区仓代码版本 `8260bc34398c` 整理。重点回答四个问题：
>
> 1. `triton_dist` 各目录做什么，哪些逻辑可复用，昇腾需要适配什么？
> 2. 当前支持哪些并行模式、模型和 Kernel，代码在哪里？
> 3. 通用 Mega Runtime 当前覆盖哪些模型？
> 4. MoE 当前如何实现，应该使用通用 Mega Runtime 还是专用融合算子？

## 1. 总体结论

- `triton_dist` 不是单纯的 Kernel 集合，而是由分布式语言原语、通信/计算 Kernel、模型 Layer、E2E 模型、测试工具和 Mega Runtime 组成的完整软件栈。
- 当前明确实现了 **TP、EP、SP 和 PP**。DP/CP 没有独立的 Layer 或 E2E 实现，不应算作当前已落地能力。
- 普通 E2E 模型支持 Dense LLM 和 Qwen3 MoE；通用 `mega_triton_kernel` 当前只落地了 **Qwen3 Dense 的 TP decode**。
- 社区中的“Mega”有两种不同含义：
  - **通用 MegaTritonKernel Runtime**：Task Graph、Scheduler、Scoreboard 和代码生成框架，位于 `mega_triton_kernel/`。
  - **专用 Mega-EP 融合算子**：将 `dispatch + GroupGEMM`、`GroupGEMM + combine` 各自融合成专用 Megakernel，位于 `kernels/nvidia/ep_all2all_fused.py`。
- 当前 NVIDIA EP MoE 优化路径已经走专用 Mega-EP 融合算子；尚未把 Router、TopK、Dispatch、Expert 和 Combine 接入通用 Mega Runtime。
- 对昇腾而言，模型拓扑、任务图和接口可以复用；Kernel、通信后端、内存/同步机制、运行时和性能调度必须适配。

## 2. `triton_dist` 目录及调用关系

### 2.1 总体调用关系

```text
模型与 Benchmark
models/  benchmark/
        │
        ▼
模型层与 PyTorch 接口
layers/  function/
        │
        ▼
通信/计算 Kernel
kernels/
        │
        ▼
Triton-Dist 语言原语与 JIT
language/  jit.py

mega_triton_kernel/ 是一条并行的 Task Graph + persistent kernel 路线
```

### 2.2 目录职责与昇腾适配边界

| 目录/文件 | 当前作用 | 通用程度 | 昇腾适配工作 |
|---|---|---|---|
| [`language/`](../python/triton_dist/language/) | `rank`、`num_ranks`、`symm_at`、`wait/notify`、SIMT、Shared Memory、TMA 等语言扩展 | 接口和语义可复用 | 对接 ACLSHMEM/HCCL；补齐 NPU 上的内存、同步和 lowering |
| [`kernels/`](../python/triton_dist/kernels/) | AllGather、AllReduce、AllToAll、GEMM、Grouped GEMM、Attention 及通信计算融合 | 算法可参考，设备实现不通用 | 新增 `kernels/ascend/`，按 AICore、Cube/Vector、GM/L1/UB、MTE 流水重写 |
| [`layers/`](../python/triton_dist/layers/) | 管理权重切分、通信 buffer、stream、上下文，并组合 Kernel | 类结构可参考 | 新增 `layers/ascend/`；替换 NVSHMEM、CUDA Stream/Event 和 NVIDIA Kernel |
| [`function/`](../python/triton_dist/function/) | 面向 PyTorch 的高层算子接口，当前主要是 fused EP MoE | API 可复用 | 新增 `function/ascend/`，接入昇腾 EP Layer 与前后向实现 |
| [`models/`](../python/triton_dist/models/) | Dense LLM、Qwen3 MoE、KV Cache、推理 Engine | 模型拓扑可复用 | 替换 `.cuda()`、CUDA Graph、NVIDIA Layer；增加 NPU/HCCL 初始化 |
| [`benchmark/`](../python/triton_dist/benchmark/) | TP Attention、TP MLP、AllGather+GEMM、PP 性能入口 | shape 和对比流程可复用 | 使用 NPU Event；替换 NCCL/CUDA 设备管理和计时 |
| [`test/`](../python/triton_dist/test/) | 各平台正确性、性能和压力测试 | Reference 和断言可复用 | 新增对应的 Ascend Kernel/Layer/E2E 测试 |
| [`tools/`](../python/triton_dist/tools/) | AOT 编译、Runtime、Profiler、调优 | 上层流程部分可复用 | 编译链改为 TA/NPUIR/CANN；Runtime 改为 ACL；Profiler 改为 msprof/NPU 工具 |
| [`jit.py`](../python/triton_dist/jit.py) | Triton-Dist JIT、SHMEM 外部库和模块初始化 | 框架可复用 | 完善 Ascend kernel-module 初始化、链接和缓存逻辑 |
| `autotuner.py`、`tune.py` | 配置搜索与自动调优 | 搜索框架可复用 | 搜索空间改为 NPU 合法的 tiling、core 数、stage 和流水参数 |
| `nv_utils.py`、`tma_utils.py` | NVIDIA/NVLink/TMA 专用工具 | 不通用 | 不直接移植；新增 Ascend/NPU 工具层 |
| [`mega_triton_kernel/`](../python/triton_dist/mega_triton_kernel/) | Task Graph、Scheduler、Scoreboard、persistent Mega Kernel | 图和 Task 抽象可复用 | Device Kernel、CodeGen、AICore 调度、内存和同步需要系统性适配 |

### 2.3 社区仓已有的昇腾基础

当前代码并非完全没有昇腾支持，已有两层基础：

1. [`language/extra/ascend/`](../python/triton_dist/language/extra/ascend/) 已封装 ACLSHMEM device API，包括：
   - `my_pe`、`n_pes`；
   - `getmem/putmem`；
   - `putmem_signal`；
   - `signal_wait_until`；
   - `barrier`、`quiet`、`fence`。
2. [`test/ascend/`](../python/triton_dist/test/ascend/) 已验证一部分底层原语：
   - `rank/num_ranks`；
   - `symm_at`；
   - `put/get`；
   - `signal`；
   - `wait/notify`；
   - `barrier`。

但当前目录中没有 `kernels/ascend/`、`layers/ascend/` 和 `function/ascend/`。因此现状是：

```text
底层通信语言原语：已有基础
TP/EP/SP/PP 高性能 Kernel：尚未接入
模型 Layer 与 E2E：尚未接入
通用 Mega Runtime：尚未接入
```

### 2.4 建议的昇腾目录结构与适配顺序

```text
triton_dist/
├─ kernels/ascend/       # 通信、GEMM、MoE、Attention Kernel
├─ layers/ascend/        # TP/EP/SP/PP Layer
├─ function/ascend/      # PyTorch-facing fused MoE API
└─ mega_triton_kernel/
   ├─ core/              # 尽量复用 Graph/Task 抽象
   ├─ tasks/             # 复用接口，增加 NPU config
   └─ kernels/ascend/    # AICore 上的 Task 实现
```

建议按以下顺序推进：

1. 固化 ACLSHMEM 原语和多卡测试。
2. 先实现独立通信 Kernel：AllGather、ReduceScatter、AllReduce、AllToAll。
3. 实现 GEMM + 通信融合，打通 TP MLP/Attention。
4. 实现标准 EP MoE，再实现专用 Mega-EP 融合。
5. 最后适配通用 Mega Runtime；先跑单算子和单层，再跑完整 Dense 模型。

## 3. 当前支持的并行模式

### 3.1 能力总表

下表列出当前功能最完整、最容易追踪的 NVIDIA 主路径。AMD 已实现其中一部分，昇腾目前只到基础原语层。

| 并行模式 | 数据/权重如何切分 | 当前主要实现 | 关键 Kernel | 验证入口 |
|---|---|---|---|---|
| TP：Tensor Parallel | Linear/Attention/MoE 权重沿输出或输入维切分 | [`tp_attn.py`](../python/triton_dist/layers/nvidia/tp_attn.py)、[`tp_mlp.py`](../python/triton_dist/layers/nvidia/tp_mlp.py)、[`tp_moe.py`](../python/triton_dist/layers/nvidia/tp_moe.py) | [`allgather_gemm.py`](../python/triton_dist/kernels/nvidia/allgather_gemm.py)、[`gemm_reduce_scatter.py`](../python/triton_dist/kernels/nvidia/gemm_reduce_scatter.py)、[`gemm_allreduce.py`](../python/triton_dist/kernels/nvidia/gemm_allreduce.py)、`allgather_group_gemm.py`、`moe_reduce_rs.py` | `test_tp_attn.py`、`test_tp_mlp.py`、`test_tp_moe.py`、`test_tp_e2e.py` |
| EP：Expert Parallel | 每个 rank 只保存一部分完整专家；token 发往专家所在 rank | [`ep_moe.py`](../python/triton_dist/layers/nvidia/ep_moe.py)、[`ep_a2a_layer.py`](../python/triton_dist/layers/nvidia/ep_a2a_layer.py)、[`ep_a2a_fused_layer.py`](../python/triton_dist/layers/nvidia/ep_a2a_fused_layer.py) | [`ep_a2a.py`](../python/triton_dist/kernels/nvidia/ep_a2a.py)、`low_latency_all_to_all_v2.py`、[`ep_all2all_fused.py`](../python/triton_dist/kernels/nvidia/ep_all2all_fused.py)、`group_gemm.py` | `test_ep_a2a.py`、`test_ep_ll_a2a.py`、`test_ep_moe.py`、`test_ep_moe_fused.py` |
| SP：Sequence Parallel | Sequence/token 维度分到不同 rank；Attention 前后交换 head/sequence 数据 | [`ulysses_sp_a2a_layer.py`](../python/triton_dist/layers/nvidia/ulysses_sp_a2a_layer.py)、[`sp_flash_decode_layer.py`](../python/triton_dist/layers/nvidia/sp_flash_decode_layer.py) | `sp_ag_attention_intra_node.py`、`sp_ag_attention_inter_node.py`、`sp_ulysess_qkv_gemm_all2all.py`、`sp_ulysess_o_all2all_gemm.py` | `test_sp_*`、`test_ulysses_sp_*` |
| PP：Pipeline Parallel | 不同 Decoder 层放在不同 rank/stage，stage 间传 hidden states | [`pp_block.py`](../python/triton_dist/layers/nvidia/pp_block.py) | [`p2p.py`](../python/triton_dist/kernels/nvidia/p2p.py) 及 SHMEM put/get/signal | `test_pp.py`、`test_pp_block.py`、[`bench_pp.py`](../python/triton_dist/benchmark/bench_pp.py) |

当前源码没有独立 DP/CP Layer 和对应 E2E 入口。`torch.distributed` 可以在外部组织 DP，但它不属于本仓当前专门优化的并行 Kernel。

平台覆盖范围不要混淆：

| 平台 | 当前源码覆盖 |
|---|---|
| NVIDIA | TP、EP、SP、PP、Dense/Qwen3 MoE E2E、通用 Mega Runtime、专用 Mega-EP |
| AMD | Dense TP Attention/MLP、标准/低延迟 EP A2A、专用 fused EP MoE；Qwen3 MoE E2E 仍标记为 TODO |
| MetaX | 部分通信与融合 Kernel/测试，不是本文主线 |
| Ascend | ACLSHMEM 语言封装和基础原语测试；尚无 TP/EP/SP/PP Layer 与 E2E |

### 3.2 TP 的三种主要流水

Dense TP Attention/MLP 提供三类实现：

```text
AG + GEMM  → GEMM + RS
独立 GEMM  → AllReduce
GEMM + AllReduce 融合
```

- `ag_rs`：用 AllGather+GEMM 与 GEMM+ReduceScatter 做细粒度重叠。
- `allreduce`：计算后执行独立 AllReduce。
- `gemm_ar`：GEMM 与 AllReduce 融合。

Benchmark 入口：

- [`bench_tp_attn.py`](../python/triton_dist/benchmark/bench_tp_attn.py)
- [`bench_tp_mlp.py`](../python/triton_dist/benchmark/bench_tp_mlp.py)
- [`bench_allgather_gemm.py`](../python/triton_dist/benchmark/bench_allgather_gemm.py)

### 3.3 模型支持

模型选择入口是 [`models/__init__.py`](../python/triton_dist/models/__init__.py) 中的 `AutoLLM.model_mapping`。

| 模型类别 | 当前明确映射的模型 | 并行能力 | 平台/状态 | 实现位置 |
|---|---|---|---|---|
| Dense | Qwen3-0.6B/8B/14B/32B、Llama-3-70B、Seed-OSS-36B-Instruct | TP | NVIDIA、AMD | [`models/dense.py`](../python/triton_dist/models/dense.py) |
| MoE | Qwen3-30B-A3B、Qwen3-235B-A22B | TP MoE 或 EP MoE | 当前 E2E 为 NVIDIA | [`models/qwen_moe.py`](../python/triton_dist/models/qwen_moe.py) |
| 通用 Mega Runtime 模型 | 文档和测试覆盖 Qwen3-8B/32B Dense decode | TP Mega Kernel | 当前为 NVIDIA/CUDA | [`mega_triton_kernel/models/dense.py`](../python/triton_dist/mega_triton_kernel/models/dense.py) |

`Qwen3MoE` 通过环境变量 `EP_MOE` 选择：

```text
EP_MOE=0：TP_MoE
EP_MOE=1：EP_MoE
```

当前没有完整 DeepSeek 模型的 E2E 映射，也没有 DeepSeek Mega Runtime 模型。

## 4. 通用 Mega Runtime 当前管理哪些模型

### 4.1 Runtime 组成

[`mega_triton_kernel/`](../python/triton_dist/mega_triton_kernel/) 内部结构如下：

```text
models/       模型和 Layer 组图
tasks/        Task、tiling、输入输出区域和依赖描述
core/         Graph、Scheduler、Scoreboard、Registry、CodeGenerator
kernels/      每种 Task 对应的 Triton device 实现
test/         单算子、单层和完整模型测试
```

执行过程：

```text
ModelBuilder.make_xxx()
    → 生成 Task 和依赖图
    → Scheduler 建立任务队列
    → CodeGenerator 生成 persistent Mega Kernel
    → builder.run() 启动一次
    → 常驻 SM 动态领取 Task，检查 Scoreboard，执行并释放依赖
```

### 4.2 已有 Task

[`models/model_builder.py`](../python/triton_dist/mega_triton_kernel/models/model_builder.py) 当前可生成：

- Linear：FC1、FC2、QKV projection、O projection、LM Head；
- RMSNorm、Q/K Norm、RoPE、KV Cache 更新；
- SiLU/Mul；
- Add/Residual；
- Flash Attention、Flash Decode；
- AllReduce、Barrier；
- Weight Prefetch。

当前没有通用 MoE 所需的完整 Task：

- Router/TopK Task；
- 动态 token sort/dispatch Task；
- 按运行时 token 数构造的 Grouped GEMM Task；
- EP AllToAll dispatch/combine Task；
- TopK weighted combine Task。

### 4.3 当前模型范围

通用 Mega Runtime 当前落地的是 **Qwen3 Dense TP decode**：

- 完整模型组装：[`mega_triton_kernel/models/dense.py`](../python/triton_dist/mega_triton_kernel/models/dense.py)
- TP Attention：[`models/layers/tp_attn.py`](../python/triton_dist/mega_triton_kernel/models/layers/tp_attn.py)
- TP MLP：[`models/layers/tp_mlp.py`](../python/triton_dist/mega_triton_kernel/models/layers/tp_mlp.py)
- 正确性测试：[`test/models/test_qwen3.py`](../python/triton_dist/mega_triton_kernel/test/models/test_qwen3.py)
- 性能测试：[`test/models/bench_qwen3.py`](../python/triton_dist/mega_triton_kernel/test/models/bench_qwen3.py)

源码明确限制 `seq_len == 1`，所以目前是 decode 路线，不是完整 prefill Mega Kernel。

`DenseModel.build_fwd()` 将所有 Decoder 层加入一个 Builder。一次 `builder.run()` 可以执行该 decode step 的多层任务图；所有任务完成后 persistent kernel 退出。生成下一个 token 时仍需再次 launch。

## 5. MoE 当前如何实现

### 5.1 MoE 的基本数据流

```text
hidden_states [tokens, hidden]
        │
        ├─ Router Linear + Softmax
        ├─ TopK：为每个 token 选择专家和权重
        ├─ Dispatch：按专家重新排列/跨 rank 发送 token
        ├─ Expert FC1：Gate projection + Up projection
        ├─ SiLU(gate) × up
        ├─ Expert FC2：Down projection
        ├─ Combine：恢复 token 顺序并做 TopK 加权求和
        └─ 输出 [tokens, hidden]
```

Router 和 TopK 在 [`tp_moe.py`](../python/triton_dist/layers/nvidia/tp_moe.py) 与 [`ep_moe.py`](../python/triton_dist/layers/nvidia/ep_moe.py) 中仍由 PyTorch 操作完成；性能优化重点在 token dispatch/combine、Grouped GEMM 和通信计算重叠。

### 5.2 TP MoE

TP MoE 的特点：

- 每个 rank 都保留所有专家，但每个专家的 FFN 中间维度被 TP 切分；
- Router 权重完整复制；
- rank 间收集 token/TopK 信息；
- `AllGather + Grouped GEMM` 完成 FC1；
- `Grouped GEMM + ReduceScatter` 完成 FC2 与结果归并。

关键实现：

- Layer：[`layers/nvidia/tp_moe.py`](../python/triton_dist/layers/nvidia/tp_moe.py)
- AG+Grouped GEMM：[`kernels/nvidia/allgather_group_gemm.py`](../python/triton_dist/kernels/nvidia/allgather_group_gemm.py)
- MoE ReduceScatter：[`kernels/nvidia/moe_reduce_rs.py`](../python/triton_dist/kernels/nvidia/moe_reduce_rs.py)

优点是没有 token 按专家跨卡迁移的复杂性；缺点是每张卡都要保存所有专家的切片，通信量和 TP 归并成本较高。

### 5.3 EP MoE

EP MoE 的特点：

- 每个 rank 只保存 `num_experts / world_size` 个完整专家；
- Router 得到 TopK expert ID；
- Dispatch AllToAll 将 token 发送到专家所在 rank；
- 本地专家执行 Grouped GEMM；
- Combine AllToAll 将结果送回原 rank；
- 原 rank 恢复顺序并做 TopK 加权求和。

标准逻辑可在 [`layers/nvidia/ep_moe.py`](../python/triton_dist/layers/nvidia/ep_moe.py) 的 `torch_fwd()` 中直接看到。优化路径 `dist_triton_fwd()` 调用 [`function/nvidia/ep_moe_fused.py`](../python/triton_dist/function/nvidia/ep_moe_fused.py)。

### 5.4 当前 Mega-EP 融合算子

当前优化路径不是把整个 MoE 接入通用 `ModelBuilder`，而是使用专用 Mega-EP Kernel：

```text
Router + TopK                         # 仍在融合 Kernel 外
    ↓
Mega Kernel 1：Dispatch + Expert FC1 Grouped GEMM
    ↓
SiLU/Mul                             # 当前是单独实现
    ↓
Mega Kernel 2：Expert FC2 Grouped GEMM + Combine
```

关键代码：

- PyTorch 接口：[`function/nvidia/ep_moe_fused.py`](../python/triton_dist/function/nvidia/ep_moe_fused.py)
- Buffer 与高层封装：[`layers/nvidia/ep_a2a_fused_layer.py`](../python/triton_dist/layers/nvidia/ep_a2a_fused_layer.py)
- Triton Kernel：[`kernels/nvidia/ep_all2all_fused.py`](../python/triton_dist/kernels/nvidia/ep_all2all_fused.py)

专用 Kernel 内部的核心优化：

- 原子 Task Queue，SM 动态领取 dispatch/GEMM/combine 任务；
- token 按目标 rank 和 expert 排序；
- 相同 token 命中同一 rank 的多个专家时只发送一次；
- 两阶段 dispatch：部分 SM 负责通信，tail SM 负责本地拷贝和通知；
- 每个专家/每个 token block 的细粒度 barrier；
- dispatch 尚未全部结束时，已就绪专家即可启动 Grouped GEMM；
- `fuse_scatter` 模式交叠 Grouped GEMM、scatter 和 TopK reduce。

当前 NVIDIA 实现明确针对单节点 EP，`world_size == local_world_size`。它依赖 NVSHMEM、GPU SM、warp 和 CUDA 内存模型。

AMD 也提供了对应的独立实现：

- [`function/amd/ep_moe_fused.py`](../python/triton_dist/function/amd/ep_moe_fused.py)
- [`layers/amd/ep_a2a_fused_layer.py`](../python/triton_dist/layers/amd/ep_a2a_fused_layer.py)
- [`kernels/amd/ep_all2all_fused.py`](../python/triton_dist/kernels/amd/ep_all2all_fused.py)

这说明专用 Mega-EP 的算法结构可以跨平台复用，但 NVIDIA 与 AMD 仍分别维护设备端实现；它并不是写一份 Kernel 就能自动跨硬件运行。

## 6. 通用 Mega Runtime 与专用 MoE 融合算子的利弊

### 6.1 两条路线不是同一个实现

| 项目 | 通用 `mega_triton_kernel` | 专用 Mega-EP 融合算子 |
|---|---|---|
| 位置 | `mega_triton_kernel/` | `kernels/nvidia/ep_all2all_fused.py` 等 |
| 目标 | 任意模型 Task Graph | 固定 EP MoE 数据流 |
| 调度 | 通用 Task Queue + Scoreboard | 专门设计的 dispatch/GEMM/combine 原子任务队列 |
| Tiling | 不同 Task 独立描述 | 围绕 token、expert 和 Grouped GEMM 深度定制 |
| 中间数据 | Task 间通常经 HBM/L2 | 能在专用 buffer 中更紧密地流水和复用 |
| 动态路由 | 当前缺失，需要新增 Task 和动态图能力 | 已针对动态 token/expert 数实现 |
| 当前模型 | Qwen3 Dense TP decode | NVIDIA Qwen3 MoE EP 子层；AMD 有算子级实现 |
| 性能上限 | 通用性更好，但调度和中间数据成本更高 | 专用性强，局部性能上限更高 |
| 开发维护 | 新增 Task 后可复用到多个模型 | 每个硬件和 MoE 变体需要大量定制 |
| 昇腾适配 | 需要先适配整个 Runtime/CodeGen/Task Kernel | 范围较小，但要重写 AICore 通信计算流水 |

### 6.2 通用 Mega Runtime 的优势与代价

优势：

- 能将多个 Decoder 层和不同类型算子放入同一任务图；
- Task 可使用不同 tiling；
- Runtime 能在空闲计算单元上动态调度 ready task；
- 适合跨算子、跨层和通信计算的全局调度。

代价：

- Task Queue、Scoreboard 和依赖检查有设备端开销；
- Task 间中间结果通常仍经 HBM/L2；
- 整个 Mega Kernel 共享一部分 launch/resource 配置；
- 动态 MoE 的任务数量和 shape 依赖 Router 结果，图构建更复杂；
- 当前没有 MoE/EP Task，不能直接运行 DeepSeek/Qwen3 MoE Mega 模型。

### 6.3 专用融合算子的优势与代价

优势：

- 可围绕固定数据流精确设计 buffer、barrier、SM/AICore 分工；
- dispatch 子块一旦就绪即可启动对应 Expert GEMM；
- 能减少 kernel launch、中间结果读写和全局同步；
- 当前已经解决 token sorting、token saving 和专家负载不均衡问题。

代价：

- 代码与 NVIDIA SM、warp、NVSHMEM 和拓扑强绑定；
- 适配新硬件时接近重新设计；
- 当前只融合 MoE 的局部阶段，不是完整 Decoder Block 或完整模型 Mega Kernel；
- Router、TopK、SiLU/Mul 等阶段仍可能产生独立 launch；
- 模型或 shape 改变后需要重新调优专用流水。

### 6.4 对昇腾 MoE 的建议

短期优先选择 **专用融合算子**，长期再接入通用 Mega Runtime：

1. 先实现标准 EP：`Router/TopK → AllToAll Dispatch → Grouped GEMM → Combine`，建立正确性和性能基线。
2. 在 AICore 上实现 `Dispatch + FC1` 与 `FC2 + Combine` 的专用融合，围绕 Cube/Vector 分工、GM/L2/L1/UB 和事件同步优化流水。
3. 保持上层接口与 `function/ep_moe_fused.py` 一致，使 Qwen3 MoE E2E 能先运行。
4. 等 Ascend Mega Runtime 的 Task Graph、CodeGen 和 persistent AICore 调度稳定后，再把 Router、Dispatch、Grouped GEMM、Combine 抽象成通用 Task。

这个顺序的原因是：当前通用 Mega Runtime 本身尚无 MoE Task，直接从完整 MoE Mega 模型开始会同时引入 Runtime 适配、动态路由和高性能 Grouped GEMM 三类变量，不利于定位问题。专用融合算子范围更小，能够先验证昇腾上的实际收益。

## 7. 源码导航

| 目标 | 入口 |
|---|---|
| 平台选择和通用工具 | [`utils.py`](../python/triton_dist/utils.py) |
| Triton-Dist JIT | [`jit.py`](../python/triton_dist/jit.py) |
| 昇腾 ACLSHMEM device API | [`language/extra/ascend/libaclshmem_device.py`](../python/triton_dist/language/extra/ascend/libaclshmem_device.py) |
| 昇腾基础原语测试 | [`test/ascend/`](../python/triton_dist/test/ascend/) |
| Dense E2E 模型 | [`models/dense.py`](../python/triton_dist/models/dense.py) |
| Qwen3 MoE E2E 模型 | [`models/qwen_moe.py`](../python/triton_dist/models/qwen_moe.py) |
| TP Attention/MLP/MoE | [`layers/nvidia/`](../python/triton_dist/layers/nvidia/) |
| 标准 EP MoE | [`layers/nvidia/ep_moe.py`](../python/triton_dist/layers/nvidia/ep_moe.py) |
| 专用 Mega-EP 对外接口 | [`function/nvidia/ep_moe_fused.py`](../python/triton_dist/function/nvidia/ep_moe_fused.py) |
| 专用 Mega-EP Kernel | [`kernels/nvidia/ep_all2all_fused.py`](../python/triton_dist/kernels/nvidia/ep_all2all_fused.py) |
| AMD 专用 Mega-EP 接口 | [`function/amd/ep_moe_fused.py`](../python/triton_dist/function/amd/ep_moe_fused.py) |
| 通用 Mega Runtime | [`mega_triton_kernel/`](../python/triton_dist/mega_triton_kernel/) |
| 通用 Mega Qwen3 Dense | [`mega_triton_kernel/models/dense.py`](../python/triton_dist/mega_triton_kernel/models/dense.py) |
