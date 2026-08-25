# DeepEP、MoonEP、MegaMoE 说明文档

> 三个面向 MoE（混合专家）大模型的"专家并行（EP）通信 / 融合"方案，对应 DeepSeek、Moonshot AI、DeepSeek 三家团队的代表作。
>
> 撰写时间：2026-08-25
>
> 信息来源：项目官方仓库、官方 README、DeepSeek / Moonshot AI 公开技术披露、第三方技术媒体报道。

---

## 目录

1. [总览：三者关系速览](#1-总览三者关系速览)
2. [DeepEP](#2-deepep)
3. [MoonEP](#3-moonep)
4. [MegaMoE](#4-megamoe)
5. [三者横向对比](#5-三者横向对比)
6. [选型建议](#6-选型建议)
7. [参考资料](#7-参考资料)

---

## 1. 总览：三者关系速览

| 项目 | 主导方 | 抽象层级 | 一句话定位 | 开源仓库 |
|---|---|---|---|---|
| **DeepEP** | DeepSeek | 通信 kernel 库 | MoE 专用的高速 all-to-all 通信库（dispatch / combine） | [deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP) |
| **MoonEP** | Moonshot AI | 通信 kernel 库 + 均衡规划 | 通过"动态冗余专家"实现完美 S×K 均衡的 EP 库 | [MoonshotAI/MoonEP](https://github.com/MoonshotAI/MoonEP) |
| **MegaMoE** | DeepSeek（DeepGEMM 内） | 单个 CUDA megakernel | 把整个 MoE block 融合到 1 个 kernel | [deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/deepgemm) |

它们三者解决的**不是同一个问题**：

- **DeepEP** 解决"MoE 的通信开销大"——给一个**最快的通信原语**。
- **MoonEP** 解决"路由器不均衡导致 collective 延迟被最慢 rank 拖慢"——给一个**结构上完美均衡**的通信方案。
- **MegaMoE** 解决"5 个串行 kernel 切换开销大"——给一个**全部 fuse 到一起**的 kernel。

---

## 2. DeepEP

### 2.1 定位

DeepEP（**D**eep**E**very**P**arallel）是 DeepSeek 在 **2025-02-25** 开源周 Day 2 发布的高性能通信库，**专为 Mixture-of-Experts（MoE）和 Expert Parallelism（EP）设计**。

仓库自我描述：

> A high-performance communication library for modern machine learning training and inference. The library currently focuses on expert parallelism (EP) — providing high-throughput and low-latency all-to-all GPU kernels (MoE dispatch and combine) with low-precision support including FP8.

### 2.2 核心能力

提供两类 all-to-all GPU kernel：

| 模式 | 用途 | 特点 |
|---|---|---|
| **Normal（高吞吐）** | 训练 + prefill | 大 batch 下带宽优先，支持节点内 NVLink + 节点间 RDMA 的非对称带宽转发 |
| **Low-latency** | decode 推理 | 纯 RDMA，端到端延迟低；端到端 dispatch ~163µs、combine ~318µs（H800） |

并支持：

- **原生 FP8 dispatch**：dispatch 端可用 FP8 降低通信量，combine 端可用 BF16 保持精度
- **SM 数量控制**：通过 `num_sms` 参数灵活分配给通信的 SM 数，便于**通信与计算在 SM 上的重叠**
- **group-limited gating** 优化：与 DeepSeek-V3 的受限门控算法对齐

### 2.3 依赖栈

```
应用层（Megatron-Core / SGLang / DeepSeek 推理）
        ↓
DeepEP
        ↓
NVSHMEM + GDRCopy + IBGDA（GPUDirect RDMA 异步）
        ↓
硬件：NVLink（节点内）+ InfiniBand / RoCE（节点间）
```

### 2.4 关键性能数据（DeepSeek-V3 / H800 配置）

- **节点内**：~153 GB/s（NVLink 域）
- **节点间**：~43–47 GB/s（RDMA 域）

### 2.5 最新进展：EPv2（2026-04 发布）

2026 年 4 月，DeepEP 发布 **EPv2** 重大更新：

- 更快的 EP kernel
- 新增实验性原语：
  - **Engram**：远程内存访问
  - **PP**（Pipeline Parallelism）
  - **CP**（Context Parallelism）

### 2.6 在主流框架中的集成

| 框架 | 集成方式 |
|---|---|
| NVIDIA Megatron-Core | `FlexDispatcher` + `--moe-flex-dispatcher-backend deepep` |
| SGLang | `--moe-a2a-backend deepep`（支持 `normal` / `low_latency` / `auto` 三种模式） |
| Mooncake（Mooncake） | 基于 DeepEP 扩展的弹性推理版本 |
| DeepSeek 内部 | DeepSeek-V3 / R1 / V4 训练推理的核心通信底座 |

### 2.7 一句话总结

> DeepEP 是**第一个被广泛采用的开源 EP 通信库**，是 MoE 训练的"事实标准通信底座"。

---

## 3. MoonEP

### 3.1 定位

**MoonEP** 是 Moonshot AI（月之暗面）在 **2026-07-29** Kimi K3 Open Day 上开源的 EP 通信库，MIT 许可证。

> **关键不变量**：无论路由器如何不均衡，**每个 rank 恰好收到 `S × K` 个 token**（S = 每 rank 输入 token 数，K = top-k）。

### 3.2 要解决的根问题：路由不均衡

MoE 的路由器天然不均衡，DeepSeek 的量化指标 **maxvio**：

```
maxvio = max_e (T_e / T̄) − 1
```

其中 `T_e` 是路由到专家 `e` 的 token 数，`T̄` 是完全均衡下的期望值。`maxvio = 0` 即完美均衡。

不均衡的代价是**结构性**的：

1. **Collective 延迟由最慢 rank 决定**：最热的 expert 所在 rank 直接拖慢整次迭代
2. **动态激活形状碎片化 GPU 内存**：每个 step 每个 rank 的 token 数都在变
3. **强制每层 host 同步**：动态形状让 MoE 层无法用静态 CUDA Graph

### 3.3 核心思想：动态冗余专家

不是把 expert 的"真实 token 数"做均衡，而是**在线规划少量冗余专家**，在 expert 计算前把它们 prefetch 过来：

```
调度流程（每个 step）：
  1. 路由器输出当前 top-K 路由表
  2. GPU 在线规划 kernel 决定哪些 expert 需要复制到哪些 rank（"冗余专家"）
  3. 把冗余专家的权重 prefetch 到本地 prefetch 槽位
  4. expert 计算（按 S×K 完美均衡）
  5. 反向时把冗余专家的梯度 reduce 回其 home rank
```

### 3.4 三大设计性质

| 性质 | 含义 |
|---|---|
| **Perfect balance** | 通过在线冗余专家实现 `S × K` 严格不变量 |
| **Online planning** | 基于 **CUTLASS CuTe DSL** 的 GPU 在线规划，固定 `nvidia-cutlass-dsl==4.4.2` |
| **Zero copy & static shapes** | fused permute/unpermute，token 直接写入远端 rank 的 expert-grouped 位置；只用一个固定 `S × K` buffer；消除每层 host 同步 |

### 3.5 内存契约

框架集成时必须满足：

- **一个连续的、对称内存（symmetric memory）的权重张量**，每个 expert projection 一份
- **planner 输出的 `cu_seqlens[E+B]`**，选中哪些 expert row 是 active 的

权重张量布局为 `[E+B, H, H']`：

- `E` = 总路由 expert 数
- `B` = 每个 rank 的 prefetch 槽位数
- `H` = hidden size，`H'` = expert FFN intermediate size
- `[0, E)` 行：所有 rank 的本地 expert，每 rank 占 `E/R` 行；这块物理上就是 home rank 的参数内存，通过对称内存映射到全局
- `[E, E+B)` 行：本地 prefetch 槽，由 `buffer.prefetch` 填充

**为什么需要连续？**：group GEMM 完全按 row index 寻址 expert，因此 expert 必须按 row 连续排列。

### 3.6 训练 vs 推理的差异

| 场景 | prefetch 槽位数 |
|---|---|
| **训练** | 受 `E / R` 约束（要装得下所有可能的冗余副本） |
| **推理** | 小固定值即可（溢出走对称内存直读） |

### 3.7 性能

- 平台：NVIDIA **H20**，EP=8
- 对比基线：**DeepEP v2**
- 结果：在**所有测试的 maxvio 不平衡级别下，MoonEP 的通信延迟都低于 DeepEP v2**，且延迟随 maxvio 增大**几乎不变**（DeepEP v2 随 maxvio 显著上升）
- 业务影响：被报道为 Kimi K3（2.8T 参数 MoE）实现 **2.5× scaling efficiency** 改进的核心组件之一

### 3.8 一句话总结

> MoonEP 不是"更快的 DeepEP"，而是"**结构上不再被不均衡拖累**"的 EP 通信方案——把动态问题变成静态问题。

---

## 4. MegaMoE

### 4.1 定位

**MegaMoE** 是 DeepSeek 在 **2026-04-16** 随 **DeepGEMM "Public release 26/04"** 一起发布的新特性。它**把整个 MoE block 压缩到单个 mega-kernel**。

> Mega MoE fuses and overlaps EP dispatch, linear 1 (FP8×FP4), SwiGLU, linear 2 (FP8×FP4), and EP combine into a single mega-kernel, overlapping NVLink communication and tensor core computation. It requires multi-process launch with symmetric memory.

### 4.2 解决了什么问题

传统 MoE block 由 5 个串行步骤组成，每个都是独立 kernel launch：

```
传统 MoE：
  [Dispatch Kernel] → [GroupedGEMM 1] → [SwiGLU] → [GroupedGEMM 2] → [Combine Kernel]
   ↑ 5 次 kernel launch，5 次中间 buffer 落 HBM，频繁 CPU↔GPU 同步
```

MegaMoE 把 5 步融合成 1 步：

```
MegaMoE：
  [单个 mega-kernel：Dispatch + Linear1 + SwiGLU + Linear2 + Combine]
   ↑ 1 次 launch，1 个对称 buffer，中间结果留在 SMEM / TMEM，全程无需 CPU 同步
```

### 4.3 关键技术

| 技术 | 作用 |
|---|---|
| **Symmetric Memory**（NVSHMEM SymmBuffer） | 跨 GPU 通信低延迟、零拷贝 |
| **Warp specialization** | 通信 warp 与计算 warp 并行，SM 上互不阻塞 |
| **FP8×FP4 混合精度** | 权重存 FP4，激活存 FP8，比纯 FP8 更激进 |
| **针对 TMEM 优化** | 适配 Blackwell SM100 的 Tensor Memory，weight layout 重新排布 |
| **PDL（Programmatic Dependent Launch）** | 减少 launch overhead |

### 4.4 使用示例

```python
import deep_gemm

# 1. 分配对称内存 buffer（需要 PyTorch >= 2.9）
buffer = deep_gemm.get_symm_buffer_for_mega_moe(...)

# 2. 启动 mega-kernel（多进程启动）
deep_gemm.mega_moe_fused(
    buffer=buffer,
    a=a_tokens,
    w1=expert_weights_1,   # FP8×FP4
    w2=expert_weights_2,   # FP8×FP4
    ...
)
```

### 4.5 硬件目标

- **NVIDIA SM90**（Hopper H100/H200）
- **NVIDIA SM100**（Blackwell B200/GB300）—— **MegaMoE 的主要目标架构**

### 4.6 与 DeepEP 的关系

| 对比 | DeepEP | MegaMoE |
|---|---|---|
| 抽象层级 | 通信 kernel 库 | 完整 MoE block megakernel |
| 是否含计算 | ❌ 纯通信 | ✅ 包含两个 Linear + SwiGLU |
| kernel 数 | dispatch / combine 两个 | 1 个融合 mega-kernel |
| 通信介质 | NVLink + RDMA | NVLink（单节点域为主） |
| 跨节点 | ✅ | ⚠️ 主要面向 NVLink 域（跨节点要走 NVSHMEM SymmBuffer） |

> **关系**：DeepEP 是更底层的通信底座；MegaMoE 在它的基础上把计算也融合进来。

### 4.7 一句话总结

> MegaMoE 是"**dispatch + 计算 + combine 全 fuse**"的极致方案——是 MoE 通算融合的"最终形态"之一。

---

## 5. 三者横向对比

| 维度 | **DeepEP** | **MoonEP** | **MegaMoE** |
|---|---|---|---|
| **主导团队** | DeepSeek | Moonshot AI | DeepSeek |
| **抽象层级** | 通信 kernel 库 | 通信 kernel + 均衡规划 | 单个 CUDA megakernel |
| **首次发布时间** | 2025-02-25 | 2026-07-29 | 2026-04-16 |
| **许可证** | MIT | MIT | MIT |
| **解决的核心问题** | MoE all-to-all 通信开销大 | 路由不均衡拖慢 collective | 多 kernel 切换开销大 |
| **是否融合计算** | ❌ 仅通信 | ❌ 仅通信 | ✅ 完全融合 |
| **是否解决不均衡** | 部分（依赖 group-limited gating） | ✅ 完美 S×K 均衡 | 不直接解决 |
| **硬件** | Hopper / Blackwell | H20（Hopper 同代） | SM90 / SM100 |
| **关键依赖** | NVSHMEM + GDRCopy + IBGDA | NVSHMEM + 对称内存 | NVSHMEM SymmBuffer + CUTLASS |
| **典型延迟** | dispatch ~163µs，combine ~318µs（H800 low-latency） | 相对 DeepEP v2 在所有 maxvio 级别下更低（H20） | 公开数字偏少，强调"消除 CPU-GPU 同步" |
| **典型应用** | DeepSeek-V3/R1、Qwen3、Kimi-K2 | Kimi K3（2.8T 参数 MoE） | DeepSeek-V4 推理 |
| **集成框架** | Megatron-Core / SGLang / Mooncake | Kimi K3 内部 | DeepSeek 内部 |
| **设计哲学** | "最快的通信原语" | "结构上完美均衡" | "全部 fuse 成一个 kernel" |

### 共同点

- 都基于 **NVSHMEM / 对称内存** 这一层 PGAS 抽象
- 都是 MoE 走向万卡 / 十万卡规模时，**通信-计算融合**趋势下的产物
- 都依赖 **warp specialization + SM 分区** 来实现通信与计算的重叠

### 关键区别

| 视角 | 差异 |
|---|---|
| **思维** | DeepEP = 通信优化视角；MoonEP = 调度均衡视角；MegaMoE = 编译器 / kernel 融合视角 |
| **目标** | DeepEP 提带宽降延迟；MoonEP 让负载均衡到不可变；MegaMoE 让所有开销消失 |
| **替代关系** | MoonEP vs DeepEP 是**同一抽象层的替代品**；MegaMoE 是**在 DeepEP 之上的进一步融合** |

---

## 6. 选型建议

| 场景 | 推荐 | 理由 |
|---|---|---|
| **NVIDIA H100/H200 训练大规模 MoE** | DeepEP + Megatron-Core FlexDispatcher | 生态成熟、性能稳定 |
| **NVIDIA GB200/GB300 上做大规模 MoE 训练** | DeepEP（HybridEP）或 MegaMoE | Blackwell 优化路径 |
| **NVIDIA H100/H200 上做 MoE 推理** | DeepEP low-latency | 延迟最优、CUDA Graph 兼容 |
| **路由器极不均衡的 MoE 模型**（如用户路由偏斜严重） | MoonEP | 结构上消除不均衡影响 |
| **Blackwell SM100 上做极致推理** | MegaMoE | 全融合 + FP8×FP4 + 消除 CPU 同步 |
| **Kimi K3 / 同代超大规模 MoE** | MoonEP | 已被证实可获得 2.5× scaling efficiency |
| **DeepSeek 自家最新模型（V3.2/V4）** | MegaMoE + DeepEP | DeepSeek 自家最优方案 |

### 实践建议

1. **先用 DeepEP**：作为 baseline 通信底座，生态最完善
2. **如果发现路由 maxvio 大**（> 0.5 量级）→ 切换 MoonEP
3. **如果目标是 Blackwell 极致推理** → 考虑 MegaMoE
4. **三者在 NVSHMEM 层都互相兼容**：可以在同一系统的不同模块混用

---

## 7. 参考资料

### 官方仓库

- [deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP)
- [deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/deepgemm)（含 MegaMoE）
- [MoonshotAI/MoonEP](https://github.com/MoonshotAI/MoonEP)

### 技术披露与解读

- [DeepSeek Day 2: DeepEP 深度解读 PDF](https://infrasys-ai.github.io/aiinfra-docs/_downloads/f732a7b97c2fd54a6dd11d4eda88d990/OpenDay2_DeepEP1.pdf)
- [NVIDIA Megatron-Core MoE 文档（DeepEP 集成）](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html)
- [SGLang Expert Parallelism 后端列表](https://github.com/sgl-project/sglang/blob/main/docs/advanced_features/expert_parallelism.md)
- [Moonshot AI Open-Sources MoonEP（MarkTechPost）](https://www.marktechpost.com/2026/07/29/moonshot-ai-open-sources-moonep-a-perfectly-balanced-expert-parallelism-library-for-moe-training/amp/)
- [Moonshot AI Open Sources MoonEP（OpenSourceForU）](https://www.opensourceforu.com/2026/08/moonshot-ai-open-sources-moonep-parallelism-library/)
- [DeepGEMM 重大更新：Mega MoE 融合算子](https://juejin.cn/post/7631516744872673307)
- [AI Wiki DeepGEMM 条目](https://www.aiwiki.ai/wiki/deepgemm/raw)
- [DeepGEMM 仓库 — Mega MoE 说明](https://github.com/deepseek-ai/deepgemm)

### 关联项目（背景阅读）

- **NVSHMEM**：NVIDIA 的对称内存通信库，三者底层依赖
- **Triton-distributed**（本仓库 ByteDance Seed）：另一种"通算融合"路径，编译器视角
- **MegaScale-MoE**（ByteDance Seed, EuroSys 2026）：MoE 系统的扩展效率优化
- **UniEP**（ByteDance Seed, HPDC 2026）：统一 EP 抽象
- **MORI-EP**（AMD）：AMD MI300X 上对位 DeepEP 的实现

---

## 8. 在 Triton-distributed 内实现的可行性分析

> 本节调研了当前 `triton-distributed`（ByteDance Seed）仓库与 EP / MoE 相关的能力边界，并逐项评估能否用 Triton 实现 DeepEP / MoonEP / MegaMoE 的核心能力。

### 8.1 一句话结论

| 项目 | Triton 实现可行度 | 关键障碍 |
|---|---|---|
| **DeepEP** | ✅ **已经基本实现**（intra-node 8-GPU），且部分指标**超过 DeepEP** | 仅缺"inter-node fused megakernel" |
| **MoonEP** | ⚠️ **通信基础设施齐全，核心创新需要新写** | 动态冗余专家 + 在线规划器（MoonEP 用 CUTLASS CuTe DSL 实现） |
| **MegaMoE** | ⚠️ Hopper 上"接近可行"；**真正的 MegaMoE 需要 Blackwell SM100 + FP4 + TMEM，超出 Triton 当前能力** | 单 mega-kernel 融合 + FP4 GEMM + TMEM 都不在 Triton 内 |

### 8.2 Triton-distributed 当前的 EP/MoE 能力边界

#### 8.2.1 通信原语（全部 Triton 化）

来源：[docs/primitives.md](file:///d:/code/Triton-distributed/docs/primitives.md)

- **NVSHMEM 全套 device API**：`putmem_warp` / `putmem_signal_warp` / `getmem_*` / `barrier_all` / `quiet` / `fence` 等，通过 `triton.language.extra.libshmem_device` 暴露给 Python
- **高层 tile-centric 语义**：`dl.notify` / `dl.wait` / `dl.consume_token` / `dl.symm_at` / `dl.rank` / `dl.num_ranks`
- **多后端**：NVSHMEM (NVIDIA)、ROCSHMEM (AMD)、ACLSHMEM (昇腾 NPU)、MxSHMEM (摩尔线程)

#### 8.2.2 已实现的 EP kernel（全部 Triton 写就）

| 文件 | 作用 |
|---|---|
| [ep_a2a.py](file:///d:/code/Triton-distributed/python/triton_dist/kernels/nvidia/ep_a2a.py) | 通用 EP dispatch / combine（含 inter-node buffer 与 grouped layout） |
| [ep_a2a_intra_node.py](file:///d:/code/Triton-distributed/python/triton_dist/kernels/nvidia/ep_a2a_intra_node.py) | 节点内 dispatch / combine（含 token-saving 优化） |
| [ep_all2all_fused.py](file:///d:/code/Triton-distributed/python/triton_dist/kernels/nvidia/ep_all2all_fused.py) | **Megakernel**：dispatch+groupgemm 与 groupgemm+combine，单次 launch |
| [low_latency_all_to_all.py](file:///d:/code/Triton-distributed/python/triton_dist/kernels/nvidia/low_latency_all_to_all.py) | 低延迟模式（早期版本） |
| [low_latency_all_to_all_v2.py](file:///d:/code/Triton-distributed/python/triton_dist/kernels/nvidia/low_latency_all_to_all_v2.py) | **低延迟模式 + 在线 FP8 量化 + 双 buffer** |
| [group_gemm.py](file:///d:/code/Triton-distributed/python/triton_dist/kernels/nvidia/group_gemm.py) | 专家分组 GEMM |
| [swiglu.py](file:///d:/code/Triton-distributed/python/triton_dist/kernels/nvidia/swiglu.py) | SwiGLU 激活 |

**高层 Layer API**：

- [ep_a2a_layer.py](file:///d:/code/Triton-distributed/python/triton_dist/layers/nvidia/ep_a2a_layer.py)
- [ep_a2a_fused_layer.py](file:///d:/code/Triton-distributed/python/triton_dist/layers/nvidia/ep_a2a_fused_layer.py)
- [ep_ll_a2a_layer.py](file:///d:/code/Triton-distributed/python/triton_dist/layers/nvidia/ep_ll_a2a_layer.py)
- [ep_moe.py](file:///d:/code/Triton-distributed/python/triton_dist/layers/nvidia/ep_moe.py)

#### 8.2.3 已公开性能数据（8×H800）

| 指标 | 数值 | 备注 |
|---|---|---|
| Megakernel fused dispatch | ~3.5ms | intra-node 8-GPU |
| Megakernel dispatch + groupgemm | ~5.9ms | intra-node 8-GPU |
| Low-latency V2 dispatch | **~76µs** | 优于 DeepEP low-latency 的 163µs |
| Low-latency V2 combine | **~126µs** | 优于 DeepEP low-latency 的 318µs |
| Low-latency V2 端到端 | **~202µs** | DeepEP low-latency 约 481µs |
| Token saving 收益 | ~18% | 同 rank 多专家场景 |
| Token sorting 收益 | ~22% | 提升 L2 / 内存访问局部性 |

#### 8.2.4 Mega Triton Kernel 框架（编译器级 fusion）

路径：`python/triton_dist/mega_triton_kernel/`

- **任务调度器**：原子计数器 + 任务队列（work-stealing）
- **依赖分析**：DAG + 自动调度
- **已注册子 kernel**：`linear`、`swiglu`、`allreduce`、`barrier`、`prefetch`、`norm`、`flash_attn`、`flash_decode`、`elementwise`
- **示例**：dense MLP、attention、Qwen3-32B dense 模型 megakernel

> **意义**：理论上提供把多个 Triton kernel fuse 成 1 个 megakernel 的基础设施——这正是 MegaMoE 方向所需要的"编译器视角"。

#### 8.2.5 硬件覆盖

| 硬件 | 支持状态 |
|---|---|
| NVIDIA Hopper SM90a | ✅ **主战场**：FP8、SM 分区、warp specialization 全部支持 |
| NVIDIA Blackwell SM100/120 | ⚠️ TMEM、FP4 指令**尚未支持** |
| AMD MI300X | ✅ 通过 MORI 后端（[3rdparty/mori](file:///d:/code/Triton-distributed/3rdparty/mori)） |
| 昇腾 NPU | ✅ 通过 ACLSHMEM 后端（[3rdparty/shmem](file:///d:/code/Triton-distributed/3rdparty/shmem)） |
| 摩尔线程 GPU | ✅ 通过 MxSHMEM 后端 |

### 8.3 逐项可行性分析

#### 8.3.1 DeepEP —— **90% 已经实现**

| DeepEP 能力 | Triton-distributed 状态 |
|---|---|
| MoE dispatch/combine all-to-all | ✅ 已有 ep_a2a / fused / low-latency 三套 |
| Normal 模式（高吞吐） | ✅ fused megakernel |
| Low-latency 模式 | ✅ low_latency_a2a_v2（**比 DeepEP 还快**） |
| 原生 FP8 dispatch | ✅ 在线 FP8 量化（`low_latency_a2a_v2`） |
| Intra-node（NVLink） | ✅ 完整 megakernel |
| **Inter-node（RDMA）+ fused** | ⚠️ **缺失**：fused megakernel 仅 8-GPU 单节点；inter-node 走 ep_a2a.py 的分层 buffer，不是 fused |
| Group-limited gating | ⚠️ 当前用 bincount + sort_indices，与 DeepSeek-V3 group-limited 是否完全对齐需核对 |
| NUM_DISPATCH_SM / SM 数量控制 | ✅ fused megakernel 中已支持 |
| IBGDA（异步 RDMA） | ⚠️ NVSHMEM 后端理论支持，但 EP kernel 未显式调用 |

**结论**：DeepEP 几乎可以在 Triton 内复现。**唯一缺口是 "inter-node + fused megakernel"**——这正是 Triton-distributed 当前最自然的延伸点。

**预计工作量**：2-3 周（补 inter-node fused megakernel + IBGDA 接入）。

#### 8.3.2 MoonEP —— **通信基础齐了，但核心创新要新写**

MoonEP 真正新的东西是 **3 项**：

1. **Online planner kernel**：每 step 在线决定"哪些 expert 要复制到哪些 rank 作为冗余副本"
   - MoonEP 用 **CUTLASS CuTe DSL** 实现（`nvidia-cutlass-dsl==4.4.2`）
   - Triton-distributed **没有等价物**：当前 dispatch 布局由 host-side 或简单 Triton kernel 算出来

2. **动态冗余专家的 prefetch + 反向梯度 reduce**
   - 对 Triton-distributed 是**全新概念**：当前所有 EP kernel 都假设"每个 expert 只在一个 rank 上"，没有冗余副本机制

3. **Perfect S×K 不变量**
   - 是 planner 的**输出保证**，不是通信原语本身

| MoonEP 能力 | Triton-distributed 状态 |
|---|---|
| 对称内存权重布局 `[E+B, H, H']` | ✅ `dl.symm_at` 完全能搭 |
| Zero-copy token transfer | ✅ `putmem_warp` |
| All-to-all dispatch（带均衡负载） | ✅ fused megakernel |
| **Online planner kernel** | ❌ 没有，需要新写 |
| **动态冗余专家 B 槽位 + prefetch** | ❌ 全新机制 |
| **CUTLASS CuTe DSL planner** | ❌ 不是 Triton 范畴 |
| 反向梯度 reduce 回 home rank | ⚠️ 通用 `allreduce`/`reduce` 可用，但需要专门为冗余 expert 设计 |

**结论**：MoonEP 的**通信层** Triton-distributed 全能搭，但**核心创新（动态冗余 + 在线规划）需要新加 kernel**，且用 Triton 实现 planner 在性能上是否追平 CuTe DSL 需要实测。

**预计工作量**：1-2 个月（含 benchmark 对齐），且性能上限取决于 Triton planner kernel 的编译效率。

#### 8.3.3 MegaMoE —— **Hopper 上"接近可行"，真正 MegaMoE 需要 Blackwell，超出 Triton**

MegaMoE 的"完全融合到 1 个 kernel"包含 5 步：

```
Dispatch + Linear1 (FP8×FP4) + SwiGLU + Linear2 (FP8×FP4) + Combine
```

| MegaMoE 能力 | Triton-distributed 状态 |
|---|---|
| 对称内存（NVSHMEM SymmBuffer） | ✅ |
| Warp specialization | ✅ Triton threadblock swizzle + warp-level ops |
| **单 mega-kernel（dispatch → combine 一气呵成）** | ⚠️ **当前拆成 2 个 mega-kernel**：`dispatch+groupgemm` 和 `groupgemm+combine`，中间落一次 buffer |
| FP8 GEMM | ✅ |
| **FP4 GEMM** | ❌ **Triton 当前不支持 FP4 GEMM**（PyTorch 2.9 + Triton 3.x 才刚起步） |
| **TMEM（Blackwell Tensor Memory）** | ❌ **Triton 没有 TMEM 原语** |
| SwiGLU | ✅ |
| GroupedGEMM | ✅ |
| Multi-process launch + SymmBuffer | ✅ |
| PDL（Programmatic Dependent Launch） | ⚠️ 部分支持 |

**结论**：

- **在 Hopper SM90a 上**：用 `mega_triton_kernel/` 的任务图机制 + 现有子 kernel，理论上可以再 fuse 一步（把两次 mega-kernel 合成一次），但 Triton 的 block-structured 编程模型在这种"一核贯穿 dispatch→SwiGLU→combine"上**已经吃力**——cross-block 状态共享、跨 SM 同步、动态控制流都很难优雅表达，性能上**很可能追不上手写 CUDA**。
- **真正的 MegaMoE（Blackwell SM100 + FP4 + TMEM）**：在 Triton-distributed 当前能力之外。即使上游 Triton 加了 FP4/TMEM 支持，warp specialization + TMEM 调度的极致优化**仍然需要手写 CUDA**——这也是为什么 DeepSeek 选择手写路线而不是 Triton。

### 8.4 综合判断与建议

| 项目 | 推荐实现路径 |
|---|---|
| **DeepEP** | ✅ **Triton-distributed 已经基本实现**，建议直接在 `low_latency_all_to_all_v2` 基础上补 inter-node + IBGDA，**2-3 周工作量** |
| **MoonEP** | ⚠️ **可行但需要新写 planner**，建议：① 先实现纯 Triton 的 greedy planner；② 用现有 fused megakernel 做通信层；③ 单独 benchmark 与 CuTe DSL 版对比，**1-2 个月工作量**，性能上限取决于 Triton planner kernel 编译效率 |
| **MegaMoE** | ⚠️ **建议分阶段**：① 先把 Triton-distributed 当前 2 个 mega-kernel 合成 1 个（Hopper SM90a 可做）；② **真正的 MegaMoE 必须用 CUDA C++**，Triton 已经到极限——可在 Triton-distributed 里通过 CUDA 扩展方式接入 |

### 8.5 总体边界感

- **能完全用 Triton 实现的**：DeepEP 全功能、所有节点内 fused、FP8 在线量化、warp-specialized SM 分区
- **能部分用 Triton 实现的**：MoonEP 通信层、MegaMoE 的 Hopper 子集
- **Triton 触及不到、必须 CUDA C++ 的**：FP4 GEMM、TMEM 内联、极致 warp-specialized 调度器、MoonEP 的 CuTe DSL planner kernel（虽然理论上能用 Triton 写 planner，但性能上限存疑）
- **硬件依赖的硬限制**：Blackwell SM100 + TMEM 是 Triton 上游**尚未发布**的能力，短期内无解

---

## 9. 总结

- **DeepEP / MoonEP / MegaMoE** 是 MoE 走向超大规模时，三个不同维度的优化尝试：通信带宽、负载均衡、kernel 融合
- **Triton-distributed 在 EP 通信层已经走在前列**——其 low-latency 实现甚至在 H800 上**超越了 DeepEP 的 low-latency**
- **三个项目都能在 Triton-distributed 内推进**，但**不同程度的"需要新加东西"或"被硬件能力卡住"**
- **短期内最现实的扩展**：补完 DeepEP 的 inter-node fused megakernel
- **中长期最值得探索**：MoonEP 风格的动态冗余 + 完美均衡（因为它解决的是"动态形状 → 静态形状"这一根本性问题，与 Triton-distributed 的 tile-centric 哲学契合度高）