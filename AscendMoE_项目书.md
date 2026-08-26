# 项目书：基于Triton-Distributed的昇腾NPU MoE专家并行通算融合算子技术合作项目

---

## 目录

1. [1. 项目背景与领域进展](#1-项目背景与领域进展)
2. [2. 项目研究目标](#2-项目研究目标)
3. [3. 交付物清单（脚本 / 代码 / 文档）](#3-交付物清单脚本--代码--文档)
4. [4. 验收指标](#4-验收指标)
5. [5. 核心：Triton-distributed 当前的 Gap](#5-核心triton-distributed-当前的-gap)
6. [6. 昇腾 NPU 上需要新实现的算子清单](#6-昇腾-npu-上需要新实现的算子清单)
7. [7. 编译器基础设施是否需要改进](#7-编译器基础设施是否需要改进)
8. [8. 实施路径与里程碑](#8-实施路径与里程碑)
9. [9. 风险与依赖](#9-风险与依赖)
10. [10. 参考资料](#10-参考资料)

---

## 1. 项目背景与领域进展

### 研究领域

随着 MoE（Mixture-of-Experts）模型成为大模型扩展参数规模的主流架构（GPT-5、Gemini-3 Pro、DeepSeek-V3/V4、Qwen3、Kimi-K2/K3 等），专家并行（EP）带来的 All-to-All 通信开销已成为训练和推理的关键瓶颈。实证数据显示，MoE 层的通信可占整个模型执行时间的 30%–80%。

围绕"如何消解这个瓶颈"，行业内涌现了一系列基于NVIDIA GPU的技术互补路线，例如DeepEP、MoonEP、MegaMoE等。昇腾 NPU 在 MoE 通算融合领域基本空白，而 DeepEP/MoonEP/MegaMoE 的方案都基于"PGAS 对称内存 + warp specialization"的设计哲学，ACLSHMEM 已经具备 PGAS 抽象能力——技术上完全可移植。

当前triton-distributed技术上已适配 NVSHMEM / ROCSHMEM / ACLSHMEM 多后端通信原语，把通信写进 Triton-like kernel，在NVIDIA 后端上具备 DeepEP 等价能力，部分指标甚至超过 DeepEP。然而Ascend 后端目前仅有通信原语，对于EP / MoE算子层、fused megakernel等均未实现，整个kernel到layer层需要从0开始构建起来。

### 合作必要性

现有 Triton-Distributed 在昇腾后端的适配工作多集中于基础通信原语的跑通与内部单点测试，缺少面向复杂 MoE 专家并行（EP）场景的系统级算子实现与标准化融合方案。当前昇腾 NPU 在 MoE 通算融合领域基本处于空白状态，缺乏类似 DeepEP、MoonEP 及 MegaMoE 的成熟技术路线，导致在应对 GPT-5、Qwen3 等下一代超大规模 MoE 模型时，面临通信瓶颈难以消解、生态竞争力不足的严峻挑战。本项目将在现有通信原语基础上，完善从 Kernel 到 Layer 层的完整链路，形成覆盖核心 EP 算子开发、动态负载均衡及通算深度融合的综合算子体系。相比面向单点原语的孤立适配，本项目更加面向 Triton 编译器在昇腾硬件上整体成熟度与工程化能力的建设需求，重点建设高性能 MoE 算子库、可复现的通算融合 Kernel 和持续优化的性能基线。
基于上述基础，本项目拟围绕“面向昇腾 NPU 的 Triton MoE 通算融合算子库与生态建设”开展攻关，形成“核心算子定义性能边界、高层 API 支撑生态兼容、融合架构驱动效率迭代”的项目成果结构，推动 Triton 昇腾后端从分散的基础原语适配扩展为标准化、可持续、具备行业竞争力的大模型算力底座。

### 关键需求
1.Triton Distributed Kernel/Layer Ascend后端能力补齐：完成从基础通信原语到复杂 MoE 算子层的完整链路构建
2.MegaMoE 通算融合算子研发：突破通信与计算分离的传统范式，实现细粒度的指令级融合
3.MoonEP 动态负载均衡与 Zero-Copy 机制：实现显存零拷贝的数据流转与智能化的专家调度策略

### 合作背景与挑战
Triton 是 AI 编译器和高性能算子开发的重要编程接口，承担算子表达、编译优化和硬件能力释放等关键功能，是连接上层模型应用、算子开发生态和底层硬件资源的重要支撑。随着 MoE（Mixture-of-Experts）架构成为 GPT-5、Qwen3 等大模型的主流选择，专家并行（EP）带来的 All-to-All 通信开销已成为制约训练与推理效率的关键瓶颈。利用 Triton 实现通信与计算的深度融合（如 DeepEP、MegaMoE），已成为释放底层硬件算力、消解通信瓶颈的技术共识
现有 Triton 编译器在昇腾（Ascend）后端的适配多集中于基础通信原语的跑通与内部单点测试，已初步具备 PGAS 抽象能力，但缺少面向复杂 MoE 专家并行场景的系统级算子实现与标准化融合方案。当前昇腾 NPU 在 MoE 通算融合领域基本处于空白状态，缺乏类似 DeepEP、MoonEP 的成熟技术路线，导致在应对下一代超大规模 MoE 模型时，面临通信瓶颈难以消解、生态竞争力不足的严峻挑战。本项目将在现有通信原语基础上，完善从 Kernel 到 Layer 层的完整链路，形成覆盖核心 EP 算子开发、动态负载均衡及通算深度融合的综合算子体系。相比面向单点原语的孤立适配，本项目更加面向 Triton 编译器在昇腾硬件上整体成熟度与工程化能力的建设需求，重点建设高性能 MoE 算子库、可复现的通算融合 Kernel 和持续优化的性能基线

### 合作述求
本项目围绕核心算子开发、通算融合架构与生态适配三个方面，重点开展三方面研究。
1.基于Triton-Distributed的昇腾架构 MoE 核心算子库构建与性能优化：面向 MoE 模型在昇腾 NPU 上的高效训练与推理需求，基于Triton-Distributed建立覆盖全场景的高性能算子库，补齐Triton Distributed Kernel/Layer Ascend后端能力。针对 MoE 模型中的分发（Dispatch）与合并（Combine）操作，研发高吞吐模式（Normal-Mode）与低延迟模式（Low-Latency Mode）两套核心算子。高吞吐模式面向大规模集群训练，通过优化数据搬运效率，确保千卡/万卡规模下的线性扩展比；低延迟模式面向实时在线服务，利用流水线优化大幅降低端到端通信延迟。算子库需覆盖标准推理与训练场景，并在同等硬件条件下，核心指标对标 NVIDIA 平台 DeepEP 实现，部分场景实现性能超越。
2.基于通算融合与动态负载均衡的架构创新研究：面向 MoE 模型通信瓶颈消解需求，研究通算深度融合与动态调度机制。在昇腾上实现 MegaMoE 拓展的单 Mega-Kernel 架构，将通信（Dispatch/Combine）与计算（GEMM/Activation）深度融合，最大化计算单元与内存带宽利用率，显著减少 Kernel 启动开销；同时对标 MoonEP 能力，研发动态冗余专家与在线 Planner Kernel 调度策略，实现显存零拷贝（Zero-Copy）的数据流转，解决负载不均导致的长尾延迟问题，形成具备行业领先水平的 MoE 通算融合技术方案。
3.面向主流框架的高层 API 封装与生态无缝兼容：面向开发者易用性与生态迁移需求，建设高层 Python API 与标准化接口规范。构建 Layer 级接口，补齐Triton Distributed Layer 层 Ascend 后端能力；建立完整的文档体系与测试用例集，支持从 Kernel 到 Layer 层的完整链路验证，形成可复现、可推广的昇腾 MoE 算子生态，推动 Triton 编译器在昇腾后端的工程化落地与持续迭代。

### 研究方法
本项目以昇腾 NPU 为硬件底座，构建“基础算子能力补齐—通算融合算子创新—运行时系统集成”三层技术架构，三者共同形成从底层算子适配、通算融合优化到 Runtime 运行时调度的全链路闭环。
基础算子：面向 MoE 架构中的 Dispatch、Combine 及 Grouped GEMM 等核心原语，明确输入输出张量格式与数据类型支持范围；以对标 GPU 版本 80% 性能与 Eager 模式数值精度为验收核心指标，夯实底层算力基础
融合创新：围绕通信瓶颈消解与动态负载均衡组织关键技术攻关。实现 Dispatch-Compute-Combine 五阶段 Mega-Kernel 融合，消除中间激活 HBM 读写开销；结合 MoonEP 动态冗余专家策略开发在线 Planner，构建支持零拷贝数据流转的通算融合算子库。
系统集成：基于融合算子构建 Runtime 运行时环境与高层 API 体系，建立与 主流框架的对接机制，实现动态调度策略的即插即用，完成端到端性能评估与工程化落地，确保 MegaMoE 融合算子性能达到业界同等实现 80% 以上


### 1.1 行业趋势

随着 MoE（Mixture-of-Experts）模型成为大模型扩展参数规模的主流架构（GPT-5、Gemini-3 Pro、DeepSeek-V3/V4、Qwen3、Kimi-K2/K3 等），**专家并行（EP）带来的 All-to-All 通信开销**已成为训练和推理的关键瓶颈。实证数据显示，MoE 层的通信可占整个模型执行时间的 **30%–80%**。

围绕"如何消解这个瓶颈"，2025–2026 年涌现出三条互补的技术路线：

| 路线 | 代表项目 | 主导方 | 核心思路 |
|---|---|---|---|
| **A. 通信优化** | [DeepEP](https://github.com/deepseek-ai/DeepEP) | DeepSeek | 最快的 EP 通信 kernel（dispatch/combine） |
| **B. 调度均衡** | [MoonEP](https://github.com/MoonshotAI/MoonEP) | Moonshot AI | 动态冗余专家 → 完美 S×K 均衡 |
| **C. Kernel 融合** | [MegaMoE](https://github.com/deepseek-ai/deepgemm)（含 Mega MoE） | DeepSeek | 整段 MoE block 融合到 1 个 megakernel |

详细对比见前置文档 §2–§5。

### 1.2 当前生态位

| 硬件 | 现有 EP 通信库 | 现有 MoE 融合 |
|---|---|---|
| NVIDIA H100/H200 | DeepEP、MegaMoE、DeepGEMM、Megatron-Core | DeepGEMM、Comet |
| NVIDIA Blackwell | HybridEP（NVIDIA 自有） | MegaMoE（DeepSeek）、Mixture-of-Kittens |
| AMD MI300X | MORI-EP | Primus-Turbo mega_moe_fused |
| **华为昇腾 NPU** | ⚠️ **仅有 ACLSHMEM 通信原语 + 2 个示例 kernel** | ❌ **尚无完整 EP/MoE 实现** |

**关键洞察**：昇腾 NPU 在 MoE 通算融合领域基本空白，而 DeepEP/MoonEP/MegaMoE 的方案都基于"PGAS 对称内存 + warp specialization"的设计哲学，**ACLSHMEM 已经具备 PGAS 抽象能力**——技术上完全可移植。本项目要做的就是把这条路径在昇腾上走通。

### 1.3 本仓库（Triton-distributed）现状

Triton-distributed 是 ByteDance Seed 开源的分布式 Triton 编译器，已经具备：

- ✅ 完整的 NVSHMEM / ROCSHMEM / ACLSHMEM 多后端通信原语
- ✅ NVIDIA 上 DeepEP 等价能力（[ep_a2a.py](file:///d:/code/Triton-distributed/python/triton_dist/kernels/nvidia/ep_a2a.py) + [ep_all2all_fused.py](file:///d:/code/Triton-distributed/python/triton_dist/kernels/nvidia/ep_all2all_fused.py) + [low_latency_all_to_all_v2.py](file:///d:/code/Triton-distributed/python/triton_dist/kernels/nvidia/low_latency_all_to_all_v2.py)），**部分指标超过 DeepEP**
- ✅ 编译器级 megakernel 框架（`mega_triton_kernel/`）
- ⚠️ Ascend 后端**仅有通信原语 + 基础测试**，没有 `kernels/ascend/` 和 `layers/ascend/`

---

## 2. 项目研究目标（基于能力 Gap 推导）

1)	基于Triton-Distributed的昇腾架构 MoE 核心算子库构建与性能优化：面向 MoE 模型在昇腾 NPU 上的高效训练与推理需求，基于Triton-Distributed建立覆盖全场景的高性能Triton算子库，补齐Triton Distributed Kernel Ascend后端能力。针对 MoE 模型中的分发（Dispatch）与合并（Combine）操作，研发高吞吐模式（Normal-Mode）与低延迟模式（Low-Latency Mode）两套核心算子。高吞吐模式面向大规模集群训练，通过优化数据搬运效率，确保千卡/万卡规模下的线性扩展比；低延迟模式面向实时在线服务，利用流水线优化大幅降低端到端通信延迟。算子库需覆盖标准推理与训练场景，并在同等硬件条件下，核心指标对标 NVIDIA 平台 DeepEP 实现，部分场景实现性能超越。

2)	面向主流框架的高层 API 封装与生态无缝兼容：面向开发者易用性与生态迁移需求，建设高层 Python API 与标准化接口规范。构建 Layer 级接口，补齐Triton Distributed Layer 层 Ascend 后端能力；建立完整的文档体系与测试用例集，支持从 Kernel 到 Layer 层的完整链路验证，形成可复现、可推广的昇腾 MoE 算子生态，推动 Triton 编译器在昇腾后端的工程化落地与持续迭代。

3)	基于通算融合与动态负载均衡的架构创新研究：研究通算深度融合与动态调度机制，在昇腾上实现 MegaMoE 拓展的单 Mega-Kernel 架构，将通信（Dispatch/Combine）与计算（GEMM/Activation）深度融合，最大化计算单元与内存带宽利用率，显著减少 Kernel 启动开销。同时对标覆盖MoonEP能力，研发动态冗余专家与在线 Planner Kernel 调度策略，实现显存零拷贝（Zero-Copy）的数据流转，解决负载不均导致的长尾延迟问题，形成具备行业领先水平的 MoE 通算融合技术方案。


> 本节按"NVIDIA 后端已具备 → Ascend 后端已具备 → Ascend 后端缺失 → 推导研究目标"的逻辑梳理。每个目标都对应**具体的 NVIDIA 已有能力**，可逐项对照移植或新设计。

### 2.1 能力对照清单

#### 2.1.1 NVIDIA 后端已具备的（用作目标参照）

来源：[python/triton_dist/kernels/nvidia/](file:///d:/code/Triton-distributed/python/triton_dist/kernels/nvidia/) + [python/triton_dist/layers/nvidia/](file:///d:/code/Triton-distributed/python/triton_dist/layers/nvidia/)

**A. 通信层（已有）**

| 算子 | 文件 | 功能 |
|---|---|---|
| `all_to_all_single_2d` / `_gemm` | all_to_all_single_*.py | All-to-All 通信 |
| `allgather` / `_gemm` / `_group_gemm` | allgather*.py | AllGather + 融合 GEMM |
| `allreduce` / `gemm_allreduce` / `gemm_reduce_scatter` | *.py | Reduce 类通信 + 融合 |
| `p2p` | p2p.py | 点对点 |
| `low_latency_all_to_all` / `_v2` | low_latency_*.py | **低延迟 All-to-All（含 FP8）** |
| `moe_reduce_ar` / `moe_reduce_rs` | moe_reduce_*.py | MoE 专用 reduce |
| `moe_utils` | moe_utils.py | MoE 工具函数 |
| `sp_*` / `ulysses_sp_*` | sp_*.py / ulysses_sp_*.py | 序列并行 |
| `flash_decode` | flash_decode.py | Flash Decoding 融合 |

**B. EP / MoE 算子层（已有）**

| 算子 | 文件 | 功能 |
|---|---|---|
| `ep_a2a` | ep_a2a.py | **通用 EP dispatch / combine（inter+intra node）** |
| `ep_a2a_intra_node` | ep_a2a_intra_node.py | **节点内 EP dispatch / combine** |
| `ep_all2all_fused` | ep_all2all_fused.py | **Fused megakernel（dispatch+groupgemm、groupgemm+combine）** |
| `group_gemm` | group_gemm.py | **专家分组 GEMM** |
| `swiglu` | swiglu.py | **SwiGLU 激活** |
| `memory_ops` | memory_ops.py | buffer 拷贝 / 填充 |
| `common_ops` | common_ops.py | barrier_all、signal 等 |

**C. Layer 高层 API（已有）**

| Layer | 文件 | 功能 |
|---|---|---|
| `EpAllToAllLayer` | ep_a2a_layer.py | 非 fused 高级封装 |
| `EpAll2AllFusedOp` | ep_a2a_fused_layer.py | fused 高级封装 |
| `EPLowLatencyAllToAllLayer` | ep_ll_a2a_layer.py | low-latency 高级封装 |
| `EpMoE` | ep_moe.py | **完整 MoE 层** |
| `GEMMAllReduceLayer` | gemm_allreduce_layer.py | GEMM+AllReduce 封装 |
| `LowLatencyAllGatherLayer` | low_latency_allgather_layer.py | 低延迟 AG 封装 |
| `PPBlock` | pp_block.py | 流水线并行 |
| `SPFlashDecodeLayer` / `UlyssesSPA2ALayer` | sp_* | 序列并行 |

#### 2.1.2 Ascend 后端已具备的（用作起点）

来源：[python/triton_dist/language/extra/ascend/](file:///d:/code/Triton-distributed/python/triton_dist/language/extra/ascend/) + [python/triton_dist/test/ascend/](file:///d:/code/Triton-distributed/python/triton_dist/test/ascend/) + [3rdparty/shmem/](file:///d:/code/Triton-distributed/3rdparty/shmem/)

| 已有能力 | 文件 / 内容 |
|---|---|
| 通信原语 Triton 绑定 | [language/extra/ascend/libaclshmem_device.py](file:///d:/code/Triton-distributed/python/triton_dist/language/extra/ascend/libaclshmem_device.py) |
| Swizzle 算法（Nz 布局） | [language/extra/ascend/algorithm.py](file:///d:/code/Triton-distributed/python/triton_dist/language/extra/ascend/algorithm.py) |
| 语言扩展 | [language/extra/ascend/language_extra.py](file:///d:/code/Triton-distributed/python/triton_dist/language/extra/ascend/language_extra.py) |
| 8 个基础通信测试 | [test/ascend/test_*.py](file:///d:/code/Triton-distributed/python/triton_dist/test/ascend/)（put / get / barrier / signal / symm_at / wait_notify 等） |
| ACLSHMEM C++ 库（含 device / host API） | [3rdparty/shmem/](file:///d:/code/Triton-distributed/3rdparty/shmem/) 整个仓库 |
| 2 个 CCE 参考实现（dispatch classic / doubleplane） | [3rdparty/shmem/examples/dispatch/](file:///d:/code/Triton-distributed/3rdparty/shmem/examples/dispatch/) |
| 2 个 CCE 参考实现（combine classic / doubleplane） | [3rdparty/shmem/examples/combine/](file:///d:/code/Triton-distributed/3rdparty/shmem/examples/combine/) |
| Megakernel 框架（理论上可复用） | [mega_triton_kernel/](file:///d:/code/Triton-distributed/python/triton_dist/mega_triton_kernel/)（Ascend 端未验证） |

#### 2.1.3 Ascend 后端完全缺失的（用作研究目标）

**❌ EP / MoE 算子层（0 / 7 缺失）**

| 缺失算子 | 对应 NVIDIA 文件 |
|---|---|
| 节点内 dispatch / combine | ep_a2a_intra_node.py |
| 通用 dispatch / combine（含 inter-node） | ep_a2a.py |
| Fused megakernel（dispatch+groupgemm、groupgemm+combine） | ep_all2all_fused.py |
| Low-latency dispatch / combine（含 FP8） | low_latency_all_to_all.py + _v2.py |
| 专家分组 GEMM | group_gemm.py |
| SwiGLU | swiglu.py |
| MoE 工具 | moe_utils.py |

**❌ EP / MoE Layer 层（0 / 4 缺失）**

| 缺失 Layer | 对应 NVIDIA 文件 |
|---|---|
| `EpAllToAllLayer` | ep_a2a_layer.py |
| `EpAll2AllFusedOp` | ep_a2a_fused_layer.py |
| `EPLowLatencyAllToAllLayer` | ep_ll_a2a_layer.py |
| `EpMoE` | ep_moe.py |

**⚠️ MoonEP 特有功能（NVIDIA 也没有，是新设计）**

| 缺失 | 影响 |
|---|---|
| 动态冗余专家 prefetch kernel | MoonEP 核心机制 |
| 在线 planner kernel | MoonEP 核心机制 |
| Perfect S×K 均衡的 dispatch | MoonEP 输出保证 |
| 反向梯度 reduce 回 home rank | MoonEP 训练必需 |

**⚠️ MegaMoE 特有功能（NVIDIA 也没有，是新设计）**

| 缺失 | 影响 |
|---|---|
| 单 mega-kernel（dispatch + Linear1 + SwiGLU + Linear2 + combine） | 极致融合 |

### 2.2 研究目标（10 组 × 40 个子目标）

#### G1：通信原语补全（P0，2 周）

把 `libaclshmem_device.py` 补齐到与 NVIDIA `libnvshmem_device.py` 同等能力。

| 子目标 | 现状 | 目标 |
|---|---|---|
| G1.1 warp / block 粒度的 putmem / getmem 变体 | ❌ | ✅ 完整覆盖 |
| G1.2 putmem_signal 的 block / warp 变体 | ⚠️ 部分 | ✅ 完整覆盖 |
| G1.3 FP8 dtype 的 RMA 支持 | ❌ | ✅ fp8e4nv / fp8e4b15 |
| G1.4 quiet / fence 的 Triton 绑定 | ⚠️ 部分 | ✅ 完整 |
| G1.5 barrier_all_block / barrier_all_warp 变体 | ❌ | ✅ |

#### G2：EP 基础算子（P0，4 周）

把 NVIDIA `kernels/nvidia/ep_a2a.py` 和 `ep_a2a_intra_node.py` 用 Triton 在 Ascend 上复刻。

| 子目标 | 对应 NVIDIA 实现 |
|---|---|
| G2.1 节点内 dispatch（putmem_warp + signal_op） | ep_a2a_intra_node.py |
| G2.2 节点内 combine（getmem_warp + topk_reduce） | ep_a2a_intra_node.py |
| G2.3 跨节点 dispatch（分层 buffer：inter-node + intra-node） | ep_a2a.py |
| G2.4 跨节点 combine | ep_a2a.py |
| G2.5 token sort / bincount 等预处理 | ep_a2a.py |
| G2.6 token-saving / skipped token 优化 | ep_a2a_intra_node.py |

#### G3：Low-Latency 模式（P0，3 周）

把 NVIDIA `low_latency_all_to_all.py` 和 `_v2.py` 移植到 Ascend。

| 子目标 | 对应 NVIDIA 实现 |
|---|---|
| G3.1 single-kernel dispatch + 在线 FP8 量化 | low_latency_all_to_all.py |
| G3.2 双 buffer + cyclic signal V2 | low_latency_all_to_all_v2.py |
| G3.3 low-latency combine + topk reduce | low_latency_all_to_all.py |
| G3.4 与 PyTorch CUDA Graph 兼容 | low_latency_all_to_all_v2.py |

#### G4：Fused Megakernel（P1，4 周）

把 NVIDIA `ep_all2all_fused.py`（单 kernel 内完成 dispatch+groupgemm 和 groupgemm+combine）移植到 Ascend。

| 子目标 | 对应 NVIDIA 实现 |
|---|---|
| G4.1 `mega_kernel_dispatch_token_moe_grouped_gemm` | ep_all2all_fused.py |
| G4.2 `mega_kernel_moe_grouped_gemm_combine_token` | ep_all2all_fused.py |
| G4.3 task counter + work-stealing 调度 | ep_all2all_fused.py |
| G4.4 token saving / sorting 在 megakernel 内的实现 | ep_all2all_fused.py |

#### G5：专家计算算子（P0，3 周）

把 NVIDIA `group_gemm.py` 和 `swiglu.py` 移植到 Ascend。

| 子目标 | 对应 NVIDIA 实现 |
|---|---|
| G5.1 分组 GEMM（含 FP8 输入 + BF16 输出） | group_gemm.py |
| G5.2 SwiGLU 激活 | swiglu.py |
| G5.3 MoE utils（scatter index、token permute 等） | moe_utils.py |

#### G6：Layer 高层 API（P1，2 周）

把 NVIDIA Layer 完整移植到 Ascend（保证 API 同名同形）。

| 子目标 | 对应 NVIDIA 实现 |
|---|---|
| G6.1 `EpAllToAllLayer` | ep_a2a_layer.py |
| G6.2 `EpAll2AllFusedOp` | ep_a2a_fused_layer.py |
| G6.3 `EPLowLatencyAllToAllLayer` | ep_ll_a2a_layer.py |
| G6.4 `EpMoE` | ep_moe.py |

#### G7：MoonEP 风格扩展（P2，6 周）

NVIDIA 没有，是新设计；在 Ascend 上**首次实现**。

| 子目标 | 对应 MoonEP 能力 |
|---|---|
| G7.1 动态冗余专家 prefetch kernel | MoonEP 核心 |
| G7.2 在线 planner kernel（CUTLASS CuTe DSL 替代方案用 Triton 实现） | MoonEP 核心 |
| G7.3 Perfect S×K 均衡 dispatch | MoonEP 输出 |
| G7.4 反向梯度 reduce 回 home rank | MoonEP 训练 |
| G7.5 `EpMoERedundant` Layer | 新增 |

#### G8：MegaMoE 风格扩展（P2，6 周）

NVIDIA 没有，是新设计；在 Ascend 上**首次实现**。

| 子目标 | 对应 MegaMoE 能力 |
|---|---|
| G8.1 单 mega-kernel（dispatch + Linear1 + SwiGLU + Linear2 + combine） | MegaMoE 极致融合 |
| G8.2 warp specialization + task graph | MegaMoE 核心 |
| G8.3 Symmetric memory weight layout | MegaMoE 内存契约 |
| G8.4 `EpMoEFused` Layer | 新增 |

#### G9：端到端验证（P3，2 周）

| 子目标 | 验证内容 |
|---|---|
| G9.1 Qwen3-MoE-30B-A3B 推理 | 与 PyTorch+HF reference 对齐 |
| G9.2 DeepSeek-V3-Lite 推理 | 同上 |
| G9.3 与 NVIDIA + DeepEP 性能 benchmark 对比 | 性能报告 |

#### G10：编译器基础设施（贯穿 P0–P2）

| 子目标 | 优先级 | 内容 |
|---|---|---|
| G10.1 Triton-Ascend FP8 dtype 支持 | P0 blocking | G3、G7、G8 都依赖 |
| G10.2 warp / block ACLSHMEM 在 Triton 上的等价支持 | P0 | G1.1 配套 |
| G10.3 megakernel codegen 在 Ascend 上的等价性验证 | P1 | G4、G8 依赖 |
| G10.4 tile-centric 高层语义（dl.notify / wait / symm_at）的 Ascend 适配 | P2 | 整体 |
| G10.5 AOT 编译对 Ascend 的支持 | P3 可选 | 性能 |

### 2.3 目标分组与里程碑

| 阶段 | 目标 | 累计耗时 |
|---|---|---|
| **P0（Month 1–2）** | G1 + G2 + G3 + G5 + G10.1 / G10.2 | 14 周 |
| **P1（Month 3–4）** | G4 + G6 + G10.3 | + 6 周 = 20 周 |
| **P2（Month 5–7）** | G7 + G8 + G10.4 | + 12 周 = 32 周 |
| **P3（Month 8）** | G9 + G10.5 | + 2 周 = 34 周 |

### 2.4 阶段验收能力对照

| 能力 | P0 末 | P1 末 | P2 末 | P3 末 |
|---|---|---|---|---|
| 节点内 dispatch / combine | ✅ | ✅ | ✅ | ✅ |
| 跨节点 dispatch / combine | ⚠️ 部分 | ✅ | ✅ | ✅ |
| Low-latency（含 FP8） | ✅ | ✅ | ✅ | ✅ |
| Fused megakernel（dispatch+gg、gg+combine） | ❌ | ✅ | ✅ | ✅ |
| `EpMoE` 完整 Layer | ❌ | ✅ | ✅ | ✅ |
| MoonEP 动态均衡 | ❌ | ❌ | ✅ | ✅ |
| MegaMoE 单 mega-kernel | ❌ | ❌ | ✅ | ✅ |
| 端到端推理 | ❌ | ❌ | ⚠️ | ✅ |

---

## 3. 交付物清单（脚本 / 代码 / 文档）

### 3.1 代码交付物

#### 3.1.1 算子层（`python/triton_dist/kernels/ascend/` 新建目录）

| 文件 | 内容 | 阶段 |
|---|---|---|
| `ep_a2a_intra_node_ascend.py` | 节点内 dispatch / combine（Triton 语言） | P0 |
| `ep_a2a_inter_node_ascend.py` | 节点间 dispatch / combine（分层 buffer） | P1 |
| `low_latency_all_to_all_ascend.py` | 低延迟模式 + 在线 FP8 量化 | P0 |
| `low_latency_all_to_all_v2_ascend.py` | 低延迟 V2（双 buffer + FP8） | P0 |
| `ep_all2all_fused_ascend.py` | fused megakernel（dispatch+groupgemm, groupgemm+combine） | P1 |
| `group_gemm_ascend.py` | 专家分组 GEMM（含 FP8） | P0 |
| `swiglu_ascend.py` | SwiGLU 激活 | P0 |
| `moe_redundant_expert_planner_ascend.py` | MoonEP 风格的动态冗余专家规划 kernel | P2 |
| `moe_fused_megakernel_ascend.py` | MegaMoE 风格的单 mega-kernel（dispatch+linear1+swiglu+linear2+combine） | P2 |
| `aclshmem_quant_ascend.py` | 在线 FP8 量化 kernel | P0 |

#### 3.1.2 Layer 层（`python/triton_dist/layers/ascend/` 新建目录）

| 文件 | 内容 |
|---|---|
| `ep_a2a_layer.py` | EpAllToAllLayer 昇腾实现 |
| `ep_a2a_fused_layer.py` | EpAll2AllFusedOp 昇腾实现 |
| `ep_ll_a2a_layer.py` | EPLowLatencyAllToAllLayer 昇腾实现 |
| `ep_moe.py` | 完整 MoE 层昇腾实现 |
| `ep_moe_redundant.py` | MoonEP 风格 MoE 层（冗余专家 + planner） |
| `ep_moe_fused.py` | MegaMoE 风格 fused MoE 层 |

#### 3.1.3 示例与教程（`3rdparty/shmem/examples/` 扩展）

| 新增示例 | 对应项目 | 阶段 |
|---|---|---|
| `dispatch/dispatch_triton/` | 用 Triton 重写 dispatch kernel（替代 `dispatch_classic` 的 CCE 实现） | P0 |
| `combine/combine_triton/` | 用 Triton 重写 combine kernel | P0 |
| `dispatch/dispatch_doubleplane_triton/` | Triton 版的 MTE+SDMA 双平面 dispatch | P1 |
| `moe/moe_full_triton/` | 完整 MoE block（dispatch→MLG→combine）的 Triton 实现 | P2 |
| `moe/moe_redundant_triton/` | MoonEP 风格（动态冗余）MoE | P2 |

### 3.2 脚本交付物

| 脚本 | 作用 |
|---|---|
| `scripts/bench_ascend_ep.py` | 在昇腾 NPU 上跑 DeepEP / Triton-distributed 对比 benchmark |
| `scripts/profile_ascend_ep.py` | profile 关键 kernel（dispatch/combine/quant）的耗时与带宽 |
| `scripts/run_end_to_end_qwen3_moe.sh` | 端到端跑 Qwen3-MoE-30B 推理（验证可用性） |
| `scripts/validate_against_deepep.py` | 与 DeepEP 输出对位验证（数值等价性） |

### 3.3 文档交付物

| 文档 | 内容 |
|---|---|
| `docs/ascend/architecture.md` | 昇腾上 Triton-distributed 的整体架构图 |
| `docs/ascend/gap_analysis.md` | 与 NVIDIA 后端的逐项 gap 分析（详见本项目书 §5） |
| `docs/ascend/operator_cookbook.md` | 每个新算子的 API、性能数据、典型用法 |
| `docs/ascend/compiler_infra.md` | Triton 在昇腾上的编译路径与待改进点 |
| `docs/tutorials/ascend-01-ep-dispatch.rst` | 昇腾版 EP dispatch 教程 |
| `docs/tutorials/ascend-02-ep-moe-fused.rst` | 昇腾版 fused MoE megakernel 教程 |

---

## 4. 验收指标

功能验收：
* 数值正确性：以 Eager 模式实现为基准，对标昇腾算子精度验收标准。在 FP16 精度下，绝对误差与相对误差均需小于 1e-3；在 BF16 精度下，绝对误差与相对误差均需小于 5e-3。
* 边界与异常处理：测试用例需全面覆盖空张量、极大/极小值溢出、非对齐内存访问等极端边界场景，确保算子在异常输入下的鲁棒性。 
性能验收：
* 基础算子性能：Triton Distributed Kernel/Layer 算子需达成同等算力下gpu的 80% 以上。
* 融合算子性能：基于Triton-Distributed实现的通算融合与动态负载均衡算子，需达成megamoe/moonep同等算子实现的 80%以上。


### 4.1 功能验收

| ID | 指标 | 通过标准 |
|---|---|---|
| F-01 | **数值正确性**：dispatch 输出与 DeepEP 标准实现逐元素误差 < 1e-2（fp16）/ 5e-3（bf16） | 1000 个随机输入全部通过 |
| F-02 | **数值正确性**：combine 输出与 DeepEP 标准实现逐元素误差 < 1e-2 | 1000 个随机输入全部通过 |
| F-03 | **MoonEP 不变量**：每个 rank 收到的 token 数严格等于 S×K | 任意 maxvio ∈ [0, 4] 的路由下都成立 |
| F-04 | **多机一致性**：跨节点 dispatch 在 2 节点 / 4 节点下结果一致 | 32 个不同 shape 全部通过 |
| F-05 | **端到端**：在 Qwen3-MoE-30B-A3B / DeepSeek-V3-Lite 上完成一次推理 | 输出与 PyTorch+HF reference 误差 < 1e-2 |

### 4.2 性能验收

基准环境：昇腾 Atlas 800T A2 / Atlas 900 A3 SuperPoD，节点内 8 NPU + 节点间 200Gbps RoCE。

| ID | 指标 | 通过标准 |
|---|---|---|
| P-01 | **dispatch 吞吐**（节点内 8 NPU，bs=4096, hidden=7168, fp16） | ≥ 80 GB/s / rank（参照 DeepEP normal mode） |
| P-02 | **combine 吞吐**（同上配置） | ≥ 70 GB/s / rank |
| P-03 | **low-latency dispatch**（bs=128, topk=8, hidden=7168） | ≤ 200 µs（参照 DeepEP 163µs） |
| P-04 | **low-latency combine**（同上） | ≤ 350 µs（参照 DeepEP 318µs） |
| P-05 | **fused dispatch+groupgemm 加速比**（vs 非 fused） | ≥ 1.3× |
| P-06 | **MoonEP 在 maxvio=2.0 时通信延迟**（vs DeepEP） | ≤ DeepEP 的 80% |
| P-07 | **fused MoE megakernel 加速比**（vs 5 个串行 kernel） | ≥ 1.5× |
| P-08 | **端到端 Qwen3-MoE-30B 推理**（bs=32, seq=2048） | ≥ 对照 PyTorch+HF baseline 的 1.3× |

### 4.3 工程验收

| ID | 指标 | 通过标准 |
|---|---|---|
| E-01 | **代码覆盖率**：新增 kernel 有单元测试覆盖 | ≥ 80% 行覆盖 |
| E-02 | **API 兼容性**：昇腾版 Layer 与 NVIDIA 版 Layer 同名同形 | 仅换后端名字即可在 NVIDIA/Ascend 间切换 |
| E-03 | **CI 集成**：PR 时自动跑 smoke test | smoke test 通过 |
| E-04 | **文档完整性**：每个新增算子有 `kernelname.rst` + 教程 + example | 100% 覆盖 |

---

## 5. 核心：Triton-distributed 当前的 Gap

### 5.1 总览

经调研，Triton-distributed 当前在昇腾后端的 gap 集中在**三层**：

| 层 | NVIDIA 现状 | 昇腾现状 | Gap 等级 |
|---|---|---|---|
| **A. 通信原语** | NVSHMEM 完整覆盖 | ACLSHMEM 原语已暴露但部分缺失 | 🟡 中 |
| **B. EP/MoE 算子** | 7 个 kernel + 4 个 Layer | **零** | ❌ 巨大 |
| **C. 编译器基础设施** | megakernel 框架、threadblock swizzle | 框架已有，Ascend 适配未完成 | 🟡 中 |

### 5.2 Layer A：通信原语 Gap

来源：[python/triton_dist/language/extra/ascend/libaclshmem_device.py](file:///d:/code/Triton-distributed/python/triton_dist/language/extra/ascend/libaclshmem_device.py)

**已暴露**（可用的 ACLSHMEM device API）：

- `my_pe` / `n_pes` / `team_my_pe` / `team_n_pes`
- `int_p` / `remote_ptr`
- `barrier_all` / `barrier_all_vec` / `barrier` / `barrier_vec`
- `getmem` / `getmem_nbi` / `putmem` / `putmem_nbi`
- `putmem_signal` 系列（含 block / warp 粒度）
- `signal_op` / `signal_wait_until` / `atomic_*`

**缺失或不完备**：

| 缺失项 | 影响 | 优先级 |
|---|---|---|
| `quiet` / `fence` 的 Triton 绑定 | fused megakernel 需要 | 🟡 中 |
| `barrier_all_block` / `barrier_all_warp` 变体 | warp-level 同步 | 🟢 低 |
| `getmem_block` / `getmem_warp` / `putmem_block` / `putmem_warp` 变体 | 与 NVIDIA 端 API 对齐，便于跨后端代码复用 | 🟡 中 |
| `getmem_nbi_block/warp` / `putmem_nbi_block/warp` 变体 | 同上 | 🟡 中 |
| `signal_wait_until` 对所有 dtype 的覆盖 | 跨平台一致性 | 🟢 低 |
| `team_sync` 系列（团队操作） | 多机 team 操作 | 🟢 低 |
| **量化数据类型的 RMA**（fp8/uint8 等） | DeepEP-style FP8 dispatch | ❌ 高 |
| **cross-rank 同步与 barrier** 高效实现 | inter-node RDMA 路径 | 🟡 中 |

### 5.3 Layer B：EP/MoE 算子 Gap（**最大缺口**）

| NVIDIA 文件 | 昇腾版本 | 缺口 | 阶段 |
|---|---|---|---|
| `kernels/nvidia/ep_a2a.py` | ❌ 不存在 | 通用 dispatch / combine | P0 |
| `kernels/nvidia/ep_a2a_intra_node.py` | ❌ 不存在 | 节点内 dispatch / combine | P0 |
| `kernels/nvidia/ep_all2all_fused.py` | ❌ 不存在 | **megakernel fused** | P1 |
| `kernels/nvidia/low_latency_all_to_all.py` | ❌ 不存在 | 低延迟模式 | P0 |
| `kernels/nvidia/low_latency_all_to_all_v2.py` | ❌ 不存在 | 低延迟 V2（FP8+双 buffer） | P0 |
| `kernels/nvidia/group_gemm.py` | ❌ 不存在 | 专家分组 GEMM | P0 |
| `kernels/nvidia/swiglu.py` | ❌ 不存在 | SwiGLU | P0 |
| `layers/nvidia/ep_a2a_layer.py` | ❌ 不存在 | EpAllToAllLayer | P0 |
| `layers/nvidia/ep_a2a_fused_layer.py` | ❌ 不存在 | EpAll2AllFusedOp | P1 |
| `layers/nvidia/ep_ll_a2a_layer.py` | ❌ 不存在 | EPLowLatencyAllToAllLayer | P0 |
| `layers/nvidia/ep_moe.py` | ❌ 不存在 | 完整 MoE 层 | P0 |
| `kernels/ascend/` 整个目录 | ❌ 不存在 | — | — |

**结论**：**整个 `kernels/ascend/` 和 `layers/ascend/` 目录需要从零建起来**。这是项目最重的体力活。

### 5.4 Layer C：编译器基础设施 Gap

`python/triton_dist/mega_triton_kernel/` 提供了 megakernel 的编译时融合框架，但在昇腾后端：

| 子模块 | NVIDIA | Ascend | Gap |
|---|---|---|---|
| `core/task_base.py` | ✅ | ⚠️ 需验证 Ascend 后端等价性 | 🟡 |
| `core/scheduler.py` | ✅ | ⚠️ Ascend 上的 atomic + work-stealing 适配 | 🟡 |
| `core/code_generator.py` | ✅ | ⚠️ Ascend CCE 码生成路径未跑通 | 🟡 |
| `kernels/linear.py` 等子 kernel | ✅ | ⚠️ 需逐一在 Ascend 上跑通 | 🟡 |
| Triton 编译器对 Ascend 的支持 | ✅ 完整 | ⚠️ 通过 `3rdparty/triton-ascend`，但 megakernel 类任务的 code-gen 经验不足 | 🟡 |

**结论**：编译器框架本身在 Ascend 已有雏形，但子 kernel 需要逐一验证和补全。

### 5.5 关于 Ascend 的"非 fused 起点"

当前仓库 `3rdparty/shmem/examples/dispatch/` 下已经有两个**用 CCE 写的参考实现**：

- `dispatch_classic/` — 经典 dispatch（仅 MTE 路径）
- `dispatch_doubleplane/` — 双平面 dispatch（MTE+SDMA 混合，暂不支持 Ascend950）

它们是**项目起点的对照基准**，但有几个限制：

1. `expert_per_pe ≤ 1024`（栈上分配固定）
2. 仅支持 FP16 / BF16 / INT32，不支持 FP8
3. 没有 fused 版本（dispatch 与 groupgemm 是两个 kernel）
4. 没有 MoonEP 风格的动态均衡
5. 不在 Triton 语言中——本项目要做的核心工作是**用 Triton 语言把这些能力重写**，并补齐 DeepEP/MoonEP/MegaMoE 的所有功能

---

## 6. 昇腾 NPU 上需要新实现的算子清单

### 6.1 按目标项目拆分

#### 6.1.1 为实现 DeepEP 等价能力（P0–P1）

| 算子 | Triton 实现要点 | 对应 ACLSHMEM 接口 |
|---|---|---|
| **`dispatch_token_intra_node`** | `putmem_warp` 把每个 token 写到目标 rank 的 expert-grouped 槽位；用 `signal_op` 通知接收方 | `aclshmem_*putmem_warp`, `aclshmemx_signal_op` |
| **`combine_token_intra_node`** | `getmem_warp` 拉远端 expert 输出，加权求和写到本地 token 原位 | `aclshmem_*getmem_warp`, `aclshmemx_signal_op` |
| **`online_fp8_quantize`** | 在 dispatch 前对每个 token 做 per-group FP8 量化 | （本地计算，不需通信） |
| **`low_latency_dispatch_v2`** | 单 kernel 包含 quant + putmem_signal + 双 buffer 切换 | `aclshmemx_putmem_signal_warp` |
| **`token_scatter_indices`** | 生成 token sort indices（按 expert rank / expert idx / token idx 排序） | （本地计算） |
| **`group_gemm`** | 专家分组 GEMM（FP8 输入 + BF16 输出） | （本地计算 + 切分好的输入） |
| **`swiglu`** | SwiGLU 激活融合 | （本地计算） |
| **`ep_recv_count_bincount`** | AllGather 各 rank 的 expert 接收 token 数 | `aclshmem_barrier_all` + `aclshmemx_atomic_*` |

#### 6.1.2 为实现 MegaMoE 等价能力（P1–P2）

| 算子 | Triton 实现要点 |
|---|---|
| **`fused_dispatch_groupgemm`** | `dispatch_token_intra_node` + `group_gemm` 在一个 Triton kernel 内，靠任务计数器分发 |
| **`fused_groupgemm_combine`** | `group_gemm` + `combine` 在一个 Triton kernel 内，靠 barrier + scatter |
| **`mega_moe_fused_kernel`** | **整个 MoE block 一核完成**：dispatch + linear1 + swiglu + linear2 + combine |

注：第三个是**真正的 MegaMoE 等价**，需要把现有 NVIDIA 上的 2 个 fused kernel（`mega_kernel_dispatch_token_moe_grouped_gemm` + `mega_kernel_moe_grouped_gemm_combine_token`）进一步合并为 1 个。

#### 6.1.3 为实现 MoonEP 等价能力（P2）

| 算子 | Triton 实现要点 |
|---|---|
| **`redundant_expert_planner`** | 在线 GPU kernel，根据当前路由表决定哪些 expert 需要复制到哪些 rank 作为冗余副本；输出 `cu_seqlens[E+B]` |
| **`prefetch_redundant_expert`** | 用 NVSHMEM/ACLSHMEM 的 RMA 把冗余 expert 的权重 prefetch 到本地 prefetch 槽位 |
| **`dispatch_with_balanced_load`** | 基于 planner 输出的布局执行 dispatch，保证每个 rank 收到 S×K 个 token |
| **`gradient_reduce_redundant_experts`** | 反向时把冗余 expert 的梯度 reduce 回其 home rank |
| **`permuted_unpermute_fused_kernel`** | fused permute/unpermute（MoonEP 的 zero-copy 关键） |

### 6.2 按硬件能力依赖

| 硬件能力 | 用于什么算子 |
|---|---|
| **AICore 矩阵单元（CUBE）** | group_gemm、linear、swiglu |
| **AIVCore 向量单元** | dispatch/combine 的 token-level 操作 |
| **SDMA 引擎** | `dispatch_doubleplane` 大段 payload |
| **RDMA / HCCS / 跨节点互联** | inter-node dispatch/combine |
| **UB（Unified Buffer）** | dispatch 通信 scratch（已有） |
| **L2 / HBM** | expert weight 缓存 |

### 6.3 算子 API 设计原则

1. **与 NVIDIA 后端同名同形**：便于跨后端复用上层代码
2. **常量用 `tl.constexpr`**：让 Triton 编译器优化
3. **dtype 走 Triton 原生类型**：`tl.float16` / `tl.bfloat16` / `tl.float8e4nv`（待 Triton-Ascend 支持）
5. **通信走 `libaclshmem_device` 包装的 ACLSHMEM device API**

---

## 7. 编译器基础设施是否需要改进

### 7.1 结论：需要改进，但**不需要重做**

具体需要改进的点：

### 7.2 必须改进（blocking）

| 改进项 | 影响范围 | 工作量 |
|---|---|---|
| **FP8 dtype 在 Triton-Ascend 的支持** | DeepEP / MoonEP / MegaMoE 全部依赖 | 需要和 `3rdparty/triton-ascend` 协同推进 |
| **`fp8e4nv` / `fp8e4b15` 等具体 FP8 格式** | low-latency V2 / MoonEP planner | 同上 |
| **warp-level / block-level ACLSHMEM 绑定** | putmem_warp / barrier_all_warp | 见 §5.2 列表 |
| **`tl.atomic_add` 在 Ascend 上的等价支持** | 任务计数器、planner 写入 | 需验证 |
| **megakernel 的 codegen 在 Ascend 上的等价性** | fused dispatch+groupgemm | 需测试 |

### 7.3 应该改进（enhancement）

| 改进项 | 影响范围 |
|---|---|
| **Tile-centric 高层语义在 Ascend 上的等价性** | `dl.notify` / `dl.wait` / `dl.symm_at` 在 Ascend 上的 tile-粒度支持 |
| **Triton `barrier_all_on_stream` 在 Ascend 上的流绑定** | 与 host 端 stream 协同 |
| **AOT 编译对 Ascend 的支持** | 性能（消除 launch overhead） |
| **Auto-tuner 在 Ascend 上的 tile 大小搜索** | 性能调优 |

### 7.4 不需要改进（已有）

- `mega_triton_kernel/` 框架本身（任务调度器、依赖分析、子 kernel 注册）——**Ascend 后端可以直接复用**
- `language/extra/ascend/libaclshmem_device.py` ——**已暴露的通信原语可直接用**
- `language/extra/cuda/language_extra.py` 与 `language/extra/ascend/language_extra.py` 的**接口对齐**工作

### 7.5 编译器改进的优先级

```
P0（必须）: FP8 dtype + warp/block ACLSHMEM + atomic_add
P1（重要）: megakernel codegen 验证 + tile-centric 语义
P3（可选）: AOT + auto-tuner
```

---

## 8. 实施路径与里程碑

1阶段：
工作描述：1. 开发适配Ascend后端的基础 Layer/Kernel 算子原型：采用 Triton 语言实现通信与计算核心算子，结合昇腾 NPU 硬件特性进行指令级优化，构建覆盖标准推理与训练场景的基础算子库；2. 开展算子功能验证与性能调优：开发单元测试与精度对比脚本，完成算子数值正确性验证与性能基线测试，确保达到 GPU 版本 80% 的性能目标。
任务描述：本任务聚焦于 MoE 架构中核心的分发与合并通信原语，以及专家计算相关的 GEMM 与激活函数 Kernel。补齐Triton-Distributed上NPU后端的基础 Layer/Kernel
任务目标：基于triton-distributed框架，补齐DeepEP等价的EP/MoE基础算子栈，并交付高层Layer API（EpAllToAllLayer/EpAll2AllFusedOp等），完成在昇腾NPU上完整的DeepEP的全部功能与等价性能
交付成果：1.算子层以及Layer层文件(triton_dist/kernels/ascend，triton_dist/layers/ascend 2.框架层拓展(triton_dist/language/extra/ascend) 3.测试与文档

2阶段：
工作描述：1. 完成通算融合架构与 Runtime 调度机制设计：面向 MoE 模型通信瓶颈消解需求，设计 Mega-Kernel 融合方案与动态负载均衡策略，定义 Runtime 运行时接口、调度流程及显存管理机制；2. 开发 MegaMoE 融合算子与 Runtime 核心模块，结合 MoonEP 动态冗余专家策略开发在线 Planner Kernel，构建支持零拷贝数据流转的 Runtime 运行时；3. 开展端到端集成测试与性能评估，完成融合算子性能对比与负载均衡效果验证。
任务描述：开展 MegaMoE 通算融合算子与配套 Runtime 运行时的研发。同时，构建支持动态负载均衡的 Runtime 运行时环境，集成 MoonEP 的动态冗余专家与在线 Planner 调度策略，解决专家负载不均导致的长尾延迟问题，实现显存零拷贝的数据流转。
任务目标：1.MoonEp拓展：实现MoonEP的动态负载均衡+zero copy能力 2.MegaMoE能力：实现高性能的通算融合算子 3.Runtime交付：交付面向MoE大模型的Runtime
交付成果：1.融合算子库：高性能通算融合的 MegaMoE Kernel 的Triton源码，以及支持动态调度的 Runtime 核心代码 2.测试与文档



### 8.1 整体时间线

```
P0 (Month 1–2)        P1 (Month 3–4)         P2 (Month 5–7)          P3 (Month 8)
   │                     │                     │                       │
   ▼                     ▼                     ▼                       ▼
基础通信+EP通信kernel   跨节点+fused           MoonEP+MegaMoE            端到端
功能集：G1+G2+G6-part   功能集：G3+G5          功能集：G4+G6-rest       验证：G7
```

### 8.2 P0 详细任务（第 1–2 月）

| 任务 | 负责人 | 交付 | 验收 |
|---|---|---|---|
| T01: ACLSHMEM 原语补全（warp/block 变体 + FP8 RMA） | 后端组 | libaclshmem_device.py 扩展 | 单元测试 |
| T02: `ep_a2a_intra_node_ascend.py`（非 fused） | kernel 组 | kernels/ascend/ep_a2a_intra_node_ascend.py | F-01/F-02 |
| T03: `low_latency_all_to_all_ascend.py` + `_v2_ascend.py` | kernel 组 | kernels/ascend/low_latency_all_to_all*.py | F-01/F-02 |
| T04: `group_gemm_ascend.py` + `swiglu_ascend.py` | kernel 组 | kernels/ascend/*.py | F-05 |
| T05: `ep_a2a_layer.py` + `ep_ll_a2a_layer.py` + `ep_moe.py` | layer 组 | layers/ascend/*.py | E-02 |
| T06: Triton-Ascend FP8 dtype 支持 | 编译器组 | `3rdparty/triton-ascend` 改动 | FP8 RMA 跑通 |

### 8.3 P1 详细任务（第 3–4 月）

| 任务 | 交付 | 验收 |
|---|---|---|
| T07: 跨节点 dispatch / combine | kernels/ascend/ep_a2a_inter_node_ascend.py | F-04 |
| T08: `ep_all2all_fused_ascend.py`（dispatch+groupgemm, groupgemm+combine 两段） | kernels/ascend/ep_all2all_fused_ascend.py | P-05 |
| T09: `ep_a2a_fused_layer.py` 昇腾版 | layers/ascend/ep_a2a_fused_layer.py | F-04, P-05 |
| T10: `dispatch_doubleplane_triton` Triton 版 | 3rdparty/shmem/examples/dispatch/dispatch_doubleplane_triton | P-01 提升 |
| T11: IBGDA 异步 RDMA 路径 | kernels/ascend/ep_a2a_ibgda.py | P-03 |

### 8.4 P2 详细任务（第 5–7 月）

| 任务 | 交付 | 验收 |
|---|---|---|
| T12: `moe_redundant_expert_planner_ascend.py`（MoonEP planner） | kernels/ascend/moe_redundant_expert_planner_ascend.py | F-03 |
| T13: `prefetch_redundant_expert` + `dispatch_with_balanced_load` | kernels/ascend/*.py | P-06 |
| T14: `gradient_reduce_redundant_experts` | kernels/ascend/*.py | F-03（反向） |
| T15: `moe_fused_megakernel_ascend.py`（真 MegaMoE 等价） | kernels/ascend/moe_fused_megakernel_ascend.py | P-07 |
| T16: `ep_moe_redundant.py` + `ep_moe_fused.py` | layers/ascend/*.py | F-04, P-07 |

### 8.5 P3 详细任务（第 8 月）

| 任务 | 交付 | 验收 |
|---|---|---|
| T17: Qwen3-MoE-30B 推理端到端 | run_end_to_end_qwen3_moe.sh + 输出 | F-05, P-08 |
| T18: DeepSeek-V3-Lite 推理端到端 | 脚本 | F-05 |
| T19: 与 DeepEP / NVIDIA Triton-distributed 性能对比 benchmark | bench_ascend_ep.py + 报告 | 性能报告 |
| T20: 文档 + 教程 + CI 集成 | docs/ascend/*.md, tutorials/ascend-*.rst | E-03, E-04 |

---

## 9. 风险与依赖

### 9.1 关键依赖

| 依赖 | 影响 | 应对 |
|---|---|---|
| **`3rdparty/triton-ascend` 编译器对 FP8 dtype 的支持** | P0 任务 T06 阻塞 | 与编译器组同步推进；如有延迟，P0 中先用 FP16 |
| **`3rdparty/shmem`（ACLSHMEM）API 稳定性** | 所有 kernel | 锁版本；定期 sync 上游 |
| **`mega_triton_kernel/` 在 Ascend 上的 code-gen 验证** | P1 任务 T08 | 先做简化版 fused，逐步逼近 |
| **昇腾 NPU 硬件可获得性** | benchmark | 提前申请 Atlas 800T A2 / A3 集群 |

### 9.2 技术风险

| 风险 | 概率 | 影响 | 缓解 |
|---|---|---|---|
| Triton-Ascend 不支持部分 Triton 语言特性 | 中 | 阻塞某些 fused 写法 | 用 CCE 写关键 kernel，封装成 Triton-callable |
| ACLSHMEM 跨节点性能不达预期 | 中 | P1 进度 | 走 HCCS（节点内）+ RoCE（节点间）混合路径 |
| MoE megakernel 在 Ascend 上 codegen 失败 | 中 | P2 进度 | 分两步：先 2 个 mega-kernel，再合 1 个 |
| MoonEP 的"完美均衡"在 Ascend 上无法达成 | 低 | P2 部分功能 | 退化为"近均衡"，文档化差异 |
| FP8/FP4 量化在 Ascend 上的硬件支持不完整 | 中 | 性能 | 用 BF16 + 量化模拟 |

### 9.3 资源需求

| 资源 | 数量 | 用途 |
|---|---|---|
| 工程师 | kernel 2 人 + layer 1 人 + 编译器 1 人 + SRE/PM 1 人 | 全程 |
| 硬件 | 1 台 8 卡 Atlas 800T A2 服务器 + 1 台 4×2 节点集群 | dev + benchmark |
| 软件 | CANN 9.0+、Triton-Ascend latest | 编译环境 |

---

## 10. 参考资料

### 10.1 前置文档（本仓库）

- [DeepEP_MoonEP_MegaMoE_说明文档.md](file:///d:/code/Triton-distributed/DeepEP_MoonEP_MegaMoE_说明文档.md) — 三者介绍、对比与可行性分析
- [通算融合调研报告.md](file:///d:/code/Triton-distributed/通算融合调研报告.md) — 更大的背景调研

### 10.2 上游项目

- [DeepEP GitHub](https://github.com/deepseek-ai/DeepEP)
- [MoonEP GitHub](https://github.com/MoonshotAI/MoonEP)
- [DeepGEMM（含 MegaMoE）GitHub](https://github.com/deepseek-ai/deepgemm)
- [Triton-distributed 官方文档](https://triton-distributed.readthedocs.io/)

### 10.3 本仓库关键文件

- [python/triton_dist/language/extra/ascend/libaclshmem_device.py](file:///d:/code/Triton-distributed/python/triton_dist/language/extra/ascend/libaclshmem_device.py) — ACLSHMEM 设备端 Triton 绑定
- [python/triton_dist/language/extra/ascend/algorithm.py](file:///d:/code/Triton-distributed/python/triton_dist/language/extra/ascend/algorithm.py) — Ascend 端 swizzle 算法
- [python/triton_dist/test/ascend/](file:///d:/code/Triton-distributed/python/triton_dist/test/ascend/) — 现有 Ascend 测试（基础通信）
- [3rdparty/shmem/examples/dispatch/dispatch_classic/](file:///d:/code/Triton-distributed/3rdparty/shmem/examples/dispatch/dispatch_classic/) — CCE 写的经典 dispatch 参考实现
- [3rdparty/shmem/examples/dispatch/dispatch_doubleplane/](file:///d:/code/Triton-distributed/3rdparty/shmem/examples/dispatch/dispatch_doubleplane/) — CCE 写的双平面 dispatch 参考实现
- [3rdparty/shmem/examples/combine/](file:///d:/code/Triton-distributed/3rdparty/shmem/examples/combine/) — combine 的 CCE 参考实现
- [python/triton_dist/kernels/nvidia/](file:///d:/code/Triton-distributed/python/triton_dist/kernels/nvidia/) — 需对照移植到 Ascend 的 NVIDIA kernel 集合
- [python/triton_dist/layers/nvidia/](file:///d:/code/Triton-distributed/python/triton_dist/layers/nvidia/) — 需对照移植到 Ascend 的 NVIDIA layer 集合
- [python/triton_dist/mega_triton_kernel/](file:///d:/code/Triton-distributed/python/triton_dist/mega_triton_kernel/) — megakernel 编译框架
- [docs/primitives.md](file:///d:/code/Triton-distributed/docs/primitives.md) — Triton-distributed 原语清单

### 10.4 Ascend 相关

- [3rdparty/shmem/README.md](file:///d:/code/Triton-distributed/3rdparty/shmem/README.md) — ACLSHMEM 总览
- `3rdparty/shmem/include/device/` — ACLSHMEM 设备端 API 头文件
- `3rdparty/shmem/docs/principles.md` — ACLSHMEM 内部原理

### 10.5 文档版本

- v1.0（2026-08-25）：初稿
