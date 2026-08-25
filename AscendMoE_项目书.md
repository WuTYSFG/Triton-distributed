# 项目书：在昇腾 NPU 上基于 Triton 与 Triton-distributed 实现 DeepEP / MoonEP / MegaMoE

> **项目代号**（暂定）：AscendMoE-Fusion
>
> **所属领域**：MoE 大模型分布式训练 / 推理的"通算融合"基础设施
>
> **作者**：调研与方案设计文档
>
> **撰写时间**：2026-08-25
>
> **前置文档**：[DeepEP_MoonEP_MegaMoE_说明文档.md](file:///d:/code/Triton-distributed/DeepEP_MoonEP_MegaMoE_说明文档.md)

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

### 1.1 行业趋势

随着 MoE（Mixture-of-Experts）模型成为大模型扩展参数规模的主流架构（GPT-5、Gemini-3 Pro、DeepSeek-V3/V4、Qwen3、Kimi-K2/K3 等），**专家并行（EP）带来的 All-to-All 通信开销**已成为训练和推理的关键瓶颈。实证数据显示，MoE 层的通信可占整个模型执行时间的 **30%–80%**。

围绕"如何消解这个瓶颈"，2025–2026 年涌现出三条互补的技术路线：

| 路线 | 代表项目 | 主导方 | 核心思路 |
|---|---|---|---|
| **A. 通信优化** | [DeepEP](https://github.com/deepseek-ai/DeepEP) | DeepSeek | 最快的 EP 通信 kernel（dispatch/combine） |
| **B. 调度均衡** | [MoonEP](https://github.com/MoonshotAI/MoonEP) | Moonshot AI | 动态冗余专家 → 完美 S×K 均衡 |
| **C. Kernel 融合** | [MegaMoE](https://github.com/deepseek-ai/deepgemm)（含 Mega MoE） | DeepSeek | 整段 MoE block 融合到 1 个 megakernel |

详细对比见前置文档 §2–§5。

随着 MoE（Mixture-of-Experts）模型成为大模型扩展参数规模的主流架构（GPT-5、Gemini-3 Pro、DeepSeek-V3/V4、Qwen3、Kimi-K2/K3 等），专家并行（EP）带来的 All-to-All 通信开销已成为训练和推理的关键瓶颈。实证数据显示，MoE 层的通信可占整个模型执行时间的 30%–80%。围绕"如何消解这个瓶颈"，行业内涌现了一系列基于cuda的技术互补路线，例如DeepEP、MoonEP、MegaMoE等。昇腾 NPU 在 MoE 通算融合领域基本空白，而 DeepEP/MoonEP/MegaMoE 的方案都基于"PGAS 对称内存 + warp specialization"的设计哲学，ACLSHMEM 已经具备 PGAS 抽象能力——技术上完全可移植。
当前triton-distributed技术上已适配 NVSHMEM / ROCSHMEM / ACLSHMEM 多后端通信原语，在NVIDIA 上 DeepEP 等价能力，部分指标超过 DeepEP。而Ascend 后端仅有通信原语，对于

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

## 2. 项目研究目标

### 2.1 总目标

在昇腾 NPU 上，基于 Triton 语言和 Triton-distributed 编译器框架，**实现 DeepEP / MoonEP / MegaMoE 三类 MoE 通算融合方案的等价能力**，让基于昇腾的 MoE 训练 / 推理达到与 NVIDIA Hopper + DeepEP 同等数量级的性能与可用性。

### 2.2 具体目标（按时间盒拆分）

| 目标 | 阶段 |
|---|---|
| **G1**：在昇腾上复现 DeepEP 的 normal-mode dispatch/combine（高吞吐） | P0 |
| **G2**：在昇腾上复现 DeepEP 的 low-latency dispatch/combine（含在线 FP8） | P0 |
| **G3**：在昇腾上实现 DeepEP 的 IBGDA / 跨节点 RDMA 异步路径 | P1 |
| **G4**：在昇腾上实现 MoonEP 的动态冗余专家 + 在线 planner kernel | P2 |
| **G5**：在昇腾上实现 MoE block fused megakernel（dispatch + Linear1 + SwiGLU + Linear2 + combine 一步完成） | P2 |
| **G6**：完善 Triton-distributed 在昇腾的编译器基础设施，使上述 kernel 都能以 Triton 语言表达 | 横跨 P0–P2 |
| **G7**：在真实 MoE 模型（Qwen3-MoE / DeepSeek-V3 小规模）上端到端验证 | P3 |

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
