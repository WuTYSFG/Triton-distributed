# dispatch_classic/README.md 逐行详解（初学者友好版）

> 本文档基于 [dispatch_classic/README.md](file:///d:/code/Triton-distributed/3rdparty/shmem/examples/dispatch/dispatch_classic/README.md) 的内容，针对初学者做逐段拆解、术语补全、流程图解与代码对照。

---

## 第 0 步：先搞清楚背景概念

在读原 README 之前，先把依赖的概念一一理清。

### 0.1 什么是 MoE？

**MoE（Mixture-of-Experts，混合专家）** 是大模型里的一种架构：

```
传统 Transformer 块：
    Attention → FFN（一个巨大的全连接网络）
                            ↑
                     所有 token 都走它

MoE Transformer 块：
    Attention → MoE层（多个"专家"FFN）
                     ↑
              ┌──专家0─┐  ┌──专家1─┐  ┌──专家2─┐  ┌──专家3─┐
              │ FFN_0  │  │ FFN_1  │  │ FFN_2  │  │ FFN_3  │  ... 共 E 个
              └────────┘  └────────┘  └────────┘  └────────┘

每个 token 只选 top-k 个专家（比如 k=2）
专家数 E 通常是 8、16、64、256
```

**好处**：模型参数量可以非常大（数千亿），但每个 token 只激活其中一小部分专家，所以**计算量可控**。

### 0.2 什么是专家并行（EP）？

如果所有专家都塞在一张卡上，显存装不下。因此：

```
总共有 E 个专家，分散在 N 张 NPU 卡上：
  NPU 0: 专家 0, 1, 2, ..., expertPerPe-1
  NPU 1: 专家 expertPerPe, ..., 2*expertPerPe-1
  NPU 2: ...
  NPU 3: ...
  ...共 N 张卡，每张 expertPerPe 个专家，E = N × expertPerPe
```

- **PE**（Processing Element）= 一张 NPU 卡，下文 PE 与 NPU 混用
- `expertPerPe` 是**每张卡**上的专家数

### 0.3 什么是 Dispatch？

```
场景：本 PE（NPU 2）上有 8 个 token，每个 token 选了 top-2 专家
      假设总共有 8 个专家，分散在 4 张卡上，每张卡 2 个

token_0 → 选 Expert 1（在 NPU 0）、Expert 5（在 NPU 2）
token_1 → 选 Expert 2（在 NPU 1）、Expert 4（在 NPU 2）
token_2 → 选 Expert 0（在 NPU 0）、Expert 7（在 NPU 3）
...以此类推

Dispatch 要做的事：
  把 token_0 的一部分信息发到 NPU 0（给 Expert 1 处理）
  把 token_1 的一部分信息发到 NPU 1（给 Expert 2 处理）
  ...
```

本质上是 **All-to-All 通信**。**为什么要 Dispatch？** 因为 token 在 NPU 2 上，但负责它的专家可能在 NPU 0 上，要让 token 跑到专家所在的卡上"算"。

### 0.4 什么是 Combine？

```
Dispatch 后，每个 token 被"切碎"发到不同卡上的不同专家处理
处理完后，结果要"聚回来" → 这就是 Combine（All-to-All 反向）
```

### 0.5 什么是"对称窗口"（SHMEM window）？

```
SHMEM = Symmetric Memory，对称内存
      = 所有 PE 在同一虚拟地址上看到的同一块内存

      PE 0                          PE 1
  ┌──────────────┐              ┌──────────────┐
  │ 本地 GM 内存  │              │ 本地 GM 内存  │
  │              │              │              │
  │   ┌──────────┤              │              │
  │   │ SHMEM    │◄───── RDMA ─┤─► SHMEM    │
  │   │ window   │              │   window    │
  │   │ (对称)    │              │   (对称)    │
  │   └──────────┤              │              │
  └──────────────┘              └──────────────┘

PE 0 写到自己的 SHMEM window，PE 1 能直接看到（通过 RDMA / HCCS）
"写本地就是写到对方"是 SHMEM 的核心
```

### 0.6 什么是 AIV core？

```
NPU 的计算核心分两种：
  - AIC (AI Cube)        → 做矩阵乘法（GEMM），对应 NVIDIA 的 Tensor Core
  - AIV (AI Vector)      → 做向量运算 + 数据搬运，对应 NVIDIA 的 SM 中的 SIMD 部分

dispatch_classic 用的是 AIV core，因为：
  - 数据搬运需要 DMA 引擎 → AIV 配 MTE
  - 调度需要简单循环 → AIV 比 AIC 更适合
```

### 0.7 什么是 MTE？

```
MTE = Memory Transfer Engine，内存搬运引擎
     = 硬件 DMA 单元，独立于计算核心
     = NVIDIA 上对应 TMA（Tensor Memory Accelerator）或 cp.async

aclshmemx_mte_put_nbi(...)  // 用 MTE 引擎异步搬运数据
   ↑              ↑
   命名空间       non-blocking, 立即返回
```

---

## 第 1 段：标题与第一行概览

> **原文**：
> ```
> # 经典 MoE Dispatch 示例
>
> 本示例实现非量化 MoE 的经典 dispatch 算子，对应设计文档 `DOC/moe_dispatch_combine_non_quant_architecture.md`。
> Dispatch 的职责是根据 `expert_ids` 将本 PE 的 token/topK 路由到目标 expert 所在 PE，
> 并生成 combine 阶段需要的辅助信息。
> ```

### 逐词解释

| 词 | 含义 |
|---|---|
| **非量化** | 数据用原始 float / bf16，不用 FP8 / INT8 压缩 |
| **经典 dispatch** | "经典"= **直白、易懂** 的版本（对比后面会出现的"双平面"优化版）|
| **`expert_ids`** | 一个 `int32` 数组，记录每个 token 选中了哪个 expert |
| **辅助信息** | `assist_info_for_combine`，combine 阶段要把结果发回原 PE，必须知道每个结果来自哪个 token、哪个 rank |

---

## 第 2 段：功能说明（输入 / 输出）

> **原文**：## 功能说明
> 输入包括：
> - `x`：本 PE 的 token hidden states。
> - `expert_ids`：每个 token/topK 对应的全局 expert id。
>
> 输出包括：
> - `expand_x`：按目标 expert 聚合后的 token 数据。
> - `assist_info_for_combine`：combine 回传使用的辅助信息，格式为 `[src_rank_id, src_token_id, src_topk_id]`。
> - `ep_recv_count`：按 `(local_expert_id, src_rank_id)` 排列的累计接收计数。
> - `expert_token_nums`：每个本地 expert 实际收到的 token 数。

### 2.1 输入详解

#### `x` —— token hidden states

```
形状：[bs, h]
  bs = batch size（每个 PE 上的 token 数）
  h  = hidden size（每个 token 的特征维度）

例子：bs=8, h=16  → 8 个 token，每个 16 维
```

#### `expert_ids` —— 路由表

```
形状：[bs, topk]

例子：bs=8, topk=2 → 16 个 expert 选择
每个 token_0 选了 topk=2 个 expert
本 PE 上的 expert_ids 总共 bs×topk 个整数

具体例子（每个 PE 上 bs=2, topk=2, expertPerPe=2, 共 4 个 PE）：
  PE 0:
    token_0: [Expert 1, Expert 5]    → 本卡+跨卡
    token_1: [Expert 0, Expert 6]
```

### 2.2 输出详解

#### `expand_x` —— 聚合后的 token

```
形状：[num_received_tokens, h]

含义：所有从其他 PE 收到的、本卡所有 expert 需要的 token 集合

例：PE 1 的 2 个 expert（Expert 2, Expert 3）共需要从 4 个 PE 收集 token
    → expand_x 里按 (local_expert, src_rank) 顺序排列所有这些 token
```

#### `assist_info_for_combine` —— combine 阶段需要的元数据

```
格式：[src_rank_id, src_token_id, src_topk_id]，每个 token 一个三元组

为什么需要？
  Combine 时，本 PE 把 expert 计算结果发回去，要告诉目标 PE：
    "我这个结果是 token_id 这个 token 的 topk_id 那个专家算的"
  否则目标 PE 不知道把结果摆到哪

例：
  expand_x[0] = token_5（来自 PE 0，token 5，topK 1）
  → assist_info[0] = [0, 5, 1]
```

#### `ep_recv_count` —— 累计接收计数（前缀和）

```
形状：[num_local_experts × num_pe]
索引：(local_expert_id, src_rank_id)

含义：到当前 (expert, src_rank) 为止，已经收到了多少 token

例：expert 0, src_rank 0 收到 3 个；expert 0, src_rank 1 收到 2 个
  ep_recv_count[expert=0, src_rank=0] = 3
  ep_recv_count[expert=0, src_rank=1] = 5    ← 3+2
  ep_recv_count[expert=1, src_rank=0] = 8    ← 5 + 第 2 个 expert 第 0 个 src_rank 收到的 3 个
```

#### `expert_token_nums` —— 每个本地 expert 收到的 token 数

```
形状：[num_local_experts]
  expert_token_nums[0] = 5
  expert_token_nums[1] = 3
```

### 2.3 输出顺序约定

> 原文："输出顺序固定为 `(local_expert_id, src_rank_id)`"

```
嵌套循环：for local_expert in experts:
            for src_rank in peers:
                → 按这个顺序排列所有 token

为什么这么约定？
  1. 确定性：相同的输入总产生相同的输出 → 便于测试和校验
  2. 后续 combine / GEMM / 校验都按这个顺序走
```

---

## 第 3 段：实现逻辑

> **原文**：## 实现逻辑
> Kernel 启动 `pe_size` 个 AIV core。发送阶段中，`core_id == dst_rank` 的 core 负责写入对应目标 PE 的对称窗口。
>
> 主要流程：
> 1. 每个 active core 扫描本 PE 的 `expert_ids`，统计发往自己负责目标 PE 的每个 local expert 的 token 数。
> 2. 对每个命中的 token/topK，通过 MTE `put_nbi` 写 payload 到目标 PE 的 SHMEM window。
> 3. 写入 `assist_info_for_combine`、token ready flag 和 segment count 信号。
> 4. 所有发送 core 完成后，接收端等待各来源 rank 的 count 信号。
> 5. 根据 count 构造 `ep_recv_count` 和 `expert_token_nums`，再按确定顺序 compact 到最终输出。

### 3.1 关键设计：每个 core 负责一个目标 PE

```
PE 0 上启动 4 个 AIV core（假设 pe_size=4）：

  Core 0 → 专门负责把本 PE 上的 token 发往 PE 0
  Core 1 → 专门负责把本 PE 上的 token 发往 PE 1
  Core 2 → 专门负责把本 PE 上的 token 发往 PE 2
  Core 3 → 专门负责把本 PE 上的 token 发往 PE 3

每个 core 干的事：
  1. 扫描 expert_ids，找出所有路由到 "我的目标 PE" 的 token
  2. 把这些 token 写到目标 PE 的 SHMEM window
```

### 3.2 五步流程图解

```
Time ────────────────────────────────────────────────────────►

Step 1: 统计计数
  每个 active AIV core（core_id = dst_rank）扫描 expert_ids
  统计本 PE 上要发给 dst_rank 的每个 local expert 的 token 数

  例（PE 0, dst_rank=2）：
    expert_ids:    [0, 1, 2, 3, 4, 5, 6, 7]
    其中路由到 PE 2（expert 4,5）的: 2 个
    其中路由到 expert 5 的: 1 个
    其中路由到 expert 4 的: 1 个
    → segment_counts[expert_4]=1, segment_counts[expert_5]=1

Step 2: 写 payload（数据面）
  对每个命中的 token/topK：
    aclshmemx_mte_put_nbi(目标 GM, 本地 token, ...)
    // = 把 token 数据用 MTE 引擎异步发到目标 PE 的 SHMEM window

Step 3: 写元数据
  - assist_info_for_combine:  写 [src_rank_id, src_token_id, src_topk_id]
  - token ready flag:         写 1，表示"这个 token 的数据 ready 了"
  - segment count:            写 stage 1 统计的 token 数

Step 4: 接收端等信号
  所有发送 core 写完后，接收端：
    for each (local_expert, src_rank):
      aclshmem_signal_wait_until(count_base + segment, CMP_EQ, READY)
    // 阻塞等到对端写完 count 信号

Step 5: compact
  按 (local_expert, src_rank) 顺序，把 SHMEM window 里的 token
  复制到最终的 expand_x（连续的 GM 显存）
```

### 3.3 核心代码对应

每一步对应到 [dispatch_kernel.cpp](file:///d:/code/Triton-distributed/3rdparty/shmem/examples/dispatch/dispatch_classic/dispatch_kernel.cpp) 中的位置：

| Step | 代码行 | 说明 |
|---|---|---|
| Step 1 | L120-L133 | 循环扫描 expert_ids 统计计数 |
| Step 2 | L148-L149 | `aclshmemx_mte_put_nbi` 写 payload |
| Step 3 | L171-L172（assist）、L196-L197（ready）、L207-L208（count） | 三种信号/标志的写入 |
| Step 4 | L226-L227 | `aclshmem_signal_wait_until` 等待 count |
| Step 5 | L241-L270 | 按 (expert, src_rank) 顺序复制到 expand_x |

---

## 第 4 段：当前版本定位

> **原文**：当前经典版本优先保证逻辑清晰、可验证和输出顺序稳定，数据面使用 MTE 传输。

### 解释

- "**优先保证逻辑清晰**" = 不追求极致性能，先把流程跑通
- "**输出顺序稳定**" = 同样的输入永远产出同样的输出（确定性），方便测试
- "**数据面使用 MTE 传输**" = 数据搬运走 MTE 引擎（DMA），而不是走 SIMD 寄存器搬运
- 对比：[dispatch_doubleplane/](file:///d:/code/Triton-distributed/3rdparty/shmem/examples/dispatch/dispatch_doubleplane/) 是**优化版**，激进双平面、隐藏延迟，但代码复杂

---

## 第 5 段：构建

> **原文**：## 构建
> 在仓库根目录执行：
> - Ascend910B/C 平台:
> ```bash
> bash scripts/build.sh -examples
> ```
> - Ascend950 平台:
> ```bash
> bash scripts/build.sh -soc_type Ascend950 -examples
> ```

### 解释

| 项 | 说明 |
|---|---|
| **仓库根目录** | 不是在 `examples/dispatch/dispatch_classic/` 里，而是在最外层 `shmem/` 目录 |
| **`scripts/build.sh`** | shmem 仓库的统一构建脚本 |
| **`-examples`** | 标志：编译所有 example 目录里的 kernel |
| **`-soc_type Ascend950`** | 指定芯片型号，不同芯片的指令集不同（910B/C 用 `Ascend910B`，950 用 `Ascend950`） |

---

## 第 6 段：运行

> **原文**：
> ```bash
> cd examples/dispatch/dispatch_classic
> bash scripts/run.sh -pes 2 -bs 8 -h 16 -topk 2 -expertPerPe 2 -type int32_t
> ```

### 6.1 参数逐项解读（`-pes 2 -bs 8 -h 16 -topk 2 -expertPerPe 2 -type int32_t`）

```
-pe 2            → 用 2 张 NPU
-bs 8            → 每张卡上 8 个 token
-h 16            → 每个 token 16 维 hidden
-topk 2          → 每个 token 选 2 个专家
-expertPerPe 2   → 每张卡 2 个专家 → 总共 2×2=4 个 expert
-type int32_t    → 数据类型是 int32（用整数做演示，省显存）
```

### 6.2 脚本自动做的事

> 原文："脚本会自动生成输入、路由矩阵和 golden 数据，启动每个 PE 对应的进程，输出写入 `output/`，并校验 `expand_x`、`assist_info`、`ep_recv_count` 和 `expert_token_nums`。"

| 步骤 | 说明 |
|---|---|
| 生成输入 | 随机生成 token `x` 和路由表 `expert_ids` |
| 生成 golden | 用 Python 模拟一遍 dispatch 算出"标准答案" |
| 启动进程 | 每个 PE 一个进程，跑 kernel |
| 输出写入 `output/` | 输出文件按 PE 分目录 |
| 校验四个输出 | 比对 kernel 产出 vs golden，输出 PASS/FAIL |

### 6.3 第二个例子（8 卡 64 expert）

```
-pe 8            → 8 张 NPU
-expertPerPe 8   → 每卡 8 个专家 → 总共 64 个 expert
→ 模拟 DeepSeek 风格的小规模 MoE
```

---

## 第 7 段：常用参数

| 参数 | 含义 | 取值范围 |
|---|---|---|
| `-pes` | PE（=NPU 卡）数量 | 单机通常 2/4/8 |
| `-bs` | 每卡 batch size | 1 ~ 1024 |
| `-h` | hidden size | 通常 256~8192 |
| `-topk` | 每个 token 选几个 expert | 通常 2、4、8 |
| `-expertPerPe` | 每卡几个专家 | 1 ~ **1024** |
| `-type` | 数据类型 | `int32_t`、`float16_t`、`bfloat16_t` |
| `-fnpu` | 起始 NPU id | 0（多机时区分） |
| `-ipport` | SHMEM bootstrap 地址 | `tcp://127.0.0.1:8766` |

### ⚠️ 1024 限制

> 原文："`expertPerPe` 上限为 1024。Kernel 在 AI core 栈上为每个目标 local expert 分配固定工作区，超过该上限会被 host 侧拒绝。"

```
原因：kernel 里这样写：
    int32_t segment_counts[DISPATCH_MAX_LOCAL_EXPERT_NUM];   // 1024
    int32_t slot_offsets[DISPATCH_MAX_LOCAL_EXPERT_NUM];     // 1024

这是栈上数组（stack allocation），受 AI Core 栈大小限制
超过 1024 → 栈溢出 → host 拒绝启动
```

---

## 第 8 段：性能测试

> **原文**：`scripts/run.sh --perf` 会在每个 shape 上保留正确性校验，并在 `output/perf/` 下写入 CSV。

### 8.1 单 shape profiling

```bash
bash scripts/run.sh --perf -pes 2 -bs 8 -h 256 -topk 2 -expertPerPe 2 -type int32_t \
    --warmup 5 --loops 50
```

| 参数 | 含义 |
|---|---|
| `--perf` | 启用性能模式（不只是校验，还测时间）|
| `--warmup 5` | 预热 5 次（让 NPU 频率稳定、cache 填好）|
| `--loops 50` | 测 50 次取平均 |

### 8.2 多 shape sweep

```bash
bash scripts/run.sh --perf --pes-list 2,4,8 --bs-list 8,16,32 --h-list 64,256,1024 \
    --topk-list 2 --expert-per-pe-list 2,8 -type int32_t --prof-pe all
```

这会跑**笛卡尔积**：

- PE 数：2, 4, 8（共 3 种）
- BS：8, 16, 32（共 3 种）
- h：64, 256, 1024（共 3 种）
- topk：2（1 种）
- expertPerPe：2, 8（2 种）
- **总共 3×3×3×1×2 = 54 种 shape**

### 8.3 输出 CSV 指标

| 指标 | 含义 |
|---|---|
| **`full_op`** | 完整 dispatch 耗时 = payload 通信 + metadata 构造 + compact + 同步 |
| **`comm_only`** | 仅 Stage 1 通信耗时（payload + 必要的元数据/status） |

```
为什么要两个指标？
  full_op 是端到端 → 看真实业务耗时
  comm_only 是网络带宽上限 → 看通信库本身的能力

理想情况：
  comm_only 应该接近 PCIe/HCCS/RDMA 物理带宽上限
  full_op 应该 ≈ comm_only（说明 compact 等开销小）
```

### 8.4 文件命名

```
dispatch_perf_rank0.csv     → PE 0 的 profiling 结果
dispatch_perf_rank1.csv     → PE 1 的 ...
...
dispatch_perf_summary.csv   → 所有 PE 的汇总（用了 --prof-pe all 时才生成）
```

---

## 第 9 段：流程总结（脑图）

```
                            ┌─────────────┐
                            │   bs × h    │
                            │   输入 x    │
                            └──────┬──────┘
                                   │
                            ┌──────▼──────┐
                            │ expert_ids  │
                            │ bs × topk   │
                            └──────┬──────┘
                                   │
        ┌──────────────────────────┼──────────────────────────┐
        │                          │                          │
   ┌────▼─────┐               ┌────▼─────┐               ┌────▼─────┐
   │ 路由到    │               │ 路由到    │               │ 路由到    │
   │ Expert 0 │               │ Expert 1 │   ...         │ Expert N │
   │ (PE X)   │               │ (PE Y)   │               │ (PE Z)   │
   └────┬─────┘               └────┬─────┘               └────┬─────┘
        │                          │                          │
        │   MTE put_nbi            │                          │
        │   SHMEM window           │                          │
        ▼                          ▼                          ▼
   ┌─────────┐               ┌─────────┐               ┌─────────┐
   │ PE X 端 │               │ PE Y 端 │               │ PE Z 端 │
   │ 收到    │               │ 收到    │               │ 收到    │
   └────┬────┘               └────┬────┘               └────┬────┘
        │                          │                          │
        │   等 signal + count      │                          │
        ▼                          ▼                          ▼
   ┌─────────────────────────────────────────────────────────────┐
   │  本地 compact:  按 (local_expert, src_rank) 顺序            │
   │                 复制 SHMEM window → expand_x                │
   │  同时写:       assist_info, ep_recv_count, expert_token_nums │
   └─────────────────────────────────────────────────────────────┘
                                   │
                            ┌──────▼──────┐
                            │   四个输出   │
                            └────────┬────┘
                                   │
                            ┌──────▼──────┐
                            │ 交给 expert │
                            │ GEMM 计算   │
                            └─────────────┘
```

---

## 第 10 段：下一步学什么？

如果你读完了这篇 README 并理解了上面的解释，建议按以下顺序深入：

| 步骤 | 文件 | 重点 |
|---|---|---|
| ① 跑通示例 | [scripts/run.sh](file:///d:/code/Triton-distributed/3rdparty/shmem/examples/dispatch/dispatch_classic/scripts/run.sh) | 实际执行，看到 PASS/FAIL 输出 |
| ② 读 kernel 代码 | [dispatch_kernel.cpp](file:///d:/code/Triton-distributed/3rdparty/shmem/examples/dispatch/dispatch_classic/dispatch_kernel.cpp) | 对照上面的步骤 1~5 看代码 |
| ③ 读 host 代码 | [main.cpp](file:///d:/code/Triton-distributed/3rdparty/shmem/examples/dispatch/dispatch_classic/main.cpp) | 看 host 怎么初始化 aclshmem、怎么调用 kernel |
| ④ 对比 Doubleplane | [dispatch_doubleplane/](file:///d:/code/Triton-distributed/3rdparty/shmem/examples/dispatch/dispatch_doubleplane/) | 看优化版的差异（双平面通信） |
| ⑤ 对应 Combine | [combine_classic/README.md](file:///d:/code/Triton-distributed/3rdparty/shmem/examples/combine/combine_classic/README.md) | 学习 Combine 阶段，理解全 MoE 流程 |
| ⑥ 用 Triton 写 | [tutorials/ascend/04-ascend-reverse-all2all.py](file:///d:/code/Triton-distributed/tutorials/ascend/04-ascend-reverse-all2all.py) | 在 Triton 中调用 aclshmem 写等价 kernel |
| ⑦ 学 SHMEM 原理 | [shmem/principles.md](file:///d:/code/Triton-distributed/3rdparty/shmem/docs/principles.md) | 理解底层库的工作机制 |

> **如果你看完第 ② 步对具体某段代码有疑问**，可以继续提出，可以带你逐行解读。

---

## 附录 A：关键术语速查表

| 术语 | 全称 | 含义 |
|---|---|---|
| **PE** | Processing Element | 一张 NPU 卡 |
| **AIV** | AI Vector | NPU 上的向量计算核 |
| **AIC** | AI Cube | NPU 上的矩阵计算核 |
| **MTE** | Memory Transfer Engine | NPU 的 DMA 引擎 |
| **GM** | Global Memory | NPU 上的显存（对应 NVIDIA HBM）|
| **UB** | Unified Buffer | NPU 上的片上高速存储（对应 NVIDIA shared memory）|
| **SHMEM** | Symmetric Memory | 跨 PE 对称内存 |
| **HCCS** | High-speed Chip-to-Chip | NPU 节点内高速链路 |
| **RDMA** | Remote Direct Memory Access | 节点间直接内存访问 |
| **MoE** | Mixture of Experts | 混合专家架构 |
| **EP** | Expert Parallelism | 专家并行 |
| **Dispatch** | - | MoE 阶段 1：把 token 发到 expert 所在 PE |
| **Combine** | - | MoE 阶段 2：把 expert 结果聚回原 token |
| **TopK** | Top-K | 每个 token 选 K 个专家 |
| **payload** | - | 通信中传输的数据（这里是 hidden states）|
| **compact** | - | 数据压缩/重排（这里是按顺序复制到连续内存）|

---

## 附录 B：与 DeepEP（NVIDIA）的对应关系

| DeepEP（NVIDIA） | Ascend 对应 | 备注 |
|---|---|---|
| `nvshmem_my_pe()` | `aclshmem_my_pe()` | 完全对位 |
| `nvshmem_n_pes()` | `aclshmem_n_pes()` | 完全对位 |
| `nvshmem_putmem_nbi_block` | `aclshmemx_mte_put_nbi` | 通过 MTE 引擎 |
| `nvshmem_signal_wait_until` | `aclshmem_signal_wait_until` | 完全对位 |
| `nvshmem_quiet` | `aclshmem_quiet` | 完全对位 |
| NVLink | HCCS | 节点内互联 |
| IB/RoCE | RDMA | 节点间互联 |
| Warp specialization | AIV / AIC 分工 | 概念对应 |
| Tensor Core | AIC | 矩阵计算 |
| 20 SM / 10 channels | AIV 数量 = PE 数量 | 简化设计 |
| FP8 cast inline | `tl.cast(..., fp8e4b15)` | Triton 原生支持 |

> 注：本仓库（Triton-distributed）没有直接命名 "DeepEP" 的项目，但 `3rdparty/shmem/examples/dispatch/` 提供了**功能等价于 DeepEP 的 Ascend 实现**。