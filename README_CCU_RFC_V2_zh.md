# Ascend 950DT 单算子 CCU `v2` 优化与 87 组复测指南

本分支（`feat/ccu-rfc-v2`）直接基于 `WuTYSFG/Triton-distributed@2b3b92e` 构建，包含：
1. **升级版 `triton_dist.ccu` 运行时与 `CcuPipelinedMailbox`**（已同步至上游 [`triton-lang/triton-ascend#4014`](https://github.com/triton-lang/triton-ascend/pull/4014)）：
   - C++ `HcommCcuKernelLaunch` + `aclrtRecordEvent` 原子事件记录与 64 事件池（消除 `torch_npu` `_EmptyTaskQueue` 宿主线程等待）；
   - `stages_per_launch=1..8` 单次 CCU Kernel 融合多子阶段双缓冲 DMA（`evs_pay[0..1]` / `evs_sig[0..1]` 乒乓流水）；
   - `publish_ready=False` 直写目标 Tensor 模式、`plan_chunk_rows`、`putmem_nbi` / `commit(..., SLOTS=..., PUBLISH_READY=...)` 以及 CANN 9.1 / 9.2 兼容的 `0..3` Notify 槽位。
2. **四个单算子 `v2` 实现（已原位替换 `tutorials/ascend/*-ccu.py`，同时保留 `2b3b92e` 基线为 `*-ccu-v1.py` 供同进程交替配对对比）**：
   - `tutorials/ascend/moe-combine-ccu.py`（Expert-Chunked 全链路并行 + 零 CCU Barrier 双缓冲）
   - `tutorials/ascend/moe-dispatch-ccu.py`（Expert-Chunked 全链路并行：首块完成即同时打满 3 条 UB 链路 `150.2 GB/s`，边传边收边解包）
   - `tutorials/ascend/reverse-all2all-ccu.py`（预启动 CCU Sidecar + 2-Stage 乒乓无锁 Ring + 小尺寸自适应分块/核数）
   - `tutorials/ascend/transpose-all2all-ccu.py`（Direct-to-Output CCU `WriteMem` 零 `inbox` / 零接收端 AIV 搬运 + `1024` 元素宽突发 MTE 打包）

---

## 一、获取代码

```bash
# 方式 1：直接克隆本分支
git clone -b feat/ccu-rfc-v2 https://github.com/rainbay001-dotcom/Triton-distributed.git
cd Triton-distributed

# 方式 2：在现有 WuTYSFG/Triton-distributed (ccu_engine) 仓库中直接拉取
git fetch https://github.com/rainbay001-dotcom/Triton-distributed.git feat/ccu-rfc-v2
git checkout FETCH_HEAD
```

运行前设置环境（注意务必关闭 `TRITON_DEBUG`，避免调试编译打印拖慢测试）：

```bash
unset TRITON_DEBUG TRITON_KERNEL_DUMP MLIR_ENABLE_DUMP TRITON_DUMP_DIR TRITON_ALWAYS_COMPILE
export PYTHONPATH=$PWD/python:$PYTHONPATH
```

---

## 二、一键复现 Issue #1 全量 87 组配对评测（`2b3b92e v1` vs `CCU v2` vs `2-QP UDMA`）

`bench_rfc_ccu.py` 在同一进程中对每个规格先做全卡 Golden 精度校验，再以 **4 轮正反交替配对 × 每轮 25 次 NPU Event 计时（取跨卡最大耗时中位数）** 对比 `v1 (2b3b92e)`、`v2` 与 `2-QP UDMA`：

### 1. 四卡全量 42 组测试（`C01..C10`, `D01..D10`, `R01..R16`, `T073..T362`）
```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=python \
  torchrun --standalone --nproc_per_node=4 bench_rfc_ccu.py \
  --rounds 4 --warmup 5 --iters 25 --out report_w4.json
```

### 2. 双卡全量 45 组测试（含 `S=131068` 的 `R441/R443/R446`）
```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 PYTHONPATH=python \
  torchrun --standalone --nproc_per_node=2 bench_rfc_ccu.py \
  --rounds 4 --warmup 5 --iters 25 --out report_w2.json
```

### 3. 按单算子或指定规格快速复测（秒级完成）
```bash
# 仅跑四卡 MoE Dispatch 的 D08, D09, D10（曾落后 UDMA 的大尺寸规格）
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=python \
  torchrun --standalone --nproc_per_node=4 bench_rfc_ccu.py --ops dispatch --ids D08,D09,D10

# 仅跑四卡 Transpose All-to-All 全部 6 个规格
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=python \
  torchrun --standalone --nproc_per_node=4 bench_rfc_ccu.py --ops transpose
```

---

## 三、直接使用原有 `test/ascend/*-ccu.py` 或 `tutorials/ascend/*-ccu.py` 脚本运行

由于 `tutorials/ascend/*-ccu.py` 已保持原有 `MoeContext`、`launch_dispatch`、`launch_combine`、`prepare_reverse_a2a`、`prepare_transpose_a2a` 接口不变并默认切换到 `v2`，团队原有的测试命令无需修改即可直接测到 `v2` 性能：

```bash
# 1. 原有 MoE Dispatch / Combine 测试脚本（四卡或双卡）
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=python \
  torchrun --standalone --nproc_per_node=4 python/triton_dist/test/ascend/moe-dispatch-ccu.py --mode both --case random

ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=python \
  torchrun --standalone --nproc_per_node=4 python/triton_dist/test/ascend/moe-combine-ccu.py --mode both --case random

# 2. 原有 Reverse All-to-All（支持 495 组全量或随机抽样）与新增 Transpose All-to-All 测试脚本
ASCEND_RT_VISIBLE_DEVICES=0,1 PYTHONPATH=python \
  torchrun --standalone --nproc_per_node=2 python/triton_dist/test/ascend/reverse-all2all-ccu.py --mode both --case random

ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=python \
  torchrun --standalone --nproc_per_node=4 python/triton_dist/test/ascend/transpose-all2all-ccu.py --mode both --case full

# 3. 单独运行任意 tutorial 自检
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=python \
  torchrun --standalone --nproc_per_node=4 tutorials/ascend/moe-dispatch-ccu.py
```
