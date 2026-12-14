# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import triton
import triton.language as tl

from triton_dist.function.ascend.device import (  # noqa: F401
    device_utils,
    ncore,
    nvec,
    validate_physical_aicore_count,
)

BLOCK_SIZE_M = 64
BLOCK_SIZE_N = 128
BLOCK_SIZE_K = 256
WGRAD_BLOCK_M = 256
WGRAD_BLOCK_N = 128
WGRAD_BLOCK_K = 256


@triton.jit
def _sys_cnt_tick(dummy):
    """Read the NPU system clock for device-side phase attribution."""
    return tl.inline_asm_elementwise(
        asm="MOV $0, SYS_CNT;",
        constraints="=l,l",
        args=[dummy],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _phase_stamp(ts_ptr, slot: tl.constexpr, pid, TS_SLOTS: tl.constexpr):
    """Store one system-clock reading into ``ts[pid, slot]``."""
    dummy = tl.arange(0, 1)
    tick = _sys_cnt_tick(dummy)
    tl.store(ts_ptr + pid * TS_SLOTS + slot + dummy, tick)


@triton.jit
def _phase_stamp_row(ts_row_ptr, slot: tl.constexpr, dummy):
    """Store one system-clock reading into a row-based timing buffer."""
    tick = _sys_cnt_tick(dummy)
    tl.store(ts_row_ptr + slot + dummy, tick)
