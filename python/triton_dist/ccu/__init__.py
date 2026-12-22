# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Ascend A5 IO-Die CCU communication engine for Triton-distributed-ascend.

Zero ``aclshmem`` / ``UB_MEM`` dependency — drives all Unified Bus ``UBC_CTP`` ports
at wire speed with ``0`` AI Vector cores and ``97-99%`` full-chip Cube GEMM retention.
"""

from .collectives import (
    ccu_all_gather_into_tensor,
    ccu_all_to_all_reduce,
    ccu_all_to_all_single,
    ccu_all_to_all_v_gm,
    ccu_reduce_scatter_tensor,
)
from .context import CcuContext, CcuWork
from .mailbox import (
    READY_STRIDE,
    CcuPipelinedMailbox,
    ccu_publish_ready_value,
    ccu_publish_slice_desc,
    ccu_wakeup_stage,
    plan_chunk_rows,
)
from .program import (
    CCU_COND_EQ,
    CCU_COND_NE,
    CCU_DTYPE_BF16,
    CCU_DTYPE_FP16,
    CCU_DTYPE_FP32,
    CCU_DTYPE_INT32,
    CCU_REDUCE_MAX,
    CCU_REDUCE_MIN,
    CCU_REDUCE_PROD,
    CCU_REDUCE_SUM,
    TORCH_TO_CCU_DTYPE,
    CcuProgramBuilder,
    register_ccu_program,
)

__all__ = [
    "CCU_COND_EQ",
    "CCU_COND_NE",
    "CCU_DTYPE_BF16",
    "CCU_DTYPE_FP16",
    "CCU_DTYPE_FP32",
    "CCU_DTYPE_INT32",
    "CCU_REDUCE_MAX",
    "CCU_REDUCE_MIN",
    "CCU_REDUCE_PROD",
    "CCU_REDUCE_SUM",
    "READY_STRIDE",
    "TORCH_TO_CCU_DTYPE",
    "CcuContext",
    "CcuPipelinedMailbox",
    "CcuProgramBuilder",
    "CcuWork",
    "ccu_all_gather_into_tensor",
    "ccu_all_to_all_reduce",
    "ccu_all_to_all_single",
    "ccu_all_to_all_v_gm",
    "ccu_publish_ready_value",
    "ccu_publish_slice_desc",
    "ccu_reduce_scatter_tensor",
    "ccu_wakeup_stage",
    "plan_chunk_rows",
    "register_ccu_program",
]
