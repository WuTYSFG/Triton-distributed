# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Ascend distributed layers for Triton-distributed-ascend."""

from .ccu_gemm_overlap import (
    ccu_chunked_allgather_matmul,
    ccu_chunked_matmul_reduce_scatter,
    ccu_dual_stream_overlap,
    ccu_moe_shared_expert_overlap,
)

__all__ = [
    "ccu_chunked_allgather_matmul",
    "ccu_chunked_matmul_reduce_scatter",
    "ccu_dual_stream_overlap",
    "ccu_moe_shared_expert_overlap",
]
