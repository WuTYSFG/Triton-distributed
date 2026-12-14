# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host-side validation for ACLSHMEM putmem transport limits."""

_ACLSHMEM_PUTMEM_MAX_BYTES = 256 * 1024 * 1024
_ACLSHMEM_PUTMEM_DESCRIPTOR_MAX_BYTES = (1 << 32) - 1


def _validate_putmem_descriptor_capacity(
    max_rows: int,
    row_width: int,
    max_rows_per_put: int = 1,
) -> None:
    """Check descriptor addressing and the largest individual device put."""
    if max_rows < 0 or row_width <= 0 or max_rows_per_put <= 0:
        raise ValueError(
            "max_rows must be non-negative; row_width and max_rows_per_put "
            "must be positive"
        )
    if max_rows * row_width * 2 > _ACLSHMEM_PUTMEM_DESCRIPTOR_MAX_BYTES:
        raise ValueError(
            "device-put FC2 capacity exceeds the ACLSHMEM uint32 "
            "byte-count ABI; reduce max_tokens_per_rank/top_k/hidden_size"
        )
    putmem_bytes = min(max_rows, max_rows_per_put) * row_width * 2
    if putmem_bytes >= _ACLSHMEM_PUTMEM_MAX_BYTES:
        raise ValueError(
            "a single putmem must transfer less than 256 MiB; reduce the "
            "dispatch block size or hidden_size"
        )
