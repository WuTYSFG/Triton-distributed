# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Preserve the local PIPE_ALL + cache-flush semantics of the old fence."""

import triton.language as tl
from triton_dist.language.extra import libshmem_device

_quiet = getattr(libshmem_device, "quiet_lowlevel", None)
_MTE = getattr(libshmem_device, "ACLSHMEM_TRANSPORT_MTE", None)


@tl.core.extern
def local_fence(_semantic=None):
    # Generic SHMEM fence now drains network transports too. MTE quiet is
    # the old local fence; actual per-peer UDMA completion waits stay separate.
    return _quiet(transport=_MTE, _semantic=_semantic)
