# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Device-side puts and submission for a CcuPipelinedMailbox."""

import triton
import triton.language as tl

from triton_dist.ccu import mailbox as _mailbox

__all__ = ["putmem_nbi", "putmem_nbi_striped2", "commit"]


@triton.jit
def putmem_nbi(
    ctrl,
    dst_byte_off,
    src_byte_off,
    nbytes,
    pe,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    SLOT: tl.constexpr = 0,
):
    """Stage a put relative to the mailbox's bound dst and src tensors."""
    tl.static_assert(WORLD_SIZE >= 2)
    tl.static_assert(0 <= SLOT)
    tl.static_assert(RANK >= 0 and RANK < WORLD_SIZE)
    peer_idx = (pe - RANK + WORLD_SIZE) % WORLD_SIZE - 1
    _mailbox.ccu_publish_slice_desc(ctrl, SLOT * (WORLD_SIZE - 1) + peer_idx, src_byte_off, dst_byte_off, nbytes)


@triton.jit
def putmem_nbi_striped2(
    ctrl,
    dst_byte_off,
    src_byte_off,
    nbytes,
    pe,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    BASE_SLOT: tl.constexpr = 0,
):
    """Split a single logical put at a 64B boundary across two consecutive slots (2 UBC_CTP channels)."""
    peer_idx = (pe - RANK + WORLD_SIZE) % WORLD_SIZE - 1
    z64 = tl.zeros((), dtype=tl.int64)
    nb = nbytes + z64
    half0 = tl.where(nb >= 65536, (nb >> 7) << 6, nb)
    half1 = nb - half0
    n_peers = WORLD_SIZE - 1
    _mailbox.ccu_publish_slice_desc(ctrl, BASE_SLOT * n_peers + peer_idx, src_byte_off, dst_byte_off, half0)
    _mailbox.ccu_publish_slice_desc(
        ctrl, (BASE_SLOT + 1) * n_peers + peer_idx, src_byte_off + half0, dst_byte_off + half0, half1
    )


@triton.jit
def commit(
    ctrl,
    epoch,
    READY_BASE_WORD: tl.constexpr = 72,
    SLOTS: tl.constexpr = 1,
    PUBLISH_READY: tl.constexpr = True,
):
    """Publish a positive, increasing epoch and wake the CCU without waiting."""
    if PUBLISH_READY:
        for slot in tl.static_range(0, SLOTS):
            _mailbox.ccu_publish_ready_value(ctrl, slot, epoch, READY_BASE_WORD=READY_BASE_WORD)
    _mailbox.ccu_wakeup_stage(ctrl)
