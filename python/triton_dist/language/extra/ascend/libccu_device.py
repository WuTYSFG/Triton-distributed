# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Device-side puts and submission for a CcuPipelinedMailbox.

One Triton program owns a stage. Stage at most one contiguous write per
(slot, remote rank), then commit once. Ordinary mailboxes signal per
sender. Chunked mailboxes signal each completed chunk across all peers.
Use dl.wait and dl.consume_token on the consumer side.
"""

import triton
import triton.language as tl

from triton_dist.ccu import mailbox as _mailbox

__all__ = ["putmem_nbi", "commit"]


@triton.jit
def putmem_nbi(
    ctrl,
    dst_byte_off,
    src_byte_off,
    nbytes,
    PE: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    SLOT: tl.constexpr = 0,
):
    """Stage a put relative to the mailbox's bound dst and src tensors.

    Pass the total byte count in either mode. The caller ensures both
    ranges fit and each physical write is at most 256 MiB. A zero length
    skips the transfer. Handle the local copy separately. Use SLOT=0 in
    chunked mode and SLOT < mailbox.num_local_slots in ordinary mode.
    """
    tl.static_assert(WORLD_SIZE >= 2 and WORLD_SIZE <= 16)
    tl.static_assert(0 <= SLOT and SLOT < 8 and (SLOT + 1) * (WORLD_SIZE - 1) <= 15)
    tl.static_assert(RANK >= 0 and RANK < WORLD_SIZE)
    tl.static_assert(PE >= 0 and PE < WORLD_SIZE and PE != RANK)
    # CcuContext.ordered_peers starts at rank + 1 and wraps at world_size.
    peer_idx = (PE - RANK + WORLD_SIZE) % WORLD_SIZE - 1
    _mailbox.ccu_publish_slice_desc(ctrl, SLOT * (WORLD_SIZE - 1) + peer_idx, src_byte_off, dst_byte_off, nbytes)


@triton.jit
def commit(ctrl, epoch):
    """Publish a positive, increasing epoch and wake the CCU without waiting."""
    _mailbox.ccu_publish_ready_value(ctrl, 0, epoch)
    _mailbox.ccu_wakeup_stage(ctrl)
