# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Coherent-L2 @triton.jit <-> IO-Die CCU pipelined mailbox (zero aclshmem / zero D2H).

Enables any ``@triton.jit`` compute kernel on Ascend A5 to publish dynamic
``(src_byte_offset, dst_byte_offset, nbytes)`` descriptors and wake a pre-launched
IO-Die ``CCU`` DMA sidecar mid-kernel via 32B/64B-aligned ``PIPE_MTE3`` coherent-L2
writes, with zero host synchronization and zero ``UB_MEM`` / ``aclshmem`` dependency.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .context import CcuContext, CcuWork
from .program import CCU_COND_EQ, CCU_COND_NE, CcuProgramBuilder

# Per-stage control buffer layout (128 x int64 = 1024 bytes, 64B cacheline aligned):
#   words[0..7]    (+0 B,   64 B): word[0] = wakeup flag (0=idle, 1=ready)
#   words[8..67]   (+64 B, 480 B): up to 15 slice descriptors, 4 x int64 (32 B) each:
#                                  [src_byte_off, dst_byte_off, nbytes, 0]
#   words[72..135] (+576 B, 512 B): up to 8 local-slot ready cachelines, 8 x int64 (64 B) each:
#                                   word[72 + slot * 8] = completed_epoch
_CTRL_STAGE_WORDS = 136
_DESC_BASE_WORD = 8
_DESC_STRIDE_WORDS = 4
_READY_SRC_BASE_WORD = 72
_READY_STRIDE_WORDS = 8  # 64 bytes per ready slot


@triton.jit
def ccu_publish_slice_desc(
    stage_ctrl_ptr,
    slice_idx,
    src_byte_off,
    dst_byte_off,
    nbytes,
):
    """Write a 32-byte aligned ``[src_byte_off, dst_byte_off, nbytes, 0]`` slice descriptor via ``PIPE_MTE3``."""
    lanes = tl.arange(0, 4)
    z64 = tl.zeros((), dtype=tl.int64)
    val = tl.zeros((4, ), dtype=tl.int64)
    val = tl.where(lanes == 0, src_byte_off + z64, val)
    val = tl.where(lanes == 1, dst_byte_off + z64, val)
    val = tl.where(lanes == 2, nbytes + z64, val)
    base = 8 + slice_idx * 4
    tl.store(stage_ctrl_ptr + base + lanes, val)


@triton.jit
def ccu_publish_ready_value(
    stage_ctrl_ptr,
    local_slot_idx,
    epoch_val,
):
    """Stage a 64-byte aligned ready-epoch cacheline in ``stage_ctrl_ptr`` via ``PIPE_MTE3``."""
    lanes = tl.arange(0, 8)
    z64 = tl.zeros((), dtype=tl.int64)
    val = tl.where(lanes == 0, epoch_val + z64, z64)
    base = 72 + local_slot_idx * 8
    tl.store(stage_ctrl_ptr + base + lanes, val)


@triton.jit
def ccu_wakeup_stage(stage_ctrl_ptr):
    """Drain preceding ``PIPE_MTE3`` descriptor stores and set coherent-L2 ``flag = 1`` to wake IO-Die CCU."""
    tl.debug_barrier()
    lanes = tl.arange(0, 8)
    flag_line = tl.where(lanes == 0, 1, 0).to(tl.int64)
    tl.store(stage_ctrl_ptr + lanes, flag_line)


@triton.jit
def ccu_wait_slot_ready(
    stage_ready_ptr,
    owner_rank,
    local_slot_idx,
    expected_epoch,
    NUM_LOCAL_SLOTS: tl.constexpr,
):
    """Spin-poll a 64B-aligned ready cacheline via ``PIPE_MTE2`` vector load until ``>= expected_epoch``."""
    lanes = tl.arange(0, 8)
    slot_base = (owner_rank * NUM_LOCAL_SLOTS + local_slot_idx) * 8
    cur = tl.sum(tl.where(lanes == 0, tl.load(stage_ready_ptr + slot_base + lanes), 0), axis=0)
    while cur < expected_epoch:
        tl.debug_barrier()
        cur = tl.sum(tl.where(lanes == 0, tl.load(stage_ready_ptr + slot_base + lanes), 0), axis=0)


class CcuPipelinedMailbox:
    """Ring-staged coherent-L2 mailbox pairing ``@triton.jit`` producers with IO-Die ``CCU`` DMA.

    Parameters
    ----------
    ctx : CcuContext
        Active IO-Die CCU context.
    src_tensor : torch.Tensor
        Local source buffer written by the Triton producer kernel.
    dst_tensor : torch.Tensor
        Local destination inbox buffer written remotely by peers' IO-Die CCU engines.
    num_local_slots : int
        Number of logical items/experts per rank (``num_local_slots * (world_size - 1) <= 15``
        so every ``(slot, peer)`` slice gets its own hardware CCU event bit ``0..14``).
    num_stages : int
        Number of ring stages (default ``4``).
    """

    def __init__(
        self,
        ctx: CcuContext,
        src_tensor: torch.Tensor,
        dst_tensor: torch.Tensor,
        num_local_slots: int = 4,
        num_stages: int = 4,
        sync_on_complete: bool = True,
    ):
        self.ctx = ctx
        self.num_local_slots = int(num_local_slots)
        self.num_stages = int(num_stages)
        self.sync_on_complete = bool(sync_on_complete)
        self.n_peers = ctx.n_peers
        self.num_slices = self.num_local_slots * self.n_peers
        if not (1 <= self.num_local_slots <= 8):
            raise ValueError(f"num_local_slots must be in [1, 8], got {self.num_local_slots}")
        if self.num_slices > 15:
            raise ValueError(f"num_local_slots ({self.num_local_slots}) * n_peers ({self.n_peers}) = {self.num_slices} "
                             "exceeds single-burst 15-bit hardware event budget")

        self.src_tensor = src_tensor
        self.dst_tensor = dst_tensor
        self.ctrl_tensor = torch.zeros((self.num_stages, _CTRL_STAGE_WORDS), dtype=torch.int64, device=ctx.device)
        # Ready inbox: [num_stages, world_size, num_local_slots, 8] int64 (64B per slot)
        self.ready_tensor = torch.zeros(
            (self.num_stages, ctx.world_size, self.num_local_slots, _READY_STRIDE_WORDS),
            dtype=torch.int64,
            device=ctx.device,
        )
        torch.npu.synchronize()

        self.src_ptr, self.src_tok = ctx.tensor_ptr_and_token(self.src_tensor)
        self.ctrl_base_ptr, self.ctrl_tok = ctx.tensor_ptr_and_token(self.ctrl_tensor)
        self.ready_base_ptr, _ = ctx.tensor_ptr_and_token(self.ready_tensor)

        self.peer_dst_handles = ctx.exchange_tensor_handles(self.dst_tensor, cache=True)
        self.peer_ready_handles = ctx.exchange_tensor_handles(self.ready_tensor, cache=True)

        self._kernel_handle = self._register_sidecar_kernel()

    def stage_ctrl(self, stage: int) -> torch.Tensor:
        """Return the ``[136]`` ``int64`` control slice for ``stage`` to pass into ``@triton.jit``."""
        return self.ctrl_tensor[stage % self.num_stages]

    def stage_ready(self, stage: int) -> torch.Tensor:
        """Return the ``[world_size, num_local_slots, 8]`` ``int64`` ready tensor for ``stage``."""
        return self.ready_tensor[stage % self.num_stages]

    def peer_ordinal(self, target_rank: int) -> int:
        """Return ``0 .. n_peers - 1`` ordinal matching ``ctx.ordered_peers``."""
        return self.ctx.ordered_peers.index(target_rank)

    def slice_index(self, local_slot: int, peer_ord: int) -> int:
        """Return ``slice_idx`` expected by ``ccu_publish_slice_desc``."""
        return local_slot * self.n_peers + peer_ord

    def prelaunch(self, stage: int) -> CcuWork:
        """Pre-launch the spinning IO-Die CCU sidecar on ``ctx.ccu_stream`` and return a ``CcuWork`` handle."""
        s = stage % self.num_stages
        stage_ctrl_ptr = self.ctrl_base_ptr + s * _CTRL_STAGE_WORDS * 8
        stage_ready_byte_off = ((s * self.ctx.world_size + self.ctx.rank) * self.num_local_slots * _READY_STRIDE_WORDS *
                                8)
        self.ctx.launch(self._kernel_handle, (stage_ctrl_ptr, stage_ready_byte_off), flush_host_queue=False)
        done_ev = self.ctx.next_async_event()
        done_ev.record(self.ctx.ccu_stream)
        return CcuWork(self.ctx.ccu_stream, done_ev)

    def _register_sidecar_kernel(self) -> int:
        ctx = self.ctx
        n_peers = self.n_peers
        num_slots = self.num_local_slots
        ordered_peers = ctx.ordered_peers
        chs = ctx.channels
        all_peer_mask = (1 << n_peers) - 1

        src_ptr = self.src_ptr
        src_tok = self.src_tok
        ctrl_tok = self.ctrl_tok
        peer_dst = self.peer_dst_handles
        peer_rdy = self.peer_ready_handles

        def _build(b: CcuProgramBuilder):
            a_ctrl_ptr, a_rdy_off = b.args(2)
            ev_pay = b.event()
            ev_sig = b.event()

            v_src_base = b.var(src_ptr)
            v_src_tok = b.var(src_tok)
            v_ctrl_tok = b.var(ctrl_tok)
            v_sig_bytes = b.var(num_slots * _READY_STRIDE_WORDS * 8)

            v_pdst_base = []
            v_pdst_tok = []
            v_prdy_base = []
            ra_sig = []
            for peer in ordered_peers:
                dp, dt = peer_dst[peer]
                rp, rt = peer_rdy[peer]
                v_pdst_base.append(b.var(dp))
                v_pdst_tok.append(b.var(dt))
                v_prdy_base.append(b.var(rp))
                v_rt = b.var(rt)
                ra_sig.append(b.remote_addr(v_rt))

            la_pay = [[b.local_addr(v_src_tok) for _ in range(n_peers)] for _ in range(num_slots)]
            ra_pay = [[b.remote_addr(v_pdst_tok[pi]) for pi in range(n_peers)] for _ in range(num_slots)]
            v_sent = [[b.var(0) for _ in range(n_peers)] for _ in range(num_slots)]
            la_sig = b.local_addr(v_ctrl_tok)

            v_off = b.var(0)
            v_dptr = b.var(0)
            v_eptr = b.var(0)
            v_tmp = b.var(0)
            v_zero = b.var(0)
            blk = b.block_vars(3)

            # 1. Spin in IO-Die CCU hardware on coherent-L2 flag (*a_ctrl_ptr != 0)
            b.spin_wait_l2_flag(a_ctrl_ptr, timeout_iters=50_000_000, reset_to_zero=True)

            # 2. Issue all (slot, peer) CcuWriteMemToMem DMAs back-to-back across distinct event bits
            #    and clear consumed nbytes in GM so wrapped ring stages never replay stale slices.
            for slot in range(num_slots):
                for pi in range(n_peers):
                    slice_id = slot * n_peers + pi
                    desc_byte_off = (_DESC_BASE_WORD + slice_id * _DESC_STRIDE_WORDS) * 8
                    b.assign_imm(v_off, desc_byte_off)
                    b.add(a_ctrl_ptr, v_off, dst_var=v_dptr)
                    b.load_gm(v_dptr, blk[0], 3)
                    b.assign_imm(v_sent[slot][pi], 0)
                    with b.if_block(blk[2], 0, CCU_COND_NE, f"mb_w_{slice_id}"):
                        b.assign_imm(v_sent[slot][pi], 1)
                        b.add(v_src_base, blk[0], dst_var=v_tmp)
                        b.set_addr(la_pay[slot][pi], v_tmp)
                        b.add(v_pdst_base[pi], blk[1], dst_var=v_tmp)
                        b.set_addr(ra_pay[slot][pi], v_tmp)
                        b.write_mem(chs[pi], ra_pay[slot][pi], la_pay[slot][pi], blk[2], ev_pay, slice_id)
                        b.assign_imm(v_off, 16)
                        b.add(v_dptr, v_off, dst_var=v_tmp)
                        b.store_gm(v_tmp, v_zero, 1)

            # 3. Single pipelined ACK drain across all active slices
            for slot in range(num_slots):
                for pi in range(n_peers):
                    slice_id = slot * n_peers + pi
                    with b.if_block(v_sent[slot][pi], 1, CCU_COND_EQ, f"mb_ew_{slice_id}"):
                        b.wait_event(ev_pay, 1 << slice_id)

            # 4. Contiguous 64B-aligned ready-epoch burst per peer
            b.assign_imm(v_off, _READY_SRC_BASE_WORD * 8)
            b.add(a_ctrl_ptr, v_off, dst_var=v_eptr)
            b.set_addr(la_sig, v_eptr)
            for pi in range(n_peers):
                b.add(v_prdy_base[pi], a_rdy_off, dst_var=v_tmp)
                b.set_addr(ra_sig[pi], v_tmp)
                b.write_mem(chs[pi], ra_sig[pi], la_sig, v_sig_bytes, ev_sig, pi)
            b.wait_event(ev_sig, all_peer_mask)
            if self.sync_on_complete:
                b.barrier_all(chs, slot=7)

        return ctx.register_program("pipelined_mailbox", _build)
