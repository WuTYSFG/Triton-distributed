# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Coherent-L2 @triton.jit <-> IO-Die CCU pipelined mailbox (zero aclshmem / zero D2H).

Enables any ``@triton.jit`` compute kernel on Ascend A5 to publish dynamic
``(src_byte_offset, dst_byte_offset, nbytes)`` descriptors and wake a pre-launched
IO-Die ``CCU`` DMA sidecar mid-kernel via 32B/64B-aligned ``PIPE_MTE3`` coherent-L2
writes, with zero host synchronization and zero ``UB_MEM`` / ``aclshmem`` dependency.
"""

from __future__ import annotations
from functools import lru_cache

import torch
import triton
import triton.language as tl

from .context import CcuContext, CcuWork
from .program import CCU_COND_EQ, CCU_COND_NE, CCU_NOTIFY_DONE, CCU_NOTIFY_P2P_READY, CcuProgramBuilder

# Per-stage control buffer layout (136 x int64 = 1088 bytes, 64B cacheline aligned):
#   words[0..7]    (+0 B,   64 B): word[0] = wakeup flag (0=idle, 1=ready)
#   words[8..67]   (+64 B, 480 B): up to 15 slice descriptors, 4 x int64 (32 B) each:
#                                  [src_byte_off, dst_byte_off, step_bytes, tail_bytes]
#   words[68..69]: chunk count and optional step in bytes (both zero in ordinary mode)
#   words[72..135] (+576 B, 512 B): up to 8 local-slot ready cachelines, 8 x int64 (64 B) each:
#                                   word[72 + slot * 8] = completed_epoch
_CTRL_STAGE_WORDS = 136
_DESC_BASE_WORD = 8
_DESC_STRIDE_WORDS = 4
_CHUNK_CONFIG_WORD = 68
_STEP_CONFIG_WORD = 69
_READY_SRC_BASE_WORD = 72
_READY_STRIDE_WORDS = 8  # 64 bytes per ready slot
MAX_CCU_WRITE_BYTES = 256 * 1024 * 1024  # CANN CCU_MAX_COMM_DATA
READY_STRIDE = tl.constexpr(_READY_STRIDE_WORDS)  # int64 elements between dl.wait signals
_CHUNK_CONFIG = tl.constexpr(_CHUNK_CONFIG_WORD)
_STEP_CONFIG = tl.constexpr(_STEP_CONFIG_WORD)
_MAX_WRITE = tl.constexpr(MAX_CCU_WRITE_BYTES)


def plan_chunk_rows(rows: int, row_bytes: int, tile_rows: int, num_chunks: int) -> tuple[int, int]:
    """Return (rows per chunk, actual chunks) for a contiguous, tile-aligned put."""
    if type(num_chunks) is not int or not 1 <= num_chunks <= 8:
        raise ValueError("num_chunks must be an integer in [1, 8]")
    if min(rows, row_bytes, tile_rows) < 1:
        raise ValueError("expected positive rows, row_bytes and tile_rows")
    step = min(rows, triton.cdiv(rows, tile_rows * num_chunks) * tile_rows)
    max_rows = MAX_CCU_WRITE_BYTES // row_bytes
    if step > max_rows:
        step = max_rows // tile_rows * tile_rows
    if step == 0 or rows > 8 * step:
        raise ValueError("a peer shard must fit in at most 8 tile-aligned CCU writes")
    return step, triton.cdiv(rows, step)


@triton.jit
def ccu_publish_slice_desc(
    stage_ctrl_ptr,
    slice_idx,
    src_byte_off,
    dst_byte_off,
    nbytes,
):
    """Publish one logical put. The CCU only needs additions to walk the chunks."""
    lanes = tl.arange(0, 4)
    z64 = tl.zeros((), dtype=tl.int64)
    # The immutable stage header keeps the device on the host's schedule.
    # Ordinary mode uses the original [src, dst, nbytes, 0] layout.
    chunks = tl.load(stage_ctrl_ptr + _CHUNK_CONFIG)
    step = nbytes + z64
    tail = z64
    if chunks > 1:
        requested = tl.load(stage_ctrl_ptr + _STEP_CONFIG)
        if (requested > 0) & ((chunks - 1) * requested <= step):
            step = requested
        else:
            step = step // chunks
            # Near the physical limit the remainder may make the last
            # write too large. Spread that remainder over the earlier writes.
            step += (nbytes - (chunks - 1) * step > _MAX_WRITE).to(tl.int64)
        tail = nbytes - (chunks - 1) * step
    val = tl.zeros((4, ), dtype=tl.int64)
    val = tl.where(lanes == 0, src_byte_off + z64, val)
    val = tl.where(lanes == 1, dst_byte_off + z64, val)
    val = tl.where(lanes == 2, step, val)
    val = tl.where(lanes == 3, tail, val)
    base = 8 + slice_idx * 4
    tl.store(stage_ctrl_ptr + base + lanes, val)


@triton.jit
def ccu_publish_ready_value(
    stage_ctrl_ptr,
    local_slot_idx,
    epoch_val,
):
    """Stage a 64-byte aligned ready-epoch cacheline in ``stage_ctrl_ptr`` via ``PIPE_MTE3``."""
    lanes = tl.arange(0, READY_STRIDE)
    z64 = tl.zeros((), dtype=tl.int64)
    val = tl.where(lanes == 0, epoch_val + z64, z64)
    base = 72 + local_slot_idx * READY_STRIDE
    tl.store(stage_ctrl_ptr + base + lanes, val)


@triton.jit
def ccu_wakeup_stage(stage_ctrl_ptr):
    """Drain preceding ``PIPE_MTE3`` descriptor stores and set coherent-L2 ``flag = 1`` to wake IO-Die CCU."""
    tl.debug_barrier()
    lanes = tl.arange(0, 8)
    flag_line = tl.where(lanes == 0, 1, 0).to(tl.int64)
    tl.store(stage_ctrl_ptr + lanes, flag_line)
    # Publish the wakeup before a following scalar dl.wait can block this
    # program. Otherwise both the CCU and the consumer may wait for each other.
    tl.debug_barrier()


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
        Independent descriptors per peer (default 4 in ordinary mode, 1 in chunked mode).
        At most 15 (slot, peer) pairs fit in one stage.
    num_stages : int
        Number of ring stages (default ``4``).
    sync_on_complete : bool
        In ordinary mode, finish with a barrier across all ranks (default True).
        In chunked mode the final chunk always includes this synchronization.
    sync_on_start : bool
        After wakeup, wait for all ranks before writing. Use when the previous
        kernel may still be reading the same inbox on another rank. Enabled by default
        in chunked mode.
    num_chunks : int
        With 1 (default) the CCU signals each destination after the whole batch.
        With 2..8 all ranks exchange one contiguous put per peer and publish a
        local epoch per chunk after all incoming and outgoing writes for it finish.
    chunk_bytes : int, optional
        Size of each non-final chunk, e.g. a whole number of rows. By default
        use floor(nbytes / num_chunks) and include the remainder in the last chunk.
    """

    def __init__(
        self,
        ctx: CcuContext,
        src_tensor: torch.Tensor,
        dst_tensor: torch.Tensor,
        num_local_slots: int | None = None,
        num_stages: int = 4,
        sync_on_complete: bool = True,
        sync_on_start: bool | None = None,
        *,
        num_chunks: int = 1,
        chunk_bytes: int | None = None,
    ):
        self.ctx = ctx
        if type(num_chunks) is not int or not 1 <= num_chunks <= 8:
            raise ValueError("num_chunks must be an integer in [1, 8]")
        if chunk_bytes is not None and (num_chunks == 1 or type(chunk_bytes) is not int
                                        or not 1 <= chunk_bytes <= MAX_CCU_WRITE_BYTES):
            raise ValueError("chunk_bytes requires num_chunks > 1 and a size in [1, 256 MiB]")
        if num_local_slots is None:
            num_local_slots = 1 if num_chunks > 1 else 4
        if num_chunks > 1 and num_local_slots != 1:
            raise ValueError("chunked mode uses one logical put per peer, set num_local_slots=1")
        self.num_chunks = num_chunks
        self.num_local_slots = int(num_local_slots)
        self.num_stages = int(num_stages)
        self.sync_on_complete = bool(sync_on_complete)
        self.sync_on_start = num_chunks > 1 if sync_on_start is None else bool(sync_on_start)
        if self.num_stages < 1:
            raise ValueError("num_stages must be positive")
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
        if num_chunks > 1:
            self.ctrl_tensor[:, _CHUNK_CONFIG_WORD] = num_chunks
            self.ctrl_tensor[:, _STEP_CONFIG_WORD] = chunk_bytes or 0
        # Ordinary mode indexes ready by sender. Chunked mode has one local
        # line per chunk, so even a late consumer can observe its exact epoch.
        ready_lines = num_chunks if num_chunks > 1 else ctx.world_size
        self.ready_tensor = torch.zeros(
            (self.num_stages, ready_lines, self.num_local_slots, _READY_STRIDE_WORDS),
            dtype=torch.int64,
            device=ctx.device,
        )
        torch.npu.synchronize()

        self.src_ptr, self.src_tok = ctx.tensor_ptr_and_token(self.src_tensor)
        self.ctrl_base_ptr, self.ctrl_tok = ctx.tensor_ptr_and_token(self.ctrl_tensor)
        self.ready_base_ptr, _ = ctx.tensor_ptr_and_token(self.ready_tensor)

        self.peer_dst_handles = ctx.exchange_tensor_handles(self.dst_tensor, cache=True)
        if num_chunks == 1:
            self.peer_ready_handles = ctx.exchange_tensor_handles(self.ready_tensor, cache=True)

        # Hcomm registrations live as long as the context. Bind addresses as
        # launch arguments so a shape sweep can reuse one registration.
        self._stage_args = [self._launch_args(s) for s in range(self.num_stages)]
        if num_chunks > 1:
            self._kernel_handle = self._register_chunked_kernel(ctx, num_chunks, self.sync_on_start)
        else:
            self._kernel_handle = self._register_sidecar_kernel(
                ctx, self.num_local_slots, self.sync_on_start, self.sync_on_complete)

    def stage_ctrl(self, stage: int) -> torch.Tensor:
        """Return the ``[136]`` ``int64`` control slice for ``stage`` to pass into ``@triton.jit``."""
        return self.ctrl_tensor[stage % self.num_stages]

    def stage_ready(self, stage: int) -> torch.Tensor:
        """Return int64 lines indexed by [sender, slot, lane] or [chunk, 0, lane].

        After a device commit, use dl.wait on lane 0 of slot 0. The line
        index is sender * num_local_slots or chunk, in units of READY_STRIDE.
        Keep this epoch visible until all consumers have read their data.
        """
        return self.ready_tensor[stage % self.num_stages]

    def peer_ordinal(self, target_rank: int) -> int:
        """Return ``0 .. n_peers - 1`` ordinal matching ``ctx.ordered_peers``."""
        return self.ctx.ordered_peers.index(target_rank)

    def slice_index(self, local_slot: int, peer_ord: int) -> int:
        """Return ``slice_idx`` expected by ``ccu_publish_slice_desc``."""
        return local_slot * self.n_peers + peer_ord

    def _launch_args(self, s: int) -> tuple[int, ...]:
        stage_ctrl_ptr = self.ctrl_base_ptr + s * _CTRL_STAGE_WORDS * 8
        if self.num_chunks > 1:
            ready_ptr = self.ready_base_ptr + s * self.num_chunks * _READY_STRIDE_WORDS * 8
            args = [stage_ctrl_ptr, self.src_ptr, self.src_tok, ready_ptr]
            for peer in self.ctx.ordered_peers:
                args.extend(self.peer_dst_handles[peer])
            return tuple(args)
        stage_ready_byte_off = ((s * self.ctx.world_size + self.ctx.rank) * self.num_local_slots * _READY_STRIDE_WORDS *
                                8)
        args = [stage_ctrl_ptr, self.src_ptr, self.src_tok, self.ctrl_tok]
        for peer in self.ctx.ordered_peers:
            rp, rt = self.peer_ready_handles[peer]
            args.extend((*self.peer_dst_handles[peer], rp + stage_ready_byte_off, rt))
        return tuple(args)

    def prelaunch(self, stage: int) -> CcuWork:
        """Launch the spinning IO-Die CCU sidecar on ``ctx.ccu_stream`` and return a ``CcuWork`` handle."""
        # Drain pending event records before the direct Hcomm launch. Otherwise
        # back-to-back prelaunches can overtake the preceding completion event,
        # leaving the producer that should wake this stage blocked on that event.
        self.ctx.launch(self._kernel_handle, self._stage_args[stage % self.num_stages])
        done_ev = self.ctx.next_async_event()
        done_ev.record(self.ctx.ccu_stream)
        return CcuWork(self.ctx.ccu_stream, done_ev)

    @staticmethod
    @lru_cache(maxsize=None)
    def _register_sidecar_kernel(ctx: CcuContext, num_slots: int, sync_on_start: bool, sync_on_complete: bool) -> int:
        n_peers = ctx.n_peers
        chs = ctx.channels
        all_peer_mask = (1 << n_peers) - 1

        def _build(b: CcuProgramBuilder):
            args = b.args(4 + 4 * n_peers)
            a_ctrl_ptr, v_src_base, v_src_tok, v_ctrl_tok = args[:4]
            v_pdst_base, v_pdst_tok = args[4::4], args[5::4]
            ra_sig = [b.remote_addr(token) for token in args[7::4]]
            for addr, ptr in zip(ra_sig, args[6::4]):
                b.set_addr(addr, ptr)
            ev_pay = b.event()
            ev_sig = b.event()

            v_sig_bytes = b.var(num_slots * _READY_STRIDE_WORDS * 8)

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
            if sync_on_start:
                b.barrier_all(chs, slot=CCU_NOTIFY_P2P_READY)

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
                b.write_mem(chs[pi], ra_sig[pi], la_sig, v_sig_bytes, ev_sig, pi)
            b.wait_event(ev_sig, all_peer_mask)
            if sync_on_complete:
                b.barrier_all(chs)

        return ctx.register_program("pipelined_mailbox", _build)

    @staticmethod
    @lru_cache(maxsize=None)
    def _register_chunked_kernel(ctx: CcuContext, num_chunks: int, sync_on_start: bool, sync_on_complete: bool=False) -> int:
        """Pipeline one logical put per peer using alternating DMA events."""
        channels = ctx.channels

        def _build(b: CcuProgramBuilder):
            args = b.args(4 + 2 * len(channels))
            ctrl, src_base, src_token, ready = args[:4]
            events = (b.event(), b.event())
            offset, ptr, epoch = b.var(), b.var(), b.var()
            zeros = b.block_vars(2)
            for zero in zeros:
                b.assign_imm(zero, 0)
            b.spin_wait_l2_flag(ctrl)
            if sync_on_start:
                b.barrier_all(channels, slot=CCU_NOTIFY_P2P_READY)
            b.assign_imm(offset, _READY_SRC_BASE_WORD * 8)
            b.add(ctrl, offset, dst_var=ptr)
            b.load_gm(ptr, epoch)

            # Read the descriptor exactly once. Clear both lengths so an
            # omitted put on the next use of this stage cannot replay data.
            routes = []
            for i in range(len(channels)):
                dst_base, dst_token = args[4 + 2 * i:6 + 2 * i]
                sp, dp, step, tail = b.block_vars(4)
                b.assign_imm(offset, (_DESC_BASE_WORD + i * _DESC_STRIDE_WORDS) * 8)
                b.add(ctrl, offset, dst_var=ptr)
                b.load_gm(ptr, sp, 4)
                b.add(src_base, sp, dst_var=sp)
                b.add(dst_base, dp, dst_var=dp)
                b.assign_imm(offset, 16)
                b.add(ptr, offset, dst_var=ptr)
                b.store_gm(ptr, zeros[0], 2)
                routes.append((b.local_addr(src_token), b.remote_addr(dst_token), sp, dp, step, tail))

            for tick in range(num_chunks + 1):
                # Queue k+1 before waiting for k. Each event only needs one bit
                # per peer, regardless of how many chunks a transfer contains.
                if tick < num_chunks:
                    for i, (local, remote, sp, dp, step, tail) in enumerate(routes):
                        length = tail if tick == num_chunks - 1 else step
                        with b.if_block(length, 0, CCU_COND_NE, f"chunk_put_{tick}_{i}"):
                            b.set_addr(local, sp)
                            b.set_addr(remote, dp)
                            b.write_mem(channels[i], remote, local, length, events[tick % 2], i)
                            if tick + 1 < num_chunks:
                                b.add(sp, step, dst_var=sp)
                                b.add(dp, step, dst_var=dp)
                if tick:
                    chunk = tick - 1
                    for i, (_, _, _, _, step, tail) in enumerate(routes):
                        length = tail if chunk == num_chunks - 1 else step
                        with b.if_block(length, 0, CCU_COND_NE, f"chunk_ack_{chunk}_{i}"):
                            b.wait_event(events[chunk % 2], 1 << i)
                    # All ranks participate even for zero-length transfers.
                    # The final exchange also provides the completion barrier.
                    for channel in channels:
                        b.notify_record(channel, CCU_NOTIFY_DONE, 1 << chunk)
                    for channel in channels:
                        b.notify_wait(channel, CCU_NOTIFY_DONE, 1 << chunk)
                    b.assign_imm(offset, chunk * _READY_STRIDE_WORDS * 8)
                    b.add(ready, offset, dst_var=ptr)
                    b.store_gm(ptr, epoch)

        return ctx.register_program("chunked_mailbox", _build)
