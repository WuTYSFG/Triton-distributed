# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Per-ProcessGroup Ascend A5 IO-Die CCU context and pre-registered multi-port kernels."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch_npu

from ._ext import load_ccu_ext
from .program import (
    CCU_COND_EQ,
    CCU_COND_NE,
    CCU_DTYPE_BF16,
    CCU_DTYPE_FP32,
    CCU_NOTIFY_P2P_READY,
    CCU_NOTIFY_REDUCE_READY,
    CCU_REDUCE_SUM,
    CcuProgramBuilder,
    register_ccu_program,
)


class CcuWork:
    """Stream-ordered work handle for asynchronous IO-Die CCU operations."""

    def __init__(self, ccu_stream: torch.npu.Stream, event: torch.npu.Event):
        self.ccu_stream = ccu_stream
        self.event = event

    def wait(self, stream: torch.npu.Stream | None = None) -> None:
        """Make ``stream`` (default: current NPU stream) wait for CCU completion without CPU blocking."""
        target = torch.npu.current_stream() if stream is None else stream
        target.wait_event(self.event)

    def synchronize(self) -> None:
        """Block host CPU until this CCU operation completes."""
        self.event.synchronize()


class CcuContext:
    """Manages IO-Die CCU UBC_CTP channels, stream thread, token cache, and reusable kernels.

    Operates strictly over ``libhcomm.so`` + ordinary ``torch.npu`` tensors with
    **zero dependency on aclshmem or UB_MEM**.
    """

    _INSTANCES: dict[int, "CcuContext"] = {}
    _PROG_COUNTER: int = 0

    def __init__(self, group: dist.ProcessGroup | None = None, notify_slots: int = 8):
        if not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before creating CcuContext")
        self.parent_group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        if self.world_size < 2:
            raise ValueError(f"CcuContext requires world_size >= 2, got {self.world_size}")
        if self.world_size > 16:
            raise ValueError(f"Single 16-bit CCU event mask supports up to 16 ranks, got {self.world_size}")

        self.n_peers = self.world_size - 1
        self.ordered_peers = [(self.rank + d) % self.world_size for d in range(1, self.world_size)]
        self.device_index = int(torch.npu.current_device())
        self.device = torch.device(f"npu:{self.device_index}")
        # In torch_npu (THNPModule_getCurrentRawStream -> c10_npu::getCurrentNPUStream),
        # querying the raw stream drains torch_npu's async host OpCommand ring buffer
        # (EmptyTaskQueue) before returning the aclrtStream handle (unlike NoWait).
        self._flush_host_task_queue = getattr(torch_npu._C, "_npu_getCurrentRawStream", None)
        self._cache_generation = 0
        self.ext = load_ccu_ext()

        # Create an HCCL subgroup configured for IO-Die CCU_SCHED (hccl_op_expansion_mode = 6)
        pg_opts = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        pg_opts.hccl_config = {"hccl_op_expansion_mode": 6}
        if group is None or group is dist.group.WORLD:
            ranks = list(range(self.world_size))
        else:
            ranks = dist.get_process_group_ranks(group)
        self.ccu_pg = dist.new_group(ranks=ranks, backend="hccl", pg_options=pg_opts)

        # Materialize lazy HcclComm on all ranks
        dummy = torch.zeros(1, dtype=torch.int32, device=self.device)
        dist.all_reduce(dummy, group=self.ccu_pg)
        torch.npu.synchronize()

        self.hccl_comm = int(self.ccu_pg._get_backend(torch.device("npu")).get_hccl_comm(self.rank))
        self.ins_handle = int(self.ext.query_ccu_ins(self.hccl_comm))

        self.ccu_stream = torch.npu.Stream(device=self.device)
        self._entry_event = torch.npu.Event()
        self._sync_done_event = torch.npu.Event()
        self._async_event_pool = [torch.npu.Event() for _ in range(16)]
        self._async_event_idx = 0
        self.thread_handle = int(
            self.ext.acquire_thread(self.hccl_comm, int(self.ccu_stream.npu_stream), int(notify_slots)))
        self.channels = tuple(
            int(c)
            for c in self.ext.acquire_ubc_channels(self.hccl_comm, self.rank, self.ordered_peers, int(notify_slots)))

        self._named_buffers: dict[str, tuple[torch.Tensor, list[tuple[int, int]]]] = {}

        # Pre-register standard multi-port pipelined kernels
        self._k_p2p_multi = self._build_p2p_multi_kernel()
        self._k_gm_a2av = self._build_gm_desc_a2av_kernel()
        self._k_reduce_bf16 = self._build_write_reduce_kernel(CCU_DTYPE_BF16, "bf16")
        self._k_reduce_fp32 = self._build_write_reduce_kernel(CCU_DTYPE_FP32, "fp32")

    @classmethod
    def get(cls, group: dist.ProcessGroup | None = None) -> "CcuContext":
        """Return (or lazily create) the singleton ``CcuContext`` for ``group``."""
        key = 0 if (group is None or group is dist.group.WORLD) else id(group)
        ctx = cls._INSTANCES.get(key)
        if ctx is None:
            ctx = cls(group=group)
            cls._INSTANCES[key] = ctx
        return ctx

    @classmethod
    def from_process_group(cls, group: dist.ProcessGroup | None = None) -> "CcuContext":
        return cls.get(group=group)

    def _unique_prog_name(self, base: str) -> str:
        CcuContext._PROG_COUNTER += 1
        return f"td_ccu_{base}_r{self.rank}_{CcuContext._PROG_COUNTER}"

    def register_program(self, base_name: str, build_fn) -> int:
        return register_ccu_program(self.ins_handle, self._unique_prog_name(base_name), build_fn)

    def next_async_event(self) -> torch.npu.Event:
        ev = self._async_event_pool[self._async_event_idx]
        self._async_event_idx = (self._async_event_idx + 1) & 15
        return ev

    def sync_entry_stream(self, caller_stream: torch.npu.Stream) -> None:
        if caller_stream.npu_stream != self.ccu_stream.npu_stream:
            self._entry_event.record(caller_stream)
            self.ccu_stream.wait_event(self._entry_event)

    def record_completion(self, caller_stream: torch.npu.Stream, async_op: bool) -> CcuWork | None:
        if async_op:
            ev = self.next_async_event()
            ev.record(self.ccu_stream)
            return CcuWork(self.ccu_stream, ev)
        if caller_stream.npu_stream != self.ccu_stream.npu_stream:
            self._sync_done_event.record(self.ccu_stream)
            caller_stream.wait_event(self._sync_done_event)
        return None

    def launch(self, kernel_handle: int, args: list[int] | tuple[int, ...], flush_host_queue: bool = True) -> None:
        # Drain torch_npu's async host OpCommand ring buffer via THNPModule_getCurrentRawStream
        # (c10_npu::getCurrentNPUStream -> NPUQueue::EmptyTaskQueue, without stalling NPU device
        # execution) so preceding ATen ops (copy_, Event.record, Stream.wait_event) reach CANN
        # before main-thread HcommCcuKernelLaunch.
        if flush_host_queue and self._flush_host_task_queue is not None:
            self._flush_host_task_queue(self.device_index)
        self.ext.launch(self.thread_handle, int(kernel_handle), args)

    def tensor_ptr_and_token(self, tensor: torch.Tensor) -> tuple[int, int]:
        if not tensor.is_npu:
            raise TypeError("CCU requires NPU tensors")
        # Obtain token for underlying storage allocation so views/slices work seamlessly
        storage = tensor.untyped_storage()
        base_ptr = int(storage.data_ptr())
        total_bytes = int(storage.nbytes())
        if total_bytes == 0:
            return int(tensor.data_ptr()), 0
        tok = int(self.ext.get_mem_token(base_ptr, total_bytes, True))
        return int(tensor.data_ptr()), tok

    def exchange_tensor_handles(
        self,
        tensor: torch.Tensor,
        cache: bool = True,
    ) -> list[tuple[int, int]]:
        """Exchange ``(data_ptr, mem_token)`` across all ranks in ``parent_group``.

        Caches handles directly on the live ``torch.Tensor`` Python object (never in a
        raw-pointer table) so ``NPUCachingAllocator`` address reuse across temporary
        tensors can never cause a stale peer-pointer hit, while persistent tensors
        reused across iterations incur zero host communication after the first call.
        """
        ptr, tok = self.tensor_ptr_and_token(tensor)
        nbytes = int(tensor.numel() * tensor.element_size())
        if cache:
            attached = getattr(tensor, "_ccu_peer_handles", None)
            if (attached is not None and len(attached) == 5 and attached[0] == ptr and attached[1] == nbytes
                    and attached[2] == id(self) and attached[3] == self._cache_generation):
                return attached[4]
        gathered: list[tuple[int, int]] = [(0, 0)] * self.world_size
        dist.all_gather_object(gathered, (ptr, tok), group=self.parent_group)
        if cache:
            try:
                setattr(tensor, "_ccu_peer_handles", (ptr, nbytes, id(self), self._cache_generation, gathered))
            except AttributeError:
                pass
        return gathered

    def register_buffer(self, name: str, tensor: torch.Tensor) -> list[tuple[int, int]]:
        """Explicitly pre-register a persistent workspace buffer across ranks."""
        handles = self.exchange_tensor_handles(tensor, cache=True)
        self._named_buffers[name] = (tensor, handles)
        return handles

    def clear_caches(self) -> None:
        self._cache_generation += 1
        self._named_buffers.clear()
        self.ext.clear_token_cache()

    def _build_p2p_multi_kernel(self) -> int:
        """Args: [pre_sync, src_tok, (src_ptr_pi, dst_ptr_pi, dst_tok_pi, nbytes_pi) x n_peers]."""
        n_peers = self.n_peers
        chs = self.channels

        def _build(b: CcuProgramBuilder):
            args = b.args(2 + 4 * n_peers)
            pre_sync = args[0]
            src_tok = args[1]
            ev = b.event()

            with b.if_block(pre_sync, 1, CCU_COND_EQ, "p2p_pre"):
                b.barrier_all(chs, slot=CCU_NOTIFY_P2P_READY)

            la = [b.local_addr(src_tok) for _ in range(n_peers)]
            ra = [b.remote_addr() for _ in range(n_peers)]
            for pi in range(n_peers):
                s_ptr = args[2 + 4 * pi]
                d_ptr = args[3 + 4 * pi]
                d_tok = args[4 + 4 * pi]
                nbytes = args[5 + 4 * pi]
                b.set_addr(la[pi], s_ptr)
                b.set_addr(ra[pi], d_ptr, d_tok)
                with b.if_block(nbytes, 0, CCU_COND_NE, f"p2p_w_{pi}"):
                    b.write_mem(chs[pi], ra[pi], la[pi], nbytes, ev, pi)

            for pi in range(n_peers):
                nbytes = args[5 + 4 * pi]
                with b.if_block(nbytes, 0, CCU_COND_NE, f"p2p_ew_{pi}"):
                    b.wait_event(ev, 1 << pi)

            b.barrier_all(chs)

        return self.register_program("p2p_multi", _build)

    def _build_gm_desc_a2av_kernel(self) -> int:
        """Zero-D2H AllToAllv reading [3, world_size] uint64 descriptor directly from NPU GM.

        GM descriptor layout (3 * world_size uint64 words):
          words[0 .. W-1]      : src_byte_offset for target rank r
          words[W .. 2W-1]     : dst_byte_offset on target rank r
          words[2W .. 3W-1]    : nbytes for target rank r (0 = skipped in hardware)
        Args: [desc_ptr, src_base, src_tok, (dst_base_pi, dst_tok_pi) x n_peers]
        """
        w = self.world_size
        n_peers = self.n_peers
        ordered_peers = self.ordered_peers
        chs = self.channels

        def _build(b: CcuProgramBuilder):
            args = b.args(3 + 2 * n_peers)
            desc_ptr = args[0]
            src_base = args[1]
            src_tok = args[2]
            ev = b.event()

            b.barrier_all(chs, slot=CCU_NOTIFY_P2P_READY)

            blk = b.block_vars(3 * w)
            b.load_gm(desc_ptr, blk[0], 3 * w)

            la = [b.local_addr(src_tok) for _ in range(n_peers)]
            ra = [b.remote_addr(args[4 + 2 * pi]) for pi in range(n_peers)]
            v_tmp = b.var()

            for pi, peer in enumerate(ordered_peers):
                src_off = blk[peer]
                dst_off = blk[w + peer]
                nbytes = blk[2 * w + peer]
                with b.if_block(nbytes, 0, CCU_COND_NE, f"gma2a_w_{pi}"):
                    b.add(src_base, src_off, dst_var=v_tmp)
                    b.set_addr(la[pi], v_tmp)
                    b.add(args[3 + 2 * pi], dst_off, dst_var=v_tmp)
                    b.set_addr(ra[pi], v_tmp)
                    b.write_mem(chs[pi], ra[pi], la[pi], nbytes, ev, pi)

            for pi, peer in enumerate(ordered_peers):
                nbytes = blk[2 * w + peer]
                with b.if_block(nbytes, 0, CCU_COND_NE, f"gma2a_ew_{pi}"):
                    b.wait_event(ev, 1 << pi)

            b.barrier_all(chs)

        return self.register_program("gm_desc_a2av", _build)

    def _build_write_reduce_kernel(self, dtype_code: int, tag: str) -> int:
        """Args: [src_tok, nbytes, (src_ptr_pi, dst_ptr_pi, dst_tok_pi) x n_peers]."""
        n_peers = self.n_peers
        chs = self.channels
        all_mask = (1 << n_peers) - 1

        def _build(b: CcuProgramBuilder):
            args = b.args(2 + 3 * n_peers)
            src_tok = args[0]
            nbytes = args[1]
            ev = b.event()

            # Pre-barrier guarantees every rank has initialized its destination accumulation buffer
            b.barrier_all(chs, slot=CCU_NOTIFY_REDUCE_READY)

            la = [b.local_addr(src_tok) for _ in range(n_peers)]
            ra = [b.remote_addr() for _ in range(n_peers)]
            for pi in range(n_peers):
                b.set_addr(la[pi], args[2 + 3 * pi])
                b.set_addr(ra[pi], args[3 + 3 * pi], args[4 + 3 * pi])
                b.write_reduce(chs[pi], ra[pi], la[pi], nbytes, dtype_code, CCU_REDUCE_SUM, ev, pi)

            b.wait_event(ev, all_mask)
            b.barrier_all(chs)

        return self.register_program(f"write_reduce_{tag}", _build)
