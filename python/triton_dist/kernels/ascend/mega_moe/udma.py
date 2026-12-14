# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Element-counted adapters for TD's byte-counted low-level UDMA APIs.

TD 40f139e removed the three legacy UDMA bindings. Keep the kernel
call sites' units, default peer queue and uint64 SET notifications unchanged.
These Python extern adapters emit one transport call each, without adding a
device function, kernel launch or completion wait.
"""

import triton.language as tl
from triton_dist.language.extra import libshmem_device

# Bind optional APIs outside JIT bodies: older Triton hashes dependencies even
# in constexpr-dead branches, including on installations without UDMA.
_putmem_nbi = getattr(libshmem_device, "putmem_nbi_lowlevel", None)
_putmem_signal_nbi = getattr(libshmem_device, "putmem_signal_nbi_lowlevel", None)
_quiet = getattr(libshmem_device, "quiet_lowlevel", None)
_UDMA = getattr(libshmem_device, "ACLSHMEM_TRANSPORT_UDMA", None)
_SET = getattr(libshmem_device, "ACLSHMEM_SIGNAL_SET", None)


def _nbytes(dest, num_elements, _semantic):
    element_bytes = dest.dtype.element_ty.primitive_bitwidth // 8
    return tl.mul(
        tl.cast(num_elements, tl.uint32, _semantic=_semantic),
        element_bytes, sanitize_overflow=False, _semantic=_semantic)


@tl.core.extern
def udma_put_nbi(dest, source, num_elements, pe, _semantic=None):
    return _putmem_nbi(
        dest, source, _nbytes(dest, num_elements, _semantic), pe,
        qp_id=None, transport=_UDMA, _semantic=_semantic)


@tl.core.extern
def udma_put_signal_nbi(dest, source, num_elements, sig_addr, signal, pe,
                        _semantic=None):
    return _putmem_signal_nbi(
        dest, source, _nbytes(dest, num_elements, _semantic),
        sig_addr, signal, _SET, pe,
        qp_id=None, transport=_UDMA, _semantic=_semantic)


@tl.core.extern
def udma_quiet(pe, _semantic=None):
    return _quiet(pe, qp_id=None, transport=_UDMA, _semantic=_semantic)


# Preserve the optional-binding contract used by non-UDMA kernel branches.
# Host guards check the new TD names before any UDMA launch.
if not callable(_putmem_nbi) or _UDMA is None:
    udma_put_nbi = None
if not callable(_putmem_signal_nbi) or _UDMA is None or _SET is None:
    udma_put_signal_nbi = None
if not callable(_quiet) or _UDMA is None:
    udma_quiet = None
