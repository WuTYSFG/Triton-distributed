# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""JIT/AOT loader for the standalone C++17 Ascend CCU runtime extension."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sysconfig

_EXT_MOD = None


def _find_cpp_source() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[3] / "csrc" / "ascend_ccu" / "ccu_runtime_ext.cpp",
        here.parent / "csrc" / "ccu_runtime_ext.cpp",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Cannot locate ccu_runtime_ext.cpp (searched: {[str(p) for p in candidates]})")


def load_ccu_ext():
    """Load prebuilt or JIT-compiled ``_C_ascend_ccu`` extension safely across MPI/torchrun ranks."""
    global _EXT_MOD
    if _EXT_MOD is not None:
        return _EXT_MOD

    try:
        from triton_dist import _C_ascend_ccu as prebuilt  # type: ignore
        _EXT_MOD = prebuilt
        return _EXT_MOD
    except ImportError:
        pass

    cpp_path = _find_cpp_source()
    cpp_bytes = cpp_path.read_bytes()
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    digest = hashlib.sha256(cpp_bytes + ext_suffix.encode("utf-8")).hexdigest()[:16]

    default_cache = Path.home() / ".cache" / "triton_dist_ccu"
    cache_dir = Path(os.environ.get("TRITON_DIST_CCU_CACHE_DIR", str(default_cache)))
    cache_dir.mkdir(parents=True, exist_ok=True)

    so_path = cache_dir / f"_C_ascend_ccu_{digest}{ext_suffix}"
    lock_path = cache_dir / f"_C_ascend_ccu_{digest}.lock"

    if not so_path.is_file():
        with open(lock_path, "w", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                if not so_path.is_file():
                    tmp_so = cache_dir / f"_C_ascend_ccu_{digest}.tmp.{os.getpid()}{ext_suffix}"
                    py_inc = sysconfig.get_path("include")
                    cxx = os.environ.get("CXX", "g++")
                    subprocess.check_call([
                        cxx,
                        "-O3",
                        "-std=c++17",
                        "-shared",
                        "-fPIC",
                        f"-I{py_inc}",
                        str(cpp_path),
                        "-ldl",
                        "-o",
                        str(tmp_so),
                    ])
                    os.replace(tmp_so, so_path)
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    spec = importlib.util.spec_from_file_location("_C_ascend_ccu", str(so_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT_MOD = mod
    return _EXT_MOD
