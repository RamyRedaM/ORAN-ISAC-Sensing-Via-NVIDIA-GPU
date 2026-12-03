"""Array backend: CuPy on an NVIDIA GPU when available, NumPy otherwise.

Every heavy signal-processing step (channel synthesis, FFTs, beamforming,
CFAR) calls ``xp()`` so the same code runs on a laptop CPU, a DGX Spark
(GB10) or a GH200. Set DRONEISAC_GPU=0 to force the CPU.
"""
from __future__ import annotations

import os
import numpy as np

_xp = np
_gpu = False


def use_gpu(flag: bool = True) -> bool:
    """Try to switch to CuPy. Returns True when a CUDA device is active."""
    global _xp, _gpu
    if flag:
        try:
            import cupy as cp  # type: ignore

            if cp.cuda.runtime.getDeviceCount() > 0:
                _xp, _gpu = cp, True
                return True
        except Exception:
            pass
    _xp, _gpu = np, False
    return False


def xp():
    return _xp


def on_gpu() -> bool:
    return _gpu


def ndimage():
    """scipy.ndimage on CPU, cupyx.scipy.ndimage on the GPU."""
    if _gpu:
        import cupyx.scipy.ndimage as ndi  # type: ignore
        return ndi
    import scipy.ndimage as ndi
    return ndi


def to_cpu(a):
    if hasattr(a, "get"):
        return a.get()
    return np.asarray(a)


def asarray(a, dtype=None):
    return _xp.asarray(a, dtype=dtype)


_np_rng = np.random.default_rng(12345)


def seed(n: int):
    global _np_rng
    _np_rng = np.random.default_rng(n)
    if _gpu:
        import cupy as cp  # type: ignore
        cp.random.seed(n)


def randn(shape):
    """float32 standard normal on the active backend."""
    if _gpu:
        return _xp.random.standard_normal(shape, dtype=_xp.float32)
    return _np_rng.standard_normal(shape, dtype=np.float32)


def device_name() -> str:
    if _gpu:
        import cupy as cp  # type: ignore

        props = cp.cuda.runtime.getDeviceProperties(0)
        name = props["name"]
        return name.decode() if isinstance(name, bytes) else str(name)
    return "CPU (NumPy)"


def synchronize():
    if _gpu:
        import cupy as cp  # type: ignore

        cp.cuda.Stream.null.synchronize()


if os.environ.get("DRONEISAC_GPU", "auto") != "0":
    use_gpu(True)
