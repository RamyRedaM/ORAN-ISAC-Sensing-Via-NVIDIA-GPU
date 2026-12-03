"""GPU readiness check: environment report, then CPU vs GPU equivalence and timing.

    python scripts/gpu_check.py

1. Prints driver, CUDA runtime, CuPy, NumPy versions and the GPU (name, compute
   capability, memory).
2. Simulates one CPI per link on the CPU, then runs Stage 1 + Stage 2 on the
   CPU (NumPy) and on the GPU (CuPy) with the same input, and checks that the
   range-Doppler maps and the detections agree.
3. Times both paths per link.

Exit code 0 = GPU path verified, 1 = no usable GPU, 2 = mismatch.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from droneisac import backend as B  # noqa: E402
from droneisac.config import NRConfig  # noqa: E402
from droneisac.channel import simulate_cpi  # noqa: E402
from droneisac.processing import periodogram, spatial_detect, LinkState  # noqa: E402
from droneisac.scenario import three_site_network, demo_targets, demo_clutter  # noqa: E402


def environment() -> bool:
    print(f"Python  {sys.version.split()[0]}")
    print(f"NumPy   {np.__version__}")
    try:
        import cupy as cp
    except Exception as e:  # noqa: BLE001
        print(f"CuPy    not importable: {e}")
        print("Install: pip install 'cupy-cuda13x[ctk]'  (or cupy-cuda12x[ctk] on CUDA 12)")
        return False
    print(f"CuPy    {cp.__version__}")
    try:
        n = cp.cuda.runtime.getDeviceCount()
    except Exception as e:  # noqa: BLE001
        print(f"CUDA    no usable device or driver: {e}")
        return False
    drv = cp.cuda.runtime.driverGetVersion()
    rt = cp.cuda.runtime.runtimeGetVersion()
    print(f"CUDA    driver API {drv // 1000}.{(drv % 1000) // 10}, runtime {rt // 1000}.{(rt % 1000) // 10}, devices: {n}")
    for i in range(n):
        p = cp.cuda.runtime.getDeviceProperties(i)
        name = p["name"].decode() if isinstance(p["name"], bytes) else p["name"]
        print(f"GPU {i}   {name}, compute capability {p['major']}.{p['minor']}, "
              f"{p['totalGlobalMem'] / 2**30:.1f} GiB")
    return n > 0


def run_link(H_np, cfg, link, gpu: bool):
    B.use_gpu(gpu)
    H = B.asarray(H_np) if gpu else H_np
    st = LinkState()
    B.synchronize()
    t = time.perf_counter()
    s1 = periodogram(H, cfg, link, st)
    out = spatial_detect(s1, cfg, link, st, keep_maps=True)
    B.synchronize()
    dt = time.perf_counter() - t
    return out, dt


def main():
    if not environment():
        sys.exit(1)
    cfg = NRConfig()
    _, links = three_site_network()
    targets = demo_targets()
    worst = 0.0
    ok = True
    print("\nlink      CPU ms   GPU ms   speed-up   detections CPU/GPU   max RD-map diff (dB)")
    for lk in links:
        B.use_gpu(False)
        rng = np.random.default_rng(11)
        B.seed(11)
        H_np, _ = simulate_cpi(cfg, lk, targets, demo_clutter(), 2.0, rng)
        H_np = np.asarray(H_np)
        cpu, tc = run_link(H_np, cfg, lk, gpu=False)
        run_link(H_np, cfg, lk, gpu=True)                  # warm-up: cuFFT plans, kernel compile
        gpu, tg = run_link(H_np, cfg, lk, gpu=True)
        a, b = cpu["rd_map_db"], gpu["rd_map_db"]
        strong = a > np.percentile(a, 50)
        diff = float(np.max(np.abs(a[strong] - b[strong])))
        worst = max(worst, diff)
        pc = sorted(round(d["path"]) for d in cpu["detections"])
        pg = sorted(round(d["path"]) for d in gpu["detections"])
        same = len(pc) == len(pg) and all(abs(x - y) <= 2 for x, y in zip(pc, pg))
        ok &= same and diff < 0.5
        print(f"{lk.name:8s} {tc * 1e3:7.1f}  {tg * 1e3:7.1f}  {tc / tg:8.1f}x   {len(pc):5d} / {len(pg):<5d}"
              f"          {diff:6.3f}")
    print(f"\nreal-time budget: {cfg.n_slow * cfg.pri * 1e3:.0f} ms per CPI per link")
    if ok:
        print("RESULT: GPU path verified (detections match, RD maps within 0.5 dB).")
        sys.exit(0)
    print("RESULT: CPU and GPU differ. Please open an issue with this output.")
    sys.exit(2)


if __name__ == "__main__":
    main()
