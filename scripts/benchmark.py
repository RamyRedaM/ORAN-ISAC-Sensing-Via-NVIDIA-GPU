"""Per-CPI timing of each stage on the active backend (CuPy GPU or NumPy CPU).

    python scripts/benchmark.py            # GPU if CuPy + CUDA are present
    DRONEISAC_GPU=0 python scripts/benchmark.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from droneisac import backend as B  # noqa: E402
from droneisac.config import NRConfig  # noqa: E402
from droneisac.scenario import three_site_network, demo_targets, demo_clutter  # noqa: E402
from droneisac.channel import simulate_cpi  # noqa: E402
from droneisac.processing import process_cpi, LinkState  # noqa: E402


def main(n=6):
    cfg = NRConfig()
    _, links = three_site_network()
    T, cl = demo_targets(), demo_clutter()
    rng = np.random.default_rng(0)
    print("device:", B.device_name())
    A = links[0].rx.array.n
    print(f"CPI cube: {A} antennas x {cfg.n_slow} occasions x {cfg.n_sc} subcarriers "
          f"= {A * cfg.n_slow * cfg.n_sc / 1e6:.1f} M complex samples per link")
    for lk in links:
        st = LinkState()
        ts, tp = [], []
        for f in range(n):
            t0 = time.perf_counter()
            H, _ = simulate_cpi(cfg, lk, T, cl, f * 0.1, rng)
            B.synchronize()
            t1 = time.perf_counter()
            process_cpi(H, cfg, lk, st)
            B.synchronize()
            t2 = time.perf_counter()
            if f:                      # skip warm-up (FFT plans, kernel compile)
                ts.append(t1 - t0)
                tp.append(t2 - t1)
        cpi_ms = cfg.n_slow * cfg.pri * 1e3
        print(f"{lk.name:6s} simulate {1e3 * np.mean(ts):7.1f} ms   process {1e3 * np.mean(tp):7.1f} ms   "
              f"(real-time budget per CPI: {cpi_ms:.0f} ms)")


if __name__ == "__main__":
    main()
