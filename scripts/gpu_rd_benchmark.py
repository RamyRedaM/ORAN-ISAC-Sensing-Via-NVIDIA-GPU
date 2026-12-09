"""Range-Doppler map timing: this system against the NVIDIA ISAC SDK's own kernel, same input, same machine.

NVIDIA reports about 2.4 ms per range-Doppler map on DGX Spark and 1.6 ms on GH200 (Aerial Sense
blog, ISAC SDK 1.1), without saying what a map contains. Published numbers from different
workloads cannot be compared, so this script times both implementations on identical CSI on the
machine it runs on, and lists the workload with every number:

  workloads   sdk-measured   4 antennas x 128 slots x 1632 tones, the SDK's Scene B setting
                             (clutter band 0.78 Hz, spatial null rank 1, FFT 2048 x 256)
              neural-mti     4 x 40 x 1632, NeuralMTI v0.1.0's grid (FFT 4096 x 128)
  this system rd             clutter band + spatial null + range-Doppler map, the SDK's FFT sizes
              rd+cfar        the same plus CA-CFAR
              full           per-chain direct-path alignment + rd + cfar (what detect_cpis runs)
  NVIDIA SDK  rd             compute_rd_cube + combine_antennas (clutter band, null, map)

Each is timed per map with the data already on the device, after warm-up, as the median of
``--reps`` runs, alone (batch 1) and as four UEs at once (batch 4, time per map). On a GPU the
host-to-device copy of one CPI is timed separately.

    python scripts/gpu_rd_benchmark.py                 # CPU, and the GPU when CuPy / CUDA torch see one
    DRONEISAC_GPU=0 python scripts/gpu_rd_benchmark.py # CPU only

Writes results/gpu_benchmark/<host>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from droneisac.srs_gpu import rd_map_xp  # noqa: E402
from droneisac.srs_sensing import C, SrsDetectionConfig  # noqa: E402

LAM = C / 3.625e9
NVIDIA_PUBLISHED_MS = {"DGX Spark": 2.4, "GH200": 1.6}
WORKLOADS = {"sdk-measured": dict(S=128, ov_delay=1.2, ov_doppler=1.2),
             "neural-mti": dict(S=40, ov_delay=2.5, ov_doppler=3.2)}


def cupy_or_none():
    if os.environ.get("DRONEISAC_GPU", "1") == "0":
        return None
    try:
        import cupy as cp  # type: ignore
        return cp if cp.cuda.runtime.getDeviceCount() > 0 else None
    except Exception:
        return None


def torch_or_none():
    try:
        import torch
        return torch
    except ImportError:
        return None


def timeit(fn, sync, reps, warm=3):
    for _ in range(warm):
        fn()
    sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts))


def our_cfg(w):
    return SrsDetectionConfig(oversample_delay=w["ov_delay"], oversample_doppler=w["ov_doppler"],
                              max_excess_m=C / 60e3, cpi_slots=w["S"])


def sdk_pre(w):
    from aerial_isac.pipeline import detection_config as dc
    proc = dc.from_mapping(dc.DetectionConfig, {"preprocessing": {"clutter_band_hz": 0.78, "static_spatial_null_rank": 1}})
    return replace(proc.preprocessing, oversampling_delay=w["ov_delay"], oversampling_doppler=w["ov_doppler"])


def run(reps: int) -> dict:
    rng = np.random.default_rng(0)
    cp = cupy_or_none()
    torch = torch_or_none()
    have_sdk = False
    try:
        from aerial_isac.pipeline.detection import combine_antennas, compute_rd_cube
        have_sdk = torch is not None
    except Exception:
        pass
    devices = [("cpu", np)] + ([("gpu", cp)] if cp is not None else [])
    rows = []
    for wname, w in WORKLOADS.items():
        S = w["S"]
        H4 = (rng.standard_normal((4, 4, S, 1632)) + 1j * rng.standard_normal((4, 4, S, 1632))).astype(np.complex64)
        cfg = our_cfg(w)
        kw = dict(tone_spacing_hz=60e3, slot_rate_hz=400.0, wavelength_m=LAM, cfg=cfg)
        for dname, xp in devices:
            sync = (lambda: cp.cuda.Stream.null.synchronize()) if xp is not np else (lambda: None)
            for B in (1, 4):
                Hd = xp.asarray(H4[:B])
                for stage, a, d in (("rd", False, False), ("rd+cfar", False, True), ("full", True, True)):
                    ms = timeit(lambda: rd_map_xp(Hd, align=a, detect=d, **kw), sync, reps) / B
                    rows.append(dict(impl="droneisac", workload=wname, device=dname, batch=B, stage=stage, ms_per_map=ms))
            if xp is not np:
                rows.append(dict(impl="droneisac", workload=wname, device=dname, batch=1, stage="host-to-device copy",
                                 ms_per_map=timeit(lambda: cp.asarray(H4[0]), sync, reps)))
        if have_sdk:
            pre = sdk_pre(w)
            tdevs = [("cpu", "cpu")] + ([("gpu", "cuda")] if torch.cuda.is_available() else [])
            for dname, tdev in tdevs:
                sync = (lambda: torch.cuda.synchronize()) if tdev == "cuda" else (lambda: None)
                for B in (1, 4):
                    hs = [torch.as_tensor(H4[b]).to(tdev) for b in range(B)]
                    ms = timeit(lambda: [combine_antennas(compute_rd_cube(h, pre, slot_rate_hz=400.0)) for h in hs],
                                sync, reps) / B
                    rows.append(dict(impl="NVIDIA SDK", workload=wname, device=dname, batch=B, stage="rd", ms_per_map=ms))
    return {"host": socket.gethostname(), "cpu": platform.processor() or platform.machine(),
            "cpu_threads": os.cpu_count(), "gpu": gpu_name(cp, torch), "rows": rows,
            "nvidia_published_ms_per_map": NVIDIA_PUBLISHED_MS,
            "note": "NVIDIA's published figures do not state their workload; compare rows of this file with each other"}


def gpu_name(cp, torch):
    if cp is not None:
        try:
            return cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
        except Exception:
            pass
    if torch is not None and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "results" / "gpu_benchmark"))
    ap.add_argument("--name", default=None, help="file name of the result (default: the host name)")
    a = ap.parse_args()
    res = run(a.reps)
    print(f"host {res['host']}  CPU {res['cpu']} ({res['cpu_threads']} threads)  GPU {res['gpu'] or 'none'}")
    print(f"{'workload':14s}{'implementation':15s}{'device':8s}{'batch':>6s}  {'stage':22s}{'ms per map':>11s}")
    for r in res["rows"]:
        print(f"{r['workload']:14s}{r['impl']:15s}{r['device']:8s}{r['batch']:6d}  {r['stage']:22s}{r['ms_per_map']:11.2f}")
    print("NVIDIA published (workload not stated): DGX Spark 2.4 ms, GH200 1.6 ms per map")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.name or res['host'].split('.')[0]}.json"
    f.write_text(json.dumps(res, indent=2))
    print(f"wrote {f}")


if __name__ == "__main__":
    main()
