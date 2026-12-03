#!/usr/bin/env python3
"""Uplink SRS sensing on E3 replay traces (NVIDIA Aerial format).

Two modes:

  Synthetic (default): simulate a UE-to-gNB SRS link with a flying drone, static clutter,
  oscillator phase drift and timing jitter; export it as an E3 replay trace; read the
  trace back; run the SRS sensing chain with three clutter-suppression settings and
  score each with SDK-aligned metrics.

      python scripts/srs_trace_pipeline.py

  Measured: run the same chain on a trace of the nvidia/aerial-isac-srs-iq dataset.

      python scripts/srs_trace_pipeline.py --trace run-002/srs_iq.trace \\
          --network run-002/network.json --targets run-002/targets.json --ue-index 0

Outputs go to results/srs_trace/ (summary JSON and a range-Doppler figure).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from droneisac import e3trace  # noqa: E402
from droneisac.metrics import score_detections  # noqa: E402
from droneisac.srs_sensing import C, SrsDetectionConfig, SyntheticSrsScene, detect_cpis  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "srs_trace"
SETTINGS = {
    "A_no_suppression": dict(clutter_band_hz=None, spatial_null_rank=0, align_per_chain=False),
    "B_mean_removal": dict(clutter_band_hz=0.0, spatial_null_rank=0, align_per_chain=False),
    "C_band_0.78Hz_null_r1": dict(clutter_band_hz=0.78, spatial_null_rank=1, align_per_chain=False),
    "D_C_plus_per_chain_align": dict(clutter_band_hz=0.78, spatial_null_rank=1, align_per_chain=True),
}


def _plot(maps, title, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, axs = plt.subplots(1, len(maps), figsize=(5 * len(maps), 4), constrained_layout=True)
    axs = np.atleast_1d(axs)
    for a, (name, (t, P, ax)) in zip(axs, maps.items()):
        db = 10 * np.log10(P / np.median(P) + 1e-12)
        a.imshow(db, aspect="auto", origin="lower", vmin=0, vmax=40, cmap="viridis",
                 extent=[ax.excess_m[0], ax.excess_m[-1], ax.rate_mps[-1], ax.rate_mps[0]])
        a.set_title(name, fontsize=10)
        a.set_xlabel("excess bistatic path [m]")
        a.set_ylabel("bistatic range rate [m/s]")
    fig.suptitle(title)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def synthetic(args):
    sc = SyntheticSrsScene(n_slots=args.slots, seed=args.seed, rx_chain_drift_hz=args.drift_hz)
    t0 = time.time()
    H, t = sc.generate()
    gen_s = time.time() - t0
    tmp = Path(args.trace_out) if args.trace_out else Path(tempfile.mkdtemp()) / "synthetic_srs.trace"
    toa = np.zeros(H.shape[1], np.float32)
    t0 = time.time()
    n = e3trace.write_trace(tmp, H, slot_rate_hz=sc.slot_rate_hz, n_sym_buf=1, toa_us=toa)
    write_s = time.time() - t0
    size_mb = tmp.stat().st_size / 1e6
    t0 = time.time()
    with e3trace.E3Trace(tmp) as tr:
        H2, t2, _, ue = tr.read_csi()
    read_s = time.time() - t0
    rel_err = float(np.linalg.norm(H2 - H) / np.linalg.norm(H))
    if not args.trace_out:
        os.remove(tmp)
    truth = {round(x[0], 6): x for x in sc.truth}

    def truth_fn(tc):
        k = int(round(tc * sc.slot_rate_hz))
        x = sc.truth[min(max(k, 0), len(sc.truth) - 1)]
        return [(x[1], x[2])]

    summary = {"mode": "synthetic", "slots": int(H.shape[1]), "antennas": int(H.shape[0]), "tones": int(H.shape[2]),
               "carrier_hz": sc.carrier_hz, "slot_rate_hz": sc.slot_rate_hz,
               "trace": {"records": n, "size_mb": round(size_mb, 1), "write_s": round(write_s, 2),
                         "read_s": round(read_s, 2), "fp16_roundtrip_rel_error": rel_err,
                         "srs": {k: ue[k] for k in ("comb_size", "config_idx", "sequence_id", "t_srs")}},
               "rx_chain_drift_hz": sc.rx_chain_drift_hz, "generate_s": round(gen_s, 2), "settings": {}}
    maps = {}
    for name, kw in SETTINGS.items():
        cfg = SrsDetectionConfig(**kw)
        t0 = time.time()
        dets, times, mp = detect_cpis(H2, t2 - t2[0], tone_spacing_hz=60e3, slot_rate_hz=sc.slot_rate_hz,
                                      wavelength_m=sc.wavelength, cfg=cfg,
                                      array=(sc.n_rx[0], sc.n_rx[1], sc.spacing_m, 0.0), keep_maps=True)
        dt = time.time() - t0
        sc_ = score_detections(dets, truth_fn, times, range_gate_m=3.0, rate_gate_mps=1.0)
        sc_["processing_s_per_cpi"] = round(dt / max(len(times), 1), 3)
        summary["settings"][name] = sc_
        maps[name] = mp[len(mp) // 2]
        print(f"  {name:28s} Pd {sc_['detection_probability']:.2f}  false/CPI {sc_['false_alarms_per_cpi']:.2f}"
              f"  range RMSE {sc_['range_rmse_m']}  rate RMSE {sc_['rate_rmse_mps']}")
    OUT.mkdir(parents=True, exist_ok=True)
    _plot(maps, "Synthetic UE-to-gNB SRS link, n48 3.625 GHz, 100 MHz, 400 SRS/s", OUT / "srs_rd_maps.png")
    return summary


def measured(args):
    links, nr = e3trace.load_network(args.network) if args.network else ([], {"slot_rate_hz": 400.0})
    with e3trace.E3Trace(args.trace) as tr:
        rntis = tr.rntis()
        rnti = rntis[args.ue_index] if args.rnti is None else args.rnti
        H, t, toa, ue = tr.read_csi(rnti, stop=args.slots)
    link = links[args.ue_index] if links else None
    fc = link.carrier_hz if link else 3.62499e9
    lam = C / fc
    tone_hz = nr.get("subcarrier_spacing_hz", 30e3) * ue["comb_size"]
    array = (link.n_rows, link.n_cols, link.dh_m, 0.0) if link else (2, 2, 0.145, 0.0)
    cfg = SrsDetectionConfig(clutter_band_hz=args.band_hz, spatial_null_rank=args.null_rank,
                             cpi_slots=args.cpi_slots, hop_slots=args.cpi_slots)
    dets, times, mp = detect_cpis(H, t - t[0], tone_spacing_hz=tone_hz, slot_rate_hz=nr.get("slot_rate_hz", 400.0),
                                  wavelength_m=lam, cfg=cfg, array=array, keep_maps=True)
    summary = {"mode": "measured", "trace": str(args.trace), "rnti": rnti, "rntis": rntis,
               "slots": int(H.shape[1]), "antennas": int(H.shape[0]), "tones": int(H.shape[2]),
               "cpis": len(times), "detections": len(dets)}
    if args.targets and link:
        tg = e3trace.load_targets(args.targets)

        def truth_fn(tc):
            out = []
            for _, f in tg:
                p = f(t[0] + tc)[0]
                if np.all(np.isfinite(p)):
                    p1 = f(t[0] + tc + 0.05)[0]
                    path = np.linalg.norm(p - link.tx_pos) + np.linalg.norm(p - link.rx_pos)
                    path1 = np.linalg.norm(p1 - link.tx_pos) + np.linalg.norm(p1 - link.rx_pos)
                    out.append((path - link.baseline_m - args.range_offset_m, (path1 - path) / 0.05))
            return out
        summary["score"] = score_detections(dets, truth_fn, times, 3.0, 1.0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "measured_detections.json").write_text(json.dumps([d.__dict__ for d in dets], indent=1))
    if mp:
        _plot({f"rnti {rnti}": mp[len(mp) // 2]}, Path(args.trace).name, OUT / "measured_rd_map.png")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", help="measured srs_iq.trace (nvidia/aerial-isac-srs-iq)")
    ap.add_argument("--network", help="network.json beside the trace")
    ap.add_argument("--targets", help="targets.json ground truth")
    ap.add_argument("--ue-index", type=int, default=0)
    ap.add_argument("--rnti", type=int)
    ap.add_argument("--slots", type=int, default=1280)
    ap.add_argument("--cpi-slots", type=int, default=128)
    ap.add_argument("--band-hz", type=float, default=0.78)
    ap.add_argument("--null-rank", type=int, default=1)
    ap.add_argument("--range-offset-m", type=float, default=4.0,
                    help="hardware delay offset of the measured range (dataset card: 4.0 m for run 001)")
    ap.add_argument("--trace-out", help="keep the synthetic trace at this path")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--drift-hz", type=float, default=0.1,
                    help="synthetic: phase random walk of each receive chain (Hz per sqrt(s))")
    args = ap.parse_args()
    summary = measured(args) if args.trace else synthetic(args)
    OUT.mkdir(parents=True, exist_ok=True)
    name = "measured_summary.json" if args.trace else "synthetic_summary.json"
    (OUT / name).write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k != "settings"}, indent=1, default=float))


if __name__ == "__main__":
    main()
