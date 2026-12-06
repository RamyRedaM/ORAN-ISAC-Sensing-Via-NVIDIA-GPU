"""Roadmap item A6: multistatic association and tracker benchmark on closely spaced drones.

Scenario (audit check C24): three carbon FPV drones 17 m apart, flying in formation at 60 m,
seen by one monostatic and two bistatic links. The link-level simulation runs once; the
recorded per-link detections are then fused with

  * greedy  : first-come grouping (v0.4.0 and earlier)
  * global  : joint association over all pairings, best disjoint set (v0.5.0)

and each measurement stream is tracked by

  * GNN     : built-in constant-velocity Kalman tracker
  * JPDA    : Stone Soup joint probabilistic data association
  * GM-PHD  : Stone Soup Gaussian-mixture PHD filter

Scores use the NVIDIA aerial-isac-sdk definitions (3 m horizontal gate) plus GOSPA.

    python scripts/tracker_benchmark.py [--duration 3.0]

Writes results/tracker_benchmark/summary.json and tracker_benchmark.png.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from droneisac.config import NRConfig, Node, Link  # noqa: E402
from droneisac.targets import library, Target, Trajectory  # noqa: E402
from droneisac.scenario import demo_clutter  # noqa: E402
from droneisac.pipeline import run  # noqa: E402
from droneisac.localize import fuse  # noqa: E402
from droneisac.metrics import score_tracks  # noqa: E402
from droneisac import stonesoup_trackers as S  # noqa: E402


def scenario():
    lib = library()
    tgs = [Target(lib["fpv_carbon"], Trajectory([(0, 280 + 15 * i, 250 + 8 * i, 60), (3, 250 + 15 * i, 220 + 8 * i, 60)]),
                  i + 1, 40 + i) for i in range(3)]
    A = Node("A", (0, 0, 25), 30)
    Bn = Node("B", (600, 0, 25), 150)
    Cn = Node("C", (300, 520, 25), 270)
    links = [Link(A, A), Link(A, Bn, timing_offset_ns=30, cfo_hz=5), Link(A, Cn, timing_offset_ns=-20, cfo_hz=-3)]
    return tgs, links


def record(duration):
    tgs, links = scenario()
    log = []
    run(NRConfig(), links, tgs, demo_clutter(), duration=duration, verbose=False, frame_log=log)
    return log, {lk.name: lk for lk in links}


def benchmark(log, lbn, trackers=None):
    if trackers is None:
        trackers = {"GNN": S.run_gnn}
        if S.stonesoup_available():
            trackers.update({"JPDA": S.run_jpda, "GM-PHD": S.run_gmphd})
    truths = [f["truth"] for f in log]
    rows = []
    for assoc in ("greedy", "global"):
        t0 = time.perf_counter()
        seq = [(f["t"], fuse(f["outs"], lbn, multistatic=True, association=assoc)) for f in log]
        t_fuse = (time.perf_counter() - t0) / len(log)
        ghost = np.mean([sum(np.min(np.linalg.norm(f["truth"] - z["pos"], axis=1)) > 5 for z in m if z["n_links"] > 1)
                         for f, (_, m) in zip(log, seq)])
        for name, fn in trackers.items():
            t0 = time.perf_counter()
            est = fn(seq)
            t_trk = (time.perf_counter() - t0) / len(log)
            sc = score_tracks(est, truths)
            rows.append({"association": assoc, "tracker": name,
                         "target_tracked": sc["target_tracked"], "false_per_frame": sc["false_per_frame"],
                         "gospa_m": sc["gospa_m"], "horizontal_rmse_m": sc["horizontal_rmse_m"],
                         "vertical_rmse_m": sc["vertical_rmse_m"],
                         "multi_link_ghosts_per_frame": float(ghost),
                         "fuse_ms_per_frame": 1e3 * t_fuse, "track_ms_per_frame": 1e3 * t_trk})
    return rows


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    trk = list(dict.fromkeys(r["tracker"] for r in rows))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    w = 0.38
    for k, (key, lab) in enumerate([("target_tracked", "Targets tracked (3 m gate)"),
                                    ("false_per_frame", "False tracks per frame"),
                                    ("gospa_m", "GOSPA (m)")]):
        for j, (assoc, col) in enumerate([("greedy", "#d1242f"), ("global", "#1a7f37")]):
            vals = [next(r[key] for r in rows if r["tracker"] == t and r["association"] == assoc) for t in trk]
            ax[k].bar(np.arange(len(trk)) + (j - 0.5) * w, vals, w, color=col,
                      label="greedy association (v0.4)" if assoc == "greedy" else "global association (v0.5)")
        ax[k].set_xticks(range(len(trk)), trk)
        ax[k].set_title(lab, fontsize=10)
        ax[k].grid(axis="y", alpha=0.3)
    ax[0].set_ylim(0, 1.05)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.suptitle("Three drones 17 m apart, one monostatic + two bistatic links", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duration", type=float, default=3.0)
    ap.add_argument("--out", default=str(ROOT / "results" / "tracker_benchmark"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"simulating {a.duration:.1f} s of the C24 scenario ...")
    log, lbn = record(a.duration)
    rows = benchmark(log, lbn)
    print(f"{'association':12s}{'tracker':8s}{'tracked':>9s}{'false/fr':>10s}{'GOSPA m':>9s}{'hRMSE m':>9s}{'ghosts/fr':>11s}")
    for r in rows:
        print(f"{r['association']:12s}{r['tracker']:8s}{r['target_tracked']:9.2f}{r['false_per_frame']:10.2f}"
              f"{r['gospa_m']:9.2f}{(r['horizontal_rmse_m'] or float('nan')):9.2f}{r['multi_link_ghosts_per_frame']:11.2f}")
    (out / "summary.json").write_text(json.dumps({"frames": len(log), "rows": rows}, indent=2))
    plot(rows, out / "tracker_benchmark.png")
    print(f"wrote {out / 'summary.json'} and tracker_benchmark.png")


if __name__ == "__main__":
    main()
