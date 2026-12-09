"""Multi-UE uplink SRS sensing, head to head with the NVIDIA Aerial ISAC SDK 1.1.

A synthetic capture with the geometry and file layout of the ``aerial-isac-srs-iq`` dataset's
Scene B (four phones, one gNB with a 2x2 panel, a walking pedestrian and a car) is written
twice: ``clean`` without radio impairments, and ``impaired`` with per-UE carrier offset,
oscillator phase drift, timing-advance jitter and a phase drift per gNB receive chain.

On each capture the two detectors and the two multistatic trackers are crossed:

  detector   droneisac.srs_sensing (this repository)   |  aerial-isac detect-measured (SDK)
  tracker    droneisac.srs_multistatic (joint assoc.)  |  aerial-isac track (SDK EKF)

Detections are exchanged through the SDK's own observations format, and every combination is
scored with the SDK's ``evaluation.score_tracks`` (3 m horizontal gate, false tracks per frame,
GOSPA). The SDK settings are those NVIDIA publishes for Scene B (``examples/ota``:
``detection.json``; ``people.json`` and ``car-ekf.json`` with the surveillance region moved to
this capture's frame).

    pip install -e /path/to/aerial-isac-sdk[measured]      # optional, for the SDK columns
    python scripts/scene_b_benchmark.py [--duration 6] [--work out/scene_b]

Without the SDK, only this repository's chain runs (scored with droneisac.metrics, same
definitions). Writes results/scene_b/summary.json and scene_b_benchmark.png.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from droneisac import e3trace as E  # noqa: E402
from droneisac.metrics import score_tracks as our_score  # noqa: E402
from droneisac.srs_multistatic import (MultiUeConfig, MultiUeSrsSensor, SyntheticCapture,  # noqa: E402
                                       export_observations, import_observations, scene_b_targets)
from droneisac.srs_sensing import SrsDetectionConfig  # noqa: E402
from droneisac.tracker import Tracker  # noqa: E402

# NVIDIA's published Scene B settings (aerial-isac-sdk examples/ota, Apache-2.0); only the
# surveillance and maintenance regions are moved to this capture's frame.
SDK_DETECTION = {"preprocessing": {"clutter_band_hz": 0.78, "static_spatial_null_rank": 1},
                 "cfar": {"guard_extent": [0.77, 0.0], "training_extent": [3.1, 48.9],
                          "grouping_extent": [0.77, 6.1], "pfa": 1e-10}}
REGION = {"surveillance_region_xy_m": [[-25, 25], [25, 25], [25, 60], [-25, 60]],
          "surveillance_region_z_m": [0.0, 3.0],
          "maintenance_region_xy_m": [[-30, 20], [30, 20], [30, 65], [-30, 65]]}
SDK_TRACKERS = {
    "people": dict(REGION, max_range_rate_mps=10.0, max_speed_mps=6.0, birth_min_links=4, stitch_max_gap_s=5.0,
                   stitch_max_distance_m=8.0, stitch_max_speed_change_mps=1.5, estimator="ekf"),
    "car-ekf": dict(REGION, height_m=0.75, max_range_rate_mps=16.0, max_speed_mps=15.0, range_std_floor_m=2.0,
                    birth_grid_m=0.5, birth_min_links=4, birth_velocity_std_mps=5.0, birth_exclusion_m=6.0,
                    confirm_hits=12, max_position_std_m=5.0, merge_distance_m=5.0, stitch_max_gap_s=8.0,
                    stitch_max_distance_m=20.0, stitch_max_speed_change_mps=3.0, target_half_length_m=2.2,
                    target_half_width_m=0.6, estimator="ekf", near_node_m=5.0),
}
REPORT_SCORE = {"people": 8, "car-ekf": 10}


def sdk_available() -> bool:
    return shutil.which("aerial-isac") is not None and E.sdk_available()


def our_detect(cap: Path, cfg: MultiUeConfig):
    sen = MultiUeSrsSensor(cap / "network.json", cfg)
    t0 = time.perf_counter()
    per = sen.detect(cap / "srs_iq.trace")
    dt = time.perf_counter() - t0
    tr = E.E3Trace(cap / "srs_iq.trace")
    rnti = {u["imsi"]: u["rntis"][0] for u in tr.ues()}
    export_observations(per, cap / "ours" / "observations.json", cfg=cfg.detection, rnti_of=rnti,
                        t0_epoch_s=tr.record(0).time_s)
    tr.close()
    return sen, per, dt


def our_track(sen: MultiUeSrsSensor, per: list):
    times = per[0].cpi_times
    trk = Tracker(float(np.median(np.diff(times))), accel_std=2.0, accel_std_z=0.3, confirm_links=3,
                  birth_min_links=3)
    est = []
    for tc in times:
        frame = [(ld.link, [d for d in ld.dets if abs(d.t_s - tc) < 1e-6]) for ld in per]
        conf = trk.step(sen.fuse_frame(frame), tc)
        est.append(np.array([c.pos.copy() for c in conf]).reshape(-1, 3))
    return times, est


def score(cap: Path, times, est) -> dict:
    if E.sdk_available():
        from aerial_isac.pipeline.evaluation import score_tracks
        from aerial_isac.pipeline.scenario_config import WorldConfig
        w = WorldConfig.from_json_file(cap / "world.json")
        r = score_tracks(times, est, [t.trajectory for t in w.targets])
    else:
        tg = E.load_targets(cap / "world.json")
        r = our_score(est, [np.concatenate([f(t) for _, f in tg]) for t in times])
    return {k: r.get(k) for k in ("target_tracked", "false_per_frame", "horizontal_rmse_m", "gospa_m")}


def sdk_detect(cap: Path, work: Path) -> Path:
    cfg = work / "sdk_detection.json"
    cfg.write_text(json.dumps(SDK_DETECTION))
    subprocess.run(["aerial-isac", "detect-measured", "--capture", str(cap / "srs_iq.trace"), "-n",
                    str(cap / "network.json"), "-c", str(cfg), "--cpi-slots", "128", "--snapshot-interval-s", "0.32",
                    "--device", "cpu", "--no-plot", "-o", str(cap / "sdk")], check=True, capture_output=True)
    return cap / "sdk" / "observations.json"


def sdk_track(cap: Path, obs: Path, work: Path, name: str) -> dict:
    cfgp = work / f"sdk_{name}.json"
    cfgp.write_text(json.dumps(SDK_TRACKERS[name]))
    out = obs.parent / f"track_{name}"
    r = subprocess.run(["aerial-isac", "track", str(obs), "--network", str(cap / "network.json"), "--config", str(cfgp),
                        "--report-score", str(REPORT_SCORE[name]), "--world", str(cap / "world.json"),
                        "--out-dir", str(out)], check=True, capture_output=True, text=True)
    res = {}
    for line in r.stdout.splitlines():
        k, _, v = line.strip().partition(":")
        if k in ("target_tracked", "false_per_frame", "horizontal_rmse_m", "gospa_m"):
            res[k] = None if v.strip() == "None" else float(v)
    return res


def sdk_score_detections(cap: Path, obs: Path) -> dict:
    r = subprocess.run(["aerial-isac", "score", "--observations", str(obs), "--world", str(cap / "world.json"),
                        "--network", str(cap / "network.json")], check=True, capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.strip().startswith("all"):
            pd = float(line.split("Pd")[1].split()[0])
            fa = float(line.split("FA/snapshot")[1].split(";")[0])
            return {"pd": pd, "fa_per_snapshot": fa}
    return {}


def plot(summary: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in summary["rows"]]
    caps = list(dict.fromkeys(r["capture"] for r in rows))
    combos = list(dict.fromkeys(r["combo"] for r in rows))
    cols = {"droneisac det + droneisac fusion": "#1a7f37", "SDK det + droneisac fusion": "#54aeff",
            "droneisac det + SDK track": "#bf8700", "SDK det + SDK track": "#cf222e"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    w = 0.8 / len(combos)
    for k, (key, lab) in enumerate([("target_tracked", "Targets tracked (3 m gate)"),
                                    ("false_per_frame", "False tracks per frame")]):
        for j, cb in enumerate(combos):
            vals = [next((r[key] or 0.0 for r in rows if r["capture"] == c and r["combo"] == cb), np.nan) for c in caps]
            ax[k].bar(np.arange(len(caps)) + (j - (len(combos) - 1) / 2) * w, vals, w, color=cols.get(cb, "#8c959f"),
                      label=cb)
        ax[k].set_xticks(range(len(caps)), [f"{c} capture" for c in caps])
        ax[k].set_title(lab, fontsize=10)
        ax[k].grid(axis="y", alpha=0.3)
    ax[0].set_ylim(0, 1.05)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=8.5, frameon=False)
    fig.suptitle("Synthetic Scene B: 4 UEs, 2x2 panel, pedestrian and car; scored with the SDK's score_tracks",
                 fontsize=10.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--work", default=str(ROOT / "out" / "scene_b"), help="where the captures (0.5 GB each) go")
    ap.add_argument("--out", default=str(ROOT / "results" / "scene_b"))
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    have_sdk = sdk_available()
    print(f"NVIDIA aerial-isac SDK: {'found' if have_sdk else 'not installed (this repository only)'}")
    caps = {"clean": SyntheticCapture(targets=scene_b_targets("ground"), duration_s=a.duration, cfo_hz=(0, 0, 0, 0),
                                      phase_drift_hz=0.0, ta_jitter_ns=0.0, rx_chain_drift_hz=0.0),
            "impaired": SyntheticCapture(targets=scene_b_targets("ground"), duration_s=a.duration)}
    cfg = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=128))
    rows, dets = [], []
    for name, sc in caps.items():
        cap = work / name
        print(f"[{name}] writing capture ...")
        sc.write(cap)
        sen, per, dt = our_detect(cap, cfg)
        print(f"[{name}] droneisac detection: {dt:.1f} s on CPU")
        times, est = our_track(sen, per)
        rows.append(dict(capture=name, combo="droneisac det + droneisac fusion", **score(cap, times, est)))
        if have_sdk:
            sdk_obs = sdk_detect(cap, work)
            dets.append(dict(capture=name, detector="SDK", **sdk_score_detections(cap, sdk_obs)))
            dets.append(dict(capture=name, detector="droneisac", **sdk_score_detections(cap, cap / "ours" / "observations.json")))
            per_sdk = import_observations(sdk_obs, cap / "network.json")
            t2, e2 = our_track(sen, per_sdk)
            rows.append(dict(capture=name, combo="SDK det + droneisac fusion", **score(cap, t2, e2)))
            for det_name, obs in (("droneisac", cap / "ours" / "observations.json"), ("SDK", sdk_obs)):
                best = None
                for tname in SDK_TRACKERS:
                    r = sdk_track(cap, obs, work, tname)
                    r["sdk_tracker_config"] = tname
                    if best is None or (r.get("target_tracked") or 0) - (r.get("false_per_frame") or 0) > \
                            (best.get("target_tracked") or 0) - (best.get("false_per_frame") or 0):
                        best = r
                rows.append(dict(capture=name, combo=f"{det_name} det + SDK track", **best))
    print(f"\n{'capture':10s}{'combination':38s}{'tracked':>9s}{'false/fr':>10s}{'hRMSE m':>9s}{'GOSPA m':>9s}")
    for r in rows:
        f = lambda v: float("nan") if v is None else v  # noqa: E731
        print(f"{r['capture']:10s}{r['combo']:38s}{f(r['target_tracked']):9.3f}{f(r['false_per_frame']):10.3f}"
              f"{f(r['horizontal_rmse_m']):9.2f}{f(r['gospa_m']):9.2f}")
    for d in dets:
        print(f"detections  {d['capture']:9s}{d['detector']:11s} Pd {d.get('pd', float('nan')):.3f}  "
              f"FA/snapshot {d.get('fa_per_snapshot', float('nan')):.2f}  (SDK 'score', 1.5-cell gate)")
    summary = {"duration_s": a.duration, "sdk": have_sdk, "rows": rows, "detections": dets}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    plot(summary, out / "scene_b_benchmark.png")
    print(f"wrote {out / 'summary.json'} and scene_b_benchmark.png")


if __name__ == "__main__":
    main()
