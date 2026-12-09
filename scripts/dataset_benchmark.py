"""Run this system on the measured runs of the NVIDIA ``aerial-isac-srs-iq`` dataset.

Scene B (runs 002 to 006) has four phones (Pixel 8) transmitting SRS to one O-RU with a 2x2
panel, at n48 (3.625 GHz, 100 MHz), with camera-derived ground truth. For each labelled run this
script

  1. detects on every UE link (droneisac.srs_sensing, chunked, so a 15 GB trace fits in memory),
  2. associates the four links jointly and tracks (droneisac.srs_multistatic),
  3. scores against the run's ``targets.json`` with the SDK definitions (3 m horizontal gate,
     false tracks per frame, horizontal RMSE), using the SDK's own ``score_tracks`` if installed,
  4. writes the detections as an SDK observations file, so ``aerial-isac track`` can be run on
     them too,

and prints the result next to the numbers NVIDIA publishes for its own chain on the same runs
(aerial-isac-sdk ``examples/ota/README.md``, release 1.1.0).

The dataset is 130 GB; fetch only the runs you need, for example::

    pip install huggingface_hub
    python scripts/dataset_benchmark.py --download --root ~/aerial-isac-srs-iq --runs 004
    python scripts/dataset_benchmark.py --root ~/aerial-isac-srs-iq             # every labelled Scene B run

Results go to results/dataset/<run>/ (summary.json, observations.json).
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

from droneisac import e3trace as E  # noqa: E402
from droneisac.metrics import score_tracks as our_score  # noqa: E402
from droneisac.srs_multistatic import MultiUeConfig, MultiUeSrsSensor, export_observations  # noqa: E402
from droneisac.srs_sensing import SrsDetectionConfig  # noqa: E402
from droneisac.tracker import Tracker  # noqa: E402

REPO_ID = "nvidia/aerial-isac-srs-iq"
SCENE_B_LABELLED = ("002", "003", "004", "005", "006")
CONTENT = {"002": "one pedestrian walking and running", "003": "two pedestrians walking",
           "004": "one pedestrian, zig-zag", "005": "one car back and forth", "006": "one car and one pedestrian"}
# NVIDIA's published results for its own chain (aerial-isac-sdk 1.1.0, examples/ota/README.md):
# target_tracked (window, EKF), false tracks per frame (window, EKF), horizontal RMSE m (window, EKF)
NVIDIA_PUBLISHED = {
    "002": ((0.976, 0.995), (0.003, 0.003), (0.85, 0.90)),
    "003": ((0.878, 0.722), (0.224, 0.300), (0.98, 1.15)),
    "004": ((1.000, 0.981), (0.008, 0.008), (0.87, 0.92)),
    "005": ((0.977, 0.759), (0.226, 0.176), (1.00, 1.10)),
    "006": ((0.995, 0.671), (0.722, 0.669), (1.24, 1.37)),
}
HEIGHT_M = {"005": 0.75, "006": 0.85}      # car runs: the SDK's car tracker uses 0.75 m


def run_dir(root: Path, run: str) -> Path:
    for cand in (root / "data" / f"aerial-isac-srs-iq-{run}", root / f"aerial-isac-srs-iq-{run}", root / run):
        if (cand / "srs_iq.trace").exists():
            return cand
    raise FileNotFoundError(f"run {run}: no srs_iq.trace under {root}")


def download(root: Path, runs):
    from huggingface_hub import snapshot_download
    pats = [f"data/aerial-isac-srs-iq-{r}/*" for r in runs]
    snapshot_download(REPO_ID, repo_type="dataset", local_dir=str(root), allow_patterns=pats)


def score(world: Path, times, est) -> dict:
    keys = ("target_tracked", "false_per_frame", "horizontal_rmse_m", "gospa_m")
    if E.sdk_available():
        from aerial_isac.pipeline.evaluation import score_tracks
        from aerial_isac.pipeline.scenario_config import WorldConfig
        w = WorldConfig.from_json_file(world)
        r = score_tracks(times, est, [t.trajectory for t in w.targets])
        return {k: r.get(k) for k in keys}
    tg = E.load_targets(world)
    truths = []
    for t in times:
        p = np.concatenate([f(t) for _, f in tg])
        truths.append(p[np.all(np.isfinite(p), axis=1)])
    r = our_score(est, truths)
    return {k: r.get(k) for k in keys}


def process(run: str, rd: Path, out: Path, max_slots: int | None) -> dict:
    cfg = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=128),
                        height_m=HEIGHT_M.get(run, 1.0))
    sen = MultiUeSrsSensor(rd / "network.json", cfg)
    t0 = time.perf_counter()
    per = sen.detect(rd / "srs_iq.trace", max_slots=max_slots)
    t_det = time.perf_counter() - t0
    tr = E.E3Trace(rd / "srs_iq.trace")
    rnti = {u["imsi"]: u["rntis"][0] for u in tr.ues() if u["imsi"]}
    export_observations(per, out / "observations.json", cfg=cfg.detection, rnti_of=rnti,
                        t0_epoch_s=tr.record(0).time_s)
    tr.close()
    times = per[0].cpi_times
    trk = Tracker(float(np.median(np.diff(times))), accel_std=2.0, accel_std_z=0.3, confirm_links=3,
                  birth_min_links=3)
    est = []
    for tc in times:
        frame = [(ld.link, [d for d in ld.dets if abs(d.t_s - tc) < 1e-6]) for ld in per]
        est.append(np.array([c.pos.copy() for c in trk.step(sen.fuse_frame(frame), tc)]).reshape(-1, 3))
    world = rd / "targets.json"
    res = {"run": run, "content": CONTENT.get(run, ""), "frames": len(times), "detect_s": round(t_det, 1),
           "links": [ld.imsi for ld in per], "detections_per_link_per_frame":
               [round(len(ld.dets) / max(len(ld.cpi_times), 1), 2) for ld in per]}
    if world.exists():
        res.update(score(world, times, est))
    if run in NVIDIA_PUBLISHED:
        tw, fw, rw = NVIDIA_PUBLISHED[run]
        res["nvidia_published"] = {"target_tracked_window": tw[0], "target_tracked_ekf": tw[1],
                                   "false_per_frame_window": fw[0], "false_per_frame_ekf": fw[1],
                                   "horizontal_rmse_window_m": rw[0], "horizontal_rmse_ekf_m": rw[1]}
    (out / "summary.json").write_text(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="dataset folder (holds data/aerial-isac-srs-iq-NNN)")
    ap.add_argument("--runs", nargs="*", default=list(SCENE_B_LABELLED))
    ap.add_argument("--download", action="store_true", help="fetch the runs from Hugging Face first")
    ap.add_argument("--max-slots", type=int, default=None, help="only the first N slots per UE (quick look)")
    ap.add_argument("--out", default=str(ROOT / "results" / "dataset"))
    a = ap.parse_args()
    root = Path(a.root).expanduser()
    if a.download:
        download(root, a.runs)
    rows = []
    for run in a.runs:
        rd = run_dir(root, run)
        out = Path(a.out) / run
        out.mkdir(parents=True, exist_ok=True)
        print(f"run {run}: {rd}")
        rows.append(process(run, rd, out, a.max_slots))
    f = lambda v: float("nan") if v is None else v  # noqa: E731
    print(f"\n{'run':5s}{'content':36s}{'tracked':>9s}{'false/fr':>10s}{'hRMSE m':>9s}   NVIDIA published (window / EKF)")
    for r in rows:
        nv = r.get("nvidia_published")
        nvs = (f"{nv['target_tracked_window']:.3f}/{nv['target_tracked_ekf']:.3f} tracked, "
               f"{nv['false_per_frame_window']:.3f}/{nv['false_per_frame_ekf']:.3f} false, "
               f"{nv['horizontal_rmse_window_m']:.2f}/{nv['horizontal_rmse_ekf_m']:.2f} m") if nv else ""
        print(f"{r['run']:5s}{r['content']:36s}{f(r.get('target_tracked')):9.3f}{f(r.get('false_per_frame')):10.3f}"
              f"{f(r.get('horizontal_rmse_m')):9.2f}   {nvs}")
    (Path(a.out) / "summary_all.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
