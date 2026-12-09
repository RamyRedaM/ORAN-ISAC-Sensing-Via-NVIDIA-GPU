"""Camera fusion study: radio only vs camera labels vs camera fused, on synthetic Scene B with a synthetic camera.

A synthetic capture (pedestrian and car, all radio impairments) is replayed once through the dApp core
and each CPI's fused radio measurements are kept. A pinhole camera on a 6 m pole writes labels in the
dataset's file layout, the ground homography is fitted from those labels and the trajectories (as it
would be on a dataset run without published camera matrices), and the tracker is rerun with each mode:

* scenarios: ``nominal``; ``radio_dropout`` (the pedestrian's radio measurements removed for 2.5 s, longer than the tracker coasts);
  ``occlusion`` (the pedestrian hidden from the camera for 2 s);
* modes: ``off`` (v0.8.0), ``label``, ``fused``.

Scores: SDK-aligned ``score_tracks`` (3 m gate), track ids per target (1 = no break), identity purity of
the camera match (1 = no swap), and radio-camera agreement. On the measured dataset the same script runs
with ``--run DIR`` (needs the dataset); there, fused tracks are scored on camera-withheld segments only.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from droneisac import e3trace as E  # noqa: E402
from droneisac.camera import CameraLabels, GroundHomography, PinholeCamera, SyntheticCameraRun, pairs_from_run  # noqa: E402
from droneisac.camera_fusion import CameraFusion, identity_purity  # noqa: E402
from droneisac.dapp_core import SrsDappCore, replay_trace  # noqa: E402
from droneisac.metrics import score_tracks  # noqa: E402
from droneisac.srs_multistatic import SyntheticCapture  # noqa: E402
from droneisac.tracker import Tracker  # noqa: E402

NAMES = {"pedestrian": "person_1", "car": "car_2"}


def radio_measurements(cap: Path):
    core = SrsDappCore(cap / "network.json", ue_map=cap / "ue_map.csv", device="cpu")
    log = []
    orig = core.sensor.fuse_frame

    def logged(frame):
        ms = orig(frame)
        log.append(ms)
        return ms
    core.sensor.fuse_frame = logged
    _, frames, _ = replay_trace(core, cap / "srs_iq.trace")
    return [(f["time_s"], ms) for f, ms in zip(frames, log)], core.tracker.dt


def run_mode(meas, hop, truth, fusion, drop=None):
    """Same steps as ``SrsDappCore._track``: tracker step on the radio measurements, then the camera."""
    tr = Tracker(hop, accel_std=2.0, accel_std_z=0.3, confirm_links=3, birth_min_links=3)
    est, ids, hist = [], {n: set() for n, _ in truth}, []
    for t, ms in meas:
        if drop is not None:
            name, a, b = drop
            p = dict(truth)[name](t)[0]
            if a <= t <= b:
                ms = [m for m in ms if np.linalg.norm((np.asarray(m["pos"]) - p)[:2]) > 4.0]
        conf = tr.step(ms, t)
        if fusion is not None:
            for x in tr.tracks:
                x.camera = None
            fusion.apply(tr, t)
        est.append(np.array([c.pos for c in conf]).reshape(-1, 3))
        for n, g in truth:
            p = g(t)[0]
            near = [c for c in conf if np.linalg.norm((c.pos - p)[:2]) < 3.0]
            if near:
                ids[n].add(min(near, key=lambda c: np.linalg.norm(c.pos - p)).tid)
        hist += [(c.tid, c.camera["track_id"]) for c in conf if c.camera is not None]
    r = score_tracks(est, [np.concatenate([g(t) for _, g in truth]) for t, _ in meas])
    return {"tracked": round(r["target_tracked"], 3), "false_per_frame": round(r["false_per_frame"], 3),
            "gospa_m": round(r["gospa_m"], 3), "horizontal_rmse_m": round(r.get("horizontal_rmse_m", float("nan")), 3),
            "track_ids_per_target": {n: len(v) for n, v in ids.items()},
            "identity_purity": round(identity_purity(hist), 3) if hist else None,
            "agreement": fusion.agreement() if fusion is not None else None,
            "camera_updates": fusion.n_camera_updates if fusion is not None else 0}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "camera_fusion"))
    a = ap.parse_args(argv)
    cap = Path(tempfile.mkdtemp())
    SyntheticCapture(duration_s=a.duration, seed=a.seed).write(cap)
    truth_raw = E.load_targets(cap / "world.json")
    truth = [(NAMES.get(n, n), g) for n, g in truth_raw]
    meas, hop = radio_measurements(cap)
    cam = PinholeCamera(position=(0.0, 10.0, 6.0), yaw_deg=90.0, pitch_deg=-11.0)
    res = {"camera": {"position_m": list(cam.position), "yaw_deg": cam.yaw_deg, "pitch_deg": cam.pitch_deg,
                      "fps": 10, "pixel_noise_px": 2.0}, "scenarios": {}}
    scen = {"nominal": ({}, None), "radio_dropout": ({}, ("person_1", 2.0, 4.5)), "occlusion": ({1: (2.0, 4.0)}, None)}
    for sname, (occ, drop) in scen.items():
        run = SyntheticCameraRun(camera=cam, occlusions=occ, seed=a.seed)
        run.write(cap, truth, 0.0, a.duration, 0.0)
        labels = CameraLabels.from_run(cap)
        px, gr = pairs_from_run(labels, truth)
        H = GroundHomography.fit(px, gr)
        rows = {"homography": {"pairs": int(len(px)), "inliers": H.n_inliers, "fit_rmse_m": round(H.fit_rmse_m, 3)}}
        for mode in ("off", "label", "fused"):
            fusion = None if mode == "off" else CameraFusion(labels, H, mode=mode)
            rows[mode] = run_mode(meas, hop, truth, fusion, drop)
        res["scenarios"][sname] = rows
        print(sname, json.dumps({k: (v if k == "homography" else {kk: v[kk] for kk in ("tracked", "false_per_frame", "gospa_m", "track_ids_per_target", "identity_purity")}) for k, v in rows.items()}), flush=True)
    shutil.rmtree(cap, ignore_errors=True)
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "camera_fusion_study.json").write_text(json.dumps(res, indent=1, default=lambda x: x if not isinstance(x, np.generic) else x.item()) + "\n")


if __name__ == "__main__":
    main()
