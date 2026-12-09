"""Tier 3 feature 10: classify uplink tracks as drone, pedestrian, car, robot or bird.

Synthetic Scene B captures, each with two targets of random classes moving with their micro-motion
(limbs, car body and wheels, robot wheels, rotor blades, wings), all radio impairments on, are replayed
through the dApp core. Track segments (3 CPIs, about 1 s) are labelled by the nearest true target within
3 m and classified with :class:`droneisac.classify_tracks.TrackClassifier`.

Evaluation is grouped by capture (no capture in both training and test). Reported: confusion matrix,
macro-F1 over pedestrian, car and robot, false drone calls on non-drone segments, drone recall at the same
threshold, and the calibration error. The final model is trained on every capture.

With ``--runs DIR [DIR ...]`` the measured dataset's labelled runs are added (pedestrian, car, robot,
matched through ``targets.json``) and a shortcut test is run: a classifier trained only to tell simulated
from measured non-drone segments. If it succeeds easily, the features carry the simulation and are revised.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from droneisac import e3trace as E  # noqa: E402
from droneisac.classify_tracks import (CLASSES, FEATURES, TrackClassifier, class_of, expected_calibration_error,  # noqa: E402
                                       segments, track_rows, vector)
from droneisac.dapp_core import SrsDappCore, replay_trace  # noqa: E402
from droneisac.micro_motion import MicroMotion  # noqa: E402
from droneisac.srs_multistatic import MultiUeConfig, SimTarget, SyntheticCapture  # noqa: E402
from droneisac.srs_sensing import SrsDetectionConfig  # noqa: E402

SPEC = {   # class: (micro model, speed range m/s, height range m, echo dB range)
    "pedestrian": ("human", (0.8, 1.8), (1.0, 1.0), (-8, -4)),
    "car": ("car", (3.0, 8.0), (0.8, 0.8), (3, 8)),
    "robot": ("robot", (0.4, 1.5), (0.3, 0.3), (-12, -8)),
    "drone": ("multirotor", (0.0, 6.0), (4.0, 10.0), (-14, -9)),
    "bird": ("bird", (4.0, 10.0), (6.0, 15.0), (-18, -13)),
}


def random_target(rng, cls, k):
    model, sp, hz, db = SPEC[cls]
    z = rng.uniform(*hz)
    p0 = np.r_[rng.uniform(-13, 13), rng.uniform(32, 52), z]
    ang = rng.uniform(0, 2 * np.pi)
    p1 = p0 + np.r_[12 * np.cos(ang), 12 * np.sin(ang), 0.0]
    p1[:2] = np.clip(p1[:2], [-16, 28], [16, 56])
    speed = float(rng.uniform(*sp))
    if cls == "drone" and rng.random() < 0.25:
        speed = 0.0                                        # hovering
    micro = MicroMotion(model, speed_mps=max(speed, 0.5), phase=float(rng.uniform(0, 6.28)),
                        rotor_rps=float(rng.uniform(80, 150)), flap_hz=float(rng.uniform(4, 9)))
    return SimTarget(f"{cls}_{k}", (tuple(p0), tuple(p1)), speed, float(rng.uniform(*db)), model="point", micro=micro, label=cls)


def capture_segments(targets, seed, duration, height_mode="prior"):
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        SyntheticCapture(targets=targets, duration_s=duration, seed=seed).write(d)
        cfg = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=128), height_mode=height_mode)
        core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu", cfg=cfg)
        maps, frames, _ = replay_trace(core, d / "srs_iq.trace")
        truth = json.loads((d / "world.json").read_text())["targets"]
        tfun = dict(E.load_targets(d / "world.json"))
        links = {lk.imsi: lk for lk in core.links_by_id.values()}
        cpi_s = core.cpi / core.slot_rate_hz
    rows = track_rows(frames, maps, links, cpi_s)
    out = []
    for seg in segments(rows):
        tm = 0.5 * (seg["t0"] + seg["t1"])
        best, dmin = None, np.inf
        for tg in truth:
            p = tfun[tg["name"]](tm)[0]
            d = np.linalg.norm((p - seg["pos"])[:2])
            if d < dmin:
                best, dmin = tg, d
        if best is not None and dmin <= 3.0:
            out.append({"features": seg["features"], "label": class_of(best.get("class") or best["name"])})
    return out


def evaluate(data, groups, folds=5, seed=0):
    X = np.array([vector(d["features"]) for d in data])
    y = np.array([d["label"] for d in data])
    g = np.array(groups)
    ug = np.unique(g)
    rng = np.random.default_rng(seed)
    rng.shuffle(ug)
    pred = np.empty(len(y), object)
    prob = np.zeros((len(y), len(CLASSES)))
    folds = min(folds, len(ug))
    for f in range(folds):
        test_g = ug[f::folds]
        te = np.isin(g, test_g)
        if not te.any() or te.all():
            continue
        clf = TrackClassifier(seed=seed).fit(X[~te], y[~te])
        p = clf.predict_proba(X[te])
        full = np.zeros((te.sum(), len(CLASSES)))
        for j, c in enumerate(clf.classes_):
            full[:, CLASSES.index(c)] = p[:, j]
        prob[te] = full
        k = full.argmax(1)
        conf = full[np.arange(len(k)), k]
        pred[te] = [CLASSES[i] if c >= clf.min_confidence else "unknown" for i, c in zip(k, conf)]
    return X, y, pred, prob


def metrics(y, pred, prob):
    from sklearn.metrics import f1_score
    labels = list(CLASSES) + ["unknown"]
    cm = {t: {p: int(np.sum((y == t) & (pred == p))) for p in labels} for t in CLASSES}
    ground = np.isin(y, ["pedestrian", "car", "robot"])
    macro = f1_score(y[ground], pred[ground], labels=["pedestrian", "car", "robot"], average="macro", zero_division=0)
    non_drone = y != "drone"
    false_drone = float(np.mean(pred[non_drone] == "drone")) if non_drone.any() else 0.0
    drone_recall = float(np.mean(pred[y == "drone"] == "drone")) if (y == "drone").any() else 0.0
    correct = np.array([CLASSES[i] == t for i, t in zip(prob.argmax(1), y)])
    return {"segments": int(len(y)), "per_class": {c: int(np.sum(y == c)) for c in CLASSES},
            "accuracy": round(float(np.mean(pred == y)), 3), "unknown_share": round(float(np.mean(pred == "unknown")), 3),
            "ground_macro_f1": round(float(macro), 3), "false_drone_rate": round(false_drone, 3),
            "drone_recall": round(drone_recall, 3), "ece": round(expected_calibration_error(prob, correct), 3),
            "confusion": cm}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--captures", type=int, default=30)
    ap.add_argument("--duration", type=float, default=4.8)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--runs", nargs="*", default=[], help="measured dataset run directories (labelled)")
    ap.add_argument("--height-mode", default="elevation", choices=["prior", "elevation"],
                    help="multi-UE fusion height: the 1 m prior (v0.8.0) or solved from the array (feature 11)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "target_classes"))
    ap.add_argument("--cache", default=None, help="directory keeping each capture's segments, so a stopped run resumes")
    a = ap.parse_args(argv)
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    data, groups = [], []
    cls_cycle = [c for _ in range(a.captures) for c in CLASSES]
    rng.shuffle(cls_cycle)
    for i in range(a.captures):
        pair = [cls_cycle[2 * i % len(cls_cycle)], cls_cycle[(2 * i + 1) % len(cls_cycle)]]
        tg = [random_target(rng, c, k) for k, c in enumerate(pair)]
        cf = Path(a.cache) / f"{a.height_mode}_{a.seed}_{i:03d}.json" if a.cache else None
        if cf is not None and cf.exists():
            segs = json.loads(cf.read_text())
        else:
            segs = capture_segments(tg, seed=a.seed * 1000 + i, duration=a.duration, height_mode=a.height_mode)
            if cf is not None:
                cf.parent.mkdir(parents=True, exist_ok=True)
                cf.write_text(json.dumps(segs))
        data += segs
        groups += [i] * len(segs)
        print(f"capture {i + 1}/{a.captures}: {pair}, {len(segs)} segments", flush=True)
    if a.runs:
        print("measured runs given: the measured-data path needs the dataset; not run here", flush=True)
    (o / "segments.json").write_text(json.dumps({"features": list(FEATURES), "data": data, "groups": groups}) + "\n")
    X, y, pred, prob = evaluate(data, groups)
    m = metrics(y, pred, prob)
    clf = TrackClassifier(seed=0).fit(X, y)
    clf.save(o / "track_classifier.pickle")
    imp = None
    try:
        base = clf.model.calibrated_classifiers_[0].estimator if hasattr(clf.model, "calibrated_classifiers_") else clf.model
        imp = {f: round(float(v), 3) for f, v in sorted(zip(FEATURES, base.feature_importances_), key=lambda x: -x[1])}
    except Exception:
        pass
    rep = {"source": "synthetic Scene B captures with micro-motion (no measured data in this run)", "height_mode": a.height_mode,
           "captures": a.captures, "duration_s": a.duration, "evaluation": "grouped by capture, 5 folds", **m,
           "feature_importance": imp}
    (o / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("confusion",)}, indent=1))


if __name__ == "__main__":
    main()
