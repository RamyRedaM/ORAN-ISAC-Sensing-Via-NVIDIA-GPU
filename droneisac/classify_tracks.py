"""Track classifier for the uplink chain: drone, pedestrian, car, robot, bird, or unknown.

The downlink classifier (``classify.py``) reads micro-Doppler bursts at a 28 kHz symbol rate. The uplink
sees each target once per SRS slot (400 Hz), so fast rotor lines fold, while limb motion, an extended car
body and wing beats still spread the target's Doppler. Features per track segment (a few CPIs):

* kinematics: speed and its spread, turn rate, acceleration, height;
* per UE map, read at the track's own bistatic range: peak SNR, an RCS proxy (peak minus the bistatic
  spreading loss), Doppler spread, energy away from the body line, and the number of Doppler lines;
* the number of UE links that see the target.

A random forest with probability calibration answers ``unknown`` below a confidence threshold. Training
data: synthetic captures with micro-motion (``droneisac.micro_motion``) and, where available, the measured
dataset's labelled runs (pedestrian, car, robot; no drones).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CLASSES = ("drone", "pedestrian", "car", "robot", "bird")
FEATURES = ("speed", "speed_std", "turn_rate", "accel", "height", "snr_db", "rcs_db", "doppler_spread",
            "off_body_ratio_db", "n_lines", "n_links")
NOTCH_MPS = 0.6


def class_of(label: str | None) -> str | None:
    """Map a target or trajectory name to a class: ``multirotor``/``fixed_wing``/``drone`` -> drone,
    ``person``/``human``/``pedestrian`` -> pedestrian, ``car``/``vehicle`` -> car, ``robot``, ``bird``."""
    if not label:
        return None
    s = label.lower()
    for key, cls in (("multirotor", "drone"), ("fixed_wing", "drone"), ("drone", "drone"), ("uav", "drone"),
                     ("person", "pedestrian"), ("human", "pedestrian"), ("pedestrian", "pedestrian"),
                     ("car", "car"), ("vehicle", "car"), ("robot", "robot"), ("bird", "bird")):
        if key in s:
            return cls
    return None


def column_features(P: np.ndarray, rate: np.ndarray, j: int) -> dict:
    """Doppler column of map ``P [n_doppler, n_range]`` at range bin ``j`` (best of j-1..j+1)."""
    n = P.shape[1]
    keep = np.abs(rate) >= NOTCH_MPS
    floor = float(np.median(P[keep])) + 1e-30
    js = [k for k in (j - 1, j, j + 1) if 0 <= k < n]
    col = max((P[keep, k] for k in js), key=lambda c: c.max())
    r = rate[keep]
    pk = int(np.argmax(col))
    peak = float(col[pk])
    w = np.maximum(col - floor, 0.0)
    spread = float(np.sqrt(np.sum(w * (r - r[pk]) ** 2) / max(w.sum(), 1e-30)))
    off = w[np.abs(r - r[pk]) > 1.5].sum()
    on = w[np.abs(r - r[pk]) <= 1.5].sum()
    above = col > 4.0 * floor
    lines = int(np.sum(above[1:] & ~above[:-1]) + int(above[0]))
    return {"snr_db": 10 * np.log10(peak / floor), "doppler_spread": spread,
            "off_body_ratio_db": 10 * np.log10((off + 1e-30) / (on + 1e-30)), "n_lines": lines, "peak": peak}


def track_rows(frames: list, maps: list, links: dict, cpi_s: float) -> list[dict]:
    """Per (track, CPI) feature rows. ``maps``: ``[(meta, P)]`` as ``SrsDappCore.take_results`` gives
    them (meta decoded); ``links``: IMSI -> link geometry with ``tx_pos``, ``rx_pos``."""
    by_t: dict = {}
    for meta, P in maps:
        tc = round(float(meta["time_s"]) + 0.5 * cpi_s, 4)
        by_t.setdefault(tc, []).append((meta, np.asarray(P)))
    keys = np.array(sorted(by_t))
    rows = []
    for f in frames:
        if keys.size == 0:
            break
        tc = keys[np.argmin(np.abs(keys - f["time_s"]))]
        if abs(tc - f["time_s"]) > 0.5 * cpi_s:
            continue
        for tr in f["tracks"]:
            p = np.asarray(tr["position_m"])
            cols = []
            for meta, P in by_t[tc]:
                lk = links.get(meta.get("imsi"))
                if lk is None:
                    continue
                path = np.linalg.norm(p - lk.tx_pos) + np.linalg.norm(p - lk.rx_pos)
                p0, dp = meta["range_m"]
                j = int(round((path - p0) / dp))
                if not 0 <= j < P.shape[1]:
                    continue
                rate = meta["velocity_mps"][0] + meta["velocity_mps"][1] * np.arange(P.shape[0])
                c = column_features(P, rate, j)
                c["rcs_db"] = 10 * np.log10(c["peak"]) + 20 * np.log10(np.linalg.norm(p - lk.tx_pos) * np.linalg.norm(p - lk.rx_pos))
                cols.append(c)
            if not cols:
                continue
            seen = [c for c in cols if c["snr_db"] > 6.0]
            use = seen or cols
            rows.append({"t": f["time_s"], "track": tr["id"], "pos": p, "vel": np.asarray(tr["velocity_mps"]),
                         **{k: float(np.median([c[k] for c in use])) for k in ("snr_db", "rcs_db", "doppler_spread", "off_body_ratio_db", "n_lines")},
                         "n_links": len(seen)})
    return rows


def segments(rows: list, length: int = 3) -> list[dict]:
    """Group a track's consecutive rows into segments of ``length`` CPIs; one feature vector each."""
    by = {}
    for r in rows:
        by.setdefault(r["track"], []).append(r)
    out = []
    for tid, rs in by.items():
        rs.sort(key=lambda r: r["t"])
        for i in range(0, len(rs) - length + 1, length):
            seg = rs[i:i + length]
            v = np.array([r["vel"] for r in seg])
            sp = np.linalg.norm(v[:, :2], axis=1)
            hd = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
            dt = max(seg[-1]["t"] - seg[0]["t"], 1e-6)
            feat = {"speed": float(sp.mean()), "speed_std": float(sp.std()),
                    "turn_rate": float(abs(hd[-1] - hd[0]) / dt) if sp.min() > 0.3 else 0.0,
                    "accel": float(np.linalg.norm(v[-1] - v[0]) / dt),
                    "height": float(np.mean([r["pos"][2] for r in seg]))}
            for k in ("snr_db", "rcs_db", "doppler_spread", "off_body_ratio_db", "n_lines", "n_links"):
                feat[k] = float(np.mean([r[k] for r in seg]))
            out.append({"track": tid, "t0": seg[0]["t"], "t1": seg[-1]["t"],
                        "pos": np.mean([r["pos"] for r in seg], 0), "features": feat})
    return out


def vector(feat: dict) -> np.ndarray:
    return np.array([feat[k] for k in FEATURES], float)


@dataclass
class TrackClassifier:
    """Random forest with isotonic calibration; ``unknown`` below ``min_confidence``."""

    min_confidence: float = 0.5
    seed: int = 0
    model: object = None
    classes_: tuple = field(default_factory=tuple)

    def fit(self, X, y):
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.ensemble import RandomForestClassifier
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=self.seed)
        counts = np.unique(y, return_counts=True)[1]
        cv = int(min(3, counts.min())) if counts.size else 0
        self.model = CalibratedClassifierCV(rf, method="isotonic" if len(y) > 200 else "sigmoid", cv=cv) if cv >= 2 else rf
        self.model.fit(np.asarray(X), np.asarray(y))
        self.classes_ = tuple(self.model.classes_)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(np.atleast_2d(X))

    def predict(self, X) -> tuple[list, np.ndarray]:
        p = self.predict_proba(X)
        k = p.argmax(1)
        conf = p[np.arange(len(k)), k]
        return [self.classes_[i] if c >= self.min_confidence else "unknown" for i, c in zip(k, conf)], conf

    def save(self, path):
        Path(path).write_bytes(pickle.dumps({"model": self.model, "classes": self.classes_,
                                             "min_confidence": self.min_confidence, "features": FEATURES}))

    @classmethod
    def load(cls, path) -> "TrackClassifier":
        d = pickle.loads(Path(path).read_bytes())
        if tuple(d["features"]) != FEATURES:
            raise ValueError("classifier was trained on a different feature list")
        return cls(min_confidence=d["min_confidence"], model=d["model"], classes_=tuple(d["classes"]))


def expected_calibration_error(prob: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    """Top-label calibration error: |accuracy - confidence| averaged over confidence bins, weighted by count."""
    conf = prob.max(1)
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)
