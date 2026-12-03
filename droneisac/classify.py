"""Micro-Doppler target classification (drone vs bird vs vehicle).

A burst of consecutive OFDM symbols (28 kHz rate at 30 kHz SCS) is range-gated
and beamformed on the track. Rotor blades and motor bells spread energy over
hundreds of Hz to kHz; bird wings spread tens of Hz; cars are a strong
narrow body line. Features are combined with kinematics (speed, altitude)
and an RCS estimate in a random forest trained on simulated targets.
"""
from __future__ import annotations

import pickle
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score

from .config import NRConfig, Node, Link
from .channel import simulate_burst, make_clutter, path_length, _amp_scale, _unit
from .targets import library, Target, Trajectory

FEATURES = ["md_spread_mps", "sideband_db", "high_band_frac", "spectral_entropy", "cepstral_prominence",
            "cepstral_line_khz", "envelope_mod", "speed_mps", "altitude_m", "rcs_est_dbsm", "peak_to_noise_db",
            "rotor_band_snr_db"]
CLASSES = ["multirotor", "fixed_wing", "bird", "vehicle"]


def burst_features(y: np.ndarray, cfg: NRConfig, link: Link, est_pos: np.ndarray,
                   speed: float, altitude: float) -> np.ndarray:
    fs = 1.0 / cfg.t_sym
    lam = cfg.wavelength
    y = y - y.mean()
    n = len(y)
    w = np.hanning(n)
    Y = np.fft.fftshift(np.fft.fft(y * w))
    P = np.abs(Y) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(n, 1 / fs))
    eps = 1e-30
    Pn = np.median(P)
    Ps = np.clip(P - Pn, 0, None)
    tot = Ps.sum() + eps
    f_pk = f[np.argmax(P)]
    df = f - f_pk
    spread = np.sqrt(np.sum(df ** 2 * Ps) / tot)
    body = np.abs(df) < 60
    side_db = 10 * np.log10((Ps[~body].sum() + eps) / (Ps[body].sum() + eps))
    high = Ps[np.abs(df) > 500].sum() / tot
    p = P / P.sum()
    ent = float(-(p * np.log(p + eps)).sum() / np.log(n))
    c = np.abs(np.fft.ifft(np.log(P + eps)))
    q0, q1 = max(int(fs / 2500), 2), min(int(fs / 80), n // 2 - 1)
    cq = c[q0:q1]
    qk = q0 + int(np.argmax(cq))
    cep_prom = float(cq.max() / (np.median(cq) + eps))
    env = np.abs(y) ** 2
    env_mod = float(np.std(env) / (np.mean(env) + eps))
    # RCS estimate from burst energy (signal part) and the radar equation
    K, A = cfg.n_sc, link.rx.array.n
    sig_pow = max(np.mean(np.abs(y) ** 2) - cfg.noise_per_re_w * K * A, 1e-40)
    scale = _amp_scale(cfg, link, est_pos)
    rcs = sig_pow / (K * A * scale) ** 2
    mono_conv = lam / 2 if link.monostatic else lam
    # rotor band (0.3-3 kHz from the body line) against the known thermal floor
    n_bin = cfg.noise_per_re_w * K * A * np.sum(w ** 2)
    band = (np.abs(df) > 300) & (np.abs(df) < 3000)
    rotor_snr = 10 * np.log10(P[band].mean() / n_bin + 1e-12)
    return np.array([spread * mono_conv, side_db, high, ent, cep_prom, fs / qk / 1000, env_mod,
                     speed, altitude, 10 * np.log10(rcs + 1e-12), 10 * np.log10(P.max() / (Pn + eps)),
                     rotor_snr])


def gated_burst(cfg: NRConfig, link: Link, targets, clutter, t: float, path_est: float, u_est: np.ndarray,
                rng: np.random.Generator, search_bins=(-2, -1, 0, 1, 2)) -> np.ndarray:
    """Range-gate search: the track position is only good to a few metres, so
    try neighbouring range bins and keep the one with the most moving energy."""
    best, be = None, -1.0
    for db in search_bins:
        y = simulate_burst(cfg, link, targets, clutter, t, path_est + db * cfg.path_bin, u_est, rng)
        e = float(np.mean(np.abs(y - y.mean()) ** 2))
        if e > be:
            best, be = y, e
    return best


def label_for(spec_name: str, cls: str, speed: float) -> str:
    if spec_name == "vtol_fiberglass":
        return "multirotor" if speed <= 6 else "fixed_wing"
    return cls


def build_training_set(n_per_type: int = 120, seed: int = 7, cfg: NRConfig | None = None):
    cfg = cfg or NRConfig()
    rng = np.random.default_rng(seed)
    node = Node("A", (0, 0, 25), 30)
    link = Link(node, node)
    clutter = make_clutter(rng)
    lib = library()
    X, y, meta = [], [], []
    for name, spec in lib.items():
        n_this = n_per_type * (3 if spec.cls in ("bird", "vehicle") else 1)
        for i in range(n_this):
            hover = spec.cls == "multirotor" and rng.random() < 0.3 or \
                (name == "vtol_fiberglass" and rng.random() < 0.35)
            speed = 0.0 if hover else rng.uniform(*spec.speed_range)
            if spec.cls == "multirotor" and not hover:
                speed = max(speed, 1.0)
            rng_m = rng.uniform(120, 1500)
            az = np.deg2rad(30 + rng.uniform(-50, 50))
            alt = rng.uniform(*spec.alt_range)
            p0 = np.array([rng_m * np.cos(az), rng_m * np.sin(az), alt])
            hd = rng.uniform(0, 2 * np.pi)
            v = speed * np.array([np.cos(hd), np.sin(hd), 0.0])
            if speed == 0:   # hover drift
                v = rng.normal(0, 0.3, 3)
            tg = Target(spec, Trajectory([(-5, *(p0 - 5 * v)), (5, *(p0 + 5 * v))]), 1, int(rng.integers(1e9)))
            pg = path_length(link, p0[None])[0] + rng.normal(0, 4.0)
            ug = _unit(p0 - node.pos + rng.normal(0, 3.0, 3))
            yb = gated_burst(cfg, link, [tg], clutter, 0.0, pg, ug, rng)
            est = p0 + rng.normal(0, 4.0, 3)
            f = burst_features(yb, cfg, link, est, abs(speed + rng.normal(0, 0.8)), est[2])
            X.append(f)
            y.append(label_for(name, spec.cls, speed))
            meta.append((name, speed, rng_m))
    return np.asarray(X), np.asarray(y), meta


class DroneClassifier:
    def __init__(self, model=None):
        self.model = model

    def fit(self, X, y, seed=0):
        self.model = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced",
                                            random_state=seed, n_jobs=-1)
        self.model.fit(X, y)
        return self

    def predict(self, f: np.ndarray):
        p = self.model.predict_proba(f[None])[0]
        k = int(np.argmax(p))
        return self.model.classes_[k], float(p[k])

    def save(self, path):
        Path(path).write_bytes(pickle.dumps(self.model))

    @classmethod
    def load(cls, path):
        return cls(pickle.loads(Path(path).read_bytes()))


def train_and_evaluate(n_per_type=120, seed=7):
    X, y, meta = build_training_set(n_per_type, seed)
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.3, random_state=seed, stratify=y)
    clf = DroneClassifier().fit(X[tr], y[tr])
    yp = clf.model.predict(X[te])
    labels = [c for c in CLASSES if c in set(y)]
    cm = confusion_matrix(y[te], yp, labels=labels)
    is_drone = np.isin(y[te], ["multirotor", "fixed_wing"])
    pd_drone = np.isin(yp, ["multirotor", "fixed_wing"])
    per_type = {}
    for name in sorted({m[0] for m in meta}):
        sel = np.array([meta[i][0] == name for i in te])
        per_type[name] = float(accuracy_score(y[te][sel], yp[sel]))
    rep = {"accuracy_4class": float(accuracy_score(y[te], yp)),
           "drone_vs_non_drone_accuracy": float(np.mean(is_drone == pd_drone)),
           "labels": labels, "confusion": cm.tolist(), "per_type_accuracy": per_type,
           "feature_importance": dict(zip(FEATURES, map(float, clf.model.feature_importances_))),
           "n_train": int(len(tr)), "n_test": int(len(te))}
    clf.fit(X, y)
    return clf, rep, (X, y, meta)
