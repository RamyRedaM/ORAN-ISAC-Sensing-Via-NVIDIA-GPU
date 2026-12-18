"""3D constant-velocity Kalman tracker with global-nearest-neighbour association."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment

GATE_CHI2 = 16.27     # 3 dof, 99.9 %
RATE_GATE_CHI2 = 9.0  # 1 dof, 3 sigma: per-link path-rate gate


@dataclass
class Track:
    tid: int
    x: np.ndarray
    P: np.ndarray
    hits: int = 1
    misses: int = 0
    age: int = 1
    confirmed: bool = False
    history: list = field(default_factory=list)
    votes: Counter = field(default_factory=Counter)
    last: dict | None = None
    kinds: Counter = field(default_factory=Counter)
    camera: dict | None = None        # last camera match (camera fusion), None without a camera

    @property
    def pos(self):
        return self.x[:3]

    @property
    def vel(self):
        return self.x[3:]

    @property
    def label(self):
        if not self.votes:
            return "unknown"
        return self.votes.most_common(1)[0][0]


class Tracker:
    def __init__(self, dt: float, accel_std: float = 4.0, confirm=(3, 5), max_miss=5,
                 accel_std_z: float | None = None, confirm_links: int | None = None,
                 birth_min_links: int = 1, rate_update: str = "fused", rate_sigma: float = 1.0,
                 rate_after_hits: int = 2, birth_vel_std=(15.0, 15.0, 5.0)):
        """``confirm_links``: a track born from (or updated by) a measurement that this many links
        agree on is confirmed at once, like the SDK's multistatic birth rule. None: M-of-N only.
        ``birth_min_links``: measurements fused from fewer links may update a track but not start one.
        ``rate_update``: "fused" applies the multistatic 3D velocity of a measurement (legacy);
        "per_link" applies each link's path rate as a scalar measurement, gated on its own
        innovation against the track. With three links the 3D velocity fits any three rates
        exactly, so one wrong rate (a rotor line taken as a slow body inside the MTI notch)
        cannot be seen in it; against the track, whose velocity also follows from its position
        history, the wrong link stands out and is dropped while the others still update."""
        self.confirm_links = confirm_links
        self.birth_min_links = birth_min_links
        if rate_update not in ("fused", "per_link", "hybrid"):
            raise ValueError(f"rate_update must be 'fused', 'per_link' or 'hybrid', not {rate_update!r}")
        self.rate_update = rate_update
        self.rate_sigma = rate_sigma
        self.rate_after_hits = rate_after_hits
        self.birth_vel_std = np.asarray(birth_vel_std, float)
        self.rates_rejected = 0
        self.rates_used = 0
        self.fused_used = 0
        self.dt = dt
        self.q = accel_std
        self.confirm = confirm
        self.max_miss = max_miss
        self.tracks: list[Track] = []
        self.archive: list[Track] = []
        self._next = 1
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)
        self.F = F
        G = np.vstack([0.5 * dt ** 2 * np.eye(3), dt * np.eye(3)])
        qz = accel_std if accel_std_z is None else accel_std_z
        self.Q = G @ np.diag([accel_std ** 2, accel_std ** 2, qz ** 2]) @ G.T
        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])

    def step(self, meas: list[dict], t: float):
        for tr in self.tracks:
            tr.x = self.F @ tr.x
            tr.P = self.F @ tr.P @ self.F.T + self.Q
            tr.age += 1
        n, m = len(self.tracks), len(meas)
        assigned_t, assigned_m = set(), set()
        if n and m:
            cost = np.full((n, m), 1e6)
            for i, tr in enumerate(self.tracks):
                for j, z in enumerate(meas):
                    S = self.H @ tr.P @ self.H.T + z["cov"]
                    y = z["pos"] - tr.pos
                    d2 = float(y @ np.linalg.solve(S, y))
                    if d2 < GATE_CHI2:
                        cost[i, j] = d2
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if cost[i, j] < 1e6:
                    self._update(self.tracks[i], meas[j])
                    assigned_t.add(i)
                    assigned_m.add(j)
        for i, tr in enumerate(self.tracks):
            if i not in assigned_t:
                tr.misses += 1
        for j, z in enumerate(meas):
            if j not in assigned_m and z.get("n_links", 1) >= self.birth_min_links:
                self._new(z)
        keep = []
        for tr in self.tracks:
            if not tr.confirmed and tr.age >= self.confirm[1] and tr.hits < self.confirm[0]:
                continue
            if tr.misses > (self.max_miss if tr.confirmed else 1):
                if tr.confirmed:
                    self.archive.append(tr)
                continue
            if not tr.confirmed and (tr.hits >= self.confirm[0] or
                                     (self.confirm_links and tr.last is not None
                                      and tr.last.get("n_links", 1) >= self.confirm_links
                                      and not tr.last.get("tbd"))):     # v0.14.0: TBD needs M-of-N hits
                tr.confirmed = True
            tr.history.append((t, tr.pos.copy(), tr.vel.copy()))
            keep.append(tr)
        self.tracks = keep
        return [tr for tr in self.tracks if tr.confirmed]

    def update_only(self, meas: list[dict], gate_chi2: float = GATE_CHI2) -> list[tuple]:
        """Update existing tracks with extra measurements of the same instant (no prediction, no
        births, no misses), e.g. camera positions after the radio step. Global nearest neighbour on
        position; returns ``[(track, measurement)]`` for the pairs used."""
        n, m = len(self.tracks), len(meas)
        if not n or not m:
            return []
        cost = np.full((n, m), 1e6)
        for i, tr in enumerate(self.tracks):
            for j, z in enumerate(meas):
                S = self.H @ tr.P @ self.H.T + z["cov"]
                y = z["pos"] - tr.pos
                d2 = float(y @ np.linalg.solve(S, y))
                if d2 < gate_chi2:
                    cost[i, j] = d2
        ri, ci = linear_sum_assignment(cost)
        used = []
        for i, j in zip(ri, ci):
            if cost[i, j] < 1e6:
                tr, z = self.tracks[i], meas[j]
                S = self.H @ tr.P @ self.H.T + z["cov"]
                Kg = tr.P @ self.H.T @ np.linalg.inv(S)
                tr.x = tr.x + Kg @ (z["pos"] - tr.pos)
                tr.P = (np.eye(6) - Kg @ self.H) @ tr.P
                tr.misses = 0
                for k in z.get("kinds", []):
                    tr.kinds[k] += 1
                used.append((tr, z))
        return used

    def _update(self, tr: Track, z: dict):
        R = z["cov"]
        S = self.H @ tr.P @ self.H.T + R
        Kg = tr.P @ self.H.T @ np.linalg.inv(S)
        tr.x = tr.x + Kg @ (z["pos"] - tr.pos)
        tr.P = (np.eye(6) - Kg @ self.H) @ tr.P
        if self.rate_update == "hybrid" and tr.hits >= self.rate_after_hits and z.get("vel") is not None \
                and self._rates_consistent(tr, z.get("rates") or []):
            self._fused_vel_update(tr, z["vel"])
            self.fused_used += 1
        elif self.rate_update in ("per_link", "hybrid"):
            if tr.hits >= self.rate_after_hits:   # let position history set the velocity first
                self._rate_updates(tr, z.get("rates") or [])
        if self.rate_update in ("per_link", "hybrid"):
            tr.hits += 1
            tr.misses = 0
            tr.last = z
            for k in z.get("kinds", []):
                tr.kinds[k] += 1
            return
        vz = z.get("vel")
        if vz is not None and tr.hits >= 3 and np.linalg.norm(vz - tr.vel) > 8.0:
            vz = None                      # inconsistent (rotor line taken as body)
        if vz is not None:               # multistatic velocity measurement
            Hv = np.hstack([np.zeros((3, 3)), np.eye(3)])
            Rv = np.eye(3) * 2.0 ** 2
            S = Hv @ tr.P @ Hv.T + Rv
            Kg = tr.P @ Hv.T @ np.linalg.inv(S)
            tr.x = tr.x + Kg @ (vz - tr.vel)
            tr.P = (np.eye(6) - Kg @ Hv) @ tr.P
        tr.hits += 1
        tr.misses = 0
        tr.last = z
        for k in z.get("kinds", []):
            tr.kinds[k] += 1

    def _rates_consistent(self, tr: Track, rates: list) -> bool:
        """True when every link's path rate passes the 1-dof gate against the track."""
        r2 = self.rate_sigma ** 2
        for _, g, r in rates:
            h = np.concatenate([np.zeros(3), g])
            y = r - float(h @ tr.x)
            if y * y / (float(h @ tr.P @ h) + r2) > RATE_GATE_CHI2:
                return False
        return len(rates) >= 3

    def _fused_vel_update(self, tr: Track, vz):
        Hv = np.hstack([np.zeros((3, 3)), np.eye(3)])
        S = Hv @ tr.P @ Hv.T + np.eye(3) * 2.0 ** 2
        Kg = tr.P @ Hv.T @ np.linalg.inv(S)
        tr.x = tr.x + Kg @ (vz - tr.vel)
        tr.P = (np.eye(6) - Kg @ Hv) @ tr.P

    def _rate_updates(self, tr: Track, rates: list):
        """Sequential scalar path-rate updates, most consistent link first; once the best
        remaining link fails the 1-dof gate, it and the rest are skipped."""
        todo = [(np.concatenate([np.zeros(3), g]), r) for _, g, r in rates]
        r2 = self.rate_sigma ** 2
        while todo:
            scored = []
            for h, r in todo:
                S = float(h @ tr.P @ h) + r2
                y = r - float(h @ tr.x)
                scored.append((y * y / S, y, S, h, r))
            scored.sort(key=lambda q: q[0])
            d2, y, S, h, _ = scored[0]
            if d2 > RATE_GATE_CHI2:
                self.rates_rejected += len(scored)
                return
            K = tr.P @ h / S
            tr.x = tr.x + K * y
            tr.P = tr.P - np.outer(K, h @ tr.P)
            self.rates_used += 1
            todo = [(q[3], q[4]) for q in scored[1:]]

    def _new(self, z: dict):
        x = np.zeros(6)
        x[:3] = z["pos"]
        P = np.zeros((6, 6))
        P[:3, :3] = z["cov"]
        P[3:, 3:] = np.eye(3) * 15.0 ** 2
        if self.rate_update in ("per_link", "hybrid"):
            P[3:, 3:] = np.diag(self.birth_vel_std ** 2)   # rates join once the track has a history
        elif z.get("vel") is not None:
            x[3:] = z["vel"]
            P[3:, 3:] = np.eye(3) * 2.0 ** 2
        tr = Track(self._next, x, P, last=z)
        for k in z.get("kinds", []):
            tr.kinds[k] += 1
        self._next += 1
        self.tracks.append(tr)
