"""3D constant-velocity Kalman tracker with global-nearest-neighbour association."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment

GATE_CHI2 = 16.27     # 3 dof, 99.9 %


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
                 birth_min_links: int = 1):
        """``confirm_links``: a track born from (or updated by) a measurement that this many links
        agree on is confirmed at once, like the SDK's multistatic birth rule. None: M-of-N only.
        ``birth_min_links``: measurements fused from fewer links may update a track but not start one."""
        self.confirm_links = confirm_links
        self.birth_min_links = birth_min_links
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
                                      and tr.last.get("n_links", 1) >= self.confirm_links)):
                tr.confirmed = True
            tr.history.append((t, tr.pos.copy(), tr.vel.copy()))
            keep.append(tr)
        self.tracks = keep
        return [tr for tr in self.tracks if tr.confirmed]

    def _update(self, tr: Track, z: dict):
        R = z["cov"]
        S = self.H @ tr.P @ self.H.T + R
        Kg = tr.P @ self.H.T @ np.linalg.inv(S)
        tr.x = tr.x + Kg @ (z["pos"] - tr.pos)
        tr.P = (np.eye(6) - Kg @ self.H) @ tr.P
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

    def _new(self, z: dict):
        x = np.zeros(6)
        x[:3] = z["pos"]
        P = np.zeros((6, 6))
        P[:3, :3] = z["cov"]
        P[3:, 3:] = np.eye(3) * 15.0 ** 2
        if z.get("vel") is not None:
            x[3:] = z["vel"]
            P[3:, 3:] = np.eye(3) * 2.0 ** 2
        tr = Track(self._next, x, P, last=z)
        for k in z.get("kinds", []):
            tr.kinds[k] += 1
        self._next += 1
        self.tracks.append(tr)
