"""Camera fusion: match radio tracks with camera labels on one ground plane and one clock.

Three modes:

* ``off``: nothing happens (v0.8.0 behaviour);
* ``label``: each confirmed radio track is matched with a camera object (Hungarian on ground distance,
  chi-square gate); the track gets the camera's class and track id and a radio-camera distance, and its
  position is not touched;
* ``fused``: as ``label``, and the camera position updates the track as a second sensor
  (:meth:`droneisac.tracker.Tracker.update_only`), so a track rides through a radio dropout and the radio
  covers the camera's blind spots. Camera points never start a track.

Scoring note: the dataset's ground truth is derived from the camera, so ``fused`` tracks cannot be scored
against it without bias; use camera-withheld segments (``withhold``) and report radio-only accuracy as the
headline figure.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .camera import CameraLabels, GroundHomography

MODES = ("off", "label", "fused")
GATE_CHI2_2D = 13.82          # 2 dof, 99.9 %


class CameraFusion:
    def __init__(self, labels: CameraLabels, homography: GroundHomography, mode: str = "label",
                 gate_chi2: float = GATE_CHI2_2D, withhold: list | None = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.labels, self.h, self.mode, self.gate = labels, homography, mode, gate_chi2
        self.withhold = withhold or []          # radio-clock intervals with the camera held back (scoring)
        self.stats = defaultdict(lambda: {"frames": 0, "matched": 0, "dist": []})
        self.n_camera_updates = 0

    def camera_points(self, t: float) -> list[dict]:
        if any(a <= t <= b for a, b in self.withhold):
            return []
        out = []
        for ob in self.labels.objects_at(t):
            g = self.h.to_ground([ob["image_xy"]])[0]
            out.append({"pos": g, "cov": self.h.ground_cov(ob["image_xy"]), "vel": None, "rates": [],
                        "n_links": 0, "kinds": ["camera"], "camera_track_id": ob["track_id"],
                        "class_name": ob["class_name"]})
        return out

    def apply(self, tracker, t: float, tracks=None) -> list[tuple]:
        """Run after ``tracker.step`` for the same time. Returns ``[(track, camera point)]`` matched."""
        if self.mode == "off":
            return []
        cams = self.camera_points(t)
        tracks = [tr for tr in (tracker.tracks if tracks is None else tracks) if tr.confirmed]
        pairs = self.associate(tracks, cams)
        if self.mode == "fused" and cams:
            used = tracker.update_only(cams, gate_chi2=self.gate + 3.0)   # 3D gate, loose height
            self.n_camera_updates += len(used)
        for tr, z in pairs:
            d = float(np.linalg.norm((tr.pos - z["pos"])[:2]))
            tr.camera = {"track_id": z["camera_track_id"], "class_name": z["class_name"], "distance_m": d, "t": t}
            st = self.stats[z["camera_track_id"]]
            st["matched"] += 1
            st["dist"].append(d)
        for z in cams:
            self.stats[z["camera_track_id"]]["frames"] += 1
        return pairs

    def associate(self, tracks: list, cams: list) -> list[tuple]:
        """Hungarian on the horizontal Mahalanobis distance (track plus camera covariance), gated."""
        if not tracks or not cams:
            return []
        cost = np.full((len(tracks), len(cams)), 1e6)
        for i, tr in enumerate(tracks):
            for j, z in enumerate(cams):
                S = tr.P[:2, :2] + z["cov"][:2, :2]
                y = (z["pos"] - tr.pos)[:2]
                d2 = float(y @ np.linalg.solve(S, y))
                if d2 < self.gate:
                    cost[i, j] = d2
        ri, ci = linear_sum_assignment(cost)
        return [(tracks[i], cams[j]) for i, j in zip(ri, ci) if cost[i, j] < 1e6]

    def agreement(self) -> dict:
        """Per camera track id: share of its labelled frames matched to a radio track, median distance."""
        return {tid: {"frames": s["frames"], "matched_share": round(s["matched"] / s["frames"], 3) if s["frames"] else 0.0,
                      "median_distance_m": round(float(np.median(s["dist"])), 3) if s["dist"] else None}
                for tid, s in sorted(self.stats.items())}


def camera_class_of(track) -> str | None:
    return None if track.camera is None else track.camera["class_name"]


def identity_purity(history: list) -> float:
    """``history``: ``[(radio_track_id, camera_track_id)]`` over frames. Share of frames whose radio track
    carries its majority camera id: 1.0 means no identity swap."""
    by = defaultdict(Counter)
    for rid, cid in history:
        by[rid][cid] += 1
    tot = sum(sum(c.values()) for c in by.values())
    return sum(c.most_common(1)[0][1] for c in by.values()) / tot if tot else 1.0
