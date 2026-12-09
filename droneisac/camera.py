"""Camera side of camera fusion: the dataset's label files, time sync, pixel-to-ground mapping, and a
synthetic camera that writes the same files for testing without the dataset.

Files of a run of NVIDIA's ``aerial-isac-srs-iq`` dataset, as the SDK's ``process_rd_video_sync.py`` reads
them (times in seconds from the trace's first record, camera clock offset already applied):

* ``image_labels_pov1.json``: ``{"labels": [{"frame_number", "objects": [{"class_id", "class_name",
  "track_id", "image_xy": [u, v]}]}]}``, camera labels in pixel coordinates;
* ``video_sync_pov1.json``: ``{"frames": [{"time_s", "frame_number"}]}``;
* ``targets.json``: trajectories ``{"targets": [{"name": "person_11_pass_2", "trajectory": {"time_s",
  "position"}}]}``; the number after the class is the track id the image labels use.

Pixels go to the ground plane through a homography. When the camera's matrices are not published, the
homography is fitted from labelled frames: each pixel label paired with its trajectory's position at the
frame time (:func:`pairs_from_run`). Only NumPy is needed; OpenCV is used only to read video, elsewhere.
"""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SYNC_TOL_FRAMES = 1.5          # a radio window farther than this from every video frame gets no labels


# --------------------------------------------------------------------------- dataset files
def load_image_labels(path) -> dict[int, list[dict]]:
    """``{frame_number: [{class_id, class_name, track_id, image_xy}]}``; frames without objects left out."""
    doc = json.loads(Path(path).read_text())
    out: dict[int, list[dict]] = {}
    for entry in doc.get("labels", []):
        fn = entry.get("frame_number")
        if fn is None:
            continue
        objs = []
        for ob in entry.get("objects") or []:
            xy = ob.get("image_xy")
            if xy is None:
                continue
            xy = np.asarray(xy, float).ravel()[:2]
            if xy.size != 2 or not np.all(np.isfinite(xy)):
                continue
            objs.append({"class_id": int(ob["class_id"]) if ob.get("class_id") is not None else -1,
                         "class_name": str(ob.get("class_name") or ""),
                         "track_id": int(ob["track_id"]) if ob.get("track_id") is not None else -1,
                         "image_xy": [float(xy[0]), float(xy[1])]})
        if objs:
            out[int(fn)] = objs
    return out


def load_video_sync(path) -> tuple[np.ndarray, np.ndarray]:
    """Frame times (s, trace clock) and frame numbers, sorted by time."""
    frames = json.loads(Path(path).read_text())["frames"]
    pairs = sorted((float(f["time_s"]), int(f["frame_number"])) for f in frames)
    return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs], int)


def track_id_of(name: str) -> tuple[str, int]:
    """``person_11_pass_2`` -> ``("person", 11)``, as the SDK splits it."""
    parts = name.split("_")
    return parts[0], int(parts[1]) if len(parts) > 1 and parts[1].lstrip("-").isdigit() else -1


@dataclass
class CameraLabels:
    """Camera labels looked up by radio time: ``t_trace = t_radio - t0_s``."""

    labels: dict
    frame_times_s: np.ndarray
    frame_numbers: np.ndarray
    t0_s: float = 0.0

    @classmethod
    def from_run(cls, run_dir, pov: int = 1, t0_s: float = 0.0) -> "CameraLabels":
        d = Path(run_dir)
        t, n = load_video_sync(d / f"video_sync_pov{pov}.json")
        return cls(load_image_labels(d / f"image_labels_pov{pov}.json"), t, n, t0_s)

    @property
    def frame_dt_s(self) -> float:
        return float(np.median(np.diff(self.frame_times_s))) if self.frame_times_s.size > 1 else 0.0

    def frame_at(self, t_radio_s: float) -> int | None:
        """Nearest video frame, or None when no frame is within 1.5 frame periods (camera not running,
        or a gap): a window outside the video never gets the first or last frame."""
        ts = self.frame_times_s
        if ts.size == 0:
            return None
        q = t_radio_s - self.t0_s
        i = bisect.bisect_left(ts.tolist(), q)
        best, dt = None, np.inf
        for k in (i - 1, i):
            if 0 <= k < ts.size and abs(ts[k] - q) < dt:
                best, dt = int(self.frame_numbers[k]), abs(ts[k] - q)
        tol = SYNC_TOL_FRAMES * max(self.frame_dt_s, 1e-3)
        return best if dt <= tol else None

    def objects_at(self, t_radio_s: float) -> list[dict]:
        fn = self.frame_at(t_radio_s)
        return [] if fn is None else self.labels.get(fn, [])


# --------------------------------------------------------------------------- homography
def _normalise(p):
    c = p.mean(0)
    s = np.sqrt(2) / max(np.mean(np.linalg.norm(p - c, axis=1)), 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return T, (np.c_[p, np.ones(len(p))] @ T.T)[:, :2]


def _dlt(src, dst):
    Ts, s = _normalise(src)
    Td, d = _normalise(dst)
    A = []
    for (x, y), (u, v) in zip(s, d):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    H = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2]


def _apply(H, p):
    q = np.c_[np.asarray(p, float).reshape(-1, 2), np.ones(len(np.asarray(p).reshape(-1, 2)))] @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):          # degenerate RANSAC samples only
        return q[:, :2] / q[:, 2:3]


@dataclass
class GroundHomography:
    """Pixel -> ground (x, y) at a fixed height, with the ground covariance of a pixel error."""

    H: np.ndarray
    height_m: float = 1.0
    pixel_sigma: float = 3.0
    fit_rmse_m: float = float("nan")
    n_inliers: int = 0

    @classmethod
    def fit(cls, pixels, ground_xy, *, ransac_m: float = 1.0, iters: int = 400, seed: int = 0,
            height_m: float = 1.0, pixel_sigma: float = 3.0) -> "GroundHomography":
        """Direct linear transform on normalised points with RANSAC (inliers within ``ransac_m`` on the ground)."""
        px, gr = np.asarray(pixels, float).reshape(-1, 2), np.asarray(ground_xy, float).reshape(-1, 2)
        if len(px) < 4:
            raise ValueError("a homography needs at least 4 point pairs")
        rng = np.random.default_rng(seed)
        best = np.ones(len(px), bool)
        if len(px) > 4:
            best_n = -1
            for _ in range(iters):
                idx = rng.choice(len(px), 4, replace=False)
                try:
                    H = _dlt(px[idx], gr[idx])
                except np.linalg.LinAlgError:
                    continue
                inl = np.linalg.norm(_apply(H, px) - gr, axis=1) < ransac_m
                if inl.sum() > best_n:
                    best, best_n = inl, int(inl.sum())
        H = _dlt(px[best], gr[best])
        err = np.linalg.norm(_apply(H, px[best]) - gr[best], axis=1)
        return cls(H, height_m, pixel_sigma, float(np.sqrt(np.mean(err ** 2))), int(best.sum()))

    def to_ground(self, image_xy) -> np.ndarray:
        xy = _apply(self.H, image_xy)
        return np.c_[xy, np.full(len(xy), self.height_m)]

    def ground_cov(self, image_xy, floor_m: float = 0.3, z_sigma_m: float = 5.0) -> np.ndarray:
        """3x3 covariance: the homography's Jacobian maps a ``pixel_sigma`` error onto the ground (it grows
        with range), plus a floor; height is loose because the camera does not observe it."""
        p = np.asarray(image_xy, float).ravel()[:2]
        J = np.zeros((2, 2))
        e = 0.5
        for k in range(2):
            d = np.zeros(2)
            d[k] = e
            J[:, k] = (_apply(self.H, p + d)[0] - _apply(self.H, p - d)[0]) / (2 * e)
        C2 = J @ J.T * self.pixel_sigma ** 2 + np.eye(2) * floor_m ** 2
        C = np.zeros((3, 3))
        C[:2, :2] = C2
        C[2, 2] = z_sigma_m ** 2
        return C


def pairs_from_run(labels: CameraLabels, targets: list, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Pixel and ground pairs for fitting: every image label whose track id names a trajectory
    (``e3trace.load_targets`` output), at its video frame's time."""
    traj = {}
    for name, interp in targets:
        _, tid = track_id_of(name)
        traj.setdefault(tid, []).append(interp)
    t_of = dict(zip(labels.frame_numbers.tolist(), labels.frame_times_s.tolist()))
    px, gr = [], []
    for fn in sorted(labels.labels)[::step]:
        if fn not in t_of:
            continue
        for ob in labels.labels[fn]:
            for interp in traj.get(ob["track_id"], []):
                p = interp(t_of[fn] + labels.t0_s)[0]
                if np.all(np.isfinite(p)):
                    px.append(ob["image_xy"])
                    gr.append(p[:2])
                    break
    return np.asarray(px), np.asarray(gr)


# --------------------------------------------------------------------------- synthetic camera
@dataclass
class PinholeCamera:
    """A camera on a pole looking at the scene, for tests and synthetic runs."""

    position: tuple = (0.0, 0.0, 6.0)
    yaw_deg: float = 90.0          # looking along +y by default
    pitch_deg: float = -12.0       # down
    focal_px: float = 1000.0
    width: int = 1920
    height: int = 1080

    def project(self, p) -> np.ndarray | None:
        p = np.asarray(p, float) - np.asarray(self.position, float)
        y, pt = np.radians(self.yaw_deg), np.radians(self.pitch_deg)
        fwd = np.array([np.cos(pt) * np.cos(y), np.cos(pt) * np.sin(y), np.sin(pt)])
        right = np.array([np.sin(y), -np.cos(y), 0.0])
        up = np.cross(right, fwd)
        z = p @ fwd
        if z <= 0.5:
            return None
        u = self.width / 2 + self.focal_px * (p @ right) / z
        v = self.height / 2 - self.focal_px * (p @ up) / z
        if not (0 <= u < self.width and 0 <= v < self.height):
            return None
        return np.array([u, v])


@dataclass
class SyntheticCameraRun:
    """Writes ``image_labels_pov1.json`` and ``video_sync_pov1.json`` for a synthetic capture's targets.

    ``targets``: ``[(name, interp)]`` as :func:`droneisac.e3trace.load_targets` returns them (names like
    ``person_1``); ``t_start_s``/``t_end_s`` on the radio clock; ``t0_s`` is the trace's first record time,
    which the files are relative to, as in the dataset. ``occlusions``: ``{track_id: (t0, t1)}`` radio-clock
    intervals in which that target has no label; ``p_miss``: chance a label is missing in a frame."""

    camera: PinholeCamera = field(default_factory=PinholeCamera)
    fps: float = 10.0
    pixel_noise: float = 2.0
    p_miss: float = 0.0
    occlusions: dict = field(default_factory=dict)
    seed: int = 3

    def write(self, out_dir, targets: list, t_start_s: float, t_end_s: float, t0_s: float, pov: int = 1) -> dict:
        rng = np.random.default_rng(self.seed)
        out = Path(out_dir)
        frames, labels = [], []
        n = int(np.floor((t_end_s - t_start_s) * self.fps))
        for k in range(n):
            t = t_start_s + k / self.fps
            frames.append({"time_s": round(t - t0_s, 6), "frame_number": k})
            objs = []
            for name, interp in targets:
                cls, tid = track_id_of(name)
                occ = self.occlusions.get(tid)
                if occ is not None and occ[0] <= t <= occ[1]:
                    continue
                if rng.random() < self.p_miss:
                    continue
                p = interp(t)[0]
                if not np.all(np.isfinite(p)):
                    continue
                uv = self.camera.project(np.array([p[0], p[1], 0.0]))        # the label sits at the feet
                if uv is None:
                    continue
                uv = uv + rng.normal(0, self.pixel_noise, 2)
                objs.append({"class_id": 0, "class_name": cls, "track_id": tid, "image_xy": [float(uv[0]), float(uv[1])]})
            labels.append({"frame_number": k, "objects": objs})
        (out / f"video_sync_pov{pov}.json").write_text(json.dumps({"frames": frames}))
        (out / f"image_labels_pov{pov}.json").write_text(json.dumps({"labels": labels}))
        return {"frames": n}
