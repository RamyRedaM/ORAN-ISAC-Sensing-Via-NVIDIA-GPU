"""Feature 8, camera fusion: geometry, clock, association, and the three modes."""
import json

import numpy as np

from droneisac.camera import CameraLabels, GroundHomography, PinholeCamera, SyntheticCameraRun, pairs_from_run
from droneisac.camera_fusion import CameraFusion, identity_purity
from droneisac.tracker import Tracker

CAM = PinholeCamera(position=(0.0, 10.0, 6.0), yaw_deg=90.0, pitch_deg=-11.0)


def _line(p0, p1, t1):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    return lambda t: np.atleast_2d(p0 + (p1 - p0) * np.clip(np.asarray(t, float) / t1, 0, 1))


def test_homography_fit_exact_and_noise_consistent():
    """Noiseless points: exact. With 2 px noise the ground error is the noise itself: it matches the
    covariance model (normalised RMS near 1), about 0.33 m RMS within 40 m of a 6 m pole."""
    rng = np.random.default_rng(1)
    g = np.c_[rng.uniform(-15, 15, 300), rng.uniform(25, 50, 300)]
    px0 = [(i, CAM.project([p[0], p[1], 0.0])) for i, p in enumerate(g)]
    keep = [i for i, uv in px0 if uv is not None]
    clean = np.array([uv for _, uv in px0 if uv is not None])
    H0 = GroundHomography.fit(clean, g[keep])
    assert np.abs(H0.to_ground(clean)[:, :2] - g[keep]).max() < 1e-6
    noisy = clean + rng.normal(0, 2.0, clean.shape)
    H = GroundHomography.fit(noisy, g[keep], pixel_sigma=2.0)
    err = np.linalg.norm(H.to_ground(noisy)[:, :2] - g[keep], axis=1)
    sig = np.array([np.sqrt(np.trace(H.ground_cov(p, floor_m=0.0)[:2, :2])) for p in noisy])
    assert 0.7 < np.sqrt(np.mean((err / sig) ** 2)) < 1.4 and len(keep) > 100


def test_time_lookup_gaps_and_ends():
    t = np.array([1.0, 1.1, 1.2, 1.3, 3.0, 3.1])                     # 10 fps with a gap
    lab = CameraLabels({0: [{"track_id": 1}], 4: [{"track_id": 2}]}, t, np.arange(6), t0_s=10.0)
    assert lab.frame_at(11.04) == 0
    assert lab.frame_at(12.0) is None          # gap in the video
    assert lab.frame_at(5.0) is None and lab.frame_at(30.0) is None   # before and after the video
    assert lab.objects_at(13.02) == [{"track_id": 2}]


def test_synthetic_run_files_and_pairs(tmp_path):
    tg = [("person_1", _line((-10, 38, 1), (10, 38, 1), 4.0)), ("car_2", _line((10, 44, 0.8), (-10, 44, 0.8), 4.0))]
    SyntheticCameraRun(camera=CAM, occlusions={1: (1.0, 2.0)}).write(tmp_path, tg, 0.0, 4.0, 0.0)
    lab = CameraLabels.from_run(tmp_path)
    assert json.loads((tmp_path / "video_sync_pov1.json").read_text())["frames"][0]["time_s"] == 0.0
    occluded = [o for fn in range(10, 21) for o in lab.labels.get(fn, []) if o["track_id"] == 1]
    assert not occluded
    px, gr = pairs_from_run(lab, tg)
    assert len(px) == len(gr) > 40


def _crossing_run(mode, drop=None):
    """Two targets crossing 2 m apart; radio measurements every 0.1 s, camera labels at 10 fps."""
    a = _line((-10, 37, 1), (10, 39, 1), 6.0)
    b = _line((10, 37, 1), (-10, 39, 1), 6.0)
    names = [("person_1", a), ("person_2", b)]
    import tempfile
    from pathlib import Path
    d = Path(tempfile.mkdtemp())
    SyntheticCameraRun(camera=CAM, seed=2).write(d, names, 0.0, 6.0, 0.0)
    lab = CameraLabels.from_run(d)
    H = GroundHomography.fit(*pairs_from_run(lab, names))
    fus = None if mode == "off" else CameraFusion(lab, H, mode=mode)
    tr = Tracker(0.1, accel_std=2.0, confirm_links=3, birth_min_links=3)
    rng = np.random.default_rng(0)
    hist, conf = [], []
    for k in range(60):
        t = k * 0.1
        ms = []
        for n, g in names:
            if drop and n == drop[0] and drop[1] <= t <= drop[2]:
                continue
            ms.append({"pos": g(t)[0] + rng.normal(0, 0.3, 3), "cov": np.eye(3) * 0.4 ** 2, "vel": None, "n_links": 3, "kinds": ["point"]})
        conf = tr.step(ms, t)
        if fus is not None:
            for x in tr.tracks:
                x.camera = None
            fus.apply(tr, t)
        hist += [(c.tid, c.camera["track_id"]) for c in conf if c.camera is not None]
    return tr, conf, hist


def test_label_mode_no_swap_and_positions_untouched():
    tr_off, conf_off, _ = _crossing_run("off")
    tr_lab, conf_lab, hist = _crossing_run("label")
    assert hist and identity_purity(hist) == 1.0
    assert [c.tid for c in conf_off] == [c.tid for c in conf_lab]
    for x, y in zip(conf_off, conf_lab):
        assert np.allclose(x.pos, y.pos)


def test_fused_survives_long_radio_dropout_and_camera_never_births():
    _, conf_off, _ = _crossing_run("off", drop=("person_1", 1.0, 3.5))
    tr_f, conf_f, _ = _crossing_run("fused", drop=("person_1", 1.0, 3.5))
    assert len(conf_f) == 2 and len(conf_off) == 2
    ids_off = {c.tid for c in conf_off}
    assert max(ids_off) > 2                     # radio only: the pedestrian's track broke and a new one was born
    assert {c.tid for c in conf_f} == {1, 2}    # fused: both original tracks kept; camera points started none
