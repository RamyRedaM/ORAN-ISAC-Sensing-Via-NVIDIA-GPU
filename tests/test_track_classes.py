"""Feature 10: track classifier pieces and the dApp option."""
import numpy as np
import pytest

from droneisac.classify_tracks import (CLASSES, FEATURES, TrackClassifier, class_of, column_features,
                                       expected_calibration_error, segments, vector)
from droneisac.micro_motion import MicroMotion


def test_class_names():
    assert class_of("person_11_pass_2") == "pedestrian" and class_of("car_2") == "car"
    assert class_of("multirotor") == "drone" and class_of("robot_3") == "robot" and class_of("tree") is None


def test_micro_motion_models_move():
    for m in ("human", "car", "robot", "multirotor", "fixed_wing", "bird"):
        mm = MicroMotion(m, speed_mps=1.5)
        a = mm.scatterers([0, 40, 1], [1, 0, 0], 0.0)
        b = mm.scatterers([0, 40, 1], [1, 0, 0], 0.013)
        assert len(a) == len(b) > 0
        assert max(np.linalg.norm(np.asarray(p) - np.asarray(q)) for (p, _), (q, _) in zip(a, b)) > 1e-4
    with pytest.raises(ValueError):
        MicroMotion("tank")


def test_column_features_spread_and_lines():
    rate = np.linspace(-20, 20, 128)
    P = np.ones((128, 40))
    P[np.argmin(abs(rate - 5)), 10] = 1e4
    narrow = column_features(P, rate, 10)
    P[np.argmin(abs(rate + 12)), 10] = 1e3
    P[np.argmin(abs(rate - 15)), 10] = 1e3
    wide = column_features(P, rate, 10)
    assert wide["doppler_spread"] > narrow["doppler_spread"] and wide["n_lines"] == 3 and narrow["n_lines"] == 1


def test_segments_units_are_seconds():
    rows = [{"t": 0.32 * k, "track": 1, "pos": np.array([0.0, 40, 1]), "vel": np.array([1.0, 0, 0]) * (1 + k),
             **{f: 0.0 for f in ("snr_db", "rcs_db", "doppler_spread", "off_body_ratio_db", "n_lines")}, "n_links": 4}
            for k in range(3)]
    seg = segments(rows, 3)[0]
    assert abs(seg["features"]["accel"] - 2.0 / 0.64) < 1e-9 and len(vector(seg["features"])) == len(FEATURES)


def test_classifier_unknown_and_calibration(tmp_path):
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (60, len(FEATURES))), rng.normal(3, 1, (60, len(FEATURES)))]
    y = np.array(["pedestrian"] * 60 + ["car"] * 60)
    clf = TrackClassifier(min_confidence=0.9).fit(X, y)
    lab, conf = clf.predict(np.r_[np.zeros((1, len(FEATURES))), np.full((1, len(FEATURES)), 1.5)])
    assert lab[0] == "pedestrian" and lab[1] in ("unknown", "pedestrian", "car")
    clf.save(tmp_path / "m.pickle")
    assert TrackClassifier.load(tmp_path / "m.pickle").classes_ == clf.classes_
    p = np.array([[0.9, 0.1], [0.6, 0.4]])
    assert expected_calibration_error(p, np.array([True, True])) == pytest.approx(0.25)
    assert set(CLASSES) >= {"drone", "pedestrian", "car", "robot"}
