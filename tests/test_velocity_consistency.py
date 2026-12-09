"""A rotor line read as a slow body's Doppler on one link must not set the target's velocity."""
import numpy as np

from droneisac.localize import velocity_from_rates
from droneisac.tracker import Tracker


class _N:
    def __init__(self, p):
        self.pos = np.asarray(p, float)


class _L:
    def __init__(self, t, r):
        self.tx, self.rx = _N(t), _N(r)


TX = (300.0, 520, 25)
LINKS = {"a": _L(TX, (0, 0, 22.5)), "b": _L(TX, (600, 0, 22.5)), "c": _L(TX, (300, 520, 22.5))}
X = np.array([200.0, 140, 80])
V = np.array([12.0, 6.0, 0.0])


def _g(k):
    lk = LINKS[k]
    return (X - lk.tx.pos) / np.linalg.norm(X - lk.tx.pos) + (X - lk.rx.pos) / np.linalg.norm(X - lk.rx.pos)


def _rates(bad_link=None, err=0.0):
    return [{"link": k, "path_rate": float(_g(k) @ V) + (err if k == bad_link else 0.0)} for k in LINKS]


def test_vertical_check_rejects_one_wrong_rate():
    assert np.allclose(velocity_from_rates(X, _rates(), LINKS), V)
    assert velocity_from_rates(X, _rates("a", -22.0), LINKS) is None
    assert abs(velocity_from_rates(X, _rates("a", -22.0), LINKS, vz_max=None)[2]) > 8


def test_per_link_tracker_drops_the_inconsistent_link():
    tr = Tracker(0.1, rate_update="per_link", rate_sigma=1.0)
    pos = X.copy()
    for f in range(12):
        bad = f >= 3                                  # link a turns to a rotor line after the track settled
        z = {"pos": pos.copy(), "cov": np.eye(3) * 0.5 ** 2, "vel": None, "n_links": 3,
             "rates": [(k, _g(k), float(_g(k) @ V) + (-22.0 if bad and k == "a" else 0.0)) for k in LINKS]}
        tr.step([z], f * 0.1)
        pos = pos + V * 0.1
    t = tr.tracks[0]
    assert np.linalg.norm(t.vel - V) < 1.5 and tr.rates_rejected > 0
