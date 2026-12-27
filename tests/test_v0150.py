"""v0.15.0: range migration search (item 8.1) and 3-D velocity from several sites (6.4 follow-up)."""
import numpy as np
import pytest

from droneisac.range_migration import C, _cross, detect_migrating, keystone
from droneisac.srs_multistatic import FOLD_COST_PER_DB, SIGMA_RATE_MPS, MultiUeSrsSensor
from droneisac.srs_sensing import SrsDetection, SrsDetectionConfig, detect_cpis, range_doppler

LAM, DF, K = C / 3.625e9, 60e3, 1632


def echo(p0, rate, acc, slots=128, fs=400.0, amp=1.0, phase=0.7):
    t = (np.arange(slots) - (slots - 1) / 2) / fs
    p = p0 + rate * t + 0.5 * acc * t ** 2
    x = np.exp(-2j * np.pi * (1 / LAM + DF * np.arange(K)[None, :] / C) * p[:, None])
    return amp * x[None] * np.exp(1j * np.arange(4) * phase)[:, None, None]


def noise(rng, slots=128, s=1.0):
    return s * (rng.standard_normal((4, slots, K)) + 1j * rng.standard_normal((4, slots, K)))


def search(H, fs=400.0, **kw):
    cfg = SrsDetectionConfig(migration="search", **kw)
    return detect_migrating([H], [H], tone_spacing_hz=DF, slot_rate_hz=fs, wavelength_m=LAM, cfg=cfg)


@pytest.mark.parametrize("motion", [(40.0, 5.0, 0.0), (60.0, 29.0, 12.0), (35.0, -25.0, 55.0)])
def test_one_echo_gives_one_pick_with_its_motion(motion):
    d = search(echo(*motion) + noise(np.random.default_rng(0)))
    assert len(d) == 1
    assert abs(d[0].path_m - motion[0]) < 0.3
    assert abs(d[0].rate_mps - motion[1]) < 0.1            # 29 and -25 m/s lie beyond the +-16.5 m/s fold
    assert abs(d[0].accel_mps2 - motion[2]) < 1.0


def test_search_recovers_the_smeared_power():
    H = echo(35.0, -25.0, 55.0) + noise(np.random.default_rng(1))
    plain = range_doppler(H, DF, 400.0, LAM, SrsDetectionConfig())[0].max()
    assert 10 * np.log10(search(H)[0].power / plain) > 10.0


def test_weak_slow_target_beside_a_fast_one():
    H = echo(40.0, 28.0, 20.0) + echo(42.0, 1.2, 0.0, amp=0.25) + noise(np.random.default_rng(2))
    d = sorted(search(H), key=lambda x: x.rate_mps)
    assert [round(x.rate_mps) for x in d] == [1, 28]


def test_noise_alone_gives_nothing():
    assert search(noise(np.random.default_rng(3))) == []


def test_keystone_stops_the_walk_and_cross_matches_the_filter():
    H = echo(40.0, 14.0, 0.0)
    r = np.abs(np.fft.ifft(keystone(H * np.hanning(128)[None, :, None], DF, LAM), 4096, axis=-1))[0]
    peak = r[30:98, :200].argmax(axis=1)
    assert np.ptp(peak) <= 1
    t, ws, f = (np.arange(128) - 63.5) / 400.0, np.hanning(128), DF * np.arange(K)
    c, q = (41.0, 20.0, 5.0), (40.0, 28.0, 0.0)
    w = [m[1] * t + 0.5 * m[2] * t ** 2 for m in (c, q)]
    direct = np.sum((ws * np.exp(2j * np.pi * (w[0] - w[1]) / LAM))[:, None] * np.hanning(K)
                    * np.exp(2j * np.pi * f[None] * (c[0] - q[0] + w[0] - w[1])[:, None] / C))
    assert abs(_cross(c, q, t, ws, K, DF, LAM) - direct) < 1e-3


def test_default_chain_is_unchanged_and_unsupported_modes_say_so():
    rng = np.random.default_rng(4)
    H, t = echo(40.0, 5.0, 0.0) + noise(rng), np.arange(128) / 400.0
    kw = dict(tone_spacing_hz=DF, slot_rate_hz=400.0, wavelength_m=LAM)
    d = detect_cpis(H, t, cfg=SrsDetectionConfig(cpi_slots=128, hop_slots=64), **kw)[0]
    assert all(x.fold_alts == () and x.accel_mps2 == 0.0 for x in d)
    with pytest.raises(ValueError):
        detect_cpis(H, t, cfg=SrsDetectionConfig(cpi_slots=128, migration="keystone"), **kw)
    with pytest.raises(NotImplementedError):
        detect_cpis(H, t, cfg=SrsDetectionConfig(cpi_slots=128, migration="search"), keep_maps=True, **kw)


def test_links_settle_the_fold_together():
    fold, v = 8.27, np.array([15.0, 1.0])
    G = np.array([[1.6, 0.4], [-0.3, 1.7], [1.1, -1.2], [0.2, 0.9]])
    true = G @ v
    first = true + np.array([fold, 0.0, -fold, 0.0])       # two links picked a neighbouring fold

    def det(r0):
        return SrsDetection(0.0, 30.0, r0, 20.0, 0.0, False, fold_alts=tuple((r0 + k * fold, -0.9) for k in (-2, -1, 1, 2)))
    y = MultiUeSrsSensor._joint_folds(G, first, [(None, det(r)) for r in first])
    assert np.allclose(y, true)
    assert FOLD_COST_PER_DB > 0 and SIGMA_RATE_MPS > 0


def test_site_rates_give_a_3d_velocity():
    from droneisac.tr38765 import site_rates
    from droneisac.tracker import Tracker
    origins = {"centre": np.array([0.0, 0.0, 25.0]), "a": np.array([500.0, 0.0, 25.0]), "b": np.array([250.0, 433.0, 25.0])}
    v, p0 = np.array([12.0, -9.0, 2.0]), np.array([220.0, 130.0, 100.0])
    out = {}
    for multi in (False, True):
        trk = Tracker(0.1, rate_update="per_link" if multi else "fused")
        for k in range(6):
            p = p0 + v * 0.1 * k
            sm = {s: [{"pos": p, "meas": [{"path_rate": float(2 * (p - o) @ v / np.linalg.norm(p - o))}]}]
                  for s, o in origins.items()}
            m = [{"pos": p, "cov": np.eye(3) * 0.25, "vel": None, "n_links": 1, "links": ["x"], "rates": []}]
            tr = trk.step(site_rates(m, sm, origins, 15.0) if multi else m, 0.1 * k)
        out[multi] = np.linalg.norm(tr[0].vel - v)
    assert out[True] < 1.0 and out[True] < out[False]
