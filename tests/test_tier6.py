"""Tier 6, release v0.14.0: micro-Doppler-aware detection (6.1), rotor-rate fix (6.3), track-before-detect (6.5)."""
import numpy as np

from droneisac.micro_doppler_raw import body_tone, fit_rotor_rate, sample_times, slot_samples
from droneisac.micro_motion import MicroMotion
from droneisac.srs_multistatic import MultiUeConfig
from droneisac.srs_sensing import SrsDetectionConfig, merge_lines, snapshot_corr
from droneisac.tbd import LinkTbd, TbdConfig, calibrate_threshold, spread
from droneisac.tracker import Tracker

LAM, TX, RX = 3e8 / 3.625e9, (-11.0, 49.0, 1.4), (19.5, 42.0, 1.2)


# ----------------------------------------------------------------------------------------------- 6.3
def _quad(rps, spd=3.0, seed=7, phase=0.7):
    times = sample_times(40)
    mm = MicroMotion("multirotor", speed_mps=spd, rotor_rps=rps, phase=phase)
    x = slot_samples(lambda t: np.array([spd * t, 40.0, 8.0]), mm, TX, RX, times, LAM, snr_db=40, seed=seed)
    return x, times


def test_body_tone_finds_the_body_doppler():
    times = sample_times(40)
    x = slot_samples(lambda t: np.array([3.0 * t, 40.0, 8.0]), None, TX, RX, times, LAM, snr_db=40, seed=1)
    p0, p1 = np.array([0.0, 40.0, 8.0]), np.array([0.03, 40.0, 8.0])
    path = lambda p: np.linalg.norm(p - TX) + np.linalg.norm(p - RX)  # noqa: E731
    fd = -(path(p1) - path(p0)) / 0.01 / LAM
    assert abs(body_tone(x, times) - fd) < 2.0


def test_rotor_rate_resolves_the_400_hz_mirror_pair():
    # 60 and 140 rev/s: blade-pass rates 120 and 280 Hz mirror each other about 400 Hz (one uplink slot per 2.5 ms)
    for rps in (60.0, 140.0):
        x, times = _quad(rps)
        rate, tip, explained = fit_rotor_rate(x, times)
        assert abs(rate - rps) / rps <= 0.1, (rps, rate)
        assert explained > 0.9


# ----------------------------------------------------------------------------------------------- 6.1
class _Cfg:
    md_path_m = 1.6
    md_corr_min = 0.8


def test_lines_from_one_direction_merge_and_other_directions_stay():
    a = np.array([1, 1j, -1, -1j], complex)
    b = np.array([1, -1, 1, -1], complex)                    # orthogonal to a
    excess = np.arange(10) * 1.2
    snaps = {(5, 3): a, (2, 3): 0.3 * a * np.exp(0.4j), (8, 4): 0.2 * b, (1, 8): a}
    md = merge_lines([(5, 3), (2, 3), (8, 4), (1, 8)], excess, lambda i, j: snaps[(i, j)], _Cfg)
    assert md == {(5, 3): [(2, 3)], (8, 4): [], (1, 8): []}   # same path + same direction: a line of (5, 3)
    assert snapshot_corr(a, b) < 1e-9


def test_merge_off_keeps_every_peak():
    class Off:
        md_path_m = None
    assert merge_lines([(0, 0), (1, 0)], np.arange(3.0), lambda i, j: np.ones(4), Off) == {(0, 0): [], (1, 0): []}


def test_defaults():
    assert SrsDetectionConfig().md_path_m is not None          # 6.1 on by default
    assert MultiUeConfig().tbd is None                         # 6.5 opt-in


# ----------------------------------------------------------------------------------------------- 6.5
def _maps(n, shape=(64, 80), target=True, amp=6.0, seed=3):
    rng = np.random.default_rng(seed)
    rate = np.linspace(-10, 10, shape[0])
    excess = np.arange(shape[1]) * 1.2
    out, path = [], 20.0
    i_t = int(np.argmin(abs(rate - 5.0)))
    for _ in range(n):
        z = rng.exponential(1.0, shape)
        if target:
            j = int(np.argmin(abs(excess - path)))
            z[i_t, j] += amp                                     # about 8.5 dB a CPI: CFAR at 1e-10 (14 dB) never fires
        out.append(z)
        path += rate[i_t] * 0.16
    return out, rate, excess, i_t


def test_tbd_declares_a_weak_mover_that_follows_its_own_rate():
    maps, rate, excess, i_t = _maps(25)
    tb = LinkTbd(TbdConfig(calib_maps=150))
    hits = 0
    path = 20.0
    for k, z in enumerate(maps):
        decl = tb.update(z, rate, excess, 0.16 * k, dt=0.16)
        if any(abs(excess[j] - path) <= 2.5 and abs(rate[i] - rate[i_t]) <= 1.0 for i, j, _ in decl):
            hits += 1
        path += rate[i_t] * 0.16
    assert hits >= 12


def test_tbd_false_declarations_on_noise_stay_near_the_design_rate():
    maps, rate, excess, _ = _maps(60, target=False)
    cfg = TbdConfig(calib_maps=150)
    tb = LinkTbd(cfg)
    n = sum(len(tb.update(z, rate, excess, 0.16 * k, dt=0.16)) for k, z in enumerate(maps))
    assert n <= 4 * cfg.pfa_map * 60 + 2


def test_tbd_leaves_cfar_targets_and_their_sidelobes_alone():
    maps, rate, excess, i_t = _maps(20, amp=60.0)            # a strong target the CFAR reports
    tb = LinkTbd(TbdConfig(calib_maps=100))
    path = 20.0
    for k, z in enumerate(maps):
        j = int(np.argmin(abs(excess - path)))
        decl = tb.update(z, rate, excess, 0.16 * k, dt=0.16, cfar_cells=[(i_t, j)])
        assert not any(abs(excess[jj] - path) <= 7.5 for _, jj, _ in decl)
        path += rate[i_t] * 0.16


def test_calibration_and_spread():
    rate = np.linspace(-10, 10, 32)
    thr = calibrate_threshold((32, 40), rate, 0.16, 1.2, TbdConfig(calib_maps=60))
    assert 5.0 < thr < 60.0
    z = np.random.default_rng(1).exponential(1.0, (64, 64))
    assert 0.8 < spread(z) < 1.1                               # exponential: normalised variance 1 (tail cut)


def test_tbd_measurement_needs_m_of_n_hits_to_confirm():
    def meas(tbd):
        return {"pos": np.array([0.0, 0.0, 10.0]), "cov": np.eye(3), "n_links": 4, "kinds": ["srs"],
                **({"tbd": True} if tbd else {})}
    trk = Tracker(0.16, confirm_links=3, birth_min_links=3)
    assert len(trk.step([meas(False)], 0.0)) == 1                 # CFAR: links alone confirm at birth
    trk = Tracker(0.16, confirm_links=3, birth_min_links=3)
    assert [len(trk.step([meas(True)], 0.16 * k)) for k in range(3)] == [0, 0, 1]   # TBD: 3 hits first
