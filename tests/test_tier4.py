"""Tier 4: Rel-19 target channel, TR 38.765 profile and scorecard, measurement levels C and D,
TS 23.137 procedures, security and privacy."""
import time

import numpy as np
import pytest

from droneisac import isac_channel as IC
from droneisac import tr38765 as T
from droneisac.measurement_levels import KMH, LevelC, LevelD, level_sizes
from droneisac.senf import make_site
from droneisac.sensing_security import (AuthError, AuthorizationServer, ExclusionZone, ResultStore, apply_exclusion,
                                        area_allowed)
from droneisac.sensing_service import SensingArea, SensingFunction, SensingQoS, SensingRequest, SiteCapability


# --------------------------------------------------------------------------- 4.2 Rel-19 target channel
def test_uma_av_los_probability_and_pathloss():
    assert IC.uma_av_los_probability(500.0, 150.0) == 1.0                    # above 100 m: always LOS
    p = IC.uma_av_los_probability(np.array([10.0, 200.0, 2000.0]), 50.0)
    assert p[0] == 1.0 and 0 < p[2] < p[1] < 1.0                               # falls with distance
    assert IC.uma_av_los_probability(1000.0, 90.0) > IC.uma_av_los_probability(1000.0, 30.0)
    pl = IC.uma_av_pathloss_db(300.0, 400.0, 100.0, 4e9, los=True)
    assert pl == pytest.approx(28.0 + 22 * np.log10(400.0) + 20 * np.log10(4.0))
    assert IC.uma_av_pathloss_db(300.0, 400.0, 60.0, 4e9, los=False) > IC.uma_av_pathloss_db(300.0, 400.0, 60.0, 4e9, los=True)
    assert IC.uma_av_shadow_sigma_db(100.0, True) == pytest.approx(4.64 * np.exp(-0.66))
    assert IC.uma_av_shadow_sigma_db(100.0, False) == 6.0


def test_rcs_model1_statistics():
    rng = np.random.default_rng(0)
    x = np.array([IC.rcs_model1_dbsm(rng) for _ in range(20000)])
    assert x.mean() == pytest.approx(-12.81, abs=0.1) and x.std() == pytest.approx(3.74, abs=0.1)
    assert IC.rcs_model1_dbsm(np.random.default_rng(1), np.pi) < IC.rcs_model1_dbsm(np.random.default_rng(1), 0.0)


def test_monostatic_legs_share_one_draw_and_free_space_is_neutral():
    ch = IC.Rel19TargetChannel(4e9, np.random.default_rng(3))
    gnb, tgt = np.array([0, 0, 25.0]), np.array([150.0, 80.0, 200.0])
    f = ch.power_factor("site", gnb, "site", gnb, tgt)
    one = ch.excess_loss_db("site", gnb, tgt)
    assert f == pytest.approx(10 ** (-2 * one / 10))                           # two legs, one LOS / SF state
    assert len(ch._legs) == 1


def test_library_targets_keep_the_free_space_channel():
    from droneisac.scenario import demo_targets
    assert all(not hasattr(t, "link_power_factor") for t in demo_targets())


# --------------------------------------------------------------------------- 4.1 profile and scorecard
def test_drop_follows_the_profile():
    p = T.Profile()
    tg = T.drop(np.random.default_rng(0), p, 1.0)
    pos = np.array([t.position(1.0)[0] for t in tg])
    assert len(tg) == 15
    assert np.all((pos[:, 2] >= 25) & (pos[:, 2] <= 300))
    sect = [T._sector_of(q[:2], p) for q in pos]
    assert sorted(sect) == [0] * 5 + [1] * 5 + [2] * 5
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(15) * 1e9
    assert d.min() >= 10.0
    v = np.array([t.velocity(1.0)[0] for t in tg])
    assert np.all(np.linalg.norm(v[:, :2], axis=1) <= 50.0 + 1e-6) and np.allclose(v[:, 2], 0, atol=1e-6)
    assert all(-30 < t.channel.rcs_dbsm < 5 for t in tg)


def test_metrics_follow_tr38765_definitions():
    est = np.array([[0, 0, 100.0], [50, 0, 100.0], [500, 500, 100.0]])
    tru = np.array([[1, 0, 100.0], [49, 1, 102.0], [200, 0, 100.0]])
    pairs = T.associate(est, tru, 20.0)
    assert sorted(pairs) == [(0, 0), (1, 1)]
    a = T.DropScore(3, 3, 2, [1.0, 1.4], [0.0, 2.0], [0.1, 0.3])
    b = T.DropScore(5, 0, 0)
    sc = T.scorecard([a, b], [False, True, False, False])
    assert sc["missed_detection"] == pytest.approx(np.mean([1 / 3, 1.0]))     # averaged over drops with targets
    assert sc["false_alarm_type2"] == pytest.approx(1 / 3)                      # only drops with detections
    assert sc["false_alarm_type1"] == pytest.approx(0.25)                       # target-free drops with any hit
    assert sc["vertical_error_p90_m"] == pytest.approx(np.percentile([0.0, 2.0], 90))


# --------------------------------------------------------------------------- 4.3 levels C and D
def test_level_c_quantisation_steps():
    c = LevelC()
    assert c.path_step_m == pytest.approx(299792458.0 / (480e3 * 4096) * 4)
    d = {"path": 123.456, "path_rate": 7.77, "mono": True, "u": np.array([0.6, 0.0, 0.8]), "snr_db": 13.26}
    q = c.quantize(d)
    assert abs(q["path"] - d["path"]) <= c.path_step_m / 2
    assert abs(q["path_rate"] - d["path_rate"]) <= KMH + 1e-9                    # 1 km/h of radial velocity, x2 path
    assert np.degrees(np.arccos(np.clip(q["u"] @ d["u"], -1, 1))) <= 0.1
    assert q["snr_db"] == 13.5


def test_level_d_round_trip_and_sizes():
    D = LevelD()
    rng = np.random.default_rng(1)
    for _ in range(500):
        p = np.r_[rng.uniform(-5000, 5000, 2), rng.uniform(0, 300)]
        v = rng.uniform(-50, 50, 3)
        q, w = D.quantize(p, v)
        assert np.linalg.norm(q[:2] - p[:2]) < 1.5 and abs(q[2] - p[2]) <= 0.5 + 1e-9
        assert np.linalg.norm(w - v) < 0.7
    s = level_sizes(32, 128, 1638, 300, n_paths=10, n_objects=5)
    assert s["A_bits"] > s["B_bits"] > s["C_bits"] > s["D_bits"]
    assert D.bits_per_object == 16 + 64 + 33


def test_level_c_reports_keep_tracking_accuracy():
    from pathlib import Path
    from droneisac.regression import replay_three_site
    rec = Path(__file__).resolve().parents[1] / "results" / "baseline" / "v0.8.0" / "three_site_reports.pickle.gz"
    a = replay_three_site(rec)
    b = replay_three_site(rec, report_transform=LevelC().quantize)
    rms = lambda r: float(np.sqrt(np.mean([t["rmse_m"] ** 2 for t in r["targets"].values()])))   # noqa: E731
    assert rms(b) <= 1.10 * rms(a)
    assert all(b["targets"][k]["coverage"] == a["targets"][k]["coverage"] for k in a["targets"])
    assert b["false_tracks_per_frame"] <= a["false_tracks_per_frame"]


# --------------------------------------------------------------------------- 4.5 security and privacy
def test_tokens():
    a = AuthorizationServer()
    tok = a.issue("city-app", area={"center": [250, 250], "radius_m": 300})
    c = a.verify(tok, "city-app")
    assert area_allowed(c, (250, 250), 120) and not area_allowed(c, (900, 900), 50)
    for bad, af in ((tok[:-3] + "AAA", "city-app"), (tok, "other-af"), ("x.y", "city-app")):
        with pytest.raises(AuthError):
            a.verify(bad, af)
    with pytest.raises(AuthError):
        a.verify(a.issue("city-app", lifetime_s=1, now=time.time() - 10), "city-app")
    with pytest.raises(AuthError):
        a.verify(a.issue("city-app", scopes=("sensing:vehicle",)), "city-app")
    with pytest.raises(AuthError):
        AuthorizationServer().verify(tok, "city-app")                           # another server's key


def test_sealed_link():
    pytest.importorskip("cryptography")
    from droneisac.sensing_security import SealedLink
    tx = SealedLink(entity="A")
    rx = SealedLink(tx.key, entity="A")
    msg = {"link": "A->A", "detections": [{"path": 312.25, "u": np.array([0.6, 0.0, 0.8])}]}
    blob = tx.seal(msg)
    assert b"312.25" not in blob and b"A->A" not in blob                       # nothing in plaintext
    assert rx.open(blob)["detections"][0]["path"] == 312.25
    with pytest.raises(AuthError):
        rx.open(blob)                                                           # replay
    b2 = bytearray(tx.seal(msg))
    b2[-1] ^= 1
    with pytest.raises(AuthError):
        rx.open(bytes(b2))                                                      # tampered
    with pytest.raises(AuthError):
        SealedLink(tx.key, entity="B").open(tx.seal(msg))                       # bound to its entity


def test_exclusion_and_retention():
    z = ExclusionZone((100, 100), 50, name="hospital")
    objs = [{"position_m": [110, 90, 40]}, {"position_m": [400, 0, 40]}]
    assert apply_exclusion(objs, [z]) == [objs[1]]
    st = ResultStore(retention_s=10)
    for t in range(30):
        st.add({"t": t}, float(t))
    assert len(st) == 11 and st.oldest() == 19.0


# --------------------------------------------------------------------------- 4.4 TS 23.137 procedures
def _function(**kw):
    sites = [make_site("A", (0, 0, 25), 30), make_site("B", (600, 0, 25), 150), make_site("C", (300, 520, 25), 270)]
    caps = {"A": SiteCapability(1.0, 0.5, 0.05, 0.0), "B": SiteCapability(1.0, 0.5, 0.05, 0.0),
            "C": SiteCapability(1.0, 0.5, 0.05, 0.0, load=0.95)}
    return SensingFunction(sites, caps, trusted_afs=["cuas-ops"], **kw)


def test_request_selection_and_refusals():
    sf = _function()
    area = SensingArea((300, 200), 250, (25, 300))
    ok, m = sf.request(SensingRequest("R1", "cuas-ops", area), via_nef=False)
    assert ok and m.measurement_id.startswith("SM-") and "C" not in m.entities   # C has no resources left
    assert m.config.links and all(not ru.startswith("C") for link in m.config.links for ru in link)
    ok, why = sf.request(SensingRequest("R2", "city-app", area), via_nef=False)
    assert not ok and "NEF" in why
    ok, why = sf.request(SensingRequest("R3", "cuas-ops", area, SensingQoS(position_accuracy_m=0.1)), via_nef=False)
    assert not ok and "position accuracy" in why
    ok, why = sf.request(SensingRequest("R4", "cuas-ops", area, time_window=(0, 10)), via_nef=False, now=20)
    assert not ok and "time window" in why
    ok, why = sf.request(SensingRequest("R5", "cuas-ops", SensingArea((9000, 9000), 50)), via_nef=False)
    assert not ok and "covers" in why
    assert SensingArea((0, 0), 10).geodetic()["shape"].startswith("ellipsoid point")


def test_token_required_when_configured():
    auth = AuthorizationServer()
    sf = _function(auth=auth)
    area = SensingArea((300, 200), 100)
    assert not sf.request(SensingRequest("R1", "city-app", area), via_nef=True)[0]
    tok = auth.issue("city-app", area={"center": [300, 200], "radius_m": 150})
    assert sf.request(SensingRequest("R2", "city-app", area, token=tok), via_nef=True)[0]
    far = SensingArea((300, 500), 100)
    ok, why = sf.request(SensingRequest("R3", "city-app", far, token=tok), via_nef=True)
    assert not ok and "area" in why


def test_modify_fulfilment_and_exposure():
    sf = _function(exclusion=[ExclusionZone((320, 210), 15, name="school")])
    ok, m = sf.request(SensingRequest("R1", "cuas-ops", SensingArea((300, 200), 250)), via_nef=False)
    mid = m.measurement_id
    ok, m2 = sf.modify(mid, now=3.0, area=SensingArea((150, 100), 120))
    assert ok and m2.version == 2 and m2.effective_from_s == 3.0 and m2.history[0]["until_s"] == 3.0
    assert not sf.modify("SM-999999", 1.0)[0]
    res = {"session_id": m2.config.session_id, "t": 3.1, "objects": [
        {"object_id": 1, "position_m": [150, 100, 60], "velocity_mps": [1, 0, 0], "class": "multirotor", "position_sigma_m": 0.8},
        {"object_id": 2, "position_m": [320, 210, 60], "velocity_mps": [0, 0, 0], "class": "multirotor", "position_sigma_m": 0.5}]}
    f1 = sf.fulfilment(mid, res, 3.1)
    f2 = sf.fulfilment(mid, dict(res, t=3.2), 3.2)
    assert f1["objects_in_area"] == 1 and f1["position_accuracy_met"] and f2["reporting_interval_met"]
    out = sf.expose(mid, res, 3.1)
    assert [o["object_id"] for o in out["objects"]] == [1]                      # outside the new area / in a zone: gone
    assert sf.release(mid) and not sf.release(mid)
