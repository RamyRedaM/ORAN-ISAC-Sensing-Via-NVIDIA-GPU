import numpy as np

from droneisac import backend as B
from droneisac.config import NRConfig, Link, TxBeam
from droneisac.fronthaul import FronthaulCfg, fronthaul_tap, transport_bits_per_cpi
from droneisac.senf import make_site, SenFC, SensingEntity, NEF
from droneisac.scenario import demo_targets, demo_clutter


def test_bfp_error_scales_with_width():
    rng = np.random.default_rng(0)
    H = (rng.standard_normal((2, 4, 120)) + 1j * rng.standard_normal((2, 4, 120))).astype(np.complex64)
    H = B.asarray(H)
    e = {}
    for w in (12, 9, 7):
        y = B.to_cpu(fronthaul_tap(H, FronthaulCfg(iq_width=w)))
        e[w] = np.mean(np.abs(y - B.to_cpu(H)) ** 2) / np.mean(np.abs(B.to_cpu(H)) ** 2)
    assert e[12] < e[9] < e[7]
    assert 10 * np.log10(e[9]) < -35
    assert transport_bits_per_cpi(32, 128, 1638, FronthaulCfg(9)) < transport_bits_per_cpi(32, 128, 1638, FronthaulCfg(None))


def test_cosited_sensing_ru_is_monostatic():
    s = make_site("A", (0, 0, 25), 30)
    lk = Link(s.access_ru, s.sensing_ru)
    assert lk.monostatic and s.sensing_ru.rx_only and lk.baseline < 3


def test_tx_beam_gain():
    b = TxBeam(30, 10, 30, 15)
    u_on = np.array([np.cos(np.deg2rad(10)) * np.cos(np.deg2rad(30)), np.cos(np.deg2rad(10)) * np.sin(np.deg2rad(30)),
                     np.sin(np.deg2rad(10))])
    assert 10 * np.log10(b.gain(u_on)[0]) > 18
    assert b.gain(np.array([1.0, -1.0, 0]) / np.sqrt(2))[0] < b.gain(u_on)[0] / 100


def test_senfc_authorization_and_links():
    sites = [make_site("A", (0, 0, 25), 30), make_site("B", (600, 0, 25), 150), make_site("C", (300, 520, 25), 270)]
    fc = SenFC(sites, trusted_afs=["ops"])
    req = {"af_id": "app", "target_types": ["uav"], "area_center": (300, 200), "area_radius_m": 150}
    ok, why = fc.handle_request(req, via_nef=False)
    assert not ok
    ok, conf = fc.handle_request(req, via_nef=True)
    assert ok and len(conf.links) == 3
    illum = fc.sessions[conf.session_id]["illum"]
    assert all(tx == illum for tx, _ in conf.links)
    # each SenE runs only the links it receives
    e = SensingEntity(sites[0], NRConfig(), (demo_targets(), demo_clutter()), None, None)
    e.configure(conf, fc.ru_by_name(), fc.sites)
    assert [lk.rx.site for lk in e.links] == ["A"]


def test_nef_coarsens_for_untrusted():
    nef = NEF(trusted_afs=["ops"])
    res = {"session_id": "S1", "t": 0.0, "objects": [
        {"object_id": 1, "position_m": [301.3, 198.7, 61.2], "velocity_mps": [1, 0, 0], "class": "multirotor"},
        {"object_id": 2, "position_m": [900.0, 900.0, 50.0], "velocity_mps": [0, 0, 0], "class": "bird"}]}
    out = nef.expose(res, {"af_id": "app", "area_center": (300, 200), "area_radius_m": 100, "accuracy_m": 20})
    assert len(out["objects"]) == 1
    assert out["objects"][0]["position_m"] == [300.0, 200.0, 60.0]
