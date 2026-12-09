"""Small library functions that no other test or audit check reached (function-level audit, v0.11.1)."""
import sys
import types

import numpy as np
import pytest

from droneisac import backend as B
from droneisac.classify import DroneClassifier
from droneisac.config import NRConfig
from droneisac.fuse_detect import link_profile
from droneisac.srs_sensing import _smooth_reference


def test_doppler_axis_is_centred_with_one_bin_per_cpi():
    cfg = NRConfig()
    f = cfg.doppler_axis
    m = cfg.n_slow
    assert f.size == m and f[m // 2] == 0.0
    assert np.allclose(np.diff(f), 1.0 / (m * cfg.pri))


def test_smooth_reference_keeps_carrier_offset_and_removes_target_doppler():
    S, w = 256, 16
    n = np.arange(S)
    cfo = np.exp(1j * 2 * np.pi * 0.01 * n)                       # slow common offset
    ref = np.stack([cfo, 2 * cfo])
    out = _smooth_reference(ref, w)
    assert np.allclose(out, ref, atol=1e-9)                        # a pure offset passes unchanged
    tgt = 0.3 * np.exp(1j * 2 * np.pi * 0.25 * n)                  # fast target Doppler leaking into the reference
    out2 = _smooth_reference(ref + tgt[None, :], w)
    mid = slice(w, S - w)
    leak_in = np.abs(np.vdot(tgt[mid], (ref + tgt)[0, mid]))
    leak_out = np.abs(np.vdot(tgt[mid], out2[0, mid]))
    assert leak_out < 0.1 * leak_in


def test_link_profile_finds_the_moving_peak_and_ignores_the_notch():
    rng = np.random.default_rng(0)
    rate = np.linspace(-20, 20, 81)
    P = rng.exponential(1.0, (81, 50))
    P[40, :] = 1e6                                                 # zero-rate clutter, inside the notch
    P[60, 17] = 1e4                                                # target at +10 m/s, range bin 17
    z, r = link_profile(P, rate, notch_mps=1.0)
    assert z.shape == (50,) and r.shape == (50,)
    assert int(np.argmax(z)) == 17 and r[17] == pytest.approx(rate[60])
    assert np.all(np.abs(r) >= 1.0)


def test_drone_classifier_round_trip(tmp_path):
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0, 1, (40, 4)), rng.normal(4, 1, (40, 4))])
    y = np.array(["bird"] * 40 + ["multirotor"] * 40)
    clf = DroneClassifier().fit(X, y)
    clf.model.set_params(n_jobs=1)
    lab, p = clf.predict(np.full(4, 4.0))
    assert lab == "multirotor" and 0.5 < p <= 1.0
    clf.save(tmp_path / "m.pickle")
    again = DroneClassifier.load(tmp_path / "m.pickle")
    assert again.predict(np.full(4, 4.0)) == (lab, p)


def test_backend_reports_cpu_without_cupy():
    if "cupy" not in sys.modules:
        assert B.on_gpu() is False


def test_fetch_checkpoint_checks_the_hash(tmp_path, monkeypatch):
    from droneisac import neural_mti_drone as N
    ck = tmp_path / "neural_mti_drone.pt"
    ck.write_bytes(b"weights")
    fake = types.ModuleType("huggingface_hub")
    fake.hf_hub_download = lambda **kw: str(ck)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    assert N.fetch_checkpoint(N.sha256_of(ck)) == ck
    with pytest.raises(ValueError):
        N.fetch_checkpoint("0" * 64)


def test_tracker_hybrid_rate_mode_runs_and_keeps_coverage():
    from pathlib import Path
    from droneisac import tracker as T
    from droneisac.regression import replay_three_site
    rec = Path(__file__).resolve().parents[1] / "results" / "baseline" / "v0.8.0" / "three_site_reports.pickle.gz"
    calls = {"n": 0}
    orig = T.Tracker._fused_vel_update

    def counted(self, tr, vz):
        calls["n"] += 1
        return orig(self, tr, vz)
    T.Tracker._fused_vel_update = counted
    try:
        hyb = replay_three_site(rec, rate_update="hybrid")
    finally:
        T.Tracker._fused_vel_update = orig
    fused = replay_three_site(rec, rate_update="fused")
    assert calls["n"] > 0                                          # the consistent-rates branch is taken
    for name, r in hyb["targets"].items():
        assert r["coverage"] >= fused["targets"][name]["coverage"]
        assert np.isfinite(r["rmse_m"])
    assert hyb["false_tracks_per_frame"] <= fused["false_tracks_per_frame"]


def test_save_and_load_reports_round_trip(tmp_path):
    from droneisac.regression import load_reports, save_reports
    frames = [{"t0": 0.0, "site": "A", "reports": [{"r": 1.0}]}]
    save_reports(tmp_path / "r.pickle.gz", frames, {"A": (0, 0, 25)}, [0.05])
    assert load_reports(tmp_path / "r.pickle.gz") == {"frames": frames, "links": {"A": (0, 0, 25)}, "times": [0.05]}


def test_uplane_prb_bytes_and_cpu_packet_source(tmp_path):
    from droneisac import oran_fh as F
    assert F.UPlaneCfg(iq_width=9).prb_bytes() == 27 + 1           # 24 x 9 bits + BFP exponent byte
    assert F.UPlaneCfg(iq_width=16, comp_meth=0).prb_bytes() == 48
    with pytest.raises(ValueError):
        F.CpuPacketSource()
    with pytest.raises(ValueError):
        F.CpuPacketSource(pcap="a", iface="b")
    pk = [bytes([i]) * 64 for i in range(5)]
    F.write_pcap(tmp_path / "x.pcap", pk)
    got = list(F.CpuPacketSource(pcap=str(tmp_path / "x.pcap")).batches(batch=2))
    assert [len(b) for b in got] == [2, 2, 1] and sum(got, []) == pk


def test_camera_class_of():
    from droneisac.camera_fusion import camera_class_of
    assert camera_class_of(types.SimpleNamespace(camera=None)) is None
    assert camera_class_of(types.SimpleNamespace(camera={"class_name": "person"})) == "person"


def test_model_card_command(tmp_path):
    import json
    import subprocess
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    ck = tmp_path / "ck.pt"
    ck.write_bytes(b"x")
    (tmp_path / "m.json").write_text(json.dumps({"TCR gain at 200 m (dB)": 3.1}))
    subprocess.run([sys.executable, str(root / "scripts" / "neural_mti_drone.py"), "card", "--checkpoint", str(ck),
                    "--metrics", str(tmp_path / "m.json"), "--out", str(tmp_path / "card")], check=True)
    from droneisac.neural_mti_drone import sha256_of
    card = (tmp_path / "card" / "README.md").read_text()
    assert sha256_of(ck) in card and "TCR gain at 200 m (dB) | 3.1" in card
    assert (tmp_path / "card" / "checkpoint.sha256").read_text().strip() == sha256_of(ck)
