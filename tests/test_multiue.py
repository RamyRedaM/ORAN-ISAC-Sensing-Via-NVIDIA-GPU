"""Multi-UE SRS traces, UE map, CFAR extents and multistatic SRS tracking."""
import numpy as np

from droneisac import e3trace as E
from droneisac.metrics import score_tracks
from droneisac.srs_multistatic import (MultiUeConfig, MultiUeSrsSensor, SyntheticCapture, export_observations,
                                       import_observations)
from droneisac.srs_sensing import SrsDetectionConfig


def test_multi_ue_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    _, tones = E.srs_pilot()
    H = [(rng.standard_normal((4, 6, tones.size)) + 1j * rng.standard_normal((4, 6, tones.size))).astype(np.complex64)
         for _ in range(3)]
    E.write_trace_multi(tmp_path / "t.trace", H, [dict(rnti=0x10 + k, start_sym=8 + k) for k in range(3)])
    tr = E.E3Trace(tmp_path / "t.trace", ue_map=None)
    assert len(tr) == 6 and len(tr.ues()) == 3
    for k in range(3):
        Hk = tr.read_csi(rnti=0x10 + k)[0]
        assert np.abs(Hk - H[k]).max() < 5e-3 * np.abs(H[k]).max()


def test_ue_map_follows_reattach(tmp_path):
    m = E.UeMap([E.Attach(0x4601, "001", 0, 5_000_000_000), E.Attach(0x4605, "001", 5_000_000_001, None),
                 E.Attach(0x4601, "002", 6_000_000_000, None)])
    m.write(tmp_path / "ue_map.csv")
    m2 = E.UeMap.read(tmp_path / "ue_map.csv")
    assert m2.imsi_at(0x4601, 1_000_000_000) == "001"
    assert m2.imsi_at(0x4605, 5_500_000_000) == "001"
    assert m2.imsi_at(0x4601, 7_000_000_000) == "002"     # the RNTI was reused by another UE


def test_cfar_extents_are_rate_then_path():
    c = SrsDetectionConfig()
    assert c.train_mps_m == (3.1, 48.9) and c.group_mps_m == (0.77, 6.1)


def test_scene_b_tracking_and_sdk_exchange(tmp_path):
    SyntheticCapture(duration_s=2.4, cfo_hz=(0, 0, 0, 0), phase_drift_hz=0, ta_jitter_ns=0,
                     rx_chain_drift_hz=0).write(tmp_path)
    cfg = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=128))
    sen = MultiUeSrsSensor(tmp_path / "network.json", cfg)
    times, est, _, per = sen.run(tmp_path / "srs_iq.trace")
    tg = E.load_targets(tmp_path / "world.json")
    r = score_tracks(est, [np.concatenate([f(t) for _, f in tg]) for t in times])
    assert r["target_tracked"] >= 0.8 and r["false_per_frame"] <= 0.3
    export_observations(per, tmp_path / "obs.json", cfg=cfg.detection)
    back = import_observations(tmp_path / "obs.json", tmp_path / "network.json")
    assert [len(b.dets) for b in back] == [len(p.dets) for p in per]
    assert abs(back[0].dets[0].excess_path_m - per[0].dets[0].excess_path_m) < 1e-6
