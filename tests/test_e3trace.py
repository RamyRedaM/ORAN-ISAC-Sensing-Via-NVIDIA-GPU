"""E3 replay trace I/O and the uplink SRS sensing chain."""
import json

import numpy as np

from droneisac import e3trace
from droneisac.metrics import score_detections, score_tracks
from droneisac.srs_sensing import (C, SrsDetectionConfig, SyntheticSrsScene, detect_cpis,
                                   doppler_band_stop, spatial_null)


def test_struct_sizes_match_replay_format():
    assert e3trace.FILE_HDR.size == 16 and e3trace.REC_HDR.size == 8
    assert e3trace.SLOT_FMT.size == 32 and e3trace.UE_FMT.size == 74


def test_srs_pilot_matches_dataset_numerology():
    x, tones = e3trace.srs_pilot(config_idx=61, sequence_id=40, comb_size=2)
    assert tones.size == 1632 and tones[0] == 0 and tones[1] == 2      # 272 PRB, comb 2
    assert np.allclose(np.abs(x), 1.0)


def test_trace_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    H = (rng.standard_normal((4, 6, 1632)) + 1j * rng.standard_normal((4, 6, 1632))).astype(np.complex64)
    p = tmp_path / "t.trace"
    assert e3trace.write_trace(p, H, n_sym_buf=6) == 6
    raw = p.read_bytes()
    assert raw[:4] == b"E3RT"
    with e3trace.E3Trace(p) as tr:
        assert len(tr) == 6 and tr.rntis() == [0x4601]
        rec = tr.record(0)
        assert rec.iq_len == 314_496 and rec.n_sym == 6            # dataset blob size
        H2, t, _, ue = tr.read_csi()
    assert H2.shape == H.shape and ue["comb_size"] == 2
    assert np.linalg.norm(H2 - H) / np.linalg.norm(H) < 1e-3       # fp16 storage
    assert np.allclose(np.diff(t), 1 / 400.0)


def test_band_stop_and_spatial_null():
    n = np.arange(128)
    static = np.ones((4, 128, 8))
    slow = np.exp(2j * np.pi * 0.3 / 400 * n)[None, :, None] * np.ones((4, 1, 8))
    fast = np.exp(2j * np.pi * 60 / 400 * n)[None, :, None] * np.ones((4, 1, 8))
    out = doppler_band_stop(static + slow + fast, 400.0, 0.78)
    assert np.linalg.norm(out - fast) / np.linalg.norm(fast) < 0.1
    sig = np.array([1, 1j, -1, -1j])
    Hs = sig[:, None, None] * np.ones((1, 16, 8))
    assert np.abs(spatial_null(Hs, Hs.mean(axis=1), 1)).max() < 1e-9


def test_synthetic_srs_link_detects_drone():
    sc = SyntheticSrsScene(n_slots=256, spacing_m=C / sc_fc() / 2, n_rx=(1, 4), rx_chain_drift_hz=0.0)
    H, t = sc.generate()
    dets, times, _ = detect_cpis(H, t, tone_spacing_hz=60e3, slot_rate_hz=400, wavelength_m=sc.wavelength,
                                 cfg=SrsDetectionConfig(), array=(1, 4, sc.spacing_m, 0.0))
    s = score_detections(dets, lambda tc: [sc.truth[int(round(tc * 400))][1:3]], times)
    assert s["detection_probability"] == 1.0 and s["false_alarms_per_cpi"] == 0.0
    truth_az = sc.truth[64][3]
    assert abs(dets[0].az_deg - truth_az) < 6.0


def sc_fc():
    return 3.625e9


def test_score_tracks_sdk_definitions():
    tru = [np.array([[0, 0, 10.0]]), np.array([[0, 0, 10.0]])]
    est = [np.array([[1, 0, 10.0], [50, 0, 10]]), np.zeros((0, 3))]
    s = score_tracks(est, tru)
    assert s["target_tracked"] == 0.5 and s["false_per_frame"] == 0.5
    assert abs(s["horizontal_rmse_m"] - 1.0) < 1e-9


def test_load_network(tmp_path):
    net = {"nodes": [{"name": "ue_0", "pose": {"position": [0, 10, 1.5]}},
                     {"name": "bs", "pose": {"position": [0, 0, 1.2], "yaw_pitch_roll_deg": [90, 0, 0]},
                      "array": {"n_rows": 2, "n_cols": 2, "horizontal_spacing_m": 0.145}}],
           "links": [{"tx": "ue_0", "rx": "bs", "carrier_frequency_ghz": 3.625, "n_slots": 256}],
           "nr": {"slot_rate_hz": 400.0}}
    p = tmp_path / "network.json"
    p.write_text(json.dumps(net))
    links, nr = e3trace.load_network(p)
    assert links[0].n_cols == 2 and abs(links[0].baseline_m - 10.0045) < 1e-3 and nr["slot_rate_hz"] == 400.0



def test_range_window_covers_unambiguous_path():
    from droneisac.config import NRConfig
    cfg = NRConfig()
    assert abs(cfg.max_path_kept_m - 299792458.0 / cfg.delta_f) < cfg.path_bin   # 5 km path, 2.5 km monostatic
    assert NRConfig(max_path_m=4000.0).max_path_kept_m < 4010.0
