"""The dApp: SrsDappCore on a replayed multi-UE trace, and the Triton model through a stand-in pb_utils."""
import json
import sys
import types

import numpy as np

from droneisac import e3trace as E
from droneisac.dapp_core import SrsDappCore, replay_trace, ue_params_row
from droneisac.metrics import score_tracks
from droneisac.srs_multistatic import SyntheticCapture


def _capture(tmp_path):
    SyntheticCapture(duration_s=2.4, cfo_hz=(0, 0, 0, 0), phase_drift_hz=0, ta_jitter_ns=0, rx_chain_drift_hz=0).write(tmp_path)
    return tmp_path


def test_core_tracks_replayed_trace(tmp_path):
    d = _capture(tmp_path)
    core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu")
    maps, frames, slot_ms = replay_trace(core, d / "srs_iq.trace")
    assert len(maps) == 4 * len(frames) and len(frames) >= 6
    m = maps[0][0]
    assert m["imsi"] and m["observations"]["observations"] is not None and m["shape"] == list(maps[0][1].shape)
    tg = E.load_targets(d / "world.json")
    est = [np.array([t["position_m"] for t in f["tracks"]]).reshape(-1, 3) for f in frames]
    r = score_tracks(est, [np.concatenate([g(f["time_s"]) for _, g in tg]) for f in frames])
    assert r["target_tracked"] >= 0.8 and r["false_per_frame"] <= 0.3


def _fake_pb_utils():
    pb = types.ModuleType("triton_python_backend_utils")

    class Tensor:
        def __init__(self, name, a):
            self.name, self.a = name, np.asarray(a)

        def as_numpy(self):
            return self.a

    class InferenceResponse:
        def __init__(self, output_tensors):
            self.out = {t.name: t.a for t in output_tensors}

    class Logger:
        log_info = log_error = staticmethod(lambda *_: None)

    pb.Tensor, pb.InferenceResponse, pb.Logger = Tensor, InferenceResponse, Logger
    pb.get_input_tensor_by_name = lambda req, n: req[n]
    return pb


def test_triton_model_contract(tmp_path, monkeypatch):
    d = _capture(tmp_path)
    pb = _fake_pb_utils()
    monkeypatch.setitem(sys.modules, "triton_python_backend_utils", pb)
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dapp" / "droneisac-srs"))
    import importlib
    mod = importlib.import_module("droneisac_srs_model")
    cfg = {"site_file": str(d / "network.json"), "ue_map_file": str(d / "ue_map.csv"), "cpi_slots": 128,
           "snapshot_interval_s": 0.32, "device": "cpu", "threaded": False}
    m = mod.TritonPythonModel()
    m.initialize({"model_config": json.dumps({"parameters": {"config": {"string_value": json.dumps(cfg)}}})})
    tr = E.E3Trace(d / "srs_iq.trace", ue_map=None)
    codes, n_maps, n_frames = [], 0, 0
    for rec in tr:
        s = rec.slot
        req = {"channel_data": pb.Tensor("x", np.frombuffer(rec._buf[rec.iq_offset:rec.iq_offset + rec.iq_len], np.int16)),
               "n_rx_srs": pb.Tensor("x", np.array([s["n_rx_ant_srs"]], np.int32)),
               "timestamp_tai_ns": pb.Tensor("x", np.array([s["timestamp_tai_ns"]], np.int64)),
               "ue_params": pb.Tensor("x", np.array([ue_params_row(u, s["cell_id"], s["srs_cell_start_sym"]) for u in rec.ues], np.int32)),
               "ue_toa_us": pb.Tensor("x", np.array([u["toa_us"] for u in rec.ues], np.float32))}
        out = m.execute([req])[0].out
        codes.append(int(out["status"][0]))
        if "meta" in out:
            meta = json.loads(bytes(out["meta"]))
            assert out["rd_map"].size == int(np.prod(meta["shape"]))
            n_maps += 1 + (len(out["more_sizes"]) if "more_sizes" in out else 0)
        if "track_frames" in out:
            n_frames += len(json.loads(bytes(out["track_frames"]))["track_frames"])
    m.finalize()
    tr.close()
    assert 1 not in codes and n_maps >= 20 and n_frames >= 6
