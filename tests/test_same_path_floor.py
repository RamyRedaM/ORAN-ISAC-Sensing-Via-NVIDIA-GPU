"""Rotor lines at one path (found by the end-to-end audit, v0.11.2): the optional same-path floor (v0.11.2) and the
micro-Doppler-aware merge that replaced it as the default (v0.14.0, Tier 6 item 6.1)."""
import tempfile
from pathlib import Path

import numpy as np

from droneisac import e3trace as E
from droneisac.dapp_core import SrsDappCore, replay_trace
from droneisac.metrics import score_tracks
from droneisac.micro_motion import MicroMotion
from droneisac.srs_multistatic import MultiUeConfig, SimTarget, SyntheticCapture
from droneisac.srs_sensing import SrsDetectionConfig


def test_floor_is_off_by_default():
    assert SrsDetectionConfig().same_path_floor_db is None


def test_micro_doppler_merge_is_on_by_default():
    assert SrsDetectionConfig().md_path_m is not None


def _run(cases):
    person = SimTarget("pedestrian", ((-12.0, 38.5, 1.0), (14.0, 38.5, 1.0)), 1.3, -6.0)
    drone = SimTarget("drone", ((-10.0, 50.0, 8.0), (8.0, 34.0, 8.0)), 3.5, -11.0,
                      micro=MicroMotion("multirotor", speed_mps=3.5, rotor_rps=110.0, phase=1.3))
    res = {}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        SyntheticCapture(targets=[person, drone], duration_s=3.2, seed=23).write(d)
        tg = E.load_targets(d / "world.json")
        for name, kw in cases.items():
            cfg = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=128, **kw), height_mode="elevation")
            core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu", cfg=cfg)
            fr = replay_trace(core, d / "srs_iq.trace")[1]
            res[name] = score_tracks([np.array([t["position_m"] for t in f["tracks"]]).reshape(-1, 3) for f in fr],
                                     [np.concatenate([g(f["time_s"]) for _, g in tg]) for f in fr])
    return res


def test_merge_and_floor_remove_rotor_ghosts_and_keep_the_targets():
    res = _run({"v0.13": {"md_path_m": None}, "floor": {"md_path_m": None, "same_path_floor_db": 15.0},
                "merge": {}})
    assert res["v0.13"]["false_per_frame"] > 3.0                    # the problem: rotor lines become ghost tracks
    assert res["floor"]["false_per_frame"] < 0.5 * res["v0.13"]["false_per_frame"]
    assert res["floor"]["target_tracked"] >= res["v0.13"]["target_tracked"] - 0.05
    assert res["merge"]["false_per_frame"] <= 0.3                    # Tier 6 gate 6.1
    assert res["merge"]["target_tracked"] >= res["v0.13"]["target_tracked"] - 0.05
