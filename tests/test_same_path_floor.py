"""Rotor lines at one path (found by the end-to-end audit, v0.11.2): the optional same-path floor."""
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


def test_floor_removes_rotor_ghosts_and_keeps_the_targets():
    person = SimTarget("pedestrian", ((-12.0, 38.5, 1.0), (14.0, 38.5, 1.0)), 1.3, -6.0)
    drone = SimTarget("drone", ((-10.0, 50.0, 8.0), (8.0, 34.0, 8.0)), 3.5, -11.0,
                      micro=MicroMotion("multirotor", speed_mps=3.5, rotor_rps=110.0, phase=1.3))
    res = {}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        SyntheticCapture(targets=[person, drone], duration_s=3.2, seed=23).write(d)
        tg = E.load_targets(d / "world.json")
        for floor in (None, 15.0):
            cfg = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=128, same_path_floor_db=floor),
                                height_mode="elevation")
            core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu", cfg=cfg)
            fr = replay_trace(core, d / "srs_iq.trace")[1]
            res[floor] = score_tracks([np.array([t["position_m"] for t in f["tracks"]]).reshape(-1, 3) for f in fr],
                                      [np.concatenate([g(f["time_s"]) for _, g in tg]) for f in fr])
    assert res[None]["false_per_frame"] > 3.0                       # the problem: rotor lines become ghost tracks
    assert res[15.0]["false_per_frame"] < 0.5 * res[None]["false_per_frame"]
    assert res[15.0]["target_tracked"] >= res[None]["target_tracked"] - 0.05
