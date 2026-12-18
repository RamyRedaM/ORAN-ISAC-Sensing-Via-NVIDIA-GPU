"""Track-before-detect for small, weak drones (Tier 6 item 6.5): CFAR only against CFAR plus TBD.

A small plastic quadcopter at 10 m height crosses the uplink multistatic scene (the dataset's UE and
gNB layout, 2x2 panel) while a pedestrian walks near the gNB. Its echo strength (radar cross-section relative to the
direct path, ``--rcs``) is swept down to where CFAR stops seeing it. For each level and seed: the drone's tracked
fraction and the false tracks per frame, CFAR only and with TBD; plus a drone-free run with TBD for the false-alarm
check.

Gate (Tier 6): at a level where CFAR alone misses the drone, TBD tracks it; false tracks unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from droneisac import e3trace as E  # noqa: E402
from droneisac.dapp_core import SrsDappCore, replay_trace  # noqa: E402
from droneisac.metrics import score_tracks  # noqa: E402
from droneisac.micro_motion import MicroMotion  # noqa: E402
from droneisac.srs_multistatic import MultiUeConfig, SimTarget, SyntheticCapture  # noqa: E402
from droneisac.srs_sensing import SrsDetectionConfig  # noqa: E402
from droneisac.tbd import TbdConfig  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DRONE_PATH = ((-10.0, 50.0, 10.0), (8.0, 34.0, 10.0))


def scene(rcs_db: float | None):
    person = SimTarget("pedestrian", ((-12.0, 38.5, 1.0), (14.0, 38.5, 1.0)), 1.3, -6.0, label="pedestrian")
    if rcs_db is None:
        return [person]
    drone = SimTarget("plastic_quad", DRONE_PATH, 4.0, rcs_db,
                      micro=MicroMotion("multirotor", speed_mps=4.0, rotor_rps=120.0, blade_amp=0.03, phase=0.9),
                      label="drone")
    return [person, drone]


def run_case(d: Path, tbd: bool) -> dict:
    """The dApp path (elevation mode), as chain E8 runs it, CFAR only or with track-before-detect."""
    cfg = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=64), height_mode="elevation",
                        tbd=TbdConfig() if tbd else None)
    core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu", cfg=cfg)
    maps, frames, _ = replay_trace(core, d / "srs_iq.trace")
    tg = dict(E.load_targets(d / "world.json"))
    times = [f["time_s"] for f in frames]
    est = [np.array([t["position_m"] for t in f["tracks"]]).reshape(-1, 3) for f in frames]
    truths = [np.concatenate([g(t) for g in tg.values()]) for t in times]
    sc = score_tracks(est, truths)
    out = {"tracked_all": round(float(sc["target_tracked"]), 3), "false_per_frame": round(float(sc["false_per_frame"]), 3),
           "tbd_declarations": int(sum(len(core._tbd) > 0 for _ in [0]) and sum(
               1 for m, _ in maps for o in m["observations"]["observations"] if o.get("tbd")))}
    if "plastic_quad" in tg:
        g = tg["plastic_quad"]
        hit = [any(np.linalg.norm(p - g(t)[0]) < 10.0 for p in e) for t, e in zip(times, est)]
        out["drone_tracked"] = round(float(np.mean(hit[len(hit) // 4:])), 3)   # after a quarter: track birth time
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rcs", default="-12,-16,-20,-24")
    ap.add_argument("--seeds", default="11,12")
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--out", default=str(ROOT / "results" / "tbd"))
    a = ap.parse_args(argv)
    res = {"drone_path": DRONE_PATH, "duration_s": a.duration, "levels": {}, "drone_free": {}}
    with tempfile.TemporaryDirectory() as td:
        for seed in [int(x) for x in a.seeds.split(",")]:
            d = Path(td) / f"free_{seed}"
            SyntheticCapture(targets=scene(None), duration_s=a.duration, seed=seed).write(d)
            res["drone_free"][seed] = {"cfar": run_case(d, False), "tbd": run_case(d, True)}
            print("drone-free", seed, res["drone_free"][seed], flush=True)
            for rcs in [float(x) for x in a.rcs.split(",")]:
                d = Path(td) / f"r{rcs}_{seed}"
                SyntheticCapture(targets=scene(rcs), duration_s=a.duration, seed=seed).write(d)
                r = {"cfar": run_case(d, False), "tbd": run_case(d, True)}
                res["levels"].setdefault(str(rcs), {})[seed] = r
                print(rcs, seed, r, flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tbd_study.json").write_text(json.dumps(res, indent=1))
    print("wrote", out / "tbd_study.json")


if __name__ == "__main__":
    main()
