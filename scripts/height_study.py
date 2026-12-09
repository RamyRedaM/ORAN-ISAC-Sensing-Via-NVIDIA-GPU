"""Drone height from a 2x4 gNB array (Tier 3 feature 11a).

Synthetic Scene B captures (four UEs, all radio impairments) with one drone crossing in front of the gNB
at a fixed height. Each capture is replayed through the dApp core twice: with the v0.8.0 height prior (every
target at 1 m) and with ``height_mode="elevation"``. Arrays: the dataset's 2x2 panel at 0.145 m, a 2x4 at
half a wavelength, and a 2x4 at 0.145 m (wider aperture, grating lobes resolved by the path sums).

Reported per array, height and distance: share of frames with a track within 10 m (3D) of the drone,
horizontal RMSE and height RMSE of the nearest track. Roadmap gate A5: height RMSE under 3 m. The
surveillance region is widened to hold the drone (the default, the nodes' box plus 12 m, ends 12 m past the UEs).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from droneisac import e3trace as E  # noqa: E402
from droneisac.dapp_core import SrsDappCore, replay_trace  # noqa: E402
from droneisac.srs_multistatic import MultiUeConfig, SCENE_B_GNB, SimTarget, SyntheticCapture  # noqa: E402
from droneisac.srs_sensing import SrsDetectionConfig  # noqa: E402

LAM = 3e8 / 3.625e9
ARRAYS = {"2x2 at 0.145 m (dataset)": (2, 2, 0.145, 0.145), "2x4 at half wavelength": (2, 4, LAM / 2, LAM / 2),
          "2x4 at 0.145 m": (2, 4, 0.145, 0.145)}


def score(frames, truth):
    e = []
    for f in frames:
        p = truth(f["time_s"])[0]
        if not np.all(np.isfinite(p)):
            continue
        q = min((np.asarray(t["position_m"]) for t in f["tracks"]), key=lambda q: np.linalg.norm(q - p), default=None)
        e.append(None if q is None or np.linalg.norm(q - p) > 10 else (np.linalg.norm((q - p)[:2]), q[2] - p[2]))
    ok = [x for x in e if x is not None]
    a = np.array(ok) if ok else np.zeros((0, 2))
    return {"tracked": round(len(ok) / max(len(e), 1), 3),
            "horizontal_rmse_m": round(float(np.sqrt(np.mean(a[:, 0] ** 2))), 2) if len(a) else None,
            "height_rmse_m": round(float(np.sqrt(np.mean(a[:, 1] ** 2))), 2) if len(a) else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--heights", default="10,30,60,100")
    ap.add_argument("--distances", default="25,50")
    ap.add_argument("--duration", type=float, default=4.8)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "height"))
    a = ap.parse_args(argv)
    gx, gy, _ = SCENE_B_GNB
    res = {"duration_s": a.duration, "rows": []}
    for name, (nr, nc, dh, dv) in ARRAYS.items():
        for dist in [float(x) for x in a.distances.split(",")]:
            for h in [float(x) for x in a.heights.split(",")]:
                d = Path(tempfile.mkdtemp())
                x0 = gx - dist                                   # in front of the gNB (boresight -x)
                tg = [SimTarget("drone_0", ((x0, gy - 8, h), (x0, gy + 8, h)), 4.0, -6.0)]
                SyntheticCapture(targets=tg, duration_s=a.duration, array_rows=nr, array_cols=nc,
                                 array_dh_m=dh, array_dv_m=dv).write(d)
                truth = E.load_targets(d / "world.json")[0][1]
                row = {"array": name, "distance_m": dist, "height_m": h}
                for mode in ("prior", "elevation"):
                    cfg = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=128), height_mode=mode,
                                        surveillance=((gx - dist - 20, gx + 5), (gy - 40, gy + 40)))
                    core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu", cfg=cfg)
                    row[mode] = score(replay_trace(core, d / "srs_iq.trace")[1], truth)
                shutil.rmtree(d, ignore_errors=True)
                res["rows"].append(row)
                print(json.dumps(row), flush=True)
    el = [r["elevation"] for r in res["rows"] if r["array"] != "2x2 at 0.145 m (dataset)" and r["elevation"]["height_rmse_m"] is not None]
    res["gate_A5_height_rmse_under_3m"] = bool(el) and all(r["height_rmse_m"] < 3.0 for r in el)
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "height_study.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
