"""Three sectors pooled into 360 degrees (Tier 6 item 6.7): a full azimuth sweep around one site.

One small UAV (TR 38.765 RCS model 1 at its mean, -12.8 dBsm; the same large-scale draws at every bearing) at
150 m ground range and 80 m height, flying radially outward at 8 m/s, is placed at 36 bearings (every 10 degrees)
around the TR 38.765 centre site. Three set-ups on the same CPIs:

* **one sector** (boresight 30 degrees): a site with one sensing RU, as each site of the three-site network;
* **three sectors, not pooled**: every sector reports its own detections (the copies a neighbouring sector sees
  through its back lobe included);
* **three sectors pooled** (:func:`droneisac.localize.pool_sectors`, the default for a three-sector site): one
  detection per target before tracking.

Per bearing: detected (a detection within 20 m), duplicate detections of the UAV, other detections. Gate: no
coverage hole (detected at every bearing) and no duplicates when pooled.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import droneisac.tr38765 as T  # noqa: E402
from droneisac.isac_channel import Rel19TargetChannel  # noqa: E402
from droneisac.targets import Trajectory  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def uav_at(bearing_deg, p, t_eval, range_m=150.0, height_m=80.0, speed=8.0):
    a = np.radians(bearing_deg)
    q = np.array([range_m * np.cos(a), range_m * np.sin(a), height_m])
    v = speed * np.array([np.cos(a), np.sin(a), 0.0])
    span = (p.frames + p.background_frames + 1) * p.frame_dt_s
    traj = Trajectory([(t_eval - span, *(q - v * span)), (t_eval + span, *(q + v * span))])
    ch = Rel19TargetChannel(p.fc_hz, np.random.default_rng(5), rcs_dbsm=-12.81)
    return T.ModelUav(T.uav_small_spec(), traj, tid=1, phase_seed=11, channel=ch), q


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--step", type=float, default=10.0)
    ap.add_argument("--out", default=str(ROOT / "results" / "sector_sweep"))
    a = ap.parse_args(argv)
    p = replace(T.Profile(), frames=2, background_frames=2)
    cfg = p.nr()
    sectors = T.sector_nodes(p)
    t_eval = (p.frames + p.background_frames + 1) * p.frame_dt_s
    setups = {"one sector": ([sectors[0]], True), "three sectors, not pooled": (sectors, False),
              "three sectors pooled": (sectors, True)}
    rows = []
    pooled_fn = T._merge_sectors
    for b in np.arange(0.0, 360.0, a.step):
        row = {"bearing_deg": float(b)}
        for name, (nodes, pool) in setups.items():
            tg, q = uav_at(b, p, t_eval)
            T._merge_sectors = pooled_fn if pool else (lambda meas, blind, **kw: meas)
            try:
                res = T.run_drop(p, cfg, nodes, [tg], T._clutter(np.random.default_rng(7)), np.random.default_rng(3), t_eval)
            finally:
                T._merge_sectors = pooled_fn
            d = [np.linalg.norm(x["pos"] - tg.position(t_eval)[0]) for x in res["detections"]]
            row[name] = {"detected": bool(any(x <= 20.0 for x in d)), "duplicates": int(max(sum(x <= 20.0 for x in d) - 1, 0)),
                         "other": int(sum(x > 20.0 for x in d))}
        rows.append(row)
        print(b, {k: v for k, v in row.items() if k != "bearing_deg"}, flush=True)
    summ = {name: {"bearings_detected": sum(r[name]["detected"] for r in rows), "bearings": len(rows),
                   "duplicates": sum(r[name]["duplicates"] for r in rows), "other": sum(r[name]["other"] for r in rows)}
            for name in setups}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sector_sweep.json").write_text(json.dumps({"uav": "RCS -12.81 dBsm, 150 m ground range, 80 m height, "
                                                              "8 m/s radial", "summary": summ, "rows": rows}, indent=1) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
