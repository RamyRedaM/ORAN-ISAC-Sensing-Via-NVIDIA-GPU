"""Long range and high altitude (Tier 6 item 6.8): detection, position and velocity per range and height band.

The TR 38.765 profile (gNB monostatic, three sectors, 4 GHz, 100 MHz, 52 dBm, small UAVs with RCS model 1, Rel-19
large-scale channel) with the UAVs dropped in ground-range bands from 0.25 to 3 km instead of the 289 m cell, at
heights 25 to 300 m, horizontal speeds 0 to 50 m/s. Scored with the TR 38.765 metrics and objectives (missed
detection 5 %, horizontal and vertical error 10 m and radial velocity error 5 m/s at the 90th percentile) per range
band and per height band.

Range limit stated up front: the comb-2 reference signal at 30 kHz repeats every 60 kHz, so the range profile
wraps at a 5 km path, 2.5 km monostatic; UAVs in the 2.5 to 3 km band alias to 0 to 0.5 km and cannot be placed
right (reported, not hidden). The full unambiguous path is kept (``max_path_m=None``).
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
BANDS = ((250, 500), (500, 1000), (1000, 1500), (1500, 2000), (2000, 2500), (2500, 3000))
HEIGHTS = ((25, 100), (100, 200), (200, 300))


def band_drop(rng, p, t_eval, r0, r1, n_per_sector=5):
    out = []
    span = (p.frames + p.background_frames + 1) * p.frame_dt_s
    for k, az in enumerate(p.sectors_deg):
        for i in range(n_per_sector):
            a = np.radians(az + rng.uniform(-55, 55))
            g = np.sqrt(rng.uniform(r0 ** 2, r1 ** 2))
            q = np.array([g * np.cos(a), g * np.sin(a), rng.uniform(*p.height_range_m)])
            sp, hd = rng.uniform(*p.speed_range_mps), rng.uniform(0, 2 * np.pi)
            v = sp * np.array([np.cos(hd), np.sin(hd), 0.0])
            traj = Trajectory([(t_eval - span, *(q - v * span)), (t_eval + span, *(q + v * span))])
            out.append(T.ModelUav(T.uav_small_spec(), traj, tid=len(out) + 1, phase_seed=int(rng.integers(1 << 30)),
                                  channel=Rel19TargetChannel(p.fc_hz, np.random.default_rng(int(rng.integers(1 << 30))))))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--drops", type=int, default=2, help="drops per range band (15 UAVs each)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "long_range"))
    a = ap.parse_args(argv)
    p = replace(T.Profile(), max_path_m=None, frames=2, background_frames=2)
    cfg = p.nr()
    nodes = T.sector_nodes(p)
    rng = np.random.default_rng(a.seed)
    t_eval = (p.frames + p.background_frames + 1) * p.frame_dt_s
    origin = np.array([0.0, 0.0, p.bs_height_m])
    rows = []                                  # one row per UAV
    for (r0, r1) in BANDS:
        for k in range(a.drops):
            tgs = band_drop(rng, p, t_eval, r0, r1)
            res = T.run_drop(p, cfg, nodes, tgs, T._clutter(np.random.default_rng(a.seed * 100 + k)), rng, t_eval)
            d = res["detections"]
            est = np.array([x["pos"] for x in d]).reshape(-1, 3)
            truth = np.array([tg.position(t_eval)[0] for tg in tgs])
            pairs = dict(T.associate(est, truth, p.gate_m))
            for i, tg in enumerate(tgs):
                q, v = truth[i], tg.velocity(t_eval)[0]
                row = {"band_km": f"{r0 / 1e3:g}-{r1 / 1e3:g}", "ground_range_m": float(np.linalg.norm(q[:2])),
                       "height_m": float(q[2]), "detected": i in pairs}
                if i in pairs:
                    e = est[pairs[i]] - q
                    u = (q - origin) / np.linalg.norm(q - origin)
                    rv = d[pairs[i]]["radial_mps"]
                    row.update({"h_err_m": float(np.linalg.norm(e[:2])), "v_err_m": float(abs(e[2])),
                                "radial_err_mps": float(abs(rv - v @ u)) if np.isfinite(rv) else None})
                rows.append(row)
            n_false = len(est) - len(pairs)
            rows.append({"band_km": f"{r0 / 1e3:g}-{r1 / 1e3:g}", "false_detections": int(n_false)})
            print(r0, r1, k, f"detected {len(pairs)}/{len(tgs)}, other detections {n_false}", flush=True)

    def summarise(sel):
        u = [r for r in sel if "detected" in r]
        det = [r for r in u if r["detected"]]
        pct = lambda xs: float(np.percentile(xs, 90)) if xs else None  # noqa: E731
        rv = [r["radial_err_mps"] for r in det if r.get("radial_err_mps") is not None]
        return {"uavs": len(u), "missed_detection": 1 - len(det) / len(u) if u else None,
                "horizontal_error_p90_m": pct([r["h_err_m"] for r in det]),
                "vertical_error_p90_m": pct([r["v_err_m"] for r in det]), "radial_velocity_error_p90_mps": pct(rv)}
    by_range = {}
    for (r0, r1) in BANDS:
        key = f"{r0 / 1e3:g}-{r1 / 1e3:g}"
        sel = [r for r in rows if r["band_km"] == key]
        by_range[key] = summarise(sel) | {"false_detections": sum(r.get("false_detections", 0) for r in sel)}
    by_height = {f"{h0}-{h1}": {key: summarise([r for r in rows if r["band_km"] == key and "height_m" in r
                                                and h0 <= r["height_m"] < h1 + 1e-9])
                                for key in by_range} for h0, h1 in HEIGHTS}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"profile": "TR 38.765 centre site, UAVs in ground-range bands", "drops_per_band": a.drops, "seed": a.seed,
           "unambiguous_monostatic_range_m": 3e8 / cfg.delta_f / 2, "objectives": T.OBJECTIVES,
           "by_range_km": by_range, "by_height_m": by_height, "uavs": rows}
    (out / "long_range_study.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(by_range, indent=1, default=float))


if __name__ == "__main__":
    main()
