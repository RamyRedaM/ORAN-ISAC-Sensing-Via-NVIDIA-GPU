"""Sensing scheduler with communication cost (Tier 6 item 6.6): measured detection against CPI length on the
TR 38.765 profile, the resource share and throughput each CPI costs, and the CPI chosen per TS 22.137 refresh rate.

    python scripts/scheduler_study.py --occasions 32,64,128,256 --drops 10 --empty 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from droneisac.sensing_scheduler import TS22137_REFRESH_S, CostModel, doppler_floor_mps, plan, tradeoff  # noqa: E402
from droneisac.tr38765 import Profile, evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--occasions", default="32,64,128,256")
    ap.add_argument("--drops", type=int, default=10)
    ap.add_argument("--empty", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "scheduler"))
    ap.add_argument("--from-json", action="store_true", help="reuse the measured CPIs of the last run; replan only")
    a = ap.parse_args(argv)
    base = Profile()
    measured, t0 = {}, time.time()
    if a.from_json:
        old = json.loads((Path(a.out) / "scheduler_study.json").read_text())
        measured = {int(k): v for k, v in old["measured"].items()}
    for n in ([] if a.from_json else [int(x) for x in a.occasions.split(",")]):
        p = replace(base, n_slow=n, frame_dt_s=max(base.frame_dt_s, n * 0.5e-3))
        r = evaluate(a.drops, a.empty, a.seed, p)
        c = r["single_cpi"]
        measured[n] = {"missed_detection": c["missed_detection"], "false_alarm_type1": c["false_alarm_type1"],
                       "false_alarm_type2": c["false_alarm_type2"], "velocity_error_p90_mps": c["velocity_error_p90_mps"],
                       "doppler_floor_mps": doppler_floor_mps(n, p.nr().wavelength),
                       "tracked_missed_detection": r["tracked"]["missed_detection"]}
        print(n, measured[n], flush=True)
    cost = CostModel()
    res = {"measured_on": f"TR 38.765 profile, centre site, {a.drops} drops + {a.empty} target-free, seed {a.seed}",
           "cost_model": {"symbols_per_occasion": cost.symbols_per_occasion, "bandwidth_mhz": cost.bandwidth_hz / 1e6,
                          "spectral_eff_bps_hz (assumed)": cost.spectral_eff_bps_hz, "dl_share": round(cost.dl_share, 3),
                          "cell_dl_mbps": round(cost.cell_dl_bps / 1e6, 1)},
           "measured": {str(k): v for k, v in measured.items()},
           "plan": plan(measured, cost),
           "tradeoff_at_0.1s": tradeoff(measured, 0.1, cost), "tradeoff_at_1s": tradeoff(measured, 1.0, cost),
           "ts22137_refresh_s": TS22137_REFRESH_S, "wall_s": round(time.time() - t0)}
    fus = ROOT / "results" / "site_fusion" / "site_fusion.json"
    if fus.exists():                         # Tier 6 item 6.4 measured at the profile's 128 occasions
        f = json.loads(fus.read_text())
        hy = f["modes"]["hybrid"]["single_cpi"]
        n = int(f["profile"]["n_slow"])
        mf = {n: {"missed_detection": hy["missed_detection"], "false_alarm_type1": hy["false_alarm_type1"],
                  "false_alarm_type2": hy["false_alarm_type2"]}}
        res["with_site_fusion"] = {"measured_on": f"site_fusion.json: hybrid fusion with {f['profile']['neighbor_sites']} "
                                                  f"neighbour sites, {n} occasions (share per site)",
                                   "measured": {str(n): mf[n]}, "plan": plan(mf, cost)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scheduler_study.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    for row in res["plan"] + res.get("with_site_fusion", {}).get("plan", []):
        print(row)


if __name__ == "__main__":
    main()
