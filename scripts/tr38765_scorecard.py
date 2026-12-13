"""TR 38.765 drone-sensing scorecard (Tier 4, item 4.1).

Runs the TR 38.765 Annex A profile (UMa-AV, 500 m ISD, 4 GHz, 100 MHz, 5 small UAVs per sector at
25 to 300 m) with gNB monostatic sensing on the centre site, and scores it with the TR 38.765 metric
definitions: missed detection, false alarm types 1 and 2, and horizontal, vertical and velocity
errors at the 90th percentile.

    python scripts/tr38765_scorecard.py --drops 20 --empty 10 --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from droneisac.tr38765 import OBJECTIVES, evaluate  # noqa: E402

ROWS = [("missed_detection", "Missed detection", "{:.1%}"), ("false_alarm_type1", "False alarm, type 1", "{:.1%}"),
        ("false_alarm_type2", "False alarm, type 2", "{:.1%}"), ("horizontal_error_p90_m", "Horizontal error, 90th pct", "{:.2f} m"),
        ("vertical_error_p90_m", "Vertical error, 90th pct", "{:.2f} m"), ("velocity_error_p90_mps", "Velocity error, 90th pct", "{:.2f} m/s")]


def markdown(r: dict) -> str:
    lines = ["# TR 38.765 drone-sensing scorecard", "",
             f"{r['single_cpi']['drops']} drops with {r['single_cpi']['targets']} UAVs and "
             f"{r['single_cpi']['target_free_drops']} target-free drops, seed {r['seed']}. Association: {r['association']}.", "",
             "| Metric | Objective | Single CPI (velocity radial) | Tracked (velocity 3-D) |", "|---|---|---|---|"]
    for k, name, fmt in ROWS:
        lim = OBJECTIVES[k]
        obj = f"{lim:.0%}" if lim < 1 else (f"{lim:g} m" if "m" in fmt and "/s" not in fmt else f"{lim:g} m/s")

        def cell(mode):
            v = r[mode][k]
            if v is None:
                return "n/a"
            return fmt.format(v) + (" (met)" if r[mode]["meets"][k] else " (not met)")
        lines.append(f"| {name} | {obj} | {cell('single_cpi')} | {cell('tracked')} |")
    lines += ["", "Profile and deviations from TR 38.765 Annex A: see docs/TR38765_PROFILE.md."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--drops", type=int, default=20)
    ap.add_argument("--empty", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "tr38765"))
    a = ap.parse_args(argv)
    t = time.time()
    r = evaluate(a.drops, a.empty, a.seed, log=lambda s: print(s, flush=True))
    r["wall_s"] = round(time.time() - t, 1)
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "scorecard.json").write_text(json.dumps(r, indent=1, default=float) + "\n")
    (o / "scorecard.md").write_text(markdown(r))
    print(markdown(r))


if __name__ == "__main__":
    main()
