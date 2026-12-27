"""Soft and hybrid fusion across sites (Tier 6 item 6.4) on the TR 38.765 profile.

The centre site's three sectors as in v0.12.0, plus the sector of each of ``--neighbors`` neighbouring sites that
faces the centre cell. Three fusion modes scored on the same simulated CPIs: the centre site alone, the union of
every site's hard decisions, and hybrid fusion (centre detections alone; neighbour detections and the centre's weak
candidates declared when two sites support them with enough summed SNR, or one neighbour sees a clear echo).

    python scripts/site_fusion_study.py --neighbors 3 --drops 20 --empty 10 --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from droneisac.tr38765 import Profile, evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--neighbors", type=int, default=3)
    ap.add_argument("--drops", type=int, default=20)
    ap.add_argument("--empty", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--velocity", choices=("legacy", "sites"), default="legacy",
                    help="sites: every site's radial speed updates the tracks (v0.15.0)")
    ap.add_argument("--out", default=str(ROOT / "results" / "site_fusion"))
    a = ap.parse_args(argv)
    t = time.time()
    p = Profile(neighbor_sites=a.neighbors, fusion="hybrid", velocity=a.velocity)
    r = evaluate(a.drops, a.empty, a.seed, p, log=lambda s: print(s, flush=True), compare=("centre", "hard", "hybrid"))
    r["wall_s"] = round(time.time() - t)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = "site_fusion.json" if a.velocity == "legacy" else f"site_velocity_seed{a.seed}.json"
    (out / name).write_text(json.dumps(r, indent=1, default=float) + "\n")
    for m, v in r["modes"].items():
        c, tr = v["single_cpi"], v["tracked"]
        print(f"{m:7s} single CPI: missed {c['missed_detection']:.3f}, FA1 {c['false_alarm_type1']:.2f}, "
              f"FA2 {c['false_alarm_type2']:.3f} | tracked: missed {tr['missed_detection']:.3f}, FA1 "
              f"{tr['false_alarm_type1']:.2f}, FA2 {tr['false_alarm_type2']:.3f}")


if __name__ == "__main__":
    main()
