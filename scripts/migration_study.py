"""Range migration search (roadmap item 8.1) against the published chain, on synthetic Scene B.

Three scenes, each with the pedestrian of Scene B and one car:

* ``ground``: car at 4 m/s, as in the measured dataset; a check that slow scenes do not get worse;
* ``straight``: car at 15 m/s driving straight past the panel, a motion a real car can make;
* ``fast``: the gate scene of Tier 5, 15 m/s around a 26 m by 5 m rectangle whose corners are turned in no time, so
  that a quarter of the CPIs contain a step in velocity that no single acceleration describes.

Every run is stored on its own under ``--out/runs`` and reused, so the study can be stopped and resumed. The search
takes seconds per link and CPI on a CPU. Parameters were chosen on seed 11; seeds 12 and 13 are held out.

    python scripts/migration_study.py [--seeds 12 13] [--jobs 2]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pusch_study as ps  # noqa: E402
from droneisac.srs_multistatic import SimTarget, scene_b_targets  # noqa: E402

CONFIGS = ("srs400", "srs100", "pusch_tdma", "pusch_fdma")
DURATION = {"ground": 4.8, "straight": 2.4, "fast": 4.8}
KEYS = ("tracked", "car", "pedestrian", "false_per_frame", "rmse_m", "gospa_m", "rate_within_1mps")


def scene(name: str) -> list:
    if name != "straight":
        return ps.scene(name)
    return [scene_b_targets("ground")[0],
            SimTarget("car_fast", ((-20.0, 45.0, 0.8), (16.0, 45.0, 0.8)), 15.0, 6.0, "tr38901.vehicle")]


def job(a):
    sc, cfg, mode, seed, runs = a
    p = Path(runs) / f"{sc}_{cfg}_{mode}_{seed}.json"
    if not p.exists():
        with tempfile.TemporaryDirectory() as td:
            r = ps.run_one(cfg, scene(sc), DURATION[sc], seed, Path(td), migration=mode)
        r.update(scene=sc, migration=mode, pedestrian=r["tracked_each"][0], car=r["tracked_each"][1])
        p.write_text(json.dumps(r, indent=1, default=float) + "\n")
    r = json.loads(p.read_text())
    print(f"{sc:9s} {cfg:11s} {mode:7s} seed {seed}: car {r['car']:.2f} pedestrian {r['pedestrian']:.2f} "
          f"false/frame {r['false_per_frame']:.2f} ({r['seconds']:.0f} s)", flush=True)
    return r


def summarise(rows: list) -> list:
    out = []
    for sc in DURATION:
        for cfg in CONFIGS:
            for mode in ("none", "search"):
                rs = [r for r in rows if (r["scene"], r["config"], r["migration"]) == (sc, cfg, mode)]
                if rs:
                    out.append({"scene": sc, "config": cfg, "migration": mode, "seeds": sorted(r["seed"] for r in rs),
                                **{k: float(np.mean([r[k] for r in rs if r[k] is not None] or [np.nan])) for k in KEYS}})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[12, 13])
    ap.add_argument("--scenes", nargs="+", default=list(DURATION))
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "results" / "migration"))
    a = ap.parse_args(argv)
    runs = Path(a.out) / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    todo = [(sc, c, m, s, str(runs)) for s in a.seeds for sc in a.scenes for m in ("none", "search") for c in a.configs]
    with Pool(a.jobs) as pool:
        rows = list(pool.imap_unordered(job, todo, chunksize=1))
    rep = {"held_out_seeds": a.seeds, "duration_s": DURATION, "summary": summarise(rows)}
    (Path(a.out) / "migration_study.json").write_text(json.dumps(rep, indent=1) + "\n")
    for r in rep["summary"]:
        print(f"{r['scene']:9s} {r['config']:11s} {r['migration']:7s} car {r['car']:.2f}  pedestrian {r['pedestrian']:.2f}  "
              f"false/frame {r['false_per_frame']:.2f}  rate ok {r['rate_within_1mps']:.2f}")
    return rep


if __name__ == "__main__":
    main()
