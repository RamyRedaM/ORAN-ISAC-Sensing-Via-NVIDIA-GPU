"""Uplink sensing from PUSCH channel estimates against SRS (Tier 5 item 5.3).

Scene B geometry (four UEs, the dataset's 2x2 gNB panel), the same targets and impairments, five illuminators:

* ``srs400``: SRS from every UE in every uplink slot (400 Hz), full band: the measured dataset's setting;
* ``srs100``: SRS every fourth uplink slot (100 Hz), a common periodic configuration;
* ``pusch_fdma``: PUSCH from every UE in every uplink slot on a quarter of the band (68 PRB), two DMRS per slot;
* ``pusch_tdma``: PUSCH from one UE per uplink slot in turn, whole band, two DMRS per slot;
* ``pusch_fdma_folded``: as ``pusch_fdma`` without the DMRS-phase unfolding (ablation).

Two scenes: ``ground`` (a pedestrian and a car at 4 m/s, as the dataset's Scene B) and ``fast`` (a pedestrian
and a car at 15 m/s, whose bistatic rate reaches about 30 m/s, beyond the +-16.5 m/s that 400 Hz sampling
resolves). Tracks are scored with the SDK's definitions (3 m gate); per-link detections are scored for range
and rate against the truth.

    python scripts/pusch_study.py [--duration 4.8] [--seeds 11 12]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from droneisac.metrics import score_tracks  # noqa: E402
from droneisac.pusch_sensing import PuschCapture, PuschDetectionConfig, PuschMultiUeSensor  # noqa: E402
from droneisac.srs_multistatic import (SCENE_B_GNB, SCENE_B_UES, MultiUeConfig, MultiUeSrsSensor,  # noqa: E402
                                       SimTarget, SyntheticCapture, scene_b_targets)
from droneisac.srs_sensing import SrsDetectionConfig  # noqa: E402

CONFIGS = ("srs400", "srs100", "pusch_fdma", "pusch_tdma", "pusch_fdma_folded")


def scene(name: str) -> list:
    if name == "ground":
        return scene_b_targets("ground")
    person = scene_b_targets("ground")[0]
    loop = ((-14.0, 42.0, 0.8), (12.0, 42.0, 0.8), (12.0, 47.0, 0.8), (-14.0, 47.0, 0.8), (-14.0, 42.0, 0.8))
    return [person, SimTarget("car_fast", loop, 15.0, 6.0, "tr38901.vehicle")]


def truth(world: dict, t: float) -> np.ndarray:
    out = []
    for tg in world["targets"]:
        ts = np.array(tg["trajectory"]["time_s"])
        P = np.array(tg["trajectory"]["position"])
        out.append([np.interp(t, ts, P[:, i]) for i in range(3)])
    return np.array(out)


def link_scores(per_link: list, targets: list) -> dict:
    """Range and rate of every detection against the nearest target echo on its link (within 3 m of path)."""
    gnb = np.asarray(SCENE_B_GNB)
    n = good_rate = 0
    errs = []
    for k, ld in enumerate(per_link):
        ue = np.asarray(SCENE_B_UES[k])
        base = np.linalg.norm(ue - gnb)
        for d in ld.dets:
            best = None
            for tg in targets:
                p = tg.position(d.t_s)
                v = (tg.position(d.t_s + 0.01) - tg.position(d.t_s - 0.01)) / 0.02
                r1, r2 = np.linalg.norm(p - ue), np.linalg.norm(p - gnb)
                ex = r1 + r2 - base
                rate = v @ ((p - ue) / r1 + (p - gnb) / r2)
                if abs(ex - d.excess_path_m) <= 3.0 and (best is None or abs(ex - d.excess_path_m) < best[0]):
                    best = (abs(ex - d.excess_path_m), rate)
            if best is None:
                continue
            n += 1
            e = abs(d.rate_mps - best[1])
            errs.append(e)
            good_rate += e <= 1.0
    return {"target_detections": n, "rate_within_1mps": good_rate / max(n, 1),
            "rate_err_median_mps": float(np.median(errs)) if errs else None}


def run_one(cfg: str, targets: list, duration: float, seed: int, work: Path, migration: str = "none") -> dict:
    """``migration``: "search" runs the range migration search (item 8.1); "none" is the published chain."""
    det = SrsDetectionConfig(cpi_slots=128, hop_slots=64, migration=migration)
    mu = MultiUeConfig(detection=det)
    t0 = time.perf_counter()
    if cfg.startswith("srs"):
        rate = 400.0 if cfg == "srs400" else 100.0
        cap = SyntheticCapture(targets=targets, duration_s=duration, slot_rate_hz=rate, seed=seed)
        w = cap.write(work)
        net = json.loads(Path(w["network"]).read_text())
        net["nr"]["slot_rate_hz"] = rate
        Path(w["network"]).write_text(json.dumps(net))
        n = int(round(0.32 * rate))
        mu = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=n, hop_slots=n // 2, migration=migration))
        sen = MultiUeSrsSensor(w["network"], mu)
        snaps = rate
        bw_mhz = 98.0
    else:
        mode = "fdma" if "fdma" in cfg else "tdma"
        cap = PuschCapture(targets=targets, duration_s=duration, mode=mode, seed=seed)
        w = cap.write(work)
        sen = PuschMultiUeSensor(w["network"], mu, PuschDetectionConfig(detection=det, unfold=not cfg.endswith("folded")))
        snaps = 2 * (400.0 if mode == "fdma" else 100.0)
        bw_mhz = (68 if mode == "fdma" else 273) * 12 * 30e3 / 1e6
    times, est, _, per = sen.run(w["trace"])
    world = json.loads(Path(w["world"]).read_text())
    s = score_tracks(est, [truth(world, t) for t in times])
    near = [[bool(len(e)) and min(np.linalg.norm((np.asarray(x)[:2] - p[:2])) for x in e) <= 3.0 for p in truth(world, t)]
            for e, t in zip(est, times)]
    return {"config": cfg, "seed": seed, "snapshots_per_s_per_ue": snaps, "bandwidth_mhz": round(bw_mhz, 1),
            "frames": len(times), "tracked": s["target_tracked"],
            "tracked_each": [float(v) for v in np.mean(near, axis=0)], "false_per_frame": s["false_per_frame"],
            "rmse_m": s["horizontal_rmse_m"], "gospa_m": s["gospa_m"], **link_scores(per, targets),
            "seconds": round(time.perf_counter() - t0, 1)}


def plot(summary: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
    scenes = list(summary)
    x = np.arange(len(CONFIGS))
    wdt = 0.38
    for k, sc in enumerate(scenes):
        rows = {r["config"]: r for r in summary[sc]}
        for a, key, lab in ((ax[0], "tracked", "Targets tracked (3 m gate)"), (ax[1], "gospa_m", "GOSPA (m), lower is better"),
                            (ax[2], "rate_within_1mps", "Detections with rate within 1 m/s")):
            v = [rows[c][key] if rows[c][key] is not None else np.nan for c in CONFIGS]
            a.bar(x + (k - 0.5) * wdt, v, wdt, label=f"scene: {sc}")
            a.set_title(lab, fontsize=10)
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(["SRS\n400/s", "SRS\n100/s", "PUSCH FDMA\n800/s, 24 MHz", "PUSCH TDMA\n200/s, 98 MHz",
                           "PUSCH FDMA\nno unfold"], fontsize=7.5)
    ax[0].legend(fontsize=8)
    fig.suptitle("Synthetic Scene B, 4 UEs, 2x2 panel: uplink sensing from SRS and from PUSCH channel estimates "
                 "(mean of seeds; simulation)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--duration", type=float, default=4.8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 12])
    ap.add_argument("--out", default=str(ROOT / "results" / "pusch"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs, summary = [], {}
    for sc in ("ground", "fast"):
        for cfg in CONFIGS:
            for seed in a.seeds:
                with tempfile.TemporaryDirectory() as td:
                    r = run_one(cfg, scene(sc), a.duration, seed, Path(td))
                r["scene"] = sc
                runs.append(r)
                print(json.dumps(r))
        summary[sc] = []
        for cfg in CONFIGS:
            rs = [r for r in runs if r["scene"] == sc and r["config"] == cfg]
            m = {k: (float(np.mean([r[k] for r in rs if r[k] is not None])) if any(r[k] is not None for r in rs) else None)
                 for k in ("tracked", "false_per_frame", "rmse_m", "gospa_m", "rate_within_1mps", "rate_err_median_mps")}
            summary[sc].append({"config": cfg, "snapshots_per_s_per_ue": rs[0]["snapshots_per_s_per_ue"],
                                "bandwidth_mhz": rs[0]["bandwidth_mhz"], **m})
    rep = {"duration_s": a.duration, "seeds": a.seeds, "summary": summary, "runs": runs}
    (out / "pusch_study.json").write_text(json.dumps(rep, indent=1))
    plot(summary, out / "pusch_study.png")
    for sc, rows in summary.items():
        print(f"\nscene {sc}")
        for r in rows:
            print(f"  {r['config']:18s} tracked {r['tracked']:.2f}  false/frame {r['false_per_frame']:.2f}  "
                  f"RMSE {r['rmse_m'] if r['rmse_m'] is not None else float('nan'):.2f} m  GOSPA {r['gospa_m']:.2f} m  "
                  f"rate ok {r['rate_within_1mps']:.2f}")
    return rep


if __name__ == "__main__":
    main()
