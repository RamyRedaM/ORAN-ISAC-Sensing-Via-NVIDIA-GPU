"""Detect-then-fuse vs fuse-then-detect as the targets get weaker (multi-UE uplink SRS, Scene B layout).

For each echo strength offset and seed, a synthetic Scene B capture is written (pedestrian and
car, every impairment on), replayed through :class:`SrsDappCore`, and each CPI's four per-UE maps
go to both detectors:

* **detect-then-fuse** (this project's default): per-link CFAR, then the joint association of
  ``MultiUeSrsSensor.fuse_frame``;
* **fuse-then-detect**: :class:`droneisac.fuse_detect.FuseThenDetect` on the same maps, at two
  operating points (``k_min`` 3 and 4 supporting links).

Two levels are scored. Per CPI: a target is found if a measurement lies within 10 m (the figure
of merit of arXiv 2607.11955) or 3 m (the SDK's gate); measurements more than 10 m from every
target are false. Per track: both measurement streams go through the same tracker the dApp uses
and are scored with ``score_tracks`` (3 m gate), so false alarms that the tracker's confirmation
removes do not count against either chain. The tracker runs twice: with the dApp's immediate
confirmation of any measurement three links support (``link_*``) and with 3-of-5 confirmation
(``mofn_*``); immediate confirmation suits hard CFAR detections, not soft fused support.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from droneisac import e3trace as E  # noqa: E402
from droneisac.dapp_core import SrsDappCore, replay_trace  # noqa: E402
from droneisac.fuse_detect import FtdConfig, FuseThenDetect  # noqa: E402
from droneisac.metrics import score_tracks  # noqa: E402
from droneisac.srs_multistatic import SyntheticCapture, scene_b_targets  # noqa: E402
from droneisac.tracker import Tracker  # noqa: E402

OPERATING_POINTS = {"ftd_k3": FtdConfig(), "ftd_k4": FtdConfig(k_min=4)}
FTD_COV = np.diag([1.5 ** 2, 1.5 ** 2, 0.5 ** 2])


def capture_level(offset_db: float, duration_s: float, seed: int):
    """Write and replay one capture; return per-CPI maps, the DTF measurements, the DTF track
    frames, the links and the truth functions."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        tg = [dataclasses.replace(t, rcs_db=t.rcs_db + offset_db) for t in scene_b_targets("ground")]
        SyntheticCapture(targets=tg, duration_s=duration_s, seed=seed).write(d)
        core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu")
        dtf = []
        orig = core.sensor.fuse_frame

        def logged(frame):
            ms = orig(frame)
            dtf.append(ms)
            return ms
        core.sensor.fuse_frame = logged
        maps, frames, _ = replay_trace(core, d / "srs_iq.trace")
        links = list(core.links_by_id.values())
        truth = E.load_targets(d / "world.json")
        hop = core.tracker.dt
    by_imsi = {lk.imsi: i for i, lk in enumerate(links)}
    cpis = {}
    for meta, P in maps:
        cpis.setdefault(meta["record"], []).append((meta, P))
    per_cpi = []
    for k, rec in enumerate(sorted(cpis)):
        mp = {}
        for meta, P in cpis[rec]:
            li = by_imsi.get(meta["imsi"])
            if li is not None:
                mp[li] = (np.asarray(P), tuple(meta["range_m"]),
                          meta["velocity_mps"][0] + meta["velocity_mps"][1] * np.arange(P.shape[0]))
        t = frames[k]["time_s"] if k < len(frames) else None
        per_cpi.append((t, mp, dtf[k] if k < len(dtf) else []))
    return per_cpi, frames, links, truth, hop


def _cpi_score(meas_per_cpi, times, truth):
    hit10 = hit3 = false = n_t = 0
    for t, ms in zip(times, meas_per_cpi):
        gt = [g(t)[0] for _, g in truth]
        n_t += len(gt)
        for p in gt:
            dmin = min((np.linalg.norm((np.asarray(m["pos"]) - p)[:2]) for m in ms), default=np.inf)
            hit10 += dmin <= 10
            hit3 += dmin <= 3
        false += sum(1 for m in ms if all(np.linalg.norm((np.asarray(m["pos"]) - p)[:2]) > 10 for p in gt))
    n = max(len(times), 1)
    return {"pd_10m": hit10 / n_t, "pd_3m": hit3 / n_t, "false_per_cpi": false / n}


def _track_score(meas_per_cpi, times, truth, hop):
    """Same tracker as the dApp, with its immediate multi-link confirmation ("link") and with
    plain 3-of-5 confirmation ("mofn")."""
    out = {}
    for tag, cl in (("link", 3), ("mofn", None)):
        tr = Tracker(hop, accel_std=2.0, accel_std_z=0.3, confirm_links=cl, birth_min_links=3)
        est = []
        for t, ms in zip(times, meas_per_cpi):
            conf = tr.step(ms, t)
            est.append(np.array([c.pos for c in conf]).reshape(-1, 3))
        r = score_tracks(est, [np.concatenate([g(t) for _, g in truth]) for t in times])
        out.update({f"{tag}_tracked": r["target_tracked"], f"{tag}_false_per_frame": r["false_per_frame"],
                    f"{tag}_gospa_m": r["gospa_m"]})
    return out


def evaluate(per_cpi, frames, links, truth, hop):
    times = [t for t, _, _ in per_cpi if t is not None]
    rows = [(t, mp, d) for t, mp, d in per_cpi if t is not None]
    out = {"dtf": {**_cpi_score([d for _, _, d in rows], times, truth),
                   **_track_score([d for _, _, d in rows], times, truth, hop)}}
    for name, cfg in OPERATING_POINTS.items():
        ftd = FuseThenDetect(links, dataclasses.replace(cfg))
        ms = []
        for _, mp, _ in rows:
            ms.append([{"pos": m["pos"], "cov": FTD_COV, "vel": m["vel"], "n_links": m["n_links"],
                        "kinds": ["ftd"]} for m in ftd.detect(mp)])
        out[name] = {**_cpi_score(ms, times, truth), **_track_score(ms, times, truth, hop)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--offsets", default="0,-30,-38,-44,-50")
    ap.add_argument("--duration", type=float, default=4.8)
    ap.add_argument("--seeds", default="11,12")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "fuse_detect"))
    a = ap.parse_args(argv)
    res = {"operating_points": {k: dataclasses.asdict(v) for k, v in OPERATING_POINTS.items()},
           "duration_s": a.duration, "seeds": a.seeds, "levels": {}}
    for off in [float(x) for x in a.offsets.split(",")]:
        runs = [evaluate(*capture_level(off, a.duration, int(s))) for s in a.seeds.split(",")]
        mean = {m: {k: round(float(np.mean([r[m][k] for r in runs])), 3) for k in runs[0][m]} for m in runs[0]}
        res["levels"][str(off)] = mean
        print(off, json.dumps(mean), flush=True)
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "fuse_detect_study.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
