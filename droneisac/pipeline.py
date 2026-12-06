"""End-to-end run: simulate (or load) CPIs per link, detect, fuse, track, classify."""
from __future__ import annotations

import time
from collections import defaultdict, Counter
import numpy as np

from . import backend as B
from .config import NRConfig
from .channel import simulate_cpi, simulate_burst, path_length, _unit
from .processing import process_cpi, LinkState, ProcParams
from .localize import fuse
from .tracker import Tracker
from .classify import burst_features, DroneClassifier, gated_burst


def _match(det, truth, cfg, path_bins=4, ang=8.0):
    best = None
    for tr in truth:
        if abs(det["path"] - tr["path"]) < path_bins * cfg.path_bin:
            a = np.degrees(np.arccos(np.clip(det["u"] @ tr["u"], -1, 1)))
            if a < ang and (best is None or abs(det["path"] - tr["path"]) < abs(det["path"] - best["path"])):
                best = tr
    return best


def run(cfg: NRConfig, links, targets, clutter, duration=8.0, frame_dt=0.1, classifier: DroneClassifier = None,
        classify_every=5, seed=0, keep_maps_at=(), pp: ProcParams | None = None, verbose=True,
        association: str = "global", frame_log: list | None = None):
    rng = np.random.default_rng(seed)
    B.seed(seed)
    link_by_name = {lk.name: lk for lk in links}
    states = {lk.name: LinkState() for lk in links}
    trackers = {"mono": Tracker(frame_dt), "multi": Tracker(frame_dt)}
    mono_link = next(lk for lk in links if lk.monostatic)
    n_frames = int(round(duration / frame_dt))
    link_hits = defaultdict(lambda: defaultdict(int))
    link_hits_kind = defaultdict(Counter)
    link_false = Counter()
    eval_rows = defaultdict(lambda: defaultdict(list))
    false_tracks = Counter()
    maps = {}
    timing = defaultdict(float)
    class_log = []

    for f in range(n_frames):
        t0 = f * frame_dt
        outs = []
        for lk in links:
            ts = time.perf_counter()
            H, truth = simulate_cpi(cfg, lk, targets, clutter, t0, rng)
            B.synchronize()
            timing["simulate"] += time.perf_counter() - ts
            ts = time.perf_counter()
            out = process_cpi(H, cfg, lk, states[lk.name], pp, keep_maps=(f in keep_maps_at))
            B.synchronize()
            timing["process"] += time.perf_counter() - ts
            del H
            outs.append(out)
            matched = set()
            for d in out["detections"]:
                tr = _match(d, truth, cfg)
                d["truth"] = tr["tid"] if tr else None
                if tr:
                    if tr["tid"] not in matched:
                        link_hits[lk.name][tr["tid"]] += 1
                        link_hits_kind[(lk.name, tr["tid"])][d["kind"]] += 1
                    matched.add(tr["tid"])
                else:
                    link_false[lk.name] += 1
            if f in keep_maps_at:
                maps[(f, lk.name)] = {"rd": out["rd_map_db"], "dets": out["detections"], "truth": truth,
                                      "noise": out["noise_ref"]}

        ts = time.perf_counter()
        meas = {"mono": fuse(outs, link_by_name, multistatic=False),
                "multi": fuse(outs, link_by_name, multistatic=True, association=association)}
        tc = t0 + cfg.n_slow * cfg.pri / 2
        if frame_log is not None:      # per-frame link detections and truth, for tracker benchmarks
            frame_log.append({"t": tc, "outs": [{"link": o["link"], "detections": o["detections"]} for o in outs],
                              "truth": np.array([tg.position(tc)[0] for tg in targets])})
        for mode, trk in trackers.items():
            conf = trk.step(meas[mode], tc)
            truth_pos = {tg.tid: tg.position(tc)[0] for tg in targets}
            used = set()
            for tg in targets:
                best, bd = None, 30.0
                for tr in conf:
                    dd = np.linalg.norm(tr.pos - truth_pos[tg.tid])
                    if dd < bd:
                        best, bd = tr, dd
                if best is not None:
                    used.add(best.tid)
                    eval_rows[mode][tg.tid].append((tc, bd, best.tid))
                else:
                    eval_rows[mode][tg.tid].append((tc, np.nan, None))
            false_tracks[mode] += sum(1 for tr in conf if tr.tid not in used)

            # micro-Doppler classification on confirmed tracks
            if classifier is not None and f % classify_every == 0:
                for tr in conf:
                    est = tr.pos.copy()
                    pg = path_length(mono_link, est[None])[0]
                    ug = _unit(est - mono_link.rx.pos)
                    for mm in (tr.last or {}).get("meas", []):     # raw monostatic gate is ~1 m accurate
                        if mm["link"] == mono_link.name:
                            pg, ug = mm["path"], mm["u"]
                    yb = gated_burst(cfg, mono_link, targets, clutter, tc, pg, ug, rng)
                    feat = burst_features(yb, cfg, mono_link, est, float(np.linalg.norm(tr.vel)), float(est[2]))
                    lab, p = classifier.predict(feat)
                    tr.votes[lab] += p
                    class_log.append((mode, f, tr.tid, lab, p))
        timing["fuse_track_classify"] += time.perf_counter() - ts
        if verbose and (f % 10 == 0 or f == n_frames - 1):
            nconf = {m: sum(t.confirmed for t in trk.tracks) for m, trk in trackers.items()}
            print(f"  frame {f + 1}/{n_frames}  confirmed tracks: mono {nconf['mono']}  multi {nconf['multi']}")

    # ---- summary
    summary = {"frames": n_frames, "device": B.device_name(), "timing_s": dict(timing), "targets": {}}
    tk_final = {m: {tr.tid: tr for tr in trk.tracks} for m, trk in trackers.items()}
    all_hist = {m: trk for m, trk in trackers.items()}
    for tg in targets:
        row = {"type": tg.spec.name, "airframe": tg.spec.airframe, "class_truth": tg.spec.cls}
        for lk in links:
            row[f"Pd_{lk.name}"] = link_hits[lk.name][tg.tid] / n_frames
            row[f"kinds_{lk.name}"] = dict(link_hits_kind[(lk.name, tg.tid)])
        for mode in ("mono", "multi"):
            rows = eval_rows[mode][tg.tid]
            errs = np.array([r[1] for r in rows], float)
            cov = np.mean(np.isfinite(errs))
            row[f"track_coverage_{mode}"] = float(cov)
            row[f"rmse_m_{mode}"] = float(np.sqrt(np.nanmean(errs ** 2))) if cov > 0 else None
            tids = [r[2] for r in rows if r[2] is not None]
            if tids:
                main = Counter(tids).most_common(1)[0][0]
                votes = Counter()
                for (m_, f_, tid, lab, p) in class_log:
                    if m_ == mode and tid in tids:
                        votes[lab] += p
                row[f"class_{mode}"] = votes.most_common(1)[0][0] if votes else "unknown"
            else:
                row[f"class_{mode}"] = None
        summary["targets"][tg.tid] = row
    summary["false_detections_per_frame"] = {k: v / n_frames for k, v in link_false.items()}
    summary["false_tracks_per_frame"] = {k: v / n_frames for k, v in false_tracks.items()}
    histories = {m: [(tr.tid, tr.history, tr.label) for tr in trk.archive + trk.tracks if tr.confirmed]
                 for m, trk in trackers.items()}
    return summary, maps, histories, trackers, eval_rows

