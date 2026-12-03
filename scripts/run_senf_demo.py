"""End-to-end run through the 3GPP-style sensing architecture.

AF request -> NEF -> SenF-C (gNB selection, links, beams) -> SenE x3 (edge GPU:
fronthaul tap, Stage 1 periodogram, Stage 2 detection) -> reports -> SenF-P
(fusion, tracking, micro-Doppler dwells) -> results -> NEF -> AFs.

    python scripts/run_senf_demo.py --out results/ --beam-mode wide
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from droneisac import backend as B  # noqa: E402
from droneisac.config import NRConfig  # noqa: E402
from droneisac.scenario import demo_targets, demo_clutter  # noqa: E402
from droneisac.senf import (make_site, SensingEntity, SenFC, SenFP, NEF, Bus, SensingServiceRequest,  # noqa: E402
                            DwellRequest)
from dataclasses import asdict  # noqa: E402
from droneisac.fronthaul import FronthaulCfg  # noqa: E402
from droneisac.classify import train_and_evaluate  # noqa: E402

COLORS = {"multirotor": "#d62728", "fixed_wing": "#ff7f0e", "bird": "#2ca02c", "vehicle": "#1f77b4",
          "unknown": "#7f7f7f"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--beam-mode", default="wide", choices=["wide", "sweep"])
    ap.add_argument("--iq-width", type=int, default=12, help="fronthaul BFP mantissa bits (0 = no fronthaul model)")
    ap.add_argument("--isolation-db", type=float, default=95.0)
    ap.add_argument("--train", type=int, default=100)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"senf_{a.beam_mode}"
    cfg = NRConfig()
    rng = np.random.default_rng(0)
    B.seed(0)
    print("device:", B.device_name())

    clf, rep, _ = train_and_evaluate(a.train)
    targets, clutter = demo_targets(), demo_clutter()
    iso = a.isolation_db
    sites = [make_site("A", (0, 0, 25), 30, clock_offset_ns=0.0, cfo_hz=0.0, isolation_db=iso),
             make_site("B", (600, 0, 25), 150, clock_offset_ns=35.0, cfo_hz=6.0, isolation_db=iso),
             make_site("C", (300, 520, 25), 270, clock_offset_ns=-20.0, cfo_hz=-4.0, isolation_db=iso)]
    fh = FronthaulCfg(iq_width=a.iq_width) if a.iq_width else None

    bus = Bus()
    senfc = SenFC(sites, trusted_afs=["cuas-ops"], cfg=cfg)
    nef = NEF(trusted_afs=["cuas-ops"])
    req_t = asdict(SensingServiceRequest("R1", "cuas-ops", (300.0, 200.0), 250.0, accuracy_m=10.0))
    req_u = asdict(SensingServiceRequest("R2", "city-app", (250.0, 250.0), 120.0, accuracy_m=20.0))
    ok, conf = senfc.handle_request(bus.send(SensingServiceRequest(**req_t)), via_nef=False, beam_mode=a.beam_mode)
    assert ok, conf
    print("SenF-C session", conf.session_id, "entities", conf.entities, "links", conf.links)
    bus.send(conf)
    rus = senfc.ru_by_name()
    entities = {s.name: SensingEntity(s, cfg, (targets, clutter), fh, None) for s in sites}
    for e in entities.values():
        e.configure(conf, rus, senfc.sites)
    illum = senfc.sessions[conf.session_id]["illum"]
    ipos = senfc.sites[illum].access_ru.pos
    all_links = {lk.name: lk for e in entities.values() for lk in e.links}
    senfp = SenFP(all_links, 0.1, clf)

    n = int(round(a.duration / 0.1))
    map_frame = 40
    ndjson_t, ndjson_u = [], []
    errs = {tg.tid: [] for tg in targets}
    assigned = {tg.tid: [] for tg in targets}
    raw_bits_total = 0
    false_tracks = 0
    t_start = time.time()
    for f in range(n):
        t0 = f * 0.1
        tc = t0 + cfg.n_slow * cfg.pri / 2
        cue = [list((tr.pos - ipos) / np.linalg.norm(tr.pos - ipos)) for tr in senfp.tracker.tracks if tr.confirmed]
        beams = senfc.beam_plan(conf.session_id, f, cue)
        reports = []
        for e in entities.values():
            reps, truth, rb = e.run_cpi(t0, rng, beams, keep_maps=(f == map_frame))
            raw_bits_total += rb
            reports += [bus.send(r) for r in reps]
        conf_tracks = senfp.ingest(reports, tc)
        if f % 5 == 0:
            for tr in conf_tracks:
                d = tr.pos - ipos
                dreq = bus.send(DwellRequest(conf.session_id, illum, tr.tid, float(2 * np.linalg.norm(d)),
                                             list(d / np.linalg.norm(d)), tc))
                dr = entities[illum].dwell(dreq, tc, rng)
                if dr is not None:
                    senfp.classify(tr, bus.send(dr))
        res = bus.send(senfp.result(conf.session_id, tc, conf_tracks, req_t))
        ndjson_t.append(nef.expose(res, req_t))
        ndjson_u.append(nef.expose(res, req_u))
        used = set()
        for tg in targets:
            pt = tg.position(tc)[0]
            best = min(conf_tracks, key=lambda tr: np.linalg.norm(tr.pos - pt), default=None)
            if best is not None and np.linalg.norm(best.pos - pt) < 30:
                errs[tg.tid].append(float(np.linalg.norm(best.pos - pt)))
                assigned[tg.tid].append(best.tid)
                used.add(best.tid)
        false_tracks += sum(1 for tr in conf_tracks if tr.tid not in used)
        if f % 10 == 0:
            print(f"  frame {f + 1}/{n}: {len(conf_tracks)} objects")

    labels = {}
    for tr in senfp.tracker.archive + senfp.tracker.tracks:
        labels[tr.tid] = tr.label
    summary = {"illuminator": illum, "links": conf.links, "beam_mode": a.beam_mode, "fronthaul_iq_width": a.iq_width, "isolation_db": a.isolation_db,
               "wall_s": time.time() - t_start, "frames": n, "targets": {}}
    for tg in targets:
        e = errs[tg.tid]
        main_tid = max(set(assigned[tg.tid]), key=assigned[tg.tid].count) if assigned[tg.tid] else None
        summary["targets"][tg.spec.name] = {"coverage": len(e) / n, "rmse_m": float(np.sqrt(np.mean(np.square(e)))) if e else None,
                                           "class": labels.get(main_tid), "truth_class": tg.spec.cls}
    summary["false_tracks_per_frame"] = false_tracks / n
    cpi_s = cfg.n_slow * cfg.pri
    summary["transport"] = {
        "reports_kbit_per_s": {k: v * 8 / 1e3 / (n * 0.1) for k, v in bus.bytes.items()},
        "raw_iq_if_centralized_Gbit_per_s": raw_bits_total / (n * cpi_s) / 1e9 if fh else None,
        "message_counts": dict(bus.count)}
    (out / f"{tag}_summary.json").write_text(json.dumps(summary, indent=1))
    with open(out / f"{tag}_results_trusted.ndjson", "w") as fo:
        for r in ndjson_t:
            fo.write(json.dumps(r) + "\n")
    with open(out / f"{tag}_results_untrusted.ndjson", "w") as fo:
        for r in ndjson_u:
            fo.write(json.dumps(r) + "\n")
    print(json.dumps(summary, indent=1))
    mono = f"{illum}->{illum}-sense"
    import pickle
    if a.beam_mode == "wide" and mono in entities[illum].last_maps:
        (out / "fan_map.pkl").write_bytes(pickle.dumps(entities[illum].last_maps[mono]))
    if a.beam_mode == "wide" and mono in entities[illum].last_maps:
        plot_fan(entities[illum].last_maps[mono], cfg, out / "range_azimuth_fan.png")


def plot_fan(m, cfg, path):
    ra = m["range_azimuth"]
    P = ra["power_db"] - ra["power_db"].max()
    az = np.deg2rad(ra["boresight_az_deg"] + ra["az_local_deg"])
    rng = np.arange(P.shape[1]) * cfg.path_bin / 2
    keep = rng < 1000
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(projection="polar")
    A_, R_ = np.meshgrid(az, rng[keep], indexing="ij")
    pc = ax.pcolormesh(A_, R_, P[:, keep], vmin=-25, vmax=0, cmap="turbo", shading="auto")
    fig.colorbar(pc, ax=ax, shrink=0.6, label="dB relative to strongest echo")
    ax.set_thetamin(np.degrees(az.min()))
    ax.set_thetamax(np.degrees(az.max()))
    ax.set_title("Stage 2 range-azimuth map, monostatic link (access RU -> co-sited sensing RU),\n"
                 "moving targets only, range in m (8-element azimuth aperture: about 15 deg beams)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
