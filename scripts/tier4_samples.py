"""Sample outputs of the Tier 4 features, from real runs (for the README and reviewers).

Writes ``results/tier4_samples/``:
  tr38765_drop.png          one TR 38.765 drop: the centre site's three sectors, 15 UAVs, what was detected
  tr38765_scorecard.png     the scorecard against the six TR 38.765 objectives (from results/tr38765)
  level_c_d_report.json     one CPI's sensing report at Level C (per path) and Level D (per object), and sizes
  sensing_service_flow.json a TS 23.137 session: request, refusals, selection, modify, fulfilment, exposure
  sealed_report.txt         a sensing report sealed for the SenE-to-SenF link, and the same report opened

    python scripts/tier4_samples.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from droneisac import tr38765 as T  # noqa: E402
from droneisac.measurement_levels import LevelC, LevelD, level_sizes  # noqa: E402

OUT = ROOT / "results" / "tier4_samples"


def _j(o):
    if isinstance(o, np.ndarray):
        return [round(float(x), 3) for x in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float):
        return round(o, 3)
    raise TypeError(type(o))


def drop_sample():
    """Run one drop with a spy on the per-sector detections; plot it; return a Level C / D report."""
    p = T.Profile()
    cfg = p.nr()
    nodes = T.sector_nodes(p)
    rng = np.random.default_rng(0)
    t_eval = (p.frames + p.background_frames + 1) * p.frame_dt_s
    tg = T.drop(rng, p, t_eval)
    seen = []
    orig = T.fuse

    def spy(outs, by, multistatic=False):
        seen.append(outs)
        return orig(outs, by, multistatic=multistatic)
    T.fuse = spy
    try:
        res = T.run_drop(p, cfg, nodes, tg, T._clutter(np.random.default_rng(0)), rng, t_eval)
    finally:
        T.fuse = orig
    truth = np.array([t.position(t_eval)[0] for t in tg])
    est = np.array([d["pos"] for d in res["detections"]]).reshape(-1, 3)
    pairs = T.associate(est, truth, p.gate_m)
    hit = {i for i, _ in pairs}
    used = {j for _, j in pairs}

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})
    r = p.cell_radius_m
    hx = [r * np.cos(np.radians(a)) for a in range(0, 361, 60)]
    hy = [r * np.sin(np.radians(a)) for a in range(0, 361, 60)]
    ax[0].plot(hx, hy, color="0.6", lw=1)
    for b in (90, 210, 330):                                            # sector borders
        ax[0].plot([0, r * np.cos(np.radians(b))], [0, r * np.sin(np.radians(b))], color="0.8", lw=1, ls="--")
    for k, az in enumerate(p.sectors_deg):
        ax[0].annotate(f"sector {k + 1}\n{az:.0f} deg", xy=(0.62 * r * np.cos(np.radians(az)), 0.62 * r * np.sin(np.radians(az))),
                       ha="center", color="0.45", fontsize=8)
    ax[0].scatter([0], [0], marker="^", s=140, color="k", zorder=5, label="gNB, 25 m, three sectors")
    det_t = truth[sorted(hit)]
    mis_t = truth[[i for i in range(len(truth)) if i not in hit]]
    ax[0].scatter(det_t[:, 0], det_t[:, 1], s=70, facecolors="none", edgecolors="tab:green", lw=1.8, label="UAV detected")
    if len(mis_t):
        ax[0].scatter(mis_t[:, 0], mis_t[:, 1], s=80, marker="x", color="tab:red", lw=2, label="UAV missed")
    ax[0].scatter(est[:, 0], est[:, 1], s=14, color="tab:blue", zorder=6, label="detection (single CPI)")
    fa = est[[j for j in range(len(est)) if j not in used]]
    if len(fa):
        ax[0].scatter(fa[:, 0], fa[:, 1], s=40, marker="s", color="tab:orange", label="false detection")
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("x (m)")
    ax[0].set_ylabel("y (m)")
    ax[0].set_title("One TR 38.765 drop, top view")
    ax[0].legend(loc="lower left", fontsize=8)
    o = np.array([0, 0, p.bs_height_m])
    rng_t = np.linalg.norm(truth - o, axis=1)
    ax[1].scatter(rng_t[sorted(hit)], truth[sorted(hit), 2], s=70, facecolors="none", edgecolors="tab:green", lw=1.8, label="UAV detected")
    if len(mis_t):
        ax[1].scatter(np.linalg.norm(mis_t - o, axis=1), mis_t[:, 2], s=80, marker="x", color="tab:red", lw=2, label="UAV missed")
    ax[1].scatter(np.linalg.norm(est - o, axis=1), est[:, 2], s=14, color="tab:blue", zorder=6, label="detection")
    ax[1].axhspan(25, 300, color="0.93", zorder=0, label="drop heights, 25 to 300 m")
    ax[1].set_xlabel("range from the gNB (m)")
    ax[1].set_ylabel("height (m)")
    ax[1].set_title("Same drop: range and height")
    ax[1].legend(loc="upper left", fontsize=8)
    fig.suptitle(f"UMa-AV, 500 m ISD, 4 GHz, 100 MHz, RCS model 1: {len(hit)} of {len(truth)} UAVs detected, "
                 f"{len(fa)} false detections, horizontal error p90 "
                 f"{np.percentile([np.linalg.norm(est[j][:2] - truth[i][:2]) for i, j in pairs], 90):.2f} m", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "tr38765_drop.png", dpi=130)
    plt.close(fig)

    # one sector's last-CPI detections as a Level C report, and the drop's detections as Level D objects
    out = seen[-1][0]
    raw = [d for d in out["detections"]][:6]
    lc = LevelC()
    paths = []
    for d in raw:
        q = lc.quantize(d)
        u = q["u"]
        paths.append({"kind": d["kind"], "delay_units_2^2Tc": int(round(q["path"] / lc.path_step_m)),
                      "path_m": round(q["path"], 3), "radial_velocity_kmh": None if not np.isfinite(q["path_rate"]) else int(round(q["path_rate"] / 2 / (1000 / 3600))),
                      "azimuth_deg": round(float(np.degrees(np.arctan2(u[1], u[0])) % 360), 1),
                      "zenith_deg": round(float(np.degrees(np.arccos(np.clip(u[2], -1, 1)))), 1), "snr_db": q["snr_db"]})
    ld = LevelD()
    objs = []
    for k, d in enumerate(res["tracks"][:4]):
        enc = ld.encode(d["pos"], d["vel"])
        dec_p, dec_v = ld.decode(enc)
        objs.append({"object_id": k + 1, "ts23032_fields": enc, "decoded_position_m": dec_p, "decoded_velocity_mps": dec_v,
                     "position_before_m": d["pos"], "velocity_before_mps": d["vel"]})
    sizes = level_sizes(nodes[0].array.n, cfg.n_slow, cfg.n_sc, cfg.n_range_keep, len(out["detections"]), len(res["tracks"]))
    return {"profile": "TR 38.765 UMa-AV, sector 1, last CPI of drop 1",
            "level_C1": {"measurement": "per detected path: delay, radial velocity, 3-D angle, power", "link": out["link"],
                         "paths_shown": len(paths), "paths_in_report": len(out["detections"]), "paths": paths},
            "level_D": {"measurement": "per object: TS 23.032 ellipsoid point with altitude and horizontal-with-vertical velocity",
                        "reference_point": {"lat_deg": ld.ref_lat_deg, "lon_deg": ld.ref_lon_deg}, "objects": objs},
            "bits_per_report": {k: int(v) for k, v in sizes.items()},
            "bytes_per_report": {k.replace("_bits", "_bytes"): round(v / 8, 1) for k, v in sizes.items()}}


def scorecard_figure():
    r = json.loads((ROOT / "results" / "tr38765" / "scorecard.json").read_text())
    c, t, obj = r["single_cpi"], r["tracked"], r["objectives"]
    rates = [("missed_detection", "Missed\ndetection"), ("false_alarm_type1", "False alarm\ntype 1"), ("false_alarm_type2", "False alarm\ntype 2")]
    errs = [("horizontal_error_p90_m", "Horizontal\nerror (m)"), ("vertical_error_p90_m", "Vertical\nerror (m)"), ("velocity_error_p90_mps", "Velocity\nerror (m/s)")]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for a, rows, scale, unit in ((ax[0], rates, 100, "%"), (ax[1], errs, 1, "")):
        x = np.arange(len(rows))
        v1 = [c[k] * scale for k, _ in rows]
        v2 = [t[k] * scale for k, _ in rows]
        a.bar(x - 0.18, v1, 0.36, color="tab:blue", label="single CPI (radial velocity)")
        a.bar(x + 0.18, v2, 0.36, color="tab:gray", label="tracked (3-D velocity)")
        for i, (k, _) in enumerate(rows):
            a.plot([i - 0.42, i + 0.42], [obj[k] * scale] * 2, color="tab:red", lw=2, label="TR 38.765 objective" if i == 0 else None)
            for dx, v in ((-0.18, v1[i]), (0.18, v2[i])):
                a.text(i + dx, v, f"{v:.1f}{unit}" if v >= 1 else f"{v:.2f}{unit}", ha="center", va="bottom", fontsize=8)
        a.set_xticks(x)
        a.set_xticklabels([n for _, n in rows])
        a.legend(fontsize=8, loc="upper left" if a is ax[1] else "upper right")
    ax[0].set_ylabel("percent (90 % confidence objective: 5 %)")
    ax[1].set_ylabel("90th percentile")
    ax[1].set_yscale("symlog", linthresh=1)
    ax[1].set_ylim(0, 300)
    fig.suptitle(f"TR 38.765 scorecard: {c['drops']} drops, {c['targets']} UAVs, {c['target_free_drops']} target-free drops (simulation)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "tr38765_scorecard.png", dpi=130)
    plt.close(fig)


def service_flow():
    from droneisac.config import NRConfig
    from droneisac.scenario import demo_clutter, demo_targets
    from droneisac.senf import SenFP, SensingEntity, make_site
    from droneisac.sensing_security import AuthorizationServer, ExclusionZone, SealedLink
    from droneisac.sensing_service import SensingArea, SensingFunction, SensingQoS, SensingRequest, SiteCapability
    cfg = NRConfig()
    rng = np.random.default_rng(23)
    sites = [make_site("A", (0, 0, 25), 30), make_site("B", (600, 0, 25), 150, clock_offset_ns=35.0, cfo_hz=6.0),
             make_site("C", (300, 520, 25), 270, clock_offset_ns=-20.0, cfo_hz=-4.0)]
    caps = {"A": SiteCapability(1.0, 0.5, 0.14, 0.05), "B": SiteCapability(1.0, 0.5, 0.14, 0.05),
            "C": SiteCapability(1.0, 0.5, 0.14, 0.05, load=0.95)}
    auth = AuthorizationServer()
    sf = SensingFunction(sites, caps, trusted_afs=["cuas-ops"], auth=auth,
                         exclusion=[ExclusionZone((150.0, 100.0), 40.0, name="school")], retention_s=300)
    tok_ops = auth.issue("cuas-ops")
    tok_city = auth.issue("city-app", area={"center": [300, 200], "radius_m": 400})
    area = SensingArea((300.0, 200.0), 250.0, (0.0, 300.0))
    log = {"request": {**asdict(SensingRequest("R1", "city-app", area, SensingQoS(10.0, 5.0, 0.15, 0.05, 0.1), (0.0, 600.0))),
                       "token": tok_city[:24] + "...", "area_ts23032": area.geodetic()}}
    refusals = {}
    for name, req, via in (("untrusted AF straight to SenF", SensingRequest("R2", "city-app", area, token=tok_city), False),
                           ("forged token", SensingRequest("R3", "city-app", area, token=tok_city[:-4] + "AAAA"), True),
                           ("accuracy finer than any gNB can do", SensingRequest("R4", "cuas-ops", area, SensingQoS(0.2), token=tok_ops), False),
                           ("missed-detection limit below capability", SensingRequest("R5", "cuas-ops", area, SensingQoS(10.0, 5.0, 0.05), token=tok_ops), False)):
        refusals[name] = sf.request(req, via_nef=via)[1]
    log["refused"] = refusals
    ok, m = sf.request(SensingRequest("R1", "city-app", area, SensingQoS(10.0, 5.0, 0.15, 0.05, 0.1), (0.0, 600.0), token=tok_city), via_nef=True)
    log["accepted"] = {"measurement_id": m.measurement_id, "selected_gnbs": m.entities, "excluded": "C: no sensing resources left (load 95 %)",
                       "links": m.config.links, "reference_signal": m.config.rs}
    targets, clutter = demo_targets(), demo_clutter()
    ents = {s.name: SensingEntity(s, cfg, (targets, clutter), None, None) for s in sites}
    rus = sf.senfc.ru_by_name()
    for e in ents.values():
        e.configure(m.config, rus, sf.senfc.sites)
    senfp = SenFP({lk.name: lk for e in ents.values() for lk in e.links}, 0.1, None)
    key = SealedLink(entity="A")
    opener = SealedLink(key.key, entity="A")
    sealed_txt = ""
    for f in range(6):
        t0 = f * 0.1
        tc = t0 + cfg.n_slow * cfg.pri / 2
        if f == 4:
            ok2, m = sf.modify(m.measurement_id, now=tc, area=SensingArea((260.0, 180.0), 200.0, (0.0, 300.0)))
            log["modified"] = {"ok": ok2, "version": m.version, "effective_from_s": round(tc, 3), "history": m.history}
        reps = []
        for name, e in ents.items():
            if name not in m.entities:
                continue
            for r in e.run_cpi(t0, rng)[0]:
                if name == "A" and not sealed_txt:
                    blob = key.seal(r.__dict__)
                    opened = opener.open(blob)
                    sealed_txt = ("Sealed SenE A -> SenF report (AES-256-GCM): 8-byte counter | 12-byte nonce | ciphertext + tag\n"
                                  f"{len(blob)} bytes, first 96 as hex:\n" +
                                  "\n".join(blob[i:i + 32].hex(" ") for i in range(0, 96, 32)) +
                                  "\n\nThe same report after opening (first detection shown):\n" +
                                  json.dumps({k: (v if k != "detections" else v[:1]) for k, v in opened.items()}, indent=1, default=_j)[:1400] + "\n")
                reps.append(r.__dict__)
        conf = senfp.ingest(reps, tc)
        res = senfp.result(m.config.session_id, tc, conf, sf._legacy(m.request, m.request.af_id)).__dict__
        ful = sf.fulfilment(m.measurement_id, res, tc)
        exp = sf.expose(m.measurement_id, res, tc)
        if f in (3, 5):
            log[f"frame_{f}"] = {"t_s": round(tc, 3), "objects_from_senf_p": len(res["objects"]),
                                 "fulfilment": ful, "exposed_to_city_app": exp}
    return log, sealed_txt


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = drop_sample()
    (OUT / "level_c_d_report.json").write_text(json.dumps(rep, indent=1, default=_j) + "\n")
    scorecard_figure()
    flow, sealed = service_flow()
    (OUT / "sensing_service_flow.json").write_text(json.dumps(flow, indent=1, default=_j) + "\n")
    (OUT / "sealed_report.txt").write_text(sealed)
    print("written:", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
