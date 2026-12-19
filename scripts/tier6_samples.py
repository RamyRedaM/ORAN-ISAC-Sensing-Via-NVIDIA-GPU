"""Sample outputs of Tier 6, release v0.14.0, for the README.

1. ``rotor_rate.png``: rotor rate from per-symbol uplink samples, chain E9's nine drones (60, 100, 140 rev/s x 3
   phases): the v0.13.0 single-rotor fit against the v0.14.0 multi-rotor dictionary fit.
2. ``md_merge.png``: one link's range-rate map of chain E8's scene (pedestrian and a quadcopter with spinning rotors):
   every CFAR peak with v0.13.0 grouping, and the v0.14.0 detections with their merged micro-Doppler lines.
3. ``tbd_study.png``: track-before-detect study (``results/tbd/tbd_study.json``, 3 seeds): the weak drone tracked and
   the false tracks per frame, CFAR only against CFAR plus TBD, per echo level.
4. ``e8_frames.png``: chain E8's scene through the dApp, frame by frame: tracks on the map and false tracks per frame
   with v0.13.0 grouping against the v0.14.0 micro-Doppler merge.
5. ``tbd_links.png``: a plastic quad 13 dB weaker than E8's drone, per link and CPI: detected by CFAR, added by TBD,
   or missed (the per-link value behind audit C61).

v0.14.1 figures, drawn from the recorded studies (no new simulation):

6. ``site_fusion.png``: TR 38.765 scorecard, centre site alone against hard and hybrid fusion with 3 neighbour sites.
7. ``scheduler.png``: missed detection against the downlink resource share at a 0.1 s refresh, per CPI length.
8. ``sector_sweep.png``: detection over a full azimuth sweep, one sector against three sectors pooled.
9. ``long_range.png``: missed detection and position error per ground-range band and height band.

``--only`` picks figures by number (``--only 4,5``); ``samples.json`` keeps the entries of the figures not rerun.

Writes the figures and ``samples.json`` to ``results/tier6_samples``.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from droneisac import e3trace as E  # noqa: E402
from droneisac.micro_doppler_raw import analyse, remove_body, sample_times, slot_samples  # noqa: E402
from droneisac.micro_motion import MicroMotion  # noqa: E402
from droneisac.srs_multistatic import MultiUeSrsSensor, SimTarget, SyntheticCapture  # noqa: E402
from droneisac.sensing_scheduler import TS22137_REFRESH_S as TS  # noqa: E402
from droneisac.srs_sensing import SrsDetectionConfig, detect_cpis  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tier6_samples"
LAM, TX, RX = 3e8 / 3.625e9, (-11.0, 49.0, 1.4), (19.5, 42.0, 1.2)
C_ = ["#1f5f99", "#d9822b", "#3a8f5c", "#8a8a8a"]


def single_rotor_fit(samples, times, rate_grid=np.arange(20.0, 250.0, 1.0), tip_grid=np.arange(400.0, 3200.0, 100.0)):
    """The v0.13.0 rate fit, kept here for the comparison: one two-blade rotor after a per-slot body removal."""
    x = remove_body(samples)
    t, y = times.ravel(), x.ravel()
    y = y / max(np.linalg.norm(y), 1e-30)
    phis = np.linspace(0, np.pi, 12, endpoint=False)
    best = (0.0, 0.0)
    for fr in rate_grid:
        th = 2 * np.pi * fr * t[None, :] + phis[:, None]
        for td in tip_grid:
            a = LAM * td / (2 * np.pi * fr)
            m = sum(np.exp(2j * np.pi * a / LAM * np.cos(th + np.pi * b)) for b in range(2))
            m = m - m.mean(axis=1, keepdims=True)
            v = float((np.abs(m @ y.conj()) / np.maximum(np.linalg.norm(m, axis=1), 1e-30)).max())
            if v > best[0]:
                best = (v, float(fr))
    return best[1]


def fig_rotor(res):
    times = sample_times(40)
    rows = []
    for rps, spd in ((60, 2.0), (100, 3.0), (140, 5.0)):
        for k in range(3):
            mm = MicroMotion("multirotor", speed_mps=spd, rotor_rps=rps, phase=0.7 + 2.1 * k)
            x = slot_samples(lambda t, s=spd: np.array([s * t, 40.0, 8.0]), mm, TX, RX, times, LAM, snr_db=40, seed=23 + k)
            rows.append((rps, k, single_rotor_fit(x, times), analyse(x, times, LAM).rotor_rate_hz))
    res["rotor_rate"] = [{"true": r, "phase": k, "v0_13": o, "v0_14": n} for r, k, o, n in rows]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    xs = np.arange(len(rows))
    ax.bar(xs - 0.2, [r[2] for r in rows], 0.38, color=C_[3], label="v0.13.0: one two-blade rotor")
    ax.bar(xs + 0.2, [r[3] for r in rows], 0.38, color=C_[0], label="v0.14.0: multi-rotor dictionary")
    for i, r in enumerate(rows):
        ax.plot([i - 0.45, i + 0.45], [r[0], r[0]], color="k", lw=1.5)
        ax.fill_between([i - 0.45, i + 0.45], 0.9 * r[0], 1.1 * r[0], color="k", alpha=0.08)
    ax.set_xticks(xs, [f"{r[0]} rev/s\nphase {r[1] + 1}" for r in rows], fontsize=8)
    ax.set_ylabel("rotor rate estimate (rev/s)")
    within = lambda j: np.mean([abs(r[j] - r[0]) / r[0] <= 0.1 for r in rows])  # noqa: E731
    ax.set_title(f"Rotor rate, chain E9's nine drones (black: truth, grey band: +-10 %): "
                 f"within 10 % {within(2):.0%} -> {within(3):.0%}", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "rotor_rate.png", dpi=130)
    plt.close(fig)


def fig_merge(res):
    person = SimTarget("pedestrian", ((-12.0, 38.5, 1.0), (14.0, 38.5, 1.0)), 1.3, -6.0,
                       micro=MicroMotion("human", speed_mps=1.3, phase=0.4))
    drone = SimTarget("drone", ((-10.0, 50.0, 8.0), (8.0, 34.0, 8.0)), 3.5, -11.0,
                      micro=MicroMotion("multirotor", speed_mps=3.5, rotor_rps=110.0, phase=1.3))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        SyntheticCapture(targets=[person, drone], duration_s=1.6, seed=23).write(d)
        sen = MultiUeSrsSensor(d / "network.json")
        lk = [x for x in sen.links if x.imsi][1]
        tr = E.E3Trace(d / "srs_iq.trace")
        H, t, _, ue = tr.read_csi(imsi=lk.imsi, start=0, stop=128 * 3)
        tr.close()
        tg = dict(E.load_targets(d / "world.json"))
    kw = dict(tone_spacing_hz=60e3, slot_rate_hz=400.0, wavelength_m=LAM, array=(lk.n_rows, lk.n_cols, lk.dh_m, 0.0))
    old, _, maps = detect_cpis(H, t - t[0], cfg=SrsDetectionConfig(cpi_slots=128, hop_slots=128, md_path_m=None),
                               keep_maps=True, **kw)
    new, times, _ = detect_cpis(H, t - t[0], cfg=SrsDetectionConfig(cpi_slots=128, hop_slots=128), **kw)
    k = 1
    tc, P, ax = maps[k]
    o = [x for x in old if abs(x.t_s - tc) < 1e-6 and x.snr_db >= 13]
    n = [x for x in new if abs(x.t_s - tc) < 1e-6 and x.snr_db >= 13]
    ex = lambda q: (np.linalg.norm(q - lk.tx_pos) + np.linalg.norm(q - lk.rx_pos)  # noqa: E731
                    - np.linalg.norm(np.subtract(lk.tx_pos, lk.rx_pos)))
    truth = {nm: ex(g(tc)[0]) for nm, g in tg.items()}
    res["md_merge"] = {"link": lk.imsi, "cpi_time_s": round(float(tc), 3), "peaks_v0_13": len(o), "detections_v0_14": len(n),
                       "lines_per_detection": [len(x.md_rates_mps) for x in n], "truth_path_m": {a: round(b, 1) for a, b in truth.items()}}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    Pd = 10 * np.log10(P / np.median(P) + 1e-12)
    for a, title, dets in ((axs[0], f"v0.13.0: {len(o)} detections, each rotor line its own", o),
                           (axs[1], f"v0.14.0: {len(n)} detections, lines merged into their target", n)):
        a.imshow(Pd, aspect="auto", origin="lower", cmap="Greys", vmin=0, vmax=35,
                 extent=[ax.excess_m[0], ax.excess_m[-1], ax.rate_mps[-1], ax.rate_mps[0]])
        for nm, e0 in truth.items():
            a.axvline(e0, color=C_[2] if nm == "drone" else C_[1], lw=1, ls="--", label=f"{nm} (truth path)")
        for x in dets:
            a.plot(x.excess_path_m, x.rate_mps, "o", mfc="none", mec=C_[0], ms=9, mew=1.8)
            for r in x.md_rates_mps:
                a.plot([x.excess_path_m, x.excess_path_m], [x.rate_mps, r], color=C_[0], lw=0.8, alpha=0.6)
                a.plot(x.excess_path_m, r, "x", color=C_[0], ms=5)
        a.set_xlim(0, 70)
        a.set_title(title, fontsize=9.5)
        a.set_xlabel("excess path (m)")
    axs[0].set_ylabel("bistatic rate (m/s)")
    axs[0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle(f"One link of chain E8's scene, CPI at {tc:.2f} s (circles: detections; crosses: merged micro-Doppler lines)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "md_merge.png", dpi=130)
    plt.close(fig)


def fig_tbd(res):
    d = json.loads((ROOT / "results" / "tbd" / "tbd_study.json").read_text())
    levels = sorted(d["levels"], key=float, reverse=True)
    agg = {}
    for lv in levels:
        seeds = d["levels"][lv]
        for m in ("cfar", "tbd"):
            agg[(lv, m)] = (np.mean([s[m]["drone_tracked"] for s in seeds.values()]),
                            np.mean([s[m]["false_per_frame"] for s in seeds.values()]))
    free = {m: np.mean([s[m]["false_per_frame"] for s in d["drone_free"].values()]) for m in ("cfar", "tbd")}
    res["tbd"] = {"levels_db": levels, "mean_over_seeds": {f"{lv} {m}": [round(a, 3), round(b, 3)] for (lv, m), (a, b) in agg.items()},
                  "drone_free_false_per_frame": {m: round(v, 3) for m, v in free.items()}, "seeds": len(d["drone_free"])}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    xs = np.arange(len(levels))
    for j, (a, lab) in enumerate(((axs[0], "weak drone tracked (share of frames)"), (axs[1], "false tracks per frame"))):
        a.bar(xs - 0.2, [agg[(lv, "cfar")][j] for lv in levels], 0.38, color=C_[3], label="CFAR only")
        a.bar(xs + 0.2, [agg[(lv, "tbd")][j] for lv in levels], 0.38, color=C_[0], label="CFAR + TBD")
        a.set_xticks(xs, [f"{lv} dB" for lv in levels])
        a.set_xlabel("drone echo (relative to the direct path at 1 m)")
        a.set_title(lab, fontsize=10)
    axs[1].axhline(free["cfar"], color=C_[3], ls=":", lw=1)
    axs[1].axhline(free["tbd"], color=C_[0], ls=":", lw=1, label="drone-free scene")
    axs[0].legend(fontsize=8)
    axs[1].legend(fontsize=8)
    fig.suptitle(f"Track-before-detect, dApp path, {res['tbd']['seeds']} seeds (results/tbd/tbd_study.json)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "tbd_study.png", dpi=130)
    plt.close(fig)


def fig_e8_frames(res):
    from droneisac.dapp_core import SrsDappCore, replay_trace
    from droneisac.metrics import score_tracks
    from droneisac.srs_multistatic import MultiUeConfig
    person = SimTarget("pedestrian", ((-12.0, 38.5, 1.0), (14.0, 38.5, 1.0)), 1.3, -6.0,
                       micro=MicroMotion("human", speed_mps=1.3, phase=0.4))
    drone = SimTarget("drone", ((-10.0, 50.0, 8.0), (8.0, 34.0, 8.0)), 3.5, -11.0,
                      micro=MicroMotion("multirotor", speed_mps=3.5, rotor_rps=110.0, phase=1.3))
    runs = {}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        SyntheticCapture(targets=[person, drone], duration_s=4.8, seed=23).write(d)
        tg = dict(E.load_targets(d / "world.json"))
        for name, md in (("v0.13.0 grouping", None), ("v0.14.0 merge", 1.6)):
            cfg = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=128, md_path_m=md), height_mode="elevation")
            fr = replay_trace(SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu", cfg=cfg), d / "srs_iq.trace")[1]
            times = [f["time_s"] for f in fr]
            est = [np.array([t["position_m"] for t in f["tracks"]]).reshape(-1, 3) for f in fr]
            truths = [np.stack([g(t)[0] for g in tg.values()]) for t in times]
            false = [int(round(score_tracks([e], [tr.reshape(-1)])["false_per_frame"])) for e, tr in zip(est, truths)]
            sc = score_tracks(est, [x.reshape(-1) for x in truths])
            runs[name] = {"times": times, "est": est, "false": false, "score": sc}
    res["e8_frames"] = {k: {"false_per_frame": round(float(v["score"]["false_per_frame"]), 3),
                            "target_tracked": round(float(v["score"]["target_tracked"]), 3),
                            "false_by_frame": v["false"]} for k, v in runs.items()}
    fig = plt.figure(figsize=(12, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15])
    for k, (name, r) in enumerate(runs.items()):
        a = fig.add_subplot(gs[0, k])
        for nm, g in tg.items():
            tt = np.linspace(0, 4.8, 60)
            p = np.stack([g(t)[0] for t in tt])
            a.plot(p[:, 0], p[:, 1], color=C_[2] if nm == "drone" else C_[1], lw=2.5, alpha=0.6, label=f"{nm} (truth)")
        allp = np.concatenate([e for e in r["est"] if len(e)] or [np.zeros((0, 3))])
        a.scatter(allp[:, 0], allp[:, 1], s=9, color=C_[0], label="track positions, every frame")
        a.set_xlim(-45, 45)
        a.set_ylim(0, 85)
        a.set_aspect("equal")
        a.set_title(f"{name}: {r['score']['false_per_frame']:.2f} false tracks per frame", fontsize=9.5)
        a.set_xlabel("x (m)")
        if k == 0:
            a.set_ylabel("y (m)")
            a.legend(fontsize=7, loc="lower left")
    a = fig.add_subplot(gs[0, 2])
    for j, (name, r) in enumerate(runs.items()):
        a.step(r["times"], r["false"], where="mid", color=[C_[3], C_[0]][j], lw=2, label=name)
    a.set_xlabel("time (s)")
    a.set_ylabel("false tracks (no target within 3 m, horizontal)")
    a.set_title("False tracks, frame by frame", fontsize=9.5)
    a.legend(fontsize=8)
    fig.suptitle("Chain E8's scene through the dApp (pedestrian, quadcopter at 8 m with spinning rotors), elevation mode",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "e8_frames.png", dpi=130)
    plt.close(fig)


def fig_tbd_links(res):
    from droneisac.srs_multistatic import MultiUeConfig
    from droneisac.tbd import TbdConfig
    person = SimTarget("pedestrian", ((-12.0, 38.5, 1.0), (14.0, 38.5, 1.0)), 1.3, -6.0)
    quad = SimTarget("plastic_quad", ((-10.0, 50.0, 10.0), (8.0, 34.0, 10.0)), 4.0, -24.0,
                     micro=MicroMotion("multirotor", speed_mps=4.0, rotor_rps=120.0, blade_amp=0.03, phase=0.9))
    grid = {}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        SyntheticCapture(targets=[person, quad], duration_s=4.8, seed=11).write(d)
        g = dict(E.load_targets(d / "world.json"))["plastic_quad"]
        for mode in ("cfar", "tbd"):
            cfg = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=64), height_mode="elevation",
                                tbd=TbdConfig() if mode == "tbd" else None)
            per = MultiUeSrsSensor(d / "network.json", cfg).detect(d / "srs_iq.trace")
            times = per[0].cpi_times
            M = np.zeros((len(per), len(times)), int)              # 0 missed, 1 CFAR, 2 TBD
            for li, ld in enumerate(per):
                lk = ld.link
                ex = lambda q: (np.linalg.norm(q - lk.tx_pos) + np.linalg.norm(q - lk.rx_pos)  # noqa: E731
                                - np.linalg.norm(lk.tx_pos - lk.rx_pos))
                for k, tc in enumerate(times):
                    e0 = ex(g(tc)[0])
                    r0 = (ex(g(tc + 0.05)[0]) - e0) / 0.05
                    hit = [x for x in ld.dets if abs(x.t_s - tc) < 1e-6 and abs(x.excess_path_m - e0) < 2.5
                           and abs(x.rate_mps - r0) < 1.5]
                    M[li, k] = 0 if not hit else (2 if all(x.tbd for x in hit) else 1)
            grid[mode] = (times, M, [ld.imsi[-4:] for ld in per])
    share = {m: float(np.mean((grid[m][1] > 0).sum(0) >= 2)) for m in grid}
    res["tbd_links"] = {"frames_seen_on_2plus_links": {m: round(v, 3) for m, v in share.items()},
                        "link_cpis_detected": {m: round(float(np.mean(grid[m][1] > 0)), 3) for m in grid}}
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#eeeeee", C_[3], C_[0]])
    fig, axs = plt.subplots(2, 1, figsize=(11, 4.2), sharex=True)
    for a, (m, lab) in zip(axs, (("cfar", "CFAR only"), ("tbd", "CFAR + track-before-detect"))):
        times, M, names = grid[m]
        a.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest",
                 extent=[times[0], times[-1], len(names) - 0.5, -0.5])
        a.set_yticks(range(len(names)), [f"UE ..{n}" for n in names], fontsize=8)
        a.set_title(f"{lab}: drone seen on 2 or more links in {share[m]:.0%} of CPIs "
                    f"(grey: CFAR detection, blue: added by TBD, light: missed)", fontsize=9.5)
    axs[1].set_xlabel("time (s)")
    fig.suptitle("Plastic quad 13 dB weaker than chain E8's drone: is it detected on each base-station link?", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "tbd_links.png", dpi=130)
    plt.close(fig)


def _j(rel):
    return json.loads((ROOT / "results" / rel).read_text())


def fig_site_fusion(res):
    r = _j("site_fusion/site_fusion.json")
    modes = [("centre", "centre site alone"), ("hard", "3 neighbours, hard union"), ("hybrid", "3 neighbours, hybrid")]
    mets = [("missed_detection", "missed detection"), ("false_alarm_type1", "false alarm type 1"),
            ("false_alarm_type2", "false alarm type 2")]
    res["site_fusion"] = {m: {k: round(r["modes"][m][mode][k], 4) for k, _ in mets for mode in ("single_cpi",)} for m, _ in modes}
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    for a, mode, title in ((axs[0], "single_cpi", "single CPI"), (axs[1], "tracked", "tracked over 6 CPIs")):
        xs = np.arange(len(mets))
        for k, (m, lab) in enumerate(modes):
            v = [r["modes"][m][mode][key] or 0.0 for key, _ in mets]
            a.bar(xs + (k - 1) * 0.27, v, 0.26, color=[C_[3], C_[1], C_[0]][k], label=lab)
            for x, y in zip(xs + (k - 1) * 0.27, v):
                a.text(x, y + 0.005, f"{y:.0%}" if y >= 0.1 else f"{y:.1%}", ha="center", fontsize=7)
        a.axhline(0.05, color="k", ls=":", lw=1)
        a.text(-0.42, 0.055, "TR 38.765 objective 5 %", fontsize=7, ha="left")
        a.set_xticks(xs, [lab for _, lab in mets])
        a.set_title(title, fontsize=10)
    axs[0].legend(fontsize=8, loc="upper right")
    n = r["modes"]["centre"]["single_cpi"]["targets"]
    fig.suptitle(f"TR 38.765 profile, {n} UAVs in 20 drops and 10 target-free drops: fusion across sites (item 6.4)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "site_fusion.png", dpi=130)
    plt.close(fig)


def fig_scheduler(res):
    r = _j("scheduler/scheduler_study.json")
    tr = r["tradeoff_at_0.1s"]
    fu = r.get("with_site_fusion", {})
    res["scheduler"] = {"plan_centre": r["plan"], "plan_with_site_fusion": fu.get("plan")}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0))
    a = axs[0]
    a.plot([x["resource_share"] * 100 for x in tr], [x["missed_detection"] * 100 for x in tr], "o-", color=C_[3], label="centre site alone")
    for x in tr:
        a.annotate(f"{x['cpi_ms']:.0f} ms", (x["resource_share"] * 100, x["missed_detection"] * 100), textcoords="offset points",
                   xytext=(6, 4), fontsize=8)
    if fu:
        n, m = next(iter(fu["measured"].items()))
        sh = int(n) * 0.5e-3 / 14 / 0.1 * 100
        a.plot([sh], [m["missed_detection"] * 100], "*", ms=14, color=C_[0], label="hybrid fusion, 3 neighbour sites")
    a.axhline(5, color="k", ls=":", lw=1)
    a.axvline(5, color="k", ls=":", lw=1)
    a.set_xlabel("downlink resource share per site (%)")
    a.set_ylabel("missed detection (%)")
    a.set_title("refresh every 0.1 s (TS 22.137 category 4)", fontsize=10)
    a.legend(fontsize=8)
    a = axs[1]
    rows = fu.get("plan", []) or r["plan"]
    names = [x["service"] for x in rows if x.get("feasible")]
    a.bar(range(len(names)), [x["resource_share"] * 100 for x in rows if x.get("feasible")], color=C_[0])
    for i, x in enumerate([x for x in rows if x.get("feasible")]):
        a.text(i, x["resource_share"] * 100 + 0.1, f"{x['throughput_lost_mbps']:.1f} Mbit/s\nmissed {x['missed_detection']:.0%}",
               ha="center", fontsize=7.5)
    a.axhline(5, color="k", ls=":", lw=1)
    a.set_xticks(range(len(names)), [f"{n_}\n{TS[n_]:g} s" for n_ in names])
    a.set_ylabel("resource share per site (%)")
    a.set_ylim(0, 6.5)
    a.set_title("chosen schedule per TS 22.137 refresh rate (with hybrid fusion)", fontsize=10)
    fig.suptitle("Sensing scheduler: what detection costs in downlink resources (item 6.6)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "scheduler.png", dpi=130)
    plt.close(fig)


def fig_sector_sweep(res):
    r = _j("sector_sweep/sector_sweep.json")
    res["sector_sweep"] = r["summary"]
    th = np.radians([x["bearing_deg"] for x in r["rows"]])
    fig = plt.figure(figsize=(10.5, 4.2))
    for k, (name, col) in enumerate((("one sector", C_[3]), ("three sectors, not pooled", C_[1]), ("three sectors pooled", C_[0]))):
        a = fig.add_subplot(1, 3, k + 1, projection="polar")
        det = np.array([x[name]["detected"] for x in r["rows"]])
        dup = np.array([x[name]["duplicates"] for x in r["rows"]])
        a.bar(th, np.where(det, 1.0, 0.0), width=np.radians(9), color=col, alpha=0.85)
        a.bar(th, -0.0 + dup * 0.3, width=np.radians(9), bottom=1.0, color="#c0392b", alpha=0.8)
        a.set_ylim(0, 2.0)
        a.set_yticks([])
        a.set_theta_zero_location("E")
        sm = r["summary"][name]
        a.set_title(f"{name}\n{sm['bearings_detected']}/{sm['bearings']} bearings, {sm['duplicates']} duplicates", fontsize=9)
    fig.suptitle("Full azimuth sweep around one site (UAV at 150 m, 80 m height; red: duplicate reports) (item 6.7)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "sector_sweep.png", dpi=130)
    plt.close(fig)


def fig_long_range(res):
    r = _j("long_range/long_range_study.json")
    br, bh = r["by_range_km"], r["by_height_m"]
    keys = list(br)
    res["long_range"] = {k: {m: v[m] for m in ("missed_detection", "horizontal_error_p90_m", "vertical_error_p90_m")} for k, v in br.items()}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0))
    xs = np.arange(len(keys))
    for j, (h, col) in enumerate(zip(bh, (C_[1], C_[2], C_[0]))):
        axs[0].plot(xs, [(bh[h][k]["missed_detection"] or 0) * 100 for k in keys], "o-", color=col, label=f"height {h} m")
    axs[0].plot(xs, [br[k]["missed_detection"] * 100 for k in keys], "k--", lw=1.5, label="all heights")
    axs[0].axhline(5, color="k", ls=":", lw=1)
    axs[0].axvspan(4.5, 5.5, color="#eeeeee")
    axs[0].text(5, 50, "beyond the\n2.5 km range\nambiguity", ha="center", fontsize=8)
    axs[0].set_ylabel("missed detection (%)")
    for key, lab, col in (("horizontal_error_p90_m", "horizontal", C_[0]), ("vertical_error_p90_m", "vertical", C_[1])):
        axs[1].plot(xs[:5], [br[k][key] for k in keys[:5]], "o-", color=col, label=f"{lab}, 90th percentile")
    axs[1].axhline(10, color="k", ls=":", lw=1)
    axs[1].text(0, 10.4, "TR 38.765 objective 10 m", fontsize=7.5)
    axs[1].set_ylabel("position error (m)")
    for a in axs:
        a.set_xticks(xs, [f"{k} km" for k in keys], fontsize=8)
        a.set_xlabel("ground range")
        a.legend(fontsize=7.5)
    fig.suptitle(f"One site, small UAVs at 0.25 to 3 km and 25 to 300 m ({sum(v['uavs'] for v in br.values())} UAVs, single CPI) (item 6.8)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "long_range.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default="1,2,3,4,5,6,7,8,9", help="figure numbers to (re)make")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "samples.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    todo = {int(x) for x in a.only.split(",")}
    for n, fn in ((3, fig_tbd), (2, fig_merge), (1, fig_rotor), (4, fig_e8_frames), (5, fig_tbd_links), (6, fig_site_fusion),
                  (7, fig_scheduler), (8, fig_sector_sweep), (9, fig_long_range)):
        if n in todo:
            fn(res)
    f.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
