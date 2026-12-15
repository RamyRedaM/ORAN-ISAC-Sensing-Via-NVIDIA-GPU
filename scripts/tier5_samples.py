"""Sample outputs of the Tier 5 features, from real runs (for the README).

Writes ``results/tier5_samples/``:
  pusch_maps.png          one UE link, one CPI: range-Doppler maps from SRS, PUSCH FDMA and PUSCH TDMA (Scene B)
  pusch_tracks.png        Scene B top view: truth and confirmed tracks from SRS 400/s, PUSCH TDMA and PUSCH FDMA
  pusch_unfolding.png     fast-car scene: reported against true bistatic rate per detection, SRS 400/s, PUSCH
                          FDMA folded and unfolded
  pusch_e3_transfer.png   PUSCH H estimates through NVIDIA's E3 agent: shared-memory copy time per slot and
                          bytes per slot, every slot checked bit exact
  e3_memory_layouts.png   the shared-memory regions of NVIDIA's E3 agent (v1.1.0) and OpenAirInterface's (v1),
                          and where the dApp reads each uplink stream
  holoscan_graph.png      the Holoscan camera-fusion graph and the time per track frame of its stages (CPU)
  samples.json            the numbers behind the figures

    python scripts/tier5_samples.py [--agent build/e3agent_standalone]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from droneisac import e3trace as E  # noqa: E402
from droneisac.pusch_sensing import (SYMBOL_S, PuschCapture, PuschDetectionConfig, PuschMultiUeSensor,  # noqa: E402
                                     PuschTrace, detect_pusch)
from droneisac.srs_multistatic import (SCENE_B_GNB, SCENE_B_UES, MultiUeConfig, MultiUeSrsSensor,  # noqa: E402
                                       SyntheticCapture, scene_b_targets)
from droneisac.srs_sensing import C, SrsDetectionConfig, detect_cpis  # noqa: E402
import pusch_study as PSY  # noqa: E402

OUT = ROOT / "results" / "tier5_samples"
LAM = C / 3.625e9
COL = {"srs": "#4C72B0", "tdma": "#2E8B57", "fdma": "#DD8452", "fold": "#999999", "truth": "#222222"}


def truth_link(targets, k, t):
    """``[(excess_m, rate_mps)]`` of every target on UE link ``k`` at time ``t``."""
    ue, gnb = np.asarray(SCENE_B_UES[k]), np.asarray(SCENE_B_GNB)
    out = []
    for tg in targets:
        p = tg.position(t)
        v = (tg.position(t + 0.01) - tg.position(t - 0.01)) / 0.02
        r1, r2 = np.linalg.norm(p - ue), np.linalg.norm(p - gnb)
        out.append((r1 + r2 - np.linalg.norm(ue - gnb), float(v @ ((p - ue) / r1 + (p - gnb) / r2))))
    return out


def capture(kind, targets, d, seed=11, duration=4.8):
    if kind == "srs":
        return SyntheticCapture(targets=targets, duration_s=duration, seed=seed).write(d)
    return PuschCapture(targets=targets, duration_s=duration, mode=kind, seed=seed).write(d)


# --------------------------------------------------------------------------- 1. range-Doppler maps
def fig_maps(work: Path) -> dict:
    targets = scene_b_targets("ground")
    k = 0
    cpi_t = 1.6
    panels, info = [], {}
    for kind in ("srs", "fdma", "tdma"):
        w = capture(kind, targets, work / f"maps_{kind}", duration=2.4)
        if kind == "srs":
            tr = E.E3Trace(w["trace"])
            H, t_s, _toa, _cfg = tr.read_csi(tr.ue_map.attaches[k].rnti)
            t = t_s - t_s[0]
            s0 = int(np.searchsorted(t, cpi_t - 0.16))
            dets, times, maps = detect_cpis(H[:, s0:s0 + 128], t[s0:s0 + 128], tone_spacing_hz=60e3, slot_rate_hz=400.0,
                                            wavelength_m=LAM, cfg=SrsDetectionConfig(cpi_slots=128, hop_slots=128),
                                            keep_maps=True)
            label, bw = "SRS, every uplink slot\n400 snapshots/s, 98 MHz", 98.3
        else:
            tr = PuschTrace(w["trace"])
            Hd, t_ns, meta = tr.read_hest(0x4601 + k)
            t = (t_ns - t_ns[0]) * 1e-9
            rate = 400.0 if kind == "fdma" else 100.0
            n = int(round(0.32 * rate))
            s0 = int(np.searchsorted(t, cpi_t - 0.16))
            dets, times, maps = detect_pusch(Hd[:, :, s0:s0 + n], t[s0:s0 + n], dmrs_dt_s=9 * SYMBOL_S,
                                             tone_spacing_hz=60e3, slot_rate_hz=rate, wavelength_m=LAM,
                                             cfg=PuschDetectionConfig(detection=SrsDetectionConfig(cpi_slots=n, hop_slots=n)),
                                             keep_maps=True)
            label = ("PUSCH FDMA, 68 PRB per UE\n800 snapshots/s, 24.5 MHz" if kind == "fdma"
                     else "PUSCH TDMA, whole band in turn\n200 snapshots/s, 98 MHz")
            bw = meta["rb_size"] * 12 * 30e-3
        tc, P, ax = maps[0]
        panels.append((label, P, ax, dets, times[0]))
        info[kind] = {"range_cell_m": float(ax.excess_m[1] - ax.excess_m[0]), "rate_cell_mps":
                      float(abs(ax.rate_mps[1] - ax.rate_mps[0])), "rate_span_mps": float(ax.rate_mps.max() - ax.rate_mps.min()),
                      "detections": len(dets), "bandwidth_mhz": round(bw, 1)}
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for a, (label, P, ax, dets, tc) in zip(axs, panels):
        db = 10 * np.log10(P / np.median(P) + 1e-12)
        r = ax.rate_mps
        o = np.argsort(r)
        m = (ax.excess_m >= 0) & (ax.excess_m <= 60)
        im = a.imshow(db[o][:, m].T, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=35,
                      extent=[r[o][0], r[o][-1], ax.excess_m[m][0], ax.excess_m[m][-1]])
        for ex, rt in truth_link(scene_b_targets("ground"), 0, tc):
            a.plot(rt, ex, "o", mfc="none", mec="w", ms=13, mew=1.8)
        for d in dets:
            if d.excess_path_m <= 60:
                a.plot(d.rate_mps, d.excess_path_m, "+", color="#FF4040", ms=11, mew=2)
        a.set_title(label, fontsize=9.5)
        a.set_xlabel("bistatic rate (m/s)")
        a.set_xlim(-8, 8)
        if r.max() < 8:
            a.text(r.max() + 0.3, 30, f"one UE every 4th slot:\n100 Hz, map spans\n+-{r.max():.1f} m/s;\nthe DMRS pair\nunfolds beyond", fontsize=7.5)
    axs[0].set_ylabel("excess path (m)")
    fig.colorbar(im, ax=axs, shrink=0.85, label="power over median (dB)")
    axs[0].plot([], [], "o", mfc="none", mec="k", label="truth (pedestrian, car)")
    axs[0].plot([], [], "+", color="#FF4040", label="detection")
    axs[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Scene B, UE 1 to gNB link, one 0.32 s CPI after clutter removal: the same echoes from three uplink "
                 "illuminators (simulation)", fontsize=10, y=1.04)
    fig.savefig(OUT / "pusch_maps.png", dpi=125, bbox_inches="tight")
    plt.close(fig)
    return info


# --------------------------------------------------------------------------- 2. tracks
def run_sensor(kind, targets, d, seed=11):
    w = capture(kind, targets, d, seed=seed)
    mu = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=64))
    sen = MultiUeSrsSensor(w["network"], mu) if kind == "srs" else PuschMultiUeSensor(w["network"], mu)
    t0 = time.perf_counter()
    times, est, _, per = sen.run(w["trace"])
    return times, est, per, w, time.perf_counter() - t0


def fig_tracks(work: Path) -> dict:
    targets = scene_b_targets("ground")
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    info = {}
    from droneisac.metrics import score_tracks
    for a, (kind, label) in zip(axs, (("srs", "SRS, every uplink slot (dataset setting)"),
                                      ("tdma", "PUSCH TDMA, whole band in turn"),
                                      ("fdma", "PUSCH FDMA, band shared"))):
        times, est, _, w, sec = run_sensor(kind, targets, work / f"tr_{kind}")
        world = json.loads(Path(w["world"]).read_text())
        s = score_tracks(est, [PSY.truth(world, t) for t in times])
        info[kind] = {k: s[k] for k in ("target_tracked", "false_per_frame", "horizontal_rmse_m", "gospa_m")}
        tt = np.linspace(0, 4.8, 200)
        for tg in targets:
            P = np.array([tg.position(t) for t in tt])
            a.plot(P[:, 0], P[:, 1], "-", color=COL["truth"], lw=1.2, alpha=0.6)
        pts = [p for e in est for p in e]
        if pts:
            P = np.array(pts)
            a.scatter(P[:, 0], P[:, 1], s=14, color=COL[kind], label="confirmed track, every frame", zorder=3)
        a.plot(*np.asarray(SCENE_B_GNB)[:2], "^", color="k", ms=11, label="gNB panel")
        U = np.asarray(SCENE_B_UES)
        a.plot(U[:, 0], U[:, 1], "s", color="#8E44AD", ms=8, label="UEs (illuminators)")
        a.set_title(f"{label}\ntracked {s['target_tracked']:.2f}, false {s['false_per_frame']:.2f}/frame, "
                    f"RMSE {s['horizontal_rmse_m']:.2f} m", fontsize=9.5)
        a.set_xlabel("x (m)")
        a.set_aspect("equal")
        a.set_xlim(-28, 34)
        a.set_ylim(20, 62)
    axs[0].plot([], [], "-", color=COL["truth"], label="truth: pedestrian and car")
    axs[0].set_ylabel("y (m)")
    axs[0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Synthetic Scene B, 4.8 s, four UEs and one 2x2 panel: tracks from SRS and from PUSCH channel estimates "
                 "(seed 11, simulation)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "pusch_tracks.png", dpi=125)
    plt.close(fig)
    return info


# --------------------------------------------------------------------------- 3. unfolding
def fig_unfolding(work: Path) -> dict:
    targets = PSY.scene("fast")
    rows, info = [], {}
    cases = (("srs", "SRS, 400 snapshots/s", None), ("fdma_fold", "PUSCH FDMA, folded", False),
             ("fdma", "PUSCH FDMA, DMRS pair unfolds", True))
    w = capture("fdma", targets, work / "unf_fdma")
    for key, label, unf in cases:
        if key == "srs":
            times, est, per, _, _ = run_sensor("srs", targets, work / "unf_srs")
        else:
            mu = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=64))
            sen = PuschMultiUeSensor(w["network"], mu, PuschDetectionConfig(unfold=unf))
            _, _, _, per = sen.run(w["trace"])
        tr, rp = [], []
        for k, ld in enumerate(per):
            for d in ld.dets:
                tl = [(abs(ex - d.excess_path_m), rt) for ex, rt in truth_link(targets, k, d.t_s)]
                best = min(tl)
                if best[0] <= 3.0:
                    tr.append(best[1])
                    rp.append(d.rate_mps)
        tr, rp = np.array(tr), np.array(rp)
        rows.append((label, tr, rp))
        info[key] = {"detections": int(tr.size), "rate_within_1mps": float(np.mean(np.abs(rp - tr) <= 1.0)) if tr.size else None,
                     "true_rate_range_mps": [float(tr.min()), float(tr.max())] if tr.size else None}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True, sharey=True)
    for a, (label, tr, rp), c in zip(axs, rows, (COL["srs"], COL["fold"], COL["fdma"])):
        ok = np.abs(rp - tr) <= 1.0
        a.axhspan(-16.5, 16.5, color="#EEF3FA", zorder=0)
        a.plot([-35, 35], [-35, 35], "k--", lw=0.8)
        a.scatter(tr[ok], rp[ok], s=12, color=c, label=f"within 1 m/s: {ok.mean():.0%}")
        a.scatter(tr[~ok], rp[~ok], s=14, marker="x", color="#C0392B", label="wrong alias or error > 1 m/s")
        a.set_title(label, fontsize=10)
        a.set_xlabel("true bistatic rate (m/s)")
        a.legend(fontsize=8, loc="upper left")
        a.set_xlim(-35, 35)
        a.set_ylim(-35, 35)
    axs[0].set_ylabel("reported bistatic rate (m/s)")
    axs[0].text(-33, -32, "shaded: +-16.5 m/s, what a\n400 Hz sequence resolves", fontsize=7.5, color="#456")
    fig.suptitle("Fast-car scene (car at 15 m/s, pedestrian), every detection on the four UE links matched to its target: "
                 "the DMRS pair recovers the folded rates (simulation)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "pusch_unfolding.png", dpi=125)
    plt.close(fig)
    return info


# --------------------------------------------------------------------------- 4. through the agent
def fig_transfer(agent: str | None, work: Path) -> dict:
    if not agent or not Path(agent).exists():
        return {"skipped": "no e3agent-standalone binary"}
    from droneisac.e3_client import PUSCH_STREAMS, E3Client
    import pusch_e3_test as PT
    info = {}
    series = {}
    for mode in ("fdma", "tdma"):
        cap = PuschCapture(duration_s=2.4, mode=mode)
        w = cap.write(work / f"e3_{mode}")
        ref = {r.tai_ns: r for r in PuschTrace(w["trace"])}
        cfg = work / f"agent_{mode}.yaml"
        cfg.write_text(PT.AGENT_YAML.format(rep=5575, pub=5576, sub=5577, trace=Path(w["trace"]).resolve()))
        log = open(work / f"agent_{mode}.log", "w")
        proc = subprocess.Popen([agent, "--config", str(cfg)], stdout=log, stderr=subprocess.STDOUT)
        try:
            time.sleep(1.0)
            cli = E3Client(rep_port=5575, pub_port=5576, sub_port=5577, name="droneisac-samples")
            cli.setup()
            cli.subscribe(names=PUSCH_STREAMS)
            got = list(cli.pusch_slots(idle_timeout_s=3.0, max_slots=len(ref)))
            shm = cli.shm
            info.setdefault("nvidia_region_bytes", {"header": shm.header_size, "fh": shm.fh_buffer_size,
                "pusch": shm.pusch_buffer_size, "hest": shm.hest_buffer_size, "srs_iq": shm.srs_iq_buffer_size})
            copy_us = np.array(cli.copy_us)
            cli.release()
        finally:
            proc.terminate()
            proc.wait(5)
            log.close()
        exact = np.array([g.hest.tobytes() == ref[g.tai_ns].hest[:g.hest.size].tobytes() for g in got])
        kb = np.array([8 * g.hest.size / 1024 for g in got])
        series[mode] = (copy_us, exact, kb)
        info[mode] = {"slots": len(got), "bit_exact": int(exact.sum()), "kib_per_slot": float(kb.mean()),
                      "copy_us_p50": float(np.percentile(copy_us, 50)), "copy_us_p99": float(np.percentile(copy_us, 99))}
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
    for mode, c, lab in (("fdma", COL["fdma"], "FDMA: 4 UEs x 68 PRB per slot"), ("tdma", COL["tdma"], "TDMA: 1 UE x 273 PRB per slot")):
        cu, ex, kb = series[mode]
        axs[0].plot(np.arange(cu.size), cu, ".", ms=3, color=c,
                    label=f"{lab}: {ex.sum()} of {ex.size} slots bit exact, {kb.mean():.0f} KiB per slot")
        axs[1].hist(cu, bins=np.logspace(1.5, 4, 40), color=c, alpha=0.7, label=f"{mode.upper()}: median {np.median(cu):.0f} us")
    axs[0].axhline(500, color="#C0392B", lw=1, ls="--", label="one slot (500 us)")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("slot received from the agent")
    axs[0].set_ylabel("copy out of the H-estimate ring (us)")
    axs[0].legend(fontsize=8)
    axs[1].set_xscale("log")
    axs[1].set_xlabel("copy time (us)")
    axs[1].set_ylabel("slots")
    axs[1].legend(fontsize=8)
    fig.suptitle("PUSCH channel estimates replayed by NVIDIA's unmodified E3 agent into its shared memory and read by this "
                 "dApp's client (2-core CPU)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "pusch_e3_transfer.png", dpi=125)
    plt.close(fig)
    return info


# --------------------------------------------------------------------------- 5. memory layouts
def fig_layouts(nv_bytes: dict | None) -> dict:
    """Region sizes: NVIDIA's from the header of the agent's live shared memory (fig_transfer), OAI's from the
    constants of openair2/E3AP/service_models/l1_kpm_sm/e3_ran_buffers.c (16 FH rows, 80000 B PUSCH row,
    1024 H samples; it never writes PUSCH or H estimates)."""
    mib = 1024 * 1024
    fh_row = 4 * 14 * 273 * 12 * 4
    if not nv_bytes:
        return {"skipped": "needs the agent run for NVIDIA's region sizes"}
    nv = [("header", nv_bytes["header"], "#555", ""), ("FH IQ", 2 * nv_bytes["fh"], "#4C72B0", "post-FFT grid"),
          ("PUSCH metrics", 2 * nv_bytes["pusch"], "#8172B3", ""),
          ("H estimates", 2 * nv_bytes["hest"], "#2E8B57", "PUSCH channel estimates"),
          ("SRS IQ", 2 * nv_bytes["srs_iq"], "#DD8452", "SRS rows")]
    oai = [("header", 64, "#555", ""), ("FH IQ", 2 * 16 * fh_row, "#4C72B0", "post-FFT grid, 16 rows"),
           ("PUSCH", 2 * 80000, "#BBBBBB", "reserved,\nnot written"), ("H est.", 2 * 1024 * 8, "#BBBBBB", "reserved,\nnot written")]
    fig, ax = plt.subplots(figsize=(15, 3.8))
    ends = {}
    for y, regs, name in ((1.3, nv, "NVIDIA E3 agent\nv1.1.0 (0x010100)"), (0.0, oai, "OpenAirInterface E3 agent\ncuBB v1.0 (version 1)")):
        x = 0.0
        for lab, size, c, note in regs:
            wv = max(np.log10(1 + size / 4096) * 1.6, 1.9)          # log-scaled widths, labelled with the real sizes
            ax.add_patch(FancyBboxPatch((x, y), wv - 0.06, 0.85, boxstyle="round,pad=0.01", fc=c, ec="w", alpha=0.88))
            sz = f"{size} B" if size < 10 * 1024 else (f"{size / 1024:.0f} KiB" if size < mib else f"{size / mib:.1f} MiB")
            ax.text(x + wv / 2, y + 0.43, f"{lab}\n{sz}" + (f"\n{note}" if note else ""), ha="center", va="center",
                    color="w" if c != "#BBBBBB" else "#333", fontsize=7.3)
            ends[(name[:6], lab)] = (x + wv / 2, y)
            x += wv
        ax.text(-0.3, y + 0.43, name, ha="right", va="center", fontsize=9)
    hx, hy = ends[("NVIDIA", "H estimates")]
    sx, sy = ends[("NVIDIA", "SRS IQ")]
    gx, gy = ends[("OpenAi", "FH IQ")]
    ax.annotate("pusch_slots(): PUSCH sensing (v0.13.0)", xy=(hx, hy + 0.86), xytext=(hx - 4.0, 2.65), fontsize=8,
                arrowprops=dict(arrowstyle="->"))
    ax.annotate("srs_slots(): the dApp's SRS input", xy=(sx, sy + 0.86), xytext=(sx - 1.0, 2.65), fontsize=8,
                arrowprops=dict(arrowstyle="->"))
    ax.annotate("srs_row_from_fh() cuts the SRS symbols out of the grid\nfor the same dApp core (v0.13.0)",
                xy=(gx, gy), xytext=(gx + 3.0, -0.7), fontsize=8, arrowprops=dict(arrowstyle="->"))
    ax.set_xlim(-6.0, max(v[0] for v in ends.values()) + 4.0)
    ax.set_ylim(-1.0, 3.0)
    ax.axis("off")
    ax.set_title("/e3_ran_buffers as the two E3 agents lay it out (two halves of every region; widths on a log scale, "
                 "sizes as labelled). The client picks the layout from the header's version field", fontsize=10)
    fig.savefig(OUT / "e3_memory_layouts.png", dpi=125, bbox_inches="tight")
    plt.close(fig)
    return {"nvidia_bytes": {n: s for n, s, _, _ in nv}, "oai_bytes": {n: s for n, s, _, _ in oai}}


# --------------------------------------------------------------------------- 6. Holoscan graph
def fig_holoscan(work: Path) -> dict:
    from droneisac.camera import CameraLabels, GroundHomography, PinholeCamera, SyntheticCameraRun, pairs_from_run
    from droneisac.camera_fusion import CameraFusion
    from droneisac.dapp_core import SrsDappCore, replay_trace
    from droneisac.holoscan_fusion import run_local
    names = {"pedestrian": "person", "car": "car"}
    d = work / "holo"
    SyntheticCapture(targets=scene_b_targets("ground"), duration_s=4.8).write(d)
    truth = [(names.get(n, n), g) for n, g in E.load_targets(d / "world.json")]
    SyntheticCameraRun(camera=PinholeCamera(position=(0.0, 10.0, 6.0), yaw_deg=90.0, pitch_deg=-11.0), seed=23).write(
        d, truth, 0.0, 4.8, 0.0)
    labels = CameraLabels.from_run(d)
    px, gr = pairs_from_run(labels, truth)
    H = GroundHomography.fit(px, gr)
    ref = replay_trace(SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu",
                                   camera=CameraFusion(labels, H, mode="fused")), d / "srs_iq.trace")[1]
    got, ms = run_local(d / "srs_iq.trace", d / "network.json", d / "ue_map.csv", camera=CameraFusion(labels, H, mode="fused"))
    fig = plt.figure(figsize=(15, 4.4))
    a = fig.add_axes([0.0, 0.05, 0.55, 0.85])
    boxes = [(0.3, "SlotSource", "E3 replay trace or the\nagent's SRS rows,\none slot per compute", "#4C72B0"),
             (3.6, "SensingFusion", "SrsDappCore: despread,\nmaps, CFAR, fusion, tracker\n+ CameraFusion (late, v0.9.0)", "#2E8B57"),
             (6.9, "FrameSink", "NDJSON track frames\n(position, velocity,\nclass from the camera)", "#DD8452")]
    for x, name, sub, c in boxes:
        a.add_patch(FancyBboxPatch((x, 1.0), 2.6, 1.6, boxstyle="round,pad=0.05", fc=c, ec="none", alpha=0.9))
        a.text(x + 1.3, 2.25, name, ha="center", color="w", fontsize=10, weight="bold")
        a.text(x + 1.3, 1.55, sub, ha="center", va="center", color="w", fontsize=7.5)
    for x0, x1, lab in ((2.95, 3.55, "slot"), (6.25, 6.85, "frames")):
        a.add_patch(FancyArrowPatch((x0, 1.8), (x1, 1.8), arrowstyle="-|>", mutation_scale=18, color="k"))
        a.text((x0 + x1) / 2, 1.95, lab, ha="center", fontsize=8)
    a.add_patch(FancyBboxPatch((3.6, 0.0), 2.6, 0.6, boxstyle="round,pad=0.05", fc="#8172B3", ec="none", alpha=0.85))
    a.text(4.9, 0.3, "camera labels (homography to ground)", ha="center", va="center", color="w", fontsize=7.5)
    a.add_patch(FancyArrowPatch((4.9, 0.62), (4.9, 0.98), arrowstyle="-|>", mutation_scale=14, color="k"))
    a.text(0.3, 3.0, "Holoscan application (holoscan_fusion.py); CountCondition = slots in the trace", fontsize=9)
    a.set_xlim(0, 9.8)
    a.set_ylim(-0.2, 3.3)
    a.axis("off")
    b = fig.add_axes([0.62, 0.15, 0.36, 0.7])
    b.hist(ms, bins=20, color="#2E8B57", alpha=0.85)
    b.axvline(320, color="#C0392B", ls="--", lw=1.2, label="0.32 s hop: real-time limit")
    b.set_xlabel("time per track frame, SensingFusion (ms)")
    b.set_ylabel("frames")
    b.set_title(f"{len(got)} frames, identical to the v0.9.0 fusion: {got == ref}\nmedian {np.median(ms):.0f} ms on the 2-core CPU; "
                f"the GPU run is in the kit", fontsize=9)
    b.legend(fontsize=8)
    b.yaxis.get_major_locator().set_params(integer=True)
    fig.savefig(OUT / "holoscan_graph.png", dpi=125, bbox_inches="tight")
    plt.close(fig)
    return {"frames": len(got), "identical_to_v0.9.0": got == ref, "frame_ms_p50": float(np.median(ms)),
            "frame_ms_p99": float(np.percentile(ms, 99))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent", default=None, help="NVIDIA e3agent-standalone binary (for the transfer figure)")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {}
    with tempfile.TemporaryDirectory() as td:
        w = Path(td)
        for name, fn in (("maps", lambda: fig_maps(w)), ("tracks", lambda: fig_tracks(w)),
                         ("unfolding", lambda: fig_unfolding(w)), ("transfer", lambda: fig_transfer(a.agent, w)),
                         ("layouts", lambda: fig_layouts(rep.get("transfer", {}).get("nvidia_region_bytes"))),
                         ("holoscan", lambda: fig_holoscan(w))):
            t0 = time.perf_counter()
            rep[name] = fn()
            print(f"{name}: {time.perf_counter() - t0:.0f} s  {json.dumps(rep[name], default=str)[:300]}")
    (OUT / "samples.json").write_text(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
