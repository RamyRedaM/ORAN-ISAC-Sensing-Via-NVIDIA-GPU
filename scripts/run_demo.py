"""End-to-end demo: 3 gNB sites (1 monostatic + 2 bistatic links), 8 targets.

    python scripts/run_demo.py --duration 8 --out out/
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
from droneisac.config import NRConfig, C  # noqa: E402
from droneisac.scenario import three_site_network, demo_targets, demo_clutter  # noqa: E402
from droneisac.pipeline import run  # noqa: E402
from droneisac.classify import train_and_evaluate, DroneClassifier  # noqa: E402
from droneisac.channel import simulate_burst, path_length, _unit  # noqa: E402

COLORS = {"multirotor": "#d62728", "fixed_wing": "#ff7f0e", "bird": "#2ca02c", "vehicle": "#1f77b4",
          "unknown": "#7f7f7f"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--out", default="out")
    ap.add_argument("--train", type=int, default=150, help="training bursts per target type")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.cpu:
        B.use_gpu(False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = NRConfig()
    print("Device:", B.device_name())
    print("NR sensing config:", json.dumps(cfg.summary(), indent=1))

    t = time.time()
    model_path = out / "classifier.pkl"
    clf, rep, _ = train_and_evaluate(a.train)
    clf.save(model_path)
    (out / "classifier_report.json").write_text(json.dumps(rep, indent=1))
    print(f"Classifier trained in {time.time() - t:.1f}s: 4-class acc {rep['accuracy_4class']:.3f}, "
          f"drone vs non-drone {rep['drone_vs_non_drone_accuracy']:.3f}")

    nodes, links = three_site_network()
    targets = demo_targets()
    clutter = demo_clutter()
    map_frame = int(round(4.0 / 0.1))
    t = time.time()
    summary, maps, hist, trackers, ev = run(cfg, links, targets, clutter, duration=a.duration,
                                            classifier=clf, keep_maps_at=(map_frame,))
    summary["wall_time_s"] = time.time() - t
    summary["config"] = cfg.summary()
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print_table(summary, links)

    plot_scene(nodes, targets, hist, a.duration, out / "scene_tracks.png")
    if maps:
        plot_rd(cfg, links, maps, map_frame, out / "range_doppler.png")
    plot_microdoppler(cfg, links[0], targets, clutter, out / "micro_doppler.png")
    print("Outputs in", out.resolve())


def print_table(s, links):
    names = [lk.name for lk in links]
    hdr = f"{'target':20s} " + " ".join(f"Pd {n:7s}" for n in names) + \
        "  cov mono  cov multi  rmse mono  rmse multi  class(multi)"
    print(hdr)
    for tid, r in s["targets"].items():
        pds = " ".join(f"{r['Pd_' + n]:10.2f}" for n in names)
        rm = r["rmse_m_mono"]
        rmu = r["rmse_m_multi"]
        print(f"{r['type']:20s} {pds}  {r['track_coverage_mono']:8.2f}  {r['track_coverage_multi']:9.2f}  "
              f"{(rm if rm is not None else float('nan')):9.1f}  {(rmu if rmu is not None else float('nan')):10.1f}"
              f"  {r['class_multi']}")
    print("false tracks / frame:", s["false_tracks_per_frame"])
    print("timing (s):", {k: round(v, 1) for k, v in s["timing_s"].items()})


def plot_scene(nodes, targets, hist, duration, path):
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.5), sharex=True, sharey=True)
    for ax, mode, title in zip(axs, ("mono", "multi"), ("Monostatic only (site A)",
                                                         "Multistatic fusion (A mono + A->B + A->C)")):
        for n in nodes:
            ax.plot(*n.pos[:2], "k^", ms=11)
            ax.annotate(f"gNB {n.name}", n.pos[:2], textcoords="offset points", xytext=(6, -14))
        tt = np.linspace(0, duration, 200)
        for tg in targets:
            p = tg.position(tt)
            ax.plot(p[:, 0], p[:, 1], "--", color="0.55", lw=1)
            ax.annotate(tg.spec.name, p[0, :2], fontsize=7, color="0.3")
        for tid, h, label in hist[mode]:
            if len(h) < 3:
                continue
            P = np.array([x[1] for x in h])
            ax.plot(P[:, 0], P[:, 1], "-", color=COLORS.get(label, "k"), lw=2)
        for k, c in COLORS.items():
            ax.plot([], [], color=c, lw=2, label=k)
        ax.plot([], [], "--", color="0.55", label="ground truth")
        ax.set_title(title)
        ax.set_xlabel("x (m)")
        ax.set_aspect("equal")
        ax.grid(alpha=.3)
    axs[0].set_ylabel("y (m)")
    axs[1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Confirmed tracks, colored by micro-Doppler class")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_rd(cfg, links, maps, f, path):
    fig, axs = plt.subplots(1, len(links), figsize=(6 * len(links), 5))
    for ax, lk in zip(np.atleast_1d(axs), links):
        m = maps[(f, lk.name)]
        rd = m["rd"]
        noise_db = 10 * np.log10(m["noise"] + 1e-30)
        xr = np.arange(rd.shape[1]) * cfg.path_bin
        rate = -cfg.wavelength * cfg.doppler_axis
        ax.imshow(rd - noise_db, aspect="auto", origin="lower", extent=[xr[0], xr[-1], rate[-1], rate[0]],
                  vmin=0, vmax=45, cmap="viridis")
        for tr in m["truth"]:
            ax.plot(tr["path"], tr["path_rate"], "wx", ms=8, mew=2)
            ax.annotate(tr["name"].split("_")[0], (tr["path"], tr["path_rate"]), color="w", fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
        for d in m["dets"]:
            y = d["path_rate"] if np.isfinite(d["path_rate"]) else 0.0
            ax.plot(d["path"], y, "o", mfc="none", mec="r" if d["kind"] == "point" else "m", ms=11, mew=1.5)
        ax.set_xlim(0, 1600)
        ax.set_title(f"{lk.name} {'monostatic' if lk.monostatic else 'bistatic'}")
        ax.set_xlabel("bistatic path length (m)  [mono range = half]")
        ax.set_ylabel("path rate (m/s)")
    fig.suptitle("Range-Doppler after MTI (dB over noise). x = truth, o = detection (magenta = rotor/hover detector)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_microdoppler(cfg, link, targets, clutter, path, t=4.0):
    rng = np.random.default_rng(5)
    sel = [tg for tg in targets]
    fig, axs = plt.subplots(2, 4, figsize=(16, 7))
    fs = 1 / cfg.t_sym
    for ax, tg in zip(axs.ravel(), sel):
        p = tg.position(t)[0]
        y = simulate_burst(cfg, link, [tg], clutter, t, path_length(link, p[None])[0], _unit(p - link.rx.pos),
                           rng, n=4096)
        y = y - y.mean()
        nper = 256
        hop = 64
        frames = []
        for i in range(0, len(y) - nper, hop):
            seg = y[i:i + nper] * np.hanning(nper)
            frames.append(np.abs(np.fft.fftshift(np.fft.fft(seg))) ** 2)
        S = 10 * np.log10(np.array(frames).T + 1e-30)
        S -= S.max()
        fax = np.fft.fftshift(np.fft.fftfreq(nper, 1 / fs)) / 1e3
        ax.imshow(S, aspect="auto", origin="lower", extent=[0, len(y) / fs * 1e3, fax[0], fax[-1]],
                  vmin=-60, vmax=0, cmap="magma")
        ax.set_ylim(-6, 6)
        sp = np.linalg.norm(tg.velocity(t)[0])
        ax.set_title(f"{tg.spec.name}  ({sp:.0f} m/s)", fontsize=9)
        ax.set_xlabel("time (ms)")
        ax.set_ylabel("Doppler (kHz)")
    fig.suptitle("Micro-Doppler bursts at 28 kHz symbol rate (monostatic, range-gated, beamformed)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
