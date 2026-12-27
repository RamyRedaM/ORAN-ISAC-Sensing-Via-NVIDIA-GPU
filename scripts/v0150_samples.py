"""Sample simulations of v0.15.0 for the README: what the two new options change, scene by scene.

1. ``refocus``: one synthetic echo of a fast, turning car; the plain range-Doppler map against the refocused one.
2. ``tracks``: straight-road scene, SRS at 400 slots/s, held-out seed 12; every track position with and without the
   range migration search.
3. ``velocity``: one TR 38.765 drop, 3 neighbour sites; estimated against true velocity of each drone.

    python scripts/v0150_samples.py [--only refocus tracks velocity]

Simulation takes some minutes; the numbers go to ``results/v0150_samples/samples.json`` and the figures are drawn from it.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
C = 299792458.0
CAR = (60.0, 29.0, 12.0)            # path m, path rate m/s, path acceleration m/s^2
SEED_TRACKS, SEED_DROP = 12, 3


def sim_refocus() -> dict:
    from droneisac.range_migration import detect_migrating, keystone
    from droneisac.srs_sensing import SrsDetectionConfig, range_doppler
    lam, S, K, df, fs = C / 3.625e9, 128, 1632, 60e3, 400.0
    t, f = (np.arange(S) - (S - 1) / 2) / fs, df * np.arange(K)
    rng = np.random.default_rng(5)
    p = CAR[0] + CAR[1] * t + 0.5 * CAR[2] * t ** 2
    H = np.repeat(np.exp(-2j * np.pi * (1 / lam + f[None] / C) * p[:, None])[None], 4, axis=0)
    H = H + rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)
    cfg = SrsDetectionConfig(migration="search")
    d = detect_migrating([H], [H], tone_spacing_hz=df, slot_rate_hz=fs, wavelength_m=lam, cfg=cfg)
    P0, _, ax = range_doppler(H, df, fs, lam, SrsDetectionConfig())
    G = keystone(H * np.hanning(S)[None, :, None], df, lam, d[0].fold)
    G = G * np.exp(1j * np.pi * d[0].accel_mps2 * t ** 2 / lam)[None, :, None]
    P1, _, _ = range_doppler(G / np.hanning(S + 2)[1:-1][None, :, None], df, fs, lam, SrsDetectionConfig())
    k = ax.excess_m <= 100
    top = P1.max()
    db = [np.round(10 * np.log10(np.maximum(P[:, k], 1e-9) / top), 1).tolist() for P in (P0, P1)]
    return {"motion": CAR, "path_m": ax.excess_m[k].tolist(), "rate_mps": ax.rate_mps.tolist(), "plain_db": db[0],
            "refocused_db": db[1], "fold": d[0].fold, "fold_mps": fs * lam, "picks": len(d),
            "found": [d[0].path_m, d[0].rate_mps, d[0].accel_mps2],
            "gain_db": float(10 * np.log10(top / P0.max()))}


def sim_tracks() -> dict:
    from droneisac.srs_multistatic import MultiUeConfig, MultiUeSrsSensor, SyntheticCapture
    from droneisac.srs_sensing import SrsDetectionConfig
    from migration_study import DURATION, scene
    out = {"seed": SEED_TRACKS}
    tg = scene("straight")
    with tempfile.TemporaryDirectory() as td:
        w = SyntheticCapture(targets=tg, duration_s=DURATION["straight"], slot_rate_hz=400.0, seed=SEED_TRACKS).write(Path(td))
        net = json.loads(Path(w["network"]).read_text())
        net["nr"]["slot_rate_hz"] = 400.0
        Path(w["network"]).write_text(json.dumps(net))
        for mode in ("none", "search"):
            det = SrsDetectionConfig(cpi_slots=128, hop_slots=64, migration=mode)
            sen = MultiUeSrsSensor(w["network"], MultiUeConfig(detection=det))
            times, est, _, _ = sen.run(w["trace"])
            out[mode] = [[[float(v) for v in np.asarray(x)[:2]] for x in e] for e in est]
            out["rx"] = [float(v) for v in sen.links[0].rx_pos[:2]]
    out["times"] = [float(t) for t in times]
    out["truth"] = {n: [[float(v) for v in g.position(t)[:2]] for t in times] for n, g in zip(("pedestrian", "car"), tg)}
    return out


def sim_velocity() -> dict:
    from dataclasses import replace

    from droneisac import tr38765 as T
    p = T.Profile(neighbor_sites=3, fusion="hybrid")
    t_eval = (p.frames + p.background_frames + 1) * p.frame_dt_s
    out = {"seed": SEED_DROP}
    for mode in ("legacy", "sites"):
        q = replace(p, velocity=mode)
        rng = np.random.default_rng(SEED_DROP)          # the same drop and the same noise for both
        tg = T.drop(rng, q, t_eval)
        r = T.run_drop(q, q.nr(), T.sector_nodes(q) + T.neighbor_nodes(q), tg, T._clutter(np.random.default_rng(1000 * SEED_DROP)),
                       rng, t_eval)
        pos, vel = (np.array([getattr(g, a)(t_eval)[0] for g in tg]) for a in ("position", "velocity"))
        tr = r["tracks"]
        pairs = T.associate(np.array([x["pos"] for x in tr]).reshape(-1, 3), pos, q.gate_m)
        out["pos"], out["vel"] = pos.tolist(), vel.tolist()
        out[mode] = [{"drone": i, "vel": [float(v) for v in tr[j]["vel"]],
                      "error_mps": float(np.linalg.norm(tr[j]["vel"] - vel[i]))} for i, j in pairs]
    return out


SIMS = {"refocus": sim_refocus, "tracks": sim_tracks, "velocity": sim_velocity}


def draw(d: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 130, "savefig.bbox": "tight"})
    BLUE, ORANGE, GREY = "#1f6fb2", "#c25a00", "#6b6b6b"
    figs = {}

    r = d["refocus"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    rate, x = np.array(r["rate_mps"]), np.array(r["path_m"])
    for a, k, shift, title in ((ax[0], "plain_db", 0.0, "Plain map: smeared, wrong speed"),
                               (ax[1], "refocused_db", -r["fold"] * r["fold_mps"], "Refocused: one sharp echo, true speed")):
        im = a.imshow(np.array(r[k]).T, origin="lower", aspect="auto", cmap="viridis", vmin=-30, vmax=0,
                      extent=[rate[0] + shift, rate[-1] + shift, x[0], x[-1]])
        a.set_xlim(sorted((rate[0] + shift, rate[-1] + shift)))
        a.set(title=title, xlabel="Path rate (m/s)", ylim=(35, 85))
    ax[0].set_ylabel("Path length (m)")
    ax[1].annotate("true motion", (r["motion"][1], r["motion"][0]), (r["motion"][1] - 9, r["motion"][0] + 14), color="w",
                   arrowprops={"arrowstyle": "->", "color": "w"})
    fig.colorbar(im, ax=ax, label="Power relative to refocused peak (dB)")
    fig.savefig(out / "refocus.png")
    figs["refocus.png"] = fig

    r = d["tracks"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True, layout="constrained")
    for a, k, title in ((ax[0], "none", "Without the search"), (ax[1], "search", "With the range migration search")):
        for n, c in (("car", ORANGE), ("pedestrian", BLUE)):
            p = np.array(r["truth"][n])
            a.plot(p[:, 0], p[:, 1], "-", color=c, lw=5, alpha=0.3, label=f"{n}, true path")
        lab = {"car": False, "pedestrian": False, "x": False}
        for j, e in enumerate(r[k]):
            for q in e:
                near = [n for n in ("car", "pedestrian") if np.hypot(*(np.array(q) - r["truth"][n][j])) <= 3]
                key = near[0] if near else "x"
                a.plot(*q, {"car": "o", "pedestrian": "s", "x": "x"}[key], ms=5, mew=1.5 if key == "x" else 0.5,
                       color={"car": ORANGE, "pedestrian": BLUE, "x": "k"}[key],
                       label=None if lab[key] else {"x": "false track"}.get(key, f"{key}, tracked"))
                lab[key] = True
        a.set(title=title, xlabel="East (m)")
        a.margins(0.08)
    ax[0].set_ylabel("North (m)")
    h = {}
    for a in ax:
        h.update(dict(zip(*a.get_legend_handles_labels()[::-1])))
    fig.legend(h.values(), h.keys(), loc="outside lower center", ncols=len(h))
    fig.savefig(out / "tracks.png")
    figs["tracks.png"] = fig

    r = d["velocity"]
    pos, vel = np.array(r["pos"]), np.array(r["vel"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 5.4), sharex=True, sharey=True, layout="constrained")
    lim = []
    for a, k, title in ((ax[0], "legacy", "Speed towards one site"), (ax[1], "sites", "Speeds from all four sites")):
        s = 4.0
        a.quiver(pos[:, 0], pos[:, 1], s * vel[:, 0], s * vel[:, 1], angles="xy", scale_units="xy", scale=1, color="#b9bec4",
                 width=0.012, label="true velocity")
        i = [e["drone"] for e in r[k]]
        v = np.array([e["vel"] for e in r[k]])
        a.quiver(pos[i, 0], pos[i, 1], s * v[:, 0], s * v[:, 1], angles="xy", scale_units="xy", scale=1, color=BLUE,
                 width=0.005, label="estimated velocity")
        a.plot(0, 0, "^", color="k", ms=8, label="centre site")
        a.set(title=f"{title}: median error {np.median([e['error_mps'] for e in r[k]]):.1f} m/s", xlabel="East (m)")
        a.set_aspect("equal")
        ends = np.concatenate([pos[:, :2], pos[:, :2] + s * vel[:, :2], pos[i, :2] + s * v[:, :2]])
        lim.append((ends.min(axis=0), ends.max(axis=0)))
    lo, hi = np.min([q[0] for q in lim], axis=0) - 20, np.max([q[1] for q in lim], axis=0) + 20
    ax[0].set(ylabel="North (m)", xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.text(0.995, 0.01, "arrow length: 4 s of flight", ha="right", fontsize=9, color=GREY)
    fig.savefig(out / "velocity.png")
    figs["velocity.png"] = fig
    return figs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", choices=list(SIMS), default=list(SIMS))
    ap.add_argument("--out", default=str(ROOT / "results" / "v0150_samples"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "samples.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    for k in a.only:
        d[k] = SIMS[k]()
        f.write_text(json.dumps(d) + "\n")
    return draw(d, out)


if __name__ == "__main__":
    main()
