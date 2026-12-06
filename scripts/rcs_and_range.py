"""RCS budget per drone type (what makes a plastic drone visible) and
monostatic detection range at n78, analytic with Monte Carlo spot checks.

    python scripts/rcs_and_range.py --out out/ --mc 6
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from droneisac.config import NRConfig, Node, Link, C  # noqa: E402
from droneisac.targets import library, MATERIALS, Target, Trajectory  # noqa: E402
from droneisac.targets import mean_rcs_breakdown  # noqa: E402
from droneisac.channel import make_clutter, simulate_cpi, _amp_scale  # noqa: E402
from droneisac.processing import process_cpi, LinkState  # noqa: E402
from droneisac.pipeline import _match  # noqa: E402

REF_3GPP_SMALL_UAV_DBSM = -12.81   # TR 38.901 Rel-19 ISAC, small UAV, RCS model 1 (mean)
DRONES = ["mini_quad_plastic", "printed_pla_quad", "fpv_carbon", "fixed_wing_foam", "vtol_fiberglass",
          "hexa_carbon_heavy", "bird"]


def rcs_table(lams):
    lib = library()
    rows = {}
    for name in DRONES:
        spec = lib[name]
        r = {}
        for tag, lam in lams.items():
            b = mean_rcs_breakdown(spec, lam)
            cond = sum(v for k, v in b["rigid"].items()
                       if MATERIALS[[p for p in spec.parts if p.name == k][0].material][0] is None)
            diel = sum(b["rigid"].values()) - cond
            r[tag] = {"total_dbsm": b["total_dbsm"], "conductive_m2": cond, "airframe_dielectric_m2": diel,
                      "rotating_m2": b["rotating_m2"], "conductive_share": cond / b["total_m2"]}
        rows[name] = r
    return rows


def pd_swerling1(snr_lin, pfa):
    return pfa ** (1.0 / (1.0 + snr_lin))


def analytic_pd(cfg, link, rcs_m2, ranges, alt=60.0, pfa=1e-6):
    A = link.rx.array.n
    eta = (np.sum(np.hanning(cfg.n_sc)) ** 2 / (cfg.n_sc * np.sum(np.hanning(cfg.n_sc) ** 2))) * \
          (np.sum(np.hanning(cfg.n_slow)) ** 2 / (cfg.n_slow * np.sum(np.hanning(cfg.n_slow) ** 2)))
    out = []
    for R in ranges:
        az = np.deg2rad(30)
        h = np.sqrt(max(R ** 2 - (alt - 25) ** 2, 1))
        p = np.array([h * np.cos(az), h * np.sin(az), alt])
        snr_re = _amp_scale(cfg, link, p) ** 2 * rcs_m2 / cfg.noise_per_re_w
        snr = snr_re * cfg.n_sc * cfg.n_slow * A * eta
        out.append(pd_swerling1(snr, pfa))
    return np.array(out)


def mc_pd(cfg, link, name, ranges, trials, speed=8.0, alt=60.0, seed=1):
    lib = library()
    rng = np.random.default_rng(seed)
    clutter = make_clutter(rng)
    res = []
    for R in ranges:
        hit = 0
        for k in range(trials):
            az = np.deg2rad(30 + rng.uniform(-30, 30))
            h = np.sqrt(max(R ** 2 - (alt - 25) ** 2, 1))
            p = np.array([h * np.cos(az), h * np.sin(az), alt])
            v = speed * np.array([-np.cos(az), -np.sin(az), 0.0])
            tg = Target(lib[name], Trajectory([(-1, *(p - v)), (1, *(p + v))]), 1, int(rng.integers(1e9)))
            H, truth = simulate_cpi(cfg, link, [tg], clutter, 0.0, rng)
            o = process_cpi(H, cfg, link, LinkState())
            hit += any(_match(d, truth, cfg) is not None for d in o["detections"])
        res.append(hit / trials)
    return np.array(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--mc", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    cfg = NRConfig()
    lams = {"FR1 3.5 GHz": C / 3.5e9, "FR2 26 GHz": C / 26e9}
    tab = rcs_table(lams)

    # ---- RCS budget plot (FR1)
    fig, ax = plt.subplots(figsize=(11, 5))
    names = DRONES
    x = np.arange(len(names))
    k = "FR1 3.5 GHz"
    cond = np.array([tab[n][k]["conductive_m2"] for n in names])
    diel = np.array([tab[n][k]["airframe_dielectric_m2"] for n in names])
    rot = np.array([tab[n][k]["rotating_m2"] for n in names])
    ax.bar(x, 10 * np.log10(cond + diel + rot), color="0.85", label="total")
    for i, n in enumerate(names):
        tot = cond[i] + diel[i] + rot[i]
        ax.text(i, 10 * np.log10(tot) + 0.6, f"{100 * cond[i] / tot:.0f}% from\nconductive parts", ha="center", fontsize=8)
    ax.plot(x, 10 * np.log10(diel + 1e-9), "o", color="#ff7f0e", label="airframe only (dielectric)")
    ax.plot(x, 10 * np.log10(rot + 1e-9), "s", color="#9467bd", label="rotating parts (blades, bells)")
    ax.axhline(REF_3GPP_SMALL_UAV_DBSM, color="k", ls="--", lw=1, label="3GPP Rel-19 small-UAV mean (-12.81 dBsm)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, fontsize=9)
    ax.set_ylabel("mean RCS (dBsm)")
    ax.set_ylim(-60, 5)
    ax.set_title("Where the radar echo comes from at 3.5 GHz: plastic and foam drones are seen through battery, motors and electronics")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "rcs_budget.png", dpi=120)
    plt.close(fig)

    # ---- detection range
    A = Node("A", (0, 0, 25), 30)
    link = Link(A, A)
    ranges = np.arange(200, int(cfg.max_path_kept_m / 2) + 1, 50)   # processed window (comb-2 limit is 2.5 km)
    lib = library()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    r90 = {}
    for n in names:
        rcs = 10 ** (tab[n]["FR1 3.5 GHz"]["total_dbsm"] / 10)
        pd = analytic_pd(cfg, link, rcs, ranges)
        ax.plot(ranges, pd, label=n)
        ok = ranges[pd >= 0.9]
        r90[n] = float(ok.max()) if len(ok) else None
    mc = {}
    if a.mc > 0:
        mr = np.array([500, 1000, 1500, 1950])
        for n, mk in (("mini_quad_plastic", "o"), ("fixed_wing_foam", "s")):
            pdm = mc_pd(cfg, link, n, mr, a.mc)
            mc[n] = dict(zip(map(int, mr), map(float, pdm)))
            ax.plot(mr, pdm, mk, color="k", mfc="none", ms=9, label=f"Monte Carlo, full chain: {n}")
    ax.axhline(0.9, color="0.6", ls=":")
    ax.set_xlabel("slant range from gNB (m)")
    ax.set_ylabel("Pd per CPI (Pfa 1e-6)")
    ax.set_title("Monostatic n78, 100 MHz, 46 dBm, 8x4 array, 64 ms CPI, noise-limited")
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "detection_range.png", dpi=120)
    plt.close(fig)

    res = {"rcs_table": tab, "range_pd90_m_analytic": r90, "monte_carlo_pd": mc,
           "ref_3gpp_small_uav_dbsm": REF_3GPP_SMALL_UAV_DBSM}
    (out / "rcs_and_range.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"range_pd90_m": r90, "mc": mc,
                      "rcs_dbsm": {n: {k: round(v["total_dbsm"], 1) for k, v in tab[n].items()} for n in names}},
                     indent=1))


if __name__ == "__main__":
    main()
