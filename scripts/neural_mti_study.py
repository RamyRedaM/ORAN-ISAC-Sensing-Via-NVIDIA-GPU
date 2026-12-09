"""NeuralMTI on drones beyond its 129 m training span, against classical clutter suppression.

NVIDIA's NeuralMTI v0.1.0 (ISAC SDK 1.1, early access) was trained on simulation only, on ~1 m
metallic spheres up to 129 m of path in one city scene. Its model card reports a small margin
on 3GPP UAV targets and no results on captures. This study asks the two questions it leaves
open: does it help on drones, and does it keep helping beyond 129 m when slid along range?

Scenes: one UE-to-gNB SRS link (2x2 panel) with static scatterers out to ~450 m of path and a
drone crossing at a chosen excess path (60 to 400 m), with oscillator, carrier and timing-advance
impairments. Every 40-slot CPI (NeuralMTI's grid, 128 x 4096 FFT) is processed five ways:

  svd             rank-1 SVD clutter suppression, NeuralMTI's input (the SDK's baseline)
  svd+nmti        the SDK stage as NVIDIA runs it: first 129 m only
  svd+nmti-tiled  the same network slid along range in overlapping tiles (droneisac.neural_mti)
  band+null       this system's chain: per-chain alignment, Hann-weighted 0.78 Hz band, spatial null

Per CPI: target-to-clutter ratio (the drone's peak against the strongest cell more than 3
resolution cells away) and CA-CFAR detection with the SDK's extents.

    python scripts/neural_mti_study.py --checkpoint checkpoints/neural_mti_v0.1.0.pt
    python scripts/neural_mti_study.py --placeholder        # untrained network: tests the plumbing only

Measured data: the dataset's labelled targets are people and cars inside the 129 m span, so on
captures the SDK's own command is the comparison (``aerial-isac detect-measured ... --neural-mti
checkpoints/neural_mti_v0.1.0.pt`` against ``--no-neural-mti``, scored by ``aerial-isac score``).

Writes results/neural_mti/summary.json and neural_mti_study.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from droneisac.neural_mti import N_SLOTS, NeuralMtiFilter, available, placeholder_checkpoint  # noqa: E402
from droneisac.srs_sensing import (SrsDetectionConfig, SyntheticSrsScene, align_to_direct_path, cfar,  # noqa: E402
                                   doppler_band_stop, range_doppler, spatial_null)

DISTANCES_M = (60.0, 120.0, 200.0, 300.0, 400.0)
VARIANTS = ("svd", "svd+nmti", "svd+nmti-tiled", "band+null")


def drone_for_excess(excess_m: float, ue=(-11.0, 49.0, 1.4), gnb=(19.5, 42.0, 1.2)):
    """A start point on the far side of the gNB (in front of its panel, yaw 180) with the given excess path."""
    ue, gnb = np.asarray(ue), np.asarray(gnb)
    base = np.linalg.norm(ue - gnb)
    for r in np.linspace(5, 600, 4000):
        p = gnb + np.array([-r * 0.8, r * 0.6, 25.0 - gnb[2]])
        if np.linalg.norm(p - ue) + np.linalg.norm(p - gnb) - base >= excess_m:
            return tuple(p)
    raise ValueError(excess_m)


def tcr_db(P, path_m, rate_mps, t_path, t_rate, guard_cells=3, path_cell=3.7, rate_cell=0.26, max_path=None):
    """Drone peak (within one cell of truth) over the strongest cell more than ``guard_cells`` cells away."""
    sel = path_m <= (max_path if max_path is not None else path_m[-1])
    P, path_m = P[:, sel], path_m[sel]
    near = (np.abs(path_m[None, :] - t_path) <= path_cell) & (np.abs(rate_mps[:, None] - t_rate) <= rate_cell)
    away = (np.abs(path_m[None, :] - t_path) > guard_cells * path_cell) | \
        (np.abs(rate_mps[:, None] - t_rate) > guard_cells * rate_cell)
    if not near.any():
        return float("nan")
    return float(10 * np.log10(P[near].max() / max(P[away].max(), 1e-30)))


def detect(P, path_m, rate_mps, t_path, t_rate, cfg, notch_hz=None, lam=0.0827, max_path=None):
    sel = path_m <= (max_path if max_path is not None else path_m[-1])
    P, path_m = P[:, sel], path_m[sel]
    dv, dm = abs(rate_mps[1] - rate_mps[0]), path_m[1] - path_m[0]
    g = (int(np.ceil(cfg.guard_mps_m[0] / dv)), int(np.ceil(cfg.guard_mps_m[1] / dm)))
    tr = (min(int(np.ceil(cfg.train_mps_m[0] / dv)), P.shape[0] // 2 - 1), min(int(np.ceil(cfg.train_mps_m[1] / dm)), P.shape[1] // 2 - 1))
    excl = np.abs(rate_mps) <= (notch_hz * lam) if notch_hz else np.abs(rate_mps) <= dv / 2
    hit, _ = cfar(P, g, tr, cfg.pfa, exclude_rows=excl)
    from scipy import ndimage
    lab, n = ndimage.label(hit, structure=np.ones((3, 3)))
    found, fa = False, 0
    for k in range(1, n + 1):
        ii, jj = np.nonzero(lab == k)
        m = np.argmax(P[ii, jj])
        if abs(path_m[jj[m]] - t_path) <= 3.7 and abs(rate_mps[ii[m]] - t_rate) <= 0.7:
            found = True
        else:
            fa += 1
    return found, fa


def study(filt: NeuralMtiFilter, distances, n_cpi: int, seed: int) -> list:
    rows = []
    cfg_ours = SrsDetectionConfig(cpi_slots=N_SLOTS)
    for dist in distances:
        sc = SyntheticSrsScene(n_slots=N_SLOTS * n_cpi, drone_start=drone_for_excess(dist), drone_vel=(4.0, 3.0, 0.0),
                               drone_rcs_db=-6.0, n_clutter=60, clutter_box=((-150.0, 40.0), (0.0, 250.0), (0.0, 15.0)),
                               rx_chain_drift_hz=0.0, seed=seed)
        H, t = sc.generate()
        Ha, _ = align_to_direct_path(H, 60e3)
        acc = {v: {"tcr": [], "det": [], "fa": []} for v in VARIANTS}
        max_path = dist + 60.0
        for c in range(n_cpi):
            sl = slice(c * N_SLOTS, (c + 1) * N_SLOTS)
            tr = sc.truth[c * N_SLOTS + N_SLOTS // 2]
            tp, trt = tr[1], tr[2]
            m = filt.maps(Ha[:, sl, :])
            maps = {"svd": m.svd,
                    "svd+nmti": filt.filter(f"n{dist}", m, t[sl][0], mode="native"),
                    "svd+nmti-tiled": filt.filter(f"t{dist}", m, t[sl][0], mode="tiled", max_path_m=max_path + 40)}
            for v, P in maps.items():
                acc[v]["tcr"].append(tcr_db(P, m.path_m, m.rate_mps, tp, trt, max_path=max_path))
                f, fa = detect(P, m.path_m, m.rate_mps, tp, trt, cfg_ours, max_path=max_path)
                acc[v]["det"].append(f)
                acc[v]["fa"].append(fa)
            h = Ha[:, sl, :]
            hb = spatial_null(doppler_band_stop(h, 400.0, 0.78), h.mean(axis=1), 1)
            P, _, ax = range_doppler(hb, 60e3, 400.0, sc.wavelength, cfg_ours, max_excess_m=max_path + 20)
            acc["band+null"]["tcr"].append(tcr_db(P, ax.excess_m, ax.rate_mps, tp, trt, max_path=max_path))
            f, fa = detect(P, ax.excess_m, ax.rate_mps, tp, trt, cfg_ours, notch_hz=0.78, lam=sc.wavelength, max_path=max_path)
            acc["band+null"]["det"].append(f)
            acc["band+null"]["fa"].append(fa)
        skip = min(3, n_cpi - 1)          # the first CPIs have no history for NeuralMTI's temporal channels
        for v in VARIANTS:
            rows.append({"excess_path_m": dist, "variant": v,
                         "tcr_db_median": float(np.nanmedian(acc[v]["tcr"][skip:])),
                         "pd": float(np.mean(acc[v]["det"][skip:])), "fa_per_cpi": float(np.mean(acc[v]["fa"][skip:])),
                         "cpis": n_cpi - skip, "beyond_training_span": dist > 129.0})
    return rows


def plot(rows, path, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"svd": "#8c959f", "svd+nmti": "#bf8700", "svd+nmti-tiled": "#cf222e", "band+null": "#1a7f37"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    d = sorted({r["excess_path_m"] for r in rows})
    for v in VARIANTS:
        ax[0].plot(d, [next(r["tcr_db_median"] for r in rows if r["variant"] == v and r["excess_path_m"] == x) for x in d],
                   "o-", color=cols[v], label=v)
        ax[1].plot(d, [next(r["pd"] for r in rows if r["variant"] == v and r["excess_path_m"] == x) for x in d],
                   "o-", color=cols[v], label=v)
    for a in ax:
        a.axvline(129, color="#57606a", ls="--", lw=1)
        a.text(131, a.get_ylim()[0], " NeuralMTI v0.1.0\n training span", fontsize=8, color="#57606a", va="bottom")
        a.set_xlabel("drone excess path (m)")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("target-to-clutter ratio (dB)")
    ax[1].set_ylabel("Pd per CPI (CA-CFAR, Pfa 1e-10)")
    ax[1].set_ylim(-0.05, 1.05)
    ax[0].legend(fontsize=8)
    fig.suptitle(f"Drone (-6 dBsm-equivalent) on one UE-to-gNB SRS link, 40-slot CPIs; {label}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint", help="NeuralMTI v0.1.0 weights (neural_mti.pt from nvidia/aerial-isac-neural-mti)")
    g.add_argument("--placeholder", action="store_true", help="untrained network with v0.1.0's architecture: plumbing test only")
    ap.add_argument("--cpis", type=int, default=12)
    ap.add_argument("--distances", type=float, nargs="*", default=list(DISTANCES_M))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "results" / "neural_mti"))
    a = ap.parse_args()
    if not available():
        sys.exit("needs PyTorch and the NVIDIA aerial-isac-sdk: pip install -e /path/to/aerial-isac-sdk[measured]")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = placeholder_checkpoint(out / "placeholder_untrained.pt") if a.placeholder else Path(a.checkpoint)
    label = "UNTRAINED PLACEHOLDER (plumbing test, not a result)" if a.placeholder else f"checkpoint {ck.name}"
    filt = NeuralMtiFilter(ck, device=a.device)
    rows = study(filt, a.distances, a.cpis, a.seed)
    print(f"{label}\n{'path m':>7s}  {'variant':16s}{'TCR dB':>8s}{'Pd':>7s}{'FA/CPI':>8s}")
    for r in rows:
        print(f"{r['excess_path_m']:7.0f}  {r['variant']:16s}{r['tcr_db_median']:8.1f}{r['pd']:7.2f}{r['fa_per_cpi']:8.2f}")
    (out / "summary.json").write_text(json.dumps({"checkpoint": str(ck), "placeholder": a.placeholder, "rows": rows}, indent=2))
    plot(rows, out / "neural_mti_study.png", label)
    print(f"wrote {out / 'summary.json'} and neural_mti_study.png")


if __name__ == "__main__":
    main()
