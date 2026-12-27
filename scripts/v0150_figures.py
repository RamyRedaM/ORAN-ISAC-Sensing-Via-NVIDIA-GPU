"""Figures of v0.15.0, drawn from the recorded studies (no new simulation).

    python scripts/v0150_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GREY, BLUE = "#a9b1ba", "#1f6fb2"
LABEL = {"srs400": "SRS\n400/s", "srs100": "SRS\n100/s", "pusch_tdma": "PUSCH in turn\nwhole band",
         "pusch_fdma": "PUSCH\nquarter band"}


def bars(ax, x, a, b, fmt):
    for off, v, c, lab in ((-0.2, a, GREY, "v0.14.1 chain"), (0.2, b, BLUE, "with v0.15.0 option")):
        r = ax.bar(x + off, v, 0.38, color=c, label=lab)
        ax.bar_label(r, fmt=fmt, fontsize=8, padding=2)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    s = json.loads((ROOT / "results" / "migration" / "migration_study.json").read_text())
    rows = {(r["scene"], r["config"], r["migration"]): r for r in s["summary"]}
    x = np.arange(len(LABEL))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for a, sc, key, title in ((ax[0], "fast", "car", "15 m/s car, loop with instant corners: share tracked"),
                              (ax[1], "straight", "car", "15 m/s car, straight road: share tracked"),
                              (ax[2], "fast", "false_per_frame", "False tracks per frame, loop scene")):
        bars(a, x, [rows[sc, c, "none"][key] for c in LABEL], [rows[sc, c, "search"][key] for c in LABEL], "%.2f")
        a.set_xticks(x, LABEL.values(), fontsize=8)
        a.set_title(title, fontsize=10)
    for a in ax[:2]:
        a.axhline(0.9, color="k", lw=0.8, ls="--")
        a.text(3.62, 0.9, "gate\n0.9", fontsize=8, va="center", clip_on=False)
        a.set_xlim(-0.6, 3.6)
        a.set_ylim(0, 1.25)
    ax[0].legend(fontsize=8, loc="upper left", ncol=2, frameon=False)
    fig.suptitle(f"Range migration search on synthetic Scene B, held-out seeds {s['held_out_seeds']} (simulation)", fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "migration" / "migration_study.png", dpi=130)
    plt.close(fig)

    d = ROOT / "results" / "site_fusion"
    old, new = (json.loads((d / f).read_text())["modes"]["hybrid"]["tracked"]
                for f in ("site_fusion_seed2.json", "site_velocity_seed2.json"))
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    for a, k, title, obj in ((ax[0], "velocity_error_p90_mps", "3-D velocity error (m/s)", 5),
                             (ax[1], "horizontal_error_p90_m", "Horizontal error (m)", 10),
                             (ax[2], "vertical_error_p90_m", "Vertical error (m)", 10)):
        r = a.bar([0, 1], [old[k], new[k]], 0.6, color=[GREY, BLUE])
        a.bar_label(r, fmt="%.2f", fontsize=9, padding=2)
        a.axhline(obj, color="k", lw=0.8, ls="--")
        a.text(1.4, obj * 1.02, f"objective {obj}", fontsize=8, ha="right", va="bottom")
        a.set_xticks([0, 1], ["v0.14.1", "speeds from\nall sites"])
        a.set_xlim(-0.5, 1.5)
        a.set_ylim(0, max(old[k], obj) * 1.15)
        a.set_title(title, fontsize=10)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Tracked drones, 90th percentile, TR 38.765 profile with 3 neighbour sites, held-out seed 2 (simulation)", fontsize=10)
    fig.tight_layout()
    fig.savefig(d / "site_velocity.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
