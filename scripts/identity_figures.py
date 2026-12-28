"""Figures of the identity check (roadmap item 7.2), drawn from the recorded study (no new simulation).

    python scripts/identity_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STYLE = {"cooperative": ("#1f6fb2", "o", "cooperative"), "non_cooperative": ("#b3261e", "D", "non-cooperative"),
         "not_applicable": ("#6b6b6b", "^", "bird or vehicle, needs no id"), "pending": ("#c08a00", "s", "open")}


def draw(study: dict, chain: dict, out: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 130, "savefig.bbox": "tight"})
    figs = {}
    log = chain["log"]
    last = log[-1]
    fig, ax = plt.subplots(figsize=(8.2, 6.6), layout="constrained")
    used = set()
    for r in last["tracks"]:
        p = np.array([x["pos"][:2] for f in log for x in f["tracks"] if x["id"] == r["id"]])
        c, m, label = STYLE[r["flag"]]
        ax.plot(p[:, 0], p[:, 1], "-", color=c, lw=2, alpha=0.35)
        ax.plot(*p[-1], m, color=c, ms=9, label=None if r["flag"] in used else label)
        used.add(r["flag"])
        ax.annotate(r.get("uas_id") or {"not_applicable": r["class"], "non_cooperative": "no id", "pending": "open"}[r["flag"]], p[-1],
                    xytext=(9, 5), textcoords="offset points", fontsize=9)
    al = {a["uas_id"]: a for a in last["alerts"] if a["kind"] == "position_unsupported"}
    where = {r["id"]: r["pos"] for r in last["tracks"]}
    for k, a in enumerate(al.values()):
        q = a["claimed_positions_m"][0]
        ax.plot(q[0], q[1], "x", color="#b3261e", ms=11, mew=2.5, label="declared position without a drone" if k == 0 else None)
        text, at, ha = "declared drone, nothing there", (12, 6), "left"
        if "likely_track" in a:
            p = where[a["likely_track"]]
            ax.annotate("", (p[0], p[1]), (q[0], q[1]), arrowprops={"arrowstyle": "->", "color": "#b3261e", "ls": "--", "shrinkA": 8, "shrinkB": 8})
            text, at, ha = f"false position, likely\nsender {a['offset_m']:.0f} m away", (-12, -14), "right"
        ax.annotate(text, (q[0], q[1]), xytext=at, textcoords="offset points", fontsize=9, color="#b3261e", ha=ha, va="center",
                    bbox={"fc": "w", "ec": "none", "alpha": 0.8, "pad": 1})
    ax.set(xlabel="East (m)", ylabel="North (m)", title=f"Radar chain, eight targets, after {last['t']:.0f} s: verdict on every track")
    ax.set_aspect("equal")
    ax.margins(0.12)
    fig.legend(loc="outside lower center", ncols=2)
    fig.savefig(out / "identity_map.png")
    figs["identity_map.png"] = fig

    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    for acc, c, m in ((3.0, "#0b3c66", "o"), (10.0, "#1f6fb2", "s"), (30.0, "#c25a00", "^")):
        r = [x for x in study["offset"] if x["acc_m"] == acc]
        ax.plot([x["offset_m"] for x in r], [100 * x["flagged"] for x in r], "-", marker=m, color=c, lw=2,
                label=f"declared accuracy {acc:.0f} m")
    ax.set(xlabel="How far the declared position is wrong (m)", ylabel="Scenes with an alert (%)", ylim=(-4, 104),
           title="How large a false position must be to be seen (60 scenes per point)")
    ax.grid(color="#e3e6ea", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    fig.savefig(out / "identity_offset.png")
    figs["identity_offset.png"] = fig
    return figs


if __name__ == "__main__":
    d = ROOT / "results" / "identity"
    draw(json.loads((d / "identity_study.json").read_text()), json.loads((d / "chain_log.json").read_text()), d)
