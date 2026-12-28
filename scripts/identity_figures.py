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


def draw(study: dict, chain: dict, repeat: dict, out: Path) -> dict:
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

    # one row per track: how its flag changes with time; two rows for the alerts
    rows = {}
    for f in log:
        for r in f["tracks"]:
            rows.setdefault(r["id"], []).append((f["t"], r["flag"], r.get("uas_id"), r["class"]))
    step = float(np.median(np.diff([f["t"] for f in log])))
    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    names, hatch = [], {"pending": "///", "not_applicable": "..."}
    for y, v in enumerate(rows.values()):
        a = 0
        for k in range(1, len(v) + 1):
            if k == len(v) or v[k][1] != v[a][1]:
                c, _, label = STYLE[v[a][1]]
                pale = v[a][1] == "pending"
                ax.barh(y, v[k - 1][0] + step - v[a][0], left=v[a][0], height=0.62, color="#ffffff" if pale else c, edgecolor=c,
                        lw=1, hatch=hatch.get(v[a][1]) if pale else None)
                if v[k - 1][2]:
                    ax.text(v[a][0] + 0.1, y, v[k - 1][2], color="w", va="center", fontsize=9)
                a = k
        names.append(f"track {y + 1}, {v[-1][3].replace('_', ' ')}")
    alerts = {}
    for f in log:
        for x in f["alerts"]:
            alerts.setdefault(x["uas_id"], []).append(f["t"])
    text = {"GHOST": "alert: declared drone, nothing there", "LIAR": "alert: false position"}
    for uas, t in sorted(alerts.items()):
        y = len(names)
        ax.barh(y, t[-1] + step - t[0], left=t[0], height=0.62, color="#5b1a8c", edgecolor="#5b1a8c", lw=1)
        ax.text(t[0] + 0.1, y, f"id {uas}", color="w", va="center", fontsize=9)
        names.append(text[uas])
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set(xlabel="Time (s)", xlim=(0, log[-1]["t"] + 2 * step), title="Radar chain: when each track gets its verdict, and when the alerts start")
    key = [plt.Rectangle((0, 0), 1, 1, fc="w" if k == "pending" else c, ec=c, hatch=hatch.get(k) if k == "pending" else None, label=label)
           for k, (c, _, label) in STYLE.items()] + [plt.Rectangle((0, 0), 1, 1, fc="#5b1a8c", label="alert active")]
    fig.legend(handles=key, loc="outside lower center", ncols=3)
    fig.savefig(out / "identity_timeline.png")
    figs["identity_timeline.png"] = fig

    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    for s, ls, m, name in ((study["scenes"], "-", "o", "first set"), (repeat["scenes"], "--", "s", "second set")):
        n = s["nearest_neighbour_right"]
        ax.plot([float(k.split()[0]) for k in n], [100 * x for x in n.values()], ls, marker=m, color="#8a8a8a", lw=2,
                label=f"nearest declared position, {name}")
        ax.axhline(100 * s["right"], ls=ls, color="#1f6fb2", lw=2, label=f"identity check, {name}")
    ax.axhline(95, color="#b3261e", ls=":", lw=1.5, label="gate, 95 %")
    ax.set(xlabel="Largest distance accepted by the nearest-position rule (m)", ylabel="Tracks with the right verdict (%)", ylim=(55, 100),
           title="Identity check against simple matching (300 scenes per set)")
    ax.grid(color="#e3e6ea", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    fig.savefig(out / "identity_methods.png")
    figs["identity_methods.png"] = fig
    return figs


if __name__ == "__main__":
    d = ROOT / "results" / "identity"
    draw(json.loads((d / "identity_study.json").read_text()), json.loads((d / "chain_log.json").read_text()),
         json.loads((d / "identity_replication.json").read_text()), d)
