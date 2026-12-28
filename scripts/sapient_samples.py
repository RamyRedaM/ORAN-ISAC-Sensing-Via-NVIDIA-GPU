"""Sample simulations of the SAPIENT output (v0.16.0) for the README: what a fusion node receives from this system.

The three scenes of ``sapient_test.py`` are sent live through Dstl's Apex middleware; the figures use only the messages
that the fusion node behind it decoded.

    python scripts/sapient_samples.py --apex-python apexenv/bin/python     # setup: see sapient_test.py
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

KINDS = ("registration", "status_report", "detection_report", "task", "task_ack")
STYLE = {"Air Vehicle": ("#1f6fb2", "o"), "Animal": ("#c25a00", "^"), "Land Vehicle": ("#3b7d3b", "s"),
         "Human": ("#8a4fa3", "D"), "not classified yet": ("#6b6b6b", "x")}


def simulate(python: str) -> dict:
    import sapient_test as T
    out = {}
    with tempfile.TemporaryDirectory(prefix="sapient_") as td:
        src = T.sources(Path(td), 4.8, senf_duration=6.0)
        apex = T.Apex(python, Path(td) / "apex")
        try:
            fusion = T.FusionNode(apex.peer)
            for name, (node, frames, method) in src.items():
                asked = []

                def on_frame(k):
                    if k in (1, 2):
                        fusion.task(node.node_id, ("Status", "Self destruct")[k - 1])
                        asked.append(time.time())
                T.play(node, frames, method, "127.0.0.1", apex.child, on_frame)
                time.sleep(0.5)
                got = [m for m in fusion.messages if m.node_id == node.node_id]
                t0 = min(m.timestamp.ToNanoseconds() for m in got) / 1e9
                rows = [{"kind": m.WhichOneof("content"), "t": m.timestamp.ToNanoseconds() / 1e9 - t0} for m in got]
                for r, m in zip(rows, got):
                    if r["kind"] == "detection_report":
                        d = m.detection_report
                        c = d.classification[0] if d.classification else None
                        r.update(object=d.object_id, lon=d.location.x, lat=d.location.y, state=d.state,
                                 height=d.location.z if d.location.HasField("z") else None,
                                 cls=c.type if c else "not classified yet", sub=c.sub_class[0].type if c and c.sub_class else "")
                    if r["kind"] == "status_report":
                        r["goodbye"] = m.status_report.system == 5
                    if r["kind"] == "task_ack":
                        r["accepted"] = m.task_ack.task_status == 1
                rows += [{"kind": "task", "t": t - t0} for t in asked]
                out[name] = sorted(rows, key=lambda r: r["t"])
        finally:
            apex.stop()
    return out


def draw(d: dict, out: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 130, "savefig.bbox": "tight"})
    figs = {}
    rows = [r for r in d["downlink sites"] if r["kind"] == "detection_report" and r["state"] != "lost"]
    fig, ax = plt.subplots(figsize=(8.5, 5.6), layout="constrained")
    objects = {}
    for r in rows:
        objects.setdefault(r["object"], []).append(r)
    lat = [r["lat"] for r in rows]
    span = max(lat) - min(lat)
    for o in objects.values():
        ax.plot([r["lon"] for r in o], [r["lat"] for r in o], "-", color="#c9cdd2", lw=1, zorder=1)
        for r in o:
            c, m = STYLE[r["cls"]]
            ax.plot(r["lon"], r["lat"], m, color=c, ms=4.5, mew=1.2, zorder=2)
        e, right, up = o[-1], o[-1]["lon"] >= o[0]["lon"], o[-1]["lat"] >= o[0]["lat"]     # label ahead of the target
        ax.annotate(e["sub"] or e["cls"], (e["lon"], e["lat"]), xytext=(6 if right else -6, 6 if up else -6),
                    textcoords="offset points", fontsize=9, ha="left" if right else "right", va="bottom" if up else "top")
    for c in dict.fromkeys(r["cls"] for r in rows):
        ax.plot([], [], STYLE[c][1], color=STYLE[c][0], ms=6, mew=1.5, label=c)
    ax.ticklabel_format(useOffset=False)
    ax.locator_params(axis="x", nbins=6)
    ax.set(xlabel="Longitude (degrees, WGS84)", ylabel="Latitude (degrees, WGS84)",
           title=f"Map at the fusion node: {len(rows)} detection reports, {len(objects)} objects")
    ax.set_aspect(1 / 0.906)                               # cosine of 25 degrees latitude
    ax.margins(x=0.16, y=0.1)
    ax.set_ylim(min(lat) - 0.08 * span, max(lat) + 0.12 * span)
    fig.legend(loc="outside lower center", ncols=4)
    fig.savefig(out / "fusion_node_map.png")
    figs["fusion_node_map.png"] = fig

    rows = d["uplink drone"]
    fig, ax = plt.subplots(figsize=(9, 3.4), layout="constrained")
    name = {"registration": "Registration", "status_report": "Status report", "detection_report": "Detection report",
            "task": "Task (from fusion node)", "task_ack": "Task answer"}
    for i, k in enumerate(KINDS):
        for r in (r for r in rows if r["kind"] == k):
            hollow = k == "task_ack" and not r["accepted"] or r.get("state") == "lost" or r.get("goodbye")
            ax.plot(r["t"], -i, "o", ms=7, mew=1.5, color="#c25a00" if k == "task" else "#1f6fb2", mfc="w" if hollow else None, alpha=0.8)
    bye = [r["t"] for r in rows if r.get("goodbye")]
    lost = [r["t"] for r in rows if r.get("state") == "lost"]
    no = [r["t"] for r in rows if r["kind"] == "task_ack" and not r["accepted"]]
    for t, y, text in ([(bye[-1], -1, "goodbye")] if bye else []) + ([(lost[-1], -2, "tracks lost")] if lost else []) + ([(no[0], -4, "unknown task rejected")] if no else []):
        ax.annotate(text, (t, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks([-i for i in range(len(KINDS))], [name[k] for k in KINDS])
    ax.set(xlabel="Seconds since registration", title="One live session, uplink scene with a drone and a pedestrian", ylim=(-4.6, 0.6))
    ax.margins(x=0.09)
    ax.grid(axis="x", color="#e3e6ea", lw=0.8)
    ax.set_axisbelow(True)
    fig.savefig(out / "session.png")
    figs["session.png"] = fig
    return figs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apex-python", help="Python that has Apex installed; without it, only redraw from samples.json")
    ap.add_argument("--out", default=str(ROOT / "results" / "sapient"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.apex_python:
        (out / "samples.json").write_text(json.dumps(simulate(a.apex_python)) + "\n")
    return draw(json.loads((out / "samples.json").read_text()), out)


if __name__ == "__main__":
    main()
