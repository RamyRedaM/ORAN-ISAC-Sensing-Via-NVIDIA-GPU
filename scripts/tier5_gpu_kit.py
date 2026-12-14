"""Tier 5 run kit for an NVIDIA GPU host (DGX Spark, GH200 or a CUDA workstation).

The Tier 5 items that need an NVIDIA GPU, Hugging Face or the Holoscan SDK cannot run in a CPU-only build
environment. This script runs each of them on a GPU host with one command, checks each against its test gate
from the Tier 5 plan, and writes one report (``results/tier5/gpu_kit_<host>.json`` and ``.md``):

  gpu        5.1  GPU path equal to the CPU (scripts/gpu_check.py); time per link per CPI at most 20 ms
                  (scripts/benchmark.py); range-Doppler timing next to NVIDIA's published 2.4 ms (DGX Spark)
                  and 1.6 ms (GH200) (scripts/gpu_rd_benchmark.py)
  nmti       5.2  drone NeuralMTI: plan, trace (Sionna RT), train (fine-tuned from NVIDIA's v0.1.0 weights),
                  study on held-out drone scenes (fewer false alarms than classic processing at equal or
                  better detection), model card with the checkpoint's SHA-256; upload only with --publish
  holoscan   5.5  camera fusion as a Holoscan application: track frames identical to the v0.9.0 camera fusion,
                  99th-percentile time per track frame inside the 0.32 s hop
  dataset    5.6  the measured nvidia/aerial-isac-srs-iq runs through the chain, next to NVIDIA's own results
                  (scripts/dataset_benchmark.py), and end-to-end chain E11

    python scripts/tier5_gpu_kit.py --steps gpu holoscan
    python scripts/tier5_gpu_kit.py --steps dataset --dataset ~/aerial-isac-srs-iq [--download]
    python scripts/tier5_gpu_kit.py --steps nmti --work ~/nmti-drone --init-checkpoint checkpoints/neural_mti_v0.1.0.pt

A step whose prerequisites are missing is reported as NOT RUN with the reason, never as a pass.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PY = sys.executable
NVIDIA_RD_MS = {"DGX Spark": 2.4, "GH200": 1.6}     # ISAC SDK 1.1, per range-Doppler map, as NVIDIA publishes
BUDGET_MS = 20.0                                   # per link per CPI, the Tier 5 gate
HOP_S = 0.32


def sh(cmd, log: Path, timeout=None, env=None):
    t0 = time.perf_counter()
    with open(log, "w") as f:
        p = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, timeout=timeout, env=env)
    return p.returncode, log.read_text(errors="replace"), round(time.perf_counter() - t0, 1)


def result(item, status, gates=None, detail=None, why=None):
    return {"item": item, "status": status, "gates": gates or {}, "detail": detail or {}, **({"reason": why} if why else {})}


# --------------------------------------------------------------------------- 5.1
def step_gpu(a, logs: Path) -> dict:
    rc, out, _ = sh([PY, "scripts/gpu_check.py"], logs / "gpu_check.log", 3600)
    if rc == 1:
        return result("5.1", "NOT RUN", why="no usable NVIDIA GPU (gpu_check.py exit 1): " + out.strip()[-300:])
    rc_b, out_b, _ = sh([PY, "scripts/benchmark.py"], logs / "benchmark.log", 3600)
    proc = [float(x) for x in re.findall(r"process\s+([0-9.]+)\s*ms", out_b)]
    dev = re.search(r"Device:\s*(.+)", out_b)
    rc_r, _, _ = sh([PY, "scripts/gpu_rd_benchmark.py", "--name", f"tier5_{platform.node()}"], logs / "gpu_rd.log", 7200)
    rd_file = ROOT / "results" / "gpu_benchmark" / f"tier5_{platform.node()}.json"
    rd = json.loads(rd_file.read_text()) if rd_file.exists() else None
    gates = {"gpu_equals_cpu": rc == 0,
             "per_link_per_cpi_at_most_20ms": bool(proc) and max(proc) <= BUDGET_MS,
             "timing_table_written": rd is not None}
    return result("5.1", "PASS" if all(gates.values()) else "FAIL", gates,
                  {"device": dev.group(1).strip() if dev else None, "process_ms_per_link": proc,
                   "budget_ms": BUDGET_MS, "range_doppler": rd, "nvidia_published_ms": NVIDIA_RD_MS,
                   "gpu_check_exit": rc, "benchmark_exit": rc_b, "gpu_rd_exit": rc_r})


# --------------------------------------------------------------------------- 5.2
def step_nmti(a, logs: Path) -> dict:
    try:
        import aerial_isac  # noqa: F401
    except Exception as e:
        return result("5.2", "NOT RUN", why=f"NVIDIA ISAC SDK not importable ({e}); install it with its [measured] extra")
    w = Path(a.work).expanduser()
    w.mkdir(parents=True, exist_ok=True)
    steps = [("plan", [PY, "scripts/neural_mti_drone.py", "plan", "--out", w / "plan"]),
             ("trace", [PY, "scripts/neural_mti_drone.py", "trace", "--plan", w / "plan", "--dataset", w / "ds"]),
             ("train", [PY, "scripts/neural_mti_drone.py", "train", "--dataset", w / "ds", "--out", w / "train"]
              + (["--init-checkpoint", a.init_checkpoint] if a.init_checkpoint else []))]
    detail = {}
    for name, cmd in steps:
        rc, out, sec = sh(cmd, logs / f"nmti_{name}.log", None)
        detail[name] = {"exit": rc, "seconds": sec}
        if rc != 0:
            return result("5.2", "FAIL" if name != "trace" or "Sionna" not in out else "NOT RUN", {}, detail,
                          f"step {name} failed: " + out.strip()[-400:])
    cks = sorted((w / "train").rglob("*.pt"), key=lambda p: p.stat().st_mtime)
    if not cks:
        return result("5.2", "FAIL", {}, detail, "training wrote no checkpoint")
    ck = cks[-1]
    rc, _, sec = sh([PY, "scripts/neural_mti_study.py", "--checkpoint", ck, "--device", "cuda", "--out", w / "study"],
                    logs / "nmti_study.log", None)
    rows = json.loads((w / "study" / "summary.json").read_text())["rows"] if rc == 0 else []
    by = {}
    for r in rows:
        by.setdefault(r["variant"], []).append(r)

    def mean(v, k):
        return sum(r[k] for r in by.get(v, [])) / max(len(by.get(v, [])), 1)
    best_classic = min(("svd", "band+null"), key=lambda v: mean(v, "fa_per_cpi")) if by else None
    gates = {}
    if by:
        gates["fewer_false_alarms_than_classic"] = mean("svd+nmti-tiled", "fa_per_cpi") < mean(best_classic, "fa_per_cpi")
        gates["detection_not_worse"] = mean("svd+nmti-tiled", "pd") >= mean(best_classic, "pd") - 0.02
    metrics = {v: {"pd": mean(v, "pd"), "fa_per_cpi": mean(v, "fa_per_cpi")} for v in by}
    (w / "eval.json").write_text(json.dumps(metrics, indent=1))
    rc_c, _, _ = sh([PY, "scripts/neural_mti_drone.py", "card", "--checkpoint", ck, "--metrics", w / "eval.json",
                     "--out", w / "card"], logs / "nmti_card.log")
    gates["card_with_sha256"] = rc_c == 0 and (w / "card" / "checkpoint.sha256").exists()
    if a.publish:
        rc_p, _, _ = sh([PY, "scripts/neural_mti_drone.py", "publish", "--checkpoint", ck, "--card",
                         w / "card" / "README.md", "--confirm"], logs / "nmti_publish.log")
        gates["published"] = rc_p == 0
    detail.update({"checkpoint": str(ck), "study": metrics, "classic_reference": best_classic,
                   "e8_ghost_tracks_gate": "not automated: needs the NeuralMTI stage inside the dApp chain"})
    return result("5.2", "PASS" if gates and all(gates.values()) else "FAIL", gates, detail)


# --------------------------------------------------------------------------- 5.5
def step_holoscan(a, logs: Path) -> dict:
    from droneisac.holoscan_fusion import holoscan_available, run_holoscan
    if not holoscan_available():
        return result("5.5", "NOT RUN", why="Holoscan SDK not importable (pip install holoscan; needs the NVIDIA driver)")
    import numpy as np
    from droneisac import e3trace as E
    from droneisac.camera import CameraLabels, GroundHomography, PinholeCamera, SyntheticCameraRun, pairs_from_run
    from droneisac.camera_fusion import CameraFusion
    from droneisac.dapp_core import SrsDappCore, replay_trace
    from droneisac.srs_multistatic import SyntheticCapture, scene_b_targets
    names = {"pedestrian": "person", "car": "car"}
    gates, detail = {}, {}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        SyntheticCapture(targets=scene_b_targets("ground"), duration_s=a.duration).write(d)
        truth = [(names.get(n, n), g) for n, g in E.load_targets(d / "world.json")]
        SyntheticCameraRun(camera=PinholeCamera(position=(0.0, 10.0, 6.0), yaw_deg=90.0, pitch_deg=-11.0),
                           seed=23).write(d, truth, 0.0, a.duration, 0.0)
        labels = CameraLabels.from_run(d)
        px, gr = pairs_from_run(labels, truth)
        H = GroundHomography.fit(px, gr)
        for mode in ("label", "fused"):
            ref = replay_trace(SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu",
                                           camera=CameraFusion(labels, H, mode=mode)), d / "srs_iq.trace")[1]
            got, ms = run_holoscan(d / "srs_iq.trace", d / "network.json", d / "ue_map.csv",
                                   camera=CameraFusion(labels, H, mode=mode), device="auto")
            p99 = float(np.percentile(ms, 99)) if ms else None
            gates[f"{mode}_frames_identical_to_v0.9.0"] = got == ref
            gates[f"{mode}_p99_frame_time_within_hop"] = p99 is not None and p99 <= HOP_S * 1e3
            detail[mode] = {"frames": len(got), "frame_ms_p50": float(np.percentile(ms, 50)) if ms else None,
                            "frame_ms_p99": p99}
    return result("5.5", "PASS" if all(gates.values()) else "FAIL", gates, detail)


# --------------------------------------------------------------------------- 5.6
def step_dataset(a, logs: Path) -> dict:
    if not a.dataset:
        return result("5.6", "NOT RUN", why="--dataset not given (local copy of nvidia/aerial-isac-srs-iq)")
    cmd = [PY, "scripts/dataset_benchmark.py", "--root", a.dataset] + (["--download"] if a.download else [])
    rc, out, sec = sh(cmd, logs / "dataset.log", None)
    f = ROOT / "results" / "dataset" / "summary_all.json"
    rows = json.loads(f.read_text()) if f.exists() else []
    rc_e, _, _ = sh([PY, "scripts/e2e_audit.py", "--only", "E11", "--dataset", a.dataset,
                     "--out", ROOT / "results" / "tier5" / "e2e_e11"], logs / "e2e_e11.log", None)
    e11 = ROOT / "results" / "tier5" / "e2e_e11" / "e2e_audit.json"
    e11_status = None
    if e11.exists():
        ch = [c for c in json.loads(e11.read_text()).get("chains", []) if c.get("chain") == "E11"]
        e11_status = ch[0].get("status") if ch else None
    gates = {"every_run_scored": rc == 0 and len(rows) > 0 and all("tracked" in json.dumps(r) for r in rows),
             "e2e_E11_not_failed": e11_status in ("PASS", "WARN")}
    return result("5.6", "PASS" if all(gates.values()) else "FAIL", gates,
                  {"runs": rows, "seconds": sec, "e11": e11_status})


def write_md(rep: dict, path: Path):
    lines = [f"# Tier 5 GPU run kit, {rep['host']}", "", f"droneisac {rep['version']}, {rep['date']}", "",
             "| Item | Status | Gates |", "|---|---|---|"]
    for r in rep["results"]:
        g = ", ".join(f"{k}: {'yes' if v else 'no'}" for k, v in r["gates"].items()) or r.get("reason", "")
        g = " ".join(str(g).split()).replace("|", "/")
        lines.append(f"| {r['item']} | {r['status']} | {g} |")
    path.write_text("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", nargs="+", default=["gpu", "holoscan", "dataset", "nmti"],
                    choices=["gpu", "nmti", "holoscan", "dataset"])
    ap.add_argument("--dataset", default=None, help="local copy of nvidia/aerial-isac-srs-iq")
    ap.add_argument("--download", action="store_true", help="fetch the dataset runs from Hugging Face first")
    ap.add_argument("--work", default="~/nmti-drone", help="work folder for the drone NeuralMTI")
    ap.add_argument("--init-checkpoint", default=None, help="NVIDIA's NeuralMTI v0.1.0 weights to fine-tune from")
    ap.add_argument("--publish", action="store_true", help="upload the drone NeuralMTI (needs HF_TOKEN)")
    ap.add_argument("--duration", type=float, default=4.8, help="capture length for the Holoscan check (s)")
    ap.add_argument("--out", default=str(ROOT / "results" / "tier5"))
    a = ap.parse_args(argv)
    import droneisac
    out = Path(a.out)
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    fn = {"gpu": step_gpu, "nmti": step_nmti, "holoscan": step_holoscan, "dataset": step_dataset}
    results = []
    for s in a.steps:
        try:
            r = fn[s](a, logs)
        except Exception as e:                       # a crash is a failure, with its reason
            r = result({"gpu": "5.1", "nmti": "5.2", "holoscan": "5.5", "dataset": "5.6"}[s], "FAIL", why=repr(e))
        results.append(r)
        print(f"[{r['status']}] {r['item']} {s}: {r['gates'] or r.get('reason', '')}")
    rep = {"host": platform.node(), "version": droneisac.__version__, "date": time.strftime("%Y-%m-%d %H:%M"),
           "results": results}
    (out / f"gpu_kit_{platform.node()}.json").write_text(json.dumps(rep, indent=1, default=str))
    write_md(rep, out / f"gpu_kit_{platform.node()}.md")
    return rep


if __name__ == "__main__":
    rep = main()
    sys.exit(1 if any(r["status"] == "FAIL" for r in rep["results"]) else 0)
