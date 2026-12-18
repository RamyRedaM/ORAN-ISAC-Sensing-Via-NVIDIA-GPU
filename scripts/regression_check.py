"""Regression check: rerun the v0.8.0 golden results (G1 to G11) and compare them with the baseline.

Every Tier 3 change is merged only if each check gives its baseline result, or the change is intended and
recorded (CHANGELOG.md, AUDIT.md). The baseline lives in ``results/baseline/v0.8.0/``. Intended changes are also
listed in ``results/baseline/accepted_changes.json`` (check, path, accepted value, release, reason): the exact checks
compare against the accepted value there, so a later drift from it still fails.

    python scripts/regression_check.py --fast                 # G1, G2, G3, G10, G11 (about 15 min)
    python scripts/regression_check.py --full --agent PATH    # all of G1 to G11 (about 65 min)
    python scripts/regression_check.py --only G3,G8

| Check | Reruns | Rule |
|---|---|---|
| G1 | pytest | all pass, at least as many tests as the baseline |
| G2 | scripts/audit.py | every baseline check still PASS (new checks may be added) |
| G3 | recorded three-site reports through fusion and tracking | identical |
| G4 | run_senf_demo.py wide and sweep | coverage and false tracks not worse; RMSE within 0.5 m or 25 % |
| G5 | run_demo.py | identical (fixed seed) |
| G6 | scene_b_benchmark.py | identical (SKIP without the NVIDIA SDK) |
| G7 | default capture trace bytes; e3_replay_test.py | identical; all gates pass (SKIP without --agent) |
| G8 | fronthaul_parser_benchmark.py | bit exact; speed at least 90 % of the baseline |
| G9 | tracker_benchmark.py | identical |
| G10 | frozen interfaces | no field removed or renamed |
| G11 | imports without the Tier 3 extras | all import |
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = ROOT / "results" / "baseline" / "v0.8.0"
TIMING = re.compile(r"(wall|timing|_ms|ms_per|per_s|kbit|duration|seconds)", re.I)
FAST = ["G1", "G2", "G3", "G10", "G11"]
ALL = [f"G{i}" for i in range(1, 12)]


def _run(cmd, timeout=7200, env=None):
    t = time.time()
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout,
                       env={**os.environ, **(env or {})})
    return r, time.time() - t


def _base(name):
    return json.loads((BASE / name).read_text())


def compare_exact(base, new, path="", tol=1e-6, out=None):
    """Numbers equal within ``tol`` (timings ignored); strings and booleans equal. Returns differences."""
    out = [] if out is None else out
    if TIMING.search(path):
        return out
    if isinstance(base, dict):
        for k, v in base.items():
            if k not in new:
                out.append(f"{path}/{k}: missing")
            else:
                compare_exact(v, new[k], f"{path}/{k}", tol, out)
    elif isinstance(base, list):
        if len(base) != len(new):
            out.append(f"{path}: length {len(base)} -> {len(new)}")
        for i, (a, b) in enumerate(zip(base, new)):
            compare_exact(a, b, f"{path}[{i}]", tol, out)
    elif isinstance(base, (int, float)) and not isinstance(base, bool) and base is not None:
        if new is None or abs(float(base) - float(new)) > tol * max(1.0, abs(float(base))):
            out.append(f"{path}: {base} -> {new}")
    elif base != new:
        out.append(f"{path}: {base!r} -> {new!r}")
    return out


ACCEPTED = ROOT / "results" / "baseline" / "accepted_changes.json"


def _accepted(check: str, base):
    """The baseline with the accepted changes of ``check`` applied (paths as ``compare_exact`` prints them)."""
    if not ACCEPTED.exists():
        return base, []
    recs = [r for r in json.loads(ACCEPTED.read_text())["changes"] if r["check"] == check]
    base = json.loads(json.dumps(base))
    for r in recs:
        node, parts = base, re.findall(r"/([^/\[]+)|\[(\d+)\]", r["path"])
        keys = [k if k else int(i) for k, i in parts]
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = r["value"]
    return base, sorted({r["release"] for r in recs})


def g1():
    r, s = _run([sys.executable, "-m", "pytest", "-q"])
    m = re.search(r"(\d+) passed", r.stdout)
    failed = re.search(r"(\d+) failed", r.stdout)
    n = int(m.group(1)) if m else 0
    ok = r.returncode == 0 and n >= 40
    return ok, f"{n} passed" + (f", {failed.group(1)} failed" if failed else ""), s


def g2():
    out = Path(tempfile.mkdtemp()) / "audit.json"
    r, s = _run([sys.executable, "scripts/audit.py", "--json", str(out)])
    now = {c["check"]: c for c in json.loads(out.read_text())} if out.exists() else {}
    bad = []
    for c in _base("audit.json"):
        n = now.get(c["check"])
        if n is None:
            bad.append(f"{c['check']} missing")
        elif n["status"] != c["status"] and not (c["status"] == "SKIP" and n["status"] == "PASS"):
            bad.append(f"{c['check']} {c['status']} -> {n['status']}")
    extra = sorted(set(now) - {c["check"] for c in _base("audit.json")})
    fails = [k for k, v in now.items() if v["status"] == "FAIL"]
    ok = not bad and not fails
    return ok, (f"{sum(v['status'] == 'PASS' for v in now.values())} PASS of {len(now)}"
                + (f"; new checks {', '.join(extra)}" if extra else "") + (f"; {bad + fails}" if not ok else "")), s


def g3():
    from droneisac.regression import replay_three_site
    t = time.time()
    new = replay_three_site(BASE / "three_site_reports.pickle.gz")
    diff = compare_exact(_base("three_site_replay.json"), new, tol=1e-9)
    return not diff, "identical" if not diff else "; ".join(diff[:6]), time.time() - t


def g4():
    msgs, ok, t = [], True, time.time()
    for mode in ("wide", "sweep"):
        d = Path(tempfile.mkdtemp())
        r, _ = _run([sys.executable, "scripts/run_senf_demo.py", "--out", str(d), "--beam-mode", mode])
        f = d / f"senf_{mode}_summary.json"
        if r.returncode or not f.exists():
            return False, f"{mode}: run failed {r.stderr[-300:]}", time.time() - t
        b, n = _base(f"senf_{mode}_summary.json"), json.loads(f.read_text())
        for k, bt in b["targets"].items():
            nt = n["targets"][k]
            allow = max(0.5, 0.25 * bt["rmse_m"])
            if nt["coverage"] < bt["coverage"] - 1e-9:
                ok = False
                msgs.append(f"{mode} {k} coverage {bt['coverage']} -> {nt['coverage']}")
            if nt["rmse_m"] is not None and nt["rmse_m"] > bt["rmse_m"] + allow:
                ok = False
                msgs.append(f"{mode} {k} rmse {bt['rmse_m']:.2f} -> {nt['rmse_m']:.2f}")
        if n["false_tracks_per_frame"] > b["false_tracks_per_frame"] + 1e-9:
            ok = False
            msgs.append(f"{mode} false {b['false_tracks_per_frame']} -> {n['false_tracks_per_frame']}")
        msgs.append(f"{mode}: false {n['false_tracks_per_frame']:.3f}, min coverage "
                    f"{min(v['coverage'] for v in n['targets'].values()):.3f}")
    return ok, "; ".join(msgs), time.time() - t


def g5():
    d = Path(tempfile.mkdtemp())
    r, s = _run([sys.executable, "scripts/run_demo.py", "--out", str(d)])
    if r.returncode or not (d / "summary.json").exists():
        return False, "run failed", s
    diff = compare_exact(_base("link_demo_summary.json"), json.loads((d / "summary.json").read_text()))
    return not diff, "identical" if not diff else "; ".join(diff[:6]), s


def g6():
    try:
        import aerial_isac  # noqa: F401
    except Exception:
        return None, "SKIP: NVIDIA ISAC SDK not installed", 0.0
    d = Path(tempfile.mkdtemp())
    r, s = _run([sys.executable, "scripts/scene_b_benchmark.py", "--work", str(d / "work"), "--out", str(d)])
    if r.returncode or not (d / "summary.json").exists():
        return False, f"run failed {r.stderr[-300:]}", s
    base, rel = _accepted("G6", _base("scene_b_summary.json"))
    diff = compare_exact(base, json.loads((d / "summary.json").read_text()))
    shutil.rmtree(d / "work", ignore_errors=True)                       # captures, about 0.5 GB each
    note = f" (with the changes accepted in {', '.join(rel)})" if rel else ""
    return not diff, ("identical" + note) if not diff else "; ".join(diff[:6]), s


def g7(agent=None):
    from droneisac.srs_multistatic import SyntheticCapture
    t = time.time()
    d = Path(tempfile.mkdtemp())
    SyntheticCapture().write(d)
    sha = hashlib.sha256((d / "srs_iq.trace").read_bytes()).hexdigest()
    same = sha == (BASE / "default_capture_trace.sha256").read_text().strip()
    if not agent:
        shutil.rmtree(d, ignore_errors=True)
        return same, ("default capture byte-identical" if same else "default capture CHANGED") + "; E3 agent run SKIP (no --agent)", time.time() - t
    o = Path(tempfile.mkdtemp())
    r, _ = _run([sys.executable, "scripts/e3_replay_test.py", "--agent", agent, "--capture", str(d), "--out", str(o)])
    res = json.loads((o / "e3_replay_test.json").read_text()) if (o / "e3_replay_test.json").exists() else {}
    shutil.rmtree(d, ignore_errors=True)
    ok = same and res.get("pass") is True and res.get("received_slots") == _base("e3_replay_test.json")["received_slots"]
    return ok, f"trace {'identical' if same else 'CHANGED'}; {res.get('received_slots')}/{res.get('trace_slots')} slots, gates {res.get('gates')}", time.time() - t


def g8():
    d = Path(tempfile.mkdtemp())
    r, s = _run([sys.executable, "scripts/fronthaul_parser_benchmark.py", "--out", str(d)])
    f = d / "fronthaul_parser.json"
    if not f.exists():
        return False, "run failed", s
    n, b = json.loads(f.read_text()), _base("fronthaul_parser.json")
    ok, msgs = n.get("pass_bit_exact") is True, []
    for w, bw in b["widths"].items():
        g0, g1_ = bw["devices"]["numpy"]["gbps"], n["widths"][w]["devices"]["numpy"]["gbps"]
        msgs.append(f"{w}b {g1_:.2f} Gbit/s")
        if g1_ < 0.9 * g0:
            ok = False
            msgs[-1] += f" (baseline {g0:.2f})"
    return ok, f"bit exact {n.get('pass_bit_exact')}; " + ", ".join(msgs), s


def g9():
    d = Path(tempfile.mkdtemp())
    r, s = _run([sys.executable, "scripts/tracker_benchmark.py", "--out", str(d)])
    if r.returncode or not (d / "summary.json").exists():
        return False, "run failed", s
    diff = compare_exact(_base("tracker_benchmark_summary.json"), json.loads((d / "summary.json").read_text()))
    return not diff, "identical" if not diff else "; ".join(diff[:6]), s


def g10():
    from droneisac.regression import contract_diff, contract_snapshot
    t = time.time()
    diff = contract_diff(_base("contracts.json"), contract_snapshot(ROOT))
    return not diff, "no field removed or renamed" if not diff else "; ".join(diff), time.time() - t


def g11():
    r, s = _run([sys.executable, "-m", "pytest", "-q", "tests/test_optional_deps.py"])
    return r.returncode == 0, "all modules and scripts import without the Tier 3 extras" if r.returncode == 0 else r.stdout[-400:], s


CHECKS = {"G1": g1, "G2": g2, "G3": g3, "G4": g4, "G5": g5, "G6": g6, "G7": g7, "G8": g8, "G9": g9, "G10": g10, "G11": g11}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fast", action="store_true")
    g.add_argument("--full", action="store_true")
    g.add_argument("--only", default=None)
    ap.add_argument("--agent", default=os.environ.get("E3_AGENT"), help="e3agent_standalone binary for G7")
    ap.add_argument("--label", default=None, help="name of this run, e.g. the release; default: package version")
    ap.add_argument("--out", default=str(ROOT / "results" / "regression"))
    a = ap.parse_args(argv)
    ids = a.only.split(",") if a.only else (ALL if a.full else FAST)
    import droneisac
    label = a.label or f"v{droneisac.__version__}"
    rows = []
    for cid in ids:
        fn = CHECKS[cid]
        try:
            ok, msg, secs = fn(a.agent) if cid == "G7" else fn()
        except Exception as e:  # noqa: BLE001
            ok, msg, secs = False, f"exception {type(e).__name__}: {e}", 0.0
        status = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        rows.append({"check": cid, "status": status, "detail": msg, "seconds": round(secs, 1)})
        print(f"[{status}] {cid}: {msg} ({secs:.0f} s)", flush=True)
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / f"{label}.json").write_text(json.dumps({"label": label, "baseline": "v0.8.0", "checks": rows}, indent=1) + "\n")
    md = [f"# Regression check {label} against v0.8.0", "", "| Check | Result | Detail |", "|---|---|---|"]
    md += [f"| {r['check']} | {r['status']} | {r['detail'].replace('|', '/')} |" for r in rows]
    (o / f"{label}.md").write_text("\n".join(md) + "\n")
    n_fail = sum(r["status"] == "FAIL" for r in rows)
    print(f"\nREGRESSION  {sum(r['status'] == 'PASS' for r in rows)} PASS  {n_fail} FAIL  "
          f"{sum(r['status'] == 'SKIP' for r in rows)} SKIP")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
