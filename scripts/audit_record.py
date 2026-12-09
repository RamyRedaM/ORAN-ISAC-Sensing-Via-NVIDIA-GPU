"""Audit record for a release: every audit check and regression check against the v0.8.0 baseline.

    python scripts/audit.py --json out/audit_now.json
    python scripts/regression_check.py --full --label v0.11.0
    python scripts/audit_record.py --audit out/audit_now.json --regression results/regression/v0.11.0.json

Prints a markdown table for docs/AUDIT.md: check, v0.8.0 status, new status and the verdict PASS (same
result), NEW (check added after v0.8.0), CHANGED (status differs, needs a reason in CHANGELOG.md) or FAIL.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--audit", required=True)
    ap.add_argument("--regression", default=None)
    a = ap.parse_args(argv)
    base = {c["check"]: c for c in json.loads((ROOT / "results" / "baseline" / "v0.8.0" / "audit.json").read_text())}
    now = {c["check"]: c for c in json.loads(Path(a.audit).read_text())}
    rows = ["| Check | v0.8.0 | Now | Verdict | Measured now |", "|---|---|---|---|---|"]
    bad = 0
    for cid in sorted(set(base) | set(now), key=lambda k: int(k[1:])):
        b, n = base.get(cid), now.get(cid)
        if n is None:
            verdict, bad = "FAIL (missing)", bad + 1
        elif n["status"] == "FAIL":
            verdict, bad = "FAIL", bad + 1
        elif b is None:
            verdict = "NEW"
        elif b["status"] == n["status"]:
            verdict = "PASS"
        else:
            verdict = "CHANGED"
        detail = (n or {}).get("detail", "").replace("|", "/")
        rows.append(f"| {cid} | {b['status'] if b else '-'} | {n['status'] if n else '-'} | {verdict} | {detail[:160]} |")
    if a.regression:
        r = json.loads(Path(a.regression).read_text())
        rows += ["", "| Regression check | Result | Detail |", "|---|---|---|"]
        for c in r["checks"]:
            rows.append(f"| {c['check']} | {c['status']} | {c['detail'].replace('|', '/')[:200]} |")
            bad += c["status"] == "FAIL"
    print("\n".join(rows))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
