"""Sample SAPIENT messages of the identity check (item 7.2) for the README: one report per kind of verdict and both alerts.

    python scripts/identity_samples.py        # runs the three-site scene for 9 s, writes results/identity/sample_messages.json
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    import sapient_test as T
    from google.protobuf.json_format import MessageToDict
    from droneisac import sapient as S
    with tempfile.TemporaryDirectory(prefix="identity_") as td:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_senf_demo.py"), "--duration", "9.0", "--train", "60", "--out", td],
                       check=True, capture_output=True)
        frames = [json.loads(x) for x in (Path(td) / "senf_wide_results_trusted.ndjson").read_text().splitlines()]
    node = S.SapientNode("5G ISAC downlink", T.FRAME, position_m=(300.0, 173.0, 25.0), range_m=1000.0, epoch=1.8e9,
                         clock=lambda: 1.8e9, entropy=np.random.default_rng(0).bytes)
    alerts, reports = [], {}
    for f in T.with_identity(frames):
        for m in node.from_result(f):
            if m.WhichOneof("content") != "detection_report":
                continue
            d = MessageToDict(m, preserving_proto_field_name=True)
            flag = next((o["value"] for o in d["detection_report"].get("object_info", []) if o["type"] == "identity"), None)
            if flag:
                reports[flag] = d                     # the last one of each kind
        alerts += [MessageToDict(m, preserving_proto_field_name=True) for m in node.alerts(f["alerts"], f["t"])]
    out = ROOT / "results" / "identity" / "sample_messages.json"
    out.write_text(json.dumps({"note": "Simulated tracks, synthetic identity feed; messages as JSON (on the wire they are Protobuf)",
                               "alerts": alerts, "reports": reports}, indent=1) + "\n")
    print(json.dumps({"alerts": alerts, "reports": reports}, indent=1))


if __name__ == "__main__":
    main()
