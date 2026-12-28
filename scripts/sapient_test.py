"""Test gate of roadmap item 7.1: track output in SAPIENT (BSI Flex 335 v2.0), live through Dstl's own middleware.

Our tracks go out over TCP to an unmodified Apex middleware (github.com/dstl/Apex-SAPIENT-Middleware) with **all nine** of
its message checks switched on. A small fusion node is connected on its other side; it decodes what arrives, compares it
with the tracks that went in, and sends tasks back. Three sources: the uplink dApp with a drone at measured height, the
uplink dApp on ground targets with a height prior, and the sensing function on the eight-target downlink scene.

    git clone https://github.com/dstl/Apex-SAPIENT-Middleware apex
    python3.11 -m venv apexenv && apexenv/bin/pip install ./apex          # Apex needs Python 3.9 to 3.11
    python scripts/sapient_test.py --apex-python apexenv/bin/python

The official *test harness* (github.com/dstl/BSI-Flex-335-v2-Test-Harness) is a Windows program. To run against it, start
it there and point this script at its edge node port: ``--connect <host>:<port>``; its window lists each message's verdict.
"""
from __future__ import annotations

import argparse
import json
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from droneisac import sapient as S  # noqa: E402

FRAME = S.GeoFrame(25.0, 55.0, 5.0)
CHECKS = ["mandatory_fields_present", "mandatory_oneof_present", "mandatory_repeated_present", "no_unknown_fields",
          "no_unknown_enum_values", "id_format_valid", "message_timestamp_reasonable", "detection_timestamp_reasonable",
          "supported_icd_version"]


# --------------------------------------------------------------------------------------------- sources
def sources(tmp: Path, duration: float, senf_duration: float = 9.0) -> dict:
    """``{name: (node, [frames], method of the node that turns a frame into messages)}``"""
    from droneisac.classify_tracks import TrackClassifier
    from droneisac.dapp_core import SrsDappCore, replay_trace
    from droneisac.micro_motion import MicroMotion
    from droneisac.srs_multistatic import MultiUeConfig, SimTarget, SyntheticCapture
    from droneisac.srs_sensing import SrsDetectionConfig
    person = SimTarget("pedestrian", ((-12.0, 38.5, 1.0), (14.0, 38.5, 1.0)), 1.3, -6.0,
                       micro=MicroMotion("human", speed_mps=1.3, phase=0.4), label="pedestrian")
    drone = SimTarget("drone", ((-10.0, 50.0, 8.0), (8.0, 34.0, 8.0)), 3.5, -11.0,
                      micro=MicroMotion("multirotor", speed_mps=3.5, rotor_rps=110.0, phase=1.3), label="drone")
    model = ROOT / "results" / "target_classes" / "track_classifier.pickle"
    out = {}
    for name, targets, mode in (("uplink drone", [person, drone], "elevation"), ("uplink ground", None, "prior")):
        d = tmp / name.replace(" ", "_")
        SyntheticCapture(**({"targets": targets} if targets else {}), duration_s=duration, seed=23).write(d)
        cfg = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=128), height_mode=mode)
        core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu", cfg=cfg,
                           classifier=TrackClassifier.load(model) if mode == "elevation" and model.exists() else None)
        frames = replay_trace(core, d / "srs_iq.trace")[1]
        node = S.SapientNode(f"5G ISAC {name}", FRAME, position_m=(19.5, 42.0, 3.0), range_m=100.0, azimuth_deg=270.0,
                             azimuth_width_deg=150.0, height_measured=mode == "elevation", status_interval_s=1.0)
        out[name] = (node, frames, "from_dapp")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_senf_demo.py"), "--duration", str(senf_duration), "--train", "60",
                        "--out", str(tmp / "senf")], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-800:])
    frames = [json.loads(x) for x in (tmp / "senf" / "senf_wide_results_trusted.ndjson").read_text().splitlines()]
    node = S.SapientNode("5G ISAC downlink", FRAME, position_m=(300.0, 173.0, 25.0), range_m=1000.0, status_interval_s=1.0)
    out["downlink sites"] = (node, with_identity(frames), "from_result")
    return out


def with_identity(frames: list) -> list:
    """The same frames with the verdicts and alerts of the identity check (item 7.2) on a synthetic feed."""
    from identity_study import EPOCH, demo_feeds, deliver
    from droneisac import identity as I
    from droneisac.scenario import demo_targets
    chk, rcv, out = I.IdentityChecker(FRAME, I.in_circle((300, 200), 250.0)), I.RemoteIdReceiver(EPOCH), []
    feeds, queue = demo_feeds(np.random.default_rng(72), demo_targets()), []
    for f in frames:
        for fd in feeds:
            queue += fd.due(f["t"])
        deliver(chk, rcv, [q for q in queue if q[0] <= f["t"]])
        queue = [q for q in queue if q[0] > f["t"]]
        out.append({**f, "objects": I.annotate(f["objects"], chk.update(f["objects"], f["t"])), "alerts": chk.alerts()})
    return out


# --------------------------------------------------------------------------------------------- Apex and the fusion node
def free_ports(n: int) -> list:
    socks = [socket.socket() for _ in range(n)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


class Apex:
    def __init__(self, python: str, cwd: Path):
        self.child, self.peer, api = free_ports(3)
        self.cwd, icd = cwd, S.ICD_VERSION
        cwd.mkdir(parents=True)
        cfg = {"logLevel": "INFO", "elasticConfig": {"enabled": False}, "apiConfig": {"host": "127.0.0.1", "port": api},
               "connections": [{"type": "Child", "port": self.child, "format": "PROTO", "icd_version": icd},
                               {"type": "Peer", "port": self.peer, "format": "PROTO", "icd_version": icd}],
               "enableTimeSyncAdjustment": False, "messageMaxSizeKb": 1024, "enableMessageConversion": False,
               "detectionConfidenceFiltering": {"enable": False, "threshold": 0.5, "storeInDatabase": True},
               "middlewareId": S.node_uuid("test middleware"), "autoAssignSensorIDInRegistration": {"enable": False},
               "allowPeerRegistration": True, "sendRegistrationAck": True, "rollover": {"enable": False, "unit": "days", "value": 1},
               "validationOptions": {"validationTypes": CHECKS, "strictIdFormat": True, "messageTimestampRange": [-0.9, 0.1],
                                     "detectionMinimumGap": 0.08, "supportedIcdVersions": [icd]}}
        (cwd / "apex_config.json").write_text(json.dumps(cfg))
        self.log = open(cwd / "apex.log", "w")
        self.p = subprocess.Popen([python, "-m", "sapient_apex_server.apex", "apex_config.json"], cwd=cwd, stdout=self.log,
                                  stderr=subprocess.STDOUT)
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", self.peer), 0.2).close()
                return
            except OSError:
                if self.p.poll() is not None:
                    break
                time.sleep(0.2)
        self.stop()
        raise RuntimeError("Apex did not start:\n" + (cwd / "apex.log").read_text()[-1500:])

    def stop(self):
        self.p.send_signal(2)
        try:
            self.p.wait(15)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.log.close()

    def verdicts(self) -> list:
        """``(type, error severity, error text)`` of every message that Apex stored."""
        rows = []
        for f in sorted((self.cwd / "data").glob("*.sqlite")):
            with sqlite3.connect(f) as db:
                rows += db.execute("select parsed_type, error_severity, error_description, parsed_node_id from Message order by id").fetchall()
        return rows


class FusionNode(threading.Thread):
    """The other side: decodes what the middleware forwards and can send a task."""

    def __init__(self, port: int):
        super().__init__(daemon=True)
        self.sock = socket.create_connection(("127.0.0.1", port), 5)
        self.sock.settimeout(0.1)
        self.node_id, self.messages, self.stop = S.node_uuid("test fusion node"), [], False
        self.start()

    def run(self):
        buf = b""
        while not self.stop:
            try:
                data = self.sock.recv(65536)
            except (socket.timeout, TimeoutError):
                continue
            except OSError:
                return
            if not data:
                return
            got, buf = S.unpack(buf + data)
            self.messages += got

    def task(self, node_id: str, request: str) -> str:
        tid = S.ulid(time.time())
        m = S.message({"node_id": self.node_id, "destination_id": node_id,
                       "task": {"task_id": tid, "control": "CONTROL_START", "command": {"request": request}}})
        m.timestamp.GetCurrentTime()
        self.sock.sendall(S.pack(m))
        return tid

    def of(self, kind: str, node_id: str) -> list:
        return [m for m in self.messages if m.WhichOneof("content") == kind and m.node_id == node_id]


# --------------------------------------------------------------------------------------------- comparison
def compare(node, frames: list, got: list) -> dict:
    """What the fusion node decoded, against the tracks that went in."""
    sent = [(f.get("time_s", f.get("t")), tr) for f in frames for tr in f.get("tracks", f.get("objects"))]
    live = [m for m in got if m.detection_report.state != "lost"]
    named = [tr.get("identity", {}) for _, tr in sent]
    out = {"tracks_sent": len(sent), "reports_received": len(live), "lost_reports": len(got) - len(live)}
    if len(live) != len(sent):
        return out
    dp, dv, dt, cls, ids = [], [], [], 0, {}
    for (t, tr), m in zip(sent, live):
        r = m.detection_report
        z = r.location.z if r.location.HasField("z") else node.frame.to_geodetic(tr["position_m"])[2]
        dp.append(np.linalg.norm(node.frame.to_local(r.location.y, r.location.x, z) - tr["position_m"]))
        v = [r.enu_velocity.east_rate, r.enu_velocity.north_rate, r.enu_velocity.up_rate if r.enu_velocity.HasField("up_rate") else tr["velocity_mps"][2]]
        dv.append(np.max(np.abs(np.array(v) - tr["velocity_mps"])))
        dt.append(abs(m.timestamp.ToNanoseconds() / 1e9 - node.epoch - t))
        want = S.TAXONOMY.get(tr.get("class", "unknown"))
        have = (r.classification[0].type, r.classification[0].sub_class[0].type if r.classification[0].sub_class else None) if r.classification else None
        cls += want == have
        ids.setdefault(tr.get("object_id", tr.get("id")), set()).add(r.object_id)
    out.update(max_position_error_m=float(max(dp)), max_velocity_error_mps=float(max(dv)), max_time_error_s=float(max(dt)),
               classes_equal=cls, object_ids_stable=all(len(v) == 1 for v in ids.values())
               and len(set().union(*ids.values())) == len(ids), identities_sent=sum("uas_id" in x for x in named),
               identities_equal=all(m.detection_report.id == x.get("uas_id", "") and (
                   not x or x["flag"] in [i.value for i in m.detection_report.object_info]) for x, m in zip(named, live)), height_sent=node.height_measured)
    return out


def unmapped(frames_by_kind: dict) -> list:
    """Fields that occur in our outputs and are missing from ``FIELD_MAP``."""
    known, bad = {(a, b) for a, b, *_ in S.FIELD_MAP}, set()

    def seen(kind, obj, prefix=""):
        for k, v in obj.items():
            name = prefix + k
            if isinstance(v, dict) and any(b.startswith(name + ".") for a, b in known if a == kind):
                seen(kind, v, name + ".")
            elif isinstance(v, list) and v and isinstance(v[0], dict):
                for x in v:
                    seen(kind, x, name + ".")
            elif (kind, name) not in known and not any(b.startswith(name + ".") for a, b in known if a == kind):
                bad.add(f"{kind}: {name}")
    for kind, frames in frames_by_kind.items():
        for f in frames:
            seen(kind, f)
    return sorted(bad)


def play(node, frames, method, host, port, on_frame=None) -> S.SapientClient:
    """Sends the frames at their own pace, as a live system would."""
    with S.SapientClient(node, host, port) as c:
        t0 = frames[0].get("time_s", frames[0].get("t"))
        node.epoch = time.time() - t0
        for k, f in enumerate(frames):
            time.sleep(max(node.epoch + f.get("time_s", f.get("t")) - time.time(), 0))
            c.send(getattr(node, method)(f))
            if "alerts" in f:
                c.send(node.alerts(f["alerts"], f["t"]))
            if on_frame:
                on_frame(k)
        end = f.get("time_s", f.get("t")) + 0.1               # the scene ends: every track is lost, every alert is cleared
        c.send(node.detections([], end) + node.alerts([], end))
        time.sleep(0.3)
    return c


def run_apex(src: dict, python: str, tmp: Path) -> dict:
    apex = Apex(python, tmp / "apex")
    res, checks = {}, []
    try:
        fusion = FusionNode(apex.peer)
        for name, (node, frames, method) in src.items():
            tasks = {}

            def on_frame(k):
                if k == 1:
                    tasks["Status"] = fusion.task(node.node_id, "Status")
                if k == 2:
                    tasks["Self destruct"] = fusion.task(node.node_id, "Self destruct")
                if k == 4:
                    tasks["Registration"] = fusion.task(node.node_id, "Registration")
            c = play(node, frames, method, "127.0.0.1", apex.child, on_frame)
            time.sleep(0.5)
            acks = {m.task_ack.task_id: m.task_ack.task_status for m in fusion.of("task_ack", node.node_id)}
            got = fusion.of("detection_report", node.node_id)
            checks += [e for m in fusion.messages if m.node_id == node.node_id for e in S.check(m)]
            res[name] = {**compare(node, frames, got), "messages_sent": c.n_sent, "errors_returned": c.errors,
                         "alerts": sorted(f"{m.alert.description}: {'active' if m.alert.status == 1 else 'cleared'}" for m in fusion.of("alert", node.node_id)),
                         "registrations": len(fusion.of("registration", node.node_id)),
                         "status_reports": len(fusion.of("status_report", node.node_id)),
                         "goodbye": any(m.status_report.system == 5 for m in fusion.of("status_report", node.node_id)),
                         "task_accepted": acks.get(tasks["Status"]) == 1 == acks.get(tasks["Registration"]), "wrong_task_rejected": acks.get(tasks["Self destruct"]) == 2}
        # negative control: the same path must refuse a bad message, or a pass means nothing
        node = S.SapientNode("control", FRAME)
        with S.SapientClient(node, "127.0.0.1", apex.child) as c:
            tr = {"id": 1, "position_m": [1, 2, 3], "velocity_mps": [1, 1, 1]}
            m = node.detections([tr], 0.0)[0]
            m.detection_report.object_id = "not-a-ulid"
            m.detection_report.location.ClearField("datum")
            c.send([m])
            time.sleep(0.5)
            control = list(c.errors)
        time.sleep(0.5)
        fusion.stop = True
        fusion.sock.close()
    finally:
        apex.stop()
    rows = apex.verdicts()
    bad = [r for r in rows if r[1]]
    names = {}
    for kind in (r[0] or "refused before parsing" for r in rows):
        names[kind] = names.get(kind, 0) + 1
    return {"sources": res, "apex_messages": names, "apex_errors": [f"{r[0]}: {r[1]}: {r[2]}" for r in bad],
            "control_refused": bool(control), "control_errors": control, "own_check_problems": sorted(set(checks))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apex-python", help="Python that has Apex installed")
    ap.add_argument("--connect", help="host:port of a running middleware or test harness instead of Apex")
    ap.add_argument("--duration", type=float, default=4.8)
    ap.add_argument("--out", default=str(ROOT / "results" / "sapient"))
    a = ap.parse_args(argv)
    if bool(a.apex_python) == bool(a.connect):
        ap.error("give either --apex-python or --connect")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sapient_") as td:
        src = sources(Path(td), a.duration)
        if a.connect:
            host, port = a.connect.rsplit(":", 1)
            for name, (node, frames, method) in src.items():
                c = play(node, frames, method, host, int(port))
                print(f"{name}: {c.n_sent} messages sent, errors returned: {c.errors or 'none'}")
            return None
        r = run_apex(src, a.apex_python, Path(td))
    miss = unmapped({"dapp": [f for n in ("uplink drone", "uplink ground") for f in src[n][1]], "senf": [
        {**{k: v for k, v in f.items() if k != "alerts"}, "objects": [{k: v for k, v in o.items() if k != "identity"} for o in f["objects"]]}
        for f in src["downlink sites"][1]], "identity": [{"identity": o["identity"]} for f in src["downlink sites"][1] for o in f["objects"]]})
    s = r["sources"].values()
    want = {f"{S.ALERT_TEXT['position_unsupported']} (remote_id, id {u}): {x}" for u in ("LIAR", "GHOST") for x in ("active", "cleared")}
    r["alerts_arrived"] = want <= set(r["sources"]["downlink sites"]["alerts"])
    own = [e for e in r["apex_errors"] if "not-a-ulid" not in e]
    r.update(standard=S.ICD_VERSION, apex_checks=CHECKS, unmapped_fields=miss,
             fields_mapped=sum(1 for f in S.FIELD_MAP if f[2]), fields_not_sent=sum(1 for f in S.FIELD_MAP if not f[2]),
             test_harness="not run: Windows program (see the docstring)")
    r["pass"] = bool(r["alerts_arrived"] and not own and not miss and r["control_refused"] and not r["own_check_problems"] and all(
        x["reports_received"] == x["tracks_sent"] and not x["errors_returned"] and x["max_position_error_m"] < 0.05
        and x["max_velocity_error_mps"] < 0.01 and x["classes_equal"] == x["tracks_sent"] and x["object_ids_stable"] and x["identities_equal"]
        and x["goodbye"] and x["task_accepted"] and x["wrong_task_rejected"] for x in s))
    (out / "sapient_test.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    node, frames, method = src["uplink drone"]
    node = S.SapientNode(node.name, FRAME, position_m=node.position_m, epoch=1.8e9, clock=lambda: 1.8e9,
                         entropy=np.random.default_rng(0).bytes)
    last = next(f for f in reversed(frames) if any(t.get("class") == "drone" for t in f["tracks"])) if any(
        t.get("class") == "drone" for f in frames for t in f["tracks"]) else frames[-1]
    msgs = [m for m in getattr(node, method)(last)]
    (out / "sample_messages.json").write_text(json.dumps(
        {"note": "example ids and time are fixed", "registration": S.to_dict(node.registration()), "status": S.to_dict(node.status()),
         "detections": [S.to_dict(m) for m in msgs]}, indent=1) + "\n")
    print("GATE", "PASS" if r["pass"] else "FAIL")
    return r


if __name__ == "__main__":
    sys.exit(0 if (lambda r: r is None or r["pass"])(main()) else 1)
