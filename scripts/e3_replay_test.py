"""End-to-end E3 test: NVIDIA's E3 agent replays a trace, our dApp receives it over E3AP.

Runs the real ``e3_agent.cpp`` through NVIDIA's ``e3agent-standalone`` harness (built natively, or
in its container) in replay mode, subscribes with :class:`droneisac.e3_client.E3Client`, copies
every SRS IQ row out of shared memory as its indication arrives, and then checks three gates:

1. no slot is dropped at the trace's own pace (400 slots/s for Scene B);
2. every IQ row and every UE parameter is identical to the trace (byte-exact);
3. :class:`SrsDappCore` gives the same maps and tracks from the received slots as from the
   offline replay emulator (:func:`replay_trace`).

The receive path only copies; inference runs after the pass, so gate 1 tests E3 transport, not
CPU inference speed (CPU inference is about 1.1 s per 4-UE CPI; real time needs the GPU).

Usage::

    python scripts/e3_replay_test.py --agent /path/to/e3agent_standalone --capture DIR [--out results/e3_replay]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from droneisac import e3trace as E  # noqa: E402
from droneisac.dapp_core import SrsDappCore, replay_trace, ue_params_row  # noqa: E402
from droneisac.e3_client import E3Client  # noqa: E402
from droneisac.metrics import score_tracks  # noqa: E402

AGENT_YAML = """mode: replay
log_level: WRN
agent: {{rep_port: {rep}, pub_port: {pub}, sub_port: {sub}}}
rows: {{fh: 120, pusch: 180, hest: 140, srs_iq: 40, srs: 70, srs_hest: 90}}
cpu: {{feeder_core: -1}}
synth: {{slot_tick_us: 500, tdd_pattern: "DDDSU", srs_periodicity_ms: 40, duration_slots: 0, n_cells: 1}}
replay: {{path: {trace}, loops: 1, wait_for_subscriber: true}}
"""


def _score(frames, world):
    tg = E.load_targets(world)
    est = [np.array([t["position_m"] for t in f["tracks"]]).reshape(-1, 3) for f in frames]
    return score_tracks(est, [np.concatenate([g(f["time_s"]) for _, g in tg]) for f in frames])


def _same_frames(a, b, tol_m=1e-6):
    if len(a) != len(b):
        return False
    for fa, fb in zip(a, b):
        if abs(fa["time_s"] - fb["time_s"]) > 1e-9 or len(fa["tracks"]) != len(fb["tracks"]):
            return False
        pa = np.array([t["position_m"] for t in fa["tracks"]]).reshape(-1, 3)
        pb = np.array([t["position_m"] for t in fb["tracks"]]).reshape(-1, 3)
        if pa.size and np.max(np.abs(pa - pb)) > tol_m:
            return False
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent", required=True, help="e3agent_standalone binary")
    ap.add_argument("--capture", required=True, help="directory with srs_iq.trace, network.json, ue_map.csv, world.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ports", default="5555,5556,5557")
    a = ap.parse_args(argv)
    cap = Path(a.capture)
    trace = cap / "srs_iq.trace"
    rep, pub, sub = (int(p) for p in a.ports.split(","))

    # reference: what the trace holds
    tr = E.E3Trace(trace, ue_map=None)
    ref = []
    for rec in tr:
        raw = bytes(rec._buf[rec.iq_offset:rec.iq_offset + rec.iq_len])
        rows = [ue_params_row(u, rec.slot["cell_id"], rec.slot["srs_cell_start_sym"]) for u in rec.ues]
        ref.append((rec.slot["timestamp_tai_ns"], hashlib.sha1(raw).hexdigest(), rows,
                    [round(float(u["toa_us"]), 6) for u in rec.ues]))
    tr.close()
    slot_period_ns = int(np.median(np.diff([r[0] for r in ref])))

    # live: agent replays, client receives
    with tempfile.TemporaryDirectory() as td:
        cfg = Path(td) / "agent.yaml"
        cfg.write_text(AGENT_YAML.format(rep=rep, pub=pub, sub=sub, trace=trace.resolve()))
        log = open(Path(td) / "agent.log", "w")
        proc = subprocess.Popen([a.agent, "--config", str(cfg)], stdout=log, stderr=subprocess.STDOUT)
        try:
            time.sleep(1.0)
            cli = E3Client(rep_port=rep, pub_port=pub, sub_port=sub)
            dapp_id = cli.setup()
            sub_id = cli.subscribe()
            t0 = time.perf_counter()
            got = list(cli.srs_slots(idle_timeout_s=3.0, max_slots=len(ref)))
            wall_s = time.perf_counter() - t0
            lat_us = cli.copy_us
            cli.release()
        finally:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()
            agent_log = (Path(td) / "agent.log").read_text()[-4000:]

    # gate 1 and 2: completeness and bit-exactness
    by_tai = {r[0]: r for r in ref}
    n_exact_iq = n_exact_ue = 0
    for s in got:
        r = by_tai.get(s.tai_ns)
        if r is None:
            continue
        n_exact_iq += hashlib.sha1(s.iq.tobytes()).hexdigest() == r[1]
        n_exact_ue += s.ue_rows().tolist() == r[2] and [round(float(x), 6) for x in s.toa_us()] == r[3]
    tai = np.array([s.tai_ns for s in got], np.int64)
    gaps = int(np.sum(np.diff(tai) > 1.5 * slot_period_ns)) if tai.size > 1 else 0
    missing = len(set(by_tai) - set(tai.tolist()))

    # gate 3: same tracks as offline
    off_maps, off_frames, _ = replay_trace(SrsDappCore(cap / "network.json", ue_map=cap / "ue_map.csv", device="cpu"), trace)
    core = SrsDappCore(cap / "network.json", ue_map=cap / "ue_map.csv", device="cpu")
    live_maps, live_frames = [], []
    for s in got:
        core.ingest(s.iq, int(s.cell["n_rx_ant_srs"]), s.tai_ns, s.ue_rows(), s.toa_us())
        live_maps += core.take_results(64)
        f = core.take_frames()
        if f is not None:
            live_frames += json.loads(bytes(f))["track_frames"]
    core.close()
    live_maps += core.take_results(10 ** 6)
    f = core.take_frames()
    if f is not None:
        live_frames += json.loads(bytes(f))["track_frames"]
    maps_equal = len(off_maps) == len(live_maps) and all(
        np.array_equal(p0, np.asarray(p1)) for (_, p0), (_, p1) in zip(off_maps, live_maps))
    tracks_equal = _same_frames(off_frames, live_frames)

    res = {
        "agent": "NVIDIA e3agent-standalone (unmodified e3_agent.cpp), replay mode, native build",
        "trace_slots": len(ref), "received_slots": len(got), "missing_slots": missing, "tai_gaps": gaps,
        "slot_rate_hz": round(1e9 / slot_period_ns, 1), "wall_s": round(wall_s, 3),
        "received_rate_hz": round(len(got) / wall_s, 1) if wall_s else None,
        "iq_bit_exact": n_exact_iq, "ue_params_exact": n_exact_ue,
        "shm_row_copy_us_p50": round(float(np.percentile(lat_us, 50)), 1) if lat_us else None,
        "shm_row_copy_us_p99": round(float(np.percentile(lat_us, 99)), 1) if lat_us else None,
        "dapp_id": dapp_id, "subscription_id": sub_id,
        "maps_offline": len(off_maps), "maps_live": len(live_maps), "maps_identical": bool(maps_equal),
        "frames_offline": len(off_frames), "frames_live": len(live_frames), "tracks_identical": bool(tracks_equal),
    }
    if (cap / "world.json").exists():
        res["score_live"] = {k: round(float(v), 3) for k, v in _score(live_frames, cap / "world.json").items()
                             if isinstance(v, (int, float))}
    res["gates"] = {
        "no_dropped_slots": missing == 0 and gaps == 0,
        "bit_exact": n_exact_iq == len(ref) and n_exact_ue == len(ref),
        "same_tracks_as_offline": bool(maps_equal and tracks_equal),
    }
    res["pass"] = all(res["gates"].values())
    print(json.dumps(res, indent=2))
    if not res["pass"]:
        print("--- agent log tail ---\n" + agent_log, file=sys.stderr)
    if a.out:
        o = Path(a.out)
        o.mkdir(parents=True, exist_ok=True)
        (o / "e3_replay_test.json").write_text(json.dumps(res, indent=2) + "\n")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
