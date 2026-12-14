"""PUSCH channel estimates through NVIDIA's E3 agent: bit exactness and the same detections (Tier 5 item 5.3).

A synthetic Scene B PUSCH capture is written in NVIDIA's E3 replay trace format (PUSCH records with a ``hest``
blob), replayed by NVIDIA's unmodified E3 agent (standalone harness) into its H-estimate shared-memory ring, and
read back by this repository's E3 client from the ``h_estimates`` reference of each indication. Gates:

1. no slot dropped (every PUSCH record arrives, no gap in TAI time);
2. bit exact: every UE's H-estimate slice and allocation fields equal the trace;
3. the same detections as reading the trace offline (every UE link, every CPI).

    python scripts/pusch_e3_test.py --agent build/e3agent_standalone [--duration 1.2] [--mode fdma]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from droneisac.e3_client import PUSCH_STREAMS, E3Client  # noqa: E402
from droneisac.pusch_sensing import (SYMBOL_S, PuschCapture, PuschDetectionConfig, PuschTrace,  # noqa: E402
                                     collect_hest, detect_pusch)
from droneisac.srs_sensing import C, SrsDetectionConfig  # noqa: E402

AGENT_YAML = """mode: replay
log_level: WRN
agent: {{rep_port: {rep}, pub_port: {pub}, sub_port: {sub}}}
rows: {{fh: 120, pusch: 180, hest: 140, srs_iq: 40, srs: 70, srs_hest: 90}}
cpu: {{feeder_core: -1}}
synth: {{slot_tick_us: 500, tdd_pattern: "DDDSU", srs_periodicity_ms: 40, duration_slots: 0, n_cells: 1}}
replay: {{path: {trace}, loops: 1, wait_for_subscriber: true}}
"""
FIELDS = ("rnti", "rb_start", "rb_size", "n_subcarriers", "n_dmrs_estimates", "dmrs_symb_pos", "h_offset", "h_size")


def detections(slots, network: dict, cap: PuschCapture) -> list:
    """Every UE link's detections from ``(tai_ns, ues, hest_row, n_ant)`` slots."""
    out = []
    lam = C / cap.carrier_hz
    for k in range(4):
        Hd, t_ns, meta = collect_hest(slots, 0x4601 + k)
        t = (t_ns - t_ns[0]) * 1e-9
        rate = cap.slot_rate_hz / max(int(round(np.median(np.diff(t)) * cap.slot_rate_hz)), 1)
        dc = SrsDetectionConfig(cpi_slots=int(round(0.32 * rate)), hop_slots=int(round(0.16 * rate)))
        sy = meta["dmrs_symbols"]
        d, _, _ = detect_pusch(Hd, t, dmrs_dt_s=(sy[-1] - sy[0]) * SYMBOL_S, tone_spacing_hz=meta["tone_spacing_hz"],
                               slot_rate_hz=rate, wavelength_m=lam, cfg=PuschDetectionConfig(detection=dc))
        out.append([(round(x.t_s, 9), round(x.excess_path_m, 6), round(x.rate_mps, 6), round(x.snr_db, 6),
                     round(x.az_deg, 6) if np.isfinite(x.az_deg) else None) for x in d])
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent", required=True)
    ap.add_argument("--duration", type=float, default=1.2)
    ap.add_argument("--mode", default="fdma", choices=("fdma", "tdma", "full"))
    ap.add_argument("--ports", default="5565,5566,5567")
    ap.add_argument("--out", default=str(ROOT / "results" / "pusch"))
    a = ap.parse_args(argv)
    rep, pub, sub = (int(p) for p in a.ports.split(","))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        cap = PuschCapture(duration_s=a.duration, mode=a.mode)
        w = cap.write(Path(td) / "cap")
        tr = PuschTrace(w["trace"])
        ref = [(r.tai_ns, r.ues, r.hest, int(r.header["n_bs_ants"])) for r in tr]
        period = int(np.median(np.diff([r[0] for r in ref])))
        cfg = Path(td) / "agent.yaml"
        cfg.write_text(AGENT_YAML.format(rep=rep, pub=pub, sub=sub, trace=Path(w["trace"]).resolve()))
        log = open(Path(td) / "agent.log", "w")
        proc = subprocess.Popen([a.agent, "--config", str(cfg)], stdout=log, stderr=subprocess.STDOUT)
        try:
            time.sleep(1.0)
            cli = E3Client(rep_port=rep, pub_port=pub, sub_port=sub, name="droneisac-pusch")
            cli.setup()
            cli.subscribe(names=PUSCH_STREAMS)
            t0 = time.perf_counter()
            got = list(cli.pusch_slots(idle_timeout_s=3.0, max_slots=len(ref)))
            wall = time.perf_counter() - t0
            copy_us = list(cli.copy_us)
            cli.release()
        finally:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()
        by_tai = {r[0]: r for r in ref}
        n_exact = n_meta = 0
        for g in got:
            r = by_tai.get(g.tai_ns)
            if r is None:
                continue
            _, ues, row, _ = r
            n = max(int(u["h_offset"]) + int(u["h_size"]) for u in ues)
            n_exact += g.hest.tobytes() == row[:n].tobytes()
            n_meta += [[int(u[f]) for f in FIELDS] for u in g.ues] == [[int(u[f]) for f in FIELDS] for u in ues]
        tai = np.array([g.tai_ns for g in got], np.int64)
        gaps = int(np.sum(np.diff(tai) > 1.5 * period)) if tai.size > 1 else 0
        missing = len(set(by_tai) - set(tai.tolist()))
        net = json.loads(Path(w["network"]).read_text())
        d_off = detections(ref, net, cap)
        d_live = detections([(g.tai_ns, g.ues, g.hest, int(g.cell.get("n_bs_ants", 4))) for g in got], net, cap)
    rep_ = {
        "mode": a.mode, "duration_s": a.duration, "records": len(ref), "received": len(got), "missing": missing,
        "tai_gaps": gaps, "hest_bit_exact": n_exact, "metadata_exact": n_meta,
        "row_bytes_mean": float(np.mean([8 * g.hest.size for g in got])) if got else 0.0,
        "copy_us_p50": float(np.percentile(copy_us, 50)) if copy_us else None,
        "copy_us_p99": float(np.percentile(copy_us, 99)) if copy_us else None,
        "slots_per_s_received": len(got) / wall if wall > 0 else None,
        "detections_offline": sum(len(x) for x in d_off), "detections_live": sum(len(x) for x in d_live),
        "same_detections": d_off == d_live,
    }
    rep_["gates"] = {"no_dropped_slots": missing == 0 and gaps == 0 and len(got) == len(ref),
                     "bit_exact": n_exact == len(ref) and n_meta == len(ref),
                     "same_detections_as_offline": rep_["same_detections"] and rep_["detections_offline"] > 0}
    rep_["pass"] = all(rep_["gates"].values())
    (out / f"pusch_e3_test_{a.mode}.json").write_text(json.dumps(rep_, indent=1))
    print(json.dumps(rep_, indent=1))
    return rep_


if __name__ == "__main__":
    sys.exit(0 if main()["pass"] else 1)
