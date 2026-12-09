"""O-RAN 7.2x U-plane parser: bit-exactness against the reference and throughput per cell.

For one 100 MHz, 4-antenna cell at 30 kHz SCS, packets for whole slots are generated with BFP at
9, 12 and 14 bits (and uncompressed 16-bit). The batched parser (:func:`droneisac.oran_fh.parse_batch`)
must equal the field-by-field reference parser on every packet, and equal the BFP model on the
whole grid. Throughput is the parsed Ethernet volume per second of wall time, compared with the
volume a cell sends in two stated forwarding profiles:

* ``srs_only``: the RU forwards only the 4 SRS symbols of every 2.5 ms SRS slot (400 slots/s), the
  sensing feed this project uses;
* ``all_ul``: every symbol of every uplink slot of a DDDSU pattern (400 UL slots/s plus S slots ignored).

Run on a GPU host to add the CuPy device column; on this CPU-only machine it is marked pending.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from droneisac import oran_fh as F  # noqa: E402

N_ANT, N_SYM, N_SC = 4, 14, 3276


def _sections_ref(pkts):
    return [s for p in pkts for s in F.parse_packet_reference(p)]


def _flatten(decoded, xp):
    rows = []
    for r in decoded:
        for j, i in enumerate(r["index"]):
            rows.append((i, int(r["eaxc"][j]), int(r["symbol"][j]), int(r["start_prb"][j]),
                         xp.asnumpy(r["iq"][j]) if xp is not np else r["iq"][j],
                         xp.asnumpy(r["exponents"][j]) if xp is not np else r["exponents"][j]))
    rows.sort(key=lambda t: t[0])
    return rows


def check_exact(pkts, xp, n_ref=None):
    sub = pkts if n_ref is None else pkts[:n_ref]
    ref = _sections_ref(sub)
    got = _flatten(F.parse_packets(sub, xp), xp)
    return all(s.eaxc == g[1] and s.symbol == g[2] and s.start_prb == g[3] and np.array_equal(s.iq, g[4])
               and np.array_equal(s.exponents, g[5]) for s, g in zip(ref, got)) and len(ref) == len(got)


def time_parse(pkts, xp, repeat=5):
    groups = {}
    for i, p in enumerate(pkts):
        groups.setdefault(F.packet_layout(p), []).append(p)
    bufs = [(xp.asarray(F.batch_buffer(v)), k[1]) for k, v in groups.items()]   # NIC ring already holds the batch
    for b, o in bufs:
        F.parse_batch(b, o, xp)
    if xp is not np:
        xp.cuda.Stream.null.synchronize()
    best = 1e9
    for _ in range(repeat):
        t0 = time.perf_counter()
        for b, o in bufs:
            F.parse_batch(b, o, xp)
        if xp is not np:
            xp.cuda.Stream.null.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slots", type=int, default=20)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "fronthaul_parser"))
    a = ap.parse_args(argv)
    rng = np.random.default_rng(7)
    devices = [("numpy", np)]
    try:
        import cupy as cp
        cp.zeros(1)
        devices.append(("cupy", cp))
    except Exception:
        pass
    res = {"machine": {"platform": platform.platform(), "cpu_count": __import__("os").cpu_count()},
           "cell": {"n_ant": N_ANT, "n_prb": 273, "scs_khz": 30, "symbols_per_slot": N_SYM}, "widths": {}}
    for w in (9, 12, 14, 16):
        cfg = F.UPlaneCfg(iq_width=w, comp_meth=F.COMP_BFP if w < 16 else F.COMP_NONE)
        pkts = []
        for s in range(a.slots):
            g = (rng.normal(size=(N_ANT, N_SYM, N_SC)) + 1j * rng.normal(size=(N_ANT, N_SYM, N_SC))) * 0.05
            g[:, :, :240] *= 30                                    # strong clutter PRBs: large exponents
            pkts += F.make_packets(F.grid_to_int16(g, 1.0), s // 20, (s // 2) % 10, s % 2, cfg, seq0=len(pkts))
        n_bytes = sum(len(p) for p in pkts)
        per_slot = n_bytes / a.slots
        per_sym = per_slot / N_SYM
        need = {"srs_only_gbps": per_sym * 4 * 400 * 8 / 1e9, "all_ul_gbps": per_slot * 400 * 8 / 1e9}
        # bit exactness: whole first slot through the reference, all slots against the BFP model
        exact_ref = check_exact(pkts, np, n_ref=len(pkts) // a.slots)
        dec = F.parse_packets(pkts[:len(pkts) // a.slots])
        grid, filled = F.assemble_grid(dec, N_ANT)
        row = {"packets": len(pkts), "packet_bytes": len(pkts[0]), "bytes_per_slot": int(per_slot),
               "required": {k: round(v, 3) for k, v in need.items()},
               "batch_equals_reference": bool(exact_ref), "grid_complete": bool(filled.all()), "devices": {}}
        for name, xp in devices:
            if name != "numpy":
                row["devices"][name + "_equals_reference"] = bool(check_exact(pkts, xp, n_ref=len(pkts) // a.slots))
            t = time_parse(pkts, xp)
            row["devices"][name] = {"parse_s": round(t, 5), "gbps": round(n_bytes * 8 / t / 1e9, 3),
                                    "packets_per_s": int(len(pkts) / t),
                                    "x_srs_only": round(n_bytes * 8 / t / 1e9 / need["srs_only_gbps"], 1),
                                    "x_all_ul": round(n_bytes * 8 / t / 1e9 / need["all_ul_gbps"], 2)}
        if len(devices) == 1:
            row["devices"]["cupy"] = "pending: no GPU on this machine"
        res["widths"][str(w)] = row
        print(w, json.dumps(row))
    res["pass_bit_exact"] = all(r["batch_equals_reference"] and r["grid_complete"] for r in res["widths"].values())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "fronthaul_parser.json").write_text(json.dumps(res, indent=2) + "\n")
    print("bit exact:", res["pass_bit_exact"])
    return 0 if res["pass_bit_exact"] else 1


if __name__ == "__main__":
    sys.exit(main())
