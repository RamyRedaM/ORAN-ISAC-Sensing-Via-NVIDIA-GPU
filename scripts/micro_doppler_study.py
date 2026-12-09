"""Feasibility of rotor micro-Doppler from raw per-symbol samples in uplink slots (Tier 3 feature 11b).

Synthetic per-symbol samples at a target's range bin (after beamforming), with the micro-motion models of
``droneisac.micro_motion``: quad rotors at 60, 100 and 140 revolutions per second, and pedestrians, cars,
robots and birds as negatives. Two TDD layouts: DDDSU (one 0.5 ms uplink slot per 2.5 ms) and a layout with
three consecutive uplink slots per 2.5 ms (a 1.5 ms window). Reported per layout and per-sample SNR: rotor
flag rate on drones, false flag rate on the others, and the rotor-rate error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from droneisac.micro_doppler_raw import analyse, sample_times, slot_samples  # noqa: E402
from droneisac.micro_motion import MicroMotion  # noqa: E402

LAM = 3e8 / 3.625e9
TX, RX = (-11.0, 49.0, 1.4), (19.5, 42.0, 1.2)
CASES = [("multirotor", 60, 2.0), ("multirotor", 100, 3.0), ("multirotor", 140, 5.0),
         ("human", 0, 1.4), ("car", 0, 6.0), ("robot", 0, 1.0), ("bird", 0, 6.0)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snr", default="30,40,50")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--periods", type=int, default=40)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "micro_doppler"))
    a = ap.parse_args(argv)
    res = {"periods": a.periods, "window_s": a.periods * 2.5e-3, "layouts": {}}
    for layout, ul in (("DDDSU, 1 uplink slot", 1), ("3 consecutive uplink slots", 3)):
        times = sample_times(a.periods, ul_slots=ul)
        rows = {}
        for snr in [float(x) for x in a.snr.split(",")]:
            drone_flags, other_flags, rate_err, rows_case = [], [], [], {}
            for model, rps, spd in CASES:
                for seed in range(a.seeds):
                    rng = np.random.default_rng(seed)
                    mm = MicroMotion(model, speed_mps=max(spd, 0.5), rotor_rps=rps or 100.0, phase=float(rng.uniform(0, 6)))
                    z = 8.0 if model in ("multirotor", "bird") else 1.0
                    ang = rng.uniform(0, 2 * np.pi)

                    def body(t, spd=spd, z=z, ang=ang):
                        return np.array([spd * t * np.cos(ang), 40.0 + spd * t * np.sin(ang), z])
                    x = slot_samples(body, mm, TX, RX, times, LAM, snr_db=snr, seed=seed + 10)
                    r = analyse(x, times, LAM)
                    key = f"{model}_{rps}" if rps else model
                    rows_case.setdefault(key, []).append({"flag": r.rotor_flag, "rate": r.rotor_rate_hz, "off_db": round(r.off_body_snr_db, 1)})
                    if model == "multirotor":
                        drone_flags.append(r.rotor_flag)
                        if r.rotor_flag:
                            rate_err.append(abs(r.rotor_rate_hz - rps) / rps)
                    else:
                        other_flags.append(r.rotor_flag)
            rows[str(int(snr))] = {"drone_flag_rate": round(float(np.mean(drone_flags)), 3),
                                   "false_flag_rate": round(float(np.mean(other_flags)), 3),
                                   "rate_within_10pct": round(float(np.mean(np.array(rate_err) <= 0.10)), 3) if rate_err else 0.0,
                                   "median_rate_error_pct": round(100 * float(np.median(rate_err)), 1) if rate_err else None,
                                   "cases": rows_case}
            print(layout, snr, {k: v for k, v in rows[str(int(snr))].items() if k != "cases"}, flush=True)
        res["layouts"][layout] = rows
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "micro_doppler_study.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
