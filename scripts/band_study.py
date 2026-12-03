"""Sensing figures of merit per 5G NR band (FR1, FR3 / cmWave, FR2 / mmWave).

Same CPI length (64 ms) and one sensing occasion per slot in every band, so the
table isolates what the band itself changes: resolution, unambiguous speed,
plastic-shell visibility and the noise-limited range for a plastic mini quad.

    python scripts/band_study.py --out results/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from droneisac.config import NRConfig, Node, Link, ArrayCfg, C  # noqa: E402
from droneisac.targets import library, mean_rcs_breakdown, material_reflectivity  # noqa: E402
from droneisac.channel import _amp_scale  # noqa: E402

# band, centre frequency, max channel bandwidth, SCS, Tx power, array (H x V) of the sensing RU, note
BANDS = [
    ("n41 (2.5 GHz TDD)", 2.593e9, 100e6, 30e3, 46.0, (8, 4), "FR1, deployed"),
    ("n78 (3.5 GHz TDD)", 3.55e9, 100e6, 30e3, 46.0, (8, 4), "FR1, deployed, baseline of this repo"),
    ("n77 (3.3-4.2 GHz TDD)", 3.9e9, 100e6, 30e3, 46.0, (8, 4), "FR1, deployed"),
    ("FR3 cmWave (7.125-8.4 GHz)", 7.8e9, 200e6, 60e3, 43.0, (16, 8), "6G candidate, assumed 200 MHz"),
    ("FR3 cmWave (14.8-15.35 GHz)", 15.0e9, 400e6, 120e3, 40.0, (16, 8), "6G candidate, assumed 400 MHz"),
    ("n258 (26 GHz mmWave)", 25.9e9, 400e6, 120e3, 35.0, (16, 16), "FR2, deployed"),
    ("n257 (28 GHz mmWave)", 28.0e9, 400e6, 120e3, 35.0, (16, 16), "FR2, deployed"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lib = library()
    rows = []
    for name, fc, bw, scs, ptx, (nh, nv), note in BANDS:
        n_prb = int(bw / (12 * scs) * 0.98)
        slot = 1e-3 / (scs / 15e3)
        n_slow = int(round(0.064 / slot))
        cfg = NRConfig(fc=fc, scs=scs, n_prb=n_prb, comb=2, n_slow=n_slow, pri=slot)
        lam = C / fc
        node = Node("A", (0, 0, 25), 30, tx_power_dbm=ptx,
                    tx_gain_dbi=17.0 + 10 * np.log10(nh * nv / 32), array=ArrayCfg(nh, nv))
        link = Link(node, node)
        rcs = mean_rcs_breakdown(lib["mini_quad_plastic"], lam)["total_m2"]
        # noise-limited Pd 0.9 range (Swerling 1, Pfa 1e-6 -> 21.1 dB post-integration)
        need = 10 ** (21.1 / 10)
        eta = 0.444
        r_hit = None
        for R in np.arange(100, 6001, 25):
            p = np.array([R * np.cos(np.deg2rad(30)), R * np.sin(np.deg2rad(30)), 80.0])
            snr = _amp_scale(cfg, link, p) ** 2 * rcs / cfg.noise_per_re_w * cfg.n_sc * cfg.n_slow * nh * nv * eta
            if snr >= need:
                r_hit = float(R)
        rows.append({
            "band": name, "note": note, "fc_GHz": fc / 1e9, "bandwidth_MHz": bw / 1e6, "scs_kHz": scs / 1e3,
            "mono_range_resolution_m": round(C / (2 * bw), 2),
            "velocity_resolution_mps": round(lam / 2 / 0.064, 3),
            "max_radial_speed_mps": round(lam / 4 / slot, 1),
            "abs_shell_reflectivity_db": round(10 * np.log10(material_reflectivity("abs_plastic", 0.0015, lam)), 1),
            "plastic_mini_quad_rcs_dbsm": round(10 * np.log10(rcs), 1),
            "sensing_array": f"{nh}x{nv}",
            "noise_limited_range_pd90_km": None if r_hit is None else round(r_hit / 1000, 2),
        })
    (out / "band_study.json").write_text(json.dumps(rows, indent=1))
    hdr = ("| Band | Bandwidth | Range res. | Velocity res. | Max radial speed | ABS shell reflectivity "
           "| Plastic quad RCS | Sensing array | Noise-limited range (Pd 0.9) |")
    md = [hdr, "|" + "---|" * 9]
    for r in rows:
        md.append(f"| {r['band']} | {r['bandwidth_MHz']:.0f} MHz | {r['mono_range_resolution_m']} m | "
                  f"{r['velocity_resolution_mps']} m/s | {r['max_radial_speed_mps']} m/s | "
                  f"{r['abs_shell_reflectivity_db']} dB | {r['plastic_mini_quad_rcs_dbsm']} dBsm | {r['sensing_array']} | "
                  f"{r['noise_limited_range_pd90_km']} km |")
    (out / "band_study.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
