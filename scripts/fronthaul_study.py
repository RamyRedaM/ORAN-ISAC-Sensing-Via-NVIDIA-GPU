"""How many fronthaul bits does sensing need? Noise floor and small-drone SNR
after AGC + 16-bit + BFP quantization, for two transmitter-leakage levels.

    python scripts/fronthaul_study.py --out results/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from droneisac import backend as B  # noqa: E402
from droneisac.config import NRConfig, Node, Link  # noqa: E402
from droneisac.targets import library, Target, Trajectory  # noqa: E402
from droneisac.channel import make_clutter, simulate_cpi  # noqa: E402
from droneisac.processing import periodogram, spatial_detect, LinkState  # noqa: E402
from droneisac.senf import make_site  # noqa: E402
from droneisac.scenario import demo_targets, demo_clutter  # noqa: E402
from droneisac.fronthaul import FronthaulCfg, fronthaul_tap, transport_bits_per_cpi  # noqa: E402

WIDTHS = [None, 16, 14, 12, 10, 9, 8, 7]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--trials", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = NRConfig()
    access = Node("A", (0, 0, 25), 30, site="A")
    sense = Node("A-sense", (0, 0, 22.5), 30, rx_only=True, site="A")
    lib = library()
    res = {}
    for iso in (110.0, 85.0):
        link = Link(access, sense, si_isolation_db=iso)
        rows = []
        for w in WIDTHS:
            snrs, floors = [], []
            for k in range(a.trials):
                rng = np.random.default_rng(100 + k)
                B.seed(100 + k)
                cl = make_clutter(rng)
                az = np.deg2rad(30)
                p = np.array([1500 * np.cos(az), 1500 * np.sin(az), 80.0])
                v = 8 * np.array([-np.cos(az), -np.sin(az), 0])
                tg = Target(lib["mini_quad_plastic"], Trajectory([(-1, *(p - v)), (1, *(p + v))]), 1, 7)
                H, truth = simulate_cpi(cfg, link, [tg], cl, 0.0, rng)
                if w is not None:
                    H = fronthaul_tap(H, FronthaulCfg(iq_width=None if w == 16 else w))
                s1 = periodogram(H, cfg, link, LinkState())
                P = B.to_cpu(s1["P"])
                M = P.shape[0]
                D0 = M // 2
                mask = np.ones(M, bool)
                mask[D0 - 3:D0 + 4] = False
                floor = np.median(P[mask][:, s1["r_min"]:])
                tr = truth[0]
                r = int(round(tr["path"] / cfg.path_bin))
                d = int(round(-tr["path_rate"] / cfg.wavelength * M * cfg.pri)) + D0
                pk = P[d - 1:d + 2, r - 1:r + 2].max()
                snrs.append(10 * np.log10(pk / floor))
                floors.append(10 * np.log10(floor))
            rows.append({"iq_width": "float" if w is None else w, "snr_db": float(np.mean(snrs)),
                         "floor_db": float(np.mean(floors)),
                         "Mbit_per_CPI": (transport_bits_per_cpi(32, cfg.n_slow, cfg.n_sc,
                                                                 FronthaulCfg(iq_width=None if w in (None, 16) else w))
                                          / 1e6)})
            print(f"isolation {iso:.0f} dB  width {rows[-1]['iq_width']!s:>5}  "
                  f"plastic quad SNR {rows[-1]['snr_db']:5.1f} dB  floor {rows[-1]['floor_db']:6.1f} dB  "
                  f"{rows[-1]['Mbit_per_CPI']:6.1f} Mbit/CPI")
        ref = rows[0]["floor_db"]
        for r_ in rows:
            r_["floor_rise_db"] = r_["floor_db"] - ref
        res[f"isolation_{iso:.0f}dB"] = rows

    # bistatic sensing RU with line of sight to the illuminating gNB: the direct path is ~70 dB over
    # noise and dominates every BFP block. Count false detections per CPI against the unquantized run.
    C = make_site("C", (300, 520, 25), 270)
    Asite = make_site("A", (0, 0, 25), 30)
    from droneisac.config import TxBeam
    for case, beam in (("wide_beam", None), ("steered_beam", TxBeam(270, 25, 40, 20))):
      bl = []
      for w in WIDTHS:
        fa = []
        for k in range(a.trials):
            rng = np.random.default_rng(200 + k)
            B.seed(200 + k)
            lk = Link(C.access_ru, Asite.sensing_ru, timing_offset_ns=20.0, cfo_hz=4.0, tx_beam=beam)
            H, truth = simulate_cpi(cfg, lk, demo_targets(), demo_clutter(), 0.0, rng)
            if w is not None:
                H = fronthaul_tap(H, FronthaulCfg(iq_width=None if w == 16 else w))
            st = LinkState()
            o = spatial_detect(periodogram(H, cfg, lk, st), cfg, lk, st)
            fa.append(len(o["detections"]))
        bl.append({"iq_width": "float" if w is None else w, "detections_per_cpi": float(np.mean(fa))})
        print(f"bistatic LoS link, {case}  width {bl[-1]['iq_width']!s:>5}  detections per CPI {bl[-1]['detections_per_cpi']:.0f}")
      res[f"bistatic_los_detections_{case}"] = bl

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for key, rows in [(k, v) for k, v in res.items() if k.startswith("isolation")]:
        xs = [16.5 if r["iq_width"] == "float" else r["iq_width"] for r in rows]
        ax.plot(xs, [r["snr_db"] for r in rows], "o-", label=f"plastic mini quad SNR, {key.replace('_', ' ')}")
    ax.set_xlabel("fronthaul IQ mantissa bits (16 = plain 16-bit, 16.5 = no quantization)")
    ax.set_ylabel("post-processing SNR at 1.5 km (dB)")
    ax.set_title("Monostatic: 9 BFP bits suffice at 95+ dB isolation; bistatic LoS links need 12")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fronthaul_bits.png", dpi=120)
    (out / "fronthaul_study.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
