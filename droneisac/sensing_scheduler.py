"""Sensing scheduler with communication cost (Tier 6 item 6.6, v0.14.1).

A sensing occasion takes downlink resources that would otherwise carry data. The scheduler chooses, per sensing
service, the CPI length (occasions per update) and the refresh period, and reports what it costs in throughput and
what it buys in detection.

Cost model (stated assumptions, all parameters):
* one occasion per slot uses ``symbols_per_occasion`` of the slot's 14 OFDM symbols over the whole carrier (the
  comb-2 reference signal of the TR 38.765 profile: the other comb is not reused for data);
* a CPI of ``N`` occasions every refresh period ``T`` takes ``N * symbols_per_occasion / 14 * t_slot / T`` of the
  downlink resources (``resource_share``), and the same share of downlink throughput;
* downlink throughput of the cell: bandwidth x spectral efficiency x the TDD downlink share (DDDSU: 3 slots and the
  special slot's 10 downlink symbols in 5 slots, about 0.74); 100 MHz and 5 bit/s/Hz are assumptions, not measured.

Benefit: the TR 38.765 profile (:mod:`droneisac.tr38765`) run at several CPI lengths, measured, not modelled. A
longer CPI gives more integration gain and a finer Doppler resolution, so a narrower clutter notch and fewer missed
slow or crossing drones.

Requirement: TS 22.137 table 6.2-1 refresh rates for object detection and tracking (UAV named in categories 1 to 4):
1 s (category 1), 0.2 s (2), 0.05 to 1 s (3, the strictest 0.05 s used), 0.1 s (4). The CPI must fit in the refresh
period; :func:`plan` picks the shortest CPI whose measured missed detection meets the target, or the best available.
"""
from __future__ import annotations

from dataclasses import dataclass

TS22137_REFRESH_S = {"category 1": 1.0, "category 2": 0.2, "category 3": 0.05, "category 4": 0.1}


@dataclass
class CostModel:
    slot_s: float = 0.5e-3
    symbols_per_slot: int = 14
    symbols_per_occasion: int = 1
    bandwidth_hz: float = 100e6
    spectral_eff_bps_hz: float = 5.0       # assumption
    dl_share: float = (3 + 10 / 14) / 5    # DDDSU, special slot 10:2:2

    @property
    def cell_dl_bps(self) -> float:
        return self.bandwidth_hz * self.spectral_eff_bps_hz * self.dl_share

    def resource_share(self, n_occasions: int, refresh_s: float) -> float:
        """Share of the downlink resources taken by sensing (0 to 1)."""
        busy = n_occasions * self.slot_s * self.symbols_per_occasion / self.symbols_per_slot
        return float(busy / refresh_s)

    def throughput_lost_bps(self, n_occasions: int, refresh_s: float) -> float:
        return self.resource_share(n_occasions, refresh_s) * self.cell_dl_bps


def plan(measured: dict, cost: CostModel | None = None, md_target: float = 0.05, requirements: dict | None = None,
         max_share: float = 0.05) -> list[dict]:
    """Choose a CPI per requirement. ``measured``: CPI occasions -> {"missed_detection", ...} from the profile.

    For each refresh period ``T``: CPIs that fit (``N * t_slot <= T``) are tried shortest first; the first whose
    missed detection is at most ``md_target`` is chosen, else the one with the lowest missed detection. Reported:
    occasions, CPI length, missed detection, resource share, throughput lost, and whether the share is within
    ``max_share``."""
    cost = cost or CostModel()
    req = requirements or TS22137_REFRESH_S
    out = []
    for name, T in req.items():
        fits = sorted(n for n in measured if n * cost.slot_s <= T)
        if not fits:
            out.append({"service": name, "refresh_s": T, "feasible": False, "reason": "no measured CPI fits"})
            continue
        ok = [n for n in fits if measured[n]["missed_detection"] <= md_target]
        n = ok[0] if ok else min(fits, key=lambda k: (measured[k]["missed_detection"], k))
        share = cost.resource_share(n, T)
        out.append({"service": name, "refresh_s": T, "occasions": int(n), "cpi_ms": n * cost.slot_s * 1e3,
                    "missed_detection": float(measured[n]["missed_detection"]),
                    "meets_md_target": bool(measured[n]["missed_detection"] <= md_target),
                    "resource_share": share, "throughput_lost_mbps": cost.throughput_lost_bps(n, T) / 1e6,
                    "within_share": bool(share <= max_share), "feasible": True})
    return out


def tradeoff(measured: dict, refresh_s: float, cost: CostModel | None = None) -> list[dict]:
    """Every measured CPI at one refresh period: what it costs and what it detects (the curve the scheduler walks)."""
    cost = cost or CostModel()
    return [{"occasions": int(n), "cpi_ms": n * cost.slot_s * 1e3, "missed_detection": float(m["missed_detection"]),
             "resource_share": cost.resource_share(n, refresh_s),
             "throughput_lost_mbps": cost.throughput_lost_bps(n, refresh_s) / 1e6}
            for n, m in sorted(measured.items()) if n * cost.slot_s <= refresh_s] if measured else []


def doppler_floor_mps(n_occasions: int, wavelength_m: float, slot_s: float = 0.5e-3, notch_bins: int = 2) -> float:
    """Radial speed hidden by the clutter notch at this CPI length (the main cause of misses on the profile):
    ``(notch_bins + 1) * lambda / (2 N t_slot)``."""
    return float((notch_bins + 1) * wavelength_m / (2 * n_occasions * slot_s))
