"""3GPP Rel-19 ISAC target channel, large-scale part (Tier 4, item 4.2; optional, off by default).

TR 38.901 (Rel-19, clause 7.9) splits a sensing channel into a target channel (transmitter to sensing
target to receiver) and a background channel. This module implements the large-scale terms of the
target channel for aerial targets, which is what the TR 38.765 drone evaluation needs:

* each leg (gNB to target, target to gNB) gets the UMa-AV line-of-sight probability, path loss and
  shadow fading of TR 36.777 Annex B (the aerial-vehicle extension that TR 38.901 refers to); the two
  legs of a monostatic link are the same physical path, so they share one LOS state and one shadow
  fading draw;
* the target's radar cross-section follows RCS model 1 for a small UAV:
  10 log10(sigma) = sigma_M_dB - 3 sin(beta / 2) + N(0, sigma_S_dB), with sigma_M = -12.81 dBsm,
  sigma_D = 0 dB and sigma_S = 3.74 dB (beta = bistatic angle, 0 for monostatic; forward scattering
  is not modelled, as in Rel-19).

What is NOT implemented: the small-scale part (clusters and rays of clause 7.5) and the stochastic
background channel. The background here stays the simulator's deterministic clutter and wind-blown
foliage. Results from this model are therefore "Rel-19 large-scale target channel", not a full
calibrated Rel-19 channel; see docs/TR38765_PROFILE.md.

The simulator applies these terms as a power factor on top of its free-space radar equation:
  factor = 10^(-(PL_tx - FSPL_tx)/10) * 10^(-(PL_rx - FSPL_rx)/10) * 10^(-(SF_tx + SF_rx)/10)
so a leg whose 3GPP path loss equals free space changes nothing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

C = 299_792_458.0

# RCS model 1, small UAV (0.3 m x 0.4 m x 0.2 m), TR 38.901 Rel-19
UAV_SMALL_SIGMA_M_DBSM = -12.81
UAV_SMALL_SIGMA_S_DB = 3.74


def fspl_db(d3d_m, fc_hz) -> np.ndarray:
    """Free-space path loss, 20 log10(4 pi d f / c)."""
    return 20 * np.log10(4 * np.pi * np.asarray(d3d_m, float) * fc_hz / C)


def _uma_los_probability_ground(d2d, h_ut):
    """TR 38.901 Table 7.4.2-1, UMa (used below 22.5 m)."""
    d2d = np.maximum(np.asarray(d2d, float), 1e-6)
    c = np.where(h_ut <= 13.0, 0.0, ((np.maximum(h_ut, 13.0) - 13.0) / 10.0) ** 1.5)
    p = (18.0 / d2d + np.exp(-d2d / 63.0) * (1 - 18.0 / d2d)) * (1 + c * 1.25 * (d2d / 100.0) ** 3 * np.exp(-d2d / 150.0))
    return np.where(d2d <= 18.0, 1.0, np.clip(p, 0.0, 1.0))


def uma_av_los_probability(d2d_m, h_ut_m) -> np.ndarray:
    """TR 36.777 Table B-1, UMa-AV LOS probability for an aerial target at height h_ut."""
    d2d = np.maximum(np.asarray(d2d_m, float), 1e-6)
    h = np.asarray(h_ut_m, float) + 0 * d2d
    hc = np.clip(h, 22.5, 100.0)
    p1 = 4300.0 * np.log10(hc) - 3800.0
    d1 = np.maximum(460.0 * np.log10(hc) - 700.0, 18.0)
    p_mid = np.where(d2d <= d1, 1.0, d1 / d2d + np.exp(-d2d / p1) * (1 - d1 / d2d))
    return np.where(h > 100.0, 1.0, np.where(h > 22.5, p_mid, _uma_los_probability_ground(d2d, h)))


def uma_av_pathloss_db(d2d_m, d3d_m, h_ut_m, fc_hz, los: bool, h_bs_m: float = 25.0) -> float:
    """TR 36.777 Table B-2 (UMa-AV, 22.5 m < h_ut <= 300 m); TR 38.901 UMa below 22.5 m."""
    fc = fc_hz / 1e9
    d3d = max(float(d3d_m), 1.0)
    h = float(h_ut_m)
    if h > 22.5:
        pl_los = 28.0 + 22.0 * np.log10(d3d) + 20.0 * np.log10(fc)
        if los:
            return float(pl_los)
        hn = min(h, 100.0)        # NLOS formula is given up to 100 m (LOS probability is 1 above it)
        return float(-17.5 + (46.0 - 7.0 * np.log10(hn)) * np.log10(d3d) + 20.0 * np.log10(40.0 * np.pi * fc / 3.0))
    # ground and low targets: TR 38.901 UMa (first LOS segment; NLOS = max(LOS, NLOS'))
    pl_los = 28.0 + 22.0 * np.log10(d3d) + 20.0 * np.log10(fc)
    if los:
        return float(pl_los)
    pl_n = 13.54 + 39.08 * np.log10(d3d) + 20.0 * np.log10(fc) - 0.6 * (h - 1.5)
    return float(max(pl_los, pl_n))


def uma_av_shadow_sigma_db(h_ut_m, los: bool) -> float:
    """Shadow fading standard deviation, TR 36.777 Table B-2 (TR 38.901 UMa below 22.5 m)."""
    h = float(h_ut_m)
    if h > 22.5:
        return float(4.64 * np.exp(-0.0066 * h)) if los else 6.0
    return 4.0 if los else 6.0


def rcs_model1_dbsm(rng: np.random.Generator, beta_rad: float = 0.0, sigma_m_dbsm: float = UAV_SMALL_SIGMA_M_DBSM,
                    sigma_s_db: float = UAV_SMALL_SIGMA_S_DB) -> float:
    """One RCS draw of RCS model 1 (dBsm). beta = bistatic angle between incident and scattered rays."""
    return float(sigma_m_dbsm - 3.0 * np.sin(beta_rad / 2.0) + rng.normal(0.0, sigma_s_db))


@dataclass
class LegState:
    los: bool
    shadow_db: float


@dataclass
class Rel19TargetChannel:
    """Per-drop large-scale state of one aerial target: LOS and shadow fading per gNB site, and RCS.

    Draws are made once per (site) on first use and then kept for the drop, as 3GPP drops do.
    """

    fc_hz: float
    rng: np.random.Generator
    rcs_dbsm: float | None = None
    _legs: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.rcs_dbsm is None:
            self.rcs_dbsm = rcs_model1_dbsm(self.rng)

    def leg(self, site_key: str, site_pos: np.ndarray, target_pos: np.ndarray) -> LegState:
        if site_key not in self._legs:
            d2d = float(np.linalg.norm(target_pos[:2] - site_pos[:2]))
            los = bool(self.rng.random() < float(uma_av_los_probability(d2d, target_pos[2])))
            sf = float(self.rng.normal(0.0, uma_av_shadow_sigma_db(target_pos[2], los)))
            self._legs[site_key] = LegState(los, sf)
        return self._legs[site_key]

    def excess_loss_db(self, site_key: str, site_pos: np.ndarray, target_pos: np.ndarray) -> float:
        """3GPP path loss + shadow fading minus free-space loss, one leg (dB)."""
        st = self.leg(site_key, site_pos, target_pos)
        d2d = float(np.linalg.norm(target_pos[:2] - site_pos[:2]))
        d3d = float(np.linalg.norm(target_pos - site_pos))
        pl = uma_av_pathloss_db(d2d, d3d, target_pos[2], self.fc_hz, st.los, float(site_pos[2]))
        return pl + st.shadow_db - float(fspl_db(d3d, self.fc_hz))

    def power_factor(self, tx_site: str, tx_pos, rx_site: str, rx_pos, target_pos) -> float:
        """Linear power factor relative to the free-space radar equation."""
        tp = np.asarray(target_pos, float)
        e = self.excess_loss_db(tx_site, np.asarray(tx_pos, float), tp)
        e += self.excess_loss_db(rx_site, np.asarray(rx_pos, float), tp)   # same site: same leg state
        return float(10 ** (-e / 10))
