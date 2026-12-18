"""Track-before-detect for small, weak drones (Tier 6 item 6.5, v0.14.0).

CFAR decides on one coherent processing interval (CPI) at a time, so a drone a few dB under the threshold is never
reported, however many CPIs it stays in view. Track-before-detect integrates the evidence along the paths a target
can actually take before deciding.

Per link, on the CFAR-normalised map ``z = P / noise`` over (bistatic rate, excess path), a dynamic-programming
recursion keeps the best accumulated score of any admissible path ending in each cell:

    S_k(r, p) = z_k(r, p) + gamma * max { S_{k-1}(r', p') : |r - r'| <= a_max dt,  p' = p - r dt (+- 1 cell) }

The constraint is physical, not tuned: the bistatic rate the Doppler measures is the time derivative of the excess
path, so a target at rate ``r`` moves ``r dt`` metres of path between CPIs ``dt`` apart. Noise cells do not follow
that rule, so their scores stay near the mean of the forgetting sum while a weak target's grows. ``gamma`` sets the
memory (about ``1 / (1 - gamma)`` CPIs).

A cell is declared when its score passes a threshold set for a chosen false-alarm rate per map, from noise-only
maps (:func:`calibrate_threshold`), and when its current-CPI value is at least ``z_min`` (no coasting on memory
alone). The noise maps must be made like the real ones: the chain oversamples delay and Doppler two-fold, so
neighbouring cells are correlated and noise ridges survive the recursion far more often than independent cells
would (a threshold set on independent exponential cells gave about 70 times the intended false declarations on a
drone-free capture). Consecutive CPIs also overlap (a 128-slot CPI every 64 slots shares half its data with the
next), so their noise is correlated in time as well. :func:`droneisac.srs_sensing.detect_cpis` therefore passes a
sampler that streams white noise with the same CPI length and hop through the same window, FFTs, band stop and CFAR
as the data. Residual clutter and radio impairments are partly
coherent across the antennas, so a capture's maps spread more than white noise summed over all of them (on the
synthetic scene, a normalised variance of 0.42 against 0.25 for four antennas): each link measures its own spread
over its first CPIs and is calibrated with the largest number of noise antennas whose maps spread at least as much
(two in that example). Thresholds are cached per map geometry and antenna number. Cells at the path of a CFAR detection (or of its micro-Doppler lines) are left to it, and blanked before the
recursion, and each cell's contribution is capped at ``z_cap``: the recursion takes a maximum over neighbouring
cells, so without both a strong target's score would spread into its neighbourhood at every CPI (scores two orders
of magnitude above the threshold on a drone-free capture).
Declarations go into the same multi-link fusion as CFAR detections (two links must agree on a position), which
removes most of the rest.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class TbdConfig:
    gamma: float = 0.8                 # forgetting factor: about 5 CPIs of memory
    accel_mps2: float = 6.0            # largest change of bistatic rate per second a drone makes
    path_tol_cells: int = 1            # extra path cells either side of the predicted one
    pfa_map: float = 0.02              # false declarations per map (per link, per CPI) on noise alone
    z_min: float = 3.0                 # current-CPI SNR (linear) a declared cell needs (4.8 dB)
    exclude_m: float = 3.0             # cells this close in path to a CFAR detection or line are left to it, at any
                                       # rate (a target's own rotor and limb lines share its path); they are also
                                       # blanked before the recursion, so a strong target cannot feed its neighbours
    sidelobe_m: float = 7.5            # ... and cells this close in path and ``sidelobe_mps`` in rate (a strong target's
    sidelobe_mps: float = 1.6          # range sidelobes, which the CFAR's own grouping extent also absorbs)
    z_cap: float = 10.0                # largest contribution of one cell and CPI (10 dB): bounded evidence
    warmup: int = 3                    # CPIs before the first declaration
    max_decl: int = 3                  # declarations per map at most, strongest first
    calib_maps: int = 200              # noise-only maps for the threshold
    seed: int = 7


def spread(z: np.ndarray) -> float:
    """Normalised variance of a map's non-empty cells below their 99.5th percentile (targets left out)."""
    v = z[np.isfinite(z) & (z > 0)]
    if v.size < 10:
        return float("nan")
    v = v[v < np.percentile(v, 99.5)]
    return float(v.var() / max(v.mean() ** 2, 1e-30))


def matched_antennas(sampler, target_spread: float, n_max: int, seed: int = 3) -> int:
    """Largest number of noise antennas (1 to ``n_max``) whose maps spread at least ``target_spread``."""
    rng = np.random.default_rng(seed)
    best = 1
    for a in range(1, n_max + 1):
        st = sampler(rng, a)
        if np.mean([spread(next(st)) for _ in range(2)]) >= target_spread:
            best = a
    return best


def _transition(S: np.ndarray, rate: np.ndarray, dt: float, dm: float, cfg: TbdConfig) -> np.ndarray:
    """Best predecessor score for every cell: max over the rate window, then each rate row shifted along the path
    axis by ``rate * dt`` (cells beyond the map start empty), widened by ``path_tol_cells``."""
    dv = abs(rate[1] - rate[0]) if len(rate) > 1 else 1.0
    wr = max(int(np.ceil(cfg.accel_mps2 * dt / dv)), 0)
    M = ndimage.maximum_filter(S, size=(2 * wr + 1, 2 * cfg.path_tol_cells + 1), mode="constant", cval=0.0)
    out = np.zeros_like(S)
    shift = np.rint(rate * dt / dm).astype(int)
    n = S.shape[1]
    for i, s in enumerate(shift):
        if s >= n or -s >= n:
            continue
        if s >= 0:
            out[i, s:] = M[i, :n - s]
        else:
            out[i, :n + s] = M[i, -s:]
    return out


_THRESHOLDS: dict = {}


def calibrate_threshold(shape: tuple, rate: np.ndarray, dt: float, dm: float, cfg: TbdConfig,
                        notch: np.ndarray | None = None, sampler=None, n_ant: int | None = None) -> float:
    """Score threshold giving ``cfg.pfa_map`` declarations per map on noise-only maps, after ``warmup`` CPIs, with
    the same recursion and local-maximum rule as :class:`LinkTbd`. ``sampler(rng, n_ant)`` yields consecutive
    CFAR-normalised noise maps made like the data (same CPI overlap) from ``n_ant`` noise antennas; without it,
    independent unit-mean exponential cells (optimistic, see the module notes)."""
    rng = np.random.default_rng(cfg.seed)
    S = np.zeros(shape)
    peaks = []
    stream = sampler(rng, n_ant) if sampler is not None else None
    for k in range(cfg.calib_maps + cfg.warmup):
        z = next(stream) if stream is not None else rng.exponential(1.0, shape)
        z = np.minimum(np.where(np.isfinite(z), z, 0.0), cfg.z_cap)
        if notch is not None:
            z[notch] = 0.0
        S = z + cfg.gamma * _transition(S, rate, dt, dm, cfg)
        if k >= cfg.warmup:
            m = (S >= ndimage.maximum_filter(S, size=3, mode="nearest")) & (z >= cfg.z_min)
            v = np.sort(S[m])[::-1]
            peaks.append(v[:cfg.max_decl] if len(v) else np.zeros(0))
    allp = np.sort(np.concatenate(peaks))[::-1]
    n = int(np.floor(cfg.pfa_map * cfg.calib_maps))
    return float(allp[n]) if n < len(allp) else float(allp[-1])


class LinkTbd:
    """Streaming track-before-detect state of one link. Feed :meth:`update` every CPI in time order."""

    def __init__(self, cfg: TbdConfig | None = None):
        self.cfg = cfg or TbdConfig()
        self.S = None
        self.k = 0
        self.t_prev = None
        self.spreads = []
        self.n_ant = None

    def _blank(self, shape, rate, excess, cells):
        """Cells left to the CFAR: any rate within ``exclude_m`` of a detection's path, and its range-sidelobe box."""
        if not len(cells):
            return None
        cfg = self.cfg
        m = np.zeros(shape, bool)
        for ii, jj in cells:
            dp = np.abs(excess - excess[jj])
            m[:, dp <= cfg.exclude_m] = True
            m[np.ix_(np.abs(rate - rate[ii]) <= cfg.sidelobe_mps, dp <= cfg.sidelobe_m)] = True
        return m

    def reset(self):
        self.S, self.k, self.t_prev = None, 0, None

    def threshold(self, shape, rate, dt, dm, notch, sampler=None, sampler_key=None, n_max: int = 4) -> float:
        c = self.cfg
        n_ant = None
        if sampler is not None:
            if self.n_ant is None:
                self.n_ant = matched_antennas(sampler, float(np.nanmedian(self.spreads)), n_max)
            n_ant = self.n_ant
        key = (shape, round(float(dt), 4), round(float(dm), 4), round(float(rate[1] - rate[0]), 6),
               None if notch is None else int(np.sum(notch)), sampler_key, n_ant,
               (c.gamma, c.accel_mps2, c.path_tol_cells, c.pfa_map, c.z_min, c.warmup, c.max_decl, c.calib_maps, c.seed))
        if key not in _THRESHOLDS:
            _THRESHOLDS[key] = calibrate_threshold(shape, rate, dt, dm, c, notch, sampler, n_ant)
        return _THRESHOLDS[key]

    def update(self, z: np.ndarray, rate: np.ndarray, excess: np.ndarray, t: float, *, dt: float | None = None,
               cfar_cells=(), notch: np.ndarray | None = None, sampler=None, sampler_key=None,
               n_max: int = 4) -> list:
        """One CPI: ``z [rate, path]`` the CFAR-normalised map, ``cfar_cells`` the CFAR detections' (i, j).
        Returns the declared cells ``[(i, j, score)]``, strongest first."""
        cfg = self.cfg
        z = np.where(np.isfinite(z), z, 0.0)
        if notch is not None:
            z = z.copy()
            z[notch] = 0.0
        if self.t_prev is not None and t <= self.t_prev + 1e-9:
            return []                          # a CPI seen already (overlapping chunks of a long capture)
        if dt is None:
            dt = (t - self.t_prev) if self.t_prev is not None else 0.0
        dm = float(excess[1] - excess[0]) if len(excess) > 1 else 1.0
        if len(self.spreads) < 8:
            self.spreads.append(spread(z))
        z = np.minimum(z, cfg.z_cap)
        blank = self._blank(z.shape, rate, excess, cfar_cells)
        if blank is not None:
            z = np.where(blank, 0.0, z)
        if self.S is None or self.S.shape != z.shape or dt <= 0:
            self.S, self.k = z.copy(), 1
            self.t_prev = t
            return []
        self.S = z + cfg.gamma * _transition(self.S, rate, dt, dm, cfg)
        self.k += 1
        self.t_prev = t
        if self.k <= cfg.warmup:
            return []
        thr = self.threshold(z.shape, rate, dt, dm, notch, sampler, sampler_key, n_max)
        m = (self.S >= ndimage.maximum_filter(self.S, size=3, mode="nearest")) & (self.S > thr) & (z >= cfg.z_min)
        if blank is not None:
            m &= ~blank
        out = []
        for i, j in sorted(np.argwhere(m), key=lambda ij: -self.S[ij[0], ij[1]]):
            if any(abs(excess[j] - excess[jj]) <= cfg.exclude_m for _, jj, _ in out):
                continue
            out.append((int(i), int(j), float(self.S[i, j])))
            if len(out) >= cfg.max_decl:
                break
        return out
