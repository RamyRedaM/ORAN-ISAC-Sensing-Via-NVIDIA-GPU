"""Range and Doppler migration compensation inside one CPI (Tier 8 item 8.1).

The range-Doppler map assumes that a target stays in one range cell and one Doppler cell for the whole CPI. Over
0.32 s a car at 15 m/s does neither: its bistatic path changes by up to 10 m (three range cells at 98 MHz) and its
path rate by several m/s (a Doppler cell is 0.26 m/s), so its echo is smeared and CFAR sees fragments.

With path ``p(t) = p0 + r t + a t^2 / 2`` around the CPI centre, tone ``k`` (offset ``f_k`` from the carrier) carries
the phase ``-2 pi (fc + f_k) p(t) / c``. Three steps undo the motion:

1. **Keystone transform.** Slow time is rescaled per tone by ``fc / (fc + f_k)``, which removes the range walk of
   every target at once, whatever its rate (:func:`keystone`, exact chirp-z resampling).
2. **Fold hypotheses.** The keystone only sees the folded Doppler. A target folded ``m`` times still walks by
   ``m * fold * T``; each ``m`` up to ``migration_max_rate_mps`` is tried by removing that walk first. The right one focuses,
   so the search also resolves the Doppler ambiguity from range walk. PUSCH has a second, sharper witness: the phase
   between its DMRS symbols must point to the same ``m``.
3. **Path-acceleration hypotheses.** A bank of slow-time dechirps up to ``migration_max_accel_mps2``.

Every hypothesis gets the detector's own CFAR. Candidates of all hypotheses are taken strongest first. A strong echo
also passes the CFAR, spread out, under wrong hypotheses; whether a candidate is such an image or a second target is
decided by energy: the echoes already picked are fitted per antenna and their exact response is subtracted from the
candidate's snapshot (:func:`_cross`). It is kept if at least half of its power is its own (``OWN_SHARE``) and that
part passes the CFAR threshold.
Off by default (``SrsDetectionConfig.migration = "none"``).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.fft as sf
from scipy import ndimage

C = 299_792_458.0


@dataclass
class MigrationPick:
    path_m: float          # excess path at the CPI centre
    rate_mps: float        # unfolded path rate at the CPI centre
    accel_mps2: float      # path acceleration hypothesis
    fold: int              # Doppler folds, in frequency
    power: float
    snr_db: float
    row_rate_mps: float    # folded rate of the map row
    snap: np.ndarray       # antenna snapshot before the spatial null, for the angle
    fold_alts: tuple = ()  # (rate m/s, power dB relative to this pick) under the other folds, where the walk chose the fold


@lru_cache(maxsize=8)
def _czt_plan(S: int, K: int, eps_step: float):
    """Chirp-z factors of the keystone resampling for ``S`` slots and ``K`` tones (``eps_k = k * eps_step``)."""
    n = S
    al = (1.0 + eps_step * np.arange(K))[None, :] / n
    c = (S - 1) / 2
    s0 = np.arange(S)[:, None]
    d0 = np.arange(n)[:, None]
    L = sf.next_fast_len(2 * n)
    lag = np.arange(-(S - 1), n)[:, None]
    b = np.zeros((L, K), complex)
    b[lag[:, 0] % L] = np.exp(1j * np.pi * al * lag ** 2)
    pre = np.exp(-1j * np.pi * al * s0 ** 2 + 1j * np.pi * al * n * s0)
    post = np.exp(-1j * np.pi * al * d0 ** 2 + 2j * np.pi * al * c * d0 - 1j * np.pi * al * c * n) \
        * np.exp(-2j * np.pi * c * d0 / n)
    out = np.exp(-1j * np.pi * (np.arange(S)[:, None] - c))
    return (pre.astype(np.complex64), sf.fft(b, axis=0).astype(np.complex64), post.astype(np.complex64),
            out.astype(np.complex64), L)


def keystone(H: np.ndarray, tone_spacing_hz: float, wavelength_m: float, fold: int = 0) -> np.ndarray:
    """Keystone transform of ``H [A, S, K]`` about the CPI centre, for targets folded ``fold`` times in Doppler.

    Tone 0 is taken at the carrier, as in the rest of the uplink chain. A tone at the carrier is unchanged."""
    A, S, K = H.shape
    step = tone_spacing_hz * wavelength_m / C
    pre, fb, post, out, L = _czt_plan(S, K, step)
    x = H.astype(np.complex64) * pre
    if fold:
        s = np.arange(S)[:, None] - (S - 1) / 2
        x = x * np.exp(-2j * np.pi * fold * s * step * np.arange(K)[None, :]).astype(np.complex64)
    X = sf.fft(x, n=L, axis=1, workers=-1) * fb
    Z = sf.ifft(X, axis=1, workers=-1)[:, :S] * post
    return sf.ifft(Z, axis=1, workers=-1) * out


def fold_range(slot_rate_hz: float, wavelength_m: float, max_rate_mps: float) -> list[int]:
    """Fold numbers whose unfolded rates can fall within ``+-max_rate_mps``."""
    w = slot_rate_hz * wavelength_m
    m = int(np.ceil(max(max_rate_mps / w - 0.5, 0.0)))
    return list(range(-m, m + 1))


def accel_bank(max_accel_mps2: float, cpi_s: float, wavelength_m: float) -> np.ndarray:
    """Path accelerations ``2 lambda / T^2`` apart: half a step leaves at most a quarter cycle at the CPI's ends."""
    step = 2 * wavelength_m / cpi_s ** 2
    n = int(np.ceil(max_accel_mps2 / step)) if max_accel_mps2 > 0 else 0
    return np.arange(-n, n + 1) * step


OWN_SHARE = 0.5          # least share of a candidate's power that the echoes already picked do not explain
OWN_SHARE_2 = 0.25       # the same in the second sweep, after those echoes were subtracted


def _tone_response(x_m, K: int, tone_spacing_hz: float):
    """``sum_k hann_k exp(2j pi f_k x / c)`` in closed form (three Dirichlet kernels)."""
    th = 2 * np.pi * tone_spacing_hz * np.asarray(x_m, float) / C

    def dirichlet(u):
        h = np.sin(u / 2)
        small = np.abs(h) < 1e-9
        return np.exp(0.5j * u * (K - 1)) * np.where(small, K, np.sin(K * u / 2) / np.where(small, 1.0, h))
    w = 2 * np.pi / (K - 1)
    return 0.5 * dirichlet(th) - 0.25 * (dirichlet(th + w) + dirichlet(th - w))


def _cross(c, q, t, ws, K, tone_spacing_hz, lam) -> complex:
    """Response of the matched filter of motion ``c = (path, rate, accel)`` to a unit echo of motion ``q``."""
    d = (c[1] - q[1]) * t + 0.5 * (c[2] - q[2]) * t ** 2
    return complex(np.sum(ws * np.exp(2j * np.pi * d / lam) * _tone_response(c[0] - q[0] + d, K, tone_spacing_hz)))


MAX_PICKS = 16


def _refine(v, snap, half) -> tuple:
    """One parabolic step in path, rate and acceleration around a grid peak."""
    v = list(v)
    pw = lambda u: float(np.sum(np.abs(snap(tuple(u))) ** 2))  # noqa: E731
    mid = pw(v)
    for k in range(3):
        if half[k] <= 0:
            continue
        lo, hi = (pw([x + (sg * half[k] if n == k else 0.0) for n, x in enumerate(v)]) for sg in (-1, 1))
        den = lo - 2 * mid + hi
        if den < 0:
            u = v.copy()
            u[k] += float(np.clip(0.5 * (lo - hi) / den, -1, 1)) * half[k]
            new = pw(u)
            if new > mid:
                v, mid = u, new
    return tuple(v)


def detect_migrating(seqs_null: list, seqs: list, *, tone_spacing_hz: float, slot_rate_hz: float, wavelength_m: float,
                     cfg, unfold=None) -> list[MigrationPick]:
    """Detect in one CPI over all fold and acceleration hypotheses.

    ``seqs_null``: clutter-free CSI ``[A, S, K]`` after the spatial null, one per DMRS position (one entry for SRS);
    ``seqs``: the same before the null, for the angle. ``unfold(xa, xb, folded_rate) -> fold``: the fold that the phase
    between the first and last sequence points to; hypotheses that disagree with it are dropped."""
    from .srs_sensing import cfar
    A, S, K = seqs_null[0].shape
    T = S / slot_rate_hz
    lam = wavelength_m
    nd = int(2 ** np.ceil(np.log2(K * cfg.oversample_delay)))
    nf = int(2 ** np.ceil(np.log2(S * cfg.oversample_doppler)))
    bin_m = C / (nd * tone_spacing_hz)
    R = int(min(nd, np.ceil(cfg.max_excess_m / bin_m) + 1))
    path = np.arange(R) * bin_m
    fd = (np.arange(nf) - nf // 2) * slot_rate_hz / nf
    rate = -fd * lam
    dv = slot_rate_hz / nf * lam
    fold_mps = slot_rate_hz * lam
    g = (int(np.ceil(cfg.guard_mps_m[0] / dv)), int(np.ceil(cfg.guard_mps_m[1] / bin_m)))
    tr = (min(int(np.ceil(cfg.train_mps_m[0] / dv)), nf // 2 - 1), min(int(np.ceil(cfg.train_mps_m[1] / bin_m)), R // 2 - 1))
    notch = np.abs(rate) <= cfg.clutter_band_hz * lam if cfg.clutter_band_hz else None
    wk = np.hanning(K).astype(np.float32)
    ws = np.hanning(S)
    t = (np.arange(S) - (S - 1) / 2) / slot_rate_hz
    bank = accel_bank(cfg.migration_max_accel_mps2, T, lam)
    bank_step = 2 * lam / T ** 2
    f = tone_spacing_hz * np.arange(K)
    c0 = (S - 1) / 2 / slot_rate_hz

    def snapshot(data, pm, r, a):
        """Matched-filter output per antenna (sequences stacked) for one motion."""
        walk = r * t + 0.5 * a * t ** 2
        ph = np.exp(2j * np.pi * walk / lam)[:, None] * np.exp(2j * np.pi * f[None, :] * walk[:, None] / C)
        W = (ws[:, None] * ph * (wk * np.exp(2j * np.pi * f * pm / C))[None, :]).astype(np.complex64)
        return np.concatenate([np.tensordot(h, W, axes=([1, 2], [0, 1])) for h in data])

    # The window goes on before the resampling: the ends of an unwindowed CPI leave interpolation errors of alternating
    # sign, which appear as false echoes at half the slot rate.
    w0 = ws[None, :, None].astype(np.float32)

    def candidates(data):
        """CFAR hits of all hypotheses, strongest first:
        (power, path, rate, accel, fold, folded rate, noise, snapshot)."""
        cand = []
        for m in fold_range(slot_rate_hz, lam, cfg.migration_max_rate_mps):
            rc = [sf.ifft(keystone(h * w0, tone_spacing_hz, lam, m) * wk, n=nd, axis=-1, workers=-1)[..., :R] for h in data]
            for a in bank:
                q = np.exp(1j * np.pi * a * t ** 2 / lam).astype(np.complex64)[None, :, None]
                Xs = [sf.fftshift(sf.fft(x * q, n=nf, axis=1, workers=-1), axes=1) for x in rc]
                P = sum((x.real ** 2 + x.imag ** 2).sum(axis=0) for x in Xs)
                hit, noise = cfar(P, g, tr, cfg.pfa, exclude_rows=notch)
                hit[:, path < cfg.min_excess_m] = False
                hit[np.abs(rate - m * fold_mps) > cfg.migration_max_rate_mps] = False
                if not hit.any():
                    continue
                hit &= P >= ndimage.maximum_filter(P, size=(3, 3), mode="nearest")
                for i, j in np.argwhere(hit):
                    if unfold is not None and len(Xs) > 1 and unfold(Xs[0][:, i, j], Xs[-1][:, i, j], float(rate[i])) != m:
                        continue
                    x = np.concatenate([x[:, i, j] for x in Xs]) * nd * np.exp(2j * np.pi * (fd[i] - m * slot_rate_hz) * c0)
                    cand.append((float(P[i, j]), float(path[j]), float(rate[i] - m * fold_mps), float(a), m, float(rate[i]),
                                 float(noise[i, j]), x))
        return sorted(cand, key=lambda c: -c[0])

    def same(c, q):
        wrap = abs((c[2] - q[1] + fold_mps / 2) % fold_mps - fold_mps / 2)
        return abs(c[1] - q[0]) <= cfg.group_mps_m[1] and wrap <= cfg.group_mps_m[0] and abs(c[3] - q[2]) <= bank_step * 1.5

    def cross(c, qs):
        return np.array([_cross(c, q, t, ws, K, tone_spacing_hz, lam) for q in qs])

    def amplitudes():
        """Echo per pick and antenna: joint least squares of the snapshots of all picks."""
        return np.linalg.solve(np.array([cross(p, motions) for p in motions]), np.array(snaps))

    n_full = (2 * max(tr[0], g[0] + 1) + 1) * (2 * max(tr[1], g[1] + 1) + 1) - (2 * g[0] + 1) * (2 * g[1] + 1)
    alpha = n_full * (cfg.pfa ** (-1.0 / n_full) - 1.0)
    kept, motions, snaps = [], [], []
    data = seqs_null
    for sweep in range(2):
        base, amp0 = list(motions), amplitudes() if motions else None        # echoes already taken out of ``data``
        for c in candidates(data):
            if len(kept) >= MAX_PICKS:
                break
            full = c[7] if amp0 is None else c[7] + cross(c[1:4], base) @ amp0
            if kept:
                if any(same(c, q) for q in motions):
                    continue
                left = full - cross(c[1:4], motions) @ amplitudes()
                own = float(np.vdot(left, left).real)
                if own < (OWN_SHARE, OWN_SHARE_2)[sweep] * np.vdot(full, full).real \
                        or own / nd ** 2 <= alpha * c[6]:
                    continue
            mo = _refine(c[1:4], lambda v: snapshot(data, *v), (bin_m / 2, dv / 2, bank_step / 2))
            kept.append(c)
            motions.append(mo)
            snaps.append(snapshot(seqs_null, *mo))
        if not kept or sweep or len(kept) >= MAX_PICKS:
            break
        # second sweep on what is left once the echoes found so far are taken out: a strong target's sidelobes raise
        # the noise estimate around a weak one, most of all with few slots per CPI
        amp = amplitudes().astype(np.complex64)                              # [pick, sequence * antenna]
        data = [h.astype(np.complex64) for h in seqs_null]
        for q, am in zip(motions, amp):
            walk = q[1] * t + 0.5 * q[2] * t ** 2
            e = (np.exp(-2j * np.pi * walk / lam)[:, None]
                 * np.exp(-2j * np.pi * f[None, :] * (q[0] + walk[:, None]) / C)).astype(np.complex64)
            data = [d - am[n * A:(n + 1) * A, None, None] * e[None] for n, d in enumerate(data)]
    out = []
    for c, mo in zip(kept, motions):
        x = snapshot(seqs, *mo)
        alts = ()
        if unfold is None:                          # the walk alone chose the fold: say how close the others came
            p0 = float(np.sum(np.abs(snapshot(seqs_null, *mo)) ** 2))
            rates = [mo[1] + k * fold_mps for k in (-3, -2, -1, 1, 2, 3)]
            alts = tuple((float(r), float(10 * np.log10(np.sum(np.abs(snapshot(seqs_null, mo[0], r, mo[2])) ** 2) / p0)))
                         for r in rates if abs(r) <= cfg.migration_max_rate_mps)
        out.append(MigrationPick(float(mo[0]), float(mo[1]), float(mo[2]), c[4], c[0], float(10 * np.log10(c[0] / max(c[6], 1e-30))),
                                 c[5], x.reshape(len(seqs), A).sum(axis=0), alts))
    return out
