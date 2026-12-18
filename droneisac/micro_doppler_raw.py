"""Micro-Doppler from raw per-symbol samples inside uplink slots (Tier 3 feature 11b).

SRS once per 2.5 ms samples motion at 400 Hz: a rotor blade tip at 50 to 100 m/s folds into the body's
band, which is how a rotor line was read as a slow quad's body in v0.8.0. Inside one uplink slot the
symbols are 35.7 us apart (28 kHz at 30 kHz SCS): every symbol with a known reference (SRS, DMRS, or PUSCH
data re-modulated after a CRC pass) gives a channel sample, and blade tips appear as Doppler 1 to 3 kHz
away from the body. Uplink slots come once per 2.5 ms in a DDDSU pattern.

Processing at the target's range bin (after beamforming toward it):

1. per slot, subtract the strongest tone (the body and clutter, nearly one tone over 0.5 ms);
2. short-time spectrum per slot (zero-padded FFT over the symbols), averaged over slots; the **rotor flag**
   needs the energy 1 to 4 kHz away from the body both 6 dB above the floor above 8 kHz and at least -36 dB
   relative to the body (a moving body's own leakage grows with SNR, so a floor test alone false-flags);
3. **rotor rate and tip Doppler** (v0.14.0, Tier 6 item 6.3) by a multi-rotor dictionary fit over every sample
   of every slot. The body is removed as one Doppler tone across the whole window (a per-slot removal also takes
   part of the rotor echo, since a drone's blades together can be as strong as its body). Each rotor of
   ``n_blades`` blades adds ``sum_b exp(j k cos(2 pi f t + phi + 2 pi b / n))``; rotors share the rate but not the
   phase, so for every candidate rate ``f`` and tip Doppler ``k f`` the fit is a least-squares projection on that
   term at a grid of phases. Periodicity alone cannot tell blade-pass rates ``F`` and ``400 - F`` Hz apart (one
   uplink slot per 2.5 ms); the dictionary can, because the sweep rate of the micro-Doppler inside a slot
   relative to its width is ``2 pi f`` whatever the blade length. v0.13.0 fitted a single two-blade rotor, which
   four rotors with different phases do not match (3 of 9 E9 cases within 10 %; now 9 of 9).

Synthetic samples come from :func:`slot_samples` with the micro-motion models of
:mod:`droneisac.micro_motion`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SCS_HZ = 30e3
T_SYM = 1.0 / (14 * 2000.0)          # 35.7 us per symbol, 14 symbols per 0.5 ms slot
UL_PERIOD_S = 2.5e-3                 # one uplink slot per DDDSU period


def sample_times(n_periods: int, t0: float = 0.0, symbols=range(14), ul_slots: int = 1,
                 period_s: float = UL_PERIOD_S) -> np.ndarray:
    """Times of the usable symbols of the uplink slots, one row per TDD period: ``[n_periods, ul_slots * n_sym]``.
    ``ul_slots`` consecutive uplink slots per period (1 for DDDSU) form one longer window."""
    sy = np.asarray(list(symbols), float)
    within = (np.arange(ul_slots)[:, None] * 14 * T_SYM + sy[None, :] * T_SYM).ravel()
    return t0 + np.arange(n_periods)[:, None] * period_s + within[None, :]


def slot_samples(body_fn, micro, tx, rx, times, wavelength: float, snr_db: float, seed: int = 0,
                 body_amp: float = 1.0) -> np.ndarray:
    """Complex samples ``[n_slots, n_sym]`` at the target's range bin after beamforming: the body and its
    micro-motion scatterers, each with bistatic phase ``-2 pi (|q - tx| + |q - rx|) / lambda``, plus noise at
    ``snr_db`` per sample relative to the body."""
    rng = np.random.default_rng(seed)
    tx, rx = np.asarray(tx, float), np.asarray(rx, float)
    out = np.zeros(times.shape, complex)
    for idx in np.ndindex(times.shape):
        t = times[idx]
        p = np.asarray(body_fn(t), float)
        acc = body_amp * np.exp(-2j * np.pi * (np.linalg.norm(p - tx) + np.linalg.norm(p - rx)) / wavelength)
        if micro is not None:
            hd = np.asarray(body_fn(t + 0.01), float) - p
            for q, rel in micro.scatterers(p, hd, t):
                acc += body_amp * rel * np.exp(-2j * np.pi * (np.linalg.norm(q - tx) + np.linalg.norm(q - rx)) / wavelength)
        out[idx] = acc
    sig = body_amp * 10 ** (-snr_db / 20) / np.sqrt(2)
    return out + sig * (rng.standard_normal(times.shape) + 1j * rng.standard_normal(times.shape))


@dataclass
class RotorEstimate:
    rotor_flag: bool
    off_body_snr_db: float
    off_body_rel_db: float
    tip_doppler_hz: float
    rotor_rate_hz: float
    match: float


def remove_body(samples: np.ndarray, nfft: int = 512) -> np.ndarray:
    """Per slot, subtract the strongest tone (the body, with its own Doppler inside the slot) by least
    squares; a plain slot mean leaves a moving body's phase ramp behind as spread energy."""
    n = samples.shape[1]
    k = np.arange(n)
    out = samples.copy()
    for s in range(samples.shape[0]):
        x = samples[s]
        f = np.fft.fftfreq(nfft)[int(np.argmax(np.abs(np.fft.fft(x, nfft))))]
        e = np.exp(2j * np.pi * f * k)
        out[s] = x - (e.conj() @ x) / n * e
    return out


def body_tone(samples: np.ndarray, times: np.ndarray, span_hz: float = 1000.0, step_hz: float = 0.5) -> float:
    """Body Doppler (Hz) as the strongest single tone over every sample of every slot, within ``+-span_hz``."""
    t = times.ravel()
    y = samples.ravel()
    fb = np.arange(-span_hz, span_hz, step_hz)
    p = np.abs(np.exp(-2j * np.pi * np.outer(fb, t)) @ y)
    return float(fb[int(np.argmax(p))])


def fit_rotor_rate(samples: np.ndarray, times: np.ndarray, *, n_blades: int = 2,
                   rate_grid=np.arange(20.0, 250.0, 0.5), tip_grid=np.arange(300.0, 3600.0, 100.0),
                   n_phase: int = 12, refine: bool = True, octave_tol: float = 1.1):
    """Rotor rate ``f`` (rev/s) and tip Doppler (Hz) by the multi-rotor dictionary fit (see module notes).

    Returns ``(rate_hz, tip_doppler_hz, explained)`` where ``explained`` is the share of the body-free energy the
    best model explains (0 to 1)."""
    t = times.ravel()
    y = samples.ravel() * np.exp(-2j * np.pi * body_tone(samples, times) * t)
    y = y / max(np.linalg.norm(y), 1e-30)
    phis = np.linspace(0.0, 2 * np.pi / n_blades, n_phase, endpoint=False)
    blades = 2 * np.pi * np.arange(n_blades) / n_blades
    one = np.ones((len(t), 1))

    def resid(fr, td):
        th = 2 * np.pi * fr * t[:, None] + phis[None, :]
        k = td / fr
        A = sum(np.exp(1j * k * np.cos(th + b)) for b in blades)
        q, _ = np.linalg.qr(np.hstack([A, one]))
        return 1.0 - float(np.sum(np.abs(q.conj().T @ y) ** 2))

    best = (np.inf, 0.0, 0.0)
    for fr in rate_grid:
        for td in tip_grid:
            r = resid(fr, td)
            if r < best[0]:
                best = (r, float(fr), float(td))
    # Octave check: a sub-multiple of the true rate fits nearly as well (its dictionary is richer), so prefer the
    # highest multiple whose fit is within ``octave_tol`` of the best (pitch-detection practice).
    r0, f0 = best[0], best[1]
    for m in (2, 3, 4):
        fm = f0 * m
        if fm > float(rate_grid[-1]) + 1e-9:
            break
        rm = min((resid(fm, td * m if td * m <= tip_grid[-1] else td), td * m) for td in tip_grid)
        if rm[0] <= r0 * octave_tol + 1e-4:
            best = (rm[0], float(fm), float(min(rm[1], tip_grid[-1])))
    if refine:
        step = float(rate_grid[1] - rate_grid[0]) if len(rate_grid) > 1 else 0.5
        for fr in np.arange(best[1] - step, best[1] + step, step / 5):
            if fr <= 0:
                continue
            r = resid(fr, best[2])
            if r < best[0]:
                best = (r, float(fr), best[2])
    return best[1], best[2], 1.0 - best[0]


def analyse(samples: np.ndarray, times: np.ndarray, wavelength: float, *, nfft: int = 128,
            band_hz=(1000.0, 4000.0), floor_hz: float = 8000.0, flag_db: float = 6.0, rel_flag_db: float = -36.0,
            rate_grid=np.arange(20.0, 250.0, 0.5), tip_grid=np.arange(300.0, 3600.0, 100.0),
            n_blades: int = 2) -> RotorEstimate:
    """Rotor flag, tip Doppler and rotor rate from per-symbol samples ``[n_slots, n_sym]``.

    The flag uses the per-slot body removal and the off-body band test; the rate uses :func:`fit_rotor_rate`.
    ``wavelength`` is kept for the interface: the rate fit works in Doppler and needs no blade length."""
    x = remove_body(samples)
    body = float(np.mean(np.abs(samples) ** 2)) + 1e-30
    n_sym = x.shape[1]
    w = np.hanning(n_sym)
    S = np.abs(np.fft.fftshift(np.fft.fft(x * w, nfft, axis=1), axes=1)) ** 2
    spec = S.mean(0)
    f = np.fft.fftshift(np.fft.fftfreq(nfft, T_SYM))
    af = np.abs(f)
    floor = float(np.median(spec[af >= floor_hz])) + 1e-30
    band = (af >= band_hz[0]) & (af <= band_hz[1])
    off_db = 10 * np.log10(spec[band].mean() / floor)
    rel_db = 10 * np.log10(spec[band].mean() / n_sym / body)
    flag = off_db >= flag_db and rel_db >= rel_flag_db
    rate, tip, best = 0.0, 0.0, 0.0
    if flag:
        rate, tip, best = fit_rotor_rate(samples, times, n_blades=n_blades, rate_grid=rate_grid, tip_grid=tip_grid)
    return RotorEstimate(bool(flag), float(off_db), float(rel_db), tip, rate, best)
