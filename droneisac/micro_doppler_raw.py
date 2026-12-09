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
3. **rotor rate and tip Doppler** by a matched filter over every sample of every slot: blade tips on a circle
   give the phase ``2 pi a cos(2 pi f t + phi) / lambda``; the dense-then-sparse sampling (within slots,
   between slots) removes the 400 Hz aliasing that slot-rate samples alone have.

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


def analyse(samples: np.ndarray, times: np.ndarray, wavelength: float, *, nfft: int = 128,
            band_hz=(1000.0, 4000.0), floor_hz: float = 8000.0, flag_db: float = 6.0, rel_flag_db: float = -36.0,
            rate_grid=np.arange(20.0, 250.0, 1.0), tip_grid=np.arange(400.0, 3200.0, 100.0),
            n_blades: int = 2) -> RotorEstimate:
    """Rotor flag, tip Doppler and rotor rate from per-symbol samples ``[n_slots, n_sym]``.

    The rate fit models ``n_blades`` tips on one circle, ``sum_b exp(j 2 pi a cos(2 pi f t + phi + 2 pi b / n)
    / lambda)``, over a grid of rate ``f`` and tip Doppler ``2 pi a f / lambda``; the best match over a grid of
    phases wins. A two-blade rotor repeats every half turn, so the blade-pass rate is a strong rival."""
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
        t = times.ravel()
        y = x.ravel()
        y = y / max(np.linalg.norm(y), 1e-30)
        phis = np.linspace(0, 2 * np.pi / n_blades, 12, endpoint=False)
        for fr in rate_grid:
            th = 2 * np.pi * fr * t[None, :] + phis[:, None]                  # [phi, samples]
            for td in tip_grid:
                a = wavelength * td / (2 * np.pi * fr)
                m = sum(np.exp(2j * np.pi * a / wavelength * np.cos(th + 2 * np.pi * b / n_blades)) for b in range(n_blades))
                m = m - m.mean(axis=1, keepdims=True)
                v = np.abs(m @ y.conj()) / np.maximum(np.linalg.norm(m, axis=1), 1e-30)
                if v.max() > best:
                    rate, tip, best = float(fr), float(td), float(v.max())
    return RotorEstimate(bool(flag), float(off_db), float(rel_db), tip, rate, best)
