"""Sensing channel synthesis for one link (monostatic or bistatic).

Output is the least-squares channel estimate on the sensing comb, the same
quantity a real gNB produces after dividing received REs by the known
reference symbols:  H[antenna, slow_time, subcarrier]  (complex64).

Model per CPI:
  H = sum_targets  a_rx(u) * s(m) * exp(-j 2 pi f_k p_c(m) / c)   (moving targets)
    + static clutter + direct path (bistatic) + self-interference (monostatic)
    + wind-blown clutter (trees) + thermal noise
  s(m) is the coherent sum of every scatterer of the target, so body Doppler
  and rotor / wing micro-Doppler come out of the geometry. The subcarrier
  phase uses the target centre (narrow-band over a target smaller than a
  range bin). Bistatic links then get a timing offset and a CFO.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from . import backend as B
from .config import C, Link, NRConfig


@dataclass
class Clutter:
    static_pos: np.ndarray            # (N,3)
    static_rcs: np.ndarray            # (N,)
    tree_pos: np.ndarray              # (T,3)
    tree_rcs: np.ndarray              # (T,)
    tree_spread: float = 0.25         # relative amplitude of wind motion
    _cache: dict = field(default_factory=dict)


def make_clutter(rng: np.random.Generator, center=(300.0, 170.0), radius=(60.0, 1400.0),
                 n_static=80, n_tree=25) -> Clutter:
    def ring(n, zmax):
        r = rng.uniform(*radius, n)
        a = rng.uniform(0, 2 * np.pi, n)
        return np.stack([center[0] + r * np.cos(a), center[1] + r * np.sin(a),
                         rng.uniform(0, zmax, n)], -1)

    return Clutter(ring(n_static, 30.0), 10 ** (rng.normal(10, 8, n_static) / 10),
                   ring(n_tree, 12.0), 10 ** (rng.normal(0, 5, n_tree) / 10))


def _wind(rng, t, n, spread, fmax=4.0, n_tones=4):
    """Wind-blown foliage: band-limited (< fmax Hz) complex modulation."""
    f = rng.uniform(0.2, fmax, (n, n_tones, 1))
    ph = rng.uniform(0, 2 * np.pi, (n, n_tones, 1))
    a = rng.rayleigh(1.0, (n, n_tones, 1)) * np.exp(1j * rng.uniform(0, 2 * np.pi, (n, n_tones, 1)))
    m = (a * np.cos(2 * np.pi * f * t[None, None, :] + ph)).sum(1) / np.sqrt(n_tones)
    return spread * m


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def _amp_scale(cfg: NRConfig, link: Link, pos_c: np.ndarray) -> float:
    """sqrt of radar-equation power per RE for a unit (1 m^2) RCS at pos_c."""
    lam = cfg.wavelength
    dt = pos_c - link.tx.pos
    dr = pos_c - link.rx.pos
    rt, rr = np.linalg.norm(dt), np.linalg.norm(dr)
    gt = link.tx_gain(dt / rt)[0]
    gr = link.rx.element_gain(dr / rr)[0]
    p = link.tx.p_re_w(cfg) * gt * gr * lam ** 2 / ((4 * np.pi) ** 3 * rt ** 2 * rr ** 2)
    return float(np.sqrt(p))


def path_length(link: Link, pos: np.ndarray) -> np.ndarray:
    return np.linalg.norm(pos - link.tx.pos, axis=-1) + np.linalg.norm(pos - link.rx.pos, axis=-1)


def _static_component(cfg: NRConfig, link: Link, clutter: Clutter):
    """(A, K) complex64: static clutter + direct path + self-interference."""
    key = (link.name, None if link.tx_beam is None else
           (link.tx_beam.az_deg, link.tx_beam.el_deg, link.tx_beam.hpbw_az_deg, link.tx_beam.hpbw_el_deg))
    if key in clutter._cache:
        return clutter._cache[key]
    xp = B.xp()
    k = np.arange(cfg.n_sc) * cfg.delta_f
    lam = cfg.wavelength
    comps_amp, comps_path, comps_u = [], [], []
    for p, s in zip(clutter.static_pos, clutter.static_rcs):
        comps_amp.append(_amp_scale(cfg, link, p) * np.sqrt(s))
        comps_path.append(path_length(link, p[None])[0])
        comps_u.append(_unit(p - link.rx.pos))
    if not link.monostatic:
        L = link.baseline
        u = _unit(link.tx.pos - link.rx.pos)
        g = link.tx.tx_gain(-u)[0] * link.rx.element_gain(u)[0]
        a = np.sqrt(link.tx.p_re_w(cfg) * g * lam ** 2 / (4 * np.pi * L) ** 2)
        comps_amp.append(a)
        comps_path.append(L)
        comps_u.append(u)
    if comps_amp:
        amp = np.asarray(comps_amp)
        path = np.asarray(comps_path)
        U = np.stack(comps_u)
        st = link.rx.steering(U)                                      # (N, A)
        ph = np.exp(-2j * np.pi * (cfg.fc * path / C))                # carrier phase
        rng_ph = np.exp(-2j * np.pi * np.outer(path / C, k))          # (N, K)
        S = (st * (amp * ph)[:, None]).T @ rng_ph                     # (A, K)
    else:                                                             # empty scene (no clutter)
        S = np.zeros((link.rx.array.n, cfg.n_sc), complex)
    si = None
    if link.monostatic:
        a_si = np.sqrt(link.tx.p_re_w(cfg) * 10 ** (-link.si_isolation_db / 10))
        d_si = max(link.baseline, 3.0)    # access RU -> sensing RU leakage path
        si = a_si * np.exp(-2j * np.pi * np.outer(np.ones(link.rx.array.n), k * d_si / C))
    out = (xp.asarray(S, dtype=xp.complex64), None if si is None else xp.asarray(si, dtype=xp.complex64))
    clutter._cache[key] = out
    return out


def simulate_cpi(cfg: NRConfig, link: Link, targets, clutter: Clutter, t0: float,
                 rng: np.random.Generator):
    """Return H (A, M, K) on the current backend plus per-target truth."""
    xp = B.xp()
    A, M, K = link.rx.array.n, cfg.n_slow, cfg.n_sc
    t = t0 + np.arange(M) * cfg.pri
    k = xp.asarray(np.arange(K) * cfg.delta_f, dtype=xp.float32)
    lam = cfg.wavelength
    H = xp.zeros((A, M, K), dtype=xp.complex64)
    truth = []

    for tg in targets:
        pos_s, amp_s = tg.scatterers(t, lam, rng)                    # (S,M,3),(S,)
        pc = tg.position(t)                                          # (M,3)
        pmid = pc[M // 2]
        scale = _amp_scale(cfg, link, pmid)
        lpf = getattr(tg, "link_power_factor", None)                 # optional Rel-19 large-scale target channel
        if lpf is not None:
            scale *= np.sqrt(lpf(link, pmid))
        path_s = path_length(link, pos_s)                            # (S,M)
        s_m = (amp_s[:, None] * np.exp(-2j * np.pi * cfg.fc * path_s / C)).sum(0) * scale
        path_c = path_length(link, pc)                               # (M,)
        u = _unit(pmid - link.rx.pos)
        st = xp.asarray(link.rx.steering(u)[0], dtype=xp.complex64)   # (A,)
        rph = xp.exp(-2j * np.pi * xp.asarray(path_c / C, dtype=xp.float32)[:, None] * k[None, :])
        H += st[:, None, None] * (xp.asarray(s_m, dtype=xp.complex64)[:, None] * rph)[None]
        v = tg.velocity(t[M // 2])[0]
        utx = _unit(pmid - link.tx.pos)
        truth.append({"tid": tg.tid, "name": tg.spec.name, "pos": pmid, "path": float(path_c[M // 2]),
                      "path_rate": float((utx + u) @ v), "u": u, "snr_re_db":
                      10 * np.log10(scale ** 2 * np.mean(amp_s ** 2) * len(amp_s) / cfg.noise_per_re_w)})

    # static clutter, direct path and self-interference
    S, si = _static_component(cfg, link, clutter)
    H += S[:, None, :]
    if si is not None:
        jit = 1 + link.si_jitter * (rng.standard_normal(M) + 1j * rng.standard_normal(M)) / np.sqrt(2)
        H += si[:, None, :] * xp.asarray(jit, dtype=xp.complex64)[None, :, None]

    # wind-blown clutter: slow random modulation (few Hz of Doppler spread)
    if len(clutter.tree_pos):
        T = len(clutter.tree_pos)
        mod = 1 + _wind(rng, t, T, clutter.tree_spread)
        amp = np.array([_amp_scale(cfg, link, p) * np.sqrt(s) for p, s in zip(clutter.tree_pos, clutter.tree_rcs)])
        path = path_length(link, clutter.tree_pos)
        U = _unit(clutter.tree_pos - link.rx.pos)
        st = xp.asarray(link.rx.steering(U), dtype=xp.complex64)                    # (T,A)
        sm = xp.asarray(amp[:, None] * np.exp(-2j * np.pi * cfg.fc * path / C)[:, None] * mod,
                        dtype=xp.complex64)                                         # (T,M)
        rph = xp.exp(-2j * np.pi * xp.asarray(path / C, dtype=xp.float32)[:, None] * k[None, :])  # (T,K)
        # H[a,m,k] += sum_t st[t,a] sm[t,m] rph[t,k]
        W = (st[:, :, None] * sm[:, None, :]).reshape(T, A * M)                     # (T, A*M)
        H += (W.T @ rph.astype(xp.complex64)).reshape(A, M, K)

    # bistatic clock impairments
    if not link.monostatic and (link.timing_offset_ns or link.cfo_hz):
        tau = link.timing_offset_ns * 1e-9
        H *= xp.exp(-2j * np.pi * k * tau).astype(xp.complex64)[None, None, :]
        H *= xp.asarray(np.exp(2j * np.pi * link.cfo_hz * (t - t0)), dtype=xp.complex64)[None, :, None]

    # thermal noise (per RE, after LS with unit-modulus reference symbols)
    sig = np.sqrt(cfg.noise_per_re_w / 2)
    H += (B.randn(H.shape) + 1j * B.randn(H.shape)).astype(xp.complex64) * sig
    return H, truth


def simulate_burst(cfg: NRConfig, link: Link, targets, clutter: Clutter, t0: float, path_gate: float,
                   u_gate: np.ndarray, rng: np.random.Generator, n: int | None = None) -> np.ndarray:
    """Range-gated, beamformed slow-time signal for micro-Doppler.

    Equivalent to running the matched filter over all K subcarriers and A
    antennas at one range bin and one beam, on ``n`` consecutive OFDM symbols.
    """
    n = n or cfg.burst_len
    t = t0 + np.arange(n) * cfg.t_sym
    lam = cfg.wavelength
    K, A = cfg.n_sc, link.rx.array.n
    bin_ = cfg.path_bin
    a_g = link.rx.steering(u_gate)[0]

    def gate_gain(path, u):
        d = abs(path - path_gate) / bin_
        rg = 0.5 * (1 + np.cos(np.pi * min(d, 2.0) / 2.0)) if d < 2.0 else 0.0
        bg = abs(np.vdot(a_g, link.rx.steering(u)[0])) / A
        return rg * bg

    y = np.zeros(n, complex)
    for tg in targets:
        pc = tg.position(t)
        pmid = pc[n // 2]
        u = _unit(pmid - link.rx.pos)
        g = gate_gain(path_length(link, pmid[None])[0], u)
        if g < 1e-3:
            continue
        pos_s, amp_s = tg.scatterers(t, lam, rng)
        s_m = (amp_s[:, None] * np.exp(-2j * np.pi * cfg.fc * path_length(link, pos_s) / C)).sum(0)
        lpf = getattr(tg, "link_power_factor", None)
        y += K * A * g * _amp_scale(cfg, link, pmid) * (np.sqrt(lpf(link, pmid)) if lpf is not None else 1.0) * s_m
    # clutter falling in the same gate (static + trees)
    for p, s in zip(clutter.static_pos, clutter.static_rcs):
        g = gate_gain(path_length(link, p[None])[0], _unit(p - link.rx.pos))
        if g > 1e-3:
            y += K * A * g * _amp_scale(cfg, link, p) * np.sqrt(s) * np.exp(1j * rng.uniform(0, 2 * np.pi))
    for p, s in zip(clutter.tree_pos, clutter.tree_rcs):
        g = gate_gain(path_length(link, p[None])[0], _unit(p - link.rx.pos))
        if g > 1e-3:
            y += K * A * g * _amp_scale(cfg, link, p) * np.sqrt(s) * (1 + _wind(rng, t, 1, clutter.tree_spread)[0])
    noise = np.sqrt(cfg.noise_per_re_w * K * A / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return y + noise
