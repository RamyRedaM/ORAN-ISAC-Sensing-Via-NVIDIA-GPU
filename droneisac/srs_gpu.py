"""One CPI of the uplink SRS chain on any array backend: NumPy on CPU, CuPy on an NVIDIA GPU.

The same arithmetic as :mod:`droneisac.srs_sensing` (direct-path alignment per receive chain,
Hann-weighted clutter band, static spatial null, range-Doppler map, cell-averaging CFAR), written
against ``xp`` so the whole map stays on the device. :func:`rd_map_xp` is what
``scripts/gpu_rd_benchmark.py`` times against the NVIDIA ISAC SDK's own range-Doppler kernel, and
``tests/test_srs_gpu.py`` checks it against the NumPy reference cell by cell.

Batches of CPIs (several UEs, or consecutive CPIs of one UE) go through in one call:
``H [B, A, S, K]``.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .srs_sensing import C, SrsDetectionConfig, doppler_band_basis


def _xp_of(a):
    try:
        import cupy as cp  # type: ignore
        if isinstance(a, cp.ndarray):
            return cp
    except ImportError:
        pass
    return np


def _fft(xp):
    """scipy.fft with all cores on CPU (NumPy's FFT is single-threaded), cupy.fft (cuFFT) on GPU."""
    if xp is np:
        import scipy.fft as sf
        from functools import partial

        class _F:
            ifft = staticmethod(partial(sf.ifft, workers=-1))
            fft = staticmethod(partial(sf.fft, workers=-1))
            fftshift = staticmethod(sf.fftshift)
        return _F
    return xp.fft


def _ndimage(xp):
    if xp is np:
        import scipy.ndimage as ndi
        return ndi
    import cupyx.scipy.ndimage as ndi  # type: ignore
    return ndi


@lru_cache(maxsize=16)
def _band_operator(S: int, half_width: float):
    """Hann-weighted least-squares band removal as one [S, S] matrix: H - Q (Q^H W Q)^-1 Q^H W H."""
    Q = doppler_band_basis(S, half_width)
    w = np.hanning(S + 2)[1:-1]
    G = Q.conj().T @ (w[:, None] * Q)
    M = np.eye(S) - Q @ np.linalg.solve(G, Q.conj().T * w[None, :])
    return M.astype(np.complex64)


def align_xp(H, tone_spacing_hz: float, search_m: float = 60.0):
    """Per-chain direct-path alignment of ``H [B, A, S, K]`` (sub-bin delay, per-chain phase)."""
    xp = _xp_of(H)
    B, A, S, K = H.shape
    nfft = 8 * K
    prof = _fft(xp).ifft(H, n=nfft, axis=-1)
    pw = (xp.abs(prof) ** 2).sum(axis=1)                             # [B, S, nfft]
    span = int(search_m / (C / (nfft * tone_spacing_hz))) + 1
    win = xp.concatenate([pw[..., :span], pw[..., -span:]], axis=-1)
    idx = xp.argmax(win, axis=-1)
    a = xp.sqrt(win)
    n = win.shape[-1]
    take = lambda j: xp.take_along_axis(a, xp.clip(j, 0, n - 1)[..., None], axis=-1)[..., 0]  # noqa: E731
    lo, mid, hi = take(idx - 1), take(idx), take(idx + 1)
    den = lo - 2 * mid + hi
    frac = xp.where(xp.abs(den) > 1e-30, 0.5 * (lo - hi) / xp.where(den == 0, 1, den), 0.0)
    frac = xp.clip(frac, -0.5, 0.5)
    bins = xp.where(idx < span, idx, idx - 2 * span) + frac
    tau = bins / (nfft * tone_spacing_hz)                            # [B, S]
    k = xp.arange(K)
    ramp = xp.exp(2j * np.pi * tone_spacing_hz * tau[..., None] * k).astype(xp.complex64)  # [B, S, K]
    Ha = H * ramp[:, None, :, :]
    ref = Ha.sum(axis=-1)                                            # [B, A, S]
    u = ref / xp.maximum(xp.abs(ref), 1e-30)
    keep = xp.exp(1j * xp.angle((u * xp.conj(u[:, :1])).mean(axis=-1)))   # [B, A]
    return Ha * (xp.conj(u) * keep[..., None])[..., None].astype(xp.complex64)


def rd_map_xp(H, *, tone_spacing_hz: float, slot_rate_hz: float, wavelength_m: float,
              cfg: SrsDetectionConfig | None = None, align: bool = True, detect: bool = True,
              extras: dict | None = None):
    """One map per CPI of ``H [B, A, S, K]``: returns ``(P [B, n_doppler, n_range], hits or None)``.

    Steps: per-chain alignment, Hann-weighted clutter band, rank-1 static spatial null, range FFT
    (Hann, kept to ``cfg.max_excess_m``), Doppler FFT (Hann), power summed over antennas, CA-CFAR
    with the SDK's extents and the notch rows left out of training.
    """
    cfg = cfg or SrsDetectionConfig()
    xp = _xp_of(H)
    H = H.astype(xp.complex64)
    B, A, S, K = H.shape
    if align and cfg.align:
        H = align_xp(H, tone_spacing_hz)
    static = H.mean(axis=2)                                          # [B, A, K] before clutter removal
    if cfg.clutter_band_hz:
        M = xp.asarray(_band_operator(S, cfg.clutter_band_hz / slot_rate_hz))
        H = M @ H                                                    # [S, S] @ [B, A, S, K]
    H_pre_null = H
    if cfg.spatial_null_rank:
        R = static @ xp.conj(static.transpose(0, 2, 1))              # [B, A, A]
        _, V = xp.linalg.eigh(R)
        U = V[..., A - cfg.spatial_null_rank:]
        Pn = xp.eye(A, dtype=xp.complex64)[None] - U @ xp.conj(U.transpose(0, 2, 1))
        H = (Pn.astype(xp.complex64) @ H.reshape(B, A, S * K)).reshape(B, A, S, K)
    nd = int(2 ** np.ceil(np.log2(K * cfg.oversample_delay)))
    nf = int(2 ** np.ceil(np.log2(S * cfg.oversample_doppler)))
    wk = xp.asarray(np.hanning(K), dtype=xp.float32)
    ws = xp.asarray(np.hanning(S), dtype=xp.float32)
    bin_m = C / (nd * tone_spacing_hz)
    Rn = int(min(nd, np.ceil(cfg.max_excess_m / bin_m) + 1))
    F = _fft(xp)
    X = F.ifft(H * wk, n=nd, axis=-1)[..., :Rn]
    X = F.fftshift(F.fft(X * ws[:, None], n=nf, axis=2), axes=2)
    P = (xp.abs(X) ** 2).sum(axis=1)                                 # [B, nf, Rn]
    if extras is not None:                                           # cube before the null, for DoA
        if cfg.spatial_null_rank:
            Xd = F.ifft(H_pre_null * wk, n=nd, axis=-1)[..., :Rn]
            extras["cube"] = F.fftshift(F.fft(Xd * ws[:, None], n=nf, axis=2), axes=2)
        else:
            extras["cube"] = X
        extras["bin_m"] = bin_m
        extras["rate_mps"] = -((np.arange(nf) - nf // 2) * slot_rate_hz / nf) * wavelength_m
    if not detect:
        return P, None
    fd = (np.arange(nf) - nf // 2) * slot_rate_hz / nf
    rate = -fd * wavelength_m
    dv, dm = abs(rate[1] - rate[0]), bin_m
    gd, gr = int(np.ceil(cfg.guard_mps_m[0] / dv)), int(np.ceil(cfg.guard_mps_m[1] / dm))
    td = max(min(int(np.ceil(cfg.train_mps_m[0] / dv)), nf // 2 - 1), gd + 1)
    tr = max(min(int(np.ceil(cfg.train_mps_m[1] / dm)), Rn // 2 - 1), gr + 1)
    ndi = _ndimage(xp)
    w = xp.ones((nf, Rn), dtype=xp.float32)
    notch = np.abs(rate) <= (cfg.clutter_band_hz or 0.0) * wavelength_m
    if cfg.clutter_band_hz and notch.any():
        w[xp.asarray(notch)] = 0.0

    def box(x, hd, hr):
        y = ndi.uniform_filter1d(x, 2 * hd + 1, axis=-2, mode="wrap") * (2 * hd + 1)
        return ndi.uniform_filter1d(y, 2 * hr + 1, axis=-1, mode="nearest") * (2 * hr + 1)

    Pf = P.astype(xp.float32)
    n_full = (2 * td + 1) * (2 * tr + 1) - (2 * gd + 1) * (2 * gr + 1)
    n_train = xp.maximum(box(w, td, tr) - box(w, gd, gr), 1.0)
    noise = (box(Pf * w, td, tr) - box(Pf * w, gd, gr)) / n_train
    alpha = n_full * (cfg.pfa ** (-1.0 / n_full) - 1.0)
    hits = Pf > alpha * noise
    if cfg.clutter_band_hz and notch.any():
        hits[:, xp.asarray(notch), :] = False
    if extras is not None:
        extras["noise"] = noise
    return P, hits


def _noise_sampler(shape_ask, *, tone_spacing_hz, slot_rate_hz, wavelength_m, cfg):
    """Track-before-detect calibration (v0.14.0): CFAR-normalised maps of white noise streamed with the data's CPI
    length and hop through :func:`rd_map_xp` (no alignment and no spatial null: the antenna number is matched to the
    data's spread instead, see :mod:`droneisac.tbd`)."""
    import dataclasses
    ncfg = dataclasses.replace(cfg, spatial_null_rank=0)
    _, S, K = shape_ask

    def sampler(rng, n_ant=None):
        a = n_ant or shape_ask[0]
        hop = max(1, min(cfg.hop_slots, S))

        def white(n):
            return ((rng.standard_normal((1, a, n, K)) + 1j * rng.standard_normal((1, a, n, K))) / np.sqrt(2)).astype(np.complex64)
        buf = white(S)
        while True:
            ex = {}
            P, _ = rd_map_xp(buf, tone_spacing_hz=tone_spacing_hz, slot_rate_hz=slot_rate_hz, wavelength_m=wavelength_m,
                             cfg=ncfg, align=False, extras=ex)
            z = np.asarray(P[0]) / np.maximum(np.asarray(ex["noise"][0]), 1e-30)
            z[:, np.arange(z.shape[1]) * ex["bin_m"] < cfg.min_excess_m] = 0.0
            yield z
            buf = np.concatenate([buf[:, :, hop:], white(hop)], axis=2)
    return sampler


def detect_batch(H, t_center, *, tone_spacing_hz: float, slot_rate_hz: float, wavelength_m: float,
                 cfg: SrsDetectionConfig | None = None, arrays: list | None = None, tbds: list | None = None):
    """One CPI each of ``B`` links, ``H [B, A, S, K]`` (NumPy or CuPy): the map and CFAR on the
    device in one batch, then peaks, grouping and DoA on the host from a few kB per link.

    Returns ``(detections per link, power maps on the host, axes)``, the same detections
    :func:`droneisac.srs_sensing.detect_cpis` gives for each link's CPI. ``tbds``: optional
    :class:`droneisac.tbd.LinkTbd` per link (None entries allowed); their declarations come back with ``tbd=True``.
    """
    from scipy import ndimage as ndi_cpu
    from .srs_sensing import RdAxes, SrsDetection, azimuth_ambiguous, bartlett_azimuth, bartlett_elevation, merge_lines
    cfg = cfg or SrsDetectionConfig()
    if cfg.migration != "none":
        raise NotImplementedError("the migration search (item 8.1) runs in detect_cpis and detect_pusch, not in the batched path")
    xp = _xp_of(H)
    ex: dict = {}
    P, hits = rd_map_xp(H, tone_spacing_hz=tone_spacing_hz, slot_rate_hz=slot_rate_hz, wavelength_m=wavelength_m,
                        cfg=cfg, extras=ex)
    to_host = (lambda a: a.get()) if xp is not np else (lambda a: a)
    P_h, hit_h, noise_h = to_host(P), to_host(hits), to_host(ex["noise"])
    rate = ex["rate_mps"]
    excess = np.arange(P_h.shape[-1]) * ex["bin_m"]
    hit_h[:, :, excess < cfg.min_excess_m] = False
    out = []
    for b in range(P_h.shape[0]):
        Pb = P_h[b]
        mx = ndi_cpu.maximum_filter(Pb, size=(3, 3), mode="nearest")
        cand = sorted(np.argwhere(hit_h[b] & (Pb >= mx)), key=lambda ij: -Pb[ij[0], ij[1]])
        kept = []
        for i, j in cand:
            if all(abs(excess[j] - excess[jj]) > cfg.group_mps_m[1] or abs(rate[i] - rate[ii]) > cfg.group_mps_m[0]
                   for ii, jj in kept):
                kept.append((i, j))
        if cfg.same_path_floor_db is not None and kept:            # v0.11.2 option, as in srs_sensing.detect_cpis
            lim = 10 ** (-cfg.same_path_floor_db / 10)
            kept = [(i, j) for i, j in kept
                    if not any(abs(excess[j] - excess[jj]) <= cfg.group_mps_m[1] and Pb[i, j] < lim * Pb[ii, jj]
                               for ii, jj in kept)]
        arr = tuple(arrays[b]) if arrays else (2, 2, 0.145, 0.0)
        n_rows, n_cols, dh, yaw = arr[:4]
        dv = arr[4] if len(arr) > 4 else None          # row spacing: elevation only when it is given
        dets = []
        md = {}
        if kept:
            idx_i = np.array([k[0] for k in kept])
            idx_j = np.array([k[1] for k in kept])
            snaps = to_host(ex["cube"][b][:, xp.asarray(idx_i), xp.asarray(idx_j)])     # [A, n]
            col = {k: n for n, k in enumerate(kept)}
            md = merge_lines(kept, excess, lambda i, j: snaps[:, col[(i, j)]], cfg)   # v0.14.0, item 6.1
            for (i, j), lines in md.items():
                n = col[(i, j)]
                az = bartlett_azimuth(snaps[:, n], n_rows, n_cols, dh, wavelength_m, yaw) if n_cols > 1 else float("nan")
                det = SrsDetection(float(t_center), float(excess[j]), float(rate[i]),
                                   float(10 * np.log10(Pb[i, j] / max(noise_h[b][i, j], 1e-30))), az,
                                   azimuth_ambiguous(dh, wavelength_m),
                                   md_rates_mps=tuple(float(rate[ii]) for ii, _ in lines),
                                   md_rel_db=tuple(float(10 * np.log10(Pb[ii, jj] / Pb[i, j])) for ii, jj in lines))
                if dv is not None and n_rows > 1:
                    det.el_sf = bartlett_elevation(snaps[:, n], n_rows, n_cols, dh, dv, wavelength_m)
                    det.el_ambiguous = azimuth_ambiguous(dv, wavelength_m)
                dets.append(det)
        tb = tbds[b] if tbds else None
        if tb is not None:                                              # v0.14.0, item 6.5
            z = Pb / np.maximum(noise_h[b], 1e-30)
            z[:, excess < cfg.min_excess_m] = 0.0
            used = list(kept) + ([ln for k in md for ln in md[k]] if kept else [])
            notch = np.abs(rate) <= (cfg.clutter_band_hz or 0.0) * wavelength_m if cfg.clutter_band_hz else None
            shp = (int(H.shape[1]), int(H.shape[2]), int(H.shape[3]))
            smp = _noise_sampler(shp, tone_spacing_hz=tone_spacing_hz, slot_rate_hz=slot_rate_hz,
                                 wavelength_m=wavelength_m, cfg=cfg)
            skey = ("srs_gpu", shp, float(tone_spacing_hz), float(slot_rate_hz), float(wavelength_m), cfg.clutter_band_hz,
                    cfg.oversample_delay, cfg.oversample_doppler, cfg.max_excess_m, cfg.guard_mps_m, cfg.train_mps_m, cfg.pfa)
            decl = tb.update(z, rate, excess, float(t_center), dt=cfg.hop_slots / slot_rate_hz, cfar_cells=used,
                             notch=notch, sampler=smp, sampler_key=skey, n_max=int(H.shape[1]))
            if decl:
                ii = np.array([d_[0] for d_ in decl])
                jj = np.array([d_[1] for d_ in decl])
                sn = to_host(ex["cube"][b][:, xp.asarray(ii), xp.asarray(jj)])
                for n, (i, j, _) in enumerate(decl):
                    az = bartlett_azimuth(sn[:, n], n_rows, n_cols, dh, wavelength_m, yaw) if n_cols > 1 else float("nan")
                    det = SrsDetection(float(t_center), float(excess[j]), float(rate[i]),
                                       float(10 * np.log10(max(z[i, j], 1e-30))), az, azimuth_ambiguous(dh, wavelength_m),
                                       tbd=True)
                    if dv is not None and n_rows > 1:
                        det.el_sf = bartlett_elevation(sn[:, n], n_rows, n_cols, dh, dv, wavelength_m)
                        det.el_ambiguous = azimuth_ambiguous(dv, wavelength_m)
                    dets.append(det)
        out.append(dets)
    return out, P_h, RdAxes(excess_m=excess, rate_mps=rate)
