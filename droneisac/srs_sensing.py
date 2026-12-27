"""Uplink SRS bistatic sensing: UE-transmitted SRS heard by a gNB array.

This is the sensing mode of NVIDIA's over-the-air ``aerial-isac-srs-iq`` dataset, added
next to the downlink monostatic/multistatic chain of :mod:`droneisac.processing`:

* the illuminator is a UE (or a CPE / fixed sounder) sending periodic SRS
  (400 per second in the dataset, comb 2, 1632 pilot tones over 100 MHz);
* the receiver is an ordinary gNB with a small array (2x2 or 1x4);
* the sensing input is the least-squares comb CSI ``H [antenna, slot, tone]``.

Processing chain (NumPy, or CuPy through :mod:`droneisac.backend` when ``gpu=True``)::

    align_to_direct_path   remove the UE timing advance and the common oscillator phase per slot
    doppler_band_stop      remove every slow-time component within +/- band_hz of zero Doppler
    spatial_null           project out the static channel's strongest spatial signatures
    range_doppler          delay IFFT over tones, Doppler FFT over slots, power summed over antennas
    cfar                   2-D cell-averaging CFAR
    detections             excess bistatic path, bistatic range rate, azimuth

The band stop and the spatial null follow the clutter-suppression stages that the
``aerial-isac-sdk`` documents for measured captures (``clutter_band_hz`` and
``static_spatial_null_rank`` in its ``detection.json``); the implementation here is
independent and NumPy-only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

C = 299_792_458.0


# --------------------------------------------------------------------------- configuration
@dataclass
class SrsDetectionConfig:
    """Detection settings; defaults mirror the SDK's OTA ``detection.json``."""

    clutter_band_hz: float = 0.78        # half-width of the removed zero-Doppler band
    spatial_null_rank: int = 1           # static spatial signatures projected out
    cpi_slots: int = 128                 # slots per coherent processing interval
    hop_slots: int = 128                 # slots between CPI starts (0.32 s at 400 Hz)
    oversample_delay: int = 2
    oversample_doppler: int = 2
    pfa: float = 1e-10
    # Extents are (rate m/s, path m), in the order of the SDK's --guard-extent MPS M flags and of
    # its examples/ota/detection.json (fixed in v0.6.0: v0.3 to v0.5 read them as (m, m/s)).
    guard_mps_m: tuple = (0.77, 0.0)     # CFAR guard extent
    train_mps_m: tuple = (3.1, 48.9)     # CFAR training extent: +-3.1 m/s, +-48.9 m
    group_mps_m: tuple = (0.77, 6.1)     # peaks closer than this in both are one detection
    min_excess_m: float = 1.0            # ignore the direct path's own cell
    max_excess_m: float = 300.0
    align: bool = True
    align_per_chain: bool = True         # reference each receive chain to its own direct path
    align_smooth_slots: int = 0          # low-pass the direct-path reference (0: off); 16-32 for multi-target scenes
    same_path_floor_db: float | None = None  # v0.11.2, off by default: drop a peak more than this many dB below a
                                         # stronger peak at the same path (rotor lines spread over the rate axis)
    # v0.14.0 (Tier 6 item 6.1): micro-Doppler-aware detection, on by default. A weaker peak within
    # ``md_path_m`` of a stronger peak's path whose antenna snapshot points the same way (normalised correlation at
    # least ``md_corr_min``) is a rotor or limb line of that target: it is merged into the stronger detection,
    # which keeps the lines' rates and relative powers as its micro-Doppler signature. None: off (v0.13.0).
    md_path_m: float | None = 1.6
    md_corr_min: float = 0.8
    # Tier 8 item 8.1: "search" compensates range walk (keystone) and Doppler migration (path acceleration) inside
    # the CPI and resolves the Doppler fold from the walk (droneisac.range_migration). "none": off, results unchanged.
    migration: str = "none"
    migration_max_rate_mps: float = 35.0     # largest unfolded path rate searched
    migration_max_accel_mps2: float = 60.0   # largest path acceleration searched


@dataclass
class SrsDetection:
    t_s: float
    excess_path_m: float
    rate_mps: float
    snr_db: float
    az_deg: float = float("nan")
    az_ambiguous: bool = False
    el_sf: float = float("nan")          # sin(elevation) seen by the array's rows, principal value (v0.11.0)
    el_ambiguous: bool = False
    md_rates_mps: tuple = ()             # merged micro-Doppler lines: rate of each (v0.14.0)
    md_rel_db: tuple = ()                # their power relative to this detection (dB, <= 0)
    tbd: bool = False                    # declared by track-before-detect, not by CFAR (v0.14.0, item 6.5)
    accel_mps2: float = 0.0              # path acceleration of the focusing hypothesis (migration search, item 8.1)
    fold_alts: tuple = ()             # (rate m/s, power dB relative to this one) under other Doppler folds


# --------------------------------------------------------------------------- preprocessing
def _smooth_reference(ref: np.ndarray, w: int) -> np.ndarray:
    """Low-pass the direct-path reference ``ref [A, S]`` in slow time.

    The reference is the delay-zero tap, so a target within one range resolution cell of the
    direct path leaks into it and its Doppler would be imprinted on every static scatterer
    (ghosts at the clutter's ranges with the target's mirrored rate). Oscillator and chain
    drift are slow, a target's Doppler is not: the common carrier offset is taken out, the
    phasors are averaged over ``w`` slots, and the offset is put back.
    """
    A, S = ref.shape
    tot = ref.sum(axis=0)
    dphi = np.angle(np.sum(tot[1:] * np.conj(tot[:-1])))          # mean phase step per slot (CFO)
    rot = np.exp(1j * dphi * np.arange(S))
    r = ref * np.conj(rot)[None, :]
    k = np.ones(w) / w
    sm = np.stack([np.convolve(r[a].real, k, mode="same") + 1j * np.convolve(r[a].imag, k, mode="same")
                   for a in range(A)])
    edge = w // 2                                                  # keep the raw reference at the ends
    sm[:, :edge], sm[:, S - edge:] = r[:, :edge], r[:, S - edge:]
    return sm * rot[None, :]


def align_to_direct_path(H: np.ndarray, tone_spacing_hz: float, search_m: float = 60.0,
                         per_chain: bool = True, smooth_slots: int = 0):
    """Reference every slot to its own direct path.

    A UE's uplink timing advance and the UE-gNB oscillator offset move the whole
    channel from slot to slot. Both are common to every path, so they are removed by
    finding the direct (strongest early) path in each slot's delay profile, removing
    its delay as a linear phase over the tones and dividing by its common phase.
    After this the direct path sits at delay 0 and every echo at its excess path.

    With ``per_chain`` (default) the phase is taken per receive antenna rather than
    common to the array: each RF chain's own phase drift multiplies every path on that
    chain, so referencing each chain to its own direct path removes it, while the
    direct path's spatial signature (and so the angle of every echo relative to it)
    is kept by re-applying the slow-time mean of the per-chain reference. ``smooth_slots``
    low-passes the reference first (:func:`_smooth_reference`), which keeps a target close to
    the direct path from modulating the static clutter.
    Returns the aligned CSI and the per-slot delay that was removed (seconds).
    """
    A, S, K = H.shape
    nfft = 8 * K
    prof = np.fft.ifft(H, n=nfft, axis=-1)                  # (A,S,nfft)
    pw = (np.abs(prof) ** 2).sum(axis=0)                    # (S,nfft)
    span = int(search_m / (C / (nfft * tone_spacing_hz))) + 1
    win = np.concatenate([pw[:, :span], pw[:, -span:]], axis=1)
    idx = np.argmax(win, axis=1)
    # sub-bin peak (parabola through the peak and its neighbours, on amplitude): an integer bin
    # toggles between two neighbours when the direct path sits between them, and that jitter,
    # a linear phase over the tones that changes from slot to slot, modulates every echo
    rows = np.arange(win.shape[0])
    a = np.sqrt(win)
    lo = a[rows, np.clip(idx - 1, 0, win.shape[1] - 1)]
    mid = a[rows, idx]
    hi = a[rows, np.clip(idx + 1, 0, win.shape[1] - 1)]
    den = lo - 2 * mid + hi
    frac = np.where(np.abs(den) > 1e-30, 0.5 * (lo - hi) / np.where(den == 0, 1, den), 0.0)
    frac = np.clip(frac, -0.5, 0.5)
    bins = np.where(idx < span, idx, idx - 2 * span) + frac  # signed, fractional bin
    tau = bins / (nfft * tone_spacing_hz)
    k = np.arange(K)
    ramp = np.exp(2j * np.pi * tone_spacing_hz * tau[:, None] * k[None, :])
    Ha = H * ramp[None, :, :]
    ref = Ha.sum(axis=-1)                                    # direct-path gain per antenna and slot
    if smooth_slots and smooth_slots > 1 and S > smooth_slots:
        ref = _smooth_reference(ref, int(smooth_slots))
    if per_chain:
        u = ref / np.maximum(np.abs(ref), 1e-30)             # (A,S) unit phasors
        keep = np.exp(1j * np.angle((u * np.conj(u[:1])).mean(axis=1)))   # mean array signature
        ph = np.conj(u) * keep[:, None]
        return (Ha * ph[:, :, None]).astype(np.complex64), tau
    ph = np.exp(-1j * np.angle(ref.sum(axis=0)))             # common phase per slot
    return (Ha * ph[None, :, None]).astype(np.complex64), tau


def doppler_band_basis(n_slots: int, half_width: float) -> np.ndarray:
    """Orthonormal basis of slow-time sequences with |Doppler| <= half_width (cycles/slot).

    The constant sequence is the first column, so zero Doppler is always removed exactly;
    the rest of the band is sampled on a grid four times finer than the DFT bins so that
    off-bin Doppler inside the band is also removed.
    """
    n = np.arange(n_slots)
    ones = np.ones((n_slots, 1)) / np.sqrt(n_slots)
    if half_width <= 0:
        return ones.astype(np.complex128)
    f = np.arange(-half_width, half_width + 1e-12, 1.0 / (4 * n_slots))
    E = np.exp(2j * np.pi * n[:, None] * f[None, :])
    E = E - ones @ (ones.T @ E)
    U, s, _ = np.linalg.svd(E, full_matrices=False)
    keep = s > 1e-3 * s[0]
    return np.concatenate([ones, U[:, keep]], axis=1).astype(np.complex128)


def doppler_band_stop(H: np.ndarray, slot_rate_hz: float, band_hz: float, tapered: bool = True) -> np.ndarray:
    """Remove the zero-Doppler band from every antenna and tone of ``H [A, S, K]``.

    With ``tapered`` (default) the band's coefficients are fitted by least squares weighted with
    a Hann taper over slow time. An unweighted fit (a plain mean over the CPI) picks up a few
    hundredths of every fast target that is not centred on a Doppler bin, because a finite
    rectangular window does not average its tone to zero; subtracting that leaves a ghost at
    the target's range next to zero Doppler, about 45 dB below the target, which a CFAR set
    for a quiet notch detects. The taper's far sidelobes are lower by orders of magnitude.
    """
    S = H.shape[1]
    Q = doppler_band_basis(S, band_hz / slot_rate_hz)
    if not tapered:
        return H - np.einsum("sq,aqk->ask", Q, np.einsum("sq,ask->aqk", Q.conj(), H))
    w = np.hanning(S + 2)[1:-1]
    G = Q.conj().T @ (w[:, None] * Q)                       # [q, q]
    c = np.linalg.solve(G, np.einsum("sq,ask->aqk", Q.conj() * w[:, None], H).transpose(1, 0, 2).reshape(Q.shape[1], -1))
    c = c.reshape(Q.shape[1], H.shape[0], H.shape[2]).transpose(1, 0, 2)
    return H - np.einsum("sq,aqk->ask", Q, c)


def spatial_null(H: np.ndarray, H_static: np.ndarray, rank: int) -> np.ndarray:
    """Project the ``rank`` strongest spatial signatures of the static channel out of ``H``.

    ``H_static`` is the slow-time mean ``[A, K]`` taken before clutter removal. Its
    antenna covariance is dominated by the direct path, so the projector removes the
    direct path's skirt (phase noise spread over every Doppler bin) without having to
    locate it in range.
    """
    if rank <= 0:
        return H
    A = H.shape[0]
    rank = min(rank, A - 1)
    R = H_static @ H_static.conj().T
    _, V = np.linalg.eigh(R)
    U = V[:, A - rank:]
    P = np.eye(A) - U @ U.conj().T
    return np.einsum("ab,bsk->ask", P, H)


# --------------------------------------------------------------------------- maps and CFAR
@dataclass
class RdAxes:
    excess_m: np.ndarray
    rate_mps: np.ndarray


def range_doppler(H: np.ndarray, tone_spacing_hz: float, slot_rate_hz: float, wavelength_m: float,
                  cfg: SrsDetectionConfig, max_excess_m: float | None = None):
    """Power map ``[n_doppler, n_range]`` summed over antennas, plus the cube for DoA."""
    A, S, K = H.shape
    nd = int(2 ** np.ceil(np.log2(K * cfg.oversample_delay)))
    nf = int(2 ** np.ceil(np.log2(S * cfg.oversample_doppler)))
    wk = np.hanning(K)
    ws = np.hanning(S)
    X = np.fft.ifft(H * wk[None, None, :], n=nd, axis=-1)            # delay
    bin_m = C / (nd * tone_spacing_hz)
    R = int(min(nd, np.ceil((max_excess_m or cfg.max_excess_m) / bin_m) + 1))
    X = X[:, :, :R]
    X = np.fft.fftshift(np.fft.fft(X * ws[None, :, None], n=nf, axis=1), axes=1)   # Doppler
    P = (np.abs(X) ** 2).sum(axis=0)
    fd = (np.arange(nf) - nf // 2) * slot_rate_hz / nf
    axes = RdAxes(excess_m=np.arange(R) * bin_m, rate_mps=-fd * wavelength_m)
    return P, X, axes


def cfar(P: np.ndarray, guard: tuple, train: tuple, pfa: float, exclude_rows: np.ndarray | None = None):
    """2-D cell-averaging CFAR; ``guard``/``train`` are half-widths in (Doppler, range) bins.

    ``exclude_rows`` marks Doppler rows to leave out of every training average (the clutter
    notch): emptied by the band stop, they would otherwise pull the noise estimate down next to
    the notch and raise false alarms there. Excluded rows are never detections themselves.
    """
    gd, gr = guard
    td, tr = max(train[0], gd + 1), max(train[1], gr + 1)

    def box(x, hd, hr):
        y = ndimage.uniform_filter1d(x, 2 * hd + 1, axis=0, mode="wrap") * (2 * hd + 1)
        return ndimage.uniform_filter1d(y, 2 * hr + 1, axis=1, mode="nearest") * (2 * hr + 1)

    Pd = P.astype(np.float64)
    w = np.ones_like(Pd)
    if exclude_rows is not None and np.any(exclude_rows):
        w[np.asarray(exclude_rows, bool), :] = 0.0
    n_full = (2 * td + 1) * (2 * tr + 1) - (2 * gd + 1) * (2 * gr + 1)
    n_train = np.maximum(box(w, td, tr) - box(w, gd, gr), 1.0)
    noise = (box(Pd * w, td, tr) - box(Pd * w, gd, gr)) / n_train
    alpha = n_full * (pfa ** (-1.0 / n_full) - 1.0)
    hit = P > alpha * noise
    if exclude_rows is not None:
        hit[np.asarray(exclude_rows, bool), :] = False
    return hit, noise


def bartlett_azimuth(x: np.ndarray, n_rows: int, n_cols: int, dh_m: float, wavelength_m: float,
                     yaw_deg: float = 0.0) -> float:
    """Cone angle (deg from boresight, plus ``yaw_deg``) of a snapshot ``x [n_rows*n_cols]``.

    With element spacing above half a wavelength (the dataset's 0.145 m panel is 1.75
    wavelengths at 3.625 GHz) the angle is ambiguous; the scan is then limited to the
    principal sector ``|sin(az)| <= lambda / (2 d)`` and the caller must treat the
    result as one of several grating-lobe candidates (see :func:`azimuth_ambiguous`).
    """
    smax = min(1.0, wavelength_m / (2 * dh_m))
    az = np.arcsin(np.linspace(-smax, smax, 721))
    col = np.tile(np.arange(n_cols), n_rows)
    a = np.exp(2j * np.pi * dh_m / wavelength_m * col[:, None] * np.sin(az)[None, :])
    p = np.abs(a.conj().T @ x) ** 2
    return float(np.degrees(az[int(np.argmax(p))]) + yaw_deg)


def bartlett_elevation(x: np.ndarray, n_rows: int, n_cols: int, dh_m: float, dv_m: float,
                       wavelength_m: float) -> float:
    """sin(elevation) of a snapshot ``x [n_rows*n_cols]`` (row-major), by a 2-D Bartlett scan over the
    horizontal and vertical spatial frequencies in their principal sectors. With row spacing above half a
    wavelength the value is one of several grating candidates, ``lambda / dv`` apart."""
    if n_rows < 2:
        return float("nan")
    sh = min(1.0, wavelength_m / (2 * dh_m)) if n_cols > 1 else 0.0
    sv = min(1.0, wavelength_m / (2 * dv_m))
    fh = np.linspace(-sh, sh, 121) if n_cols > 1 else np.zeros(1)
    fv = np.linspace(-sv, sv, 241)
    col = np.tile(np.arange(n_cols), n_rows)
    row = np.repeat(np.arange(n_rows), n_cols)
    ph = np.exp(2j * np.pi / wavelength_m * dh_m * col[:, None] * fh[None, :])       # [A, H]
    pv = np.exp(2j * np.pi / wavelength_m * dv_m * row[:, None] * fv[None, :])       # [A, V]
    p = np.abs(np.einsum("a,ah,av->hv", x.conj(), ph, pv)) ** 2
    return float(fv[np.unravel_index(int(np.argmax(p)), p.shape)[1]])


def azimuth_ambiguous(dh_m: float, wavelength_m: float) -> bool:
    return dh_m > 0.505 * wavelength_m


# --------------------------------------------------------------------------- pipeline
def snapshot_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised correlation ``|a^H b| / (|a| |b|)`` of two antenna snapshots (1: same direction)."""
    return float(abs(np.vdot(a, b)) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def merge_lines(kept: list, excess_m, snap, cfg) -> dict:
    """Micro-Doppler-aware grouping (Tier 6 item 6.1). ``kept``: peaks ``(i, j)`` strongest first; ``excess_m``:
    the path axis; ``snap(i, j)``: the antenna snapshot of a peak (before the spatial null). Returns
    ``{(i, j): [merged lines]}`` in the order of ``kept``: a weaker peak within ``cfg.md_path_m`` of a stronger
    kept peak's path, with a snapshot correlation of at least ``cfg.md_corr_min``, becomes a line of that peak
    instead of a detection of its own. With ``cfg.md_path_m`` None every peak stays (v0.13.0 behaviour)."""
    if getattr(cfg, "md_path_m", None) is None:
        return {k: [] for k in kept}
    out = {}
    for i, j in kept:
        host = None
        for ii, jj in out:
            if abs(excess_m[j] - excess_m[jj]) <= cfg.md_path_m and snapshot_corr(snap(i, j), snap(ii, jj)) >= cfg.md_corr_min:
                host = (ii, jj)
                break
        if host is None:
            out[(i, j)] = []
        else:
            out[host].append((i, j))
    return out


def merge_micro_doppler(kept: list, P: np.ndarray, X, ax, cfg) -> dict:
    """:func:`merge_lines` on a cube ``X [antennas, rate, path]``."""
    if X is None or getattr(X, "ndim", 0) != 3:
        return {k: [] for k in kept}
    return merge_lines(kept, ax.excess_m, lambda i, j: X[:, i, j], cfg)


def migration_detections(picks: list, tc: float, wavelength_m: float, array, cfg, dv_m: float | None = None) -> list:
    """Picks of the migration search as detections: micro-Doppler lines merged (item 6.1), angles from the snapshots."""
    n_rows, n_cols, dh, yaw = array
    excess = np.array([p.path_m for p in picks])
    md = merge_lines([(i, i) for i in range(len(picks))], excess, lambda i, j: picks[i].snap, cfg)
    out = []
    for (i, _), lines in md.items():
        p = picks[i]
        az = bartlett_azimuth(p.snap, n_rows, n_cols, dh, wavelength_m, yaw) if n_cols > 1 else float("nan")
        d = SrsDetection(tc, p.path_m, p.rate_mps, p.snr_db, az, azimuth_ambiguous(dh, wavelength_m), accel_mps2=p.accel_mps2,
                         fold_alts=p.fold_alts,
                         md_rates_mps=tuple(picks[k].rate_mps for k, _ in lines),
                         md_rel_db=tuple(float(10 * np.log10(picks[k].power / p.power)) for k, _ in lines))
        if dv_m is not None and n_rows > 1:
            d.el_sf = bartlett_elevation(p.snap, n_rows, n_cols, dh, dv_m, wavelength_m)
            d.el_ambiguous = azimuth_ambiguous(dv_m, wavelength_m)
        out.append(d)
    return out


def detect_cpis(H: np.ndarray, t_s: np.ndarray, *, tone_spacing_hz: float, slot_rate_hz: float,
                wavelength_m: float, cfg: SrsDetectionConfig | None = None, array=(2, 2, 0.145, 0.0),
                keep_maps: bool = False, tbd=None):
    """Run the chain over consecutive CPIs of one UE's CSI.

    Returns ``(detections, cpi_times_s, maps)``; ``maps`` holds ``(t, P, axes)`` when
    ``keep_maps`` is set. ``tbd``: an optional :class:`droneisac.tbd.LinkTbd` that carries this link's
    track-before-detect state from CPI to CPI (and from call to call); its declarations come back as detections
    with ``tbd=True``.
    """
    cfg = cfg or SrsDetectionConfig()
    if cfg.migration not in ("none", "search"):
        raise ValueError(f"migration must be 'none' or 'search', not {cfg.migration!r}")
    if cfg.migration == "search" and (tbd is not None or keep_maps):
        raise NotImplementedError("the migration search keeps no single map: use it without tbd and keep_maps")
    if cfg.align:
        H, _ = align_to_direct_path(H, tone_spacing_hz, per_chain=cfg.align_per_chain,
                                    smooth_slots=cfg.align_smooth_slots)
    n_rows, n_cols, dh, yaw = array
    dets, maps, times = [], [], []
    S = H.shape[1]
    for s0 in range(0, S - cfg.cpi_slots + 1, cfg.hop_slots):
        h = H[:, s0:s0 + cfg.cpi_slots, :]
        static = h.mean(axis=1)
        h = doppler_band_stop(h, slot_rate_hz, cfg.clutter_band_hz) if cfg.clutter_band_hz is not None else h
        hn = spatial_null(h, static, cfg.spatial_null_rank)
        if cfg.migration == "search":
            from .range_migration import detect_migrating
            tc = float(t_s[s0:s0 + cfg.cpi_slots].mean())
            times.append(tc)
            dets += migration_detections(detect_migrating([hn], [h], tone_spacing_hz=tone_spacing_hz, wavelength_m=wavelength_m,
                                                          slot_rate_hz=slot_rate_hz, cfg=cfg), tc, wavelength_m, array, cfg)
            continue
        P, _, ax = range_doppler(hn, tone_spacing_hz, slot_rate_hz, wavelength_m, cfg)
        # DoA from the cube before the null, which bends the antenna vector
        X = range_doppler(h, tone_spacing_hz, slot_rate_hz, wavelength_m, cfg)[1] if cfg.spatial_null_rank else _
        dm = ax.excess_m[1] - ax.excess_m[0]
        dv = abs(ax.rate_mps[1] - ax.rate_mps[0])
        g = (int(np.ceil(cfg.guard_mps_m[0] / dv)), int(np.ceil(cfg.guard_mps_m[1] / dm)))
        tr = (min(int(np.ceil(cfg.train_mps_m[0] / dv)), P.shape[0] // 2 - 1),
              min(int(np.ceil(cfg.train_mps_m[1] / dm)), P.shape[1] // 2 - 1))
        notch = None
        if cfg.clutter_band_hz:
            notch = np.abs(ax.rate_mps) <= cfg.clutter_band_hz * wavelength_m   # rows the band stop emptied
        hit, noise = cfar(P, g, tr, cfg.pfa, exclude_rows=notch)
        hit[:, ax.excess_m < cfg.min_excess_m] = False
        # local maxima only, then merge peaks inside the grouping extent
        mx = ndimage.maximum_filter(P, size=(3, 3), mode="nearest")
        cand = np.argwhere(hit & (P >= mx))
        cand = sorted(cand, key=lambda ij: -P[ij[0], ij[1]])
        kept = []
        for i, j in cand:
            if all(abs(ax.excess_m[j] - ax.excess_m[jj]) > cfg.group_mps_m[1]
                   or abs(ax.rate_mps[i] - ax.rate_mps[ii]) > cfg.group_mps_m[0] for ii, jj in kept):
                kept.append((i, j))
        if cfg.same_path_floor_db is not None and kept:
            lim = 10 ** (-cfg.same_path_floor_db / 10)
            kept = [(i, j) for i, j in kept
                    if not any(abs(ax.excess_m[j] - ax.excess_m[jj]) <= cfg.group_mps_m[1] and P[i, j] < lim * P[ii, jj]
                               for ii, jj in kept)]
        md = merge_micro_doppler(kept, P, X, ax, cfg)
        kept = list(md)
        tc = float(t_s[s0:s0 + cfg.cpi_slots].mean())
        times.append(tc)
        for i, j in kept:
            az = bartlett_azimuth(X[:, i, j], n_rows, n_cols, dh, wavelength_m, yaw) if n_cols > 1 else float("nan")
            lines = md[(i, j)]
            dets.append(SrsDetection(tc, float(ax.excess_m[j]), float(ax.rate_mps[i]),
                                     float(10 * np.log10(P[i, j] / max(noise[i, j], 1e-30))), az,
                                     azimuth_ambiguous(dh, wavelength_m),
                                     md_rates_mps=tuple(float(ax.rate_mps[ii]) for ii, _ in lines),
                                     md_rel_db=tuple(float(10 * np.log10(P[ii, jj] / P[i, j])) for ii, jj in lines)))
        if tbd is not None:
            z = P / np.maximum(noise, 1e-30)
            z[:, ax.excess_m < cfg.min_excess_m] = 0.0
            used = [k for k in kept] + [ln for k in kept for ln in md[k]]
            shp = h.shape

            def sampler(rng, n_ant=None, shp=shp, g=g, tr=tr, notch=notch):
                """Noise maps from a white-noise stream cut into CPIs of the data's length and hop."""
                a, n_s, n_k = (n_ant or shp[0]), shp[1], shp[2]
                hop = max(1, min(cfg.hop_slots, n_s))

                def white(n):
                    return (rng.standard_normal((a, n, n_k)) + 1j * rng.standard_normal((a, n, n_k))) / np.sqrt(2)
                buf = white(n_s)
                while True:
                    Hn = doppler_band_stop(buf, slot_rate_hz, cfg.clutter_band_hz) if cfg.clutter_band_hz is not None else buf
                    Pn, _, axn = range_doppler(Hn, tone_spacing_hz, slot_rate_hz, wavelength_m, cfg)
                    zn = Pn / np.maximum(cfar(Pn, g, tr, cfg.pfa, exclude_rows=notch)[1], 1e-30)
                    zn[:, axn.excess_m < cfg.min_excess_m] = 0.0
                    yield zn
                    buf = np.concatenate([buf[:, hop:], white(hop)], axis=1)
            skey = ("srs", shp, float(tone_spacing_hz), float(slot_rate_hz), float(wavelength_m), cfg.clutter_band_hz,
                    cfg.oversample_delay, cfg.oversample_doppler, cfg.max_excess_m, g, tr, cfg.pfa)
            for i, j, sc in tbd.update(z, ax.rate_mps, ax.excess_m, tc, dt=cfg.hop_slots / slot_rate_hz,
                                       cfar_cells=used, notch=notch, sampler=sampler, sampler_key=skey,
                                       n_max=shp[0]):
                az = bartlett_azimuth(X[:, i, j], n_rows, n_cols, dh, wavelength_m, yaw) if n_cols > 1 else float("nan")
                dets.append(SrsDetection(tc, float(ax.excess_m[j]), float(ax.rate_mps[i]), float(10 * np.log10(max(z[i, j], 1e-30))),
                                         az, azimuth_ambiguous(dh, wavelength_m), tbd=True))
        if keep_maps:
            maps.append((tc, P, ax))
    return dets, times, maps


# --------------------------------------------------------------------------- synthetic SRS link
@dataclass
class SyntheticSrsScene:
    """A UE-to-gNB SRS link with static clutter, a flying drone and real-radio impairments."""

    ue_pos: tuple = (-11.0, 49.0, 1.4)
    gnb_pos: tuple = (19.5, 42.0, 1.2)
    gnb_yaw_deg: float = 180.0
    carrier_hz: float = 3.625e9
    slot_rate_hz: float = 400.0
    n_slots: int = 1280
    n_rx: tuple = (2, 2)
    spacing_m: float = 0.145
    snr_direct_db: float = 45.0           # direct path per tone per antenna
    drone_rcs_db: float = -12.0           # relative to the direct path at 1 m
    drone_start: tuple = (-5.0, 90.0, 20.0)
    drone_vel: tuple = (6.0, -8.0, 0.0)
    n_clutter: int = 25
    phase_drift_hz: float = 0.25          # residual oscillator phase random walk (std per sqrt(s))
    cfo_hz: float = 37.0                  # UE-gNB carrier offset before correction
    ta_jitter_ns: float = 20.0
    rx_chain_drift_hz: float = 0.15       # independent phase random walk per receive chain
    clutter_box: tuple = ((-60.0, 80.0), (0.0, 120.0), (0.0, 6.0))   # x, y, z limits of the static scatterers
    seed: int = 7
    truth: list = field(default_factory=list)

    @property
    def wavelength(self) -> float:
        return C / self.carrier_hz

    def drone_pos(self, t: float) -> np.ndarray:
        return np.asarray(self.drone_start) + np.asarray(self.drone_vel) * t

    def generate(self, tone_spacing_hz: float = 60e3, n_tones: int = 1632):
        rng = np.random.default_rng(self.seed)
        lam = self.wavelength
        ue, gnb = np.asarray(self.ue_pos), np.asarray(self.gnb_pos)
        base = np.linalg.norm(ue - gnb)
        rows, cols = self.n_rx
        yaw = np.radians(self.gnb_yaw_deg)
        right = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        el_pos = np.array([[c * self.spacing_m, r * self.spacing_m] for r in range(rows) for c in range(cols)])

        def steer(p):
            u = (p - gnb) / np.linalg.norm(p - gnb)
            return np.exp(2j * np.pi / lam * (el_pos[:, 0] * (u @ right) + el_pos[:, 1] * u[2]))

        k = np.arange(n_tones)
        t = np.arange(self.n_slots) / self.slot_rate_hz
        A = rows * cols
        H = np.zeros((A, self.n_slots, n_tones), np.complex64)
        # static scatterers on the ground around the link
        (x0, x1), (y0, y1), (z0, z1) = self.clutter_box
        clut = [(rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(z0, z1)) for _ in range(self.n_clutter)]
        clut_amp = 10 ** (rng.uniform(-25, -8, self.n_clutter) / 20) * np.exp(2j * np.pi * rng.random(self.n_clutter))
        static = np.zeros((A, n_tones), complex)
        static += steer(ue)[:, None] * np.exp(-2j * np.pi * (tone_spacing_hz * k / C + 1 / lam) * base)[None, :]
        for p, a in zip(clut, clut_amp):
            p = np.asarray(p)
            path = np.linalg.norm(p - ue) + np.linalg.norm(p - gnb)
            static += a * (base / path) * steer(p)[:, None] * np.exp(-2j * np.pi * (tone_spacing_hz * k / C + 1 / lam) * path)[None, :]
        drone_amp = 10 ** (self.drone_rcs_db / 20)
        phase = np.cumsum(rng.normal(0, 2 * np.pi * self.phase_drift_hz / np.sqrt(self.slot_rate_hz), self.n_slots))
        chain = np.cumsum(rng.normal(0, 2 * np.pi * self.rx_chain_drift_hz / np.sqrt(self.slot_rate_hz),
                                     (A, self.n_slots)), axis=1)
        noise_std = 10 ** (-self.snr_direct_db / 20) / np.sqrt(2)
        self.truth = []
        for s, ts in enumerate(t):
            p = self.drone_pos(ts)
            r1, r2 = np.linalg.norm(p - ue), np.linalg.norm(p - gnb)
            path = r1 + r2
            gain = drone_amp * base / (r1 * r2) * 10.0          # bistatic radar-equation spreading
            h = static + gain * steer(p)[:, None] * np.exp(-2j * np.pi * (tone_spacing_hz * k / C + 1 / lam) * path)[None, :]
            ta = rng.normal(0, self.ta_jitter_ns * 1e-9)
            common = np.exp(1j * (phase[s] + 2 * np.pi * self.cfo_hz * ts)) * \
                np.exp(-2j * np.pi * tone_spacing_hz * k * ta)
            H[:, s, :] = h * common[None, :] * np.exp(1j * chain[:, s])[:, None] + noise_std * (rng.standard_normal((A, n_tones))
                                                            + 1j * rng.standard_normal((A, n_tones)))
            v = np.asarray(self.drone_vel)
            rate = v @ ((p - ue) / r1 + (p - gnb) / r2)
            u = (p - gnb) / r2
            az = np.degrees(np.arcsin(np.clip(u @ right, -1, 1)))   # cone angle the array measures
            self.truth.append((ts, path - base, rate, az, p))
        return H, t
