"""GPU sensing chain for one link.

  1. Bistatic sync: timing offset and CFO estimated on the direct path
  2. Background: zero-Doppler (static) beam-range map for hover detection
  3. MTI clutter removal (slow-time mean subtraction)
  4. Hann windows, range IFFT, Doppler FFT
  5. Beam FFT over the 8x4 array, max over beams
  6. Detectors:
       a. 2D CA-CFAR on range-Doppler (moving targets)
       b. Rotor "stripe" CFAR: energy spread over |f| > f_min at one range
          (multirotors, also when hovering, from blade / motor micro-Doppler)
       c. Static-change detector: new zero-Doppler energy above a learned
          clutter map in elevated beams (hovering targets)
  7. Peak refinement and angle estimation on the antenna snapshot
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy import ndimage

from . import backend as B
from .config import C, Link, NRConfig


@dataclass
class ProcParams:
    pfa: float = 1e-6
    cfar_guard: tuple = (2, 3)      # (doppler, range) bins
    cfar_train: tuple = (6, 10)
    notch_bins: int = 2             # zero-Doppler notch left after MTI
    stripe_fmin_hz: float = 120.0
    stripe_alpha_db: float = 4.5
    stripe_train: int = 12
    stripe_guard: int = 3
    change_alpha_db: float = 12.0
    change_min_el_deg: float = 4.0
    bg_alpha: float = 0.1           # clutter-map learning rate
    relearn_frames: int = 60
    min_path_m: float = 30.0
    clutter_band_hz: float = 0.0    # >0: remove a +/- band around zero Doppler instead of the mean only
                                    # (aerial-isac-sdk measured-data setting is 0.78 Hz)
    unfold_doppler: bool = True     # resolve Doppler aliasing from the intra-CPI range walk
    unfold_min_snr_db: float = 15.0
    unfold_margin: float = 0.6      # unfold only if coarse and fine path rates differ by > 0.6 interval
    unfold_window_bins: int = 6
    weak_pfa: float | None = None   # v0.14.1 (Tier 6 item 6.4): also report moving-target peaks above this looser
                                    # CFAR level, outside the regions found at ``pfa``, marked ``weak`` (for
                                    # soft fusion across sites); None: off, detections exactly as before


@dataclass
class LinkState:
    """Per-link memory between CPIs (clutter map for hover detection)."""

    background: object = None
    above: object = None
    frames: int = 0
    sync: dict = field(default_factory=dict)


def _box(P, hd, hr):
    """Window sum via separable uniform filters (float32, GPU via cupyx.scipy.ndimage):
    circular in Doppler, zero-padded in range."""
    ndi = B.ndimage()
    y = ndi.uniform_filter1d(P, 2 * hd + 1, axis=0, mode="wrap") * (2 * hd + 1)
    return ndi.uniform_filter1d(y, 2 * hr + 1, axis=1, mode="constant", cval=0.0) * (2 * hr + 1)


def _box1(x, h):
    return B.ndimage().uniform_filter1d(x, 2 * h + 1, mode="constant", cval=0.0) * (2 * h + 1)


def sync_correct(H, cfg: NRConfig, link: Link):
    """Estimate timing offset and CFO from the LoS direct path and remove them."""
    xp = B.xp()
    K = H.shape[-1]
    k = xp.asarray(np.arange(K) * cfg.delta_f, dtype=xp.float32)
    hs = H.mean(axis=1)                                             # (A,K) static part
    prof = xp.abs(xp.fft.ifft(hs, n=cfg.n_fft_range, axis=-1)) ** 2
    prof = B.to_cpu(prof.sum(0))
    b0 = link.baseline / cfg.path_bin
    win = 100   # +/-100 bins = about +/-800 ns of timing offset captured
    lo, hi = int(max(b0 - win, 1)), int(min(b0 + win, len(prof) - 2))
    i = lo + int(np.argmax(prof[lo:hi]))
    y0, y1, y2 = np.log(prof[i - 1:i + 2] + 1e-30)
    frac = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-30)
    tau = ((i + frac) * cfg.path_bin - link.baseline) / C
    H = H * xp.exp(2j * np.pi * k * tau).astype(xp.complex64)[None, None, :]
    # CFO: phase progression of the direct-path bin over slow time
    z = B.to_cpu(xp.fft.ifft(H, n=cfg.n_fft_range, axis=-1)[:, :, i])  # (A,M)
    dphi = np.angle(np.sum(z[:, 1:] * np.conj(z[:, :-1])))
    cfo = dphi / (2 * np.pi * cfg.pri)
    M = H.shape[1]
    H = H * xp.asarray(np.exp(-2j * np.pi * cfo * np.arange(M) * cfg.pri), dtype=xp.complex64)[None, :, None]
    return H, {"timing_ns": tau * 1e9, "cfo_hz": cfo}


def angle_from_snapshot(x: np.ndarray, link: Link, pad=(128, 64)):
    """2D DoA on one antenna snapshot -> global unit vector.

    Zero-padded 2D FFT for the coarse peak, then parabolic interpolation of the
    log magnitude in each dimension (fixes the FFT-grid quantization).
    """
    arr = link.rx.array
    X = np.abs(np.fft.fft2(x.reshape(arr.n_h, arr.n_v), s=pad))
    ih, iv = np.unravel_index(np.argmax(X), X.shape)

    def interp(v_m, v_0, v_p):
        a, b, c = np.log(v_m + 1e-30), np.log(v_0 + 1e-30), np.log(v_p + 1e-30)
        den = a - 2 * b + c
        return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den < 0 else 0.0

    dh = interp(X[(ih - 1) % pad[0], iv], X[ih, iv], X[(ih + 1) % pad[0], iv])
    dv = interp(X[ih, (iv - 1) % pad[1]], X[ih, iv], X[ih, (iv + 1) % pad[1]])
    fh = ((ih + dh) / pad[0] + 0.5) % 1.0 - 0.5
    fv = ((iv + dv) / pad[1] + 0.5) % 1.0 - 0.5
    uy = np.clip(fh / arr.spacing_wl, -1, 1)
    uz = np.clip(fv / (arr.spacing_wl if arr.spacing_v_wl is None else arr.spacing_v_wl), -1, 1)
    ux = np.sqrt(max(1e-6, 1 - uy ** 2 - uz ** 2))
    ul = np.array([ux, uy, uz])
    return link.rx.to_global(ul / np.linalg.norm(ul))


def periodogram(H, cfg: NRConfig, link: Link, state: LinkState, pp: ProcParams | None = None):
    """Stage 1 (runs next to the RAN, on the GPU): sync, clutter map, MTI and the
    range-Doppler periodogram per beam. Output stays on the device."""
    pp = pp or ProcParams()
    xp = B.xp()
    s1 = {"sync": None}
    if not link.monostatic:
        H, est = sync_correct(H, cfg, link)
        state.sync = est
        s1["sync"] = est
    A, M, K = H.shape
    arr = link.rx.array
    R = cfg.n_range_keep
    r_min = int(pp.min_path_m / cfg.path_bin) if link.monostatic else int((link.baseline + 15) / cfg.path_bin)

    wk = xp.asarray(np.hanning(K), dtype=xp.float32)
    wm = xp.asarray(np.hanning(M), dtype=xp.float32)

    # static (zero-Doppler) map for the hover / change detector
    hs = H.mean(axis=1) * wk[None, :]
    zs = xp.fft.ifft(hs, n=cfg.n_fft_range, axis=-1)[:, :R] * cfg.n_fft_range
    zs_b = xp.fft.fft2(zs.reshape(arr.n_h, arr.n_v, R), axes=(0, 1))
    Zs = xp.abs(zs_b) ** 2                                                 # (nh,nv,R)

    # MTI + range-Doppler periodogram + beams
    if pp.clutter_band_hz > 0:
        from .srs_sensing import doppler_band_basis
        Q = xp.asarray(doppler_band_basis(M, pp.clutter_band_hz * cfg.pri).astype(np.complex64))
        Hc = H - xp.einsum("mq,aqk->amk", Q, xp.einsum("mq,amk->aqk", Q.conj(), H))
    else:
        Hc = H - H.mean(axis=1, keepdims=True)
    Hm = Hc * wm[None, :, None] * wk[None, None, :]
    Xr = xp.fft.ifft(Hm, n=cfg.n_fft_range, axis=-1)[:, :, :R] * cfg.n_fft_range
    Xd = xp.fft.fftshift(xp.fft.fft(Xr, axis=1), axes=1)                  # (A,D,R)
    Xb = xp.fft.fft2(Xd.reshape(arr.n_h, arr.n_v, M, R), axes=(0, 1))     # beams
    Pb = (xp.abs(Xb) ** 2).reshape(arr.n, M, R)
    P = Pb.max(axis=0)
    P[:, :r_min] = 0
    s1.update(Xd=Xd, Xr=Xr, wm=wm, Pb=Pb, P=P, zs=zs, Zs=Zs, P_noise_ref=xp.median(P), r_min=r_min, A=A, M=M, K=K,
              R=R)
    return s1


def process_cpi(H, cfg: NRConfig, link: Link, state: LinkState, pp: ProcParams | None = None,
                keep_maps: bool = False):
    """Stage 1 + Stage 2 for one link and one CPI."""
    s1 = periodogram(H, cfg, link, state, pp)
    return spatial_detect(s1, cfg, link, state, pp, keep_maps)


def spatial_detect(s1: dict, cfg: NRConfig, link: Link, state: LinkState, pp: ProcParams | None = None,
                   keep_maps: bool = False):
    """Stage 2: detection on the periodogram (CFAR, rotor stripe, clutter-map change),
    angle estimation, per-link merge and the range-azimuth map."""
    pp = pp or ProcParams()
    xp = B.xp()
    out = {"link": link.name, "detections": []}
    if s1["sync"] is not None:
        out["sync"] = s1["sync"]
    Xd, Pb, P, zs, Zs = s1["Xd"], s1["Pb"], s1["P"], s1["zs"], s1["Zs"]
    P_noise_ref, r_min, A, M, K, R = s1["P_noise_ref"], s1["r_min"], s1["A"], s1["M"], s1["K"], s1["R"]
    arr = link.rx.array
    D0 = M // 2

    # ---- (a) 2D CA-CFAR on moving targets
    gd, gr = pp.cfar_guard
    td, tr = pp.cfar_train
    Pn = P.copy()
    Pn[D0 - pp.notch_bins:D0 + pp.notch_bins + 1, :] = P_noise_ref     # do not train on the notch
    ones = xp.ones_like(P)
    tot = _box(Pn, gd + td, gr + tr) - _box(Pn, gd, gr)
    cnt = _box(ones, gd + td, gr + tr) - _box(ones, gd, gr)
    mu = tot / xp.maximum(cnt, 1)
    nb = arr.n
    hb = float(np.sum(1.0 / np.arange(1, nb + 1)))
    alpha = np.log(nb / pp.pfa) / hb * 1.35
    det = P > alpha * mu
    det[D0 - pp.notch_bins:D0 + pp.notch_bins + 1, :] = False
    det[:, :r_min] = False
    det_c = B.to_cpu(det)
    P_c = B.to_cpu(P)
    mu_c = B.to_cpu(mu)

    lab, n = ndimage.label(det_c)
    peaks = []
    for j in range(1, n + 1):
        dd, rr = np.nonzero(lab == j)
        i = int(np.argmax(P_c[dd, rr]))
        peaks.append((int(dd[i]), int(rr[i])))
    n_strong = len(peaks)
    if pp.weak_pfa is not None:                                   # v0.14.1: weak candidates for soft fusion
        alpha_w = np.log(nb / pp.weak_pfa) / hb * 1.35
        det_w = B.to_cpu(P > alpha_w * mu)
        det_w[D0 - pp.notch_bins:D0 + pp.notch_bins + 1, :] = False
        det_w[:, :r_min] = False
        det_w &= ~ndimage.binary_dilation(det_c, iterations=2)
        lab_w, n_w = ndimage.label(det_w)
        for j in range(1, n_w + 1):
            dd, rr = np.nonzero(lab_w == j)
            i = int(np.argmax(P_c[dd, rr]))
            peaks.append((int(dd[i]), int(rr[i])))
    snaps = B.to_cpu(Xd[:, xp.asarray([p[0] for p in peaks], dtype=xp.int64),
                        xp.asarray([p[1] for p in peaks], dtype=xp.int64)]) if peaks else None
    for j, (d, r) in enumerate(peaks):
        rf = r + _parabolic(P_c[d, max(r - 1, 0):r + 2]) if 0 < r < R - 1 else r
        dm, dp = (d - 1) % M, (d + 1) % M
        df = d + _parabolic(np.array([P_c[dm, r], P_c[d, r], P_c[dp, r]]))
        snap = snaps[:, j]
        u = angle_from_snapshot(snap, link)
        fd = (df - D0) / (M * cfg.pri)
        if abs(d - D0) <= pp.notch_bins + 1:
            fd = np.nan   # leakage of a slow body line next to the MTI notch
        k_alias = 0
        if pp.unfold_doppler and np.isfinite(fd):
            fd, k_alias = unfold_doppler(s1, snap, r, fd, cfg, pp, 10 * np.log10(P_c[d, r] / max(mu_c[d, r], 1e-30)))
        m = _meas(cfg, link, "point", rf * cfg.path_bin, fd, u, P_c[d, r], mu_c[d, r], snap, A, K, M)
        m["doppler_fold"] = k_alias
        if j >= n_strong:
            m["weak"] = True
            m["cfar_margin_db"] = float(10 * np.log10(P_c[d, r] / max(alpha * mu_c[d, r], 1e-30)))
        out["detections"].append(m)

    # ---- (b) rotor stripe detector (multirotor micro-Doppler, incl. hover)
    fbin = int(np.ceil(pp.stripe_fmin_hz * M * cfg.pri))
    mask = np.ones(M, bool)
    mask[D0 - fbin:D0 + fbin + 1] = False
    Sb = Pb[:, xp.asarray(mask), :].sum(axis=1)                            # (beams,R)
    S = Sb.max(axis=0)
    S[:r_min] = 0
    h_out = pp.stripe_train + pp.stripe_guard
    tot = _box1(S, h_out) - _box1(S, pp.stripe_guard)
    cnt = _box1(xp.ones_like(S), h_out) - _box1(xp.ones_like(S), pp.stripe_guard)
    sm = tot / xp.maximum(cnt, 1)
    sdet = B.to_cpu(S > 10 ** (pp.stripe_alpha_db / 10) * sm)
    S_c, sm_c = B.to_cpu(S), B.to_cpu(sm)
    sdet[:r_min] = False
    point_bins = [d["path"] / cfg.path_bin for d in out["detections"]]
    for r in _peaks_1d(S_c, sdet):
        if any(abs(r - pb) < 4 for pb in point_bins):
            continue
        b = int(B.to_cpu(Sb[:, r].argmax()))
        col = B.to_cpu(Pb[b, :, r]) * mask
        d = int(np.argmax(col))
        snap = B.to_cpu(Xd[:, d, r])
        u = angle_from_snapshot(snap, link)
        out["detections"].append(_meas(cfg, link, "stripe", r * cfg.path_bin, np.nan, u,
                                       S_c[r], sm_c[r], snap, A, K, M))
        point_bins.append(r)

    # ---- (c) static-change detector (hovering targets above clutter map)
    warm = 5
    floor = xp.median(Zs, axis=2, keepdims=True)          # per-beam noise floor
    if state.background is None:
        state.background = Zs.copy()
        state.above = xp.zeros(Zs.shape, dtype=xp.int32)
    elif state.frames < warm:
        state.background = (state.background * state.frames + Zs) / (state.frames + 1)
    else:
        bg = xp.maximum(state.background, floor)
        raw_ratio = Zs / bg
        thr = 10 ** (pp.change_alpha_db / 10)
        # only elevated beams: vertical spatial frequency maps to elevation
        fv = np.fft.fftfreq(arr.n_v)
        el = np.degrees(np.arcsin(np.clip(fv / (arr.spacing_wl if arr.spacing_v_wl is None else arr.spacing_v_wl), -1, 1)))
        el_ok = xp.asarray((el >= pp.change_min_el_deg).astype(np.float32))
        ratio = raw_ratio * el_ok[None, :, None]
        cmap = B.to_cpu(ratio.max(axis=(0, 1)))
        cmap[:r_min] = 0
        cdet = cmap > thr
        for r in _peaks_1d(cmap, cdet):
            if any(abs(r - pb) < 4 for pb in point_bins):
                continue
            snap = B.to_cpu(zs[:, r])
            u = angle_from_snapshot(snap, link)
            out["detections"].append(_meas(cfg, link, "static_change", r * cfg.path_bin, 0.0, u,
                                           cmap[r], 1.0, snap, A, K, 1))
        # learn the clutter map, but do not learn cells holding a target
        # (unless the change persists for a long time: then it is new clutter)
        hit = raw_ratio > thr
        state.above = xp.where(hit, state.above + 1, 0)
        freeze = hit & (state.above < pp.relearn_frames)
        learn = xp.where(freeze, state.background, Zs)
        state.background = (1 - pp.bg_alpha) * state.background + pp.bg_alpha * learn
    state.frames += 1

    out["detections"] = merge_link_detections(out["detections"], cfg)
    if keep_maps:
        out["range_azimuth"] = range_azimuth_map(Xd, P, link, D0, pp.notch_bins)
        out["rd_map_db"] = 10 * np.log10(P_c + 1e-30)
        out["stripe"] = S_c
        out["noise_ref"] = float(B.to_cpu(P_noise_ref))
    return out


def unfold_doppler(s1, snap, r, fd, cfg: NRConfig, pp, snr_db):
    """Resolve Doppler aliasing from the range walk inside one CPI.

    The slow-time Doppler is ambiguous by 1/PRI (path rate ambiguous by lambda/PRI,
    about 171 m/s at n78 with a 0.5 ms PRI). A fast target, however, also moves in
    range during the CPI: 110 m/s of path rate is 3.5 m in 32 ms, more than a range
    bin. The target is beamformed with its own snapshot, Doppler-compensated with the
    (aliased) estimate, integrated over the first and the second half of the CPI, and
    its range is refined in each half. The range walk gives a coarse, unambiguous path
    rate; the ambiguity number k is the one that brings the fine (aliased) estimate
    closest to it. k is applied only when the coarse estimate clearly disagrees and the
    SNR supports it, so slow targets are never changed.
    Returns ``(fd, k)``.
    """
    xp = B.xp()
    if snr_db < pp.unfold_min_snr_db:
        return fd, 0
    Xr, wm = s1["Xr"], B.to_cpu(s1["wm"])
    M, R = s1["M"], s1["R"]
    half = pp.unfold_window_bins
    lo, hi = max(r - half, 0), min(r + half + 1, R)
    w = xp.asarray(np.conj(snap) / max(np.linalg.norm(snap), 1e-30))
    y = B.to_cpu(xp.einsum("a,amr->mr", w, Xr[:, :, lo:hi]))           # (M, window)
    m = np.arange(M)
    y = y * np.exp(-2j * np.pi * fd * m * cfg.pri)[:, None]
    h = M // 2
    p1 = np.abs(y[:h].sum(axis=0)) ** 2
    p2 = np.abs(y[h:].sum(axis=0)) ** 2

    def peak(p):
        i = int(np.argmax(p))
        return i + (_parabolic(p[i - 1:i + 2]) if 0 < i < len(p) - 1 else 0.0)
    t1 = np.sum(m[:h] * wm[:h]) / np.sum(wm[:h]) * cfg.pri
    t2 = np.sum(m[h:] * wm[h:]) / np.sum(wm[h:]) * cfg.pri
    v_coarse = (peak(p2) - peak(p1)) * cfg.path_bin / (t2 - t1)
    lam = cfg.wavelength
    interval = lam / cfg.pri
    v_alias = -lam * fd
    k = int(np.round((v_coarse - v_alias) / interval))
    if k == 0 or abs(v_coarse - v_alias) < pp.unfold_margin * interval:
        return fd, 0
    return fd - k / cfg.pri, k


def _parabolic(y):
    if len(y) < 3:
        return 0.0
    y = np.log(np.asarray(y, float) + 1e-30)
    den = y[0] - 2 * y[1] + y[2]
    return float(np.clip(0.5 * (y[0] - y[2]) / den, -0.5, 0.5)) if den != 0 else 0.0


def _peaks_1d(x, mask):
    lab, n = ndimage.label(mask)
    out = []
    for j in range(1, n + 1):
        idx = np.nonzero(lab == j)[0]
        out.append(int(idx[np.argmax(x[idx])]))
    return out


def _meas(cfg, link, kind, path, fd, u, peak, noise, snap, A, K, M):
    lam = cfg.wavelength
    # coherent processing gain with Hann windows on K and M
    wk2 = (np.sum(np.hanning(K)) * cfg.n_fft_range / cfg.n_fft_range) ** 2
    wm2 = np.sum(np.hanning(M)) ** 2 if M > 1 else 1.0
    amp2_re = (np.abs(np.sum(snap * np.conj(link.rx.steering(u)[0]))) ** 2) / (A ** 2) / (wk2 * wm2)
    return {"link": link.name, "mono": link.monostatic, "kind": kind, "path": float(path),
            "doppler_hz": float(fd), "path_rate": float(-lam * fd) if np.isfinite(fd) else np.nan,
            "u": u, "snr_db": float(10 * np.log10(max(peak, 1e-30) / max(noise, 1e-30))),
            "amp2_re": float(amp2_re)}


def merge_link_detections(dets, cfg: NRConfig, path_bins=4.0, ang_deg=8.0):
    """One target can give several peaks (body line + rotor lines).
    Keep the strongest peak per range/angle cell, count the Doppler lines."""
    weak = [d for d in dets if d.get("weak")]
    dets = sorted([d for d in dets if not d.get("weak")], key=lambda d: -d["snr_db"])
    kept = []
    for d in dets:
        for k in kept:
            if abs(d["path"] - k["path"]) < path_bins * cfg.path_bin and \
                    np.degrees(np.arccos(np.clip(d["u"] @ k["u"], -1, 1))) < ang_deg:
                k["n_lines"] += 1
                k["support"] = sorted(set(k["support"]) | {d["kind"]})
                break
        else:
            d = dict(d)
            d["n_lines"] = 1
            d["support"] = [d["kind"]]
            kept.append(d)
    for d in sorted(weak, key=lambda d: -d["snr_db"]):     # v0.14.1: weak candidates never change the others
        if any(abs(d["path"] - k["path"]) < path_bins * cfg.path_bin and
               np.degrees(np.arccos(np.clip(d["u"] @ k["u"], -1, 1))) < ang_deg for k in kept):
            continue
        d = dict(d)
        d["n_lines"] = 1
        d["support"] = [d["kind"]]
        kept.append(d)
    return kept


def range_azimuth_map(Xd, P, link: Link, D0: int, notch: int, n_az: int = 64):
    """Per range bin, take the strongest moving Doppler bin and run a zero-padded
    azimuth FFT on its snapshot: a fan-shaped range-azimuth intensity map."""
    xp = B.xp()
    arr = link.rx.array
    Pm = P.copy()
    Pm[D0 - notch:D0 + notch + 1, :] = 0
    dbest = Pm.argmax(axis=0)                                        # (R,)
    R = P.shape[1]
    snap = Xd[:, dbest, xp.arange(R)]                                # (A,R)
    s = snap.reshape(arr.n_h, arr.n_v, R).sum(axis=1)                # elevation sum
    taper = xp.asarray(np.hanning(arr.n_h + 2)[1:-1], dtype=xp.float32)[:, None]   # Hann taper
    F = xp.fft.fftshift(xp.fft.fft(s * taper, n=n_az, axis=0), axes=0)
    fh = (np.arange(n_az) - n_az // 2) / n_az
    uy = np.clip(fh / arr.spacing_wl, -1, 1)
    az_local = np.degrees(np.arcsin(uy))
    return {"power_db": 10 * np.log10(B.to_cpu(xp.abs(F) ** 2) + 1e-30), "az_local_deg": az_local,
            "boresight_az_deg": link.rx.boresight_az_deg}
