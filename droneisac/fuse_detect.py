"""Fuse-then-detect: combine per-link range-Doppler maps on a position grid before any threshold.

Detect-then-fuse (``MultiUeSrsSensor.fuse_frame``, ``localize.fuse``) thresholds each link's map
with CFAR first and associates the survivors. A target whose echo sits just under the CFAR
threshold on every link is lost even though, summed over links, it stands well above the noise.
Fuse-then-detect keeps the soft evidence: every link's map is turned into a robust z-score along
range, each grid position reads the z-score at its own bistatic path on every link, and the
position is declared only if enough links agree.

Steps for one CPI (after arXiv 2607.11955, which does this for multi-UE uplink SRS):

1. **Per-link contrast.** ``log10`` power; Doppler bins inside the clutter notch are dropped; for
   every Doppler row a robust z-score along range ``(x - median) / (1.4826 * MAD)``; the profile
   per range bin is the best Doppler row, which also gives that bin's path rate.
2. **Position grid.** For each grid point ``p`` and link ``l`` the bistatic path
   ``|p - tx_l| + |p - rx_l|`` indexes the link's profile (largest of the bin and its neighbours,
   so a point between bins is not penalised).
3. **Fusion.** The fused score is the trimmed mean over links (the top and bottom ``trim``
   fraction removed, so one link with a strong ghost or one blind link does not decide).
   ``k_min`` links must each exceed ``z_link`` at that point (minimum-link rule).
4. **Peaks**, one at a time: the strongest fused cell above ``z_fused`` is refined by least
   squares on the path sums read at each supporting link's own profile peak, then its
   range-Doppler cell is blanked on every link and the grid is fused again (successive
   cancellation), so a strong target's smear does not hide a weaker neighbour.
5. **Velocity consistency.** Each supporting link's path rate at the peak; least-squares
   horizontal velocity with outlier removal. At least three links must agree within
   ``rate_tol_mps``; otherwise the peak is dropped (``require_velocity``). A ghost where the
   ellipses of two targets cross takes its Doppler from different targets on different links and
   fails this test; one wrong link (a rotor line) is removed as the outlier.

All array work runs on NumPy or CuPy (``xp``); only the peak list returns to the host.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FtdConfig:
    cell_m: float = 1.0                  # grid spacing
    height_m: float = 1.0                # grid height (ground targets; a drone layer uses its own)
    extent: tuple | None = None          # (xmin, xmax, ymin, ymax); None: from the links
    notch_mps: float = 0.6               # |path rate| below this is clutter, excluded
    trim: float = 0.25                   # fraction trimmed at each end before the mean
    k_min: int = 3                       # links that must support a position
    z_link: float = 3.0                  # per-link z to count as support
    z_fused: float = 4.5                 # fused score to declare a detection
    nms_m: float = 4.0
    max_peaks: int = 8
    bin_tolerance: int = 1               # neighbouring range bins read at each point
    require_velocity: bool = True        # drop peaks whose links do not agree on one velocity (ghosts)
    rate_tol_mps: float = 0.6            # largest path-rate residual of an agreeing link


def link_profile(P, rate_mps, notch_mps: float, xp=np):
    """Map ``[n_doppler, n_range]`` -> (z profile ``[n_range]``, path rate per range bin)."""
    rate = xp.asarray(rate_mps)
    keep = xp.abs(rate) >= notch_mps
    L = xp.log10(xp.maximum(P[keep], 1e-30))
    med = xp.median(L, axis=1, keepdims=True)
    mad = xp.median(xp.abs(L - med), axis=1, keepdims=True) * 1.4826 + 1e-9
    z = (L - med) / mad
    best = xp.argmax(z, axis=0)
    zr = xp.take_along_axis(z, best[None, :], axis=0)[0]
    return zr, rate[keep][best]


class FuseThenDetect:
    def __init__(self, links: list, cfg: FtdConfig | None = None, xp=np):
        """``links``: objects with ``tx_pos``, ``rx_pos`` (e.g. :class:`droneisac.e3trace.SrsLinkGeometry`)."""
        self.cfg = cfg or FtdConfig()
        self.xp = xp
        self.links = list(links)
        c = self.cfg
        if c.extent is None:
            pts = np.array([np.r_[lk.tx_pos[:2]] for lk in links] + [np.r_[lk.rx_pos[:2]] for lk in links])
            lo, hi = pts.min(0) - 60.0, pts.max(0) + 60.0
            c.extent = (float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]))
        x0, x1, y0, y1 = c.extent
        self.gx = np.arange(x0, x1 + 1e-9, c.cell_m)
        self.gy = np.arange(y0, y1 + 1e-9, c.cell_m)
        X, Y = np.meshgrid(self.gx, self.gy, indexing="ij")
        self.grid = np.stack([X, Y, np.full_like(X, c.height_m)], -1)          # [nx, ny, 3]
        G = self.grid.reshape(-1, 3)
        self.path = np.stack([np.linalg.norm(G - lk.tx_pos, axis=1) + np.linalg.norm(G - lk.rx_pos, axis=1)
                              for lk in self.links])                               # [L, n_cells]
        self.dirs = np.stack([(G - lk.tx_pos) / np.linalg.norm(G - lk.tx_pos, axis=1, keepdims=True)
                              + (G - lk.rx_pos) / np.linalg.norm(G - lk.rx_pos, axis=1, keepdims=True)
                              for lk in self.links])                               # [L, n_cells, 3]

    def detect(self, maps: dict) -> list[dict]:
        """``maps``: link index -> (P ``[n_doppler, n_range]``, path axis start and step (m), rate axis).

        Links without a map this CPI are left out. Detections are taken one at a time (strongest
        fused peak first); after each, its range-Doppler cell is blanked on every link and the
        grid is fused again, so a strong target's smear does not hide a weaker one next to it.
        Returns measurements ``{pos, vel, score, n_links, links, z}`` in detection order."""
        xp, c = self.xp, self.cfg
        idx = sorted(maps)
        if len(idx) < c.k_min:
            return []
        self._z, self._rate, self._axis, self._bins = {}, {}, {}, {}
        for li in idx:
            P, (p0, dp), rate = maps[li]
            rate = xp.asarray(rate)
            keep = xp.abs(rate) >= c.notch_mps
            Lg = xp.log10(xp.maximum(xp.asarray(P)[keep], 1e-30))
            med = xp.median(Lg, axis=1, keepdims=True)
            mad = xp.median(xp.abs(Lg - med), axis=1, keepdims=True) * 1.4826 + 1e-9
            self._z[li] = ((Lg - med) / mad).astype(xp.float32)                 # [n_dop_kept, n_range]
            self._rate[li] = rate[keep]
            self._axis[li] = (p0, dp)
            self._bins[li] = xp.asarray(np.rint((self.path[li] - p0) / dp).astype(np.int64))
        out = []
        for _ in range(c.max_peaks):
            score, Z, R = self._fuse(idx)
            cell = int(xp.argmax(score))
            best = float(score[cell])
            if not np.isfinite(best) or best < c.z_fused:
                break
            Zc = Z[:, cell].get() if xp is not np else Z[:, cell]
            Rc = R[:, cell].get() if xp is not np else R[:, cell]
            sup = [idx[k] for k in range(len(idx)) if Zc[k] > c.z_link]
            g = self.grid.reshape(-1, 3)[cell].copy()
            pos = self._refine(g, sup)
            v = self._velocity(cell, sup, [float(Rc[idx.index(li)]) for li in sup])
            self._blank(idx, pos)
            if any(np.linalg.norm((pos - o["pos"])[:2]) < c.nms_m for o in out):
                continue
            if c.require_velocity and v is None:
                continue          # the links' Doppler does not fit one velocity: an ellipse crossing of two targets
            out.append({"pos": pos, "vel": v, "score": best, "n_links": len(sup), "links": sup,
                        "z": [float(Zc[idx.index(li)]) for li in sup]})
        return out

    def _profile(self, li):
        xp = self.xp
        z = self._z[li]
        best = xp.argmax(z, axis=0)
        return xp.take_along_axis(z, best[None, :], axis=0)[0], self._rate[li][best]

    def _fuse(self, idx):
        xp, c = self.xp, self.cfg
        Z, R = [], []
        for li in idx:
            zr, rr = self._profile(li)
            b = self._bins[li]
            n = zr.shape[0]
            zs = xp.full(b.shape, -xp.inf, xp.float32)
            rs = xp.zeros(b.shape, xp.float32)
            for o in range(-c.bin_tolerance, c.bin_tolerance + 1):
                ok = (b + o >= 0) & (b + o < n)
                bb = xp.clip(b + o, 0, n - 1)
                zz = xp.where(ok, zr[bb], -xp.inf)
                better = zz > zs
                rs = xp.where(better, rr[bb], rs)
                zs = xp.maximum(zs, zz)
            Z.append(zs)
            R.append(rs)
        Z = xp.stack(Z)
        R = xp.stack(R)
        L = Z.shape[0]
        lo = int(np.floor(c.trim * L))
        Zs = xp.sort(Z, axis=0)
        fused = Zs[lo:L - lo].mean(axis=0) if L - 2 * lo > 0 else Zs.mean(axis=0)
        support = (Z > c.z_link).sum(axis=0)
        return xp.where(support >= c.k_min, fused, -xp.inf), Z, R

    def _blank(self, idx, pos, half_range: int = 2, half_doppler: int = 2):
        """Blank the detection's range-Doppler cell on every link (successive cancellation)."""
        xp = self.xp
        for li in idx:
            lk = self.links[li]
            p0, dp = self._axis[li]
            z = self._z[li]
            b = int(round((np.linalg.norm(pos - lk.tx_pos) + np.linalg.norm(pos - lk.rx_pos) - p0) / dp))
            lo, hi = max(0, b - half_range), min(z.shape[1], b + half_range + 1)
            if hi <= lo:
                continue
            col = z[:, lo:hi].max(axis=1)
            d = int(xp.argmax(col))
            z[max(0, d - half_doppler):d + half_doppler + 1, lo:hi] = -xp.inf

    def _refine(self, x0, link_ids, search_bins: int = 3, max_move_m: float = 6.0):
        """Gauss-Newton on the path sums read at each supporting link's own profile peak near
        the grid point (parabolic sub-bin), at the grid height."""
        meas = []
        for li in link_ids:
            zr, _ = self._profile(li)
            zr = zr.get() if self.xp is not np else zr
            p0, dp = self._axis[li]
            lk = self.links[li]
            b = int(round((np.linalg.norm(x0 - lk.tx_pos) + np.linalg.norm(x0 - lk.rx_pos) - p0) / dp))
            lo, hi = max(1, b - search_bins), min(len(zr) - 2, b + search_bins)
            if hi < lo:
                continue
            k = lo + int(np.argmax(zr[lo:hi + 1]))
            y0, y1, y2 = zr[k - 1], zr[k], zr[k + 1]
            den = y0 - 2 * y1 + y2
            frac = 0.5 * (y0 - y2) / den if den < 0 else 0.0
            meas.append((lk, p0 + (k + float(np.clip(frac, -0.5, 0.5))) * dp))
        if len(meas) < 3:
            return x0
        x = x0.copy()
        for _ in range(10):
            r = np.array([np.linalg.norm(x - lk.tx_pos) + np.linalg.norm(x - lk.rx_pos) - path for lk, path in meas])
            J = np.array([((x - lk.tx_pos) / np.linalg.norm(x - lk.tx_pos) + (x - lk.rx_pos) / np.linalg.norm(x - lk.rx_pos))[:2]
                          for lk, _ in meas])
            step = np.linalg.lstsq(J, -r, rcond=None)[0]
            x[:2] += step
            if np.linalg.norm(step) < 0.01:
                break
        return x if np.linalg.norm((x - x0)[:2]) <= max_move_m else x0

    def _velocity(self, cell, link_ids, rates):
        max_res = self.cfg.rate_tol_mps
        A = np.array([self.dirs[li, cell] for li in link_ids])
        b = np.asarray(rates)
        A2 = A[:, :2]                                       # grid is a horizontal layer: solve (vx, vy)
        while len(b) >= 3:
            v, *_ = np.linalg.lstsq(A2, b, rcond=None)
            res = np.abs(A2 @ v - b)
            if res.max() <= max_res:
                return np.array([v[0], v[1], 0.0])
            k = int(np.argmax(res))
            A2, b = np.delete(A2, k, 0), np.delete(b, k)
        return None
