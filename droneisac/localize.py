"""Monostatic, bistatic and multistatic localization.

  * Monostatic:  x = rx + (p/2) u
  * Bistatic:    range from rx  R = (p^2 - L^2) / (2 (p - d.u)),  d = tx - rx
  * Multistatic: per-link candidates are grouped, then refined by
                 Gauss-Newton on all path sums (about 1 m accuracy each) plus
                 the angles (weak). With 3+ Doppler measurements the full 3D
                 velocity vector comes from one CPI:  rate_i = (u_tx + u_rx) . v
"""
from __future__ import annotations

import numpy as np

from .config import Link

SIGMA_PATH = 1.0               # m, after peak interpolation
PATH_GATE_M = 4.0              # max path-sum residual for a link to stay in a fused group
SIGMA_ANG_AZ = np.deg2rad(1.5)
SIGMA_ANG_EL = np.deg2rad(4.0)  # only 4 vertical elements


def single_link_position(m: dict, link: Link) -> np.ndarray | None:
    u = m["u"]
    if link.tx is link.rx:
        return link.rx.pos + 0.5 * m["path"] * u
    d = link.tx.pos - link.rx.pos   # also exact for a co-sited sensing RU a few metres away
    L = np.linalg.norm(d)
    p = m["path"]
    den = 2 * (p - d @ u)
    if p <= L or den <= 1e-6:
        return None
    R = (p ** 2 - L ** 2) / den
    return link.rx.pos + R * u


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def _residuals(x, meas, links, use_angles=True):
    r = []
    for m in meas:
        lk = links[m["link"]]
        p = np.linalg.norm(x - lk.tx.pos) + np.linalg.norm(x - lk.rx.pos)
        r.append((p - m["path"]) / SIGMA_PATH)
        if use_angles:
            v = x - lk.rx.pos
            R = np.linalg.norm(v)
            u = m["u"]
            h = _unit(np.cross([0, 0, 1.0], u))
            vv = np.cross(u, h)
            e = v / R                                   # small-angle error components
            r.extend([(e @ h) / SIGMA_ANG_AZ, (e @ vv) / SIGMA_ANG_EL])
    return np.asarray(r)


def refine(x0, meas, links, iters=8):
    x = np.asarray(x0, float).copy()
    for _ in range(iters):
        r0 = _residuals(x, meas, links)
        J = np.zeros((len(r0), 3))
        for j in range(3):
            dx = np.zeros(3)
            dx[j] = 0.05
            J[:, j] = (_residuals(x + dx, meas, links) - r0) / 0.05
        JtJ = J.T @ J + 1e-6 * np.eye(3)
        step = np.linalg.solve(JtJ, -J.T @ r0)
        x += step
        if np.linalg.norm(step) < 0.01:
            break
    cov = np.linalg.inv(J.T @ J + 1e-6 * np.eye(3))
    return x, cov


def velocity_from_rates(x, meas, links, max_res=2.5):
    """Least-squares 3D velocity from per-link path rates, with outlier removal
    (a rotor line can be stronger than a slow body line)."""
    rows, b = [], []
    for m in meas:
        if not np.isfinite(m.get("path_rate", np.nan)):
            continue
        lk = links[m["link"]]
        rows.append(_unit(x - lk.tx.pos) + _unit(x - lk.rx.pos))
        b.append(m["path_rate"])
    A, b = np.asarray(rows), np.asarray(b)
    while len(b) >= 3:
        if np.linalg.cond(A) > 50:
            return None
        v, *_ = np.linalg.lstsq(A, b, rcond=None)
        res = np.abs(A @ v - b)
        if res.max() <= max_res:
            return v if np.linalg.norm(v) < 60 else None
        k = int(np.argmax(res))
        A, b = np.delete(A, k, 0), np.delete(b, k)
    return None


def fuse(link_outputs: list[dict], links: dict, gate_m: float = 45.0, multistatic: bool = True):
    """Turn per-link detections into position measurements.

    multistatic=False: each monostatic detection is its own measurement.
    multistatic=True : candidates from all links are grouped (one detection
    per link per group) and jointly refined.
    """
    cands = []
    for out in link_outputs:
        lk = links[out["link"]]
        if not multistatic and not lk.monostatic:
            continue
        for m in out["detections"]:
            x = single_link_position(m, lk)
            if x is None or x[2] < -5 or x[2] > 600:
                continue
            cands.append((x, m))
    # strongest first; monostatic preferred as a seed
    cands.sort(key=lambda c: (not c[1]["mono"], -c[1]["snr_db"]))
    used = [False] * len(cands)
    fused = []
    for i, (x, m) in enumerate(cands):
        if used[i]:
            continue
        group = [m]
        used[i] = True
        links_in = {m["link"]}
        if multistatic:
            for j in range(i + 1, len(cands)):
                xj, mj = cands[j]
                if used[j] or mj["link"] in links_in:
                    continue
                if np.linalg.norm(xj - x) < gate_m:
                    group.append(mj)
                    links_in.add(mj["link"])
                    used[j] = True
        hover_support = {"stripe", "static_change"} & set(m.get("support", [m["kind"]]))
        if multistatic and len(group) == 1 and m["kind"] == "point" and not np.isfinite(m["path_rate"]) \
                and not hover_support:
            continue   # lone single-link hit next to the MTI notch: usually clutter leakage
                       # (hovering drones are kept: they come through the stripe / static-change detectors)
        xr, cov = refine(x, group, links)
        # association gate: every member's path sum must fit the fused position
        # (rejects ghost pairings between different targets on different links)
        while len(group) > 1:
            res = [abs(np.linalg.norm(xr - links[g["link"]].tx.pos) + np.linalg.norm(xr - links[g["link"]].rx.pos)
                       - g["path"]) for g in group]
            k = int(np.argmax(res))
            if res[k] <= PATH_GATE_M or group[k] is m:
                break
            bad = group.pop(k)
            links_in.discard(bad["link"])
            for j, (_, mj) in enumerate(cands):
                if mj is bad:
                    used[j] = False
            xr, cov = refine(x, group, links)
        if not np.all(np.isfinite(xr)) or np.linalg.norm(xr - x) > 3 * gate_m:
            xr, cov = x, _single_cov(m, links[m["link"]], x)
        if len(group) == 1:
            cov = _single_cov(m, links[m["link"]], xr)
        v = velocity_from_rates(xr, group, links) if multistatic else None
        fused.append({"pos": xr, "cov": cov, "vel": v, "n_links": len(group),
                      "links": sorted(links_in), "meas": group,
                      "kinds": sorted({g["kind"] for g in group}),
                      "snr_db": max(g["snr_db"] for g in group)})
    return fused


def _single_cov(m, lk, x):
    R = np.linalg.norm(x - lk.rx.pos)
    u = m["u"]
    h = _unit(np.cross([0, 0, 1.0], u)) if abs(u[2]) < 0.99 else np.array([1.0, 0, 0])
    vv = np.cross(u, h)
    sr = SIGMA_PATH / (2 if lk.monostatic else 1) * 1.5
    E = np.stack([u, h, vv], 1)
    D = np.diag([sr ** 2, (R * SIGMA_ANG_AZ) ** 2, (R * SIGMA_ANG_EL) ** 2])
    return E @ D @ E.T
