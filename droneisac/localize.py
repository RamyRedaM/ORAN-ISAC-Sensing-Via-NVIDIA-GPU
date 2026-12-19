"""Monostatic, bistatic and multistatic localization.

  * Monostatic:  x = rx + (p/2) u
  * Bistatic:    range from rx  R = (p^2 - L^2) / (2 (p - d.u)),  d = tx - rx
  * Multistatic: per-link candidates are associated jointly (all pairings
                 scored on path sums and angles, best disjoint set kept), then
                 refined by Gauss-Newton on all path sums (about 1 m accuracy
                 each) plus the angles (weak). With 3+ Doppler measurements the full 3D
                 velocity vector comes from one CPI:  rate_i = (u_tx + u_rx) . v
"""
from __future__ import annotations

import numpy as np

from .config import Link

SIGMA_PATH = 1.0               # m, after peak interpolation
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


VZ_MAX = 8.0   # m/s: above small-UAS climb and sink rates


def velocity_from_rates(x, meas, links, max_res=2.5, vz_max=VZ_MAX):
    """Least-squares 3D velocity from per-link path rates, with outlier removal
    (a rotor line can be stronger than a slow body line).

    With three links the fit is exact, so the residual test cannot see one wrong rate. The
    vertical speed can: ground-based links observe it weakly, so a wrong rate (typically a
    rotor line picked while the slow body sits inside the MTI notch) lands mostly in v_z. A
    solution climbing or sinking faster than ``vz_max`` is returned as None."""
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
            if np.linalg.norm(v) >= 60 or (vz_max is not None and abs(v[2]) > vz_max):
                return None
            return v
        k = int(np.argmax(res))
        A, b = np.delete(A, k, 0), np.delete(b, k)
    return None


ASSOC_GAIN = 11.34             # chi-square, 3 dof, 99 %: reward per associated link and per-member gate


def _member_cost(x, m, links):
    """Normalised squared residual of one detection (path sum + two angles) at position x."""
    return float(np.sum(_residuals(x, [m], links) ** 2))


def _associate(cands, links, gate_m):
    """Multistatic data association.

    Every combination of at most one detection per link whose single-link positions lie within
    gate_m of each other is a hypothesis. Each one is refined jointly; r_i^2 is a member's
    normalised residual (path sum and both angles) and members above ASSOC_GAIN are not allowed.
    The score is
    sum(ASSOC_GAIN - r_i^2) - ASSOC_GAIN (a lone detection scores 0), and the disjoint set with
    the highest total is kept. Unlike first-come grouping, this compares all pairings, so two
    drones a few metres apart do not swap links and produce a ghost between them. The angle terms
    matter: with three links the three path sums alone can always be fitted.
    """
    by_link = {}
    for idx, (x, m) in enumerate(cands):
        by_link.setdefault(m["link"], []).append(idx)
    names = list(by_link)
    hyps = []

    def grow(li, members):
        if li == len(names):
            if members:
                hyps.append(tuple(members))
            return
        grow(li + 1, members)
        for i in by_link[names[li]]:
            if all(np.linalg.norm(cands[i][0] - cands[j][0]) < gate_m for j in members):
                grow(li + 1, members + [i])

    grow(0, [])
    scored = []
    for h in hyps:
        seed = min(h, key=lambda i: (not cands[i][1]["mono"], -cands[i][1]["snr_db"]))
        group = [cands[i][1] for i in h]
        if len(h) == 1:
            scored.append((0.0, h, seed, cands[seed][0], None))
            continue
        xr, cov = refine(cands[seed][0], group, links)
        if not np.all(np.isfinite(xr)):
            continue
        c = [_member_cost(xr, g, links) for g in group]
        if max(c) > ASSOC_GAIN:
            continue
        scored.append((sum(ASSOC_GAIN - ci for ci in c) - ASSOC_GAIN, h, seed, xr, cov))
    return _best_partition(scored, len(cands))


def _best_partition(scored, n_det, max_nodes=50_000):
    """Choose disjoint hypotheses that cover every detection once and maximise the total score
    (weighted exact cover; every detection also has a single-link hypothesis, so a cover always
    exists). A best-first greedy pick is not enough: one ghost group can score higher than either
    of the two correct groups it blocks, yet lower than both together.

    Detections that share no hypothesis are independent, so the search runs per connected
    component (a few detections each). If a component exceeds the node budget, the best cover
    found so far is completed greedily."""
    parent = list(range(n_det))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for s in scored:
        h = s[1]
        for i in h[1:]:
            parent[find(i)] = find(h[0])
    comps = {}
    for k, s in enumerate(scored):
        comps.setdefault(find(s[1][0]), []).append(k)
    picks = []
    for ks in comps.values():
        dets = sorted({i for k in ks for i in scored[k][1]})
        by_det = {i: sorted((k for k in ks if i in scored[k][1]), key=lambda k: -scored[k][0]) for i in dets}
        best = {"score": -np.inf, "pick": None}
        nodes = [0]

        def dfs(covered, pick, score):
            nodes[0] += 1
            free = [i for i in dets if i not in covered]
            if not free:
                if score > best["score"]:
                    best["score"], best["pick"] = score, list(pick)
                return
            if nodes[0] > max_nodes or score + ASSOC_GAIN * len(free) <= best["score"]:
                return
            for k in by_det[free[0]]:
                h = scored[k][1]
                if covered.isdisjoint(h):
                    pick.append(k)
                    dfs(covered | set(h), pick, score + scored[k][0])
                    pick.pop()

        dfs(frozenset(), [], 0.0)
        if best["pick"] is None:          # budget exhausted before any full cover: greedy
            taken, best["pick"] = set(), []
            for k in sorted(ks, key=lambda k: -scored[k][0]):
                if taken.isdisjoint(scored[k][1]):
                    taken |= set(scored[k][1])
                    best["pick"].append(k)
        picks.extend(best["pick"])
    return [(scored[k][1], scored[k][2], scored[k][3], scored[k][4]) for k in picks]


_LEGACY_PATH_GATE_M = 4.0


def _fuse_greedy(cands, links, gate_m):
    """Legacy first-come grouping (v0.4.0 and earlier), kept for the association ablation in
    scripts/tracker_benchmark.py. Seeds are taken strongest first and pull the first candidate
    of each other link inside gate_m."""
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
        for j in range(i + 1, len(cands)):
            xj, mj = cands[j]
            if used[j] or mj["link"] in links_in:
                continue
            if np.linalg.norm(xj - x) < gate_m:
                group.append(mj)
                links_in.add(mj["link"])
                used[j] = True
        hover_support = {"stripe", "static_change"} & set(m.get("support", [m["kind"]]))
        if len(group) == 1 and m["kind"] == "point" and not np.isfinite(m["path_rate"]) \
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
            if res[k] <= _LEGACY_PATH_GATE_M or group[k] is m:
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
        v = velocity_from_rates(xr, group, links)
        fused.append({"pos": xr, "cov": cov, "vel": v, "n_links": len(group),
                      "links": sorted(links_in), "meas": group,
                      "kinds": sorted({g["kind"] for g in group}),
                      "snr_db": max(g["snr_db"] for g in group)})
    return fused


def fuse(link_outputs: list[dict], links: dict, gate_m: float = 45.0, multistatic: bool = True,
         association: str = "global"):
    """Turn per-link detections into position measurements.

    multistatic=False: each monostatic detection is its own measurement.
    multistatic=True : detections from all links are associated jointly (see _associate),
    at most one per link per target, and each group is refined by Gauss-Newton.
    association="greedy" selects the legacy first-come grouping (ablation only).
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
    if multistatic and association == "greedy":
        return _fuse_greedy(cands, links, gate_m)
    if multistatic:
        groups = _associate(cands, links, gate_m)
    else:
        groups = [((i,), i, cands[i][0], None) for i in range(len(cands))]
    groups.sort(key=lambda g: (not cands[g[1]][1]["mono"], -cands[g[1]][1]["snr_db"]))
    fused = []
    for h, seed, xr, cov in groups:
        x, m = cands[seed]
        group = [cands[i][1] for i in h]
        hover_support = any({"stripe", "static_change"} & set(g.get("support", [g["kind"]])) for g in group)
        no_doppler = all(g["kind"] == "point" and not np.isfinite(g["path_rate"]) for g in group)
        if multistatic and no_doppler and not hover_support:
            continue   # point hits next to the MTI notch on every link: clutter leakage (swaying trees)
                       # (hovering drones are kept: they come through the stripe / static-change detectors)
        if len(group) == 1:
            xr, cov = x, _single_cov(m, links[m["link"]], x)
        elif np.linalg.norm(xr - x) > 3 * gate_m:
            xr, cov = x, _single_cov(m, links[m["link"]], x)
        v = velocity_from_rates(xr, group, links) if multistatic else None
        rates = []
        for g in group:
            if np.isfinite(g.get("path_rate", np.nan)):
                lk = links[g["link"]]
                rates.append((g["link"], _unit(xr - lk.tx.pos) + _unit(xr - lk.rx.pos), float(g["path_rate"])))
        fused.append({"pos": xr, "cov": cov, "vel": v, "rates": rates, "n_links": len(group),
                      "links": sorted({g["link"] for g in group}), "meas": group,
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


def pool_sectors(meas: list[dict], blind_rate: float, range_tol_m: float = 3.0, rate_tol_mps: float = 2.0,
                   hover_guard_m: float = 12.0) -> list[dict]:
    """Pool the sectors of one site into a 360-degree view before tracking: one detection per target
    (Tier 6 item 6.7, v0.14.1; written for the TR 38.765 profile in v0.12.0).

    ``meas``: ``fuse(..., multistatic=False)`` output of all the site's sectors; ``blind_rate``: one Doppler
    ambiguity interval in path rate (``wavelength / pri``).

    * The sectors measure the same range and Doppler for a target, and a target is also seen weakly
      through a neighbouring sector's back lobe, where a planar array cannot tell front from back:
      that copy has the right range and Doppler but a wrong angle. Copies are ranked by received
      power (``amp2_re``) so the sector facing the target wins; a detection with Doppler outranks
      one without (hover and clutter-map change detectors report a change ratio, not a power).
    * Path rates are compared modulo the blind rate (one Doppler ambiguity interval), so an aliased
      copy of a fast target is recognised.
    * A detection without Doppler within ``hover_guard_m`` of a moving detection at the same site is
      the moving target leaking into the clutter-map change detector, not a second target.
    """
    def has_doppler(m):                    # only the moving-target detector measures Doppler; the change
        g = m["meas"][0]                     # detector reports rate 0 by construction
        return g["kind"] == "point" and bool(np.isfinite(g.get("path_rate", np.nan)))

    def rate_diff(a, b):
        d = abs(a - b) % blind_rate
        return min(d, blind_rate - d)

    ranked = sorted(meas, key=lambda m: (not has_doppler(m), -m["meas"][0].get("amp2_re", 0.0)))
    kept = []
    for m in ranked:
        g = m["meas"][0]
        r = 0.5 * g["path"]
        q = g["path_rate"] if has_doppler(m) else np.nan
        dup = False
        for k in kept:
            gk = k["meas"][0]
            rk, qk = 0.5 * gk["path"], (gk["path_rate"] if has_doppler(k) else np.nan)
            if not np.isfinite(q) and np.isfinite(qk) and abs(r - rk) <= hover_guard_m:
                dup = True
            elif abs(r - rk) <= range_tol_m and (not np.isfinite(q) or not np.isfinite(qk)
                                                 or rate_diff(q, qk) <= 2 * rate_tol_mps):
                dup = True
            if dup:
                break
        if not dup:
            kept.append(m)
    return kept
