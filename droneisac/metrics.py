"""Scoring aligned with NVIDIA's aerial-isac-sdk, so results here and there are comparable.

Track level (:func:`score_tracks`): estimates and truths are assigned frame by frame
(Hungarian, horizontal distance, gate ``match_distance_m`` = 3 m as in the SDK).

* ``target_tracked``  share of target-frames that have an assigned estimate
* ``false_per_frame`` unassigned estimates per frame (ghosts or duplicate tracks)
* ``frames_with_false_track``, ``false_track_share``
* ``horizontal_rmse_m``, ``horizontal_median_m``, ``within_1m``, ``vertical_rmse_m``
* ``gospa_m``         GOSPA per frame (p = 2, c = gate, alpha = 2), averaged

Detection level (:func:`score_detections`): a detection matches a truth return when its
bistatic excess path and range rate are both inside the gates.

The definitions follow the SDK documentation; the code is an independent implementation.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

MATCH_DISTANCE_M = 3.0


def _assign(est: np.ndarray, tru: np.ndarray, gate: float):
    if len(est) == 0 or len(tru) == 0:
        return [], np.zeros((0,))
    D = np.linalg.norm(tru[:, None, :2] - est[None, :, :2], axis=-1)
    r, c = linear_sum_assignment(np.where(D <= gate, D, 1e9))
    ok = D[r, c] <= gate
    return list(zip(r[ok], c[ok])), D[r[ok], c[ok]]


def score_tracks(estimates: list, truths: list, match_distance_m: float = MATCH_DISTANCE_M) -> dict:
    """``estimates[f]`` and ``truths[f]`` are ``[n, 3]`` position arrays for frame ``f``."""
    nt = nm = nr = nf = nff = 0
    hor, ver, gospa = [], [], []
    c = match_distance_m
    for est, tru in zip(estimates, truths):
        est = np.asarray(est, float).reshape(-1, 3)
        tru = np.asarray(tru, float).reshape(-1, 3)
        pairs, d = _assign(est, tru, c)
        false = len(est) - len(pairs)
        miss = len(tru) - len(pairs)
        nt += len(tru)
        nm += len(pairs)
        nr += len(est)
        nf += false
        nff += false > 0
        hor.extend(d.tolist())
        ver.extend(est[j, 2] - tru[i, 2] for i, j in pairs)
        gospa.append(np.sqrt(np.sum(d ** 2) + c ** 2 / 2 * (false + miss)))
    n = max(len(gospa), 1)
    hor, ver = np.asarray(hor), np.asarray(ver)
    return {
        "frames": len(gospa),
        "reported_per_frame": nr / n,
        "target_tracked": nm / max(nt, 1),
        "false_per_frame": nf / n,
        "frames_with_false_track": nff / n,
        "false_track_share": nf / nr if nr else None,
        "horizontal_rmse_m": float(np.sqrt(np.mean(hor ** 2))) if hor.size else None,
        "horizontal_median_m": float(np.median(hor)) if hor.size else None,
        "within_1m": float(np.mean(hor < 1.0)) if hor.size else None,
        "vertical_rmse_m": float(np.sqrt(np.mean(ver ** 2))) if ver.size else None,
        "gospa_m": float(np.mean(gospa)) if gospa else None,
        "match_distance_m": c,
    }


def score_detections(dets: list, truth_fn, cpi_times=None, range_gate_m: float = 3.0,
                     rate_gate_mps: float = 1.0) -> dict:
    """``dets``: objects with ``t_s, excess_path_m, rate_mps``; ``truth_fn(t)`` returns a list of
    ``(excess_path_m, rate_mps)`` for every target at time ``t``."""
    by_t = {}
    for d in dets:
        by_t.setdefault(round(d.t_s, 6), []).append(d)
    for t in (cpi_times if cpi_times is not None else []):
        by_t.setdefault(round(float(t), 6), [])
    n_true = n_hit = n_false = 0
    err_r, err_v = [], []
    for t, ds in by_t.items():
        truths = truth_fn(t)
        used = set()
        for (pr, vr) in truths:
            n_true += 1
            best = None
            for k, d in enumerate(ds):
                if k in used:
                    continue
                if abs(d.excess_path_m - pr) <= range_gate_m and abs(d.rate_mps - vr) <= rate_gate_mps:
                    if best is None or abs(d.excess_path_m - pr) < abs(ds[best].excess_path_m - pr):
                        best = k
            if best is not None:
                used.add(best)
                n_hit += 1
                err_r.append(ds[best].excess_path_m - pr)
                err_v.append(ds[best].rate_mps - vr)
        n_false += len(ds) - len(used)
    n_cpi = max(len(by_t), 1)
    return {
        "cpis": len(by_t),
        "detection_probability": n_hit / max(n_true, 1),
        "false_alarms_per_cpi": n_false / n_cpi,
        "range_rmse_m": float(np.sqrt(np.mean(np.square(err_r)))) if err_r else None,
        "rate_rmse_mps": float(np.sqrt(np.mean(np.square(err_v)))) if err_v else None,
    }
