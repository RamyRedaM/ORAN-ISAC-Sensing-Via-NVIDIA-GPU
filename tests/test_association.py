"""Multistatic association: closely spaced drones must not produce ghost positions."""
import numpy as np

from droneisac.config import Node, Link
from droneisac.localize import fuse, _unit
from droneisac import stonesoup_trackers as S


def _links():
    A = Node("A", (0, 0, 25), 30)
    B = Node("B", (600, 0, 25), 150)
    Cn = Node("C", (300, 520, 25), 270)
    links = [Link(A, A), Link(A, B), Link(A, Cn)]
    return links, {lk.name: lk for lk in links}


def _outputs(links, truths, rng, ang_sd_deg=0.3, path_sd=0.1, vel=(-10.0, -10.0, 0.0)):
    outs = []
    for lk in links:
        dets = []
        for k, x in enumerate(truths):
            p = np.linalg.norm(x - lk.tx.pos) + np.linalg.norm(x - lk.rx.pos) + rng.normal(0, path_sd)
            u = _unit(x - lk.rx.pos + rng.normal(0, np.deg2rad(ang_sd_deg) * np.linalg.norm(x - lk.rx.pos), 3))
            rate = float((_unit(x - lk.tx.pos) + _unit(x - lk.rx.pos)) @ np.asarray(vel))
            dets.append({"link": lk.name, "path": p, "u": u, "mono": lk.monostatic, "kind": "point",
                         "snr_db": 20.0 + 3 * k + rng.normal(), "path_rate": rate})
        rng.shuffle(dets)
        outs.append({"link": lk.name, "detections": dets})
    return outs


def test_global_association_has_no_ghosts():
    links, lbn = _links()
    rng = np.random.default_rng(7)
    ghosts = {"greedy": 0, "global": 0}
    for trial in range(10):
        c = np.array([270.0, 240.0, 60.0]) + rng.normal(0, 10, 3) * [1, 1, 0]
        truths = [c + k * np.array([15.0, 8.0, 0.0]) for k in range(3)]
        outs = _outputs(links, truths, rng)
        for assoc in ghosts:
            for z in fuse(outs, lbn, multistatic=True, association=assoc):
                err = min(np.linalg.norm(z["pos"] - t) for t in truths)
                if z["n_links"] > 1 and err > 5:
                    ghosts[assoc] += 1
    assert ghosts["global"] == 0
    assert ghosts["greedy"] >= ghosts["global"]


def test_global_association_uses_all_links():
    links, lbn = _links()
    rng = np.random.default_rng(3)
    truths = [np.array([280.0, 250.0, 60.0]), np.array([295.0, 258.0, 60.0])]
    fused = fuse(_outputs(links, truths, rng), lbn, multistatic=True)
    assert len(fused) == 2
    assert all(z["n_links"] == 3 for z in fused)
    for t in truths:
        assert min(np.linalg.norm(z["pos"] - t) for z in fused) < 2.0


def test_gnn_tracker_runs_on_fused_sequence():
    links, lbn = _links()
    rng = np.random.default_rng(5)
    seq, truth = [], []
    for f in range(12):
        tr = [np.array([280.0 - f, 250.0 - f, 60.0]), np.array([295.0 - f, 258.0 - f, 60.0])]   # 10 m/s per axis
        seq.append((0.1 * f, fuse(_outputs(links, tr, rng), lbn, multistatic=True)))
        truth.append(np.array(tr))
    est = S.run_gnn(seq)
    assert len(est) == 12 and est[-1].shape == (2, 3)
    assert max(min(np.linalg.norm(e - t) for e in est[-1]) for t in truth[-1]) < 3.0
