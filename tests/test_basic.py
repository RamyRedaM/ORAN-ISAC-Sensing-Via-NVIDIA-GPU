import numpy as np

from droneisac.config import NRConfig, Node, Link
from droneisac.targets import library, Target, Trajectory, material_reflectivity
from droneisac.channel import make_clutter, simulate_cpi
from droneisac.processing import process_cpi, LinkState
from droneisac.localize import single_link_position, fuse
from droneisac.pipeline import _match


def test_plastic_reflects_less_than_metal():
    lam = 3e8 / 3.5e9
    assert material_reflectivity("abs_plastic", 0.0015, lam) < 0.05
    assert material_reflectivity("epp_foam", 0.008, lam) < 1e-3
    # thin plastic is more visible at FR2
    assert material_reflectivity("abs_plastic", 0.0015, 3e8 / 26e9) > material_reflectivity("abs_plastic", 0.0015, lam)


def _setup():
    cfg = NRConfig()
    A = Node("A", (0, 0, 25), 30)
    Bn = Node("B", (600, 0, 25), 150)
    tg = Target(library()["mini_quad_plastic"], Trajectory([(0, 250, 200, 60), (10, 310, 200, 60)]), 1, 1)
    return cfg, A, Bn, tg


def test_monostatic_detects_plastic_quad():
    cfg, A, _, tg = _setup()
    rng = np.random.default_rng(0)
    link = Link(A, A)
    H, truth = simulate_cpi(cfg, link, [tg], make_clutter(rng), 0.0, rng)
    out = process_cpi(H, cfg, link, LinkState())
    hits = [d for d in out["detections"] if _match(d, truth, cfg)]
    assert hits
    x = single_link_position(hits[0], link)
    assert np.linalg.norm(x[:2] - tg.position(0.032)[0][:2]) < 15


def test_bistatic_sync_and_fusion():
    cfg, A, Bn, tg = _setup()
    rng = np.random.default_rng(1)
    cl = make_clutter(rng)
    links = [Link(A, A), Link(A, Bn, timing_offset_ns=40, cfo_hz=5)]
    outs = []
    for lk in links:
        H, truth = simulate_cpi(cfg, lk, [tg], cl, 0.0, rng)
        o = process_cpi(H, cfg, lk, LinkState())
        outs.append(o)
    assert abs(outs[1]["sync"]["timing_ns"] - 40) < 2
    assert abs(outs[1]["sync"]["cfo_hz"] - 5) < 0.1
    fused = fuse(outs, {lk.name: lk for lk in links}, multistatic=True)
    best = min(fused, key=lambda f: np.linalg.norm(f["pos"] - tg.position(0.032)[0]))
    assert best["n_links"] == 2
    assert np.linalg.norm(best["pos"] - tg.position(0.032)[0]) < 8
