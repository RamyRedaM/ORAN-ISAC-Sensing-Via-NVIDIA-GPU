"""Tier 6, release v0.14.1: fusion across sites (6.4), sensing scheduler (6.6), sector pooling (6.7)."""
import numpy as np

from droneisac.localize import pool_sectors
from droneisac.scenario import three_sector_site
from droneisac.sensing_scheduler import TS22137_REFRESH_S, CostModel, doppler_floor_mps, plan, tradeoff
from droneisac.tr38765 import Profile, combine_sites, neighbor_nodes


def _m(pos, snr, site_link="S1", weak=False, rate=3.0):
    g = {"kind": "point", "path_rate": rate, "amp2_re": 10 ** (snr / 10), "path": 2 * float(np.linalg.norm(pos)), "link": site_link}
    if weak:
        g["weak"] = True
    return {"pos": np.asarray(pos, float), "snr_db": float(snr), "meas": [g]}


# ----------------------------------------------------------------------------------------------- 6.4
def test_neighbour_sites_face_the_centre():
    p = Profile(neighbor_sites=3)
    ns = neighbor_nodes(p)
    assert len(ns) == 3 and len(neighbor_nodes(Profile(neighbor_sites=6))) == 6 and neighbor_nodes(Profile()) == []
    for n in ns:
        to_centre = np.degrees(np.arctan2(-n.pos[1], -n.pos[0])) % 360
        assert abs((n.boresight_az_deg - to_centre + 180) % 360 - 180) < 1e-6
        assert abs(np.hypot(n.pos[0], n.pos[1]) - p.isd_m) < 1e-6


def test_fusion_modes():
    centre = [_m((50, 0, 60), 30)]
    a = [_m((0, 120, 80), 18), _m((0, -400, 80), 40)]            # a weak-ish UAV; and a strong echo outside the cell
    b = [_m((5, 118, 82), 12, weak=True)]                       # the same UAV seen weakly by a second neighbour
    c = [_m((-100, -60, 90), 27)]                               # a clear echo seen by one neighbour only
    sm = {"centre": centre, "site1": a, "site3": b, "site5": c}
    got = {mode: combine_sites(sm, Profile(neighbor_sites=3, fusion=mode)) for mode in ("centre", "hard", "hybrid")}
    assert len(got["centre"]) == 1
    assert len(got["hard"]) == 3                                # centre + both strong in-cell neighbours, not (0, -400)
    hy = got["hybrid"]
    assert len(hy) == 3
    fused = [m for m in hy if len(m.get("soft_sites", [])) >= 2]
    assert len(fused) == 1 and fused[0]["soft_sites"] == ["site1", "site3"]
    assert np.linalg.norm(fused[0]["pos"] - np.array([0, 120, 80])) < 3.0
    assert any(np.allclose(m["pos"], (-100, -60, 90)) for m in hy)     # 27 dB >= solo threshold


def test_hybrid_needs_two_sites_for_a_weak_or_modest_neighbour():
    sm = {"centre": [], "site1": [_m((0, 120, 80), 18)]}
    assert combine_sites(sm, Profile(neighbor_sites=3, fusion="hybrid")) == []
    assert len(combine_sites(sm, Profile(neighbor_sites=3, fusion="hard"))) == 1


# ----------------------------------------------------------------------------------------------- 6.6
def test_cost_model():
    c = CostModel()
    assert abs(c.resource_share(128, 0.1) - 128 * 0.5e-3 / 14 / 0.1) < 1e-12        # 4.6 %
    assert c.resource_share(128, 1.0) < 0.005
    assert 350e6 < c.cell_dl_bps < 380e6


def test_plan_picks_the_shortest_cpi_that_meets_the_target():
    measured = {32: {"missed_detection": 0.3}, 64: {"missed_detection": 0.04}, 128: {"missed_detection": 0.02},
                256: {"missed_detection": 0.01}}
    rows = {r["service"]: r for r in plan(measured)}
    assert rows["category 1"]["occasions"] == 64 and rows["category 1"]["within_share"]
    assert rows["category 3"]["occasions"] == 64                   # 50 ms fits 64 slots (32 ms), not 128
    assert set(rows) == set(TS22137_REFRESH_S)
    tr = tradeoff(measured, 0.1)
    assert [r["occasions"] for r in tr] == [32, 64, 128]           # 256 slots (128 ms) do not fit in 100 ms


def test_doppler_floor_halves_when_the_cpi_doubles():
    lam = 3e8 / 4e9
    assert abs(doppler_floor_mps(64, lam) / doppler_floor_mps(128, lam) - 2.0) < 1e-12


# ----------------------------------------------------------------------------------------------- 6.7
def test_three_sector_site():
    s = three_sector_site("X", (0.0, 0.0, 25.0))
    assert [n.boresight_az_deg for n in s] == [30.0, 150.0, 270.0] and {n.site for n in s} == {"X"}


def test_pool_sectors_keeps_one_copy_per_target():
    front = _m((100, 0, 50), 30, "S1")
    back = _m((100, 0, 50), 12, "S2")                          # the same target through a back lobe
    other = _m((-80, 60, 90), 25, "S2")
    kept = pool_sectors([back, front, other], blind_rate=30.0)
    assert len(kept) == 2 and kept[0] is front
