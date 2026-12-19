"""Demo scenario: three gNB sites, one illuminator, mixed drone types."""
from __future__ import annotations

import numpy as np

from .config import Node, Link
from .targets import library, Target, Trajectory
from .channel import make_clutter


def three_site_network():
    A = Node("A", (0.0, 0.0, 25.0), 30.0)
    Bn = Node("B", (600.0, 0.0, 25.0), 150.0)
    Cn = Node("C", (300.0, 520.0, 25.0), 270.0)
    links = [
        Link(A, A),                                                # monostatic (full-duplex panel)
        Link(A, Bn, timing_offset_ns=35.0, cfo_hz=6.0),             # bistatic, A's DL received at B
        Link(A, Cn, timing_offset_ns=-20.0, cfo_hz=-4.0),           # bistatic, A's DL received at C
    ]
    return [A, Bn, Cn], links


def demo_targets():
    L = library()
    T = []

    def add(name, wps, tid):
        T.append(Target(L[name], Trajectory(wps), tid, 1000 + tid))

    add("mini_quad_plastic", [(0, 250, 330, 60), (3, 280, 300, 60), (6.5, 280, 300, 60), (8, 290, 290, 62)], 1)
    add("printed_pla_quad", [(0, 150, 100, 80), (8, 250, 180, 80)], 2)
    add("fpv_carbon", [(0, 400, 150, 40), (8, 260, 293, 40)], 3)
    add("fixed_wing_foam", [(0, 100, 250, 120), (8, 244, 250, 120)], 4)
    add("hexa_carbon_heavy", [(0, 420, 280, 100), (8, 380, 220, 100)], 5)
    add("vtol_fiberglass", [(0, 200, 50, 90), (8, 400, 90, 90)], 6)
    add("bird", [(0, 330, 120, 45), (8, 350, 200, 50)], 7)
    add("car", [(0, 100, 30, 1), (8, 250, 90, 1)], 8)
    return T


def demo_clutter(seed=3):
    return make_clutter(np.random.default_rng(seed))


def three_sector_site(site: str, pos, first_boresight_deg: float = 30.0, **node_kw) -> list:
    """A site with three sensing sectors 120 degrees apart (one ``Node`` each, sharing ``site``); pool their
    detections with :func:`droneisac.localize.pool_sectors` before tracking (Tier 6 item 6.7)."""
    return [Node(f"{site}{k + 1}", tuple(pos), (first_boresight_deg + 120.0 * k) % 360.0, site=site, **node_kw)
            for k in range(3)]
