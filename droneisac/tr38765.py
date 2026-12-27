"""TR 38.765 (Rel-20) drone-sensing evaluation profile and scorecard (Tier 4, item 4.1).

The profile follows TR 38.765 Annex A for gNB monostatic sensing of small UAVs, FR1:
UMa-AV, 500 m inter-site distance, 25 m gNB height, three sectors (30, 150, 270 degrees),
4 GHz carrier, 100 MHz at 30 kHz SCS, 52 dBm, 5 dB noise figure, 80 dB antenna isolation,
5 UAVs per sector in the centre site, heights uniform in 25 to 300 m, horizontal speed uniform
in 0 to 180 km/h, no vertical speed, 10 m minimum distances, RCS model 1 for a small UAV.

Deviations, all stated in the scorecard output and docs/TR38765_PROFILE.md:
* the gNB array is 8 x 4 digital ports of one polarisation at 0.5 wavelength in both directions
  (TR 38.765 configuration A is 8 x 8 x 2 elements at (0.5, 0.8) wavelength on 4 x 8 ports); the
  2-element vertical sub-array is folded into an 11 dBi element gain;
* the channel is the Rel-19 large-scale target channel of droneisac.isac_channel on top of the
  simulator's deterministic clutter (no clause 7.5 small-scale fading, no stochastic background);
* the sensing signal is a comb-2 downlink reference signal, 128 occasions (one per slot), 64 ms CPI.

Metrics follow the TR 38.765 definitions:
* missed detection: per drop, missed targets / true targets, averaged over drops with targets;
* false alarm type 1: share of target-free drops with at least one detection;
* false alarm type 2: per drop, detections not associated with a target / all detections, averaged
  over drops with at least one detection;
* horizontal, vertical position error and velocity error: absolute errors of associated targets,
  reported at the 90th percentile (objectives: 5 %, 5 %, 5 %, 10 m, 10 m, 5 m/s);
* association: one target to at most one detection and back, Hungarian assignment on 3-D distance
  with a gate (reported).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from .channel import Clutter, make_clutter, simulate_cpi
from .config import ArrayCfg, Link, Node, NRConfig
from .isac_channel import Rel19TargetChannel
from .localize import fuse, pool_sectors
from .processing import LinkState, ProcParams, periodogram, spatial_detect
from .targets import Target, TargetSpec, Trajectory
from .tracker import Tracker

OBJECTIVES = {"missed_detection": 0.05, "false_alarm_type1": 0.05, "false_alarm_type2": 0.05,
              "horizontal_error_p90_m": 10.0, "vertical_error_p90_m": 10.0, "velocity_error_p90_mps": 5.0}


@dataclass
class Profile:
    isd_m: float = 500.0
    bs_height_m: float = 25.0
    sectors_deg: tuple = (30.0, 150.0, 270.0)
    fc_hz: float = 4.0e9
    tx_power_dbm: float = 52.0
    tx_gain_dbi: float = 17.0                 # wide sensing beam over the sector
    element_gain_dbi: float = 11.0            # 8 dBi element + 2-element vertical sub-array
    isolation_db: float = 80.0
    noise_figure_db: float = 5.0
    uav_per_sector: int = 5
    height_range_m: tuple = (25.0, 300.0)
    speed_range_mps: tuple = (0.0, 50.0)      # 0 to 180 km/h, horizontal
    min_dist_m: float = 10.0
    n_slow: int = 128
    frames: int = 6                           # CPIs per drop (tracking)
    background_frames: int = 5                # target-free CPIs before the drop: the clutter map a deployed
                                              # site has already learned (hover detector reference)
    frame_dt_s: float = 0.1
    max_path_m: float = 1400.0                # monostatic range 700 m, beyond the centre cell
    gate_m: float = 20.0                      # association gate for the scorecard
    # v0.14.1 (Tier 6 item 6.4): fusion across sites. Neighbouring sites of the hexagonal layout, each with the one
    # sector that faces the centre cell, sense the centre cell's UAVs monostatically as well.
    neighbor_sites: int = 0                   # 0 (centre site only, as v0.12.0), 3 or 6
    fusion: str = "centre"                    # "centre": centre site only; "hard": union of every site's detections;
                                              # "hybrid": "hard" plus weak candidates confirmed by soft evidence
    weak_pfa: float = 1e-3                    # CFAR level of the weak candidates ("hybrid")
    soft_gate_m: float = 30.0                 # same-UAV gate between sites (angle errors grow with range)
    cell_margin_m: float = 30.0               # neighbour-site detections count inside the centre cell plus this
    soft_min_sites: int = 2                   # sites a fused neighbour detection needs ("hybrid") ...
    soft_sum_db: float = 14.0                 # ... with this summed SNR (dB, linear sum over the sites)
    solo_snr_db: float = 25.0                 # a neighbour detection alone counts from this SNR ("hybrid")
    velocity: str = "legacy"                  # "sites": every site's radial speed of a UAV updates its track, so three
                                              # sites give a 3-D velocity; "legacy": position history only (v0.14.1)
    rate_gate_m: float = 15.0                 # a site's detection lends its speed to a measurement this close

    def nr(self) -> NRConfig:
        return NRConfig(fc=self.fc_hz, scs=30e3, n_prb=273, comb=2, n_slow=self.n_slow, pri=0.5e-3,
                        max_path_m=self.max_path_m, noise_figure_db=self.noise_figure_db)

    @property
    def cell_radius_m(self) -> float:
        return self.isd_m / np.sqrt(3.0)


def sector_nodes(p: Profile) -> list[Node]:
    arr = ArrayCfg(n_h=8, n_v=4, spacing_wl=0.5, element_gain_dbi=p.element_gain_dbi)
    return [Node(f"S{k + 1}", (0.0, 0.0, p.bs_height_m), az, tx_power_dbm=p.tx_power_dbm,
                 tx_gain_dbi=p.tx_gain_dbi, array=arr, site="centre") for k, az in enumerate(p.sectors_deg)]


def neighbor_nodes(p: Profile) -> list[Node]:
    """``p.neighbor_sites`` sites at the inter-site distance (3: every other neighbour, at 30, 150 and 270 degrees;
    6: the full ring), each with the sector whose boresight points at the centre site."""
    if p.neighbor_sites <= 0:
        return []
    ks = range(0, 6, 6 // p.neighbor_sites) if p.neighbor_sites in (1, 2, 3, 6) else range(p.neighbor_sites)
    arr = ArrayCfg(n_h=8, n_v=4, spacing_wl=0.5, element_gain_dbi=p.element_gain_dbi)
    out = []
    for k in ks:
        a = 30.0 + 60.0 * k
        pos = (p.isd_m * np.cos(np.radians(a)), p.isd_m * np.sin(np.radians(a)), p.bs_height_m)
        out.append(Node(f"N{k + 1}", pos, (a + 180.0) % 360.0, tx_power_dbm=p.tx_power_dbm, tx_gain_dbi=p.tx_gain_dbi,
                        array=arr, site=f"site{k + 1}"))
    return out


def combine_sites(site_meas: dict, p: Profile) -> list[dict]:
    """Detections of every site for one CPI -> one list (Tier 6 item 6.4).

    ``site_meas``: site name -> that site's measurements (``localize.fuse`` output after the per-site sector merge);
    weak candidates carry ``meas[0]["weak"]``. Neighbour-site detections count only inside the centre cell (plus
    ``cell_margin_m``): the neighbours help the centre cell, they do not report their own.

    * ``centre``: the centre site's strong detections (v0.12.0).
    * ``hard``: the centre site's strong detections plus every neighbour's strong detection farther than
      ``soft_gate_m`` from one already kept (the union of hard decisions).
    * ``hybrid``: the centre site's strong detections stand alone; neighbour detections and the centre site's weak
      candidates are grouped across sites within ``soft_gate_m``; a group is declared when at least
      ``soft_min_sites`` sites support it with a summed SNR of ``soft_sum_db`` or more (soft evidence), or when it is
      one strong neighbour detection of at least ``solo_snr_db`` (hard decision for clear echoes). The position is
      the SNR-weighted mean of the group.
    """
    weak = lambda m: bool(m["meas"][0].get("weak"))  # noqa: E731
    cen = [m for m in site_meas.get("centre", []) if not weak(m)]
    if p.fusion == "centre":
        return cen
    lim = p.cell_radius_m + p.cell_margin_m
    others = [(s, m) for s, ms in site_meas.items() for m in ms
              if (s != "centre" or weak(m)) and _in_hexagon(np.asarray(m["pos"])[:2], lim)]
    kept = list(cen)
    far = lambda m: all(np.linalg.norm(m["pos"] - k["pos"]) > p.soft_gate_m for k in kept)  # noqa: E731
    if p.fusion == "hard":
        for _, m in sorted(others, key=lambda sm: -sm[1]["snr_db"]):
            if not weak(m) and far(m):
                kept.append(m)
        return kept
    cands = sorted([(s, m) for s, m in others if far(m)], key=lambda sm: -sm[1]["snr_db"])
    used = set()
    for i, (s0, m0) in enumerate(cands):
        if i in used:
            continue
        group = {s0: (i, m0)}
        for j, (s1, m1) in enumerate(cands):
            if j != i and j not in used and s1 not in group and np.linalg.norm(m1["pos"] - m0["pos"]) <= p.soft_gate_m:
                group[s1] = (j, m1)
        snr = np.array([10 ** (m["snr_db"] / 10) for _, m in group.values()])
        tot_db = float(10 * np.log10(snr.sum()))
        if not ((len(group) >= p.soft_min_sites and tot_db >= p.soft_sum_db)
                or (len(group) == 1 and not weak(m0) and m0["snr_db"] >= p.solo_snr_db)):
            continue
        pos = np.sum([m["pos"] * w for (_, m), w in zip(group.values(), snr)], axis=0) / snr.sum()
        fused = dict(m0)
        fused.update({"pos": pos, "snr_db": tot_db, "soft_sites": sorted(group), "n_links": len(group),
                      "meas": [m["meas"][0] for _, m in group.values()]})
        kept.append(fused)
        used.update(j for j, _ in group.values())
    return kept


def site_rates(meas: list[dict], site_meas: dict, origins: dict, gate_m: float) -> list[dict]:
    """Give every measurement the radial speed of each site that sees the same UAV (strong or weak, nearest within
    ``gate_m``): ``rates = [(site, gradient of the path rate, path rate)]`` for the tracker's per-link update, which
    drops a speed that does not fit the track. One site alone observes only one component of the velocity."""
    out = []
    for m in meas:
        rates = []
        for site, ms in site_meas.items():
            best = min(((float(np.linalg.norm(x["pos"] - m["pos"])), k) for k, x in enumerate(ms)
                        if np.isfinite(x["meas"][0].get("path_rate", np.nan))), default=None)
            if best is not None and best[0] <= gate_m:
                u = m["pos"] - origins[site]
                rates.append((site, 2 * u / np.linalg.norm(u), float(ms[best[1]]["meas"][0]["path_rate"])))
        out.append({**m, "rates": rates})
    return out


def _in_hexagon(xy, r):
    """Site-centred hexagon with circumradius r (vertices at 0, 60, ... degrees)."""
    x, y = abs(xy[0]), abs(xy[1])
    return y <= np.sqrt(3) / 2 * r and np.sqrt(3) * x + y <= np.sqrt(3) * r


def _sector_of(xy, p: Profile) -> int:
    az = np.degrees(np.arctan2(xy[1], xy[0]))
    off = [abs((az - s + 180) % 360 - 180) for s in p.sectors_deg]
    return int(np.argmin(off))


def uav_small_spec() -> TargetSpec:
    return TargetSpec("uav_small_rcs_model1", "multirotor", "TR 38.901 RCS model 1, 0.3 x 0.4 x 0.2 m")


@dataclass
class ModelUav(Target):
    """A small UAV as TR 38.901 RCS model 1: one scattering point, RCS drawn per drop,
    Rel-19 large-scale target channel (LOS state and shadow fading per gNB site)."""

    channel: Rel19TargetChannel | None = None

    def scatterers(self, t, wavelength, rng):
        pos = self.position(np.atleast_1d(t))[None]
        return pos, np.array([np.sqrt(10 ** (self.channel.rcs_dbsm / 10))])

    def link_power_factor(self, link: Link, pmid) -> float:
        return self.channel.power_factor(link.tx.site, link.tx.pos, link.rx.site, link.rx.pos, pmid)


def drop(rng: np.random.Generator, p: Profile, t_eval: float, empty: bool = False) -> list[ModelUav]:
    """One drop: p.uav_per_sector UAVs in each sector of the centre site (none if ``empty``)."""
    if empty:
        return []
    r = p.cell_radius_m
    pts, sect = [], []
    need = {k: p.uav_per_sector for k in range(len(p.sectors_deg))}
    tries = 0
    while any(v > 0 for v in need.values()):
        tries += 1
        if tries > 100000:
            raise RuntimeError("could not place the drop")
        xy = rng.uniform(-r, r, 2)
        if not _in_hexagon(xy, r):
            continue
        k = _sector_of(xy, p)
        if need[k] == 0:
            continue
        q = np.r_[xy, rng.uniform(*p.height_range_m)]
        if np.linalg.norm(q - np.array([0, 0, p.bs_height_m])) < p.min_dist_m:
            continue
        if any(np.linalg.norm(q - o) < p.min_dist_m for o in pts):
            continue
        pts.append(q)
        sect.append(k)
        need[k] -= 1
    out = []
    span = (p.frames + p.background_frames + 1) * p.frame_dt_s
    for i, q in enumerate(pts):
        sp = rng.uniform(*p.speed_range_mps)
        hd = rng.uniform(0, 2 * np.pi)
        v = sp * np.array([np.cos(hd), np.sin(hd), 0.0])
        traj = Trajectory([(t_eval - span, *(q - v * span)), (t_eval + span, *(q + v * span))])
        out.append(ModelUav(uav_small_spec(), traj, tid=i + 1, phase_seed=int(rng.integers(1 << 30)),
                            channel=Rel19TargetChannel(p.fc_hz, np.random.default_rng(int(rng.integers(1 << 30))))))
    return out


def _clutter(rng) -> Clutter:
    return make_clutter(rng, center=(0.0, 0.0), radius=(40.0, 1500.0))


_merge_sectors = pool_sectors          # moved to localize.pool_sectors in v0.14.1 (Tier 6 item 6.7)


def _has_motion_evidence(m: dict, foliage_max_m: float = 20.0) -> bool:
    """The multistatic fusion (localize.fuse) drops a point detection with no usable Doppler (next to the
    clutter notch) and no hover evidence as foliage leakage. One site alone cannot confirm such a hit on
    a second link, so here it is kept when it sits above the foliage (wind-blown trees reach 12 m in
    the simulator; the profile's drones fly at 25 to 300 m): a slow or hovering drone looks the same."""
    g = m["meas"][0]
    hover = bool({"stripe", "static_change"} & set(g.get("support", [g["kind"]])))
    return hover or bool(np.isfinite(g.get("path_rate", np.nan))) or float(m["pos"][2]) >= foliage_max_m


def run_drop(p: Profile, cfg: NRConfig, nodes: list[Node], targets: list, clutter: Clutter, rng,
             t_eval: float, pp: ProcParams | None = None, compare: tuple = ()) -> dict:
    """Simulate p.frames CPIs ending at t_eval; return the last CPI's detections and the tracks.

    ``compare``: fusion modes to score on the same simulated CPIs (strong detections are the same in every mode);
    the result is then ``{mode: {...}}``. Weak candidates need ``p.fusion == "hybrid"``."""
    pp = pp or ProcParams(min_path_m=2 * p.min_dist_m, weak_pfa=p.weak_pfa if p.fusion == "hybrid" else None)
    links = [Link(n, n, si_isolation_db=p.isolation_db) for n in nodes]
    by = {lk.name: lk for lk in links}
    states = {lk.name: LinkState() for lk in links}
    modes = tuple(compare) if compare else (p.fusion,)
    if p.velocity not in ("legacy", "sites"):
        raise ValueError(f"velocity must be 'legacy' or 'sites', not {p.velocity!r}")
    multi = p.velocity == "sites"
    origins = {lk.rx.site: np.asarray(lk.rx.pos, float) for lk in links}
    trackers = {mode: Tracker(p.frame_dt_s, rate_update="per_link" if multi else "fused") for mode in modes}
    last, conf = {mode: [] for mode in modes}, {mode: [] for mode in modes}
    for f in range(p.background_frames):                 # clutter map learned before the drop (no targets)
        t0 = t_eval - (p.frames + p.background_frames - f) * p.frame_dt_s
        for lk in links:
            H, _ = simulate_cpi(cfg, lk, [], clutter, t0, rng)
            s1 = periodogram(H, cfg, lk, states[lk.name], pp)
            spatial_detect(s1, cfg, lk, states[lk.name], pp)
            del H, s1
    for f in range(p.frames):
        t0 = t_eval - (p.frames - 1 - f) * p.frame_dt_s - cfg.n_slow * cfg.pri / 2
        outs = []
        for lk in links:
            H, _ = simulate_cpi(cfg, lk, targets, clutter, t0, rng)
            s1 = periodogram(H, cfg, lk, states[lk.name], pp)
            outs.append(spatial_detect(s1, cfg, lk, states[lk.name], pp))
            del H, s1
        site_meas = {}
        for site in dict.fromkeys(lk.rx.site for lk in links):
            so = [o for o, lk in zip(outs, links) if lk.rx.site == site]
            ms = [m for m in fuse(so, by, multistatic=False) if _has_motion_evidence(m)]
            blind = cfg.wavelength / cfg.pri                                 # blind path rate: one Doppler interval
            site_meas[site] = (_merge_sectors([m for m in ms if not m["meas"][0].get("weak")], blind)
                               + _merge_sectors([m for m in ms if m["meas"][0].get("weak")], blind))
        for mode in modes:
            pm = replace(p, fusion=mode)
            meas = combine_sites(site_meas, pm) if len(site_meas) > 1 or mode == "hybrid" else site_meas["centre"]
            if multi:                                    # the centre-only mode keeps to its own site
                meas = site_rates(meas, {"centre": site_meas["centre"]} if mode == "centre" else site_meas, origins,
                                  p.rate_gate_m)
            conf[mode] = trackers[mode].step(meas, t0 + cfg.n_slow * cfg.pri / 2)
            last[mode] = meas
    res = {}
    for mode in modes:
        dets = []
        for m in last[mode]:
            g = m["meas"][0]
            lk = by[g["link"]]
            u = (m["pos"] - lk.rx.pos) / np.linalg.norm(m["pos"] - lk.rx.pos)
            dets.append({"pos": m["pos"], "radial_mps": float(g["path_rate"]) / 2 if np.isfinite(g["path_rate"]) else np.nan,
                         "u": u, "snr_db": m["snr_db"], "origin": np.asarray(lk.rx.pos, float), "site": lk.rx.site,
                         "soft": bool(m.get("soft_sites"))})
        res[mode] = {"detections": dets, "tracks": [{"pos": tr.pos.copy(), "vel": tr.vel.copy()} for tr in conf[mode]]}
    return res if compare else res[p.fusion]


def associate(est: np.ndarray, truth: np.ndarray, gate_m: float):
    """One-to-one Hungarian assignment on 3-D distance with a gate. Returns [(i_truth, j_est)]."""
    if len(est) == 0 or len(truth) == 0:
        return []
    D = np.linalg.norm(truth[:, None, :] - est[None, :, :], axis=-1)
    r, c = linear_sum_assignment(np.where(D <= gate_m, D, 1e9))
    return [(int(i), int(j)) for i, j in zip(r, c) if D[i, j] <= gate_m]


@dataclass
class DropScore:
    n_true: int
    n_det: int
    n_assoc: int
    h_err: list = field(default_factory=list)
    v_err: list = field(default_factory=list)
    vel_err: list = field(default_factory=list)       # radial (CPI) or 3-D (tracks)


def score_drop(est_pos, est_vel, targets, t_eval: float, gate_m: float, radial: bool, origin) -> DropScore:
    truth = np.array([tg.position(t_eval)[0] for tg in targets]).reshape(-1, 3)
    tvel = np.array([tg.velocity(t_eval)[0] for tg in targets]).reshape(-1, 3)
    est = np.asarray(est_pos, float).reshape(-1, 3)
    pairs = associate(est, truth, gate_m)
    s = DropScore(len(truth), len(est), len(pairs))
    for i, j in pairs:
        d = est[j] - truth[i]
        s.h_err.append(float(np.linalg.norm(d[:2])))
        s.v_err.append(float(abs(d[2])))
        if radial:
            o = origin[j] if isinstance(origin, list) else origin            # the detecting site (v0.14.1)
            u = (truth[i] - o) / np.linalg.norm(truth[i] - o)
            if np.isfinite(est_vel[j]):
                s.vel_err.append(float(abs(est_vel[j] - tvel[i] @ u)))
        else:
            s.vel_err.append(float(np.linalg.norm(np.asarray(est_vel[j]) - tvel[i])))
    return s


def scorecard(drops: list[DropScore], empty_hits: list[bool]) -> dict:
    with_t = [d for d in drops if d.n_true > 0]
    with_d = [d for d in drops if d.n_det > 0]
    md = float(np.mean([(d.n_true - d.n_assoc) / d.n_true for d in with_t])) if with_t else None
    fa2 = float(np.mean([(d.n_det - d.n_assoc) / d.n_det for d in with_d])) if with_d else 0.0
    fa1 = float(np.mean(empty_hits)) if empty_hits else None
    pct = lambda xs: float(np.percentile(xs, 90)) if xs else None   # noqa: E731
    h = [e for d in drops for e in d.h_err]
    v = [e for d in drops for e in d.v_err]
    w = [e for d in drops for e in d.vel_err]
    res = {"drops": len(drops), "target_free_drops": len(empty_hits), "targets": sum(d.n_true for d in drops),
           "associated": sum(d.n_assoc for d in drops),
           "missed_detection": md, "false_alarm_type1": fa1, "false_alarm_type2": fa2,
           "horizontal_error_p90_m": pct(h), "vertical_error_p90_m": pct(v), "velocity_error_p90_mps": pct(w)}
    res["meets"] = {k: (res[k] is not None and res[k] <= lim) for k, lim in OBJECTIVES.items()}
    return res


def evaluate(n_drops: int = 10, n_empty: int = 5, seed: int = 0, p: Profile | None = None, log=None,
             compare: tuple = ()) -> dict:
    """Run the profile and return the scorecard for single-CPI detections and for tracks. ``compare``: fusion
    modes scored on the same drops (v0.14.1); the result then has one scorecard pair per mode under ``modes``."""
    p = p or Profile()
    cfg = p.nr()
    nodes = sector_nodes(p) + neighbor_nodes(p)
    rng = np.random.default_rng(seed)
    origin = np.array([0.0, 0.0, p.bs_height_m])
    modes = tuple(compare) if compare else (p.fusion,)
    acc = {m: ([], [], [], []) for m in modes}                    # cpi, trk, empty_cpi, empty_trk
    t_eval = (p.frames + p.background_frames + 1) * p.frame_dt_s
    for k in range(n_drops + n_empty):
        empty = k >= n_drops
        targets = drop(rng, p, t_eval, empty=empty)
        out = run_drop(p, cfg, nodes, targets, _clutter(np.random.default_rng(seed * 1000 + k)), rng, t_eval,
                       compare=modes)
        for mode in modes:
            res = out[mode]
            cpi, trk, empty_cpi, empty_trk = acc[mode]
            if empty:
                empty_cpi.append(len(res["detections"]) > 0)
                empty_trk.append(len(res["tracks"]) > 0)
            else:
                d = res["detections"]
                cpi.append(score_drop([x["pos"] for x in d], [x["radial_mps"] for x in d], targets, t_eval, p.gate_m,
                                      True, [x["origin"] for x in d]))
                tr = res["tracks"]
                trk.append(score_drop([x["pos"] for x in tr], [x["vel"] for x in tr], targets, t_eval, p.gate_m,
                                      False, origin))
        if log:
            log(f"drop {k + 1}/{n_drops + n_empty} {'empty' if empty else ''} " + "; ".join(
                f"{m}: detections {len(out[m]['detections'])} tracks {len(out[m]['tracks'])}" for m in modes))
    prof = asdict(p)
    base = {"profile": prof, "seed": seed, "association": f"Hungarian on 3-D distance, gate {p.gate_m} m",
            "velocity": {"single_cpi": "radial (projection on the detecting site-to-target direction)", "tracked": "3-D"},
            "objectives": OBJECTIVES}
    sc = {m: {"single_cpi": scorecard(acc[m][0], acc[m][2]), "tracked": scorecard(acc[m][1], acc[m][3])} for m in modes}
    if compare:
        return {**base, "modes": sc}
    return {**base, **sc[p.fusion]}
