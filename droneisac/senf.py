"""3GPP TS 23.137 style sensing architecture (vendor agnostic).

  AF (sensing client) --[NEF]--> SenF-C --(sensing operation configuration)--> SenE (gNB)
  SenE --(sensing data reports)--> SenF-P --> results --> NEF --> AF

* SenE  : a gNB site with an access RU (transmits, communicates) and an
          optional receive-only sensing RU. It runs Stage 1 (periodogram) and
          Stage 2 (detection) on an edge NVIDIA GPU next to the baseband, so only
          detection reports cross the transport network, not raw IQ.
* SenF-C: authorizes requests, selects the gNBs that cover the requested area,
          builds the sensing links (monostatic + bistatic), schedules sensing
          beams and micro-Doppler dwells.
* SenF-P: collects reports, fuses links, tracks, classifies, generates results
          and checks them against the requested quality.
* NEF   : exposes results to the AF; an untrusted AF gets area-filtered,
          coarsened results.

TS 23.137 leaves the SenF-C / SenF-P interface unstandardized, and the
transports here are an in-process bus with JSON encoding so every message has
a concrete wire format and a measurable size.
"""
from __future__ import annotations

import itertools
import json
from collections import defaultdict
from dataclasses import dataclass, field, asdict
import numpy as np

from . import backend as B
from .config import NRConfig, Node, Link, TxBeam
from .channel import simulate_cpi, path_length, _unit
from .processing import periodogram, spatial_detect, LinkState, ProcParams
from .fronthaul import FronthaulCfg, fronthaul_tap, transport_bits_per_cpi
from .localize import fuse
from .tracker import Tracker
from .classify import burst_features, gated_burst, DroneClassifier


# --------------------------------------------------------------------------
# Messages
# --------------------------------------------------------------------------
@dataclass
class SensingServiceRequest:
    request_id: str
    af_id: str
    area_center: tuple                 # x, y (m)
    area_radius_m: float
    altitude_band_m: tuple = (0.0, 300.0)
    target_types: tuple = ("uav",)
    accuracy_m: float = 10.0
    refresh_s: float = 0.1
    duration_s: float = 10.0


@dataclass
class SensingOperationConfig:
    session_id: str
    entities: list                     # gNB site names
    links: list                        # [tx RU name, rx RU name]
    rs: dict                           # sensing reference signal pattern
    beam_mode: str = "wide"            # wide | sweep
    report_level: str = "detections"   # detections | iq (for comparison)


@dataclass
class SensingDataReport:
    session_id: str
    entity: str
    link: str
    t: float
    detections: list
    sync: dict | None = None
    beam: dict | None = None


@dataclass
class DwellRequest:
    session_id: str
    entity: str
    track_id: int
    path_m: float
    u: list
    t: float


@dataclass
class DwellReport:
    session_id: str
    entity: str
    track_id: int
    features: list
    t: float


@dataclass
class SensingResult:
    session_id: str
    t: float
    objects: list
    fulfilment: dict = field(default_factory=dict)


def _to_jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    raise TypeError(type(o))


class Bus:
    """In-process message bus that JSON-encodes every message (wire format + size)."""

    def __init__(self):
        self.bytes = defaultdict(int)
        self.count = defaultdict(int)

    def send(self, msg):
        kind = type(msg).__name__
        raw = json.dumps(asdict(msg), default=_to_jsonable).encode()
        self.bytes[kind] += len(raw)
        self.count[kind] += 1
        return json.loads(raw)


# --------------------------------------------------------------------------
# Sensing entity: gNB site with access RU + optional receive-only sensing RU
# --------------------------------------------------------------------------
@dataclass
class GnbSite:
    name: str
    access_ru: Node
    sensing_ru: Node | None = None
    max_range_m: float = 2000.0
    clock_offset_ns: float = 0.0       # residual vs GNSS/PTP time, seen by bistatic links
    cfo_hz: float = 0.0
    isolation_db: float = 95.0         # access RU -> sensing RU leakage suppression

    def covers(self, xy, radius) -> bool:
        d = np.asarray(xy, float) - self.access_ru.pos[:2]
        rng = np.linalg.norm(d)
        az = np.degrees(np.arctan2(d[1], d[0]))
        off = abs((az - self.access_ru.boresight_az_deg + 180) % 360 - 180)
        return rng - radius < self.max_range_m and off < 60 + np.degrees(np.arctan2(radius, max(rng, 1)))


def make_site(name, pos, boresight_az, sensing_ru=True, ru_spacing_m=2.5, clock_offset_ns=0.0, cfo_hz=0.0,
              isolation_db=95.0, **kw) -> GnbSite:
    acc = Node(f"{name}", pos, boresight_az, site=name, **kw)
    sen = None
    if sensing_ru:
        p = np.asarray(pos, float) - np.array([0, 0, ru_spacing_m])
        sen = Node(f"{name}-sense", p, boresight_az, rx_only=True, site=name)
    return GnbSite(name, acc, sen, clock_offset_ns=clock_offset_ns, cfo_hz=cfo_hz, isolation_db=isolation_db)


class SensingEntity:
    """SenE runtime on one gNB: produces CPIs, runs the edge GPU stages, reports."""

    def __init__(self, site: GnbSite, cfg: NRConfig, world, fh: FronthaulCfg | None, pp: ProcParams | None):
        self.site = site
        self.cfg = cfg
        self.world = world               # (targets, clutter) for the simulator data source
        self.fh = fh
        self.pp = pp or ProcParams()
        self.links: list[Link] = []
        self.state: dict[str, LinkState] = {}
        self.session = None
        self.last_maps = {}

    def configure(self, conf: SensingOperationConfig, ru_by_name: dict, sites: dict):
        self.session = conf.session_id
        self.links = []
        for tx, rx in conf.links:
            if ru_by_name[rx].site != self.site.name:
                continue                 # this SenE only runs links it receives
            txs = sites[ru_by_name[tx].site]
            if txs.name == self.site.name:
                lk = Link(ru_by_name[tx], ru_by_name[rx], si_isolation_db=self.site.isolation_db)
            else:
                lk = Link(ru_by_name[tx], ru_by_name[rx],
                          timing_offset_ns=self.site.clock_offset_ns - txs.clock_offset_ns,
                          cfo_hz=self.site.cfo_hz - txs.cfo_hz)
            self.links.append(lk)
            self.state[lk.name] = LinkState()

    def run_cpi(self, t0: float, rng, beams: dict | None = None, keep_maps: bool = False):
        targets, clutter = self.world
        reports, truth_all, raw_bits = [], {}, 0
        for lk in self.links:
            lk.tx_beam = (beams or {}).get(lk.tx.name)
            H, truth = simulate_cpi(self.cfg, lk, targets, clutter, t0, rng)
            if self.fh is not None:
                H = fronthaul_tap(H, self.fh)
                raw_bits += transport_bits_per_cpi(lk.rx.array.n, self.cfg.n_slow, self.cfg.n_sc, self.fh)
            # the clutter map depends on how the scene is lit: one map per transmit beam
            bk = None if lk.tx_beam is None else (round(lk.tx_beam.az_deg / 5) * 5, round(lk.tx_beam.el_deg / 5) * 5,
                                                  lk.tx_beam.hpbw_az_deg)
            st = self.state.setdefault((lk.name, bk), LinkState())
            s1 = periodogram(H, self.cfg, lk, st, self.pp)
            out = spatial_detect(s1, self.cfg, lk, st, self.pp, keep_maps=keep_maps)
            if keep_maps:
                self.last_maps[lk.name] = {k: out[k] for k in ('rd_map_db', 'range_azimuth', 'noise_ref')}
            del H, s1
            dets = [{k: v for k, v in d.items() if k != "truth"} for d in out["detections"]]
            beam = None if lk.tx_beam is None else {"az": lk.tx_beam.az_deg, "el": lk.tx_beam.el_deg}
            reports.append(SensingDataReport(self.session, self.site.name, lk.name, t0, dets, out.get("sync"), beam))
            truth_all[lk.name] = truth
        return reports, truth_all, raw_bits

    def dwell(self, req: dict, t: float, rng) -> DwellReport | None:
        """Micro-Doppler dwell: a burst of consecutive symbols on one cell, features computed at the edge."""
        mono = next((lk for lk in self.links if lk.monostatic), None)
        if mono is None:
            return None
        targets, clutter = self.world
        u = np.asarray(req["u"])
        y = gated_burst(self.cfg, mono, targets, clutter, t, req["path_m"], u, rng)
        est = mono.rx.pos + 0.5 * req["path_m"] * u
        f = burst_features(y, self.cfg, mono, est, req.get("speed", 0.0), float(est[2]))
        return DwellReport(self.session, self.site.name, req["track_id"], f.tolist(), t)


# --------------------------------------------------------------------------
# SenF-C: control
# --------------------------------------------------------------------------
class SenFC:
    def __init__(self, sites: list[GnbSite], trusted_afs=(), cfg: NRConfig | None = None):
        self.sites = {s.name: s for s in sites}
        self.trusted = set(trusted_afs)
        self.cfg = cfg or NRConfig()
        self._ids = itertools.count(1)
        self.sessions = {}

    def ru_by_name(self):
        out = {}
        for s in self.sites.values():
            out[s.access_ru.name] = s.access_ru
            if s.sensing_ru:
                out[s.sensing_ru.name] = s.sensing_ru
        return out

    def handle_request(self, req: dict, via_nef: bool, beam_mode="wide"):
        """Authorize, select gNBs, build links. Returns (accepted, config or reason)."""
        if not via_nef and req["af_id"] not in self.trusted:
            return False, "untrusted AF must use the NEF"
        if "uav" not in req["target_types"]:
            return False, "only aerial-object detection and tracking is supported"
        sel = [s for s in self.sites.values() if s.covers(req["area_center"], req["area_radius_m"])]
        rx_sites = [s for s in sel if s.sensing_ru is not None]
        if not rx_sites:
            return False, "no gNB with a sensing receiver covers the area"
        # illuminator: the covering site closest to the area centre
        c = np.asarray(req["area_center"], float)
        illum = min(sel, key=lambda s: np.linalg.norm(s.access_ru.pos[:2] - c))
        links = []
        for s in rx_sites:
            links.append([illum.access_ru.name, s.sensing_ru.name])     # mono if s is illum, else bistatic
        rs = {"pattern": "comb", "comb": self.cfg.comb, "n_prb": self.cfg.n_prb, "scs_khz": self.cfg.scs / 1e3,
              "occasions_per_cpi": self.cfg.n_slow, "periodicity_ms": self.cfg.pri * 1e3}
        sid = f"S{next(self._ids)}"
        conf = SensingOperationConfig(sid, [s.name for s in sel], links, rs, beam_mode)
        self.sessions[sid] = {"req": req, "conf": conf, "illum": illum.name}
        return True, conf

    def beam_plan(self, sid: str, frame: int, cue_dirs: list):
        """Sweep mode: alternate search beams with dwells on track directions."""
        sess = self.sessions[sid]
        if sess["conf"].beam_mode != "sweep":
            return {}
        illum = self.sites[sess["illum"]].access_ru
        b0 = illum.boresight_az_deg
        search = [TxBeam(b0 + daz, el, 40.0, 20.0) for el in (8.0, 25.0) for daz in (-40, 0, 40)]
        # only cue tracks the illuminator's panel can actually point at
        cue_dirs = [u for u in cue_dirs if abs((np.degrees(np.arctan2(u[1], u[0])) - b0 + 180) % 360 - 180) < 60]
        if cue_dirs and frame % 2 == 1:
            u = cue_dirs[(frame // 2) % len(cue_dirs)]
            az = float(np.degrees(np.arctan2(u[1], u[0])))
            el = float(np.degrees(np.arcsin(np.clip(u[2], -1, 1))))
            return {illum.name: TxBeam(az, el, 25.0, 15.0)}
        return {illum.name: search[frame % len(search)]}


# --------------------------------------------------------------------------
# SenF-P: processing and result generation
# --------------------------------------------------------------------------
class SenFP:
    def __init__(self, links: dict, frame_dt: float, classifier: DroneClassifier | None,
                 rate_update: str = "fused"):
        self.links = links
        self.tracker = Tracker(frame_dt, rate_update=rate_update)
        self.clf = classifier

    def ingest(self, reports: list[dict], t: float):
        outs = []
        for r in reports:
            dets = []
            for d in r["detections"]:
                d = dict(d)
                d["u"] = np.asarray(d["u"])
                dets.append(d)
            outs.append({"link": r["link"], "detections": dets})
        meas = fuse(outs, self.links, multistatic=True)
        return self.tracker.step(meas, t)

    def classify(self, track, dwell: dict):
        if self.clf is None or dwell is None:
            return
        f = np.asarray(dwell["features"])
        f[7] = float(np.linalg.norm(track.vel))      # speed from the fused track
        f[8] = float(track.pos[2])
        lab, p = self.clf.predict(f)
        track.votes[lab] += p

    def result(self, sid: str, t: float, confirmed, req: dict) -> SensingResult:
        objs = []
        for tr in confirmed:
            c = np.sqrt(max(np.trace(tr.P[:3, :3]) / 3, 0))
            tot = sum(tr.votes.values())
            objs.append({"object_id": tr.tid, "position_m": tr.pos.round(1).tolist(),
                         "velocity_mps": tr.vel.round(1).tolist(), "class": tr.label,
                         "class_confidence": round(tr.votes[tr.label] / tot, 2) if tot else 0.0,
                         "position_sigma_m": round(float(c), 1),
                         "links": (tr.last or {}).get("links", [])})
        acc_ok = all(o["position_sigma_m"] <= req["accuracy_m"] for o in objs) if objs else True
        return SensingResult(sid, t, objs, {"accuracy_met": acc_ok, "objects": len(objs)})


class NEF:
    """Exposure: untrusted AFs get results inside their area, coarsened to the requested accuracy."""

    def __init__(self, trusted_afs=()):
        self.trusted = set(trusted_afs)

    def expose(self, result: dict, req: dict) -> dict:
        if req["af_id"] in self.trusted:
            return result
        c = np.asarray(req["area_center"], float)
        q = max(req["accuracy_m"], 5.0)
        objs = []
        for o in result["objects"]:
            p = np.asarray(o["position_m"])
            if np.linalg.norm(p[:2] - c) > req["area_radius_m"]:
                continue
            objs.append({"object_id": o["object_id"], "position_m": (np.round(p / q) * q).tolist(),
                         "velocity_mps": o["velocity_mps"], "class": o["class"]})
        return {"session_id": result["session_id"], "t": result["t"], "objects": objs}
