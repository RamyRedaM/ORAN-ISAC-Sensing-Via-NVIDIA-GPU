"""TS 23.137 sensing-service procedures on top of the SenF-C / SenF-P split (Tier 4, item 4.4).

TS 23.137 (Rel-20, Stage 2) specifies aerial-object detection and tracking with gNBs as sensing
entities. A request carries a time window, a target area (TS 23.032 shapes, with altitude),
reporting parameters, position and velocity accuracy, and missed-detection and false-alarm limits.
The sensing function authorises the request, selects one or more gNBs by area, capability, coverage
and resource availability, runs the sensing operation, checks that results meet the request
(fulfilment) and exposes them. RAN3 agreed that an ongoing operation can be modified and that each
operation has a Sensing Measurement ID.

This module adds those procedures without changing the existing classes: ``SensingFunction`` wraps
``senf.SenFC`` (link set-up) and the ``NEF`` (exposure), and uses ``sensing_security`` for
authorisation and privacy. The original ``SensingServiceRequest`` flow stays as it was.
"""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field

import numpy as np

from .measurement_levels import LevelD
from .senf import NEF, GnbSite, SenFC
from .sensing_security import AuthError, AuthorizationServer, ExclusionZone, ResultStore, apply_exclusion, area_allowed


@dataclass
class SensingArea:
    """TS 23.032 "ellipsoid point with uncertainty circle" plus an altitude range, in the local frame
    (``geodetic()`` gives the TS 23.032 latitude / longitude of the centre)."""

    center: tuple                          # x, y (m)
    radius_m: float
    altitude_m: tuple = (0.0, 300.0)

    def contains(self, p) -> bool:
        p = np.asarray(p, float)
        return bool(np.linalg.norm(p[:2] - np.asarray(self.center, float)) <= self.radius_m
                    and self.altitude_m[0] <= p[2] <= self.altitude_m[1])

    def geodetic(self, frame: LevelD | None = None) -> dict:
        lat, lon, _ = (frame or LevelD()).to_geodetic(np.r_[np.asarray(self.center, float), 0.0])
        return {"shape": "ellipsoid point with uncertainty circle", "lat_deg": round(float(lat), 7),
                "lon_deg": round(float(lon), 7), "radius_m": self.radius_m, "altitude_m": list(self.altitude_m)}


@dataclass
class SensingQoS:
    position_accuracy_m: float = 10.0      # horizontal and vertical, 90th percentile
    velocity_accuracy_mps: float = 5.0
    max_missed_detection: float = 0.05
    max_false_alarm: float = 0.05
    reporting_interval_s: float = 0.1


@dataclass
class SensingRequest:
    request_id: str
    af_id: str
    area: SensingArea
    qos: SensingQoS = field(default_factory=SensingQoS)
    time_window: tuple = (0.0, 3600.0)     # start, end (s, simulation clock)
    target_types: tuple = ("uav",)
    token: str | None = None


@dataclass
class SiteCapability:
    """What a gNB declares it can achieve (for example from the TR 38.765 scorecard), and its load."""

    position_accuracy_m: float = 10.0
    velocity_accuracy_mps: float = 5.0
    missed_detection: float = 0.05
    false_alarm: float = 0.05
    load: float = 0.0                      # share of sensing resources already committed (0 to 1)
    max_load: float = 0.9


@dataclass
class SensingMeasurement:
    measurement_id: str                    # Sensing Measurement ID (RAN3)
    request: SensingRequest
    entities: list
    config: object                         # senf.SensingOperationConfig
    version: int = 1
    effective_from_s: float = 0.0
    history: list = field(default_factory=list)


class SensingFunction:
    """SenF with TS 23.137 procedures: authorise, select, configure, modify, release, check, expose."""

    def __init__(self, sites: list[GnbSite], capabilities: dict | None = None, trusted_afs=(),
                 auth: AuthorizationServer | None = None, exclusion: list[ExclusionZone] | None = None,
                 retention_s: float = 300.0, cfg=None):
        self.sites = {s.name: s for s in sites}
        self.cap = {s.name: (capabilities or {}).get(s.name, SiteCapability()) for s in sites}
        self.trusted = set(trusted_afs)
        self.auth = auth
        self.exclusion = list(exclusion or [])
        self.store = ResultStore(retention_s)
        self.senfc = SenFC(sites, trusted_afs, cfg)
        self.nef = NEF(trusted_afs)
        self._ids = itertools.count(1)
        self.active: dict[str, SensingMeasurement] = {}
        self._last_result_t: dict[str, float] = {}

    # ---------------------------------------------------------------- selection
    def _select(self, req: SensingRequest):
        """gNBs that cover the area, can meet the quality asked and have resources. Returns (sites, reasons)."""
        why = []
        cover = [s for s in self.sites.values() if s.covers(req.area.center, req.area.radius_m)]
        if not cover:
            return [], ["no gNB covers the area"]
        ok = []
        for s in cover:
            c = self.cap[s.name]
            r = []
            if c.position_accuracy_m > req.qos.position_accuracy_m:
                r.append(f"{s.name}: position accuracy {c.position_accuracy_m} m > requested {req.qos.position_accuracy_m} m")
            if c.velocity_accuracy_mps > req.qos.velocity_accuracy_mps:
                r.append(f"{s.name}: velocity accuracy {c.velocity_accuracy_mps} m/s > requested {req.qos.velocity_accuracy_mps} m/s")
            if c.missed_detection > req.qos.max_missed_detection:
                r.append(f"{s.name}: missed detection {c.missed_detection} > limit {req.qos.max_missed_detection}")
            if c.false_alarm > req.qos.max_false_alarm:
                r.append(f"{s.name}: false alarm {c.false_alarm} > limit {req.qos.max_false_alarm}")
            if c.load >= c.max_load:
                r.append(f"{s.name}: no sensing resources left (load {c.load:.0%})")
            if r:
                why += r
            else:
                ok.append(s)
        c = np.asarray(req.area.center, float)
        ok.sort(key=lambda s: np.linalg.norm(s.access_ru.pos[:2] - c))
        return ok, why

    def _configure(self, req: SensingRequest, sel: list, beam_mode: str):
        """SenF-C builds the links from the selected gNBs only (illuminator and receivers), so a gNB
        excluded for capability or load takes no part in the operation."""
        fc = SenFC(sel, self.trusted, self.senfc.cfg)
        fc._ids = self.senfc._ids                    # one session-ID sequence for the whole SenF
        ok, conf = fc.handle_request(self._legacy(req, req.af_id), via_nef=True, beam_mode=beam_mode)
        if ok:
            self.senfc.sessions.update(fc.sessions)
        return ok, conf

    def _legacy(self, req: SensingRequest, af_ok: str) -> dict:
        return {"request_id": req.request_id, "af_id": af_ok, "area_center": tuple(req.area.center),
                "area_radius_m": req.area.radius_m, "altitude_band_m": tuple(req.area.altitude_m),
                "target_types": tuple(req.target_types), "accuracy_m": req.qos.position_accuracy_m,
                "refresh_s": req.qos.reporting_interval_s, "duration_s": req.time_window[1] - req.time_window[0]}

    # ---------------------------------------------------------------- procedures
    def request(self, req: SensingRequest, via_nef: bool, now: float = 0.0, beam_mode: str = "wide"):
        """Sensing service request. Returns (True, SensingMeasurement) or (False, reason)."""
        if not via_nef and req.af_id not in self.trusted:
            return False, "an AF outside the trusted domain must use the NEF"
        if self.auth is not None:
            try:
                claims = self.auth.verify(req.token, req.af_id, now=None)
            except AuthError as e:
                return False, f"not authorised: {e}"
            if not area_allowed(claims, req.area.center, req.area.radius_m):
                return False, "not authorised for this area"
        if "uav" not in req.target_types:
            return False, "only aerial-object detection and tracking is supported (TS 23.137 Rel-20 scope)"
        t0, t1 = req.time_window
        if t1 <= t0 or t1 <= now:
            return False, "time window is empty or already over"
        sel, why = self._select(req)
        if not sel:
            return False, "cannot meet the request: " + "; ".join(why)
        # authorisation and the NEF check are done above; SenF-C builds the links from the selected gNBs
        ok, conf = self._configure(req, sel, beam_mode)
        if not ok:
            return False, conf
        mid = f"SM-{next(self._ids):06d}"
        m = SensingMeasurement(mid, req, list(conf.entities), conf, effective_from_s=max(now, t0))
        self.active[mid] = m
        return True, m

    def modify(self, measurement_id: str, now: float, area: SensingArea | None = None,
               qos: SensingQoS | None = None, time_window: tuple | None = None):
        """Modify an ongoing sensing operation; takes effect at the next CPI after ``now``."""
        m = self.active.get(measurement_id)
        if m is None:
            return False, "unknown Sensing Measurement ID"
        req = SensingRequest(m.request.request_id, m.request.af_id, area or m.request.area, qos or m.request.qos,
                             time_window or m.request.time_window, m.request.target_types, m.request.token)
        sel, why = self._select(req)
        if not sel:
            return False, "cannot meet the modified request: " + "; ".join(why)
        ok, conf = self._configure(req, sel, m.config.beam_mode)
        if not ok:
            return False, conf
        m.history.append({"version": m.version, "entities": m.entities, "area": asdict(m.request.area),
                          "until_s": now})
        m.request, m.config, m.entities = req, conf, list(conf.entities)
        m.version += 1
        m.effective_from_s = now
        return True, m

    def release(self, measurement_id: str) -> bool:
        return self.active.pop(measurement_id, None) is not None

    def fulfilment(self, measurement_id: str, result: dict, t: float) -> dict:
        """Compare what a result achieved with what the request asked. Missed detection and false
        alarm cannot be measured online (no ground truth): they are reported from the declared
        capability of the selected gNBs."""
        m = self.active[measurement_id]
        q = m.request.qos
        objs = [o for o in result["objects"] if m.request.area.contains(o["position_m"])]
        pos = [o.get("position_sigma_m", np.inf) for o in objs]
        last = self._last_result_t.get(measurement_id)
        self._last_result_t[measurement_id] = t
        interval = None if last is None else t - last
        caps = [self.cap[e] for e in m.entities]
        return {"measurement_id": measurement_id, "version": m.version, "t": t, "objects_in_area": len(objs),
                "position_accuracy_met": all(p <= q.position_accuracy_m for p in pos) if pos else True,
                "worst_position_sigma_m": round(float(max(pos)), 2) if pos else None,
                "reporting_interval_s": None if interval is None else round(interval, 3),
                "reporting_interval_met": interval is None or interval <= 1.5 * q.reporting_interval_s,
                "in_time_window": m.request.time_window[0] <= t <= m.request.time_window[1],
                "missed_detection_declared": max(c.missed_detection for c in caps),
                "false_alarm_declared": max(c.false_alarm for c in caps)}

    def expose(self, measurement_id: str, result: dict, t: float) -> dict:
        """Privacy rules first (exclusion zones, area, retention), then the NEF's rules for the AF."""
        m = self.active[measurement_id]
        res = dict(result, objects=[o for o in apply_exclusion(result["objects"], self.exclusion)
                                    if m.request.area.contains(o["position_m"])],
                   measurement_id=measurement_id)
        self.store.add(res, t)
        legacy = self._legacy(m.request, m.request.af_id)
        return self.nef.expose(res, legacy)
