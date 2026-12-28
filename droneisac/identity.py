"""Identity cross-check of radar tracks (roadmap item 7.2): is there a declared drone where the radar sees one?

Two kinds of identity feed are compared with the tracks:

* **broadcast Remote ID** (ASTM F3411, ASD-STAN EN 4709-002): each drone broadcasts its id and position about once per
  second. :class:`RemoteIdReceiver` decodes the messages. They are self-declared and usually unsigned;
* **3GPP** (TS 23.256): the UAS network function reports the CAA-level UAV ids of the aerial UEs in an area. The network
  has authenticated these; the position is as good as the network's positioning, often tens of metres.

:class:`IdentityChecker` flags each track ``cooperative`` (a declared drone is at this place and moves like the track),
``non_cooperative`` (seen long enough, nobody declares it), ``not_applicable`` (classified as something that carries no
id) or ``pending`` (too early, ambiguous, or no feed). It raises alerts for claims that the radar contradicts: a position
where no drone is, one id in two places, two ids on one drone, an old message sent again.

**What it proves.** That a declared position is true or false, not that an identity is genuine: a drone that sends
somebody else's id with its own true position passes. ``assurance`` says whether the id was authenticated.

The operator's place and name, which Remote ID also carries, are personal data and are never decoded.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .sapient import GeoFrame

# Accuracy classes of the Location message: 95 % bounds in metres, m/s and seconds. None: unknown or no use here.
HOR_ACC = {5: 926.0, 6: 555.6, 7: 185.2, 8: 92.6, 9: 30.0, 10: 10.0, 11: 3.0, 12: 1.0}
VER_ACC = {1: 150.0, 2: 45.0, 3: 25.0, 4: 10.0, 5: 3.0, 6: 1.0}
SPEED_ACC = {1: 10.0, 2: 3.0, 3: 1.0, 4: 0.3}
R95_2D, R95_1D = 2.4477, 1.96                 # 95 % radius and interval of a unit normal in the plane and on a line
NO_ID_CLASSES = ("bird", "pedestrian", "car", "vehicle", "robot")
ASSURANCE = {"remote_id": "self-declared", "network": "authenticated by the network"}


@dataclass
class IdentityReport:
    """One declared position. ``t`` is the time the position is valid for, on the clock of the tracks."""

    uas_id: str
    t: float
    lat_deg: float
    lon_deg: float
    alt_m: float | None = None                # above the WGS84 ellipsoid
    velocity_mps: tuple | None = None         # east, north, up (up may be None)
    acc_h_m: float = 30.0                     # 95 % bounds
    acc_v_m: float = 45.0
    acc_speed_mps: float = 3.0
    acc_time_s: float = 0.5
    source: str = "remote_id"                 # or "network"
    transmitter: str = ""                     # radio address of a broadcast; empty where unknown
    received: float | None = None             # reception time on the same clock


# ------------------------------------------------------------------------------------------------ Remote ID messages
def _alt(v):
    return None if v == 0 else v * 0.5 - 1000.0


def decode_message(raw: bytes) -> dict:
    """Basic ID and Location messages of ASTM F3411 (25 bytes) or a pack of them; other types give nothing."""
    if len(raw) < 1:
        raise ValueError("empty Remote ID message")
    kind = raw[0] >> 4
    if kind == 0xF:
        if len(raw) < 3 or raw[1] != 25 or not 1 <= raw[2] <= 9 or len(raw) < 3 + 25 * raw[2]:
            raise ValueError("malformed Remote ID message pack")
        out = {}
        for k in range(raw[2]):
            m = raw[3 + 25 * k:28 + 25 * k]
            if m[0] >> 4 != 0xF:
                got = decode_message(m)
                if "uas_id" in got and "uas_id" in out:        # serial number first, session id second
                    continue
                out.update(got)
        return out
    if len(raw) < 25:
        raise ValueError(f"Remote ID message of {len(raw)} bytes, 25 expected")
    if kind == 0:
        uid = raw[2:22].split(b"\0")[0]
        if raw[1] >> 4 == 0 or not uid:
            return {}
        # serial number and registration are text; UTM and session ids are binary
        return {"uas_id": uid.decode("ascii", "replace") if raw[1] >> 4 in (1, 2) else raw[2:22].hex(), "ua_type": raw[1] & 15}
    if kind != 1:
        return {}
    fl, direction, sh, sv, lat, lon, _, geo, _, acc1, acc2, ts, acc3 = struct.unpack("<BBBbiiHHHBBHB", raw[1:24])
    if lat == 0 and lon == 0:
        return {}
    speed = None if sh == 255 and fl & 1 else sh * 0.75 + 255 * 0.25 if fl & 1 else sh * 0.25
    course = math.radians(direction + 180 * (fl >> 1 & 1))
    return {"status": fl >> 4, "lat_deg": lat * 1e-7, "lon_deg": lon * 1e-7, "alt_m": _alt(geo),
            "velocity_mps": None if speed is None or direction + 180 * (fl >> 1 & 1) > 360 else
            (speed * math.sin(course), speed * math.cos(course), None if sv == 126 else sv * 0.5),
            "acc_h_m": HOR_ACC.get(acc1 & 15), "acc_v_m": VER_ACC.get(acc1 >> 4), "acc_speed_mps": SPEED_ACC.get(acc2 & 15),
            "acc_time_s": (acc3 & 15) * 0.1 or None, "hour_s": None if ts == 0xFFFF else ts * 0.1}


def _class(table: dict, bound: float | None) -> int:
    """The tightest class whose bound still holds; 0 = unknown."""
    return max((k for k, v in table.items() if bound is not None and bound <= v), key=lambda k: -table[k], default=0)


def encode_pack(uas_id: str, lat_deg, lon_deg, alt_m, velocity, unix_s, acc_h_m=10.0, acc_v_m=10.0, acc_speed_mps=1.0,
                acc_time_s=0.1, ua_type: int = 2) -> bytes:
    """A message pack with a Basic ID (serial number) and a Location message, for synthetic feeds and tests."""
    uid = uas_id.encode("ascii")
    if not 0 < len(uid) <= 20:
        raise ValueError("a Remote ID has 1 to 20 ASCII characters")
    basic = bytes([0x02, 1 << 4 | ua_type]) + uid.ljust(20, b"\0") + bytes(3)
    e, n, u = velocity
    sp, course = math.hypot(e, n), int(round(math.degrees(math.atan2(e, n)))) % 360
    slow = sp <= 63.75
    sh = int(round(sp / 0.25)) if slow else min(int(round((sp - 63.75) / 0.75)), 254)
    flags = 2 << 4 | (course >= 180) << 1 | (not slow)
    geo = 0 if alt_m is None else int(np.clip(round((alt_m + 1000) / 0.5), 1, 65534))
    loc = bytes([0x12]) + struct.pack(
        "<BBBbiiHHHBBHB", flags, course % 180, sh, int(np.clip(round(u / 0.5), -124, 124)), int(round(lat_deg * 1e7)),
        int(round(lon_deg * 1e7)), 0, geo, 0, _class(VER_ACC, acc_v_m) << 4 | _class(HOR_ACC, acc_h_m),
        _class(SPEED_ACC, acc_speed_mps), int(round(unix_s % 3600 * 10)) % 36000, int(min(max(round(acc_time_s * 10), 1), 15))) + b"\0"
    return bytes([0xF2, 25, 2]) + basic + loc


class RemoteIdReceiver:
    """Joins the messages of each transmitter into reports. ``epoch``: UTC of track time 0."""

    def __init__(self, epoch: float = 0.0):
        self.epoch, self._id, self.n_bad = epoch, {}, 0

    def feed(self, transmitter: str, raw: bytes, received_unix: float) -> IdentityReport | None:
        try:
            m = decode_message(raw)
        except (ValueError, struct.error):
            self.n_bad += 1
            return None
        if "uas_id" in m:
            self._id[transmitter] = m["uas_id"]
        if "lat_deg" not in m or transmitter not in self._id or not abs(m["lat_deg"]) <= 90 or not abs(m["lon_deg"]) <= 180:
            return None
        t = received_unix
        if m["hour_s"] is not None:                       # seconds after the full hour: take the hour nearest to reception
            t = 3600 * round((received_unix - m["hour_s"]) / 3600) + m["hour_s"]
        return IdentityReport(self._id[transmitter], t - self.epoch, m["lat_deg"], m["lon_deg"], m["alt_m"], m["velocity_mps"],
                              m["acc_h_m"] or 30.0, m["acc_v_m"] or 45.0, m["acc_speed_mps"] or 3.0, m["acc_time_s"] or 1.0,
                              "remote_id", transmitter, received_unix - self.epoch)


# ------------------------------------------------------------------------------------------------ the check
@dataclass
class IdentityConfig:
    window: int = 5                           # reports of an id that are compared, newest first
    min_reports: int = 3                      # before a claim is accepted or contradicted
    gate: float = 22.0                        # squared distance; 6 values compared: about 1 in 800 true pairs lies above
    margin: float = 6.0                       # a pairing counts only if the next best explanation is this much worse
    observe_s: float = 4.0                    # a track must be this old before it can be called non-cooperative
    relink_s: float = 3.0                     # an id whose track has just ended waits this long for the new track
    report_life_s: float = 5.0                # an id is live this long after its last report
    hold_s: float = 1.0                       # a contradiction must last this long before it is an alert
    max_age_s: float = 3.0                    # a report older than this at reception counts as a replay
    track_sigma_m: float = 2.0                # floor for the track's own error, per axis
    track_sigma_mps: float = 1.0
    use_height: bool = True                   # False where the tracks carry a height prior
    offset_max_m: float = 500.0               # search radius for the likely sender of a false position


@dataclass
class _Track:
    first: float
    t: list = field(default_factory=list)
    x: list = field(default_factory=list)     # position and velocity
    sigma: float = 0.0
    cls: str = "unknown"
    match: dict = field(default_factory=dict)  # source -> claim key
    _arr: tuple | None = None

    def arrays(self) -> tuple:
        if self._arr is None:
            self._arr = np.array(self.t), np.array(self.x)
        return self._arr


def _place(p) -> list:
    return [round(float(x), 1) for x in p]


def in_circle(center_m, radius_m: float, z_max_m: float = 1000.0):
    """Coverage test for :class:`IdentityChecker`: a cylinder around a point of the local frame."""
    c = np.asarray(center_m, float)[:2]
    return lambda p: bool(np.linalg.norm(np.asarray(p)[:2] - c) <= radius_m and p[2] <= z_max_m)


class IdentityChecker:
    """Call :meth:`report` for every declared position and :meth:`update` once per track frame.

    ``coverage(position)`` says where the radar would see a drone; only there can a missing track contradict a claim."""

    def __init__(self, frame: GeoFrame, coverage, cfg: IdentityConfig | None = None):
        self.frame, self.coverage, self.cfg = frame, coverage, cfg or IdentityConfig()
        self.tracks: dict = {}
        self.claims: dict = {}                # (source, id, transmitter) -> list of (t, position, velocity, sigmas)
        self.replayed: dict = {}              # claim key -> (time, position) of the last replayed message
        self.last_report: dict = {}           # source -> newest reception, tells a dead feed from an empty sky
        self.supported: dict = {}             # claim key -> (time, track) of its last match
        self.now = -math.inf
        self._since: dict = {}                # contradiction -> when it began
        self._alerts: list = []

    # -------------------------------------------------------------------------------------------- input
    def report(self, r: IdentityReport):
        key, rx = (r.source, r.uas_id, r.transmitter), r.t if r.received is None else r.received
        self.last_report[r.source] = max(self.last_report.get(r.source, -math.inf), rx)
        p = self.frame.to_local(r.lat_deg, r.lon_deg, self.frame.alt_m if r.alt_m is None else r.alt_m)
        if abs(rx - r.t) > self.cfg.max_age_s:
            self.replayed[key] = rx, p
            return
        v = np.array([np.nan] * 3 if r.velocity_mps is None else [np.nan if c is None else c for c in r.velocity_mps], float)
        speed = np.linalg.norm(np.nan_to_num(v[:2], nan=15.0))
        s_t = r.acc_time_s / R95_1D * speed / math.sqrt(2)                 # a late clock shifts the place along the path
        rows = self.claims.setdefault(key, [])
        if rows and r.t <= rows[-1][0]:
            return                                                        # the same position received twice
        rows.append((r.t, p, v, math.hypot(r.acc_h_m / R95_2D, s_t),
                     math.inf if r.alt_m is None else r.acc_v_m / R95_1D, r.acc_speed_mps / R95_1D))
        del rows[:-self.cfg.window]

    # -------------------------------------------------------------------------------------------- comparison
    def _residual(self, rows: list, tr: _Track):
        """Reports minus track at the reports' own times: ``(n, 6)`` and the mean sigmas."""
        t = np.array([r[0] for r in rows])
        tt, X = tr.arrays()
        ok = (t >= tt[0] - 0.15) & (t <= tt[-1] + 0.3)
        if not ok.any():
            return None
        x = np.stack([np.interp(t[ok], tt, X[:, k]) for k in range(6)], axis=1)
        x[:, :3] += x[:, 3:] * np.clip(t[ok] - tt[-1], 0, 0.3)[:, None]     # the newest report may lead the newest track
        rows = [r for r, k in zip(rows, ok) if k]
        d = np.stack([np.r_[r[1], r[2]] for r in rows]) - x
        return d, np.mean([[r[3], r[4], r[5]] for r in rows], axis=0)

    def _distance(self, rows: list, tr: _Track) -> tuple:
        """Squared distance of the mean residual, and how many reports it rests on. GNSS errors last longer than the
        window, so averaging is not taken to shrink them."""
        got = self._residual(rows, tr)
        if got is None:
            return math.inf, 0
        d, (sh, sz, sv) = got
        s0, c = max(self.cfg.track_sigma_m, tr.sigma), self.cfg
        m = d.mean(axis=0)
        var = np.array([sh ** 2 + s0 ** 2] * 2 + [sz ** 2 + s0 ** 2] + [sv ** 2 + c.track_sigma_mps ** 2] * 3)
        use = np.isfinite(m) & np.isfinite(var)
        if not c.use_height:
            use[[2, 5]] = False
        return float(np.sum(m[use] ** 2 / var[use])), len(d)

    def _row(self, rows: list, tracks: list) -> list:
        """Distances of one claim to all tracks; pairs that are clearly far apart are not worked out."""
        t, p, _, sh = rows[-1][:4]
        if not tracks:
            return []
        now = np.array([tr.x[-1][:5] for tr in tracks])
        at = now[:, :2] + now[:, 3:5] * (t - np.array([tr.t[-1] for tr in tracks]))[:, None]
        reach = 100.0 + 4 * math.sqrt(self.cfg.gate) * np.hypot(sh, np.maximum(self.cfg.track_sigma_m, [tr.sigma for tr in tracks]))
        near = np.linalg.norm(at - p[:2], axis=1) <= reach
        return [self._distance(rows, tr) if k else (math.inf, len(rows)) for tr, k in zip(tracks, near)]

    def _assign(self, D: np.ndarray) -> list:
        """Pairs (claim, track, margin) of the best assignment; leaving a claim open costs the gate."""
        n, m = D.shape
        if not n or not m:
            return []

        def solve(E):
            full = np.concatenate([np.minimum(E, 1e6), np.where(np.eye(n) > 0, self.cfg.gate, 1e6)], axis=1)
            r, c = linear_sum_assignment(full)
            return full[r, c].sum(), [(i, j) for i, j in zip(r, c) if j < m and D[i, j] < self.cfg.gate]
        best, pairs = solve(D)
        out = []
        for i, j in pairs:
            E = D.copy()
            E[i, j] = 1e6
            rival = np.any(np.delete(D[i], j) < self.cfg.gate) or np.any(np.delete(D[:, j], i) < self.cfg.gate)
            out.append((i, j, solve(E)[0] - best if rival else math.inf))
        return out

    # -------------------------------------------------------------------------------------------- one track frame
    def update(self, tracks: list, t: float) -> dict:
        """``{track key: {"flag", "uas_id", "source", "assurance", "separation_m"}}`` for the confirmed tracks at ``t``.
        ``tracks``: records of the dApp or of the sensing function."""
        c, self.now = self.cfg, t
        seen = {}
        for r in tracks:
            if r.get("status", "confirmed") != "confirmed":
                continue
            key = r.get("object_id", r.get("id"))
            tr = seen[key] = self.tracks.get(key) or _Track(t)
            tr.t.append(t)
            tr.x.append(np.r_[np.asarray(r["position_m"], float), np.asarray(r["velocity_mps"], float)])
            tr.sigma = float(r.get("position_sigma_m", r.get("position_std_m", 0.0)))
            tr.cls = r.get("class", "unknown")
            while tr.t[-1] - tr.t[0] > (c.window + 2) * 1.5 + c.max_age_s:
                del tr.t[0], tr.x[0]
            tr._arr = None
        self.tracks = seen
        self.claims = {k: v for k, v in self.claims.items() if t - v[-1][0] <= c.report_life_s}
        self.replayed = {k: v for k, v in self.replayed.items() if t - v[0] <= c.report_life_s}
        keys, self._fits, self._unclear = list(seen), {}, set()
        self.supported = {k: v for k, v in self.supported.items() if k in self.claims}
        for source in ("remote_id", "network"):           # the finer positions first; the network's follow them
            claims = [k for k in self.claims if k[0] == source]
            raw = [self._row(self.claims[k], [seen[j] for j in keys]) for k in claims]
            D = np.array([[d if n >= c.min_reports else math.inf for d, n in row] for row in raw]).reshape(len(claims), len(keys))
            for i, k in enumerate(claims):
                self._fits[k] = {j: raw[i][q] for q, j in enumerate(keys)}
                if source == "network":
                    named = [seen[j].match.get("remote_id", (None, None))[1] for j in keys]
                    own = [q for q, u in enumerate(named) if u == k[1] and D[i, q] < c.gate]
                    for q, u in enumerate(named):         # one drone, one id: agree with a settled broadcast where it fits
                        if u is not None and u != k[1]:
                            D[i, q] += c.margin
                        elif own and q not in own:
                            D[i, q] = math.inf
            pairs = {j: (i, m) for i, j, m in self._assign(D)}
            settled = set()
            for q, j in enumerate(keys):
                old = seen[j].match.pop(source, None)
                if q not in pairs:
                    continue
                i, m = pairs[q]
                k = claims[i]
                if k == old or (m >= c.margin and not self._waiting(k, j)):
                    seen[j].match[source] = k
                    self.supported[k] = (t, j)
                    if m >= c.margin:
                        settled.add(i)
            open_ = [i for i in range(len(claims)) if i not in settled]
            for q, j in enumerate(keys):
                if source not in seen[j].match and np.any(D[open_, q] < c.gate):
                    self._unclear.add(j)
        found = [((a["kind"], a["uas_id"], a["source"]), a) for a in self._contradictions()]
        self._since = {k: self._since.get(k, t) for k, _ in found}
        self._alerts = [a for k, a in found if a["kind"] == "replayed_message" or t - self._since[k] >= c.hold_s - 1e-6]
        return {j: self._verdict(j, seen[j]) for j in keys}

    def _young(self, k) -> bool:
        """A track near the claim that is too new to be compared."""
        return any(n < self.cfg.min_reports and d < self.cfg.gate for d, n in self._fits[k].values()) or any(
            not n and np.linalg.norm(self.tracks[j].x[-1][:2] - self.claims[k][-1][1][:2]) <
            20 * (self.now - self.claims[k][-1][0]) + 3 * math.hypot(self.claims[k][-1][3], self.cfg.track_sigma_m)
            for j, (_, n) in self._fits[k].items())

    def _waiting(self, k, j) -> bool:
        """The track that carried this id has just ended or a new one starts nearby: do not hand the id to another."""
        t, last = self.supported.get(k, (-math.inf, j))
        return self._young(k) or (last != j and last not in self.tracks and self.now - t < self.cfg.relink_s)

    def _live(self) -> list:
        return [s for s, r in self.last_report.items() if self.now - r <= 2 * self.cfg.report_life_s]

    def _verdict(self, key, tr: _Track) -> dict:
        for source in ("network", "remote_id"):           # the authenticated source first
            k = tr.match.get(source)
            if k:
                d, _ = self._residual(self.claims[k], tr)
                return {"flag": "cooperative", "uas_id": k[1], "source": source, "assurance": ASSURANCE[source],
                        "separation_m": round(float(np.linalg.norm(d.mean(axis=0)[:2])), 2)}
        early = any(n and d < self.cfg.gate for f in self._fits.values() for j, (d, n) in f.items() if j == key and n < self.cfg.min_reports)
        if tr.cls in NO_ID_CLASSES:
            return {"flag": "not_applicable"}
        if key in self._unclear or early or not self._live() or tr.t[-1] - tr.first < self.cfg.observe_s:
            return {"flag": "pending"}
        return {"flag": "non_cooperative"}

    # -------------------------------------------------------------------------------------------- alerts
    def alerts(self) -> list:
        """Claims that the radar or the feed itself has contradicted for ``hold_s``, as of the last :meth:`update`."""
        return list(self._alerts)

    def _contradictions(self) -> list:
        c, out = self.cfg, []
        taken = {k: j for j, tr in self.tracks.items() for k in tr.match.values()}
        by_id = {}
        for k in self.claims:
            by_id.setdefault(k[:2], []).append(k)
        for (source, uid), ks in by_id.items():
            far = [k for k in ks if any(np.linalg.norm((self.claims[k][-1][1] - self.claims[q][-1][1])[:2]) >
                                        5 * (self.claims[k][-1][3] + self.claims[q][-1][3]) + 100 for q in ks if q != k)]
            if far:
                out.append({"kind": "duplicate_id", "uas_id": uid, "source": source, "transmitters": sorted(k[2] for k in far),
                            "claimed_positions_m": [_place(self.claims[k][-1][1]) for k in far]})
        for k, (_, p) in self.replayed.items():
            out.append({"kind": "replayed_message", "uas_id": k[1], "source": k[0], "transmitters": [k[2]], "claimed_positions_m": [_place(p)]})
        for k, rows in self.claims.items():
            if k in taken or len(rows) < c.min_reports or not all(self.coverage(r[1]) for r in rows):
                continue
            fits = self._fits.get(k, {})
            near = [j for j, (d, n) in fits.items() if d < c.gate]
            if near:
                other = [j for j in near if k[0] in self.tracks[j].match and j not in self._unclear]
                if other and len(near) == len(other):
                    out.append({"kind": "second_id_on_track", "uas_id": k[1], "source": k[0], "track": other[0],
                                "claimed_positions_m": [_place(rows[-1][1])]})
                continue
            if self._young(k) or self.now - self.supported.get(k, (-math.inf,))[0] < c.relink_s + c.min_reports:
                continue                                    # the radar has just lost it, or has just found it again
            a = {"kind": "position_unsupported", "uas_id": k[1], "source": k[0],
                 "claimed_positions_m": [_place(rows[-1][1])]}
            sender = self._sender(rows, {j: tr for j, tr in self.tracks.items() if not tr.match and tr.cls not in NO_ID_CLASSES})
            out.append({**a, **sender})
        return out

    def _sender(self, rows: list, tracks: dict) -> dict:
        """A drone that shifts its position keeps its true speed: an undeclared track that moves like the claim, at a
        steady distance. A hint for the operator, not a verdict."""
        fit = []
        for j, tr in tracks.items():
            got = self._residual(rows, tr)
            if got is None or len(got[0]) < self.cfg.min_reports:
                continue
            d, (_, _, sv) = got
            off = np.linalg.norm(d[:, :2].mean(axis=0))
            moving = np.linalg.norm(tr.x[-1][3:5]) > 2.0
            dv = d[:, 3:5].mean(axis=0) / math.hypot(sv, self.cfg.track_sigma_mps)
            if moving and off <= self.cfg.offset_max_m and np.all(np.isfinite(dv)):
                fit.append((float(dv @ dv), j, float(off)))
        fit.sort()
        if fit and fit[0][0] < 6.0 and (len(fit) == 1 or fit[1][0] - fit[0][0] > self.cfg.margin):
            return {"likely_track": fit[0][1], "offset_m": round(fit[0][2], 1)}
        return {}


def annotate(tracks: list, verdicts: dict) -> list:
    """Copies of the track records with their identity, for the outputs (SAPIENT, exposure)."""
    return [dict(r, identity=verdicts[k]) if (k := r.get("object_id", r.get("id"))) in verdicts else dict(r) for r in tracks]
