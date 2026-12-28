"""Track output in SAPIENT, BSI Flex 335 v2.0 (roadmap item 7.1).

SAPIENT is the UK interface standard between sensors, effectors and a fusion node in counter-drone systems. Here the
sensing system registers as one radar node and reports its confirmed tracks as detection reports:

* :class:`SapientNode` builds the messages: registration, status, detection reports, task acknowledgements;
* :class:`SapientClient` runs the connection: register, wait for the acknowledgement, status, detections, goodbye;
* :func:`check` applies the standard's own field annotations and the published rules of the official test harness;
* :data:`FIELD_MAP` lists every field of our two track outputs with its place in SAPIENT, or why it is not sent.

Inputs are the track frames of the uplink dApp (:meth:`droneisac.dapp_core.SrsDappCore.take_frames`) and the results of
the sensing function (:class:`droneisac.senf.SensingResult`). Send results *after* exposure control, so that exclusion
zones hold here as well; ``exclusion`` applies them again. SAPIENT defines no security of its own: run the connection
inside a protected network or a TLS tunnel.

Needs ``protobuf`` (``pip install droneisac[sapient]``). The message definitions are Dstl's, Apache License 2.0
(``sapient_bsi335/``).
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

ICD_VERSION = "BSI Flex 335 v2.0"
PACKAGE = "sapient_msg.bsi_flex_335_v2_0"
HERE = Path(__file__).resolve().parent / "sapient_bsi335"
MAX_MESSAGE_BYTES = 1 << 20
ACK_TIMEOUT_S = 30.0               # clause 6.2.2: without an answer in 30 s the node reconnects

# Our classes in the core taxonomy (Table 96). "drone" does not say rotary or fixed wing, so it stops at level 0.
TAXONOMY = {
    "multirotor": ("Air Vehicle", "UAV Rotary Wing"), "fixed_wing": ("Air Vehicle", "UAV Fixed Wing"),
    "drone": ("Air Vehicle", None), "bird": ("Animal", "Bird"), "pedestrian": ("Human", None),
    "car": ("Land Vehicle", ">2 wheels - Light"), "vehicle": ("Land Vehicle", None), "robot": ("Other", None),
}

ALERT_TEXT = {
    "position_unsupported": "Declared position without a drone", "duplicate_id": "One declared id in two places",
    "replayed_message": "Old identity message sent again", "second_id_on_track": "Two declared ids on one drone",
}

# (source, our field, SAPIENT field or None, note)
FIELD_MAP = [
    ("dapp", "time_s", "timestamp", "track time plus the epoch; one time for all reports of a frame"),
    ("dapp", "n_live", None, "tentative tracks are not reported"),
    ("dapp", "tracks.id", "detection_report.object_id", "one ULID per track, kept while the track lives"),
    ("dapp", "tracks.status", None, "always confirmed; tentative tracks are not reported"),
    ("dapp", "tracks.score", "detection_report.track_info[hits]", "a count of updates, not a probability"),
    ("dapp", "tracks.position_m", "detection_report.location.x, y, z",
     "WGS84 degrees and metres above the ellipsoid; z left out where height is a prior, not a measurement"),
    ("dapp", "tracks.velocity_mps", "detection_report.enu_velocity", "up rate left out with z"),
    ("dapp", "tracks.position_std_m", "detection_report.location.x_error, y_error", "one sigma, in degrees"),
    ("dapp", "tracks.class", "detection_report.classification.type, sub_class", "core taxonomy; left out while unknown"),
    ("dapp", "tracks.class_confidence", "detection_report.classification.confidence", "share of the track's votes"),
    ("dapp", "tracks.camera.class_name", "detection_report.object_info[camera class]", "only with camera fusion"),
    ("dapp", "tracks.camera.track_id", "detection_report.object_info[camera track]", "only with camera fusion"),
    ("dapp", "tracks.camera.distance_m", "detection_report.object_info[camera distance]", "only with camera fusion"),
    ("dapp", "tracks.camera.t", None, "equals the frame time whenever a camera match is reported"),
    ("senf", "t", "timestamp", "result time plus the epoch"),
    ("senf", "session_id", None, "internal to the 5G core; SAPIENT identifies the node and its task"),
    ("senf", "measurement_id", None, "internal to the 5G core"),
    ("senf", "fulfilment", None, "quality of service towards the 3GPP consumer"),
    ("senf", "objects.object_id", "detection_report.object_id", "one ULID per track, kept while the track lives"),
    ("senf", "objects.position_m", "detection_report.location.x, y, z", "WGS84 degrees and metres above the ellipsoid"),
    ("senf", "objects.velocity_mps", "detection_report.enu_velocity", "east, north, up"),
    ("senf", "objects.class", "detection_report.classification.type, sub_class", "core taxonomy; left out while unknown"),
    ("senf", "objects.class_confidence", "detection_report.classification.confidence", "share of the track's votes"),
    ("senf", "objects.position_sigma_m", "detection_report.location.x_error, y_error, z_error",
     "one sigma, the same for each axis; x and y in degrees"),
    ("senf", "objects.links", "detection_report.track_info[links]", "radio links that support the track"),
    ("identity", "identity.uas_id", "detection_report.id", "only for a cooperative track (identity.annotate)"),
    ("identity", "identity.flag", "detection_report.object_info[identity]", "cooperative, non_cooperative, not_applicable or pending"),
    ("identity", "identity.source", None, "told by the assurance"),
    ("identity", "identity.assurance", "detection_report.object_info[identity assurance]", "self-declared, or authenticated by the network"),
    ("identity", "identity.separation_m", "detection_report.object_info[declared position offset]", "declared against tracked position"),
]


# ------------------------------------------------------------------------------------------------ message classes
def _varints(data: bytes) -> dict:
    """Fields of a small message that holds only varints and strings: ``{number: value}``."""
    out, i = {}, 0

    def varint(i):
        v = s = 0
        while True:
            b = data[i]
            v |= (b & 0x7F) << s
            i, s = i + 1, s + 7
            if not b & 0x80:
                return v, i
    while i < len(data):
        tag, i = varint(i)
        if tag & 7 == 0:
            out[tag >> 3], i = varint(i)
        else:
            n, i = varint(i)
            out[tag >> 3], i = data[i:i + n], i + n
    return out


@lru_cache(maxsize=1)
def _schema():
    """Message class and the annotations of every field: ``(SapientMessage, {full name: {number: 1}})``."""
    try:
        from google.protobuf import descriptor_pb2, descriptor_pool, message_factory, unknown_fields
    except ImportError as e:
        raise ImportError("SAPIENT output needs protobuf: pip install droneisac[sapient]") from e
    fds = descriptor_pb2.FileDescriptorSet.FromString((HERE / "bsi_flex_335_v2_0.binpb").read_bytes())
    pool = descriptor_pool.DescriptorPool()               # own pool: no clash with another copy of the definitions
    notes = {}

    def note(name, options):
        for f in unknown_fields.UnknownFieldSet(options):
            if f.field_number == 50001:                   # field_options / oneof_options of proto_options.proto
                notes[name] = _varints(f.data)

    def walk(prefix, msg):
        name = f"{prefix}.{msg.name}"
        for f in msg.field:
            note(f"{name}.{f.name}", f.options)
        for o in msg.oneof_decl:
            note(f"{name}.{o.name}", o.options)
        for m in msg.nested_type:
            walk(name, m)
    for f in fds.file:
        pool.Add(f) if hasattr(pool, "Add") else pool.AddSerializedFile(f.SerializeToString())
        for m in f.message_type:
            walk(f.package, m)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName(f"{PACKAGE}.SapientMessage")), notes


def message(fields: dict):
    """A ``SapientMessage`` from nested dicts, with enums by name."""
    from google.protobuf.json_format import ParseDict
    return ParseDict(fields, _schema()[0]())


def to_dict(msg) -> dict:
    from google.protobuf.json_format import MessageToDict
    return MessageToDict(msg, preserving_proto_field_name=True)


def pack(msg) -> bytes:
    """Wire format: length as 32-bit little endian, then the message."""
    raw = msg.SerializeToString()
    return struct.pack("<I", len(raw)) + raw


def unpack(buffer: bytes):
    """All complete messages at the start of ``buffer``, and the rest of it."""
    out = []
    while len(buffer) >= 4:
        n = struct.unpack("<I", buffer[:4])[0]
        if n > MAX_MESSAGE_BYTES:
            raise ValueError(f"SAPIENT message of {n} bytes exceeds the {MAX_MESSAGE_BYTES} byte limit")
        if len(buffer) < 4 + n:
            break
        out.append(_schema()[0].FromString(buffer[4:4 + n]))
        buffer = buffer[4 + n:]
    return out, buffer


# ------------------------------------------------------------------------------------------------ identifiers, position
_B32 = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_ULID = re.compile("[0-7][0-9A-HJKMNP-TV-Z]{25}")
_UUID4 = re.compile("[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")


def ulid(unix_s: float, entropy=os.urandom) -> str:
    """ULID: 48 bits of milliseconds and 80 random bits in Crockford base 32."""
    v = (int(unix_s * 1000) << 80) | int.from_bytes(entropy(10), "big")
    return "".join(_B32[(v >> (5 * k)) & 31] for k in range(25, -1, -1))


def node_uuid(name: str) -> str:
    """The same name always gives the same id, in the version 4 layout that SAPIENT asks for, so a node keeps its
    identity across restarts. Use a name that is unique to the installation."""
    b = bytearray(hashlib.sha256(f"droneisac/{name}".encode()).digest()[:16])
    b[6], b[8] = b[6] & 0x0F | 0x40, b[8] & 0x3F | 0x80
    h = b.hex()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


_A, _E2 = 6378137.0, 6.69437999014e-3                     # WGS84


@dataclass(frozen=True)
class GeoFrame:
    """Local east-north-up frame on the WGS84 ellipsoid; exact, unlike the flat frame of measurement level D."""

    lat_deg: float
    lon_deg: float
    alt_m: float = 0.0

    def _axes(self):
        la, lo = math.radians(self.lat_deg), math.radians(self.lon_deg)
        s, c, sl, cl = math.sin(la), math.cos(la), math.sin(lo), math.cos(lo)
        n = _A / math.sqrt(1 - _E2 * s * s)
        o = np.array([(n + self.alt_m) * c * cl, (n + self.alt_m) * c * sl, (n * (1 - _E2) + self.alt_m) * s])
        return o, np.array([[-sl, cl, 0.0], [-s * cl, -s * sl, c], [c * cl, c * sl, s]])

    def to_geodetic(self, p) -> tuple:
        """Latitude and longitude in degrees, metres above the ellipsoid."""
        o, R = self._axes()
        x, y, z = o + R.T @ np.asarray(p, float)
        r = math.hypot(x, y)
        la = math.atan2(z, r * (1 - _E2))
        for _ in range(6):
            n = _A / math.sqrt(1 - _E2 * math.sin(la) ** 2)
            h = r / math.cos(la) - n
            la = math.atan2(z, r * (1 - _E2 * n / (n + h)))
        n = _A / math.sqrt(1 - _E2 * math.sin(la) ** 2)
        return math.degrees(la), math.degrees(math.atan2(y, x)), r / math.cos(la) - n

    def to_local(self, lat_deg, lon_deg, alt_m) -> np.ndarray:
        o, R = self._axes()
        return R @ (GeoFrame(lat_deg, lon_deg, alt_m)._axes()[0] - o)

    def degrees(self, sigma_m: float) -> tuple:
        """A length in metres as (latitude, longitude) degrees at the reference point."""
        s = math.sin(math.radians(self.lat_deg))
        w = 1 - _E2 * s * s
        n, m = _A / math.sqrt(w), _A * (1 - _E2) / w ** 1.5
        return math.degrees(sigma_m / m), math.degrees(sigma_m / (n * math.cos(math.radians(self.lat_deg))))


# ------------------------------------------------------------------------------------------------ the node
_LL = {"location_units": "LOCATION_COORDINATE_SYSTEM_LAT_LNG_DEG_M", "location_datum": "LOCATION_DATUM_WGS84_E"}
_RB = {"range_bearing_units": "RANGE_BEARING_COORDINATE_SYSTEM_DEGREES_M", "range_bearing_datum": "RANGE_BEARING_DATUM_TRUE"}


def _seconds(v: float) -> dict:
    return {"units": "TIME_UNITS_SECONDS", "value": float(v)}


@dataclass
class SapientNode:
    """The sensing system as one SAPIENT radar node.

    ``frame``: place of the local frame's origin. ``height_measured``: False where the tracks carry a height prior (the
    uplink chain by default); height and climb rate are then left out, which SAPIENT reads as "any altitude".
    ``report_lost``: when a reported track ends, send one last report with state "lost".
    ``epoch``: UTC of track time 0; None takes it from the clock at the first frame, for replayed captures."""

    name: str
    frame: GeoFrame
    position_m: tuple = (0.0, 0.0, 25.0)
    range_m: float = 1000.0
    azimuth_deg: float = 0.0                              # centre of the field of view, clockwise from true north
    azimuth_width_deg: float = 360.0
    elevation_width_deg: float = 90.0
    band: str = "n78"
    height_measured: bool = True
    report_lost: bool = True
    status_interval_s: float = 5.0
    latency_s: float = 1.0
    position_sigma_m: float = 1.0                         # typical value for the registration
    classes: tuple = tuple(TAXONOMY)
    exclusion: tuple = ()
    epoch: float | None = None
    clock: object = time.time
    entropy: object = os.urandom
    node_id: str = ""
    _alerts: dict = field(default_factory=dict, init=False, repr=False)
    _ids: dict = field(default_factory=dict, repr=False)  # track id -> [object ULID, last report]
    _status_new: bool = field(default=True, repr=False)

    def __post_init__(self):
        self.node_id = self.node_id or node_uuid(self.name)
        if not _UUID4.fullmatch(self.node_id):
            raise ValueError(f"node_id must be a lower-case version 4 UUID, not {self.node_id!r}")
        unknown = [c for c in self.classes if c not in TAXONOMY]
        if unknown:
            raise ValueError(f"no SAPIENT class for {unknown}")

    def _message(self, content: dict, unix_s: float | None = None):
        m = message({"node_id": self.node_id, **content})
        m.timestamp.FromNanoseconds(int(round((self.clock() if unix_s is None else unix_s) * 1e6)) * 1000)
        return m

    def _ulid(self) -> str:
        return ulid(self.clock(), self.entropy)

    def _location(self, p, sigma_m=None, height=True, sigma_z=None) -> dict:
        lat, lon, alt = self.frame.to_geodetic(p)
        out = {"x": round(lon, 7), "y": round(lat, 7), "coordinate_system": _LL["location_units"], "datum": _LL["location_datum"]}
        if height:
            out["z"] = round(alt, 2)
            if sigma_z is not None:
                out["z_error"] = round(float(sigma_z), 2)
        if sigma_m is not None:
            out["y_error"], out["x_error"] = (round(v, 9) for v in self.frame.degrees(float(sigma_m)))
        return out

    def registration(self):
        from . import __version__
        tree = {}
        for c in self.classes:
            top, sub = TAXONOMY[c]
            tree.setdefault(top, [])
            if sub and sub not in tree[top]:
                tree[top].append(sub)
        prob = "Probability"
        track = [("DETECTION_REPORT_CATEGORY_TRACK", "hits", "count"), ("DETECTION_REPORT_CATEGORY_TRACK", "links", "names"),
                 ("DETECTION_REPORT_CATEGORY_OBJECT", "camera class", "name"),
                 ("DETECTION_REPORT_CATEGORY_OBJECT", "camera track", "id"),
                 ("DETECTION_REPORT_CATEGORY_OBJECT", "camera distance", "metres"),
                 ("DETECTION_REPORT_CATEGORY_OBJECT", "identity", "cooperative, non_cooperative, not_applicable, pending"),
                 ("DETECTION_REPORT_CATEGORY_OBJECT", "identity assurance", "text"),
                 ("DETECTION_REPORT_CATEGORY_OBJECT", "declared position offset", "metres")]
        detection = {
            "location_type": _LL,
            "detection_report": [{"category": a, "type": b, "units": u} for a, b, u in track],
            "detection_class_definition": [{
                "confidence_definition": "CONFIDENCE_DEFINITION_SINGLE_CLASS",
                "class_definition": [{"type": k, "units": prob, "sub_class": [{"type": s, "units": prob, "level": 1} for s in v]}
                                     for k, v in tree.items()]}],
            "velocity_type": {"enu_velocity_units": {"east_north_rate_units": "SPEED_UNITS_MS", "up_rate_units": "SPEED_UNITS_MS"},
                              "location_datum": _LL["location_datum"]},
            "geometric_error": {"type": "Standard Deviation", "units": "x and y: degrees, z: metres", "variation_type": "Per track",
                                "performance_value": [{"type": "Horizontal position", "units": "metres",
                                                       "unit_value": f"{self.position_sigma_m:g}"}]}}
        return self._message({"registration": {
            "node_definition": [{"node_type": "NODE_TYPE_RADAR", "node_sub_type": ["5G NR integrated sensing and communication"]}],
            "icd_version": ICD_VERSION, "name": self.name, "short_name": self.name[:16],
            "capabilities": [{"category": "Radar", "type": "Frequency band", "value": self.band, "units": "3GPP band"},
                             {"category": "Radar", "type": "Maximum range", "value": f"{self.range_m:g}", "units": "metres"}],
            "status_definition": {"status_interval": _seconds(self.status_interval_s), "location_definition": _LL,
                                  "field_of_view_definition": _RB},
            "mode_definition": [{
                "mode_name": "Default", "mode_type": "MODE_TYPE_PERMANENT", "mode_description": "Track and classify",
                "settle_time": _seconds(1.0), "maximum_latency": _seconds(self.latency_s), "scan_type": "SCAN_TYPE_FIXED",
                "tracking_type": "TRACKING_TYPE_TRACKLET", "detection_definition": [detection],
                "task": {"concurrent_tasks": 1,
                         "region_definition": {"region_type": ["REGION_TYPE_AREA_OF_INTEREST"], "region_area": [_LL]},
                         "command": [{"type": "COMMAND_TYPE_REQUEST", "units": "Registration, Status, Start, Stop",
                                      "completion_time": _seconds(1.0)}]}}],
            "config_data": [{"manufacturer": "droneisac (open source)", "model": "5G NR ISAC", "software_version": __version__}]}})

    def status(self, system: str = "OK"):
        """``system``: OK, WARNING, ERROR or GOODBYE."""
        info, self._status_new = "INFO_NEW" if self._status_new or system != "OK" else "INFO_UNCHANGED", system != "OK"
        return self._message({"status_report": {
            "report_id": self._ulid(), "system": f"SYSTEM_{system}", "info": info, "mode": "Default",
            "node_location": self._location(self.position_m),
            "field_of_view": {"range_bearing": {
                "azimuth": self.azimuth_deg % 360, "elevation": 0.0, "range": self.range_m,
                "horizontal_extent": self.azimuth_width_deg, "vertical_extent": self.elevation_width_deg,
                "coordinate_system": _RB["range_bearing_units"], "datum": _RB["range_bearing_datum"]}}}})

    def new_session(self):
        """After a (re)connection the first status counts as new again."""
        self._status_new = True

    # -------------------------------------------------------------------------------------------- detections
    def _time(self, t: float) -> float:
        if self.epoch is None:
            self.epoch = self.clock() - t
        return self.epoch + t

    def _report(self, tr: dict) -> dict:
        p, v = (np.asarray(tr[k], float) for k in ("position_m", "velocity_mps"))
        sigma = tr.get("position_sigma_m", tr.get("position_std_m"))
        # The harness takes a rate of exactly 0 for a missing one, so a hovering target is sent as 1 um/s.
        rate = [float(x) if x else 1e-6 for x in np.round(v, 3)]
        rep = {"location": self._location(p, sigma, self.height_measured, tr.get("position_sigma_m")),
               "enu_velocity": {"east_rate": rate[0], "north_rate": rate[1], **({"up_rate": rate[2]} if self.height_measured else {})}}
        info = [("hits", tr["score"], "g")] if "score" in tr else []
        if tr.get("links"):
            info.append(("links", ", ".join(map(str, tr["links"])), ""))
        if info:
            rep["track_info"] = [{"type": k, "value": format(x, f)} for k, x, f in info]
        cam = tr.get("camera")
        if cam:
            rep["object_info"] = [{"type": "camera class", "value": str(cam["class_name"])},
                                  {"type": "camera track", "value": str(cam["track_id"])},
                                  {"type": "camera distance", "value": f"{cam['distance_m']:.2f}"}]
        who = tr.get("identity")
        if who:
            rep.setdefault("object_info", []).append({"type": "identity", "value": who["flag"]})
            if who.get("uas_id"):
                rep["id"] = who["uas_id"]
                rep["object_info"] += [{"type": "identity assurance", "value": who["assurance"]},
                                       {"type": "declared position offset", "value": f"{who['separation_m']:.2f}"}]
        cls = tr.get("class", "unknown")
        if cls in TAXONOMY:
            top, sub = TAXONOMY[cls]
            conf = {"confidence": min(max(float(tr["class_confidence"]), 0.0), 1.0)} if "class_confidence" in tr else {}
            rep["classification"] = [{"type": top, **conf, **({"sub_class": [{"type": sub, "level": 1, **conf}]} if sub else {})}]
        elif cls != "unknown":
            raise ValueError(f"no SAPIENT class for {cls!r}: extend TAXONOMY")
        return rep

    def detections(self, tracks: list, t: float) -> list:
        """One message per confirmed track at track time ``t``, and one "lost" report per track that ended."""
        unix = self._time(t)
        from .sensing_security import apply_exclusion
        ok = [tr for tr in tracks if tr.get("status", "confirmed") == "confirmed"]
        ok, seen, out = apply_exclusion(ok, list(self.exclusion)), {}, []
        for tr in ok:
            key = tr.get("object_id", tr.get("id"))
            oid = self._ids[key][0] if key in self._ids else self._ulid()
            seen[key] = [oid, self._report(tr)]
            out.append(self._message({"detection_report": {"report_id": self._ulid(), "object_id": oid, **seen[key][1]}}, unix))
        # A track that walked into an exclusion zone just goes silent: "lost" would tell that something is in there.
        hidden = {tr.get("object_id", tr.get("id")) for tr in tracks} - set(seen)
        for key, (oid, rep) in self._ids.items():
            if key not in seen and key not in hidden and self.report_lost:
                last = {k: rep[k] for k in ("location", "classification") if k in rep}
                out.append(self._message({"detection_report": {"report_id": self._ulid(), "object_id": oid, "state": "lost", **last}}, unix))
        self._ids = seen
        return out

    def alerts(self, alerts: list, t: float) -> list:
        """Alerts of :class:`droneisac.identity.IdentityChecker`: a message when one begins and one when it ends. Call it
        after :meth:`detections` for the same time. An alert that touches an exclusion zone is not sent."""
        unix, live, out = self._time(t), {}, []
        for a in alerts:
            if any(z.contains(p) for z in self.exclusion for p in a["claimed_positions_m"]) or (
                    "track" in a and a["track"] not in self._ids):
                continue
            key = a["kind"], a["uas_id"], a["source"]
            live[key] = self._alerts.get(key)
            if live[key]:
                continue
            track = a.get("track", a.get("likely_track"))
            note = f"{a['source']}, id {a['uas_id']}"
            body = {"alert_type": "ALERT_TYPE_WARNING", "description": f"{ALERT_TEXT[a['kind']]} ({note})"}
            if len(a["claimed_positions_m"]) == 1:
                body["location"] = self._location(a["claimed_positions_m"][0])
            if track in self._ids:
                body["associated_detection"] = [{"node_id": self.node_id, "object_id": self._ids[track][0]}]
            live[key] = {"alert_id": self._ulid(), **body}
            out.append(self._message({"alert": {**live[key], "status": "ALERT_STATUS_ACTIVE"}}, unix))
        out += [self._message({"alert": {**b, "status": "ALERT_STATUS_CLEAR"}}, unix) for k, b in self._alerts.items() if k not in live]
        self._alerts = live
        return out

    def from_dapp(self, frame: dict) -> list:
        """Messages for one track frame of the uplink dApp."""
        return self.detections(frame["tracks"], float(frame["time_s"]))

    def from_result(self, result: dict) -> list:
        """Messages for one result of the sensing function (after exposure control)."""
        return self.detections(result["objects"], float(result["t"]))

    # -------------------------------------------------------------------------------------------- tasking
    def answer(self, msg) -> tuple[list, bool | None]:
        """Replies to a message of the fusion node, and True / False if it asked to start / stop reporting."""
        if msg.WhichOneof("content") != "task":
            return [], None
        task, req = msg.task, ""
        if task.HasField("command") and task.command.WhichOneof("command") == "request":
            req = task.command.request.strip().lower()
        ok = req in ("registration", "status", "start", "stop") and not task.region
        ack = {"task_id": task.task_id, "task_status": "TASK_STATUS_ACCEPTED" if ok else "TASK_STATUS_REJECTED"}
        if not ok:
            ack["reason"] = ["Only the requests Registration, Status, Start and Stop are supported, without a region"]
        out = [self._message({"destination_id": msg.node_id, "task_ack": ack})]
        if req == "registration" and ok:
            out.append(self.registration())
        if req in ("registration", "status") and ok:       # after a registration the next status must count as new
            self.new_session()
            out.append(self.status())
        return out, {"start": True, "stop": False}.get(req) if ok else None


# ------------------------------------------------------------------------------------------------ connection
class SapientClient:
    """Connects a node to a fusion node or middleware, which is the TCP server.

    ``with SapientClient(node, host, port) as c: c.send(node.from_dapp(frame))``. A background thread answers tasks and
    sends the status at the registered interval. ``errors`` holds what the other side reported as wrong."""

    def __init__(self, node: SapientNode, host: str, port: int, timeout_s: float = ACK_TIMEOUT_S, linger_s: float = 0.5):
        self.node, self.address, self.timeout_s, self.linger_s = node, (host, port), timeout_s, linger_s
        self.errors, self.received, self.n_sent, self.suppressed, self.reporting = [], [], 0, 0, True
        self._lock, self._stop = threading.RLock(), threading.Event()

    def __enter__(self):
        self.sock = socket.create_connection(self.address, self.timeout_s)
        try:
            self._buffer = b""
            self.node.new_session()
            self._write([self.node.registration()])
            end, early = time.monotonic() + self.timeout_s, []
            while True:
                left = end - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"no registration acknowledgement within {self.timeout_s:g} s")
                got = self._read(left)
                early += got                               # tasks can arrive in one read with the acknowledgement
                acks = [m.registration_ack for m in got if m.WhichOneof("content") == "registration_ack"]
                if self.errors:
                    raise ConnectionError(f"registration refused: {self.errors}")
                if acks:
                    if not acks[0].acceptance:
                        raise ConnectionError(f"registration refused: {list(acks[0].ack_response_reason)}")
                    break
            self._write([self.node.status()])
            self._handle(early)
        except BaseException:
            self.sock.close()
            raise
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(2.0)
        try:
            self._write([self.node.status("GOODBYE")])
            end = time.monotonic() + self.linger_s         # a peer may drop messages still in hand when the
            while time.monotonic() < end:                  # connection ends, and unread input would reset it
                self._read(0.1)
            self.sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        self.sock.close()

    def _write(self, msgs: list):
        with self._lock:
            for m in msgs:
                self.sock.sendall(pack(m))
                self.n_sent += 1

    def _read(self, wait_s: float) -> list:
        self.sock.settimeout(max(wait_s, 1e-3))
        try:
            data = self.sock.recv(65536)
        except (socket.timeout, TimeoutError):
            return []
        finally:
            self.sock.settimeout(self.timeout_s)
        if not data:
            raise ConnectionError("the fusion node closed the connection")
        msgs, self._buffer = unpack(self._buffer + data)
        self.received += [m.WhichOneof("content") for m in msgs]
        self.errors += [e for m in msgs if m.WhichOneof("content") == "error" for e in m.error.error_message]
        return msgs

    def _handle(self, msgs: list):
        for m in msgs:
            replies, on = self.node.answer(m)
            self.reporting = self.reporting if on is None else on
            self._write(replies)

    def _run(self):
        due = time.monotonic() + self.node.status_interval_s
        while not self._stop.is_set():
            try:
                if time.monotonic() >= due:
                    self._write([self.node.status()])
                    due += self.node.status_interval_s
                self._handle(self._read(0.05))
            except OSError as e:
                if not self._stop.is_set():
                    self.errors.append(str(e))
                return

    def send(self, msgs: list):
        """Sends detection reports, or drops them while the fusion node has asked to stop."""
        if self.reporting:
            self._write(msgs)
        else:
            self.suppressed += len(msgs)


# ------------------------------------------------------------------------------------------------ checks
def check(msg) -> list[str]:
    """Problems of one message, empty if none.

    Two sources: the annotations in the standard's own proto files (mandatory fields, UUID and ULID formats), and the
    further rules in the published source of the official test harness 5.2.4 that apply to the message types a sensor
    sends, transcribed here. This is not the harness itself."""
    notes, bad = _schema()[1], []

    def rule(ok, path, text):
        if not ok:
            bad.append(f"{path}: {text}")

    def walk(m, path):
        d = m.DESCRIPTOR
        present = {f.name: v for f, v in m.ListFields()}
        for o in d.oneofs:
            if notes.get(o.full_name, {}).get(1) and m.WhichOneof(o.name) is None:
                bad.append(f"{path}.{o.name}: mandatory choice is missing")
        for f in d.fields:
            n, v, p = notes.get(f.full_name, {}), present.get(f.name), f"{path}.{f.name}"
            if n.get(1) and v is None:
                bad.append(f"{p}: mandatory field is missing")
            if v is None:
                continue
            if n.get(2):
                rule(_ULID.fullmatch(v), p, f"not a ULID: {v!r}")
            if n.get(3):
                rule(_UUID4.fullmatch(v), p, f"not a lower-case version 4 UUID: {v!r}")
            if f.enum_type is not None:
                for e in v if not isinstance(v, int) else [v]:
                    rule(e in f.enum_type.values_by_number and e != 0, p, f"enum value {e} is unknown or unspecified")
            if f.message_type is not None and f.message_type.full_name.startswith("sapient_msg."):
                many = not hasattr(v, "ListFields")
                for k, x in enumerate(v if many else [v]):
                    walk(x, f"{p}[{k}]" if many else p)
        name = d.full_name.removeprefix(PACKAGE + ".")
        if name in ("DetectionReport.TrackObjectInfo", "Registration.PerformanceValue", "Registration.GeometricError",
                    "Registration.Capability", "Registration.DetectionReport", "Registration.ConfigurationData"):
            for f in d.fields:
                if notes.get(f.full_name, {}).get(1):
                    rule(getattr(m, f.name) != "", f"{path}.{f.name}", "empty")
        if name == "ENUVelocity":
            rule(m.east_rate != 0 and m.north_rate != 0, path, "the harness takes a rate of exactly 0 for a missing one")
        if name == "Registration.Duration":
            rule(m.value != 0, path, "the harness takes a duration of 0 for a missing one")
        if name == "Registration":
            rule(m.icd_version == ICD_VERSION, path, f"icd_version must be {ICD_VERSION!r}")
        if name == "Registration.TaskDefinition":
            rule(m.HasField("concurrent_tasks"), path, "concurrent_tasks is mandatory for the harness")
        if name == "Registration.LocationType":
            rule((m.HasField("location_units") and m.HasField("location_datum"))
                 != (m.HasField("range_bearing_units") and m.HasField("range_bearing_datum")), path, "units and datum must agree")
        if name == "Location":
            if m.coordinate_system == 1:
                rule(abs(m.x) <= 180 and abs(m.y) <= 90, path, "x must be a longitude and y a latitude")
        if name in ("DetectionReport", "DetectionReport.SubClass", "DetectionReport.DetectionReportClassification"):
            c = m.detection_confidence if name == "DetectionReport" else m.confidence
            rule(0.0 <= c <= 1.0, path, "confidence outside 0 to 1")
        if name == "DetectionReport" and m.classification:
            rule(sum(c.confidence for c in m.classification) <= 1 + 1e-6, path, "class confidences add up to more than 1")
    walk(msg, "SapientMessage")
    rule(msg.HasField("timestamp"), "SapientMessage.timestamp", "mandatory field is missing")
    return list(dict.fromkeys(bad))
