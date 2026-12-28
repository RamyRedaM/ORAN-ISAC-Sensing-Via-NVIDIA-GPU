"""Test gate of roadmap item 7.2: identity cross-check on synthetic identity feeds.

Gate: 95 % or more of the tracks matched correctly; a spoofed position flagged.

* ``decoder``: the Remote ID decoder against the open reference library (github.com/opendroneid/opendroneid-core-c, built as
  a shared library: ``gcc -shared -fPIC -o libodid.so opendroneid.c -lm``), both ways, on random messages.
* ``scenes``: track-level Monte Carlo. 8 to 25 drones and two birds within 600 m for 20 s; 70 % of the drones declare
  themselves by Remote ID (packed and decoded byte by byte), half of those also through the network; the rest are
  silent. Each scene has one drone that shifts its declared position by 50 to 300 m, one declared drone that does not
  exist, one replayed message and one copied id. Track errors, breaks and false tracks are modelled, not simulated radar.
* ``offset``: how large a false offset must be to be seen, by declared accuracy.
* ``chain``: the real radar chain, three sites and eight targets, with the same kinds of feed.

Parameters were chosen on seeds 0 to 59. The published scenes use seeds from 5000, first run after the last change.

    python scripts/identity_study.py [--parts scenes offset chain] [--odid libodid.so]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from droneisac import identity as I  # noqa: E402
from droneisac.sapient import GeoFrame  # noqa: E402

FRAME, EPOCH, DT = GeoFrame(25.0, 55.0, 5.0), 1.8e9 - 7.0, 0.1      # the scenes run across a full hour
BASE_GATES = (10.0, 20.0, 30.0, 40.0, 60.0, 80.0, 120.0)
HOR = ((3.0, 0.3), (10.0, 0.5), (30.0, 0.2))                        # declared 95 % accuracy and its share


# --------------------------------------------------------------------------------------------- synthetic feeds
class Feed:
    """One declared identity: true path in, delayed and noisy reports out."""

    def __init__(self, rng, uid, path, acc=None, network=False, mac=""):
        self.uid, self.path, self.network, self.mac = uid, path, network, mac or rng.bytes(6).hex()
        self.acc = 50.0 if network else acc or float(rng.choice([a for a, _ in HOR], p=[p for _, p in HOR]))
        self.acc_v = 45.0 if network else 25.0 if self.acc == 30 else 10.0
        self.acc_s = 3.0 if self.acc >= 30 else 1.0
        self.bias = rng.standard_normal(3) * self.acc / I.R95_2D
        self.bias[2] = rng.standard_normal() * self.acc_v / I.R95_1D
        self.loss = rng.uniform(0.05, 0.3)
        self.rng, self.next = rng, rng.uniform(0, 1.0)

    def due(self, t: float) -> list:
        """Messages received up to ``t``: ``(reception time, bytes or IdentityReport, transmitter)``."""
        out = []
        while self.next + 1.0 <= t:
            ts, self.next = self.next, self.next + (2.0 if self.network else 1.0) * self.rng.uniform(0.95, 1.05)
            self.bias = self.bias * np.exp(-1 / 60) + self.rng.standard_normal(3) * np.sqrt(1 - np.exp(-2 / 60)) * np.array(
                [self.acc / I.R95_2D] * 2 + [self.acc_v / I.R95_1D])
            if self.rng.random() < self.loss:
                continue
            p, v = self.path(ts)
            p = p + self.bias + self.rng.standard_normal(3) * 0.3
            v = v + self.rng.standard_normal(3) * self.acc_s / I.R95_1D
            lat, lon, alt = FRAME.to_geodetic(p)
            rx = ts + self.rng.uniform(0.1, 1.0)
            if self.network:
                out.append((rx, I.IdentityReport(self.uid, ts, lat, lon, alt, None, self.acc, self.acc_v, source="network", received=rx), ""))
            else:
                out.append((rx, I.encode_pack(self.uid, lat, lon, alt, v, EPOCH + ts, self.acc, self.acc_v, self.acc_s), self.mac))
        return out


def deliver(checker, receiver, msgs):
    for rx, m, mac in sorted(msgs, key=lambda x: x[0]):
        r = m if isinstance(m, I.IdentityReport) else receiver.feed(mac, m, EPOCH + rx)
        if r is not None:
            checker.report(r)


def flight(rng, radius=600.0, bird=False):
    """A path: position and velocity at any time; straight or gently turning, one in six hovers."""
    p0 = np.r_[rng.uniform(-1, 1, 2) * radius / np.sqrt(2), rng.uniform(25, 120)]
    v, h, w = (0.0 if rng.random() < 1 / 6 else rng.uniform(3, 15)), rng.uniform(0, 2 * np.pi), rng.uniform(-0.15, 0.15)
    vz = rng.uniform(-0.5, 0.5)
    if bird:
        v, w = rng.uniform(6, 14), rng.uniform(-0.4, 0.4)
    w = w if abs(w) > 1e-3 else 1e-3

    def at(t):
        a = h + w * t
        return (p0 + np.array([v / w * (np.sin(a) - np.sin(h)), -v / w * (np.cos(a) - np.cos(h)), vz * t]),
                np.array([v * np.cos(a), v * np.sin(a), vz]))
    return at


# --------------------------------------------------------------------------------------------- track-level scenes
def nearest(tracks, latest, gate=30.0) -> dict:
    """Baseline: every track takes the id whose newest declared position is closest, within a fixed distance."""
    out = {}
    for k, p in tracks.items():
        d = {u: np.linalg.norm(q[:2] - p[:2]) for u, q in latest.items()}
        u = min(d, key=d.get, default=None)
        out[k] = u if u is not None and d[u] <= gate else None
    return out


def scene(seed: int, duration=20.0, cfg=None, offset=None, acc=None, n=None) -> dict:
    rng = np.random.default_rng(seed)
    n = n or int(rng.integers(8, 26))
    paths = [flight(rng) for _ in range(n)]
    formation = rng.random() < 0.3                         # drone 1 flies close to drone 0, the one that lies
    if formation:
        gap = np.r_[rng.uniform(8, 20) * np.array([1, 0]), 0.0]
        paths[1] = (lambda f, g: lambda t: (f(t)[0] + g, f(t)[1]))(paths[0], gap)
    declared = [i for i in range(1, n) if rng.random() < 0.7]
    liar = 0 if offset is None or offset > 0 else None
    feeds = [Feed(rng, f"SN{i:04d}", paths[i], acc) for i in declared]
    feeds += [Feed(rng, f"SN{i:04d}", paths[i], network=True) for i in declared if rng.random() < 0.5]
    a = rng.uniform(0, 2 * np.pi)
    shift = np.r_[(offset if offset is not None else rng.uniform(50, 300)) * np.array([np.cos(a), np.sin(a)]), 0.0]
    if paths[0](0)[0][:2] @ shift[:2] > 0:                 # towards the middle, so that the claim stays in coverage
        shift = -shift
    feeds.append(Feed(rng, "LIAR", lambda t: (paths[0](t)[0] + shift, paths[0](t)[1]), acc))
    ghost = flight(rng, 400.0)
    feeds.append(Feed(rng, "GHOST", ghost))
    copied = declared[0] if declared else None
    copy = flight(rng, 400.0)
    if copied:
        feeds.append(Feed(rng, f"SN{copied:04d}", copy, mac="copycat"))
    old = Feed(rng, "REPLAY", flight(rng, 400.0)).path(0.0)
    # tracks: error of the fused chain (about 0.5 m), correlated over a second; breaks; false tracks; two birds
    birds = [flight(rng, 400.0, bird=True) for _ in range(2)]
    objs = [{"path": p, "truth": i, "cls": "multirotor"} for i, p in enumerate(paths)] + [
        {"path": p, "truth": "bird", "cls": "bird" if rng.random() < 0.95 else "multirotor"} for p in birds]
    for o in objs:
        o.update(id=int(rng.integers(1 << 30)), born=rng.uniform(0.2, 1.0), sigma=rng.uniform(0.3, 1.0), e=np.zeros(3),
                 seen=rng.random() > 0.02)
    false = [{"path": flight(rng), "truth": "false", "cls": "unknown", "id": -k - 1, "born": (b := rng.uniform(0, duration)), "end": b + rng.uniform(0.3, 2.5),
              "sigma": 1.0, "e": np.zeros(3), "seen": True} for k in range(rng.poisson(1.0))]
    chk = I.IdentityChecker(FRAME, I.in_circle((0, 0), 900.0), cfg)
    rcv, queue, latest, res, alarms = I.RemoteIdReceiver(EPOCH), [], {}, {}, {}
    first = {}
    for f in range(int(duration / DT)):
        t = f * DT
        for fd in feeds:
            queue += fd.due(t)
        if f % 10 == 5:                                    # the replayed message: right format, 40 s old
            la, lo, al = FRAME.to_geodetic(old[0])
            queue.append((t, I.encode_pack("REPLAY", la, lo, al, old[1], EPOCH + t - 40.0), "replayer"))
        now = [q for q in queue if q[0] <= t]
        queue = [q for q in queue if q[0] > t]
        deliver(chk, rcv, now)
        for k, rows in chk.claims.items():
            if k[0] == "remote_id":
                latest[k[1:]] = rows[-1][1]
        rec, truth, pos = [], {}, {}
        for o in objs + false:
            if t < o["born"] or t > o.get("end", 1e9) or not o["seen"]:
                continue
            if rng.random() < 0.002 * DT / 0.1:            # a break: the drone gets a new track
                o["id"], o["born"] = int(rng.integers(1 << 30)), t + 0.5
                continue
            o["e"] = 0.9 * o["e"] + np.sqrt(1 - 0.81) * o["sigma"] * rng.standard_normal(3)
            p, v = o["path"](t)
            pos[o["id"]], truth[o["id"]] = p + o["e"], o
            rec.append({"object_id": o["id"], "position_m": p + o["e"], "velocity_mps": v + rng.standard_normal(3) * 0.4,
                        "position_sigma_m": o["sigma"], "class": o["cls"]})
            first.setdefault(o["id"], t)
        ver = chk.update(rec, t)
        for a_ in chk.alerts():
            alarms.setdefault((a_["kind"], a_["uas_id"], a_["source"]), []).append((t, a_))
        for k, x in ver.items():
            r = res.setdefault(k, {"truth": truth[k]["truth"], "decided": None})
            r.update(cls=truth[k]["cls"], age=t - first[k], flag=x["flag"], uid=x.get("uas_id"))
            if x["flag"] != "pending" and r["decided"] is None:
                r["decided"] = t - first[k]
        for g in BASE_GATES:
            for k, u in nearest(pos, {k[0]: p for k, p in latest.items()}, g).items():
                res[k].setdefault("base", {})[g] = u

    def want(tr):
        if tr == "bird":
            return "not_applicable", None
        if tr in declared:
            return "cooperative", f"SN{tr:04d}"
        return "non_cooperative", None
    rows = [r for r in res.values() if r["truth"] != "false" and r["age"] >= 6.0]
    out = {"tracks": len(rows), "right": 0, "wrong": 0, "pending": 0, "wrong_id": 0, "base_right": dict.fromkeys(BASE_GATES, 0), "drones": n}
    for r in rows:
        flag, uid = want(r["truth"])
        ok = (r["flag"], r["uid"]) == (flag, uid)
        out["right"] += ok
        out["pending"] += r["flag"] == "pending"
        out["wrong"] += not ok and r["flag"] != "pending"
        out["wrong_id"] += r["uid"] is not None and r["uid"] != uid
        for g, u in r["base"].items():                     # the same class rule and no pending: only the matching differs
            out["base_right"][g] += r["cls"] in I.NO_ID_CLASSES if r["truth"] == "bird" else u == uid
    out["detail"] = ([(r["truth"], r["flag"], r["uid"], round(r["age"], 1)) for r in rows if (r["flag"], r["uid"]) != want(r["truth"])],
                     [(k, len(v), round(v[0][0], 1), round(v[-1][0], 1)) for k, v in alarms.items()])
    out["decision_s"] = [r["decided"] for r in rows if r["decided"] is not None and r["truth"] != "bird"]
    kinds = {k: v for k, v in alarms.items()}

    def raised(kind, uid):
        return any(k[0] == kind and k[1] == uid for k in kinds)
    out["liar_flagged"] = raised("position_unsupported", "LIAR")
    liar_ids = {k for k, r in res.items() if r["truth"] == liar}
    out["liar_track_noncoop"] = any(res[k]["flag"] == "non_cooperative" for k in liar_ids)
    hints = [a_["likely_track"] for (kd, u, _), v in kinds.items() if u == "LIAR" for _, a_ in v if "likely_track" in a_]
    out["liar_hint"] = None if not hints else hints[-1] in liar_ids
    out["ghost_flagged"], out["replay_flagged"] = raised("position_unsupported", "GHOST"), raised("replayed_message", "REPLAY")
    out["copy_flagged"] = raised("duplicate_id", f"SN{copied:04d}") if copied else None
    seen_truth = {r["truth"] for r in res.values()}
    honest = [i for i in declared if i != copied and i in seen_truth]
    unseen = [i for i in declared if i != copied and i not in seen_truth]     # the radar never had a track
    out["honest_ids"], out["honest_unseen"], out["formation"] = len(honest), len(unseen), formation
    out["false_alarms"], out["unseen_alarms"] = (sum(any(k[1] == f"SN{i:04d}" for k in kinds) for i in g) for g in (honest, unseen))
    return out


def many(seeds, *args) -> list:
    with ProcessPoolExecutor() as ex:
        return list(ex.map(scene, seeds, *([x] * len(seeds) for x in args)))


def total(rs: list) -> dict:
    def s(k):
        return sum(r[k] for r in rs)

    def share(k):
        v = [r[k] for r in rs if r[k] is not None]
        return round(float(np.mean(v)), 4) if v else None

    def share_of(k, formation):
        v = [r[k] for r in rs if r["formation"] == formation]
        return round(float(np.mean(v)), 4) if v else None
    n = s("tracks")
    dec = np.concatenate([r["decision_s"] for r in rs])
    return {"scenes": len(rs), "tracks": n, "right": round(s("right") / n, 4), "wrong": round(s("wrong") / n, 4),
            "pending": round(s("pending") / n, 4), "wrong_id": round(s("wrong_id") / n, 4), "nearest_neighbour_right": {f"{g:.0f} m": round(sum(r["base_right"][g] for r in rs) / n, 4) for g in BASE_GATES},
            "decision_s_median": round(float(np.median(dec)), 2), "decision_s_p90": round(float(np.percentile(dec, 90)), 2),
            **{k: share(k) for k in ("liar_flagged", "liar_track_noncoop", "liar_hint", "ghost_flagged", "replay_flagged", "copy_flagged")},
            "liar_track_noncoop_formation": share_of("liar_track_noncoop", True), "liar_track_noncoop_alone": share_of("liar_track_noncoop", False),
            "honest_ids_without_a_track": s("honest_unseen"), "of_these_with_an_alarm": s("unseen_alarms"),
            "honest_ids": s("honest_ids"), "honest_ids_with_false_alarm": round(s("false_alarms") / max(s("honest_ids"), 1), 4)}


# --------------------------------------------------------------------------------------------- decoder
def check_decoder(lib: str, n=20000, seed=7) -> dict:
    """Random messages: the reference encodes and we decode; we encode and the reference decodes."""
    import ctypes as ct

    class Loc(ct.Structure):
        _fields_ = [("Status", ct.c_int), ("Direction", ct.c_float), ("SpeedHorizontal", ct.c_float), ("SpeedVertical", ct.c_float),
                    ("Latitude", ct.c_double), ("Longitude", ct.c_double), ("AltitudeBaro", ct.c_float), ("AltitudeGeo", ct.c_float),
                    ("HeightType", ct.c_int), ("Height", ct.c_float), ("HorizAccuracy", ct.c_int), ("VertAccuracy", ct.c_int),
                    ("BaroAccuracy", ct.c_int), ("SpeedAccuracy", ct.c_int), ("TSAccuracy", ct.c_int), ("TimeStamp", ct.c_float)]

    class Bas(ct.Structure):
        _fields_ = [("UAType", ct.c_int), ("IDType", ct.c_int), ("UASID", ct.c_char * 21)]
    L, rng = ct.CDLL(str(Path(lib).resolve())), np.random.default_rng(seed)
    bad, err, refused = 0, {"lat_deg": 0.0, "speed_mps": 0.0, "course_deg": 0.0, "alt_m": 0.0, "time_s": 0.0}, 0
    chars = np.frombuffer(b"ABCDEFGHJKLMNPQRSTUVWXYZ0123456789", np.uint8)
    for k in range(n):
        uid = bytes(rng.choice(chars, int(rng.integers(1, 21))))
        la, lo, al = rng.uniform(-90, 90), rng.uniform(-180, 180), rng.uniform(-900, 9000)
        sp, co, vz, ts = rng.uniform(0, 250), rng.uniform(0, 359.4), rng.uniform(-61, 61), rng.uniform(0, 3599.9)
        ah, av, as_, at = int(rng.integers(5, 13)), int(rng.integers(1, 7)), int(rng.integers(1, 5)), int(rng.integers(1, 16))
        buf, bufb = ct.create_string_buffer(25), ct.create_string_buffer(25)
        loc = Loc(2, co, sp, vz, la, lo, -1000, al, 0, -1000, ah, av, 0, as_, at, ts)
        if L.encodeLocationMessage(buf, ct.byref(loc)) or L.encodeBasicIDMessage(bufb, ct.byref(Bas(2, 1, uid))):
            refused += 1
            continue
        d = I.decode_message(bytes([0xF2, 25, 2]) + bufb.raw + buf.raw)
        bad += d["uas_id"].encode() != uid or (d["acc_h_m"], d["acc_v_m"], d["acc_speed_mps"]) != (I.HOR_ACC[ah], I.VER_ACC[av], I.SPEED_ACC[as_])
        ref = Loc()
        L.decodeLocationMessage(ct.byref(ref), buf)
        v = d["velocity_mps"]
        turn = (np.degrees(np.arctan2(v[0], v[1])) - ref.Direction + 180) % 360 - 180 if ref.SpeedHorizontal else 0
        for key, e in (("lat_deg", max(abs(d["lat_deg"] - ref.Latitude), abs(d["lon_deg"] - ref.Longitude))),
                       ("speed_mps", max(abs(np.hypot(*v[:2]) - ref.SpeedHorizontal), abs(v[2] - ref.SpeedVertical))),
                       ("course_deg", abs(turn)), ("alt_m", abs(d["alt_m"] - ref.AltitudeGeo)), ("time_s", abs(d["hour_s"] - ref.TimeStamp))):
            err[key] = max(err[key], float(e))
        # the other way
        ours = I.encode_pack(uid.decode(), la, lo, al, (sp * np.sin(np.radians(co)), sp * np.cos(np.radians(co)), vz), 7200 + ts, I.HOR_ACC[ah], I.VER_ACC[av], I.SPEED_ACC[as_])
        r2, b2 = Loc(), Bas()
        fail = L.decodeBasicIDMessage(ct.byref(b2), ours[3:28]) or L.decodeLocationMessage(ct.byref(r2), ours[28:53])
        bad += bool(fail or b2.UASID != uid or abs(r2.Latitude - la) > 1e-7 or abs(r2.Longitude - lo) > 1e-7 or abs(r2.AltitudeGeo - al) > 0.26
                    or abs(r2.SpeedHorizontal - sp) > 0.38 or abs((r2.Direction - co + 180) % 360 - 180) > 0.51 or abs(r2.SpeedVertical - vz) > 0.26
                    or r2.HorizAccuracy != ah or r2.VertAccuracy != av or r2.SpeedAccuracy != as_ or abs((r2.TimeStamp - ts + 1800) % 3600 - 1800) > 0.051)
    return {"messages": n, "refused_by_reference": refused, "disagreements": int(bad), "largest_difference": err}


# --------------------------------------------------------------------------------------------- the real chain
DEMO_IDS = {1: "SN-1", 3: "SN-3", 4: "SN-4", 6: "SN-6"}


def demo_feeds(rng, targets) -> list:
    """Declared identities for the eight-target scene: targets 1, 3, 4, 6 tell the truth; 2 is silent; 5 claims to be 80 m
    further west; 7 is a bird, 8 a car; and one declared drone does not exist."""
    by = {tg.tid: tg for tg in targets}

    def path(tg, shift=(0, 0, 0)):
        return lambda t: (tg.position(t)[0] + np.array(shift, float), tg.velocity(t)[0])
    return [Feed(rng, u, path(by[i])) for i, u in DEMO_IDS.items()] + [
        Feed(rng, "SN-3", path(by[3]), network=True), Feed(rng, "LIAR", path(by[5], (-80, 0, 0)), acc=10.0),
        Feed(rng, "GHOST", lambda t: (np.array([330.0, 260.0 - 4 * t, 70.0]), np.array([0, -4.0, 0])), acc=10.0)]


def chain(seed: int, duration: float) -> dict:
    """Tracks of the radar chain (three sites, eight targets) with a synthetic feed on top."""
    import contextlib
    import io
    from dataclasses import asdict

    from droneisac.classify import train_and_evaluate
    from droneisac.config import NRConfig
    from droneisac.scenario import demo_clutter, demo_targets
    from droneisac.senf import SenFC, SenFP, SensingEntity, SensingServiceRequest, make_site
    with contextlib.redirect_stdout(io.StringIO()):
        clf = train_and_evaluate(60)[0]
    cfg, rng, targets, clutter = NRConfig(), np.random.default_rng(seed), demo_targets(), demo_clutter()
    sites = [make_site("A", (0, 0, 25), 30), make_site("B", (600, 0, 25), 150, clock_offset_ns=35.0, cfo_hz=6.0),
             make_site("C", (300, 520, 25), 270, clock_offset_ns=-20.0, cfo_hz=-4.0)]
    ctl = SenFC(sites, trusted_afs=["x"], cfg=cfg)
    req = asdict(SensingServiceRequest("R", "x", (300.0, 200.0), 250.0, accuracy_m=10.0))
    ok, conf = ctl.handle_request(req, via_nef=False)
    ents = {s.name: SensingEntity(s, cfg, (targets, clutter), None, None) for s in sites}
    for e in ents.values():
        e.configure(conf, ctl.ru_by_name(), ctl.sites)
    illum = ctl.sessions[conf.session_id]["illum"]
    ipos = ctl.sites[illum].access_ru.pos
    sen = SenFP({lk.name: lk for e in ents.values() for lk in e.links}, 0.1, clf)

    truth, by, feeds = DEMO_IDS, {tg.tid: tg for tg in targets}, demo_feeds(rng, targets)
    chk, rcv, queue = I.IdentityChecker(FRAME, I.in_circle((300, 200), 300.0)), I.RemoteIdReceiver(EPOCH), []
    log = []
    for f in range(int(round(duration / 0.1))):
        t0 = f * 0.1
        tc = t0 + cfg.n_slow * cfg.pri / 2
        cue = [list((tr.pos - ipos) / np.linalg.norm(tr.pos - ipos)) for tr in sen.tracker.tracks if tr.confirmed]
        reps = [r for e in ents.values() for r in e.run_cpi(t0, rng, ctl.beam_plan(conf.session_id, f, cue))[0]]
        tracks = sen.ingest([asdict(r) for r in reps], tc)
        if f % 5 == 0:
            for tr in tracks:
                d = tr.pos - ipos
                r = ents[illum].dwell({"session_id": conf.session_id, "entity": illum, "track_id": tr.tid, "path_m": float(2 * np.linalg.norm(d)),
                                       "u": list(d / np.linalg.norm(d)), "t": tc}, tc, rng)
                if r is not None:
                    sen.classify(tr, asdict(r))
        for fd in feeds:
            queue += fd.due(tc)
        deliver(chk, rcv, [q for q in queue if q[0] <= tc])
        queue = [q for q in queue if q[0] > tc]
        objs = sen.result(conf.session_id, tc, tracks, req).objects
        ver = chk.update(objs, tc)
        near = {}
        for o in objs:
            d = {i: float(np.linalg.norm(tg.position(tc)[0] - o["position_m"])) for i, tg in by.items()}
            i = min(d, key=d.get)
            near[o["object_id"]] = i if d[i] < 30 else None
        log.append({"t": tc, "tracks": [{"id": o["object_id"], "target": near[o["object_id"]], "pos": o["position_m"], "class": o["class"],
                                         **ver[o["object_id"]]} for o in objs],
                    "claims": {f"{k[0]}:{k[1]}": np.round(v[-1][1], 1).tolist() for k, v in chk.claims.items()}, "alerts": chk.alerts()})
    last = log[-1]
    want = {**{i: ("cooperative", u) for i, u in truth.items()}, 2: ("non_cooperative", None), 5: ("non_cooperative", None),
            7: ("not_applicable", None), 8: ("not_applicable", None)}
    rows = {by[r["target"]].spec.name: {"flag": r["flag"], "uas_id": r.get("uas_id"), "class": r["class"],
                                        "right": (r["flag"], r.get("uas_id")) == want[r["target"]]} for r in last["tracks"] if r["target"]}
    al = {(a["kind"], a["uas_id"]) for x in log for a in x["alerts"]}
    hint = [a for x in log for a in x["alerts"] if a["uas_id"] == "LIAR" and "likely_track" in a]
    ids5 = {r["id"] for x in log for r in x["tracks"] if r["target"] == 5}
    return {"seed": seed, "duration_s": duration, "tracks_at_end": rows, "right": sum(r["right"] for r in rows.values()), "of": len(rows),
            "alerts": sorted(map(list, al)), "liar_hint_right": bool(hint) and hint[-1]["likely_track"] in ids5, "log": log}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", nargs="+", default=["scenes", "offset", "chain"], choices=["decoder", "scenes", "offset", "chain"])
    ap.add_argument("--scenes", type=int, default=300)
    ap.add_argument("--first-seed", type=int, default=5000)
    ap.add_argument("--chain-seeds", type=int, nargs="+", default=[11, 12])
    ap.add_argument("--odid", help="shared library built from opendroneid-core-c, for the decoder part")
    ap.add_argument("--out", default=str(ROOT / "results" / "identity"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "identity_study.json"
    r = json.loads(f.read_text()) if f.exists() else {}
    if a.odid:
        r["decoder"] = check_decoder(a.odid)
    if "scenes" in a.parts:
        r["scenes"] = {"first_seed": a.first_seed, **total(many(range(a.first_seed, a.first_seed + a.scenes)))}
    if "offset" in a.parts:
        r["offset"] = [{"acc_m": acc, "offset_m": off, "flagged": float(np.mean([x["liar_flagged"] for x in many(range(a.first_seed, a.first_seed + 60), 12.0, None, off, acc, 8)]))}
                       for acc in (3.0, 10.0, 30.0) for off in (5, 10, 15, 20, 30, 40, 60, 80, 120)]
    if "chain" in a.parts:
        runs = [chain(s, 8.0) for s in a.chain_seeds]
        (out / "chain_log.json").write_text(json.dumps(runs[0].copy(), default=float) + "\n")
        r["chain"] = [{k: v for k, v in x.items() if k != "log"} for x in runs]
    f.write_text(json.dumps(r, indent=1, default=float) + "\n")
    print(json.dumps(r, indent=1, default=float))
    return r


if __name__ == "__main__":
    main()
