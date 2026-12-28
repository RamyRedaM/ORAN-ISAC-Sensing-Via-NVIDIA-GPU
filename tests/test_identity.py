"""Identity check of radar tracks (roadmap item 7.2, v0.16.1)."""
import numpy as np
import pytest

from droneisac import identity as I
from droneisac.sapient import GeoFrame

FRAME = GeoFrame(25.0, 55.0, 5.0)
EPOCH = 1.8e9 - 5.0                                         # the scenes cross a full hour


def path(p0=(0, 0, 50), v=(8.0, 0, 0)):
    return lambda t: (np.array(p0, float) + np.array(v, float) * t, np.array(v, float))


def run(tracks, feeds, duration=10.0, cfg=None, start=None):
    """``tracks``: {key: (path, class)}; ``feeds``: [(uid, path, transmitter, accuracy, delay)]. Returns the checker and the last verdicts."""
    chk, rcv = I.IdentityChecker(FRAME, I.in_circle((0, 0), 800.0), cfg), I.RemoteIdReceiver(EPOCH)
    ver = {}
    for f in range(int(duration * 10)):
        t = 0.1 * f
        for uid, p, mac, acc, delay in feeds:
            if f % 10 == 4:
                pos, vel = p(t - delay)
                r = rcv.feed(mac, I.encode_pack(uid, *FRAME.to_geodetic(pos), vel, EPOCH + t - delay, acc), EPOCH + t)
                chk.report(r)
        rec = [{"object_id": k, "position_m": p(t)[0], "velocity_mps": p(t)[1], "class": c} for k, (p, c) in tracks.items()
               if t >= (start or {}).get(k, 0)]
        ver = chk.update(rec, t)
    return chk, ver


def test_message_values_survive_and_the_layout_is_the_published_one():
    raw = I.encode_pack("1581F5FKD229D0", 25.1234567, 55.7654321, 87.5, (-3.0, 4.0, -1.5), 3600 * 5 + 12.3, 3.0, 10.0, 1.0)
    assert len(raw) == 53 and raw[:3] == b"\xf2\x19\x02" and raw[3] >> 4 == 0 and raw[28] >> 4 == 1
    d = I.decode_message(raw)
    assert d["uas_id"] == "1581F5FKD229D0" and d["hour_s"] == pytest.approx(12.3)
    assert (d["lat_deg"], d["lon_deg"]) == pytest.approx((25.1234567, 55.7654321), abs=1e-7) and d["alt_m"] == 87.5
    assert np.allclose(d["velocity_mps"], (-3, 4, -1.5), atol=0.05) and (d["acc_h_m"], d["acc_v_m"]) == (3.0, 10.0)


def test_faulty_messages_are_counted_and_never_raise():
    rcv, rng = I.RemoteIdReceiver(), np.random.default_rng(0)
    for n in (0, 1, 2, 24, 25, 26, 53, 200):
        for _ in range(200):
            rcv.feed("x", rng.bytes(n), 1e9)
    assert rcv.n_bad > 0
    assert rcv.feed("y", b"\xf2\x19\x09" + bytes(20), 1e9) is None


def test_the_operator_message_is_not_decoded():
    system = bytes([0x42]) + bytes(range(1, 25))
    operator = bytes([0x52, 0]) + b"OPERATOR-NAME".ljust(23, b"\0")
    assert I.decode_message(system) == {} == I.decode_message(operator)


def test_flags():
    a, b, c = path(), path((0, 200, 60)), path((0, -200, 40), (10, 2, 0))
    _, v = run({1: (a, "multirotor"), 2: (b, "multirotor"), 3: (c, "bird")}, [("A", a, "m1", 3.0, 0.3)])
    assert v[1]["flag"] == "cooperative" and v[1]["uas_id"] == "A" and v[1]["assurance"] == "self-declared" and v[1]["separation_m"] < 2
    assert v[2] == {"flag": "non_cooperative"} and v[3] == {"flag": "not_applicable"}


def test_without_a_feed_nothing_is_called_non_cooperative():
    _, v = run({1: (path(), "multirotor")}, [])
    assert v[1] == {"flag": "pending"}


def test_shifted_position_is_an_alert_with_a_hint_and_the_drone_is_not_cooperative():
    a = path()
    chk, v = run({1: (a, "multirotor")}, [("A", lambda t: (a(t)[0] + [0, 100, 0], a(t)[1]), "m1", 10.0, 0.3)])
    al = chk.alerts()
    assert v[1] == {"flag": "non_cooperative"} and [x["kind"] for x in al] == ["position_unsupported"]
    assert al[0]["likely_track"] == 1 and al[0]["offset_m"] == pytest.approx(100, abs=3)


def test_an_alert_needs_time_and_a_claim_outside_coverage_is_none():
    a, far = path(), path((2000, 0, 50))
    cfg = I.IdentityConfig(hold_s=60.0)
    ghost = ("G", path((0, 300, 50)), "m2", 3.0, 0.3)
    assert run({1: (a, "multirotor")}, [ghost])[0].alerts() and not run({1: (a, "multirotor")}, [ghost], cfg=cfg)[0].alerts()
    assert not run({1: (a, "multirotor")}, [("F", far, "m2", 3.0, 0.3)])[0].alerts()


def test_copied_replayed_and_second_identity():
    a = path()
    kinds = lambda feeds: {x["kind"] for x in run({1: (a, "multirotor")}, feeds)[0].alerts()}  # noqa: E731
    ok = ("A", a, "m1", 3.0, 0.3)
    assert kinds([ok]) == set()
    assert "duplicate_id" in kinds([ok, ("A", path((0, 400, 50)), "m2", 3.0, 0.3)])
    assert kinds([ok, ("B", a, "m2", 3.0, 40.0)]) == {"replayed_message"}
    assert kinds([ok, ("B", a, "m2", 3.0, 0.3)]) <= {"second_id_on_track"}


def test_two_drones_that_cannot_be_told_apart_stay_open():
    a, b = path(), path((0, 6, 50))
    _, v = run({1: (a, "multirotor"), 2: (b, "multirotor")}, [("A", lambda t: (a(t)[0] + [0, 3, 0], a(t)[1]), "m1", 10.0, 0.3)])
    assert v[1]["flag"] == v[2]["flag"] == "pending"


def test_a_new_track_of_the_same_drone_gets_the_id_back():
    a = path()
    chk, rcv, v = I.IdentityChecker(FRAME, I.in_circle((0, 0), 800.0)), I.RemoteIdReceiver(EPOCH), {}
    for f in range(140):
        t = 0.1 * f
        if f % 10 == 4:
            chk.report(rcv.feed("m", I.encode_pack("A", *FRAME.to_geodetic(a(t)[0]), a(t)[1], EPOCH + t, 3.0), EPOCH + t))
        rec = [] if 60 <= f < 66 else [{"object_id": 1 if f < 60 else 2, "position_m": a(t)[0], "velocity_mps": a(t)[1]}]
        v = chk.update(rec, t)
        assert not chk.alerts()
    assert v[2]["uas_id"] == "A"


def test_network_identity_is_marked_as_authenticated():
    a, chk, v = path(), I.IdentityChecker(FRAME, I.in_circle((0, 0), 800.0)), {}
    for f in range(100):
        t = 0.1 * f
        if f % 20 == 4:
            chk.report(I.IdentityReport("CAA-1", t, *FRAME.to_geodetic(a(t)[0]), acc_h_m=50.0, source="network"))
        v = chk.update([{"object_id": 1, "position_m": a(t)[0], "velocity_mps": a(t)[1]}], t)
    assert v[1]["uas_id"] == "CAA-1" and v[1]["assurance"] == "authenticated by the network"


def test_sapient_carries_identity_and_alerts_but_nothing_from_an_exclusion_zone():
    pytest.importorskip("google.protobuf")
    from droneisac import sapient as S
    from droneisac.sensing_security import ExclusionZone
    a = path()
    chk, v = run({1: (a, "multirotor")}, [("A", a, "m1", 3.0, 0.3), ("G", path((0, 300, 50)), "m2", 3.0, 0.3)])
    tr = I.annotate([{"id": 1, "position_m": [1, 2, 3], "velocity_mps": [1, 1, 1]}], v)
    n = S.SapientNode("t", FRAME)
    d, al = n.detections(tr, 1.0)[0], n.alerts(chk.alerts(), 1.0)
    assert d.detection_report.id == "A" and [i.value for i in d.detection_report.object_info][:2] == ["cooperative", "self-declared"]
    assert len(al) == 1 and S.check(d) == S.check(al[0]) == S.check(n.registration()) == []
    assert n.alerts(chk.alerts(), 1.1) == []
    end = n.alerts([], 1.2)
    assert [m.alert.status for m in al + end] == [1, 5] and al[0].alert.alert_id == end[0].alert.alert_id
    hidden = S.SapientNode("t", FRAME, exclusion=(ExclusionZone((0.0, 300.0), 150.0),))
    assert hidden.alerts(chk.alerts(), 1.0) == []
