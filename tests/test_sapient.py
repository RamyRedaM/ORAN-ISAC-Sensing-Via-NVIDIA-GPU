"""SAPIENT track output (roadmap item 7.1, v0.16.0)."""
import itertools
import socket
import threading

import numpy as np
import pytest

pytest.importorskip("google.protobuf")

from droneisac import sapient as S  # noqa: E402
from droneisac.sensing_security import ExclusionZone  # noqa: E402

FRAME = S.GeoFrame(25.0, 55.0, 5.0)


def track(i=1, pos=(100.0, 50.0, 30.0), vel=(3.0, -2.0, 0.5), **kw):
    return {"id": i, "status": "confirmed", "score": 5.0, "position_m": list(pos), "velocity_mps": list(vel),
            "position_std_m": 0.4, "class": "multirotor", "class_confidence": 0.8, **kw}


def test_every_message_type_passes_the_rules_and_survives_the_wire():
    n = S.SapientNode("t", FRAME)
    msgs = [n.registration(), n.status(), n.status(), n.status("GOODBYE")] + n.from_dapp({"time_s": 1.0, "tracks": [track()]})
    assert [S.check(m) for m in msgs] == [[]] * 5
    raw = b"".join(map(S.pack, msgs))
    got, rest = [], b""
    for k in range(0, len(raw), 7):                        # arrives in small pieces
        new, rest = S.unpack(rest + raw[k:k + 7])
        got += new
    assert rest == b"" and got == msgs
    assert [m.status_report.info for m in msgs[1:4]] == [1, 2, 1]
    with pytest.raises(ValueError):
        S.unpack(b"\xff\xff\xff\xff1234")


def test_check_finds_each_kind_of_fault():
    n = S.SapientNode("t", FRAME)
    good = n.detections([track()], 0.0)[0]

    def broken(change):
        m = type(good)()
        m.CopyFrom(good)
        change(m)
        return " ".join(S.check(m))
    assert "ULID" in broken(lambda m: setattr(m.detection_report, "object_id", "x"))
    assert "UUID" in broken(lambda m: setattr(m, "node_id", "6F9619FF-8B86-D011-B42D-00CF4FC964FF"))
    assert "location.x: mandatory" in broken(lambda m: m.detection_report.location.ClearField("x"))
    assert "location_oneof" in broken(lambda m: m.detection_report.ClearField("location"))
    assert "unspecified" in broken(lambda m: setattr(m.detection_report.location, "datum", 0))
    assert "longitude" in broken(lambda m: setattr(m.detection_report.location, "y", 123.0))
    assert "exactly 0" in broken(lambda m: setattr(m.detection_report.enu_velocity, "east_rate", 0.0))
    assert "confidence" in broken(lambda m: setattr(m.detection_report.classification[0], "confidence", 1.2))


def test_values_arrive_as_sent():
    n = S.SapientNode("t", FRAME, epoch=1.8e9)
    m = n.detections([track()], 2.5)[0]
    r = m.detection_report
    assert np.allclose(FRAME.to_local(r.location.y, r.location.x, r.location.z), (100, 50, 30), atol=0.02)
    assert abs(m.timestamp.ToNanoseconds() / 1e9 - 1.8e9 - 2.5) < 1e-6
    assert r.classification[0].type == "Air Vehicle" and r.classification[0].sub_class[0].type == "UAV Rotary Wing"
    assert abs(r.location.y_error * 110773 - 0.4) < 0.01    # metres per degree of latitude at 25 degrees north
    hover = n.detections([track(vel=(0.0, 0.0, 0.0))], 3.0)[0]
    assert S.check(hover) == [] and hover.detection_report.enu_velocity.east_rate < 1e-5
    assert not n.detections([track(**{"class": "unknown"})], 4.0)[0].detection_report.classification
    with pytest.raises(ValueError):
        n.detections([track(**{"class": "submarine"})], 5.0)


def test_height_prior_is_not_sent_as_a_height():
    r = S.SapientNode("t", FRAME, height_measured=False).detections([track()], 0.0)[0].detection_report
    assert not r.location.HasField("z") and not r.enu_velocity.HasField("up_rate")


def test_object_ids_last_and_ended_tracks_are_lost_once():
    n = S.SapientNode("t", FRAME)
    a, b = n.detections([track(1), track(2)], 0.0)
    a2, lost = n.detections([track(1)], 0.1)
    assert a2.detection_report.object_id == a.detection_report.object_id != b.detection_report.object_id
    assert lost.detection_report.state == "lost" and lost.detection_report.object_id == b.detection_report.object_id
    assert S.check(lost) == [] and len(n.detections([track(1)], 0.2)) == 1
    again = n.detections([track(1), track(2)], 0.3)[1]
    assert again.detection_report.object_id != b.detection_report.object_id           # a new track is a new object
    assert n.detections([track(3, status="tentative")], 0.4)[0].detection_report.state == "lost"


def test_nothing_reveals_a_track_in_an_exclusion_zone():
    n = S.SapientNode("t", FRAME, exclusion=(ExclusionZone((0.0, 0.0), 40.0),))
    assert len(n.detections([track(pos=(60, 0, 20))], 0.0)) == 1
    assert n.detections([track(pos=(30, 0, 20))], 0.1) == []        # not even "lost"
    assert n.detections([track(pos=(10, 0, 20))], 0.2) == []
    assert len(n.detections([track(pos=(-60, 0, 20))], 0.3)) == 1


def test_field_map_covers_the_track_records():
    fields = {b.split(".", 1)[1] for a, b, *_ in S.FIELD_MAP if a == "dapp" and b.startswith("tracks.")}
    assert {f for f in track() if f not in fields} == set()
    for _, src, dst, why in S.FIELD_MAP:
        assert why, src


def test_geodetic_frame_is_exact():
    rng = np.random.default_rng(0)
    for f in (FRAME, S.GeoFrame(-61.2, 179.9, 900.0)):
        for p in rng.uniform(-5000, 5000, (20, 3)):
            assert np.allclose(f.to_local(*f.to_geodetic(p)), p, atol=1e-6)
    assert abs(FRAME.to_geodetic((5000.0, 0.0, 0.0))[2] - 5.0 - 5000 ** 2 / (2 * 6.377e6)) < 0.01      # Earth's curvature


def test_ids():
    assert S.node_uuid("a") == S.node_uuid("a") != S.node_uuid("b") and S._UUID4.fullmatch(S.node_uuid("a"))
    assert S.ulid(1469922850.259, lambda n: bytes(n)).startswith("01ARZ3NDEK")         # the time part of the ULID spec's example
    with pytest.raises(ValueError):
        S.SapientNode("t", FRAME, node_id="not-a-uuid")


class Server(threading.Thread):
    """A fusion node: acknowledges (or refuses) the registration, then sends the given tasks."""

    def __init__(self, accept=True, requests=()):
        super().__init__(daemon=True)
        self.s = socket.create_server(("127.0.0.1", 0))
        self.port, self.accept, self.requests, self.got = self.s.getsockname()[1], accept, requests, []
        self.start()

    def reply(self, c, content):
        m = S.message({"node_id": S.node_uuid("fusion"), **content})
        m.timestamp.GetCurrentTime()
        c.sendall(S.pack(m))

    def run(self):
        c, _ = self.s.accept()
        buf = b""
        while data := c.recv(65536):
            new, buf = S.unpack(buf + data)
            for m in new:
                self.got.append(m)
                if m.WhichOneof("content") == "registration" and len(self.got) == 1:
                    self.reply(c, {"registration_ack": {"acceptance": self.accept, "ack_response_reason": ["test"]}})
                    for r in self.requests if self.accept else ():
                        self.reply(c, {"task": {"task_id": S.ulid(1.0), "control": "CONTROL_START", "command": {"request": r}}})


def test_session_order_tasks_and_goodbye():
    srv, n = Server(requests=("Stop", "Launch", "Registration")), S.SapientNode("t", FRAME, status_interval_s=60)
    with S.SapientClient(n, "127.0.0.1", srv.port, timeout_s=5) as c:
        for _ in itertools.repeat(None, 100):
            if sum(m.WhichOneof("content") == "task_ack" for m in srv.got) == 3 and not c.reporting:
                break
            threading.Event().wait(0.05)
        c.send(n.detections([track()], 0.0))
        assert c.suppressed == 1
    srv.join(5)
    kinds = [m.WhichOneof("content") for m in srv.got]
    assert kinds[:2] == ["registration", "status_report"]
    assert [m.task_ack.task_status for m in srv.got if m.WhichOneof("content") == "task_ack"] == [1, 2, 1]
    k = kinds.index("registration", 1)
    assert srv.got[k + 1].status_report.info == 1           # status counts as new after a registration
    assert srv.got[-1].status_report.system == 5 and all(S.check(m) == [] for m in srv.got)


def test_refused_registration_raises():
    with pytest.raises(ConnectionError, match="refused"):
        S.SapientClient(S.SapientNode("t", FRAME), "127.0.0.1", Server(accept=False).port, timeout_s=5).__enter__()
