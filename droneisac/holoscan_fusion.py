"""Camera fusion on NVIDIA Holoscan (Tier 5 item 5.5, Aerial Sense level 3: late fusion).

The uplink dApp and the v0.9.0 camera fusion run as a Holoscan application of three operators:

    SlotSource ──slot──► SensingFusion ──frames──► FrameSink
                           (SrsDappCore with CameraFusion: radio tracks, then the camera labels late-fused
                            into them at every track frame, as v0.9.0 does)

The work of each operator lives in a plain class (:class:`SlotFeed`, :class:`FusionStage`, :class:`FrameCollector`)
so the same code runs two ways: :func:`run_local` drives the stages in the order Holoscan's greedy scheduler
calls them (testable on any machine), and :func:`run_holoscan` builds the Holoscan application around them.
Holoscan's Python SDK needs the NVIDIA driver (``libcuda.so.1``) even to import, so :func:`run_holoscan` runs only
on a GPU host; ``scripts/tier5_gpu_kit.py`` runs it there and checks the gate: track frames identical to the
v0.9.0 camera fusion (:func:`droneisac.dapp_core.replay_trace`) and the per-frame latency inside the budget.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import e3trace as E
from .dapp_core import SrsDappCore, ue_params_row


class SlotFeed:
    """The slots of an E3 replay trace as the agent hands them to a dApp (one per ``next``)."""

    def __init__(self, trace: str | Path, max_slots: int | None = None):
        self.tr = E.E3Trace(trace, ue_map=None)
        self.n = len(self.tr) if max_slots is None else min(max_slots, len(self.tr))
        self.i = 0

    def __len__(self):
        return self.n

    def next(self):
        rec = self.tr.record(self.i)
        self.i += 1
        s = rec.slot
        raw = np.frombuffer(rec._buf[rec.iq_offset:rec.iq_offset + rec.iq_len], np.int16)
        rows = np.array([ue_params_row(u, s["cell_id"], s["srs_cell_start_sym"]) for u in rec.ues], np.int32)
        toa = np.array([u["toa_us"] for u in rec.ues], np.float32)
        return raw, int(s["n_rx_ant_srs"]), int(s["timestamp_tai_ns"]), rows, toa

    def close(self):
        self.tr.close()


class FusionStage:
    """Radio tracking and late camera fusion: :class:`SrsDappCore` with a v0.9.0 :class:`CameraFusion`."""

    def __init__(self, network, ue_map, camera=None, device: str = "cpu", **core_kw):
        self.core = SrsDappCore(network, ue_map=ue_map, device=device, camera=camera, **core_kw)
        self.frame_ms: list[float] = []

    def step(self, slot) -> list:
        t0 = time.perf_counter()
        self.core.ingest(*slot)
        self.core.take_results(64)
        f = self.core.take_frames()
        out = json.loads(bytes(f))["track_frames"] if f is not None else []
        if out:
            self.frame_ms.append((time.perf_counter() - t0) * 1e3)
        return out

    def finish(self) -> list:
        self.core.close()
        self.core.take_results(10 ** 6)
        f = self.core.take_frames()
        return json.loads(bytes(f))["track_frames"] if f is not None else []


@dataclass
class FrameCollector:
    frames: list = field(default_factory=list)

    def add(self, frames: list):
        self.frames += frames


def run_local(trace, network, ue_map, camera=None, max_slots=None, **core_kw):
    """The three stages in Holoscan's order without Holoscan: source, fusion, sink, once per slot."""
    feed, stage, sink = SlotFeed(trace, max_slots), FusionStage(network, ue_map, camera, **core_kw), FrameCollector()
    for _ in range(len(feed)):
        sink.add(stage.step(feed.next()))
    sink.add(stage.finish())
    feed.close()
    return sink.frames, stage.frame_ms


def holoscan_available() -> bool:
    try:
        import holoscan  # noqa: F401
        return True
    except Exception:
        return False


def run_holoscan(trace, network, ue_map, camera=None, max_slots=None, **core_kw):
    """The same stages as Holoscan operators (needs the Holoscan SDK and an NVIDIA driver)."""
    from holoscan.conditions import CountCondition
    from holoscan.core import Application, Operator

    feed = SlotFeed(trace, max_slots)
    stage = FusionStage(network, ue_map, camera, **core_kw)
    sink = FrameCollector()
    n = len(feed)

    class SlotSource(Operator):
        def setup(self, spec):
            spec.output("slot")

        def compute(self, op_input, op_output, context):
            op_output.emit(feed.next(), "slot")

    class SensingFusion(Operator):
        def setup(self, spec):
            spec.input("slot")
            spec.output("frames")

        def compute(self, op_input, op_output, context):
            slot = op_input.receive("slot")
            out = stage.step(slot)
            if feed.i >= n:                       # last slot: flush the frames still in the core
                out = out + stage.finish()
            op_output.emit(out, "frames")

    class FrameSink(Operator):
        def setup(self, spec):
            spec.input("frames")

        def compute(self, op_input, op_output, context):
            sink.add(op_input.receive("frames"))

    class FusionApp(Application):
        def compose(self):
            src = SlotSource(self, CountCondition(self, n), name="slot_source")
            fus = SensingFusion(self, name="sensing_fusion")
            snk = FrameSink(self, name="frame_sink")
            self.add_flow(src, fus)
            self.add_flow(fus, snk)

    FusionApp().run()
    feed.close()
    return sink.frames, stage.frame_ms
