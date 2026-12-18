"""The sensing logic of an O-RAN dApp, slot by slot, independent of the serving framework.

A dApp receives, for every uplink slot of a cell, the SRS resource grid and a table of the UEs
sounded in it (through the E3 interface: NVIDIA Aerial's E3 agent, or the OAI / OCUDU dApp
frameworks that share its design). :class:`SrsDappCore` turns that stream into what NVIDIA's
``isac-dapp-002`` publishes: per UE a range-Doppler map with its detections every CPI, and
multistatic tracks across all UEs.

It takes exactly the inputs NVIDIA's Triton model ``isac_srs`` takes from ``isac_app.cpp``
(``channel_data``, ``n_rx_srs``, ``timestamp_tai_ns``, ``ue_params``, ``ue_toa_us``) and returns
its outputs in the same JSON layout (``meta`` per map, ``{"track_frames": [...]}``), so
``dapp/droneisac-srs/`` can replace that model inside NVIDIA's dApp container while the C++ E3
handler, the ZMQ publisher and the web visualizer stay as they are.

The processing is this repository's: per-chain direct-path alignment, Hann-weighted clutter
band, spatial null, CFAR (:mod:`droneisac.srs_sensing`), the multi-UE joint association and the
tracker (:mod:`droneisac.srs_multistatic`).
"""
from __future__ import annotations

import json
import queue
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import e3trace as E
from .srs_multistatic import MultiUeConfig, MultiUeSrsSensor
from .srs_gpu import detect_batch
from .srs_sensing import C, SrsDetectionConfig
from .tracker import Tracker


def _backend(device: str):
    if device in ("auto", "gpu", "cuda"):
        try:
            import cupy as cp  # type: ignore
            if cp.cuda.runtime.getDeviceCount() > 0:
                return cp
        except Exception:
            if device != "auto":
                raise
    return np

UE_COLUMNS = ("cell_id", "rnti", "srs_sym", "comb_size", "comb_offset", "cyclic_shift", "sequence_id",
              "config_idx", "bandwidth_idx", "group_seq_hopping", "freq_shift", "n_ports")
"""Columns of ``ue_params``, in the order NVIDIA's ``isac_app.cpp`` fills them (isac-dapp-002)."""
COL = {n: i for i, n in enumerate(UE_COLUMNS)}


def ue_params_row(ue: dict, cell_id: int, srs_cell_start_sym: int) -> list:
    """A ``ue_params`` row from a trace record's SrsUeMetrics, as the E3 handler builds it."""
    return [cell_id, ue["rnti"], int(ue["start_sym"]) - int(srs_cell_start_sym), ue["comb_size"], ue["comb_offset"],
            ue["cyclic_shift"], ue["sequence_id"], ue["config_idx"], ue["bandwidth_idx"], ue["group_seq_hopping"],
            ue["frequency_shift"], ue["n_ant_ports"]]


@dataclass
class _UeStream:
    rnti: int
    imsi: str | None
    slots: list = field(default_factory=list)       # despread CSI [n_rx, n_tones] per slot
    times: list = field(default_factory=list)


class SrsDappCore:
    """Slot-by-slot multi-UE SRS sensing: maps and detections per UE, tracks across UEs.

    ``network``: the site file (``network.json`` with an ``imsi`` per UE node), which places
    every UE link; without it the core still makes maps and detections, but no tracks.
    ``ue_map``: ``ue_map.csv`` (RNTI to IMSI over time); without it a UE node may name its
    ``rnti`` instead. CPIs are cut on one clock for the whole cell, so the CPIs of all UEs
    close together and a tracking frame is every UE's detections for one CPI.

    The CPIs that close together go through :func:`droneisac.srs_gpu.detect_batch` as one batch,
    on the GPU when CuPy sees one (``device="auto"``). ``threaded`` moves that work off the slot
    path to a worker thread, as NVIDIA's model does, so ``ingest`` returns within the slot time.
    """

    def __init__(self, network: str | Path | None = None, *, ue_map: str | Path | None = None,
                 cfg: MultiUeConfig | None = None, slot_rate_hz: float = 400.0, carrier_hz: float = 3.625e9,
                 scs_hz: float = 30e3, max_maps_per_response: int = 8, device: str = "auto",
                 threaded: bool = False, camera=None, classifier=None):
        """``camera``: an optional :class:`droneisac.camera_fusion.CameraFusion`; ``classifier``: an optional
        :class:`droneisac.classify_tracks.TrackClassifier`. None keeps the v0.8.0 output."""
        self.camera = camera
        self.classifier = classifier
        self._cpi_maps: dict = {}
        self._track_rows: dict = {}
        self.cfg = cfg or MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=128))
        self.slot_rate_hz, self.carrier_hz, self.scs_hz = slot_rate_hz, carrier_hz, scs_hz
        self.cpi = int(self.cfg.detection.cpi_slots)
        self.ue_map = E.UeMap.read(ue_map) if ue_map else None
        self.sensor = MultiUeSrsSensor(network, self.cfg) if network else None
        self.links_by_id = {}
        if self.sensor:
            for lk in self.sensor.links:
                self.links_by_id[lk.imsi or ""] = lk
            hop = self.cfg.detection.hop_slots / slot_rate_hz
            self.tracker = Tracker(hop, accel_std=2.0, accel_std_z=0.3, confirm_links=3, birth_min_links=3)
        self.max_maps = max_maps_per_response
        self._pilots: dict = {}
        self._streams: dict = {}
        self._t0_ns = None
        self._n_slots = 0
        self._results: list = []
        self._frames: list = []
        self._pending: dict = defaultdict(dict)       # cpi index -> link id -> detections
        self._tbd: dict = {}                           # link id -> droneisac.tbd.LinkTbd (cfg.tbd set)
        self.n_dropped = 0
        self.latency_ms: list = []
        self.xp = _backend(device)
        self._lock = threading.Lock()
        self._worker = None
        if threaded:
            self._jobs = queue.Queue(maxsize=16)
            self._worker = threading.Thread(target=self._work, daemon=True)
            self._worker.start()

    # ------------------------------------------------------------------ input
    def _pilot(self, row):
        key = tuple(int(row[COL[k]]) for k in ("config_idx", "sequence_id", "comb_size", "comb_offset", "cyclic_shift"))
        if key not in self._pilots:
            self._pilots[key] = E.srs_pilot(*key)
        return self._pilots[key]

    def _identity(self, rnti: int, tai_ns: int) -> str:
        imsi = self.ue_map.imsi_at(rnti, tai_ns) if self.ue_map else None
        if imsi:
            return imsi
        return next((k for k, lk in self.links_by_id.items() if k == f"rnti:{rnti:x}"), f"rnti:{rnti:x}")

    def ingest(self, channel_data: np.ndarray, n_rx: int, tai_ns: int, ue_params: np.ndarray, ue_toa_us: np.ndarray):
        """One cell's slot: the SRS grid as interleaved fp16 I/Q held in int16, ``[n_rx][n_sym][3276]``."""
        raw = np.ascontiguousarray(channel_data).view(np.int16)
        n_sym = raw.size // (2 * n_rx * E.GRID_SC)
        grid = E.unpack_iq(raw.tobytes(), n_rx, n_sym)
        if self._t0_ns is None:
            self._t0_ns = int(tai_ns)
        t = (int(tai_ns) - self._t0_ns) * 1e-9
        for row in np.asarray(ue_params).reshape(-1, len(UE_COLUMNS)):
            if (row < 0).any() or not 0 <= row[COL["srs_sym"]] < n_sym or row[COL["bandwidth_idx"]] or \
                    row[COL["group_seq_hopping"]] or row[COL["freq_shift"]]:
                continue                                   # the SDK model skips these rows too
            x, tones = self._pilot(row)
            ident = self._identity(int(row[COL["rnti"]]), int(tai_ns))
            st = self._streams.setdefault(ident, _UeStream(int(row[COL["rnti"]]), ident if not ident.startswith("rnti:") else None))
            st.slots.append(grid[:, int(row[COL["srs_sym"]]), tones] * np.conj(x)[None, :])
            st.times.append(t)
        self._n_slots += 1
        if self._n_slots % self.cfg.detection.hop_slots == 0 and self._n_slots >= self.cpi:
            self._close_cpi(self._n_slots // self.cfg.detection.hop_slots - 1)

    # ------------------------------------------------------------------ one CPI of every UE
    def _close_cpi(self, index: int):
        """Cut the CPI that just closed for every UE and process them as one batch."""
        jobs = []
        keep = self.cpi - self.cfg.detection.hop_slots
        for ident, st in self._streams.items():
            if len(st.slots) < self.cpi:
                continue
            H = np.stack(st.slots[-self.cpi:], axis=1)
            tt = np.asarray(st.times[-self.cpi:])
            st.slots, st.times = (st.slots[-keep:], st.times[-keep:]) if keep else ([], [])
            jobs.append((ident, st, H, tt))
        if not jobs:
            return
        if self._worker is not None:
            try:
                self._jobs.put_nowait((index, jobs, time.perf_counter()))
            except Exception:
                self.n_dropped += len(jobs)
        else:
            self._process(index, jobs, time.perf_counter())

    def _process(self, index: int, jobs: list, queued_at: float):
        started = time.perf_counter()
        spacing = 2 * self.scs_hz
        lam = C / self.carrier_hz
        shapes = {}
        for j in jobs:
            shapes.setdefault(j[2].shape, []).append(j)
        for group in shapes.values():
            Hb = np.stack([j[2] for j in group])
            if self.xp is not np:
                Hb = self.xp.asarray(Hb)
            arrays = []
            for ident, *_ in group:
                lk = self.links_by_id.get(ident)
                arr = (lk.n_rows, lk.n_cols, lk.dh_m, 0.0) if lk else (2, Hb.shape[1] // 2, 0.145, 0.0)
                if lk is not None and getattr(self.cfg, "height_mode", "prior") == "elevation":
                    arr = arr + (lk.dv_m,)
                arrays.append(arr)
            tcs = [float(j[3].mean()) for j in group]
            tbds = None
            if getattr(self.cfg, "tbd", None) is not None:                 # v0.14.0, item 6.5: one state per link
                from .tbd import LinkTbd
                tbds = [self._tbd.setdefault(ident, LinkTbd(self.cfg.tbd)) for ident, *_ in group]
            dets_all, P_all, ax = detect_batch(Hb, tcs[0], tone_spacing_hz=spacing, slot_rate_hz=self.slot_rate_hz,
                                               wavelength_m=lam, cfg=self.cfg.detection, arrays=arrays, tbds=tbds)
            done = time.perf_counter()
            for (ident, st, H, tt), dets, P, tc in zip(group, dets_all, P_all, tcs):
                dets = [d for d in dets if d.snr_db >= self.cfg.min_snr_db or d.tbd]
                for d in dets:
                    d.t_s = tc
                lk = self.links_by_id.get(ident)
                base = lk.baseline_m if lk else 0.0
                obs = [{"range_m": base + d.excess_path_m, "velocity_mps": d.rate_mps, "power": None,
                        "snr": float(10 ** (d.snr_db / 10)), "range_std_m": 0.6, "velocity_std_mps": 0.15,
                        "spatial_freq_v": None, "spatial_freq_h": None,
                        "azimuth_deg": None if not np.isfinite(d.az_deg) else d.az_deg,
                        **({"tbd": True} if d.tbd else {})} for d in dets]
                meta = {"cell_id": 0, "rnti": st.rnti, "imsi": st.imsi, "time_s": float(tt[0]),
                        "record": index * self.cfg.detection.hop_slots, "n_ports": 1, "shape": list(P.shape),
                        "range_m": [base + float(ax.excess_m[0]), float(ax.excess_m[1] - ax.excess_m[0])],
                        "velocity_mps": [float(ax.rate_mps[0]), float(ax.rate_mps[1] - ax.rate_mps[0])],
                        "process_ms": (done - started) * 1e3, "latency_ms": (done - queued_at) * 1e3,
                        "los_range_m": base, "n_found": len(dets),
                        "observations": {"time": float(tt[0]), "link_id": f"{ident}->RU",
                                         "detector": "droneisac.srs_gpu.detect_batch",
                                         "range_ambiguity_m": C / spacing, "velocity_ambiguity_mps": lam * self.slot_rate_hz,
                                         "range_resolution_m": 2 * C / (H.shape[2] * spacing),
                                         "velocity_resolution_mps": 2 * lam * self.slot_rate_hz / self.cpi,
                                         "detector_info": {}, "observations": obs}}
                self.latency_ms.append(meta["latency_ms"])
                with self._lock:
                    self._results.append((meta, P.astype(np.float32)))
                if self.classifier is not None:
                    self._cpi_maps.setdefault(index, []).append((meta, P))
                if lk is not None:
                    self._pending[index][ident] = (lk, dets, tc)
        self._track(index)

    def _work(self):
        while (job := self._jobs.get()) is not None:
            self._process(*job)

    def close(self):
        """Finish queued CPIs and stop the worker."""
        if self._worker is not None:
            self._jobs.put(None)
            self._worker.join()
            self._worker = None

    def _track(self, index: int):
        if not self.sensor or index not in self._pending:
            return
        got = self._pending.pop(index)
        frame = [(lk, dets) for lk, dets, _ in got.values()]
        tc = next(iter(got.values()))[2]
        conf = self.tracker.step(self.sensor.fuse_frame(frame), tc)
        if self.camera is not None:
            self.camera.apply(self.tracker, tc)
        tracks = [{"id": int(tr.tid), "status": "confirmed", "score": float(tr.hits),
                   "position_m": [float(v) for v in tr.pos], "velocity_mps": [float(v) for v in tr.vel],
                   "position_std_m": float(np.sqrt(max(tr.P[0, 0], tr.P[1, 1])))} for tr in conf]
        if self.camera is not None and self.camera.mode != "off":
            for rec, tr in zip(tracks, conf):
                rec["camera"] = tr.camera if tr.camera is not None and tr.camera["t"] == tc else None
        if self.classifier is not None:
            self._classify(index, tc, tracks, conf)
        with self._lock:
            self._frames.append({"time_s": tc, "n_live": len(self.tracker.tracks), "tracks": tracks})

    def _classify(self, index, tc, tracks, conf, segment: int = 3):
        """Per track: features over its last ``segment`` CPIs, class and confidence (votes accumulate)."""
        from .classify_tracks import segments, track_rows, vector
        maps = self._cpi_maps.pop(index, [])
        links = {lk.imsi: lk for lk in self.links_by_id.values()}
        rows = track_rows([{"time_s": tc, "tracks": tracks}], maps, links, self.cpi / self.slot_rate_hz) if maps else []
        live = {r["id"] for r in tracks}
        for r in rows:
            self._track_rows.setdefault(r["track"], []).append(r)
            self._track_rows[r["track"]] = self._track_rows[r["track"]][-segment:]
        for tid in list(self._track_rows):
            if tid not in live:
                self._track_rows.pop(tid, None)
        by_id = {tr.tid: tr for tr in conf}
        for rec in tracks:
            rs = self._track_rows.get(rec["id"], [])
            if len(rs) == segment:
                seg = segments(rs, segment)[0]
                label, c = self.classifier.predict(vector(seg["features"]))
                tr = by_id.get(rec["id"])
                if tr is not None and label[0] != "unknown":
                    tr.votes[label[0]] += float(c[0])
            # class = the track's accumulated vote; confidence = that class's share of the votes (as senf.SenFP)
            tr = by_id.get(rec["id"])
            tot = sum(tr.votes.values()) if tr is not None else 0.0
            rec["class"] = tr.label if tot > 0 else "unknown"
            rec["class_confidence"] = round(tr.votes[tr.label] / tot, 3) if tot > 0 else 0.0

    # ------------------------------------------------------------------ output, as isac_srs returns it
    def take_results(self, n: int | None = None) -> list:
        n = self.max_maps if n is None else n
        with self._lock:
            out, self._results = self._results[:n], self._results[n:]
        return [(np.frombuffer(json.dumps(m).encode(), np.uint8), p) for m, p in out]

    def take_frames(self):
        with self._lock:
            if not self._frames:
                return None
            frames, self._frames = self._frames, []
        return np.frombuffer(json.dumps({"track_frames": frames}).encode(), np.uint8)

    def status(self) -> np.ndarray:
        return np.array([0, len(self._streams), len(self._results), self.n_dropped], np.int32)


def replay_trace(core: SrsDappCore, trace: str | Path, *, max_slots: int | None = None, realtime: bool = False):
    """Feed a trace through ``core`` slot by slot, as the E3 agent replays it into a dApp: the grid
    as the shared-memory row (fp16 I/Q in int16), the UE table as ``isac_app.cpp`` fills it, and
    the gNB's time of arrival per UE. Returns ``(maps, frames, slot_ms)``."""
    tr = E.E3Trace(trace, ue_map=None)
    maps, frames, slot_ms = [], [], []
    t_wall = time.perf_counter()
    t_first = None
    for i, rec in enumerate(tr):
        if max_slots is not None and i >= max_slots:
            break
        s = rec.slot
        raw = np.frombuffer(rec._buf[rec.iq_offset:rec.iq_offset + rec.iq_len], np.int16)
        rows = np.array([ue_params_row(u, s["cell_id"], s["srs_cell_start_sym"]) for u in rec.ues], np.int32)
        toa = np.array([u["toa_us"] for u in rec.ues], np.float32)
        if realtime:
            t_first = rec.time_s if t_first is None else t_first
            ahead = (rec.time_s - t_first) - (time.perf_counter() - t_wall)
            if ahead > 0:
                time.sleep(ahead)
        t0 = time.perf_counter()
        core.ingest(raw, int(s["n_rx_ant_srs"]), int(s["timestamp_tai_ns"]), rows, toa)
        slot_ms.append((time.perf_counter() - t0) * 1e3)
        for meta, p in core.take_results(64):
            maps.append((json.loads(bytes(meta)), p))
        f = core.take_frames()
        if f is not None:
            frames += json.loads(bytes(f))["track_frames"]
    tr.close()
    core.close()
    for meta, p in core.take_results(10 ** 6):
        maps.append((json.loads(bytes(meta)), p))
    f = core.take_frames()
    if f is not None:
        frames += json.loads(bytes(f))["track_frames"]
    return maps, frames, np.asarray(slot_ms)
