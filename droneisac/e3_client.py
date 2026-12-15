"""Minimal E3AP client for an Aerial E3 agent (live cuBB L1 or the standalone replay harness).

It does what a dApp framework does before inference: E3 Setup over ZMQ REQ/REP, a subscription
over PUB/SUB, then for every SRS indication it copies the cell's IQ row out of the agent's POSIX
shared memory (``/e3_ran_buffers``) together with the per-UE SRS parameters. The output of
:meth:`E3Client.srs_slots` feeds :meth:`droneisac.dapp_core.SrsDappCore.ingest` unchanged.

Protocol facts used here (E3AP v1.0.0, NVIDIA KPM ran function 2) are taken from the agent's
public source, ``cuPHY-CP/data_lake/e3_agent.{hpp,cpp}``:

* telemetry identifier = bit index of ``e3::StreamType`` + 1;
* the SHM file starts with ``SharedMemoryHeader`` (50 x uint32, 200 bytes), then ping-pong halves of the
  FH, PUSCH, H-est, SRS-IQ, SRS-RbSNR and SRS-Hest buffers, in that order;
* an SRS IQ row lives at ``srs_iq_base + half * srs_iq_buffer_size + srs_iq_row_byte_offset`` and
  holds ``n_rx_ant_srs * srs_cell_n_srs_sym * 3276`` fp16 complex pairs.

Only :mod:`zmq` (pyzmq) is needed. The client copies each row as soon as its indication arrives:
the agent's ring holds 40 rows, about 100 ms at 400 slots/s.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
import time
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

GRID_SC = 3276
SHM_NAME = "/e3_ran_buffers"
SHM_HEADER = struct.Struct("<18I32I")          # SharedMemoryHeader: 18 fields + reserved[32] = 200 B
# The cuBB v1.0 header (version 1): 9 fields + reserved[7] = 64 B, before the SRS regions were appended. OAI's
# E3 agent (openair2/E3AP, L1-KPM service model) writes this one; NVIDIA's agent writes v1.1.0 (0x010100).
SHM_HEADER_V1 = struct.Struct("<9I7I")
SHM_VERSION_V1, SHM_VERSION_V1_1 = 1, 0x010100
E3AP_VERSION = "1.0.0"
RAN_FUNCTION_NVIDIA_KPM = 2

# e3::StreamType bit index -> telemetry identifier (bit + 1)
STREAM_BIT = {
    "iq_samples": 0, "n_rx_ant": 7,
    "sfn": 4, "slot": 5, "cell_id": 6, "n_rx_ant_srs": 8, "n_cells": 9, "rnti": 32,
    "srs_iq_samples": 43, "srs_cell_start_sym": 51, "srs_cell_n_srs_sym": 52, "n_srs_ue": 53,
    "srs_wideband_snr": 54, "srs_toa": 57, "srs_ant_ports": 61, "srs_n_syms": 62,
    "srs_comb_size": 64, "srs_comb_offset": 65, "srs_start_sym": 66, "srs_cyclic_shift": 67,
    "srs_freq_shift": 69, "srs_freq_hopping": 70, "timestamp_tai": 77, "n_prb_ul_bwp": 79,
    "srs_sequence_id": 80, "srs_config_idx": 81, "srs_bandwidth_idx": 82,
    "srs_group_seq_hopping": 83,
}
SRS_STREAMS = tuple(k for k in STREAM_BIT if k not in ("iq_samples", "n_rx_ant"))
# PUSCH path (Tier 5 item 5.3): channel estimates on the DMRS symbols, per-UE allocation and H slice
PUSCH_BIT = {
    "h_estimates": 2, "sfn": 4, "slot": 5, "cell_id": 6, "n_bs_ants": 10, "n_layers": 11, "n_subcarriers": 12,
    "n_dmrs_estimates": 13, "dmrs_symb_pos": 14, "rb_start": 24, "rb_size": 25, "rnti": 32, "n_ue": 33,
    "h_offset": 36, "h_size": 37, "timing_advance": 39, "cfo_hz": 42, "timestamp_tai": 77, "n_prb_ul_bwp": 79,
}
PUSCH_STREAMS = tuple(PUSCH_BIT)
STREAM_BIT.update({k: v for k, v in PUSCH_BIT.items() if k not in STREAM_BIT})
FH_STREAMS = ("iq_samples", "n_rx_ant", "cell_id", "timestamp_tai", "sfn", "slot", "n_cells")


def telemetry_ids(names=SRS_STREAMS) -> list[int]:
    return sorted(STREAM_BIT[n] + 1 for n in names)


@dataclass
class PuschSlot:
    """One cell-slot of the PUSCH path: the H-estimate row (complex64, every scheduled UE's slice
    concatenated, as the trace's ``hest`` blob) and the per-UE allocation metadata."""

    tai_ns: int
    sfn: int
    slot: int
    cell: dict
    ues: list
    hest: np.ndarray = field(repr=False)

    def ue_hest(self, rnti: int) -> np.ndarray | None:
        """``[n_dmrs, n_subcarrier, n_bs_ants]`` of one UE (layer 0), or None when it was not scheduled."""
        n_ant = int(self.cell.get("n_bs_ants", 4))
        for u in self.ues:
            if u.get("rnti") == rnti:
                o, n = int(u["h_offset"]), int(u["h_size"])
                nl = max(int(u.get("n_layers", 1)), 1)
                return self.hest[o:o + n].reshape(int(u["n_dmrs_estimates"]), int(u["n_subcarriers"]), n_ant, nl)[..., 0]
        return None


@dataclass
class SrsSlot:
    """One cell-slot as a dApp sees it: raw IQ row (int16 view of fp16 I/Q) plus metadata."""

    tai_ns: int
    sfn: int
    slot: int
    cell: dict
    ues: list
    iq: np.ndarray = field(repr=False)

    def ue_rows(self):
        """UE table in the SrsDappCore / isac-dapp-002 column order."""
        from .dapp_core import UE_COLUMNS
        out = []
        for u in self.ues:
            d = {
                "cell_id": self.cell.get("cell_id", 0), "rnti": u.get("rnti", 0),
                "srs_sym": u.get("srs_start_sym", 0) - self.cell.get("srs_cell_start_sym", 0),
                "comb_size": u.get("srs_comb_size", 2), "comb_offset": u.get("srs_comb_offset", 0),
                "cyclic_shift": u.get("srs_cyclic_shift", 0), "sequence_id": u.get("srs_sequence_id", 0),
                "config_idx": u.get("srs_config_idx", 0), "bandwidth_idx": u.get("srs_bandwidth_idx", 0),
                "group_seq_hopping": u.get("srs_group_seq_hopping", 0),
                "freq_shift": u.get("srs_freq_shift", 0), "n_ports": u.get("srs_ant_ports", 1),
            }
            out.append([d[c] for c in UE_COLUMNS])
        return np.asarray(out, np.int32).reshape(len(out), len(UE_COLUMNS))

    def toa_us(self):
        return np.asarray([u.get("srs_toa") or 0.0 for u in self.ues], np.float32)


class SharedMemoryView:
    """Read-only mapping of the agent's E3 shared memory."""

    def __init__(self, name: str = SHM_NAME, wait_s: float = 10.0):
        path = "/dev/shm/" + name.lstrip("/")
        t_end = time.monotonic() + wait_s
        while not os.path.exists(path):
            if time.monotonic() > t_end:
                raise FileNotFoundError(path)
            time.sleep(0.05)
        self._fd = os.open(path, os.O_RDONLY)
        self.mm = mmap.mmap(self._fd, 0, prot=mmap.PROT_READ)
        self.version = struct.unpack_from("<I", self.mm, 0)[0]
        hs = SHM_HEADER_V1 if self.version == SHM_VERSION_V1 else SHM_HEADER
        self.header_size = hs.size
        h = hs.unpack_from(self.mm, 0) + (0,) * 9
        (_v, fh, pusch, hest, *_rest) = h[:4]
        self.fh_buffer_size, self.num_fh_samples = fh, h[4]
        self.pusch_buffer_size = pusch
        self.hest_buffer_size, self.max_hest_samples_per_row = hest, h[8]
        self.hest_base = self.header_size + 2 * (fh + pusch)
        self.srs_iq_buffer_size = h[9]
        self.srs_iq_base = self.header_size + 2 * (fh + pusch + hest)    # absent in a v1 (OAI) region

    def srs_iq_row(self, half: int, byte_offset: int, n_bytes: int) -> np.ndarray:
        a = self.srs_iq_base + half * self.srs_iq_buffer_size + byte_offset
        if a + n_bytes > len(self.mm):
            raise ValueError("SRS IQ row outside the shared memory")
        return np.frombuffer(self.mm, np.int16, n_bytes // 2, a).copy()

    def hest_row(self, half: int, byte_offset: int, n_samples: int) -> np.ndarray:
        """``n_samples`` complex64 PUSCH channel-estimate samples of one slot row (Tier 5 item 5.3)."""
        a = self.hest_base + half * self.hest_buffer_size + byte_offset
        if n_samples > self.max_hest_samples_per_row or a + 8 * n_samples > len(self.mm):
            raise ValueError("H-estimate row outside the shared memory")
        return np.frombuffer(self.mm, np.complex64, n_samples, a).copy()

    def fh_iq_row(self, half: int, write_index: int) -> np.ndarray:
        """One fronthaul IQ row (int16, ``num_fh_samples`` values) of the PUSCH path: the raw per-symbol
        uplink grid that Tier 3 feature 11b reads micro-Doppler from. Its tensor layout is NVIDIA's
        (``data_representation.md``)."""
        n = self.num_fh_samples * 2
        a = self.header_size + half * self.fh_buffer_size + write_index * n
        if a + n > len(self.mm):
            raise ValueError("FH IQ row outside the shared memory")
        return np.frombuffer(self.mm, np.int16, self.num_fh_samples, a).copy()

    def close(self):
        self.mm.close()
        os.close(self._fd)


class E3Client:
    def __init__(self, host: str = "127.0.0.1", rep_port: int = 5555, pub_port: int = 5556,
                 sub_port: int = 5557, *, name: str = "droneisac-srs", version: str | None = None):
        import zmq
        self.zmq = zmq
        self.ctx = zmq.Context.instance()
        self.addr = (host, rep_port, pub_port, sub_port)
        from . import __version__
        self.name, self.version = name, version or __version__
        self.dapp_id = None
        self.subscription_id = None
        self.shm = None
        self._msg_id = 0
        self.copy_us: list[float] = []      # time to parse an indication's SHM ref and copy the row

    def _id(self):
        self._msg_id += 1
        return self._msg_id

    def setup(self, timeout_ms: int = 5000) -> int:
        host, rep, pub, sub = self.addr
        req = self.ctx.socket(self.zmq.REQ)
        req.setsockopt(self.zmq.RCVTIMEO, timeout_ms)
        req.setsockopt(self.zmq.LINGER, 0)
        req.connect(f"tcp://{host}:{rep}")
        req.send_string(json.dumps({"type": "setupRequest", "id": self._id(),
                                    "e3apProtocolVersion": E3AP_VERSION, "dAppName": self.name,
                                    "dAppVersion": self.version, "vendor": "open-source"}))
        resp = json.loads(req.recv())
        req.close()
        if resp.get("responseCode") != "positive":
            raise RuntimeError(f"E3 setup refused: {resp}")
        self.dapp_id = int(resp["dAppIdentifier"])
        self.sub = self.ctx.socket(self.zmq.SUB)
        self.sub.setsockopt(self.zmq.SUBSCRIBE, b"")
        self.sub.setsockopt(self.zmq.RCVHWM, 100000)
        self.sub.connect(f"tcp://{host}:{pub}")
        self.pub = self.ctx.socket(self.zmq.PUB)
        self.pub.connect(f"tcp://{host}:{sub}")
        time.sleep(0.3)                                   # PUB/SUB slow-joiner guard
        return self.dapp_id

    def subscribe(self, names=SRS_STREAMS, periodicity_us: int = 0, timeout_s: float = 5.0) -> int:
        msg = {"type": "subscriptionRequest", "id": self._id(), "dAppIdentifier": self.dapp_id,
               "ranFunctionIdentifier": RAN_FUNCTION_NVIDIA_KPM, "telemetryIdentifierList": telemetry_ids(names),
               "controlIdentifierList": [], "periodicity": periodicity_us, "subscriptionTime": 0}
        t_end = time.monotonic() + timeout_s
        self.pub.send_string(json.dumps(msg))
        while time.monotonic() < t_end:
            if self.sub.poll(200):
                r = json.loads(self.sub.recv())
                if r.get("type") == "subscriptionResponse" and r.get("dAppIdentifier") == self.dapp_id:
                    if r.get("responseCode") != "positive":
                        raise RuntimeError(f"subscription refused: {r}")
                    self.subscription_id = int(r["subscriptionId"])
                    self.shm = SharedMemoryView()
                    return self.subscription_id
            else:
                self.pub.send_string(json.dumps(msg))         # resend if the first was lost to slow join
        raise TimeoutError("no subscription response")

    def srs_slots(self, idle_timeout_s: float = 3.0, max_slots: int | None = None) -> Iterator[SrsSlot]:
        """Yield every SRS cell-slot until the stream is idle for ``idle_timeout_s``."""
        n = 0
        while max_slots is None or n < max_slots:
            if not self.sub.poll(int(idle_timeout_s * 1000)):
                return
            m = json.loads(self.sub.recv())
            if m.get("type") != "indicationMessage" or m.get("subscriptionId") != self.subscription_id:
                continue
            pd = m.get("protocolData", {})
            for cell in pd.get("cells", []):
                ref = cell.get("srs_iq_samples")
                if ref is None:
                    continue
                n_bytes = 4 * cell["n_rx_ant_srs"] * cell["srs_cell_n_srs_sym"] * GRID_SC
                t_copy = time.perf_counter()
                iq = self.shm.srs_iq_row(ref["srs_iq_buffer_index"], ref["srs_iq_row_byte_offset"], n_bytes)
                self.copy_us.append((time.perf_counter() - t_copy) * 1e6)
                yield SrsSlot(int(pd.get("timestamp_tai", 0)), int(pd.get("sfn", 0)), int(pd.get("slot", 0)),
                              cell, cell.get("ues", []), iq)
                n += 1

    def pusch_slots(self, idle_timeout_s: float = 3.0, max_slots: int | None = None) -> Iterator[PuschSlot]:
        """Yield every PUSCH cell-slot carrying ``h_estimates`` (subscribe with ``names=PUSCH_STREAMS``);
        the row is copied out of the H-estimate ring as soon as its indication arrives."""
        n = 0
        while max_slots is None or n < max_slots:
            if not self.sub.poll(int(idle_timeout_s * 1000)):
                return
            m = json.loads(self.sub.recv())
            if m.get("type") != "indicationMessage" or m.get("subscriptionId") != self.subscription_id:
                continue
            pd = m.get("protocolData", {})
            for cell in pd.get("cells", []):
                ref = cell.get("h_estimates")
                ues = cell.get("ues", [])
                if ref is None or not ues:
                    continue
                n_samp = max(int(u["h_offset"]) + int(u["h_size"]) for u in ues)
                t_copy = time.perf_counter()
                h = self.shm.hest_row(int(ref["hest_buffer_index"]), int(ref["hest_row_byte_offset"]), n_samp)
                self.copy_us.append((time.perf_counter() - t_copy) * 1e6)
                yield PuschSlot(int(pd.get("timestamp_tai", 0)), int(pd.get("sfn", 0)), int(pd.get("slot", 0)),
                                cell, ues, h)
                n += 1

    def fh_slots(self, idle_timeout_s: float = 3.0, max_slots: int | None = None):
        """Yield ``(tai_ns, cell, iq_int16)`` for every PUSCH-path indication carrying ``iq_samples``
        (subscribe with ``names=FH_STREAMS``)."""
        n = 0
        while max_slots is None or n < max_slots:
            if not self.sub.poll(int(idle_timeout_s * 1000)):
                return
            m = json.loads(self.sub.recv())
            if m.get("type") != "indicationMessage" or m.get("subscriptionId") != self.subscription_id:
                continue
            pd = m.get("protocolData", {})
            # NVIDIA: one entry per cell under "cells"; OAI's L1-KPM SM: one flat object for its one cell
            cells = pd.get("cells") if "cells" in pd else [pd]
            tai = int(pd.get("timestamp_tai", pd.get("timestamp", 0)))
            for cell in cells:
                ref = cell.get("iq_samples")
                if ref is None:
                    continue
                yield tai, cell, self.shm.fh_iq_row(ref["fh_buffer_index"], ref["fh_write_index"])
                n += 1

    def release(self):
        if self.dapp_id is not None:
            try:
                self.pub.send_string(json.dumps({"type": "releaseMessage", "id": self._id(),
                                                 "dAppIdentifier": self.dapp_id}))
                time.sleep(0.1)
            except Exception:
                pass
        for s in ("sub", "pub"):
            if hasattr(self, s):
                getattr(self, s).close(0)
        if self.shm is not None:
            self.shm.close()


# --------------------------------------------------------------------------- fronthaul grid to SRS row
FH_ANTS, FH_SYMBOLS = 4, 14


def srs_row_from_fh(fh_row: np.ndarray, start_sym: int, n_sym: int, n_ant: int = FH_ANTS) -> np.ndarray:
    """The SRS symbols of a raw post-FFT uplink grid, as the SRS IQ row a dApp gets from NVIDIA's agent.

    ``fh_row``: one fronthaul row (int16 view of FP16 I/Q, ``[ant=4][sym=14][sc=3276][I,Q]``, the layout NVIDIA's
    agent and OAI's L1-KPM service model share). Returns the int16 view of ``[n_ant][n_sym][3276]`` FP16 I/Q for
    symbols ``start_sym .. start_sym + n_sym - 1``, which :meth:`droneisac.dapp_core.SrsDappCore.ingest` takes
    with the UE table of the cell's SRS configuration. A RAN that streams only the grid (OAI) thus feeds the
    same uplink chain as one that streams SRS rows (Aerial)."""
    g = np.asarray(fh_row, np.int16).reshape(FH_ANTS, FH_SYMBOLS, GRID_SC, 2)
    return np.ascontiguousarray(g[:n_ant, start_sym:start_sym + n_sym]).reshape(-1)
