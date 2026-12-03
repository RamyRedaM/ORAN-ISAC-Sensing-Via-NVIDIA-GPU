"""E3 replay traces of SRS records: read measured 5G NR captures, write simulated ones.

The E3 replay trace is the binary format of the standalone E3 agent in NVIDIA
Aerial CUDA-Accelerated RAN (``cuPHY-CP/e3agent-standalone``). The byte layout
below follows its public specification (``docs/trace_format.md`` and
``include/replay_format.hpp``, Apache-2.0) and is the format of the
``nvidia/aerial-isac-srs-iq`` over-the-air dataset (CC BY 4.0).

Why it matters for this project
-------------------------------
* **Read**: measured SRS IQ from a real gNB (n48, 100 MHz, 4 receive antennas)
  can be fed into the DroneISAC sensing chain, which is the first step from a
  simulation-only result to validation on real radio data.
* **Write**: any channel this simulator produces can be exported as a trace that
  the E3 agent replays into a dApp as if it were live RAN telemetry, so the same
  sensing code can be exercised on the NVIDIA stack without radio hardware.

The module needs NumPy only. If NVIDIA's ``aerial-isac`` package is installed,
:func:`sdk_available` reports it and its ``SrsTrace`` can be used instead.

File layout (little-endian, packed)::

    FileHeader   16 B   magic "E3RT", version 0x010200, shm_layout_version, reserved
    record*             RecordHeader {tag u16, reserved u16, payload_len u32} + body
    SRS body            SrsSlotHeader (32 B), SrsUeMetrics x n_srs_ue (74 B each),
                        blob iq (cell grid [n_rx, n_sym, 3276] as fp16 I/Q pairs),
                        then per UE: blob srs_hest, blob srs_rb_snr
    blob                {len u32} + len bytes, len == 0 means absent
"""
from __future__ import annotations

import json
import mmap
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

MAGIC = struct.unpack("<I", b"E3RT")[0]
VERSION_1_2 = 0x010200
VERSION_1_1 = 0x010100
SHM_LAYOUT_VERSION = 0x010100
TAG_PUSCH, TAG_SRS = 1, 2

FILE_HDR = struct.Struct("<IIII")
REC_HDR = struct.Struct("<HHI")
BLOB_HDR = struct.Struct("<I")

# SrsSlotHeader (v1.2.0), 32 bytes
SLOT_FMT = struct.Struct("<QQHHHHHBBHH")
SLOT_FIELDS = ("timestamp_ns", "timestamp_tai_ns", "sfn", "slot", "cell_id", "n_cells",
               "n_rx_ant_srs", "srs_cell_start_sym", "srs_cell_n_srs_sym", "n_srs_ue", "n_prb_ul_bwp")
# SrsUeMetrics (v1.2.0), 74 bytes
UE_FMT = struct.Struct("<HffffBfffBBBBBBBBHBBHHIHHHIIHBBBHH")
UE_FIELDS = ("rnti", "wideband_snr", "signal_energy", "noise_energy", "toa_us", "hd_ant_flag",
             "sc_corr_re", "sc_corr_im", "cs_corr_ratio_db", "n_ant_ports", "n_syms", "n_repetitions",
             "comb_size", "comb_offset", "start_sym", "cyclic_shift", "frequency_position",
             "frequency_shift", "frequency_hopping", "resource_type", "t_srs", "t_offset", "usage",
             "n_valid_prg", "prg_size", "n_prb_grps", "srs_hest_size", "srs_rb_snr_size", "sequence_id",
             "config_idx", "bandwidth_idx", "group_seq_hopping", "start_prg", "start_valid_prg")
assert SLOT_FMT.size == 32 and UE_FMT.size == 74
assert len(SLOT_FIELDS) == len(SLOT_FMT.unpack(bytes(32))) and len(UE_FIELDS) == len(UE_FMT.unpack(bytes(74)))

GRID_PRB = 273
GRID_SC = 12 * GRID_PRB          # 3276 subcarriers, 100 MHz at 30 kHz SCS

# TS 38.211 Table 6.4.1.4.3-1, column B_SRS = 0: C_SRS -> m_SRS,0 (PRB)
M_SRS_B0 = (4, 8, 12, 16, 16, 20, 24, 24, 28, 32, 36, 40, 48, 48, 52, 56, 60, 64, 72, 72, 76, 80, 88,
            96, 96, 104, 112, 120, 120, 120, 128, 128, 128, 132, 136, 144, 144, 144, 144, 152, 160,
            160, 160, 168, 176, 184, 192, 192, 192, 192, 208, 216, 224, 240, 240, 240, 240, 256, 256,
            256, 264, 272, 272, 272)
CS_MAX = {2: 8, 4: 12, 8: 6}     # n_SRS^cs,max per comb size, TS 38.211 6.4.1.4.2


def sdk_available() -> bool:
    """True when NVIDIA's ``aerial-isac`` SDK is importable (optional)."""
    try:
        import aerial_isac.pipeline.e3_trace  # noqa: F401
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- SRS pilot
def _largest_prime_below(n: int) -> int:
    for c in range(n - 1, 2, -1):
        if all(c % p for p in range(2, int(c ** 0.5) + 1)):
            return c
    return 2


def srs_pilot(config_idx: int = 61, sequence_id: int = 40, comb_size: int = 2, comb_offset: int = 0,
              cyclic_shift: int = 0, band_start_sc: int = 0, grid_sc: int = GRID_SC):
    """SRS low-PAPR Zadoff-Chu pilot of TS 38.211 6.4.1.4.2 (no group/sequence hopping).

    Returns ``(x, tones)``: unit-modulus pilot symbols and the subcarrier index of each.
    Least-squares channel estimate at the pilot tones is ``H = Y[tones] * conj(x)``.
    """
    m_sc = M_SRS_B0[int(config_idx)] * 12 // int(comb_size)
    if m_sc < 36:
        raise ValueError("short SRS sequences (M_sc < 36) are not supported")
    n_zc = _largest_prime_below(m_sc)
    u = int(sequence_id) % 30
    q = int(np.floor(n_zc * (u + 1) / 31 + 0.5))
    m = np.arange(m_sc)
    k = m % n_zc
    x = np.exp(-1j * np.pi * q * k * (k + 1) / n_zc)
    if cyclic_shift:
        x = x * np.exp(2j * np.pi * cyclic_shift / CS_MAX[int(comb_size)] * m)
    tones = int(band_start_sc) + int(comb_offset) + int(comb_size) * m
    keep = tones < grid_sc
    return x[keep].astype(np.complex64), tones[keep].astype(np.int64)


# --------------------------------------------------------------------------- IQ blob
def pack_iq(grid: np.ndarray) -> bytes:
    """Complex ``[n_rx, n_sym, n_sc]`` grid -> fp16 interleaved I/Q, subcarrier fastest."""
    g = np.ascontiguousarray(grid, dtype=np.complex64).reshape(-1)
    out = np.empty(2 * g.size, np.float16)
    out[0::2], out[1::2] = g.real, g.imag
    return out.tobytes()


def unpack_iq(buf, n_rx: int, n_sym: int, n_sc: int = GRID_SC) -> np.ndarray:
    """Inverse of :func:`pack_iq`; returns complex64 ``[n_rx, n_sym, n_sc]``."""
    v = np.frombuffer(memoryview(buf), dtype=np.float16).astype(np.float32)
    if v.size != 2 * n_rx * n_sym * n_sc:
        raise ValueError(f"IQ blob holds {v.size} fp16 values, expected {2 * n_rx * n_sym * n_sc}")
    return (v[0::2] + 1j * v[1::2]).astype(np.complex64).reshape(n_rx, n_sym, n_sc)


# --------------------------------------------------------------------------- records
@dataclass
class SrsRecord:
    """One SRS record (one cell-slot) of a trace. The IQ grid is read lazily."""

    slot: dict
    ues: list
    iq_offset: int
    iq_len: int
    _buf: object = field(default=None, repr=False)

    @property
    def time_s(self) -> float:
        return self.slot["timestamp_tai_ns"] * 1e-9

    @property
    def n_sym(self) -> int:
        n_rx = self.slot["n_rx_ant_srs"]
        return self.iq_len // (4 * n_rx * GRID_SC) if n_rx else 0

    def grid(self) -> np.ndarray:
        return unpack_iq(self._buf[self.iq_offset:self.iq_offset + self.iq_len],
                         self.slot["n_rx_ant_srs"], self.n_sym)


def _parse_srs(buf, off: int, end: int) -> SrsRecord:
    slot = dict(zip(SLOT_FIELDS, SLOT_FMT.unpack_from(buf, off)))
    off += SLOT_FMT.size
    ues = []
    for _ in range(slot["n_srs_ue"]):
        ues.append(dict(zip(UE_FIELDS, UE_FMT.unpack_from(buf, off))))
        off += UE_FMT.size
    (iq_len,) = BLOB_HDR.unpack_from(buf, off)
    off += BLOB_HDR.size
    if off + iq_len > end:
        raise ValueError("SRS record overruns its payload")
    return SrsRecord(slot, ues, off, iq_len, buf)


class E3Trace:
    """Memory-mapped reader of the SRS records of an E3 replay trace (v1.2.0)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fh = open(self.path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        magic, self.version, self.shm_layout, _ = FILE_HDR.unpack_from(self._mm, 0)
        if magic != MAGIC:
            raise ValueError(f"{self.path}: not an E3 replay trace")
        if self.version != VERSION_1_2:
            raise ValueError(f"{self.path}: trace version 0x{self.version:06x}; this reader handles v1.2.0")
        self._index = []          # (payload offset, payload end) of SRS records
        off = FILE_HDR.size
        n = len(self._mm)
        while off + REC_HDR.size <= n:
            tag, _, plen = REC_HDR.unpack_from(self._mm, off)
            off += REC_HDR.size
            if off + plen > n:
                raise ValueError(f"{self.path}: truncated record at byte {off}")
            if tag == TAG_SRS:
                self._index.append((off, off + plen))
            off += plen

    def __len__(self) -> int:
        return len(self._index)

    def __iter__(self) -> Iterator[SrsRecord]:
        for a, b in self._index:
            yield _parse_srs(self._mm, a, b)

    def record(self, i: int) -> SrsRecord:
        a, b = self._index[i]
        return _parse_srs(self._mm, a, b)

    def rntis(self) -> list[int]:
        seen = []
        for r in self:
            for u in r.ues:
                if u["rnti"] not in seen:
                    seen.append(u["rnti"])
        return seen

    def read_csi(self, rnti: int | None = None, start: int = 0, stop: int | None = None,
                 band_start_sc: int = 0):
        """Least-squares comb CSI of one UE.

        Returns ``(H, t_s, toa_us, ue_cfg)`` with ``H`` complex64 ``[n_rx, n_slots, n_tones]``
        (antenna, slot, tone, the same axis order as the SDK's ``read_csi``), slot times from
        the TAI clock, the receiver's time-of-arrival per slot and the UE's SRS configuration.
        """
        rows, times, toas, cfg, pilot = [], [], [], None, None
        k = 0
        for rec in self:
            ue = next((u for u in rec.ues if rnti is None or u["rnti"] == rnti), None)
            if ue is None:
                continue
            if k < start:
                k += 1
                continue
            if stop is not None and k >= stop:
                break
            k += 1
            if pilot is None:
                cfg = ue
                pilot = srs_pilot(ue["config_idx"], ue["sequence_id"], ue["comb_size"], ue["comb_offset"],
                                  ue["cyclic_shift"], band_start_sc)
            x, tones = pilot
            g = rec.grid()
            sym = int(ue["start_sym"]) - int(rec.slot["srs_cell_start_sym"])
            if not 0 <= sym < g.shape[1]:
                sym = int(np.argmax((np.abs(g) ** 2).sum(axis=(0, 2))))
            rows.append(g[:, sym, tones] * np.conj(x)[None, :])
            times.append(rec.time_s)
            toas.append(ue["toa_us"])
        if not rows:
            raise ValueError("no SRS records for that UE")
        H = np.stack(rows, axis=1)
        return H, np.asarray(times), np.asarray(toas, np.float32), cfg

    def close(self):
        self._mm.close()
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# --------------------------------------------------------------------------- writer
def ue_defaults(**kw) -> dict:
    """SrsUeMetrics with the dataset's SRS configuration (comb 2, C_SRS 61, n_ID 40)."""
    u = {f: 0 for f in UE_FIELDS}
    u.update(rnti=0x4601, wideband_snr=30.0, n_ant_ports=1, n_syms=1, n_repetitions=1, comb_size=2,
             resource_type=2, t_srs=5, n_valid_prg=272, prg_size=1, n_prb_grps=272, sequence_id=40,
             config_idx=61)
    u.update(kw)
    return u


def write_trace(path: str | Path, H: np.ndarray, slot_rate_hz: float = 400.0, *, ue: dict | None = None,
                n_sym_buf: int = 6, scs_hz: float = 30e3, t0_ns: int = 1_000_000_000,
                toa_us: np.ndarray | None = None) -> int:
    """Write one UE's comb CSI ``H [n_rx, n_slots, n_tones]`` as an E3 replay trace.

    The CSI is modulated onto the SRS pilot of ``ue`` and placed on the UE's SRS symbol of a
    ``[n_rx, n_sym_buf, 3276]`` grid, so :meth:`E3Trace.read_csi` (or the NVIDIA SDK, or the E3
    agent replaying into a dApp) recovers it. Returns the number of records written.
    """
    ue = ue_defaults(**(ue or {}))
    x, tones = srs_pilot(ue["config_idx"], ue["sequence_id"], ue["comb_size"], ue["comb_offset"],
                         ue["cyclic_shift"])
    n_rx, n_slots, n_tones = H.shape
    if n_tones != tones.size:
        raise ValueError(f"H has {n_tones} tones, the SRS configuration has {tones.size}")
    slots_per_frame = int(round(10 * scs_hz / 15e3))        # 20 slots per 10 ms frame at 30 kHz
    stride = max(1, int(round(slots_per_frame * 100 / slot_rate_hz)))
    dt_ns = int(round(1e9 / slot_rate_hz))
    sym = min(int(ue["start_sym"]), n_sym_buf - 1)
    with open(path, "wb") as f:
        f.write(FILE_HDR.pack(MAGIC, VERSION_1_2, SHM_LAYOUT_VERSION, 0))
        for s in range(n_slots):
            grid = np.zeros((n_rx, n_sym_buf, GRID_SC), np.complex64)
            grid[:, sym, tones] = H[:, s, :] * x[None, :]
            iq = pack_iq(grid)
            abs_slot = s * stride
            ts = t0_ns + s * dt_ns
            slot = dict(timestamp_ns=ts, timestamp_tai_ns=ts, sfn=(abs_slot // slots_per_frame) % 1024,
                        slot=abs_slot % slots_per_frame, cell_id=0, n_cells=1, n_rx_ant_srs=n_rx,
                        srs_cell_start_sym=0, srs_cell_n_srs_sym=n_sym_buf, n_srs_ue=1, n_prb_ul_bwp=GRID_PRB)
            u = dict(ue, start_sym=sym, srs_hest_size=0, srs_rb_snr_size=0)
            if toa_us is not None:
                u["toa_us"] = float(toa_us[s])
            body = (SLOT_FMT.pack(*(slot[k] for k in SLOT_FIELDS)) + UE_FMT.pack(*(u[k] for k in UE_FIELDS))
                    + BLOB_HDR.pack(len(iq)) + iq + BLOB_HDR.pack(0) + BLOB_HDR.pack(0))
            f.write(REC_HDR.pack(TAG_SRS, 0, len(body)))
            f.write(body)
    return n_slots


# --------------------------------------------------------------------------- network.json
@dataclass
class SrsLinkGeometry:
    """One SRS link of an SDK ``network.json``: a UE transmitter heard by a gNB array."""

    tx: str
    rx: str
    tx_pos: np.ndarray
    rx_pos: np.ndarray
    carrier_hz: float
    n_rows: int
    n_cols: int
    dh_m: float
    dv_m: float
    yaw_deg: float
    n_slots: int

    @property
    def baseline_m(self) -> float:
        return float(np.linalg.norm(self.tx_pos - self.rx_pos))


def load_network(path: str | Path) -> tuple[list[SrsLinkGeometry], dict]:
    """Read the links of an aerial-isac-sdk ``network.json`` (also shipped with the dataset runs).

    Returns the link geometries and the ``nr`` numerology block (slot rate, SCS, PRB).
    """
    d = json.loads(Path(path).read_text())
    nodes = {n["name"]: n for n in d.get("nodes", [])}
    nr = {"n_prb": 273, "subcarrier_spacing_hz": 30e3, "slot_rate_hz": 400.0}
    nr.update(d.get("nr", {}))
    links = []
    for ln in d.get("links", []):
        tx, rx = nodes[ln["tx"]], nodes[ln["rx"]]
        arr = rx.get("array", {})
        ypr = rx.get("pose", {}).get("yaw_pitch_roll_deg", [0.0, 0.0, 0.0])
        fc = ln.get("carrier_frequency_hz") or 1e9 * ln.get("carrier_frequency_ghz", 3.75)
        links.append(SrsLinkGeometry(
            ln["tx"], ln["rx"], np.asarray(tx["pose"]["position"], float), np.asarray(rx["pose"]["position"], float),
            float(fc), int(arr.get("n_rows", 1)), int(arr.get("n_cols", 1)),
            float(arr.get("horizontal_spacing_m", 0.5 * 3e8 / fc)), float(arr.get("vertical_spacing_m", 0.5 * 3e8 / fc)),
            float(ypr[0]), int(ln.get("n_slots", 256))))
    return links, nr


def load_targets(path: str | Path) -> list:
    """Ground-truth trajectories of an SDK world file or the dataset's ``targets.json``.

    Accepts ``{"targets": [{"name", "trajectory": {"time_s", "position"}}]}`` or a bare list
    of such targets. Returns ``[(name, interp)]`` where ``interp(t)`` gives an ``[n, 3]``
    position array (NaN outside the recorded interval).
    """
    d = json.loads(Path(path).read_text())
    items = d.get("targets", d) if isinstance(d, dict) else d
    out = []
    for i, tg in enumerate(items):
        tr = tg.get("trajectory", tg)
        ts = np.asarray(tr["time_s"], float)
        ps = np.asarray(tr["position"], float).reshape(len(ts), 3)

        def interp(t, ts=ts, ps=ps):
            t = np.atleast_1d(np.asarray(t, float))
            o = np.stack([np.interp(t, ts, ps[:, k], left=np.nan, right=np.nan) for k in range(3)], -1)
            return o
        out.append((tg.get("name", f"target_{i}"), interp))
    return out
