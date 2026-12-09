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

import csv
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


# --------------------------------------------------------------------------- UE map
UE_MAP_NAME = "ue_map.csv"
UE_MAP_COLUMNS = ("rnti", "imsi", "t_start", "t_end")


@dataclass(frozen=True)
class Attach:
    """One row of a UE map: an RNTI one UE (IMSI) held from ``t_start_ns`` to ``t_end_ns`` (TAI)."""

    rnti: int
    imsi: str | None
    t_start_ns: int
    t_end_ns: int | None

    def covers(self, tai_ns: int) -> bool:
        return self.t_start_ns <= tai_ns and (self.t_end_ns is None or tai_ns <= self.t_end_ns)


def _sec_to_ns(x: str) -> int:
    whole, _, frac = x.strip().partition(".")
    return int(whole) * 1_000_000_000 + int((frac + "000000000")[:9])


def _ns_to_sec(ns: int, up: bool = False) -> str:
    us = -(-ns // 1000) if up else ns // 1000
    return f"{us // 1_000_000}.{us % 1_000_000:06d}"


@dataclass
class UeMap:
    """Which UE held which RNTI when: the dataset's ``ue_map.csv`` beside each trace.

    A UE that re-attaches gets a new RNTI, so a trace names the same phone by several RNTIs
    over a run; the map ties them back to one IMSI (columns ``rnti`` in hex, ``imsi``,
    ``t_start``, ``t_end`` in TAI seconds, ``t_end`` empty while attached). Same format as the
    NVIDIA SDK's ``UeMap``.
    """

    attaches: list

    @classmethod
    def read(cls, path: str | Path) -> "UeMap":
        text = Path(path).read_text()
        rows = list(csv.DictReader(text[: text.rfind("\n") + 1].splitlines()))
        out = []
        for r in rows:
            out.append(Attach(int(r["rnti"], 16), r.get("imsi") or None, _sec_to_ns(r["t_start"]),
                              _sec_to_ns(r["t_end"]) if r.get("t_end") else None))
        return cls(out)

    def write(self, path: str | Path) -> None:
        with open(path, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(UE_MAP_COLUMNS)
            for a in self.attaches:
                w.writerow([f"{a.rnti:x}", a.imsi or "", _ns_to_sec(a.t_start_ns),
                            "" if a.t_end_ns is None else _ns_to_sec(a.t_end_ns, up=True)])

    def imsi_at(self, rnti: int, tai_ns: int) -> str | None:
        best = None
        for a in self.attaches:
            if a.rnti == rnti and a.covers(tai_ns) and (best is None or a.t_start_ns > best.t_start_ns):
                best = a
        return None if best is None else best.imsi


class E3Trace:
    """Memory-mapped reader of the SRS records of an E3 replay trace (v1.2.0).

    ``ue_map``: path of a ``ue_map.csv``, or ``"auto"`` (default) to load the one beside the trace
    if present. With a map, :meth:`read_csi` and :meth:`ues` can name a UE by IMSI.
    """

    def __init__(self, path: str | Path, ue_map: str | Path | None = "auto"):
        self.path = Path(path)
        if ue_map == "auto":
            cand = self.path.parent / UE_MAP_NAME
            ue_map = cand if cand.exists() else None
        self.ue_map = UeMap.read(ue_map) if ue_map else None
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

    def _imsi(self, rnti: int, tai_ns: int) -> str | None:
        return self.ue_map.imsi_at(rnti, tai_ns) if self.ue_map else None

    def ues(self) -> list[dict]:
        """One entry per UE (by IMSI when a UE map is loaded, else by RNTI): its identity, RNTIs,
        record count, time span and SRS symbol / comb offset."""
        out = {}
        for r in self:
            tai = r.slot["timestamp_tai_ns"]
            for u in r.ues:
                imsi = self._imsi(u["rnti"], tai)
                key = imsi or f"rnti:{u['rnti']:x}"
                e = out.setdefault(key, {"id": key, "imsi": imsi, "rntis": [], "n_records": 0,
                                         "t0_s": r.time_s, "t1_s": r.time_s,
                                         "start_sym": u["start_sym"], "comb_offset": u["comb_offset"]})
                if u["rnti"] not in e["rntis"]:
                    e["rntis"].append(u["rnti"])
                e["n_records"] += 1
                e["t1_s"] = r.time_s
        return list(out.values())

    def read_csi(self, rnti: int | None = None, start: int = 0, stop: int | None = None,
                 band_start_sc: int = 0, imsi: str | None = None):
        """Least-squares comb CSI of one UE.

        Select the UE by ``rnti`` or, with a UE map, by ``imsi`` (follows the UE across re-attaches).
        Returns ``(H, t_s, toa_us, ue_cfg)`` with ``H`` complex64 ``[n_rx, n_slots, n_tones]``
        (antenna, slot, tone, the same axis order as the SDK's ``read_csi``), slot times from
        the TAI clock, the receiver's time-of-arrival per slot and the UE's SRS configuration.
        """
        rows, times, toas, cfg, pilot = [], [], [], None, None
        k = 0
        for rec in self:
            if imsi is not None:
                tai = rec.slot["timestamp_tai_ns"]
                ue = next((u for u in rec.ues if self._imsi(u["rnti"], tai) == imsi), None)
            else:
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
    ue["start_sym"] = min(int(ue["start_sym"]), n_sym_buf - 1)
    return write_trace_multi(path, [H], [ue], slot_rate_hz, scs_hz=scs_hz, t0_ns=t0_ns,
                             toa_us=None if toa_us is None else [toa_us], cell_start_sym=0, n_sym_buf=n_sym_buf)


def write_trace_multi(path: str | Path, H_list: list, ues: list, slot_rate_hz: float = 400.0, *,
                      scs_hz: float = 30e3, t0_ns: int = 1_000_000_000, toa_us: list | None = None,
                      cell_start_sym: int | None = None, n_sym_buf: int | None = None,
                      n_slots_hint: int | None = None) -> int:
    """Write several UEs' comb CSI as one cell's E3 replay trace, every UE in every record.

    ``H_list[k]`` is UE k's CSI ``[n_rx, n_slots, n_tones]``; ``ues[k]`` its SrsUeMetrics
    overrides (``rnti``, ``start_sym``, ``comb_offset``, ``cyclic_shift`` ...). UEs on different
    SRS symbols, comb offsets or cyclic shifts are superimposed on one cell grid
    ``[n_rx, n_sym, 3276]`` spanning ``cell_start_sym`` onwards, as the gNB's front-haul carries
    them and as the dataset's Scene B runs (four UEs) are recorded. ``H_list`` may also be a
    callable ``f(slot) -> [csi [n_rx, n_tones] per UE]`` with ``n_slots_hint`` slots, so a long
    capture is generated and written slot by slot without holding it in memory.
    """
    ues = [ue_defaults(**u) for u in ues]
    if callable(H_list):                       # streaming: H_list(s) -> [ [n_rx, n_tones] per UE ]
        slot_csi, n_rx, n_slots = H_list, None, int(n_slots_hint)
    else:
        n_rx, n_slots, _ = H_list[0].shape
        slot_csi = lambda s: [H[:, s, :] for H in H_list]
    syms = [int(u["start_sym"]) for u in ues]
    c0 = min(syms) if cell_start_sym is None else int(cell_start_sym)
    nsym = (max(syms) - c0 + 1) if n_sym_buf is None else int(n_sym_buf)
    pilots = [srs_pilot(u["config_idx"], u["sequence_id"], u["comb_size"], u["comb_offset"], u["cyclic_shift"])
              for u in ues]
    if not callable(H_list):
        for H, (x, tones) in zip(H_list, pilots):
            if H.shape != (n_rx, n_slots, tones.size):
                raise ValueError(f"CSI shape {H.shape} does not match the SRS configuration ({tones.size} tones)")
    slots_per_frame = int(round(10 * scs_hz / 15e3))        # 20 slots per 10 ms frame at 30 kHz
    stride = max(1, int(round(slots_per_frame * 100 / slot_rate_hz)))
    dt_ns = int(round(1e9 / slot_rate_hz))
    with open(path, "wb") as f:
        f.write(FILE_HDR.pack(MAGIC, VERSION_1_2, SHM_LAYOUT_VERSION, 0))
        for s in range(n_slots):
            hs = slot_csi(s)
            n_rx = hs[0].shape[0]
            grid = np.zeros((n_rx, nsym, GRID_SC), np.complex64)
            for h, u, (x, tones) in zip(hs, ues, pilots):
                grid[:, int(u["start_sym"]) - c0, tones] += h * x[None, :]
            iq = pack_iq(grid)
            abs_slot = s * stride
            ts = t0_ns + s * dt_ns
            slot = dict(timestamp_ns=ts, timestamp_tai_ns=ts, sfn=(abs_slot // slots_per_frame) % 1024,
                        slot=abs_slot % slots_per_frame, cell_id=0, n_cells=1, n_rx_ant_srs=n_rx,
                        srs_cell_start_sym=c0, srs_cell_n_srs_sym=nsym, n_srs_ue=len(ues), n_prb_ul_bwp=GRID_PRB)
            body = SLOT_FMT.pack(*(slot[k] for k in SLOT_FIELDS))
            for k, u in enumerate(ues):
                uu = dict(u, srs_hest_size=0, srs_rb_snr_size=0)
                if toa_us is not None:
                    uu["toa_us"] = float(toa_us[k][s])
                body += UE_FMT.pack(*(uu[f] for f in UE_FIELDS))
            body += BLOB_HDR.pack(len(iq)) + iq + b"".join(BLOB_HDR.pack(0) * 2 for _ in ues)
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
    imsi: str | None = None          # the UE's IMSI, which ties a capture's UE to this link
    srs_sym: int | None = None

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
            float(ypr[0]), int(ln.get("n_slots", 256)),
            tx.get("imsi") or rx.get("imsi"), (ln.get("srs") or {}).get("sym_idx")))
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
