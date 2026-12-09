"""O-RAN 7.2x U-plane: packet generator, reference parser, batched (GPU-ready) parser, SRS extraction.

This is the receive side a sensing processor needs when it takes fronthaul straight into the GPU
instead of from the L1's data lake: Ethernet frames carrying eCPRI IQ-data messages, each with an
O-RAN application header and one or more U-plane data sections of PRBs compressed with block
floating point (BFP).

Packet layout used here (O-RAN.WG4.CUS U-plane, eCPRI message type 0, dynamic compression header)::

    Ethernet  dst(6) src(6) [VLAN 0x8100 tci(2)] ethertype 0xAEFE
    eCPRI     revision(4)|reserved(3)|C(1)  msg_type(8)=0  payload_size(16)
              ecpriPcid(16) = eAxC id       ecpriSeqid(16) = seq(8)|E(1)|subseq(7)
    O-RAN     dataDirection(1)|payloadVersion(3)|filterIndex(4)  frameId(8)
              subframeId(4)|slotId(6)|symbolId(6)
    section   sectionId(12)|rb(1)|symInc(1)|startPrbu(10)  numPrbu(8)
              udCompHdr: udIqWidth(4)|udCompMeth(4)   reserved(8)
              numPrbu x [ udCompParam: reserved(4)|exponent(4) ,  24 x udIqWidth bits big-endian ]

BFP (udCompMeth = 1): per PRB, 12 subcarriers x (I, Q) share one exponent ``e``; each value is
stored as a ``udIqWidth``-bit two's-complement mantissa ``m = v >> e`` and restored as ``m << e``.
``udIqWidth`` 16 means 16 bits (field value 0). ``udCompMeth`` 0 is uncompressed 16-bit.

Two parsers are provided and must agree bit for bit:

* :func:`parse_packet_reference` walks one packet field by field in plain Python/NumPy;
* :func:`parse_batch` decodes a batch of same-shaped packets with array operations only
  (``xp.unpackbits``, shifts, reshapes), so it runs unchanged on CuPy.

:func:`extract_srs` turns the decoded resource grid into the ``[n_rx, n_srs_sym, 3276]`` complex
grid that :mod:`droneisac.e3trace` and :class:`droneisac.dapp_core.SrsDappCore` consume.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ETHERTYPE_ECPRI = 0xAEFE
ETHERTYPE_VLAN = 0x8100
ECPRI_IQ_DATA = 0
N_SC_PRB = 12
COMP_NONE, COMP_BFP = 0, 1

ETH_HDR = struct.Struct(">6s6sH")
VLAN_TAG = struct.Struct(">HH")
ECPRI_HDR = struct.Struct(">BBHHH")      # rev/C, msg type, payload size, pcid (eAxC), seqid
ORAN_HDR = struct.Struct(">BBH")         # dir|ver|filter, frameId, subframe|slot|symbol


# --------------------------------------------------------------------------- BFP
def bfp_compress(v: np.ndarray, iq_width: int):
    """int16 values ``[..., 24]`` per PRB -> (exponent ``[...]``, mantissa ``[..., 24]``).

    The exponent is the smallest shift that makes every value of the PRB fit in ``iq_width`` signed
    bits; mantissas are arithmetic right shifts (truncation toward minus infinity)."""
    v = np.asarray(v, np.int32)
    if iq_width >= 16:
        return np.zeros(v.shape[:-1], np.uint8), v.astype(np.int32)
    lo, hi = -(1 << (iq_width - 1)), (1 << (iq_width - 1)) - 1
    vmax = v.max(axis=-1)
    vmin = v.min(axis=-1)
    e = np.zeros(v.shape[:-1], np.int32)
    for s in range(16):
        need = ((vmax >> e) > hi) | ((vmin >> e) < lo)
        if not need.any():
            break
        e = e + need
    return e.astype(np.uint8), (v >> e[..., None]).astype(np.int32)


def bfp_decompress(e, m, xp=np):
    return (m.astype(xp.int32) << e.astype(xp.int32)[..., None]).astype(xp.int32)


def _pack_bits(m: np.ndarray, w: int) -> np.ndarray:
    """Signed mantissas ``[..., n]`` -> big-endian packed bytes ``[..., n*w/8]``."""
    u = (m.astype(np.int64) & ((1 << w) - 1)).astype(np.uint32)
    bits = ((u[..., None] >> np.arange(w - 1, -1, -1, dtype=np.uint32)) & 1).astype(np.uint8)
    return np.packbits(bits.reshape(*m.shape[:-1], m.shape[-1] * w), axis=-1)


def _unpack_bits(b, n: int, w: int, xp=np):
    """Big-endian packed bytes ``[..., n*w/8]`` -> signed int32 ``[..., n]``.

    Each ``w``-bit field (``w`` <= 16) lies within three consecutive bytes, so value ``k`` is a
    24-bit window starting at byte ``k*w // 8`` shifted right by ``24 - (k*w % 8) - w``: three
    gathers, a shift and a mask per value, no per-bit work."""
    k = np.arange(n)
    start = (k * w) // 8
    shift = 24 - (k * w) % 8 - w
    pad = xp.zeros(b.shape[:-1] + (2,), b.dtype)
    bb = xp.concatenate([b, pad], axis=-1).astype(xp.int32)
    i0 = xp.asarray(start)
    win = (bb[..., i0] << 16) | (bb[..., i0 + 1] << 8) | bb[..., i0 + 2]
    u = (win >> xp.asarray(shift, dtype=xp.int32)) & ((1 << w) - 1)
    return u - ((u >> (w - 1)) & 1) * (1 << w)


# --------------------------------------------------------------------------- generator
@dataclass
class UPlaneCfg:
    iq_width: int = 9                 # 9, 12, 14 or 16 (16 = uncompressed)
    comp_meth: int = COMP_BFP
    max_prb_per_packet: int = 136     # 273 PRB in 3 messages per symbol; each fits a 9000-byte jumbo frame
    vlan: int | None = 2
    dst: bytes = bytes.fromhex("020000000001")
    src: bytes = bytes.fromhex("020000000002")

    def prb_bytes(self) -> int:
        w = 16 if self.iq_width >= 16 else self.iq_width
        return 3 * w + (1 if self.comp_meth == COMP_BFP else 0)


def _ud_comp_hdr(cfg: UPlaneCfg) -> int:
    w = 0 if cfg.iq_width >= 16 else cfg.iq_width
    return (w << 4) | cfg.comp_meth


def grid_to_int16(grid: np.ndarray, full_scale: float) -> np.ndarray:
    """Complex grid -> int16 I/Q pairs ``[..., n_sc, 2]`` with ``full_scale`` mapped to 32767."""
    x = np.asarray(grid) / full_scale * 32767.0
    out = np.empty(x.shape + (2,), np.int16)
    out[..., 0] = np.clip(np.round(x.real), -32768, 32767)
    out[..., 1] = np.clip(np.round(x.imag), -32768, 32767)
    return out


def make_packets(iq16: np.ndarray, frame: int, subframe: int, slot: int, cfg: UPlaneCfg,
                 eaxc_ids=None, seq0: int = 0, symbols=None) -> list[bytes]:
    """int16 grid ``[n_ant, 14, n_sc, 2]`` of one slot -> list of Ethernet frames.

    One U-plane message per (antenna, symbol, PRB chunk); ``symbols`` limits which OFDM symbols
    are sent (an RU set to forward SRS symbols only, for example)."""
    n_ant, n_sym, n_sc, _ = iq16.shape
    n_prb = n_sc // N_SC_PRB
    eaxc_ids = list(range(n_ant)) if eaxc_ids is None else list(eaxc_ids)
    symbols = range(n_sym) if symbols is None else symbols
    out, seq = [], seq0
    w = 16 if cfg.iq_width >= 16 else cfg.iq_width
    for a in range(n_ant):
        for s in symbols:
            prbs = iq16[a, s, :n_prb * N_SC_PRB].reshape(n_prb, 2 * N_SC_PRB).astype(np.int32)
            for p0 in range(0, n_prb, cfg.max_prb_per_packet):
                p1 = min(n_prb, p0 + cfg.max_prb_per_packet)
                blk = prbs[p0:p1]
                if cfg.comp_meth == COMP_BFP:
                    e, m = bfp_compress(blk, w)
                    body = np.concatenate([e[:, None].astype(np.uint8), _pack_bits(m, w)], axis=1).tobytes()
                else:
                    body = blk.astype(">i2").tobytes()
                n = p1 - p0
                sec = struct.pack(">HB", ((p0 // cfg.max_prb_per_packet) & 0xFFF) << 4 | ((p0 >> 8) & 0x3),
                                  p0 & 0xFF) + struct.pack(">BBB", n & 0xFF, _ud_comp_hdr(cfg), 0)
                oran = ORAN_HDR.pack((0 << 7) | (1 << 4) | 0, frame & 0xFF,
                                     ((subframe & 0xF) << 12) | ((slot & 0x3F) << 6) | (s & 0x3F))
                payload = oran + sec + body
                ecpri = ECPRI_HDR.pack(0x10, ECPRI_IQ_DATA, len(payload) + 4, eaxc_ids[a] & 0xFFFF,
                                       ((seq & 0xFF) << 8) | 0x80)
                eth = ETH_HDR.pack(cfg.dst, cfg.src, ETHERTYPE_VLAN if cfg.vlan is not None else ETHERTYPE_ECPRI)
                if cfg.vlan is not None:
                    eth += VLAN_TAG.pack(cfg.vlan & 0xFFF, ETHERTYPE_ECPRI)
                out.append(eth + ecpri + payload)
                seq += 1
    return out


# --------------------------------------------------------------------------- reference parser
@dataclass
class Section:
    eaxc: int
    seq: int
    frame: int
    subframe: int
    slot: int
    symbol: int
    section_id: int
    start_prb: int
    num_prb: int
    iq_width: int
    comp_meth: int
    exponents: np.ndarray            # [num_prb] uint8
    iq: np.ndarray                   # [num_prb, 12, 2] int32 (decompressed)


def _l2_offset(pkt: bytes) -> int:
    _, _, et = ETH_HDR.unpack_from(pkt, 0)
    off = ETH_HDR.size
    while et == ETHERTYPE_VLAN:
        _, et = VLAN_TAG.unpack_from(pkt, off)
        off += VLAN_TAG.size
    if et != ETHERTYPE_ECPRI:
        raise ValueError(f"not an eCPRI frame (ethertype 0x{et:04x})")
    return off


def parse_packet_reference(pkt: bytes) -> list[Section]:
    """Walk one Ethernet frame field by field (the readable reference)."""
    off = _l2_offset(pkt)
    rev_c, mtype, psize, pcid, seqid = ECPRI_HDR.unpack_from(pkt, off)
    if mtype != ECPRI_IQ_DATA:
        raise ValueError(f"eCPRI message type {mtype} is not IQ data")
    off += ECPRI_HDR.size
    end = off - 4 + psize
    b0, frame, sss = ORAN_HDR.unpack_from(pkt, off)
    off += ORAN_HDR.size
    subframe, slot, symbol = sss >> 12, (sss >> 6) & 0x3F, sss & 0x3F
    out = []
    while off < end:
        hi, lo, nprb, comp, _ = struct.unpack_from(">HBBBB", pkt, off)
        off += 6
        section_id = hi >> 4
        start_prb = ((hi & 0x3) << 8) | lo
        w_field, meth = comp >> 4, comp & 0xF
        w = 16 if w_field == 0 else w_field
        exps, vals = [], []
        for _ in range(nprb):
            if meth == COMP_BFP:
                e = pkt[off] & 0x0F
                off += 1
                nbytes = 3 * w
                bits = np.unpackbits(np.frombuffer(pkt, np.uint8, nbytes, off))
                off += nbytes
                m = []
                for k in range(2 * N_SC_PRB):
                    u = 0
                    for bit in bits[k * w:(k + 1) * w]:
                        u = (u << 1) | int(bit)
                    if u >> (w - 1):
                        u -= 1 << w
                    m.append(u << e)
                exps.append(e)
                vals.append(m)
            elif meth == COMP_NONE:
                vals.append(list(np.frombuffer(pkt, ">i2", 2 * N_SC_PRB, off).astype(np.int32)))
                exps.append(0)
                off += 4 * N_SC_PRB
            else:
                raise ValueError(f"udCompMeth {meth} not supported")
        out.append(Section(pcid, seqid >> 8, frame, subframe, slot, symbol, section_id, start_prb, nprb, w, meth,
                           np.asarray(exps, np.uint8), np.asarray(vals, np.int32).reshape(nprb, N_SC_PRB, 2)))
    return out


# --------------------------------------------------------------------------- batched parser
def packet_layout(pkt: bytes) -> tuple:
    """Shape key of a packet: packets with equal keys decode in one :func:`parse_batch` call."""
    off = _l2_offset(pkt)
    _, _, psize, _, _ = ECPRI_HDR.unpack_from(pkt, off)
    sec = off + ECPRI_HDR.size + ORAN_HDR.size
    _, _, nprb, comp, _ = struct.unpack_from(">HBBBB", pkt, sec)
    return (len(pkt), off, nprb, comp)


def batch_buffer(pkts: list[bytes]) -> np.ndarray:
    """Same-layout packets -> ``uint8 [n_pkt, len]``; this is what a NIC ring hands the GPU."""
    return np.frombuffer(b"".join(pkts), np.uint8).reshape(len(pkts), -1)


def parse_batch(buf, l2_off: int, xp=np) -> dict:
    """Decode a batch of same-layout U-plane packets with array operations only.

    ``buf``: ``uint8 [n_pkt, pkt_len]`` on the host (NumPy) or the device (CuPy). Returns header
    fields per packet and ``iq`` as int32 ``[n_pkt, num_prb, 12, 2]`` on the same device."""
    b = buf.astype(xp.int32)
    o = l2_off
    ecpri = {"pcid": (b[:, o + 4] << 8) | b[:, o + 5], "seq": b[:, o + 6]}
    o += ECPRI_HDR.size
    frame = b[:, o + 1]
    sss = (b[:, o + 2] << 8) | b[:, o + 3]
    o += ORAN_HDR.size
    hi = (b[:, o] << 8) | b[:, o + 1]
    nprb = int(buf[0, o + 3])
    comp = int(buf[0, o + 4])
    w_field, meth = comp >> 4, comp & 0xF
    w = 16 if w_field == 0 else w_field
    o += 6
    if meth == COMP_BFP:
        stride = 1 + 3 * w
        body = buf[:, o:o + nprb * stride].reshape(buf.shape[0], nprb, stride)
        e = (body[..., 0] & 0x0F).astype(xp.int32)
        m = _unpack_bits(body[..., 1:], 2 * N_SC_PRB, w, xp)
        iq = (m << e[..., None]).reshape(buf.shape[0], nprb, N_SC_PRB, 2)
    elif meth == COMP_NONE:
        raw = buf[:, o:o + nprb * 4 * N_SC_PRB].reshape(buf.shape[0], nprb * 2 * N_SC_PRB, 2).astype(xp.int32)
        v = (raw[..., 0] << 8) | raw[..., 1]
        iq = (v - ((v >> 15) & 1) * 65536).reshape(buf.shape[0], nprb, N_SC_PRB, 2)
        e = xp.zeros((buf.shape[0], nprb), xp.int32)
    else:
        raise ValueError(f"udCompMeth {meth} not supported")
    return {"eaxc": ecpri["pcid"], "seq": ecpri["seq"], "frame": frame, "subframe": sss >> 12,
            "slot": (sss >> 6) & 0x3F, "symbol": sss & 0x3F, "section_id": hi >> 4,
            "start_prb": ((hi & 0x3) << 8) | b[:, l2_off + ECPRI_HDR.size + ORAN_HDR.size + 2],
            "num_prb": nprb, "iq_width": w, "exponents": e, "iq": iq}


def parse_packets(pkts: list[bytes], xp=np) -> list[dict]:
    """Group packets by layout and decode each group with :func:`parse_batch`."""
    groups: dict = {}
    for i, p in enumerate(pkts):
        groups.setdefault(packet_layout(p), []).append(i)
    out = []
    for key, idx in groups.items():
        buf = xp.asarray(batch_buffer([pkts[i] for i in idx]))
        r = parse_batch(buf, key[1], xp)
        r["index"] = idx
        out.append(r)
    return out


# --------------------------------------------------------------------------- grid + SRS
def assemble_grid(decoded: list[dict], n_ant: int, n_sym: int = 14, n_prb: int = 273, eaxc_ids=None, xp=np):
    """Scatter decoded sections into an int32 grid ``[n_ant, n_sym, n_prb*12, 2]``; returns
    (grid, filled mask ``[n_ant, n_sym, n_prb]``)."""
    eaxc_ids = list(range(n_ant)) if eaxc_ids is None else list(eaxc_ids)
    lut = xp.full(max(eaxc_ids) + 1, -1, xp.int32)
    lut[xp.asarray(eaxc_ids)] = xp.arange(n_ant, dtype=xp.int32)
    grid = xp.zeros((n_ant, n_sym, n_prb, N_SC_PRB, 2), xp.int32)
    filled = xp.zeros((n_ant, n_sym, n_prb), bool)
    for r in decoded:
        a = lut[r["eaxc"]]
        s = r["symbol"]
        prb = r["start_prb"][:, None] + xp.arange(r["num_prb"])[None, :]
        A = xp.broadcast_to(a[:, None], prb.shape)
        S = xp.broadcast_to(s[:, None], prb.shape)
        grid[A, S, prb] = r["iq"]
        filled[A, S, prb] = True
    return grid.reshape(n_ant, n_sym, n_prb * N_SC_PRB, 2), filled


def extract_srs(grid_i32, start_sym: int, n_srs_sym: int, full_scale: float = 1.0, xp=np):
    """int32 grid ``[n_ant, 14, n_sc, 2]`` -> complex64 SRS grid ``[n_ant, n_srs_sym, n_sc]``,
    the layout of :mod:`droneisac.e3trace` and the E3 SRS IQ row (comb tones are picked later,
    per UE, by the despreader)."""
    g = grid_i32[:, start_sym:start_sym + n_srs_sym].astype(xp.float32) * (full_scale / 32767.0)
    return (g[..., 0] + 1j * g[..., 1]).astype(xp.complex64)


# --------------------------------------------------------------------------- pcap (CPU fallback I/O)
PCAP_HDR = struct.Struct("<IHHiIII")
PCAP_REC = struct.Struct("<IIII")


def write_pcap(path, pkts: list[bytes], t0_s: float = 0.0, dt_s: float = 0.0):
    with open(path, "wb") as f:
        f.write(PCAP_HDR.pack(0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for i, p in enumerate(pkts):
            t = t0_s + i * dt_s
            f.write(PCAP_REC.pack(int(t), int((t % 1) * 1e6), len(p), len(p)))
            f.write(p)


def read_pcap(path) -> list[bytes]:
    data = Path(path).read_bytes()
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic != 0xA1B2C3D4:
        raise ValueError("only little-endian microsecond pcap is supported")
    off, out = PCAP_HDR.size, []
    while off + PCAP_REC.size <= len(data):
        _, _, incl, _ = PCAP_REC.unpack_from(data, off)
        off += PCAP_REC.size
        out.append(data[off:off + incl])
        off += incl
    return out


# --------------------------------------------------------------------------- receive paths
class CpuPacketSource:
    """CPU fallback receive path: a pcap file, or a raw ``AF_PACKET`` socket on Linux (root)."""

    def __init__(self, pcap: str | None = None, iface: str | None = None):
        if (pcap is None) == (iface is None):
            raise ValueError("give exactly one of pcap or iface")
        self.pcap, self.iface = pcap, iface
        self._sock = None

    def batches(self, batch: int = 1024):
        if self.pcap is not None:
            pk = read_pcap(self.pcap)
            for i in range(0, len(pk), batch):
                yield pk[i:i + batch]
            return
        import socket
        self._sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(ETHERTYPE_ECPRI))
        self._sock.bind((self.iface, 0))
        while True:
            yield [self._sock.recv(16384) for _ in range(batch)]


class DocaGpuNetIoSource:
    """Placeholder for the DOCA GPUNetIO receive path (not implemented in this repository).

    The intended design follows NVIDIA's documented GPUNetIO pattern: a ConnectX/BlueField NIC
    steers eCPRI flows (ethertype 0xAEFE, per eAxC) into receive queues whose buffers live in GPU
    memory (GPUDirect RDMA); a persistent CUDA kernel polls the queue, and each completed batch is
    already a device array ``uint8 [n_pkt, pkt_len]`` that :func:`parse_batch` decodes with
    ``xp = cupy`` without a host copy. Building it needs the DOCA SDK, a supported NIC and GPU,
    and root; none is available here, so the class only states the contract."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("DOCA GPUNetIO receive needs the DOCA SDK and a ConnectX/BlueField NIC; "
                                  "use CpuPacketSource, or see docs/HLD.md (fronthaul into the GPU)")


# --------------------------------------------------------------------------- trace -> fronthaul -> dApp
def replay_trace_via_fronthaul(core, trace, cfg: UPlaneCfg | None = None, backoff_db: float = 12.0,
                               max_slots: int | None = None):
    """Send every SRS slot of an E3 trace through the fronthaul path before ``core.ingest``: the
    slot's SRS symbols are scaled by an AGC (full scale ``backoff_db`` above the RMS), packed into
    O-RAN 7.2x U-plane packets, parsed by :func:`parse_packets`, and extracted again with
    :func:`extract_srs`. Returns ``(maps, frames)`` like :func:`droneisac.dapp_core.replay_trace`."""
    import json
    from . import e3trace as E
    from .dapp_core import ue_params_row
    cfg = cfg or UPlaneCfg()
    tr = E.E3Trace(trace, ue_map=None)
    maps, frames = [], []
    for i, rec in enumerate(tr):
        if max_slots is not None and i >= max_slots:
            break
        s = rec.slot
        g = rec.grid()                                           # [n_rx, n_srs_sym, 3276]
        n_rx, n_s, _ = g.shape
        st = int(s["srs_cell_start_sym"])
        full = np.zeros((n_rx, 14, g.shape[-1]), np.complex64)
        full[:, st:st + n_s] = g
        fs = float(np.sqrt(np.mean(np.abs(g) ** 2)) * 10 ** (backoff_db / 20)) or 1.0
        pk = make_packets(grid_to_int16(full, fs), s["sfn"], s["slot"] // 2, s["slot"] % 2, cfg,
                          symbols=range(st, st + n_s))
        grid, _ = assemble_grid(parse_packets(pk), n_rx)
        srs = extract_srs(grid, st, n_s, full_scale=fs)
        raw = np.empty(srs.size * 2, np.float16)
        raw[0::2], raw[1::2] = srs.real.ravel(), srs.imag.ravel()
        rows = np.array([ue_params_row(u, s["cell_id"], st) for u in rec.ues], np.int32)
        toa = np.array([u["toa_us"] for u in rec.ues], np.float32)
        core.ingest(raw.view(np.int16), n_rx, int(s["timestamp_tai_ns"]), rows, toa)
        maps += [(json.loads(bytes(m)), p) for m, p in core.take_results(64)]
        f = core.take_frames()
        if f is not None:
            frames += json.loads(bytes(f))["track_frames"]
    tr.close()
    core.close()
    maps += [(json.loads(bytes(m)), p) for m, p in core.take_results(10 ** 6)]
    f = core.take_frames()
    if f is not None:
        frames += json.loads(bytes(f))["track_frames"]
    return maps, frames
