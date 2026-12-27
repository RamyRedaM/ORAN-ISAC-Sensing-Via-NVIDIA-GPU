"""Uplink sensing from PUSCH channel estimates (Tier 5 item 5.3, Aerial Sense level 2).

The gNB estimates every scheduled UE's uplink channel on the PUSCH DMRS symbols to decode its data. Those
estimates hold the same direct path, clutter and target echoes as an SRS sounding, so the bistatic chain of
:mod:`droneisac.srs_sensing` applies to them, with two differences that this module handles:

* **Two (or more) estimates per slot.** With an additional DMRS position (here symbols 2 and 11 of the slot,
  FAPI ``dmrs_symb_pos`` = 0x0804), each uplink slot gives two channel snapshots 9 symbols (0.32 ms) apart.
  Each DMRS position forms its own 400 Hz sequence; both run through the SRS clutter chain and their maps are
  summed before CFAR. The phase between the two sequences at a peak measures the Doppler over 0.32 ms, which
  is unambiguous to about +-1.5 kHz (+-129 m/s bistatic rate at 3.6 GHz), far beyond the +-200 Hz
  (+-16.5 m/s) of a 400 Hz sequence: it picks the right alias of the folded Doppler (``unfold``).
* **Scheduling.** PUSCH covers the PRBs the scheduler gave the UE, every slot it is scheduled. ``fdma``
  splits the band between the UEs in every uplink slot; ``tdma`` gives each UE the whole band in turn.

On the wire the estimates travel exactly as NVIDIA's Aerial E3 agent carries them: PUSCH records of the E3
replay trace (``TAG_PUSCH``, ``PuschSlotHeader`` 34 B, ``PuschUeMetrics`` 73 B, a ``hest`` blob of float32
complex ``[n_dmrs, n_subcarrier, n_bs_ants, n_layers]`` per UE, indexed by ``h_offset``/``h_size`` in
samples), which the agent replays into its H-estimate shared-memory ring and announces with an
``h_estimates`` reference (:meth:`droneisac.e3_client.E3Client.pusch_slots`).

Like cuPHY, the estimate is formed on the DMRS resource elements (type 1, every other subcarrier) and
interpolated to every subcarrier of the allocation; the sensing chain reads the DMRS subcarriers only, so its
noise samples are independent (60 kHz tone spacing, as SRS comb 2).
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import e3trace as E
from .srs_multistatic import (PANEL_SPACING_M, SCENE_B_GNB, SCENE_B_UES, SCENE_B_YAW_DEG, LinkDetections,
                              MultiUeConfig, MultiUeSrsSensor, scene_b_network, scene_b_targets)
from .srs_sensing import (C, merge_lines, migration_detections, SrsDetection, SrsDetectionConfig, align_to_direct_path, azimuth_ambiguous,
                          bartlett_azimuth, bartlett_elevation, cfar, doppler_band_stop, range_doppler,
                          spatial_null)

SCS_HZ = 30e3
SYMBOL_S = 0.5e-3 / 14                    # one OFDM symbol at 30 kHz SCS, cyclic prefix included
DMRS_SYMBOLS = (2, 11)                    # front-loaded DMRS plus one additional position
TRACE_NAME = "pusch_hest.trace"

# PuschSlotHeader (v1.2.0), 34 bytes; PuschUeMetrics, 73 bytes (NVIDIA replay_format.hpp static_asserts)
PUSCH_SLOT_FMT = struct.Struct("<QQHHHHHHBBHH")
PUSCH_SLOT_FIELDS = ("timestamp_ns", "timestamp_tai_ns", "sfn", "slot", "cell_id", "n_rx_ant", "n_rx_ant_srs",
                     "n_cells", "n_bs_ants", "reserved", "n_ue", "n_prb_ul_bwp")
PUSCH_UE_FMT = struct.Struct("<HBIfffHfBBBHHBBIIHBBHHIIHBHffBB")
PUSCH_UE_FIELDS = ("rnti", "tb_crc_fail", "cb_errors", "rsrp", "noise_var", "sinr", "cb_count", "rssi",
                   "qam_mod_order", "mcs_index", "mcs_table_index", "rb_start", "rb_size", "start_symbol_index",
                   "nr_of_symbols", "tb_size", "pdu_len", "target_code_rate", "new_data_indicator", "n_layers",
                   "layer_offset", "ue_grp_idx", "h_offset", "h_size", "n_subcarriers", "n_dmrs_estimates",
                   "dmrs_symb_pos", "timing_advance", "cfo_hz", "harq_process_id", "rv_index")
assert PUSCH_SLOT_FMT.size == 34 and PUSCH_UE_FMT.size == 73
assert len(PUSCH_UE_FIELDS) == len(PUSCH_UE_FMT.unpack(bytes(73)))
MAX_HEST_SAMPLES_PER_ROW = 273 * 12 * 4 * 4 * 4     # e3::shm::maxHestSamplesPerRow


def dmrs_mask(symbols=DMRS_SYMBOLS) -> int:
    """FAPI ``ulDmrsSymbPos``: bit i set for a DMRS on symbol i."""
    return sum(1 << int(s) for s in symbols)


def dmrs_symbols(mask: int) -> tuple:
    return tuple(i for i in range(14) if mask >> i & 1)


def pusch_ue_defaults(**kw) -> dict:
    u = {f: 0 for f in PUSCH_UE_FIELDS}
    u.update(rnti=0x4601, sinr=25.0, rsrp=-80.0, rssi=-60.0, qam_mod_order=6, mcs_index=16, rb_start=0,
             rb_size=273, start_symbol_index=0, nr_of_symbols=14, tb_size=40000, n_layers=1,
             n_dmrs_estimates=len(DMRS_SYMBOLS), dmrs_symb_pos=dmrs_mask(), new_data_indicator=1)
    u.update(kw)
    return u


# --------------------------------------------------------------------------- trace writer and reader
def write_pusch_trace(path: str | Path, slot_hest, n_slots: int, n_bs_ants: int, slot_rate_hz: float = 400.0, *,
                      t0_ns: int = 1_700_000_000_000_000_000, cell_id: int = 0) -> int:
    """Write PUSCH records with channel estimates in NVIDIA's E3 replay trace format.

    ``slot_hest(s)`` returns, for uplink slot ``s``, a list of ``(ue_metrics_overrides, hest)`` for the UEs
    scheduled in it; ``hest`` is complex ``[n_dmrs, n_subcarrier, n_bs_ants]`` (one layer). The per-UE
    tensors are concatenated into the slot's ``hest`` blob (float32 I/Q, row-major
    ``[n_dmrs, n_subcarrier, n_bs_ants, n_layers]``) with ``h_offset``/``h_size`` in samples.
    """
    slots_per_frame = int(round(10e-3 * SCS_HZ / 15e3 * 1000))          # 20 at 30 kHz
    stride = max(1, int(round(slots_per_frame * 100 / slot_rate_hz)))
    dt_ns = int(round(1e9 / slot_rate_hz))
    n_rec = 0
    with open(path, "wb") as f:
        f.write(E.FILE_HDR.pack(E.MAGIC, E.VERSION_1_2, E.SHM_LAYOUT_VERSION, 0))
        for s in range(n_slots):
            ues = slot_hest(s)
            if not ues:
                continue
            blobs, metrics, off = [], [], 0
            for g, (ov, h) in enumerate(ues):
                h = np.asarray(h, np.complex64)
                n_dmrs, n_sc, n_ant = h.shape
                size = h.size                                        # one layer
                m = pusch_ue_defaults(**ov)
                m.update(h_offset=off, h_size=size, n_subcarriers=n_sc, n_dmrs_estimates=n_dmrs, ue_grp_idx=g,
                         n_layers=1)
                metrics.append(m)
                blobs.append(h.reshape(n_dmrs, n_sc, n_ant, 1).view(np.float32).tobytes())
                off += size
            if off > MAX_HEST_SAMPLES_PER_ROW:
                raise ValueError(f"slot {s}: {off} H-estimate samples exceed the agent's row of "
                                 f"{MAX_HEST_SAMPLES_PER_ROW}")
            abs_slot = s * stride
            ts = t0_ns + s * dt_ns
            hdr = dict(timestamp_ns=ts, timestamp_tai_ns=ts, sfn=(abs_slot // slots_per_frame) % 1024,
                       slot=abs_slot % slots_per_frame, cell_id=cell_id, n_rx_ant=n_bs_ants, n_rx_ant_srs=n_bs_ants,
                       n_cells=1, n_bs_ants=n_bs_ants, reserved=0, n_ue=len(metrics), n_prb_ul_bwp=E.GRID_PRB)
            hest = b"".join(blobs)
            body = PUSCH_SLOT_FMT.pack(*(hdr[k] for k in PUSCH_SLOT_FIELDS))
            body += b"".join(PUSCH_UE_FMT.pack(*(m[k] for k in PUSCH_UE_FIELDS)) for m in metrics)
            body += E.BLOB_HDR.pack(0) + E.BLOB_HDR.pack(len(hest)) + hest     # no FH row; the hest row
            f.write(E.REC_HDR.pack(E.TAG_PUSCH, 0, len(body)))
            f.write(body)
            n_rec += 1
    return n_rec


@dataclass
class PuschRecord:
    tai_ns: int
    header: dict
    ues: list                  # PuschUeMetrics dicts
    hest: np.ndarray           # complex64, the whole slot row


def parse_pusch_record(buf, off: int, end: int) -> PuschRecord:
    hdr = dict(zip(PUSCH_SLOT_FIELDS, PUSCH_SLOT_FMT.unpack_from(buf, off)))
    off += PUSCH_SLOT_FMT.size
    ues = []
    for _ in range(hdr["n_ue"]):
        ues.append(dict(zip(PUSCH_UE_FIELDS, PUSCH_UE_FMT.unpack_from(buf, off))))
        off += PUSCH_UE_FMT.size
    (n_fh,) = E.BLOB_HDR.unpack_from(buf, off)
    off += E.BLOB_HDR.size + n_fh
    (n_h,) = E.BLOB_HDR.unpack_from(buf, off)
    off += E.BLOB_HDR.size
    if off + n_h > end:
        raise ValueError("truncated PUSCH record")
    hest = np.frombuffer(buf, np.float32, n_h // 4, off).view(np.complex64)
    return PuschRecord(int(hdr["timestamp_tai_ns"]), hdr, ues, hest)


def ue_hest(rec_hest: np.ndarray, ue: dict, n_bs_ants: int) -> np.ndarray:
    """One UE's estimate ``[n_dmrs, n_subcarrier, n_bs_ants]`` (layer 0) out of a slot's H-estimate row."""
    o, n = int(ue["h_offset"]), int(ue["h_size"])
    nl = max(int(ue["n_layers"]), 1)
    return rec_hest[o:o + n].reshape(int(ue["n_dmrs_estimates"]), int(ue["n_subcarriers"]), n_bs_ants, nl)[..., 0]


class PuschTrace:
    """Reader of the PUSCH records of an E3 replay trace (the SRS records are skipped)."""

    def __init__(self, path: str | Path, ue_map: str | Path | None = "auto"):
        self.path = Path(path)
        self._buf = memoryview(self.path.read_bytes())
        magic, ver, _shm, _ = E.FILE_HDR.unpack_from(self._buf, 0)
        if magic != E.MAGIC or ver not in (E.VERSION_1_2,):
            raise ValueError(f"{path}: not a v1.2.0 E3 replay trace")
        self._rec = []
        off = E.FILE_HDR.size
        while off + E.REC_HDR.size <= len(self._buf):
            tag, _, n = E.REC_HDR.unpack_from(self._buf, off)
            off += E.REC_HDR.size
            if tag == E.TAG_PUSCH:
                self._rec.append((off, off + n))
            off += n
        if ue_map == "auto":
            ue_map = self.path.with_name(E.UE_MAP_NAME)
        self.ue_map = E.UeMap.read(ue_map) if ue_map is not None and Path(ue_map).exists() else None

    def __len__(self) -> int:
        return len(self._rec)

    def record(self, i: int) -> PuschRecord:
        a, b = self._rec[i]
        return parse_pusch_record(self._buf, a, b)

    def __iter__(self):
        for i in range(len(self)):
            yield self.record(i)

    def rnti_of(self, imsi: str) -> int | None:
        if self.ue_map is None:
            return None
        for at in self.ue_map.attaches:
            if at.imsi == imsi:
                return at.rnti
        return None

    def read_hest(self, rnti: int, start: int = 0, stop: int | None = None):
        """``(Hd [n_dmrs, n_ant, n_slots, n_dmrs_tones], t_ns, meta)`` for one UE: its estimates on the DMRS
        subcarriers (every other subcarrier of the allocation), one column per slot it was scheduled in.
        Slots with a different allocation than the UE's most common one are skipped."""
        return collect_hest(((r.tai_ns, r.ues, r.hest, int(r.header["n_bs_ants"])) for r in self), rnti, start, stop,
                            source=self.path.name)


def collect_hest(slots, rnti: int, start: int = 0, stop: int | None = None, source: str = "slots"):
    """Gather one UE's estimates from ``(tai_ns, ues, hest_row, n_bs_ants)`` slots, from a trace or from the
    E3 agent's shared memory (:class:`droneisac.e3_client.PuschSlot`), into ``(Hd, t_ns, meta)``."""
    rows = []
    for tai, ues, row, n_ant in slots:
        for u in ues:
            if u["rnti"] == rnti:
                rows.append((tai, u, row, n_ant))
    if not rows:
        raise ValueError(f"RNTI {rnti:#x} has no PUSCH in {source}")
    allocs = [(int(u["rb_start"]), int(u["rb_size"]), int(u["dmrs_symb_pos"])) for _, u, _, _ in rows]
    vals, cnt = np.unique(np.array(allocs), axis=0, return_counts=True)
    alloc = tuple(int(v) for v in vals[cnt.argmax()])
    keep = [r for r, a in zip(rows, allocs) if a == alloc][start:stop]
    H = np.stack([ue_hest(row, u, n_ant)[:, ::2, :] for _, u, row, n_ant in keep], axis=0)      # [S, D, K, A]
    t = np.array([tai for tai, _, _, _ in keep], np.int64)
    meta = {"rb_start": alloc[0], "rb_size": alloc[1], "dmrs_symbols": dmrs_symbols(alloc[2]),
            "tone_spacing_hz": 2 * SCS_HZ, "first_tone_hz": alloc[0] * 12 * SCS_HZ}
    return np.ascontiguousarray(H.transpose(1, 3, 0, 2)), t, meta


# --------------------------------------------------------------------------- detection
@dataclass
class PuschDetectionConfig:
    detection: SrsDetectionConfig = field(default_factory=lambda: SrsDetectionConfig(cpi_slots=128, hop_slots=64))
    unfold: bool = True                 # resolve the folded Doppler with the phase between DMRS positions
    max_alias: int = 4                  # |rate| up to (2*4+1) folded windows
    combine: str = "sum"                # "sum": maps of every DMRS position added before CFAR; "first": one only


def detect_pusch(Hd: np.ndarray, t_s: np.ndarray, *, dmrs_dt_s: float, tone_spacing_hz: float, slot_rate_hz: float,
                 wavelength_m: float, cfg: PuschDetectionConfig | None = None, array=(2, 2, 0.145, 0.0),
                 dv_m: float | None = None, keep_maps: bool = False):
    """Run the bistatic chain over consecutive CPIs of one UE's PUSCH estimates.

    ``Hd [n_dmrs, n_ant, n_slots, n_tones]``: one sequence per DMRS position, ``dmrs_dt_s`` apart.
    Returns ``(detections, cpi_times_s, maps)`` like :func:`droneisac.srs_sensing.detect_cpis`; with
    ``unfold`` each detection's rate is the alias the DMRS phase points to, and ``folded`` maps are kept.
    """
    cfg = cfg or PuschDetectionConfig()
    dc = cfg.detection
    D = Hd.shape[0]
    seqs = []
    for d in range(D):
        h = Hd[d]
        if dc.align:
            h, _ = align_to_direct_path(h, tone_spacing_hz, per_chain=dc.align_per_chain,
                                        smooth_slots=dc.align_smooth_slots)
        seqs.append(h)
    n_rows, n_cols, dh, yaw = array
    S = seqs[0].shape[1]
    win = slot_rate_hz                         # Doppler window of one sequence (Hz)
    dets, times, maps = [], [], []
    use = range(D) if cfg.combine == "sum" else range(1)
    if dc.migration not in ("none", "search"):
        raise ValueError(f"migration must be 'none' or 'search', not {dc.migration!r}")
    if dc.migration == "search" and keep_maps:
        raise NotImplementedError("the migration search keeps no single map: use it without keep_maps")
    for s0 in range(0, S - dc.cpi_slots + 1, dc.hop_slots):
        if dc.migration == "search":                                              # Tier 8 item 8.1
            from .range_migration import detect_migrating
            pre = [doppler_band_stop(q[:, s0:s0 + dc.cpi_slots], slot_rate_hz, dc.clutter_band_hz)
                   if dc.clutter_band_hz is not None else q[:, s0:s0 + dc.cpi_slots] for q in (seqs[d] for d in use)]
            nul = [spatial_null(h, seqs[d][:, s0:s0 + dc.cpi_slots].mean(axis=1), dc.spatial_null_rank)
                   for h, d in zip(pre, use)]

            def fold(xa, xb, rate):
                r = unfold_rate(rate, xa, xb, (D - 1) * dmrs_dt_s, wavelength_m, win, cfg.max_alias)
                return int(round((rate - r) / (win * wavelength_m)))
            tc = float(t_s[s0:s0 + dc.cpi_slots].mean())
            times.append(tc)
            dets += migration_detections(detect_migrating(nul, pre, tone_spacing_hz=tone_spacing_hz, slot_rate_hz=slot_rate_hz,
                                                          wavelength_m=wavelength_m, cfg=dc, unfold=fold if cfg.unfold and len(nul) > 1 else None), tc, wavelength_m,
                                         array, dc, dv_m)
            continue
        Xs, Xpre, P = [], [], None
        for d in range(D):
            h = seqs[d][:, s0:s0 + dc.cpi_slots, :]
            static = h.mean(axis=1)
            hb = doppler_band_stop(h, slot_rate_hz, dc.clutter_band_hz) if dc.clutter_band_hz is not None else h
            hn = spatial_null(hb, static, dc.spatial_null_rank)
            Pd, Xn, ax = range_doppler(hn, tone_spacing_hz, slot_rate_hz, wavelength_m, dc)
            Xb = range_doppler(hb, tone_spacing_hz, slot_rate_hz, wavelength_m, dc)[1] if dc.spatial_null_rank else Xn
            Xs.append(Xn)
            Xpre.append(Xb)
            if d in use:
                P = Pd if P is None else P + Pd
        dm = ax.excess_m[1] - ax.excess_m[0]
        dv = abs(ax.rate_mps[1] - ax.rate_mps[0])
        g = (int(np.ceil(dc.guard_mps_m[0] / dv)), int(np.ceil(dc.guard_mps_m[1] / dm)))
        tr = (min(int(np.ceil(dc.train_mps_m[0] / dv)), P.shape[0] // 2 - 1),
              min(int(np.ceil(dc.train_mps_m[1] / dm)), P.shape[1] // 2 - 1))
        notch = np.abs(ax.rate_mps) <= dc.clutter_band_hz * wavelength_m if dc.clutter_band_hz else None
        hit, noise = cfar(P, g, tr, dc.pfa, exclude_rows=notch)
        hit[:, ax.excess_m < dc.min_excess_m] = False
        mx = ndimage.maximum_filter(P, size=(3, 3), mode="nearest")
        cand = sorted(np.argwhere(hit & (P >= mx)), key=lambda ij: -P[ij[0], ij[1]])
        kept = []
        for i, j in cand:
            if all(abs(ax.excess_m[j] - ax.excess_m[jj]) > dc.group_mps_m[1]
                   or abs(ax.rate_mps[i] - ax.rate_mps[ii]) > dc.group_mps_m[0] for ii, jj in kept):
                kept.append((i, j))
        if dc.same_path_floor_db is not None and kept:
            lim = 10 ** (-dc.same_path_floor_db / 10)
            kept = [(i, j) for i, j in kept
                    if not any(abs(ax.excess_m[j] - ax.excess_m[jj]) <= dc.group_mps_m[1] and P[i, j] < lim * P[ii, jj]
                               for ii, jj in kept)]
        md = merge_lines(kept, ax.excess_m, lambda i, j: sum(Xpre[d][:, i, j] for d in use), dc)   # item 6.1
        tc = float(t_s[s0:s0 + dc.cpi_slots].mean())
        times.append(tc)
        for (i, j), lines in md.items():
            rate = float(ax.rate_mps[i])
            if cfg.unfold and D > 1:
                rate = unfold_rate(rate, Xs[0][:, i, j], Xs[-1][:, i, j], (D - 1) * dmrs_dt_s if D > 1 else 0.0,
                                   wavelength_m, win, cfg.max_alias)
            x = sum(Xpre[d][:, i, j] for d in use)
            az = bartlett_azimuth(x, n_rows, n_cols, dh, wavelength_m, yaw) if n_cols > 1 else float("nan")
            det = SrsDetection(tc, float(ax.excess_m[j]), rate, float(10 * np.log10(P[i, j] / max(noise[i, j], 1e-30))),
                               az, azimuth_ambiguous(dh, wavelength_m),
                               md_rates_mps=tuple(float(ax.rate_mps[ii]) for ii, _ in lines),
                               md_rel_db=tuple(float(10 * np.log10(P[ii, jj] / P[i, j])) for ii, jj in lines))
            if dv_m is not None and n_rows > 1:
                det.el_sf = bartlett_elevation(x, n_rows, n_cols, dh, dv_m, wavelength_m)
                det.el_ambiguous = azimuth_ambiguous(dv_m, wavelength_m)
            dets.append(det)
        if keep_maps:
            maps.append((tc, P, ax))
    return dets, times, maps


def unfold_rate(rate_folded: float, xa: np.ndarray, xb: np.ndarray, dt_s: float, wavelength_m: float,
                window_hz: float, max_alias: int) -> float:
    """Pick the alias of a folded bistatic rate that the phase between two DMRS snapshots ``dt_s`` apart
    points to. ``xa``/``xb`` are the antenna vectors of one range-Doppler cell in the two sequences."""
    if dt_s <= 0:
        return rate_folded
    c = np.vdot(xa, xb)                                   # sum_ant conj(xa) * xb
    f_coarse = np.angle(c) / (2 * np.pi * dt_s)           # unambiguous to +-1 / (2 dt)
    f_folded = -rate_folded / wavelength_m
    m = int(np.clip(np.round((f_coarse - f_folded) / window_hz), -max_alias, max_alias))
    return -(f_folded + m * window_hz) * wavelength_m


# --------------------------------------------------------------------------- synthetic capture
@dataclass
class PuschCapture:
    """A Scene B multi-UE uplink capture carried by PUSCH channel estimates instead of SRS.

    ``mode``: ``fdma`` (every UE in every uplink slot on its share of the band, ``prb_per_ue`` PRBs),
    ``tdma`` (UEs take turns, each with the whole band) or ``full`` (every UE on the whole band in every
    slot: an upper bound, more than a real cell schedules). Impairments as :class:`SyntheticCapture`, drawn
    at every DMRS time: carrier offset, oscillator phase drift, timing-advance jitter per slot, phase drift
    per receive chain, and LS estimation noise on the DMRS subcarriers.
    """

    targets: list = field(default_factory=lambda: scene_b_targets("ground"))
    duration_s: float = 4.8
    slot_rate_hz: float = 400.0          # uplink slots per second (DDDSU at 30 kHz)
    mode: str = "fdma"
    prb_per_ue: int = 68
    dmrs: tuple = DMRS_SYMBOLS
    carrier_hz: float = 3.625e9
    snr_direct_db: float = 40.0          # per DMRS subcarrier, as the SRS capture's per tone
    n_clutter: int = 30
    cfo_hz: tuple = (37.0, -21.0, 12.0, -44.0)
    phase_drift_hz: float = 0.25
    ta_jitter_ns: float = 15.0
    rx_chain_drift_hz: float = 0.1
    seed: int = 11
    array_rows: int = 2
    array_cols: int = 2
    array_dh_m: float | None = None
    array_dv_m: float | None = None

    @property
    def wavelength(self) -> float:
        return C / self.carrier_hz

    def allocation(self, u: int, s: int, n_ue: int):
        """``(rb_start, rb_size)`` of UE ``u`` in uplink slot ``s``, or None when not scheduled."""
        if self.mode == "fdma":
            return (u * self.prb_per_ue, self.prb_per_ue)
        if self.mode == "tdma":
            return (0, E.GRID_PRB) if s % n_ue == u else None
        return (0, E.GRID_PRB)

    def write(self, out_dir: str | Path, imsi_base: str = "00101000000000") -> dict:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(self.seed)
        lam = self.wavelength
        n_slots = int(round(self.duration_s * self.slot_rate_hz))
        gnb = np.asarray(SCENE_B_GNB)
        yaw = np.radians(SCENE_B_YAW_DEG)
        right = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        dh = PANEL_SPACING_M if self.array_dh_m is None else self.array_dh_m
        dv = PANEL_SPACING_M if self.array_dv_m is None else self.array_dv_m
        el = np.array([[c * dh, r * dv] for r in range(self.array_rows) for c in range(self.array_cols)])
        A = len(el)
        ues = [np.asarray(p) for p in SCENE_B_UES]
        nU = len(ues)
        D = len(self.dmrs)
        offs = np.asarray(self.dmrs, float) * SYMBOL_S

        def steer(p):
            u = (p - gnb) / np.linalg.norm(p - gnb)
            return np.exp(2j * np.pi / lam * (el[:, 0] * (u @ right) + el[:, 1] * u[2]))

        clut = np.c_[rng.uniform(-25, 30, self.n_clutter), rng.uniform(25, 60, self.n_clutter),
                     rng.uniform(0, 3, self.n_clutter)]
        clut_amp = 10 ** (rng.uniform(-22, -6, self.n_clutter) / 20) * np.exp(2j * np.pi * rng.random(self.n_clutter))
        # impairment processes sampled at every DMRS time (nonuniform: two snapshots per slot)
        tt = (np.arange(n_slots)[:, None] / self.slot_rate_hz + offs[None, :]).ravel()
        dt = np.diff(np.r_[0.0, tt])
        phase = np.cumsum(rng.normal(0, 1, (nU, tt.size)) * 2 * np.pi * self.phase_drift_hz * np.sqrt(dt), 1)
        chain = np.cumsum(rng.normal(0, 1, (A, tt.size)) * 2 * np.pi * self.rx_chain_drift_hz * np.sqrt(dt), 1)
        ta = rng.normal(0, self.ta_jitter_ns * 1e-9, (nU, n_slots))
        noise_std = 10 ** (-self.snr_direct_db / 20) / np.sqrt(2)
        cfo = (list(self.cfo_hz) * nU)[:nU]
        amps = [10 ** (tg.rcs_db / 20) for tg in self.targets]

        def channel(u, s, rb0, nrb):
            """DMRS-subcarrier estimates ``[D, K, A]`` interpolated to every subcarrier ``[D, 2K, A]``."""
            ue = ues[u]
            f = (rb0 * 12 + 2 * np.arange(nrb * 6)) * SCS_HZ             # DMRS type 1, comb offset 0
            base = np.linalg.norm(ue - gnb)

            def ph(path):
                return np.exp(-2j * np.pi * (f / C + 1 / lam) * path)
            h_static = steer(ue)[:, None] * ph(base)[None, :]
            for p, a in zip(clut, clut_amp):
                r1, r2 = np.linalg.norm(p - ue), np.linalg.norm(p - gnb)
                h_static = h_static + a * base / (r1 * r2) * steer(p)[:, None] * ph(r1 + r2)[None, :]
            est = np.empty((D, f.size, A), np.complex64)
            for d in range(D):
                k = s * D + d
                t = tt[k]
                h = h_static.copy()
                for tg, a in zip(self.targets, amps):
                    p = tg.position(t)
                    r1, r2 = np.linalg.norm(p - ue), np.linalg.norm(p - gnb)
                    h += a * base / (r1 * r2) * steer(p)[:, None] * ph(r1 + r2)[None, :]
                    if tg.micro is not None:
                        for q, rel in tg.micro.scatterers(p, tg.position(t + 0.01) - p, t):
                            q1, q2 = np.linalg.norm(q - ue), np.linalg.norm(q - gnb)
                            h += a * rel * base / (q1 * q2) * steer(q)[:, None] * ph(q1 + q2)[None, :]
                common = np.exp(1j * (phase[u, k] + 2 * np.pi * cfo[u] * t)) * np.exp(-2j * np.pi * f * ta[u, s])
                h = h * common[None, :] * np.exp(1j * chain[:, k])[:, None]
                h += noise_std * (rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape))
                est[d] = h.T
            full = np.empty((D, 2 * f.size, A), np.complex64)          # LS on DMRS REs, linear in between
            full[:, ::2] = est
            full[:, 1:-1:2] = 0.5 * (est[:, :-1] + est[:, 1:])
            full[:, -1] = est[:, -1]
            return full

        def slot_hest(s):
            out_ = []
            for u in range(nU):
                al = self.allocation(u, s, nU)
                if al is None:
                    continue
                out_.append((dict(rnti=0x4601 + u, rb_start=al[0], rb_size=al[1], dmrs_symb_pos=dmrs_mask(self.dmrs),
                                  n_dmrs_estimates=D, timing_advance=float(ta[u, s] * 1e9), cfo_hz=float(cfo[u])),
                             channel(u, s, *al)))
            return out_

        t0_ns = 1_700_000_000_000_000_000
        n_rec = write_pusch_trace(out / TRACE_NAME, slot_hest, n_slots, A, self.slot_rate_hz, t0_ns=t0_ns)
        E.UeMap([E.Attach(0x4601 + u, f"{imsi_base}{u}", t0_ns - 1_000_000_000, None) for u in range(nU)]).write(
            out / E.UE_MAP_NAME)
        net = scene_b_network(imsi_base, self.carrier_hz, n_slots, self.array_rows, self.array_cols, dh, dv)
        net["nr"]["slot_rate_hz"] = self.slot_rate_hz
        net["pusch"] = {"mode": self.mode, "dmrs_symbols": list(self.dmrs), "prb_per_ue": self.prb_per_ue}
        (out / "network.json").write_text(json.dumps(net, indent=1))
        ts = np.unique(np.r_[np.arange(0.0, self.duration_s, 0.25), self.duration_s])
        world = {"scene": "empty", "obstacles": [], "targets": [
            {"name": tg.name, "model": "point", "trajectory": {
                "time_s": [round(float(t), 4) for t in ts],
                "position": [[round(float(v), 4) for v in tg.position(t)] for t in ts]},
             **({"class": tg.label} if tg.label else {})} for tg in self.targets]}
        (out / "world.json").write_text(json.dumps(world, indent=1))
        return {"trace": out / TRACE_NAME, "network": out / "network.json", "world": out / "world.json",
                "n_slots": n_slots, "records": n_rec}


# --------------------------------------------------------------------------- multi-UE sensor
class PuschMultiUeSensor(MultiUeSrsSensor):
    """:class:`MultiUeSrsSensor` fed by PUSCH channel estimates: per-link detection with
    :func:`detect_pusch` (each UE at its own scheduling rate), then the same joint fusion and tracker."""

    def __init__(self, network: str | Path, cfg: MultiUeConfig | None = None, pusch: PuschDetectionConfig | None = None,
                 cpi_s: float = 0.32, hop_s: float = 0.16):
        super().__init__(network, cfg)
        self.pusch = pusch or PuschDetectionConfig()
        self.cpi_s, self.hop_s = cpi_s, hop_s

    def detect(self, trace: str | Path, max_slots: int | None = None, chunk_slots: int = 0) -> list:
        tr = PuschTrace(trace)
        cell_rate = float(self.nr.get("slot_rate_hz", 400.0))
        out = []
        for lk in self.links:
            if lk.imsi is None:
                continue
            rnti = tr.rnti_of(lk.imsi)
            Hd, t_ns, meta = tr.read_hest(rnti, 0, max_slots)
            t = (t_ns - tr.record(0).tai_ns) * 1e-9
            rate = cell_rate / max(int(round(np.median(np.diff(t)) * cell_rate)), 1) if len(t) > 1 else cell_rate
            n_cpi = int(round(self.cpi_s * rate))
            dc = SrsDetectionConfig(**{**self.pusch.detection.__dict__, "cpi_slots": n_cpi,
                                       "hop_slots": max(1, int(round(self.hop_s * rate)))})
            cfg = PuschDetectionConfig(detection=dc, unfold=self.pusch.unfold, max_alias=self.pusch.max_alias,
                                       combine=self.pusch.combine)
            sy = meta["dmrs_symbols"]
            dets, times, _ = detect_pusch(Hd, t, dmrs_dt_s=(sy[-1] - sy[0]) * SYMBOL_S if len(sy) > 1 else 0.0,
                                          tone_spacing_hz=meta["tone_spacing_hz"], slot_rate_hz=rate,
                                          wavelength_m=C / lk.carrier_hz, cfg=cfg,
                                          array=(lk.n_rows, lk.n_cols, lk.dh_m, 0.0),
                                          dv_m=lk.dv_m if self.cfg.height_mode == "elevation" else None)
            dets = [d for d in dets if d.snr_db >= self.cfg.min_snr_db]
            out.append(LinkDetections(lk.imsi, lk, np.asarray(times), dets))
        return self._common_frames(out)
