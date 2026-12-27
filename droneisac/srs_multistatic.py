"""Multi-UE uplink SRS multistatic sensing (mode M3 with several illuminators).

Several UEs (phones, CPEs) transmit SRS to one gNB array. Each UE-to-gNB pair is a bistatic
link with its own ellipse of constant path length, so one target is seen by every link at a
different bistatic range. This module

* writes a synthetic capture in the exact layout of the NVIDIA ``aerial-isac-srs-iq`` dataset
  (``srs_iq.trace``, ``ue_map.csv``, ``network.json``, ``world.json``), with the dataset's
  Scene B geometry (four UEs, one gNB with a 2x2 panel) by default: :class:`SyntheticCapture`;
* runs per-link SRS detection (:func:`droneisac.srs_sensing.detect_cpis`) on every UE of a
  capture, associates the detections of all links jointly and localises each group on the
  ground plane (or at a height prior), then tracks: :class:`MultiUeSrsSensor`.

The association uses the same exact weighted cover as the downlink multistatic fusion
(:func:`droneisac.localize._best_partition`): every combination of at most one detection per
link is solved for a position and scored on path-sum residuals, a height prior, the
(grating-lobe ambiguous) azimuth and the consistency of the path rates with one velocity.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import e3trace as E
from .localize import _best_partition
from .srs_sensing import C, SrsDetectionConfig, detect_cpis
from .tracker import Tracker

# --------------------------------------------------------------------------- Scene B geometry
SCENE_B_UES = ((-11.0, 49.0, 1.4), (11.0, 49.0, 1.4), (-11.0, 35.0, 1.4), (11.0, 35.0, 1.4))
SCENE_B_GNB = (19.5, 42.0, 1.2)
SCENE_B_YAW_DEG = 180.0
PANEL_SPACING_M = 0.145


def scene_b_network(imsi_base: str = "00101000000000", carrier_hz: float = 3.625e9,
                    n_slots: int = 2400, n_rows: int = 2, n_cols: int = 2, dh_m: float | None = None,
                    dv_m: float | None = None) -> dict:
    """``network.json`` of the dataset's Scene B layout: four UEs, one gNB with a 2x2 panel (or another
    planar array, Tier 3 feature 11)."""
    dh_m = PANEL_SPACING_M if dh_m is None else dh_m
    dv_m = PANEL_SPACING_M if dv_m is None else dv_m
    nodes = [{"name": f"ue_{k}", "imsi": f"{imsi_base}{k}", "pose": {"position": list(p)},
              "array": {"pattern": "hw_dipole"}, "tx_power_dbm": 23.0} for k, p in enumerate(SCENE_B_UES)]
    nodes.append({"name": "bs", "pose": {"position": list(SCENE_B_GNB), "yaw_pitch_roll_deg": [SCENE_B_YAW_DEG, 0, 0]},
                  "array": {"n_rows": n_rows, "n_cols": n_cols, "vertical_spacing_m": dv_m,
                            "horizontal_spacing_m": dh_m, "pattern": "dipole", "polarization": "V"},
                  "noise_figure_db": 5.0})
    links = [{"tx": f"ue_{k}", "rx": "bs", "carrier_frequency_ghz": carrier_hz / 1e9, "n_slots": n_slots,
              "srs": {"sym_idx": 8 + k}} for k in range(len(SCENE_B_UES))]
    return {"nodes": nodes, "links": links,
            "nr": {"n_prb": 273, "subcarrier_spacing_hz": 30000.0, "slot_rate_hz": 400.0}}


# --------------------------------------------------------------------------- synthetic capture
@dataclass
class SimTarget:
    """A point target moving along ``waypoints`` (x, y, z) at ``speed_mps``, back and forth."""

    name: str
    waypoints: tuple
    speed_mps: float
    rcs_db: float = -8.0            # echo relative to the direct path at 1 m x 1 m spreading
    model: str = "point"
    micro: object = None            # optional droneisac.micro_motion.MicroMotion: moving parts around the body
    label: str | None = None        # class name for training and scoring (Tier 3 feature 10)

    def position(self, t: float) -> np.ndarray:
        w = np.asarray(self.waypoints, float)
        seg = np.linalg.norm(np.diff(w, axis=0), axis=1)
        total = seg.sum()
        d = (t * self.speed_mps) % (2 * total)
        d = d if d <= total else 2 * total - d          # ping-pong along the path
        k = int(np.searchsorted(np.cumsum(seg), d, side="right"))
        k = min(k, len(seg) - 1)
        d0 = np.cumsum(seg)[k] - seg[k]
        return w[k] + (w[k + 1] - w[k]) * (d - d0) / max(seg[k], 1e-9)


def scene_b_targets(kind: str = "ground") -> list:
    """Targets like the dataset's Scene B runs (``ground``: a pedestrian and a car), or a low drone
    and a pedestrian (``drone``)."""
    person = SimTarget("pedestrian", ((-12.0, 38.5, 1.0), (14.0, 38.5, 1.0), (14.0, 46.0, 1.0)), 1.4, -6.0,
                       "tr38901.human")
    if kind == "ground":
        car = SimTarget("car", ((-14.0, 44.0, 0.8), (12.0, 44.0, 0.8)), 4.0, 6.0, "tr38901.vehicle")
        return [person, car]
    drone = SimTarget("drone", ((-15.0, 52.0, 12.0), (10.0, 30.0, 12.0)), 6.0, -10.0, "tr38901.uav")
    return [person, drone]


@dataclass
class SyntheticCapture:
    """A multi-UE SRS capture in the dataset's file layout, with known ground truth.

    Every UE transmits SRS on its own symbol every slot (400 Hz). Each UE-to-gNB channel holds the
    direct path, static scatterers shared by all links (parked cars, poles), the moving targets
    and the impairments a real capture has: per-UE carrier offset, oscillator phase drift and
    timing-advance jitter, and a phase drift per gNB receive chain shared by all UEs.
    """

    targets: list = field(default_factory=lambda: scene_b_targets("ground"))
    duration_s: float = 6.0
    slot_rate_hz: float = 400.0
    carrier_hz: float = 3.625e9
    tone_spacing_hz: float = 60e3          # comb 2 at 30 kHz SCS
    snr_direct_db: float = 40.0
    n_clutter: int = 30
    cfo_hz: tuple = (37.0, -21.0, 12.0, -44.0)
    phase_drift_hz: float = 0.25
    ta_jitter_ns: float = 15.0
    rx_chain_drift_hz: float = 0.1
    seed: int = 11
    array_rows: int = 2                     # gNB array (Tier 3 feature 11); default: the dataset's 2x2 panel
    array_cols: int = 2
    array_dh_m: float | None = None         # None: the dataset's 0.145 m
    array_dv_m: float | None = None

    @property
    def wavelength(self) -> float:
        return C / self.carrier_hz

    def write(self, out_dir: str | Path, imsi_base: str = "00101000000000") -> dict:
        """Write ``srs_iq.trace``, ``ue_map.csv``, ``network.json`` and ``world.json``."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(self.seed)
        lam = self.wavelength
        n_slots = int(round(self.duration_s * self.slot_rate_hz))
        x, tones = E.srs_pilot()
        K = tones.size
        k = np.arange(K)
        gnb = np.asarray(SCENE_B_GNB)
        yaw = np.radians(SCENE_B_YAW_DEG)
        right = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        dh = PANEL_SPACING_M if self.array_dh_m is None else self.array_dh_m
        dv = PANEL_SPACING_M if self.array_dv_m is None else self.array_dv_m
        el = np.array([[c * dh, r * dv] for r in range(self.array_rows) for c in range(self.array_cols)])
        A = len(el)

        def steer(p):
            u = (p - gnb) / np.linalg.norm(p - gnb)
            return np.exp(2j * np.pi / lam * (el[:, 0] * (u @ right) + el[:, 1] * u[2]))

        def tone_phase(path):
            return np.exp(-2j * np.pi * (self.tone_spacing_hz * k / C + 1 / lam) * path)

        ues = [np.asarray(p) for p in SCENE_B_UES]
        clut = np.c_[rng.uniform(-25, 30, self.n_clutter), rng.uniform(25, 60, self.n_clutter),
                     rng.uniform(0, 3, self.n_clutter)]
        clut_amp = 10 ** (rng.uniform(-22, -6, self.n_clutter) / 20) * np.exp(2j * np.pi * rng.random(self.n_clutter))
        static = []
        for ue in ues:
            base = np.linalg.norm(ue - gnb)
            h = steer(ue)[:, None] * tone_phase(base)[None, :]
            for p, a in zip(clut, clut_amp):
                r1, r2 = np.linalg.norm(p - ue), np.linalg.norm(p - gnb)
                h = h + a * base / (r1 * r2) * steer(p)[:, None] * tone_phase(r1 + r2)[None, :]
            static.append(h)
        nU = len(ues)
        phase = np.cumsum(rng.normal(0, 2 * np.pi * self.phase_drift_hz / np.sqrt(self.slot_rate_hz), (nU, n_slots)), 1)
        chain = np.cumsum(rng.normal(0, 2 * np.pi * self.rx_chain_drift_hz / np.sqrt(self.slot_rate_hz), (A, n_slots)), 1)
        ta = rng.normal(0, self.ta_jitter_ns * 1e-9, (nU, n_slots))
        noise_std = 10 ** (-self.snr_direct_db / 20) / np.sqrt(2)
        cfo = (list(self.cfo_hz) * nU)[:nU]
        amps = [10 ** (tg.rcs_db / 20) for tg in self.targets]

        def slot_csi(s):
            t = s / self.slot_rate_hz
            pos = [tg.position(t) for tg in self.targets]
            out_h = []
            for u, ue in enumerate(ues):
                base = np.linalg.norm(ue - gnb)
                h = static[u].copy()
                for tg, p, a in zip(self.targets, pos, amps):
                    r1, r2 = np.linalg.norm(p - ue), np.linalg.norm(p - gnb)
                    h += a * base / (r1 * r2) * steer(p)[:, None] * tone_phase(r1 + r2)[None, :]
                    if tg.micro is not None:
                        for q, rel in tg.micro.scatterers(p, tg.position(t + 0.01) - p, t):
                            q1, q2 = np.linalg.norm(q - ue), np.linalg.norm(q - gnb)
                            h += a * rel * base / (q1 * q2) * steer(q)[:, None] * tone_phase(q1 + q2)[None, :]
                common = np.exp(1j * (phase[u, s] + 2 * np.pi * cfo[u] * t)) * \
                    np.exp(-2j * np.pi * self.tone_spacing_hz * k * ta[u, s])
                h = h * common[None, :] * np.exp(1j * chain[:, s])[:, None]
                h += noise_std * (rng.standard_normal((A, K)) + 1j * rng.standard_normal((A, K)))
                out_h.append(h.astype(np.complex64))
            return out_h

        t0_ns = 1_700_000_000_000_000_000
        ue_cfg = [dict(rnti=0x4601 + u, start_sym=8 + u) for u in range(nU)]
        # the gNB reports each slot's time of arrival in SrsUeMetrics.toa_us, as a real capture does;
        # the SDK's per-slot TA correction uses it (this repository's chain finds the delay itself)
        E.write_trace_multi(out / "srs_iq.trace", slot_csi, ue_cfg, self.slot_rate_hz, t0_ns=t0_ns,
                            n_slots_hint=n_slots, toa_us=[ta[u] * 1e6 for u in range(nU)])
        E.UeMap([E.Attach(0x4601 + u, f"{imsi_base}{u}", t0_ns - 1_000_000_000, None) for u in range(nU)]).write(
            out / E.UE_MAP_NAME)
        (out / "network.json").write_text(json.dumps(scene_b_network(imsi_base, self.carrier_hz, n_slots, self.array_rows,
                                                                     self.array_cols, dh, dv), indent=1))
        ts = np.unique(np.r_[np.arange(0.0, self.duration_s, 0.25), self.duration_s])
        world = {"scene": "empty", "obstacles": [], "targets": [
            {"name": tg.name, "model": "point", "trajectory": {
                "time_s": [round(float(t), 4) for t in ts],
                "position": [[round(float(v), 4) for v in tg.position(t)] for t in ts]},
             **({"class": tg.label} if tg.label else {}),
             **({"micro_motion": tg.micro.model} if tg.micro is not None else {})} for tg in self.targets]}
        (out / "world.json").write_text(json.dumps(world, indent=1))
        return {"trace": out / "srs_iq.trace", "network": out / "network.json", "world": out / "world.json",
                "ue_map": out / E.UE_MAP_NAME, "n_slots": n_slots}


# --------------------------------------------------------------------------- multistatic sensor
SIGMA_PATH_M = 1.0          # bistatic path after peak grouping, 98 MHz SRS (about 0.2 resolution cells)
SIGMA_RATE_MPS = 0.35
SIGMA_AZ = np.deg2rad(6.0)
ASSOC_GAIN = 11.34
FOLD_COST_PER_DB = 2.0      # cost of a Doppler fold that its link found one dB weaker
FOLD_MAX_DB = 3.0           # folds weaker than this are not reconsidered


@dataclass
class LinkDetections:
    imsi: str
    link: E.SrsLinkGeometry
    cpi_times: np.ndarray
    dets: list


@dataclass
class MultiUeConfig:
    detection: SrsDetectionConfig = field(default_factory=lambda: SrsDetectionConfig(cpi_slots=128, hop_slots=64))
    height_m: float = 1.0                   # height prior (ground targets); NVIDIA's tracker uses the same idea
    height_sigma_m: float = 1.0
    min_links: int = 2                      # links that must agree on a position, as the SDK's birth rule
    gate_xy_m: float = 6.0                  # candidates of two links closer than this may be one target
    min_snr_db: float = 13.0
    surveillance: tuple | None = None      # ((x0, x1), (y0, y1)); None: the nodes' bounding box + margin
    surveillance_margin_m: float = 12.0
    merge_m: float = 2.0                    # fused positions closer than this are one target (split link groups)
    max_dets_per_link: int = 8              # strongest detections per link and frame entering the association
    height_mode: str = "prior"              # "prior": every target at height_m (v0.8.0); "elevation": height
                                            # solved from the array's elevation, with only a weak prior (v0.11.0)
    el_sigma_deg: float = 5.0
    elevation_prior_sigma_m: float = 60.0
    max_height_m: float = 150.0
    tbd: object = None                      # droneisac.tbd.TbdConfig: track-before-detect per link (v0.14.0, item
                                            # 6.5); None: CFAR only. Its declarations skip the min_snr_db cut.


class MultiUeSrsSensor:
    """Detect on every UE link of a capture, fuse the links jointly, and track."""

    def __init__(self, network: str | Path, cfg: MultiUeConfig | None = None):
        self.links, self.nr = E.load_network(network)
        self.cfg = cfg or MultiUeConfig()
        if self.cfg.surveillance is None:
            pts = np.array([lk.tx_pos for lk in self.links] + [lk.rx_pos for lk in self.links])
            m = self.cfg.surveillance_margin_m
            self.region = ((pts[:, 0].min() - m, pts[:, 0].max() + m), (pts[:, 1].min() - m, pts[:, 1].max() + m))
        else:
            self.region = self.cfg.surveillance

    # ---- per link
    def detect(self, trace: str | Path, max_slots: int | None = None, chunk_slots: int = 8192) -> list:
        """Per-link detection on every UE of the network. A long capture (the dataset's runs hold
        tens of thousands of slots per UE) is read ``chunk_slots`` at a time, so memory stays near
        ``4 antennas x chunk x 1632 tones``; chunks overlap by one CPI and start on the CPI grid."""
        tr = E.E3Trace(trace)
        out = []
        t_first = float(tr.record(0).time_s)
        dc = self.cfg.detection
        hop = dc.hop_slots
        chunk = max(dc.cpi_slots, (chunk_slots // hop) * hop)
        for lk in self.links:
            if lk.imsi is None:
                continue
            dets, times, start = [], [], 0
            link_tbd = None
            if self.cfg.tbd is not None:
                from .tbd import LinkTbd
                link_tbd = LinkTbd(self.cfg.tbd)
            while True:
                stop = start + chunk + dc.cpi_slots - hop
                if max_slots is not None:
                    stop = min(stop, max_slots)
                if stop - start < dc.cpi_slots:
                    break
                try:
                    H, t, _, ue = tr.read_csi(imsi=lk.imsi, start=start, stop=stop)
                except ValueError:
                    break
                if H.shape[1] < dc.cpi_slots:
                    break
                spacing = float(ue["comb_size"]) * float(self.nr.get("subcarrier_spacing_hz", 30e3))
                d_, t_, _ = detect_cpis(H, t - t_first, tone_spacing_hz=spacing,
                                        slot_rate_hz=float(self.nr.get("slot_rate_hz", 400.0)),
                                        wavelength_m=C / lk.carrier_hz, cfg=dc,
                                        array=(lk.n_rows, lk.n_cols, lk.dh_m, 0.0), tbd=link_tbd)
                dets += d_
                times += list(t_)
                if H.shape[1] < stop - start:
                    break
                start += chunk
            dets = [d for d in dets if d.snr_db >= self.cfg.min_snr_db or getattr(d, "tbd", False)]
            out.append(LinkDetections(lk.imsi, lk, np.asarray(times), dets))
        tr.close()
        return self._common_frames(out)

    @staticmethod
    def _common_frames(per: list) -> list:
        """Snap every link's CPI times to the first link's grid (all UEs share the slots of a
        cell, so their CPIs coincide to within a slot); a frame is then one time for all links."""
        if not per:
            return per
        ref = per[0].cpi_times
        for ld in per[1:]:
            if len(ref) == 0:
                break
            idx = np.abs(ld.cpi_times[:, None] - ref[None, :]).argmin(axis=1) if len(ld.cpi_times) else []
            snap = {float(a): float(ref[i]) for a, i in zip(ld.cpi_times, idx)}
            for d in ld.dets:
                d.t_s = snap.get(float(d.t_s), d.t_s)
            ld.cpi_times = np.asarray([ref[i] for i in idx])
        return per

    # ---- geometry helpers
    def _az_candidates(self, d, lk) -> list:
        """Horizontal unit vectors the (grating-ambiguous) cone angle allows, in front of the panel."""
        lam = C / lk.carrier_hz
        yaw = np.radians(lk.yaw_deg)
        bore = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        right = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        if not np.isfinite(d.az_deg) or lk.n_cols < 2:
            return []
        s0 = np.sin(np.radians(d.az_deg))
        step = lam / lk.dh_m
        out = []
        for n in range(-3, 4):
            s = s0 + n * step
            if abs(s) < 0.98:
                out.append(np.sqrt(1 - s * s) * bore + s * right)
        return out

    def _ellipse_points(self, path, lk, us, z):
        """Points at height z on the link's path ellipse along each horizontal direction in ``us``."""
        pts = []
        for u in us:
            # solve |p-tx| + |p-rx| = path for p = rx + r u (u horizontal, height set to z by bisection)
            lo, hi = 0.1, path
            for _ in range(40):
                r = 0.5 * (lo + hi)
                p = lk.rx_pos + r * u
                p[2] = z
                f = np.linalg.norm(p - lk.tx_pos) + np.linalg.norm(p - lk.rx_pos) - path
                lo, hi = (r, hi) if f < 0 else (lo, r)
            pts.append(p)
        return pts

    def _use_el(self, d, lk) -> bool:
        return self.cfg.height_mode == "elevation" and np.isfinite(getattr(d, "el_sf", np.nan)) and lk.n_rows > 1

    def _el_candidates(self, d, lk) -> list:
        """sin(elevation) values the (grating-ambiguous) row phase allows."""
        lam = C / lk.carrier_hz
        step = lam / lk.dv_m
        return [d.el_sf + n * step for n in range(-3, 4) if abs(d.el_sf + n * step) < 0.99]

    def _dir_candidates(self, d, lk) -> list:
        """3-D unit vectors from the gNB: every horizontal and vertical grating candidate pair."""
        lam = C / lk.carrier_hz
        yaw = np.radians(lk.yaw_deg)
        bore = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        right = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        fhs = [np.sin(np.radians(d.az_deg)) + n * lam / lk.dh_m for n in range(-3, 4)] if np.isfinite(d.az_deg) and lk.n_cols > 1 else list(np.linspace(-0.98, 0.98, 41))
        out = []
        for fh in fhs:
            for fv in self._el_candidates(d, lk):
                c2 = 1 - fh * fh - fv * fv
                if abs(fh) < 0.99 and c2 > 0.0004:
                    out.append(np.sqrt(c2) * bore + fh * right + fv * up)
        return out

    def _ellipse_points_3d(self, path, lk, us) -> list:
        """Points on the link's path ellipsoid along 3-D directions ``us`` from the receiver, above ground."""
        pts = []
        for u in us:
            lo, hi = 0.1, path
            for _ in range(40):
                r = 0.5 * (lo + hi)
                p = lk.rx_pos + r * u
                f = np.linalg.norm(p - lk.tx_pos) + np.linalg.norm(p - lk.rx_pos) - path
                lo, hi = (r, hi) if f < 0 else (lo, r)
            if -1.0 <= p[2] <= self.cfg.max_height_m:
                pts.append(p)
        return pts

    def _el_residual(self, x, lk, d):
        """Elevation residual (rad) to the nearest grating candidate, and its gradient."""
        v = x - lk.rx_pos
        n = np.linalg.norm(v)
        el = np.arcsin(np.clip(v[2] / n, -1, 1))
        cands = [np.arcsin(f) for f in self._el_candidates(d, lk)]
        e = min((el - c for c in cands), key=abs) if cands else 0.0
        h = np.hypot(v[0], v[1])
        g = np.array([-v[2] * v[0] / (n * n * max(h, 1e-9)), -v[2] * v[1] / (n * n * max(h, 1e-9)), h / (n * n)])
        return e, g

    def _solve(self, members, x0):
        """Gauss-Newton on path sums + height prior (or, in elevation mode, elevation residuals and a weak
        prior); returns position and covariance."""
        cfg = self.cfg
        x = np.array(x0, float)
        el_mode = cfg.height_mode == "elevation" and any(self._use_el(d, lk) for lk, d in members)
        sig_el = np.radians(cfg.el_sigma_deg)
        for _ in range(10):
            r, J = [], []
            for lk, d in members:
                v1, v2 = x - lk.tx_pos, x - lk.rx_pos
                n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                r.append((n1 + n2 - (lk.baseline_m + d.excess_path_m)) / SIGMA_PATH_M)
                J.append((v1 / n1 + v2 / n2) / SIGMA_PATH_M)
                if el_mode and self._use_el(d, lk):
                    e, g = self._el_residual(x, lk, d)
                    r.append(e / sig_el)
                    J.append(g / sig_el)
            hs = cfg.elevation_prior_sigma_m if el_mode else cfg.height_sigma_m
            r.append((x[2] - cfg.height_m) / hs)
            J.append(np.array([0, 0, 1.0]) / hs)
            r, J = np.asarray(r), np.asarray(J)
            step = np.linalg.lstsq(J, -r, rcond=None)[0]
            x += step
            if np.linalg.norm(step) < 1e-3:
                break
        cov = np.linalg.pinv(J.T @ J)
        return x, cov

    def _member_cost(self, x, lk, d):
        c = ((np.linalg.norm(x - lk.tx_pos) + np.linalg.norm(x - lk.rx_pos)
              - (lk.baseline_m + d.excess_path_m)) / SIGMA_PATH_M) ** 2
        us = self._az_candidates(d, lk)
        if us:
            v = x - lk.rx_pos
            v[2] = 0
            v /= max(np.linalg.norm(v), 1e-9)
            ang = min(np.arccos(np.clip(v @ u, -1, 1)) for u in us)
            c += min((ang / SIGMA_AZ) ** 2, 9.0)                # weak, ambiguous: capped at 3 sigma
        if self._use_el(d, lk):
            e, _ = self._el_residual(x, lk, d)
            c += min((e / np.radians(self.cfg.el_sigma_deg)) ** 2, 9.0)
        return float(c)

    def _velocity(self, x, members):
        """2-D velocity from the path rates of the members (least squares), and its rms residual."""
        if len(members) < 2:
            return None, 0.0
        G = np.array([((x - lk.tx_pos) / np.linalg.norm(x - lk.tx_pos) + (x - lk.rx_pos) / np.linalg.norm(x - lk.rx_pos))[:2]
                      for lk, _ in members])
        y = np.array([d.rate_mps for _, d in members])
        if len(members) > 2 and any(getattr(d, "fold_alts", ()) for _, d in members):
            y = self._joint_folds(G, y, members)
        v, *_ = np.linalg.lstsq(G, y, rcond=None)
        res = y - G @ v
        rms = float(np.sqrt(np.mean(res ** 2))) if len(members) > 2 else 0.0
        return np.array([v[0], v[1], 0.0]), rms

    @staticmethod
    def _joint_folds(G, y, members):
        """Rates under the Doppler folds that fit one velocity best (migration search, item 8.1).

        One link tells folds apart by range walk only, about 1 dB apart at 100 slots/s; three or more links must also
        agree on one velocity. Each alternative pays ``FOLD_COST_PER_DB`` for every dB its link found it weaker."""
        opts = [[(d.rate_mps, 0.0)] + [(r, -FOLD_COST_PER_DB * min(db, 0.0)) for r, db in getattr(d, "fold_alts", ())
                                       if db > -FOLD_MAX_DB] for _, d in members]
        combos = list(itertools.product(*opts))
        if len(combos) == 1:
            return y
        Y = np.array([[o[0] for o in c] for c in combos])
        pay = np.array([sum(o[1] for o in c) for c in combos])
        R = np.eye(len(y)) - G @ np.linalg.pinv(G)
        cost = np.sum((Y @ R) ** 2, axis=1) / SIGMA_RATE_MPS ** 2 + pay
        return Y[int(np.argmin(cost))]

    # ---- one frame
    def fuse_frame(self, per_link: list) -> list:
        """``per_link``: list of (LinkGeometry, [SrsDetection]) for one CPI. Returns measurements."""
        cfg = self.cfg
        dets = []                       # (link index, link, detection, candidate points)
        for li, (lk, ds) in enumerate(per_link):
            ds = sorted(ds, key=lambda d: -d.snr_db)[:cfg.max_dets_per_link]
            for d in ds:
                us = self._az_candidates(d, lk)
                if not us:
                    yaw = np.radians(lk.yaw_deg)
                    us = [np.array([np.cos(yaw + a), np.sin(yaw + a), 0.0]) for a in np.radians(np.arange(-80, 81, 4))]
                if self._use_el(d, lk):
                    pts = self._ellipse_points_3d(lk.baseline_m + d.excess_path_m, lk, self._dir_candidates(d, lk))
                    pts = pts or self._ellipse_points(lk.baseline_m + d.excess_path_m, lk, us, cfg.height_m)
                else:
                    pts = self._ellipse_points(lk.baseline_m + d.excess_path_m, lk, us, cfg.height_m)
                dets.append((li, lk, d, pts))
        gd = (lambda a, b: np.linalg.norm(a - b)) if cfg.height_mode == "elevation" else (lambda a, b: np.linalg.norm((a - b)[:2]))
        n = len(dets)
        # pairwise compatibility: two detections of different links whose candidates come close
        near = np.zeros((n, n), bool)
        for i in range(n):
            for j in range(i + 1, n):
                if dets[i][0] == dets[j][0]:
                    continue
                dmin = min(gd(a, b) for a in dets[i][3] for b in dets[j][3])
                near[i, j] = near[j, i] = dmin < cfg.gate_xy_m
        by_link = {}
        for i, dd in enumerate(dets):
            by_link.setdefault(dd[0], []).append(i)
        links = sorted(by_link)
        hyps = []

        def grow(li, mem):
            if li == len(links):
                if mem:
                    hyps.append(tuple(mem))
                return
            grow(li + 1, mem)
            for i in by_link[links[li]]:
                if all(near[i, j] for j in mem):
                    grow(li + 1, mem + [i])

        grow(0, [])
        scored = []
        for h in hyps:
            if len(h) == 1:
                scored.append((0.0, h, h[0], None, None))
                continue
            members = [(dets[i][1], dets[i][2]) for i in h]
            # start from the candidate point pair that agrees best
            best = None
            for a in dets[h[0]][3]:
                for b in dets[h[1]][3]:
                    dd = gd(a, b)
                    if best is None or dd < best[0]:
                        best = (dd, 0.5 * (a + b))
            x, cov = self._solve(members, best[1])
            costs = [self._member_cost(x, lk, d) for lk, d in members]
            reg = self.region
            if max(costs) > ASSOC_GAIN or not (reg[0][0] <= x[0] <= reg[0][1] and reg[1][0] <= x[1] <= reg[1][1]):
                continue
            v, rms = self._velocity(x, members)
            rate_cost = (rms / SIGMA_RATE_MPS) ** 2 * (len(members) - 2)
            if rms > 4 * SIGMA_RATE_MPS:
                continue
            score = sum(ASSOC_GAIN - c for c in costs) - ASSOC_GAIN - rate_cost
            scored.append((score, h, h[0], x, (cov, v)))
        meas = []
        for h, seed, x, extra in _best_partition(scored, n):
            if len(h) < cfg.min_links or x is None:
                continue
            cov, v = extra
            cov = cov + np.diag([0.3, 0.3, 0.0]) ** 2
            meas.append({"pos": x, "cov": cov, "vel": v, "n_links": len(h),
                         "links": sorted(dets[i][1].tx for i in h),
                         "snr_db": max(dets[i][2].snr_db for i in h), "kinds": ["srs"],
                         **({"tbd": True} if any(getattr(dets[i][2], "tbd", False) for i in h) else {})})
        return self._merge(meas)

    def _merge(self, meas: list) -> list:
        """One target seen as two link groups (a link pair each) gives two nearby positions:
        merge them, information-weighted, the larger group first."""
        meas = sorted(meas, key=lambda m: -m["n_links"])
        out = []
        for m in meas:
            for o in out:
                if np.linalg.norm((m["pos"] - o["pos"])[:2]) < self.cfg.merge_m:
                    Wi, Wj = np.linalg.pinv(o["cov"]), np.linalg.pinv(m["cov"])
                    cov = np.linalg.pinv(Wi + Wj)
                    o["pos"] = cov @ (Wi @ o["pos"] + Wj @ m["pos"])
                    o["cov"] = cov
                    o["n_links"] += m["n_links"]
                    o["links"] = sorted(set(o["links"]) | set(m["links"]))
                    if m.get("tbd"):
                        o["tbd"] = True
                    break
            else:
                out.append(dict(m))
        return out

    # ---- whole capture
    def run(self, trace: str | Path, max_slots: int | None = None, tracker_kw: dict | None = None):
        """Returns ``(frame_times, estimates per frame [n,3], measurements per frame, link detections)``."""
        per_link = self.detect(trace, max_slots)
        times = per_link[0].cpi_times
        hop = float(np.median(np.diff(times))) if len(times) > 1 else 0.16
        trk = Tracker(hop, **(tracker_kw or {"accel_std": 2.0, "accel_std_z": 0.3, "confirm_links": 3,
                                          "birth_min_links": 3}))
        est, meas_all = [], []
        for f, tc in enumerate(times):
            frame = [(ld.link, [d for d in ld.dets if abs(d.t_s - tc) < 1e-6]) for ld in per_link]
            meas = self.fuse_frame(frame)
            conf = trk.step(meas, tc)
            est.append(np.array([c.pos.copy() for c in conf]).reshape(-1, 3))
            meas_all.append(meas)
        return times, est, meas_all, per_link


# --------------------------------------------------------------------------- SDK interchange
def export_observations(per_link: list, path: str | Path, *, cfg: SrsDetectionConfig | None = None,
                        trace_name: str = "srs_iq.trace", t0_epoch_s: float = 0.0,
                        slot_rate_hz: float = 400.0, n_comb_tones: int = 1632,
                        tone_spacing_hz: float = 60e3, rnti_of: dict | None = None) -> Path:
    """Write per-link detections as an ``aerial-isac-detection-results/4`` observations file.

    The NVIDIA SDK's ``aerial-isac score`` and ``aerial-isac track`` then read this system's
    detections exactly as they read their own, so detectors and trackers can be compared
    crosswise on the same capture. Path lengths are written on the synchronisation scale with
    the direct path at the link baseline (``los_range_m``), as the SDK's range reference.
    """
    cfg = cfg or SrsDetectionConfig()
    rnti_of = rnti_of or {}
    links = []
    for ld in per_link:
        lk = ld.link
        lam = C / lk.carrier_hz
        n_d = int(2 ** np.ceil(np.log2(n_comb_tones * cfg.oversample_delay)))
        n_f = int(2 ** np.ceil(np.log2(cfg.cpi_slots * cfg.oversample_doppler)))
        range_res = 2.0 * C / (n_comb_tones * tone_spacing_hz)          # Hann-broadened
        vel_res = 2.0 * lam * slot_rate_hz / cfg.cpi_slots
        snaps = []
        for tc in ld.cpi_times:
            obs = [{"range_m": lk.baseline_m + d.excess_path_m, "velocity_mps": d.rate_mps,
                    "power": None, "snr": float(10 ** (d.snr_db / 10)),
                    "range_std_m": 0.6, "velocity_std_mps": 0.15,
                    "spatial_freq_v": None, "spatial_freq_h": None}
                   for d in ld.dets if abs(d.t_s - tc) < 1e-6]
            t_start = float(tc) - 0.5 * cfg.cpi_slots / slot_rate_hz
            snaps.append({"time": t0_epoch_s + t_start, "time_s": t_start,
                          "records": [int(round(t_start * slot_rate_hz)), int(round(t_start * slot_rate_hz)) + cfg.cpi_slots],
                          "los_range_m": lk.baseline_m, "n_ports": 1, "observations": obs})
        links.append({
            "link_id": f"{lk.tx}->{lk.rx}",
            "source": {"kind": "measured_capture", "tx": lk.tx, "rx": lk.rx, "path": trace_name, "imsi": lk.imsi,
                       "rnti": rnti_of.get(lk.imsi, 0), "slot_rate_hz": slot_rate_hz, "n_slots": cfg.cpi_slots, "n_rx_ant": lk.n_rows * lk.n_cols,
                       "n_comb_tones": n_comb_tones, "comb_size": 2, "carrier_frequency_hz": lk.carrier_hz,
                       "range_reference": "synchronisation", "producer": "droneisac"},
            "axes": {"eff_scs": tone_spacing_hz, "range_bin_spacing": C / (n_d * tone_spacing_hz),
                     "velocity_bin_spacing": lam * slot_rate_hz / n_f, "range_resolution": range_res,
                     "velocity_resolution": vel_res, "n_range": n_d},
            "range_ambiguity_m": C / tone_spacing_hz, "velocity_ambiguity_mps": lam * slot_rate_hz,
            "range_resolution_m": range_res, "velocity_resolution_mps": vel_res,
            "detector": "droneisac.srs_sensing.cfar", "snapshots": snaps})
    doc = {"schema": "aerial-isac-detection-results/4", "detection_config": {"producer": "droneisac"}, "links": links}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc))
    return p


def import_observations(path: str | Path, network: str | Path) -> list:
    """Read an SDK observations file into :class:`LinkDetections` (azimuth unknown)."""
    from .srs_sensing import SrsDetection
    links, _ = E.load_network(network)
    by_name = {(lk.tx, lk.rx): lk for lk in links}
    doc = json.loads(Path(path).read_text())
    out = []
    for L in doc["links"]:
        src = L["source"]
        lk = by_name.get((src.get("tx"), src.get("rx")))
        if lk is None:
            continue
        n = src.get("n_slots", 128)
        rate = src.get("slot_rate_hz", 400.0)
        times, dets = [], []
        for s in L["snapshots"]:
            tc = float(s["time_s"]) + 0.5 * n / rate
            times.append(tc)
            for o in s.get("observations", []):
                dets.append(SrsDetection(tc, float(o["range_m"]) - float(s["los_range_m"]), float(o["velocity_mps"]),
                                         float(10 * np.log10(max(o.get("snr") or 1.0, 1e-30)))))
        out.append(LinkDetections(lk.imsi, lk, np.asarray(times), dets))
    return out
