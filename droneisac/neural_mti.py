"""NVIDIA NeuralMTI as an optional stage of this system's uplink SRS chain, extended in range.

NeuralMTI (NVIDIA Aerial ISAC SDK 1.1, early access v0.1.0) is a small U-Net with a windowed-
attention bottleneck that cleans a CPI's range-Doppler map after rank-1 SVD clutter suppression.
v0.1.0 is trained on 40-slot CPIs and a 128 x 4096 FFT, and sees path lengths from 0 to about
129 m only: the SDK's own stage crops the map there and refuses a reporting window beyond it.

Drones are detected much further out, so this module adds the network to the chain in two ways:

* ``native``: the SDK stage as NVIDIA runs it, on the first 107 range bins (0 to 129 m); the
  rest of the map is left as the SVD map.
* ``tiled``: the same network slid along range in overlapping 107-bin tiles, each with its own
  noise floor and its own history of earlier CPIs, and the tiles' centres stitched together.
  The network is convolutional over bins and normalises every input to its window's noise
  floor, so a tile far out looks to it like a tile near in; whether it *behaves* the same on
  long-range clutter and drones is exactly what ``scripts/neural_mti_study.py`` measures.

The SDK (``aerial-isac-sdk``) and its checkpoint (``nvidia/aerial-isac-neural-mti`` on Hugging
Face, ``neural_mti.pt``) are needed; neither is a dependency of this repository.
:func:`placeholder_checkpoint` writes an untrained network with v0.1.0's architecture and grid,
which is close to the identity, for testing the plumbing without the weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .srs_sensing import C

N_SLOTS = 40                 # v0.1.0's CPI
TONE_SPACING_HZ = 60e3       # comb 2 at 30 kHz


def available() -> bool:
    try:
        import torch  # noqa: F401
        from aerial_isac.pipeline.neural_mti.stage import NeuralMtiStage  # noqa: F401
        return True
    except Exception:
        return False


def placeholder_checkpoint(path: str | Path, seed: int = 0) -> Path:
    """An untrained NeuralMTI with v0.1.0's architecture, channels and radar grid.

    Its head starts near zero, so it attenuates every cell by about 0.05 dB and changes nothing
    else: a stand-in to test the plumbing, never a result.
    """
    import torch
    from aerial_isac.pipeline.neural_mti.config import DSPConfig
    from aerial_isac.pipeline.neural_mti.inference import plain
    from aerial_isac.pipeline.neural_mti.model import NeuralMTI
    torch.manual_seed(seed)
    m = NeuralMTI(in_ch=7, base=40, attenuate_only=True)
    dsp = DSPConfig(fft_size_delay=4096, svd_num_clutter=1, range_mode="bistatic", range_max_m=129.5)
    tc = {"channels": 7, "base": 40, "attenuate_only": True, "temporal_span": 8, "temporal_fallback": "real",
          "note": "untrained placeholder written by droneisac.neural_mti"}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": 1, "model": m.state_dict(), "train_config": plain(tc),
                "dsp_config": plain(dsp.to_dict()), "metrics": {}}, p)
    return p


@dataclass
class Maps:
    """One CPI's antenna-combined power maps on NeuralMTI's grid."""

    svd: np.ndarray          # [n_doppler, n_range] after rank-1 SVD
    raw: np.ndarray          # without clutter suppression
    path_m: np.ndarray       # excess path of each range bin (direct path at 0 after alignment)
    rate_mps: np.ndarray     # path rate of each Doppler row


class NeuralMtiFilter:
    """Make NeuralMTI's maps from aligned CSI and filter them, natively or tiled over range."""

    def __init__(self, checkpoint: str | Path, *, carrier_hz: float = 3.625e9, slot_rate_hz: float = 400.0,
                 device: str = "cpu", tile_overlap: int = 27):
        from aerial_isac.pipeline import detection_config as dc
        from aerial_isac.pipeline.neural_mti.stage import NeuralMtiStage
        self.stage = NeuralMtiStage(checkpoint, device=device,
                                    dsp_overrides={"carrier_freq_hz": float(carrier_hz),
                                                   "slot_rate_hz": float(slot_rate_hz)})
        cfg = self.stage.trained_cfg
        self.n = int(self.stage.cfg.n_range)
        self.overlap = int(tile_overlap)
        self.slot_rate_hz = float(slot_rate_hz)
        self.lam = C / carrier_hz
        base = dc.from_mapping(dc.DetectionConfig, {}).preprocessing
        from dataclasses import replace
        kw = dict(oversampling_delay=cfg.fft_size_delay / 1632, oversampling_doppler=cfg.fft_size_doppler / N_SLOTS,
                  slow_time_window=cfg.slow_time_window, range_window=cfg.range_window,
                  clutter_band_hz=None, static_spatial_null_rank=0)
        self.pre_svd = replace(base, clutter="svd", svd_n_clutter=int(cfg.svd_num_clutter), **kw)
        self.pre_raw = replace(base, clutter="none", **kw)
        self.nd, self.nf = int(cfg.fft_size_delay), int(cfg.fft_size_doppler)

    def maps(self, H) -> Maps:
        """``H [A, 40, 1632]``, aligned so the direct path is at delay 0 (``align_to_direct_path``)."""
        import torch
        from aerial_isac.pipeline.detection import combine_antennas, compute_rd_cube
        h = torch.as_tensor(np.ascontiguousarray(H, np.complex64))
        svd = np.asarray(combine_antennas(compute_rd_cube(h, self.pre_svd, slot_rate_hz=self.slot_rate_hz)))
        raw = np.asarray(combine_antennas(compute_rd_cube(h, self.pre_raw, slot_rate_hz=self.slot_rate_hz)))
        path = np.arange(self.nd) * C / (self.nd * TONE_SPACING_HZ)
        fd = (np.arange(self.nf) - self.nf // 2) * self.slot_rate_hz / self.nf
        return Maps(svd, raw, path, -fd * self.lam)

    def filter(self, link, m: Maps, time_s: float, *, mode: str = "tiled", max_path_m: float = 500.0) -> np.ndarray:
        """The filtered power map (same shape as ``m.svd``). ``native``: first tile only;
        ``tiled``: overlapping tiles up to ``max_path_m``. Each tile keeps its own history, so call
        a link's CPIs in time order."""
        out = m.svd.copy()
        n, step = self.n, self.n - self.overlap
        last = int(min(np.searchsorted(m.path_m, max_path_m), m.svd.shape[1]))
        starts = [0] if mode == "native" else list(range(0, max(last - n, 0) + 1, step))
        if mode != "native" and starts[-1] + n < last:
            starts.append(last - n)
        half = self.overlap // 2
        for k, s0 in enumerate(starts):
            sup = np.sqrt(m.svd[:, s0:s0 + n])
            raw = np.sqrt(m.raw[:, s0:s0 + n])
            filt = self.stage((link, s0), sup, raw, time_s) ** 2
            lo = 0 if k == 0 else half
            hi = n if k == len(starts) - 1 else n - half
            out[:, s0 + lo:s0 + hi] = filt[:, lo:hi]
        return out
