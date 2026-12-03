"""O-RAN 7.2x fronthaul tap: receive IQ forwarded to the GPU sensing processor.

The sensing RU sends frequency-domain IQ per PRB over eCPRI. Before the GPU
sees it, the samples have been through:
  1. AGC / digital gain to a fixed-point full scale (back-off from the RMS)
  2. 16-bit I/Q quantization
  3. optional block floating point (BFP) compression: one shared exponent per
     PRB block and ``iq_width``-bit mantissas (O-RAN CUS-plane compression)

Quantization noise sits a fixed number of dB below the strongest signal in
each block. In sensing the strongest signal is static clutter or the
transmitter leakage, so a too-narrow mantissa raises the floor under small
drones. ``fronthaul_tap`` applies these steps; ``transport_bits_per_cpi`` gives
the data volume.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from . import backend as B


@dataclass
class FronthaulCfg:
    iq_width: int | None = 12       # BFP mantissa bits; None = plain 16-bit (9 breaks bistatic LoS links)
    backoff_db: float = 12.0        # full scale above the per-symbol RMS
    block_res: int = 6              # sensing REs per PRB on a comb-2 pattern
    exponent_bits: int = 4


def _quantize_bfp(v, width: int, block: int):
    """v: real int-valued array (..., K) on the backend -> BFP-reconstructed."""
    xp = B.xp()
    K = v.shape[-1]
    nb = K // block
    head = v[..., :nb * block].reshape(*v.shape[:-1], nb, block)
    mx = xp.abs(head).max(axis=-1, keepdims=True)
    lim = 2 ** (width - 1) - 1
    shift = xp.maximum(0, xp.ceil(xp.log2((mx + 1) / lim))).astype(xp.float32)
    step = 2.0 ** shift
    q = xp.clip(xp.round(head / step), -lim - 1, lim) * step
    out = v.copy()
    out[..., :nb * block] = q.reshape(*v.shape[:-1], nb * block)
    return out


def fronthaul_tap(H, fh: FronthaulCfg):
    """Apply AGC, 16-bit and optional BFP quantization to H (A, M, K)."""
    xp = B.xp()
    rms = xp.sqrt(xp.mean(xp.abs(H) ** 2, axis=-1, keepdims=True)) + 1e-30
    fs = rms * 10 ** (fh.backoff_db / 20)
    x = H / fs
    full = 32767.0
    re = xp.clip(xp.round(x.real * full), -32768, 32767)
    im = xp.clip(xp.round(x.imag * full), -32768, 32767)
    if fh.iq_width is not None and fh.iq_width < 16:
        re = _quantize_bfp(re, fh.iq_width, fh.block_res)
        im = _quantize_bfp(im, fh.iq_width, fh.block_res)
    return ((re + 1j * im) / full * fs).astype(xp.complex64)


def transport_bits_per_cpi(n_ant: int, n_occ: int, n_re: int, fh: FronthaulCfg) -> float:
    """Raw IQ bits that one sensing RU forwards per CPI (sensing REs only)."""
    w = 16 if fh.iq_width is None else fh.iq_width
    blocks = n_re / fh.block_res
    per_symbol = n_re * 2 * w + (0 if fh.iq_width is None else blocks * fh.exponent_bits)
    return n_ant * n_occ * per_symbol
