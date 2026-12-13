"""5G NR numerology, gNB nodes, antenna arrays and sensing links."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

C = 299_792_458.0
K_B = 1.380649e-23


@dataclass
class NRConfig:
    """FR1 n78 carrier used as the sensing waveform.

    Sensing works on a comb of known reference REs (PRS / CSI-RS / SRS style).
    One sensing occasion per slot builds the range-Doppler CPI; a burst of
    consecutive OFDM symbols is used for micro-Doppler classification.
    """

    fc: float = 3.5e9
    scs: float = 30e3
    n_prb: int = 273            # 100 MHz at 30 kHz SCS
    comb: int = 2               # sensing RE every 2nd subcarrier
    n_slow: int = 128           # sensing occasions per CPI
    pri: float = 0.5e-3         # one occasion per slot (30 kHz SCS)
    burst_len: int = 2048       # consecutive symbols for micro-Doppler (73 ms)
    n_fft_range: int = 2048
    max_path_m: float | None = None  # path length kept after the range FFT; None = full unambiguous path (c / delta_f)
    noise_figure_db: float = 5.0
    temp_k: float = 290.0

    @property
    def wavelength(self) -> float:
        return C / self.fc

    @property
    def n_sc_total(self) -> int:
        return self.n_prb * 12

    @property
    def n_sc(self) -> int:
        return self.n_sc_total // self.comb

    @property
    def delta_f(self) -> float:
        return self.scs * self.comb

    @property
    def bandwidth(self) -> float:
        return self.n_sc_total * self.scs

    @property
    def t_sym(self) -> float:
        return (1.0 / self.scs) * (1.0 + 0.0703)  # normal CP

    @property
    def path_bin(self) -> float:
        """Bistatic path-length per range FFT bin (monostatic range = half)."""
        return C / (self.n_fft_range * self.delta_f)

    @property
    def n_range_keep(self) -> int:
        if self.max_path_m is None:
            return self.n_fft_range
        return min(self.n_fft_range, int(np.ceil(self.max_path_m / self.path_bin)))

    @property
    def max_path_kept_m(self) -> float:
        """Longest bistatic path processed (monostatic range is half of it)."""
        return self.n_range_keep * self.path_bin

    @property
    def doppler_axis(self) -> np.ndarray:
        m = self.n_slow
        return (np.arange(m) - m // 2) / (m * self.pri)

    @property
    def noise_per_re_w(self) -> float:
        return K_B * self.temp_k * self.scs * 10 ** (self.noise_figure_db / 10)

    def summary(self) -> dict:
        lam = self.wavelength
        return {
            "carrier_GHz": self.fc / 1e9,
            "bandwidth_MHz": self.bandwidth / 1e6,
            "sensing_REs_per_symbol": self.n_sc,
            "mono_range_resolution_m": C / (2 * self.bandwidth),
            "mono_max_unambiguous_range_m": C / (2 * self.delta_f),
            "CPI_ms": self.n_slow * self.pri * 1e3,
            "mono_velocity_resolution_mps": lam / 2 / (self.n_slow * self.pri),
            "mono_max_radial_speed_mps": lam / 4 / self.pri,
            "burst_PRF_kHz": 1 / self.t_sym / 1e3,
            "burst_ms": self.burst_len * self.t_sym * 1e3,
        }


@dataclass
class ArrayCfg:
    n_h: int = 8
    n_v: int = 4
    spacing_wl: float = 0.5
    element_gain_dbi: float = 6.0
    spacing_v_wl: float | None = None   # vertical spacing (TR 38.765 panel: 0.8); None = spacing_wl

    @property
    def n(self) -> int:
        return self.n_h * self.n_v


@dataclass
class Node:
    """A radio unit (RU) on a gNB sector. Local frame: x = boresight, y = left, z = up.

    ``rx_only`` marks a dedicated sensing RU whose transmitter is disabled: it is
    mounted next to the access RU of the same site and receives the echo of the
    access RU's downlink (co-sited monostatic), or the downlink of another site
    (bistatic). ``site`` groups RUs that share one clock and one baseband.
    """

    name: str
    pos: tuple
    boresight_az_deg: float
    tx_power_dbm: float = 46.0   # total over the carrier
    tx_gain_dbi: float = 17.0    # wide sensing beam gain over the sector
    array: ArrayCfg = field(default_factory=ArrayCfg)
    rx_only: bool = False
    site: str = ""

    def __post_init__(self):
        self.pos = np.asarray(self.pos, dtype=float)
        if not self.site:
            self.site = self.name
        a = np.deg2rad(self.boresight_az_deg)
        ex = np.array([np.cos(a), np.sin(a), 0.0])
        ez = np.array([0.0, 0.0, 1.0])
        ey = np.cross(ez, ex)
        self.R = np.stack([ex, ey, ez], axis=1)  # columns = local axes in global

    def to_local(self, u: np.ndarray) -> np.ndarray:
        return u @ self.R

    def to_global(self, u_local: np.ndarray) -> np.ndarray:
        return u_local @ self.R.T

    def element_gain(self, u_global: np.ndarray) -> np.ndarray:
        ul = self.to_local(np.atleast_2d(u_global))
        g = np.clip(ul[:, 0], 0.0, None) ** 1.5
        return 10 ** (self.array.element_gain_dbi / 10) * np.maximum(g, 1e-3)

    def tx_gain(self, u_global: np.ndarray) -> np.ndarray:
        ul = self.to_local(np.atleast_2d(u_global))
        g = np.clip(ul[:, 0], 0.0, None) ** 2
        return 10 ** (self.tx_gain_dbi / 10) * np.maximum(g, 1e-3)

    def steering(self, u_global: np.ndarray) -> np.ndarray:
        """Steering vectors, shape (len(u), n_h*n_v), index = ih*n_v + iv."""
        ul = self.to_local(np.atleast_2d(u_global))
        d = self.array.spacing_wl
        dv = d if self.array.spacing_v_wl is None else self.array.spacing_v_wl
        ih = np.arange(self.array.n_h)
        iv = np.arange(self.array.n_v)
        ph = np.exp(2j * np.pi * d * ih[None, :] * ul[:, 1:2])
        pv = np.exp(2j * np.pi * dv * iv[None, :] * ul[:, 2:3])
        return (ph[:, :, None] * pv[:, None, :]).reshape(len(ul), -1)

    def p_re_w(self, cfg: NRConfig) -> float:
        return 10 ** ((self.tx_power_dbm - 30) / 10) / cfg.n_sc_total


@dataclass
class TxBeam:
    """A directed transmit sensing beam (Gaussian main lobe)."""

    az_deg: float
    el_deg: float
    hpbw_az_deg: float = 30.0
    hpbw_el_deg: float = 15.0
    efficiency: float = 0.7

    @property
    def gain_lin(self) -> float:
        return self.efficiency * 41253.0 / (self.hpbw_az_deg * self.hpbw_el_deg)

    def gain(self, u_global: np.ndarray) -> np.ndarray:
        u = np.atleast_2d(u_global)
        az = np.degrees(np.arctan2(u[:, 1], u[:, 0]))
        el = np.degrees(np.arcsin(np.clip(u[:, 2], -1, 1)))
        daz = (az - self.az_deg + 180) % 360 - 180
        de = el - self.el_deg
        g = np.exp(-4 * np.log(2) * ((daz / self.hpbw_az_deg) ** 2 + (de / self.hpbw_el_deg) ** 2))
        return self.gain_lin * np.maximum(g, 10 ** (-25 / 10))   # -25 dB sidelobe floor


@dataclass
class Link:
    """A sensing link: ``tx`` illuminates, ``rx`` receives.

    Same site (shared clock) = monostatic, whether ``rx`` is the same RU
    (ideal full duplex) or a co-sited receive-only sensing RU.
    """

    tx: Node
    rx: Node
    # Bistatic impairments (ignored for monostatic, which shares one clock)
    timing_offset_ns: float = 0.0
    cfo_hz: float = 0.0
    # Monostatic full-duplex leakage after antenna isolation + cancellation
    si_isolation_db: float = 110.0
    si_jitter: float = 3e-4

    tx_beam: TxBeam | None = None

    @property
    def monostatic(self) -> bool:
        return self.tx is self.rx or self.tx.site == self.rx.site

    def tx_gain(self, u_global: np.ndarray) -> np.ndarray:
        """Transmit gain toward u: the scheduled sensing beam, or the wide sector beam."""
        if self.tx_beam is not None:
            ul = self.tx.to_local(np.atleast_2d(u_global))
            front = (ul[:, 0] > 0).astype(float) + 1e-3
            return self.tx_beam.gain(u_global) * front
        return self.tx.tx_gain(u_global)

    @property
    def name(self) -> str:
        return f"{self.tx.name}->{self.rx.name}"

    @property
    def baseline(self) -> float:
        return float(np.linalg.norm(self.tx.pos - self.rx.pos))
