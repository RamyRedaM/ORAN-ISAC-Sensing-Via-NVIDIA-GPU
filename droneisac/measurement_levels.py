"""Sensing measurement levels of TR 38.765 and their quantisation (Tier 4, item 4.3).

TR 38.765 clause 5 defines what a gNB can report to the sensing function:
  A  raw channel per port and symbol, B  delay / Doppler / angle profiles,
  C  per detected path or point (C1: delay, Doppler, 3-D angle, power / confidence),
  D  object states {position, velocity} in the global coordinate system (D1 to D4).
RAN1 asked that quantisation of Levels C and D reuse existing encodings: TS 23.032 / TS 38.455 for
position and velocity, TS 38.133 style timing units for delay, and as many bits for Doppler as for
radial velocity. This module implements those encodings for the simulator's reports:

Level C1, per detected path (``LevelC``):
  path delay   unsigned, unit 2^k Tc (Tc = 1 / (480 kHz x 4096) = 0.509 ns, TS 38.211), k = 2
  path rate    signed, unit 1 km/h of radial velocity (TS 23.032 speed unit), Doppler sent as a rate
  azimuth      0 to 359.9 deg in 0.1 deg, zenith 0 to 179.9 deg in 0.1 deg (TS 38.455 angle steps)
  power / SNR  0.5 dB steps (this project's choice; TR 38.765 leaves confidence open)
Level D, per object (``LevelD``):
  position     TS 23.032 ellipsoid point with altitude: latitude 1 + 23 bits, longitude 24 bits,
               altitude 1 + 15 bits in 1 m, about a reference point (local east-north-up mapping)
  velocity     TS 23.032 horizontal with vertical velocity: speed 11 bits in 1 km/h, bearing 9 bits
               in 1 deg, vertical direction 1 bit and speed 8 bits in 1 km/h

The bit counts are those of the field encodings (TS 23.032 velocity carries a 4-bit type header);
per-report headers (timestamp, measurement ID) are counted once per report.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

C = 299_792_458.0
TC_S = 1.0 / (480e3 * 4096)               # NR basic time unit, TS 38.211
KMH = 1000.0 / 3600.0
WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3

HEADER_BITS = 32 + 16                     # timestamp (ms) + sensing measurement ID


# --------------------------------------------------------------------------- Level C
@dataclass
class LevelC:
    delay_k: int = 2                      # delay unit = 2^k Tc
    angle_step_deg: float = 0.1
    rate_step_mps: float = KMH            # 1 km/h of radial velocity
    power_step_db: float = 0.5

    @property
    def path_step_m(self) -> float:
        return C * TC_S * 2 ** self.delay_k

    @property
    def bits_per_path(self) -> int:
        # delay 16, rate 1 + 11, azimuth 12, zenith 11, power 8
        return 16 + 12 + 12 + 11 + 8

    def quantize(self, d: dict) -> dict:
        """A detection dict as the simulator reports it -> the same dict after Level C1 quantisation."""
        q = dict(d)
        q["path"] = float(np.round(d["path"] / self.path_step_m) * self.path_step_m)
        if np.isfinite(d.get("path_rate", np.nan)):
            # path rate = 2 x radial velocity for monostatic; the radial velocity carries the 1 km/h unit
            step = self.rate_step_mps * (2.0 if d.get("mono", False) else 1.0)
            q["path_rate"] = float(np.round(d["path_rate"] / step) * step)
        u = np.asarray(d["u"], float)
        az = np.degrees(np.arctan2(u[1], u[0])) % 360.0
        zen = np.degrees(np.arccos(np.clip(u[2], -1, 1)))
        az = np.round(az / self.angle_step_deg) * self.angle_step_deg
        zen = np.round(zen / self.angle_step_deg) * self.angle_step_deg
        a, z = np.radians(az), np.radians(zen)
        q["u"] = np.array([np.sin(z) * np.cos(a), np.sin(z) * np.sin(a), np.cos(z)])
        q["snr_db"] = float(np.round(d["snr_db"] / self.power_step_db) * self.power_step_db)
        return q

    def report_bits(self, n_paths: int) -> int:
        return HEADER_BITS + n_paths * self.bits_per_path


# --------------------------------------------------------------------------- Level D
def _radii(lat_rad):
    s = np.sin(lat_rad)
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * s * s)                 # prime vertical
    m = WGS84_A * (1 - WGS84_E2) / (1 - WGS84_E2 * s * s) ** 1.5  # meridian
    return m, n


@dataclass
class LevelD:
    ref_lat_deg: float = 25.0             # reference point of the local frame (any; results do not depend on it)
    ref_lon_deg: float = 55.0
    ref_alt_m: float = 0.0

    LAT_UNIT = 90.0 / 2 ** 23             # TS 23.032: N = floor(2^23 x |lat| / 90)
    LON_UNIT = 360.0 / 2 ** 24            # TS 23.032: N = floor(2^24 x lon / 360)
    BITS_POSITION = 1 + 23 + 24 + 1 + 15
    BITS_VELOCITY = 4 + 11 + 9 + 1 + 8

    @property
    def bits_per_object(self) -> int:
        return 16 + self.BITS_POSITION + self.BITS_VELOCITY      # object ID + position + velocity

    def to_geodetic(self, p):
        lat0 = np.radians(self.ref_lat_deg)
        m, n = _radii(lat0)
        lat = self.ref_lat_deg + np.degrees(p[1] / m)
        lon = self.ref_lon_deg + np.degrees(p[0] / (n * np.cos(lat0)))
        return lat, lon, self.ref_alt_m + p[2]

    def to_local(self, lat, lon, alt):
        lat0 = np.radians(self.ref_lat_deg)
        m, n = _radii(lat0)
        return np.array([np.radians(lon - self.ref_lon_deg) * n * np.cos(lat0),
                         np.radians(lat - self.ref_lat_deg) * m, alt - self.ref_alt_m])

    def encode(self, pos, vel) -> dict:
        lat, lon, alt = self.to_geodetic(np.asarray(pos, float))
        v = np.asarray(vel, float)
        sp = float(np.hypot(v[0], v[1]))
        return {"lat_sign": int(lat < 0), "lat_n": int(np.floor(abs(lat) / self.LAT_UNIT)),
                "lon_n": int(np.floor(lon / self.LON_UNIT)) % 2 ** 24,
                "alt_dir": int(alt < 0), "alt_m": int(min(round(abs(alt)), 2 ** 15 - 1)),
                "h_speed_kmh": int(min(round(sp / KMH), 2 ** 11 - 1)),
                "bearing_deg": int(round(np.degrees(np.arctan2(v[0], v[1]))) % 360),  # clockwise from north
                "v_dir": int(v[2] < 0), "v_speed_kmh": int(min(round(abs(v[2]) / KMH), 2 ** 8 - 1))}

    def decode(self, e: dict):
        # TS 23.032 decodes to the centre of the coded interval
        lat = (e["lat_n"] + 0.5) * self.LAT_UNIT * (-1 if e["lat_sign"] else 1)
        lon_n = e["lon_n"] if e["lon_n"] < 2 ** 23 else e["lon_n"] - 2 ** 24
        lon = (lon_n + 0.5) * self.LON_UNIT
        alt = e["alt_m"] * (-1 if e["alt_dir"] else 1)
        sp = e["h_speed_kmh"] * KMH
        b = np.radians(e["bearing_deg"])
        vz = e["v_speed_kmh"] * KMH * (-1 if e["v_dir"] else 1)
        return self.to_local(lat, lon, alt), np.array([sp * np.sin(b), sp * np.cos(b), vz])

    def quantize(self, pos, vel):
        return self.decode(self.encode(pos, vel))

    def report_bits(self, n_objects: int) -> int:
        return HEADER_BITS + n_objects * self.bits_per_object


# --------------------------------------------------------------------------- report sizes per level
def level_sizes(n_ant: int, n_slow: int, n_sc: int, n_range: int, n_paths: int, n_objects: int,
                iq_bits: int = 16, profile_bits: int = 16) -> dict:
    """Bits per sensing report (one CPI, one link) at each level.
    A: complex channel per antenna, occasion and subcarrier (A2); B: delay-Doppler power profile per
    antenna (B1, real values); C: per path (C1); D: per object (D3/D4)."""
    return {"A_bits": HEADER_BITS + n_ant * n_slow * n_sc * 2 * iq_bits,
            "B_bits": HEADER_BITS + n_ant * n_slow * n_range * profile_bits,
            "C_bits": LevelC().report_bits(n_paths),
            "D_bits": LevelD().report_bits(n_objects)}
