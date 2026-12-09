"""Micro-motion of targets: the moving parts that give each class its Doppler signature.

Each model returns, for a body position and heading at time ``t``, extra point scatterers
``[(position, relative_amplitude)]`` that move around the body: swinging arms and legs (pedestrian), an
extended body with wheels (car), a small chassis with wheels (robot), rotor blade tips (multirotor drone),
a propeller (fixed wing) and flapping wings (bird). The body itself stays the target's own point.

Amplitudes are relative to the body's echo (linear, field), values chosen as engineering assumptions in the
spirit of 3GPP TR 38.901's target models, not measurements. All motion is deterministic given the
target's phase offsets, so a capture stays reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MODELS = ("human", "car", "robot", "multirotor", "fixed_wing", "bird")


def _frame(heading):
    f = np.asarray(heading, float)
    f[2] = 0.0
    n = np.linalg.norm(f)
    f = f / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])
    left = np.array([-f[1], f[0], 0.0])
    return f, left, np.array([0.0, 0.0, 1.0])


@dataclass
class MicroMotion:
    model: str
    speed_mps: float = 1.4
    rotor_rps: float = 100.0          # multirotor: revolutions per second (6000 rpm)
    n_rotors: int = 4
    n_blades: int = 2
    blade_m: float = 0.12
    arm_m: float = 0.18               # rotor hub distance from the body centre
    blade_amp: float = 0.08           # blade tip echo relative to the body (field)
    flap_hz: float = 6.0
    phase: float = 0.0
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.model not in MODELS:
            raise ValueError(f"micro-motion model must be one of {MODELS}")

    def scatterers(self, body, heading, t: float) -> list:
        body = np.asarray(body, float)
        f, left, up = _frame(heading)
        m = self.model
        if m == "human":
            fg = max(self.speed_mps, 0.3) / 1.4                 # about one stride per 1.4 m
            w = 2 * np.pi * fg * t + self.phase
            return [(body + f * 0.35 * np.sin(w) + left * 0.2 + up * 0.0, 0.30),          # right arm
                    (body - f * 0.35 * np.sin(w) - left * 0.2 + up * 0.0, 0.30),          # left arm
                    (body - f * 0.45 * np.sin(w) + left * 0.1 - up * 0.6, 0.40),          # right leg
                    (body + f * 0.45 * np.sin(w) - left * 0.1 - up * 0.6, 0.40)]          # left leg
        if m == "car":
            rot = 2 * np.pi * self.speed_mps / (2 * np.pi * 0.32) * t + self.phase       # wheel radius 0.32 m
            pts = [(body + f * 1.9, 0.6), (body - f * 1.9, 0.5), (body + left * 0.85, 0.4), (body - left * 0.85, 0.4)]
            for s1 in (1.3, -1.3):
                for s2 in (0.8, -0.8):
                    hub = body + f * s1 + left * s2 - up * 0.45
                    pts.append((hub + 0.3 * (f * np.cos(rot) + up * np.sin(rot)), 0.08))
            return pts
        if m == "robot":
            rot = 2 * np.pi * self.speed_mps / (2 * np.pi * 0.1) * t + self.phase       # wheel radius 0.1 m
            return [(body + f * 0.3, 0.5), (body - f * 0.3, 0.5)] + [
                (body + left * s * 0.25 - up * 0.2 + 0.1 * (f * np.cos(rot) + up * np.sin(rot)), 0.1) for s in (1, -1)]
        if m == "multirotor":
            pts = []
            for r in range(self.n_rotors):
                a = 2 * np.pi * (r + 0.5) / self.n_rotors
                hub = body + self.arm_m * (f * np.cos(a) + left * np.sin(a)) + up * 0.03
                spin = (1 if r % 2 == 0 else -1) * 2 * np.pi * self.rotor_rps * t + self.phase + r
                for b in range(self.n_blades):
                    ang = spin + 2 * np.pi * b / self.n_blades
                    pts.append((hub + self.blade_m * (f * np.cos(ang) + left * np.sin(ang)), self.blade_amp))
            return pts
        if m == "fixed_wing":
            spin = 2 * np.pi * self.rotor_rps * t + self.phase
            nose = body + f * 0.5
            return [(nose + self.blade_m * (left * np.cos(spin + b * np.pi) + up * np.sin(spin + b * np.pi)), self.blade_amp)
                    for b in range(2)] + [(body + left * 0.7, 0.3), (body - left * 0.7, 0.3)]
        # bird
        w = 2 * np.pi * self.flap_hz * t + self.phase
        return [(body + left * 0.25 + up * 0.12 * np.sin(w), 0.35), (body - left * 0.25 + up * 0.12 * np.sin(w), 0.35)]
