"""Physical target models: drones of different shapes and materials, birds, cars.

Each target is a set of point scatterers:
  * rigid parts (shell, arms, battery, motors, electronics, payload)
  * rotating parts (propeller blades, motor bells, wheels) that create micro-Doppler

The radar cross-section of each part is its metal-equivalent (PEC) RCS times
the power reflectivity of its material. Dielectrics (plastic, PLA, foam,
fiberglass) reflect far less than metal, and thin shells reflect less again,
which is why a plastic drone looks small. Its battery, motors and PCB are
still metal, which is what keeps it visible. All values are engineering
assumptions to be replaced by measured or full-wave RCS data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .config import C

# --------------------------------------------------------------------------
# Materials
# --------------------------------------------------------------------------
MATERIALS = {
    # name: (relative permittivity or None for conductor, conductor reflectivity)
    "metal": (None, 1.0),
    "carbon_fiber": (None, 0.7),      # conductive CFRP, about -1.5 dB vs PEC
    "fiberglass": (4.5, None),
    "abs_plastic": (2.8, None),
    "polycarbonate": (2.9, None),
    "nylon": (3.2, None),
    "pla_printed": (2.3, None),       # effective value with partial infill
    "epp_foam": (1.06, None),
    "tissue": (None, 0.6),            # bird body (wet tissue, high permittivity)
}


def material_reflectivity(name: str, thickness_m: float, wavelength: float) -> float:
    """Power reflectivity relative to a perfect conductor.

    Conductors use a fixed factor. Dielectrics use the smaller of the
    half-space Fresnel value and the thin-sheet value (pi*t*(eps-1)/lambda)^2,
    so thin plastic gets more visible as frequency rises (FR2 > FR1).
    """
    eps, cond = MATERIALS[name]
    if eps is None:
        return float(cond)
    s = np.sqrt(eps)
    half_space = ((s - 1) / (s + 1)) ** 2
    if thickness_m <= 0:
        return float(half_space)
    thin = (np.pi * thickness_m * (eps - 1) / wavelength) ** 2
    return float(min(half_space, thin))


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
@dataclass
class Part:
    name: str
    offset: tuple            # body frame (x forward, y left, z up), metres
    rcs_pec_m2: float        # metal-equivalent RCS
    material: str = "metal"
    thickness_m: float = 0.0
    fluct_db: float = 2.0    # log-normal aspect fluctuation per CPI and link


@dataclass
class Rotor:
    name: str
    hub: tuple
    radius: float
    root: float
    chord: float
    rpm: float
    n_blades: int = 2
    material: str = "nylon"
    thickness_m: float = 0.001
    direction: int = 1
    axis: tuple = (0.0, 0.0, 1.0)
    n_pts: int = 6
    active_when: str = "always"   # always | hover | cruise
    flash_rcs_pec_m2: float | None = None   # override (e.g. motor bell features)


@dataclass
class Flapper:
    """Bird wings: two scatterers oscillating vertically."""

    span_offset: float = 0.15
    amplitude: float = 0.12
    freq_hz: float = 5.0
    rcs_m2: float = 0.003


@dataclass
class TargetSpec:
    name: str
    cls: str                       # multirotor | fixed_wing | bird | vehicle
    airframe: str                  # human-readable airframe material
    parts: list = field(default_factory=list)
    rotors: list = field(default_factory=list)
    flapper: Flapper | None = None
    speed_range: tuple = (0.0, 15.0)
    alt_range: tuple = (20.0, 150.0)
    description: str = ""


def _quad_motor_bells(r_arm: float, rpm: float, bell_r: float, feature_rcs: float, n: int = 4):
    """Motor bells: metal rotors with screw heads / magnet gaps that modulate
    the return regardless of the airframe and propeller material."""
    out = []
    for i in range(n):
        a = 2 * np.pi * (i + 0.5) / n
        out.append(Rotor(f"bell{i}", (r_arm * np.cos(a), r_arm * np.sin(a), 0.02), bell_r, bell_r * 0.6,
                         0.005, rpm, n_blades=3, material="metal", direction=(-1) ** i, n_pts=1,
                         flash_rcs_pec_m2=feature_rcs))
    return out


def _quad_props(r_arm: float, radius: float, chord: float, rpm: float, material: str, thick: float,
                n_blades: int = 2, n: int = 4, active_when: str = "always"):
    out = []
    for i in range(n):
        a = 2 * np.pi * (i + 0.5) / n
        out.append(Rotor(f"prop{i}", (r_arm * np.cos(a), r_arm * np.sin(a), 0.05), radius, 0.012,
                         chord, rpm * (1 + 0.03 * (i - 1.5)), n_blades=n_blades, material=material,
                         thickness_m=thick, direction=(-1) ** i, active_when=active_when))
    return out


def library() -> dict[str, TargetSpec]:
    L: dict[str, TargetSpec] = {}

    L["mini_quad_plastic"] = TargetSpec(
        "mini_quad_plastic", "multirotor", "ABS / polycarbonate shell, plastic props",
        parts=[Part("shell", (0, 0, 0), 0.05, "abs_plastic", 0.0015, 3.0),
               Part("battery", (-0.02, 0, -0.01), 0.012, "metal", 0, 2.0),
               Part("pcb", (0.02, 0, 0.01), 0.003, "metal", 0, 2.0),
               Part("camera", (0.07, 0, -0.01), 0.002, "metal", 0, 2.0)]
              + [Part(f"motor{i}", (0.1 * np.cos(2 * np.pi * (i + .5) / 4), 0.1 * np.sin(2 * np.pi * (i + .5) / 4), 0.02),
                      0.002, "metal", 0, 1.0) for i in range(4)],
        rotors=_quad_props(0.1, 0.075, 0.012, 9500, "polycarbonate", 0.001)
        + _quad_motor_bells(0.1, 9500, 0.011, 2e-4),
        speed_range=(0, 12), alt_range=(20, 120),
        description="Sub-250 g consumer quad, plastic everywhere except electronics")

    L["printed_pla_quad"] = TargetSpec(
        "printed_pla_quad", "multirotor", "3D-printed PLA frame, plastic props",
        parts=[Part("frame", (0, 0, 0), 0.08, "pla_printed", 0.002, 3.0),
               Part("battery", (0, 0, 0.03), 0.02, "metal", 0, 2.0),
               Part("fc_esc", (0, 0, 0.01), 0.004, "metal", 0, 2.0)]
              + [Part(f"motor{i}", (0.15 * np.cos(2 * np.pi * (i + .5) / 4), 0.15 * np.sin(2 * np.pi * (i + .5) / 4), 0.02),
                      0.004, "metal", 0, 1.0) for i in range(4)],
        rotors=_quad_props(0.15, 0.09, 0.015, 8000, "nylon", 0.0015)
        + _quad_motor_bells(0.15, 8000, 0.014, 3e-4),
        speed_range=(0, 18), alt_range=(20, 150),
        description="DIY 7-inch quad, printed airframe, hard to see by design")

    L["fpv_carbon"] = TargetSpec(
        "fpv_carbon", "multirotor", "Carbon-fiber plates, plastic props",
        parts=[Part("cf_plates", (0, 0, 0), 0.03, "carbon_fiber", 0, 3.0),
               Part("battery", (0, 0, 0.03), 0.01, "metal", 0, 2.0),
               Part("stack", (0, 0, 0.015), 0.003, "metal", 0, 2.0)]
              + [Part(f"motor{i}", (0.09 * np.cos(2 * np.pi * (i + .5) / 4), 0.09 * np.sin(2 * np.pi * (i + .5) / 4), 0.02),
                      0.003, "metal", 0, 1.0) for i in range(4)],
        rotors=_quad_props(0.09, 0.0635, 0.012, 22000, "polycarbonate", 0.001, n_blades=3)
        + _quad_motor_bells(0.09, 22000, 0.012, 2e-4),
        speed_range=(10, 35), alt_range=(10, 80),
        description="5-inch FPV racer / strike drone, very fast and agile")

    L["hexa_carbon_heavy"] = TargetSpec(
        "hexa_carbon_heavy", "multirotor", "Carbon-fiber frame, carbon props, metal payload",
        parts=[Part("cf_frame", (0, 0, 0), 0.3, "carbon_fiber", 0, 3.0),
               Part("battery", (0, 0, 0.05), 0.15, "metal", 0, 2.0),
               Part("payload", (0, 0, -0.2), 0.05, "metal", 0, 3.0)]
              + [Part(f"motor{i}", (0.6 * np.cos(2 * np.pi * i / 6), 0.6 * np.sin(2 * np.pi * i / 6), 0.04),
                      0.02, "metal", 0, 1.0) for i in range(6)],
        rotors=[Rotor(f"prop{i}", (0.6 * np.cos(2 * np.pi * i / 6), 0.6 * np.sin(2 * np.pi * i / 6), 0.08),
                      0.38, 0.03, 0.05, 3500 * (1 + 0.02 * (i - 2.5)), 2, "carbon_fiber", 0.004, (-1) ** i)
                for i in range(6)],
        speed_range=(0, 15), alt_range=(20, 150),
        description="Heavy-lift hexacopter (agri / cargo), large and conductive")

    L["fixed_wing_foam"] = TargetSpec(
        "fixed_wing_foam", "fixed_wing", "EPP foam airframe, nylon pusher prop",
        parts=[Part("foam_airframe", (0, 0, 0), 0.3, "epp_foam", 0.008, 4.0),
               Part("battery", (0.1, 0, 0), 0.02, "metal", 0, 2.0),
               Part("motor", (-0.35, 0, 0), 0.004, "metal", 0, 1.0),
               Part("servos_pcb", (0, 0, 0), 0.003, "metal", 0, 2.0)],
        rotors=[Rotor("pusher", (-0.38, 0, 0), 0.1, 0.015, 0.018, 10000, 2, "nylon", 0.0015, 1,
                      axis=(1.0, 0.0, 0.0))],
        speed_range=(14, 24), alt_range=(50, 200),
        description="1.2 m span foam fixed-wing, low RCS airframe")

    L["vtol_fiberglass"] = TargetSpec(
        "vtol_fiberglass", "fixed_wing", "Fiberglass VTOL, lift props stop in cruise",
        parts=[Part("fiberglass_shell", (0, 0, 0), 0.5, "fiberglass", 0.002, 4.0),
               Part("battery", (0, 0, 0), 0.05, "metal", 0, 2.0),
               Part("payload", (0.2, 0, -0.08), 0.02, "metal", 0, 2.0)]
              + [Part(f"lift_motor{i}", (0.45 * np.cos(2 * np.pi * (i + .5) / 4), 0.45 * np.sin(2 * np.pi * (i + .5) / 4), 0.03),
                      0.008, "metal", 0, 1.0) for i in range(4)],
        rotors=_quad_props(0.45, 0.2, 0.025, 5000, "carbon_fiber", 0.002, active_when="hover")
        + [Rotor("pusher", (-0.6, 0, 0), 0.15, 0.02, 0.025, 7000, 2, "carbon_fiber", 0.002, 1,
                 axis=(1.0, 0.0, 0.0), active_when="cruise")],
        speed_range=(16, 28), alt_range=(60, 200),
        description="Hybrid VTOL mapping / long-range drone")

    L["bird"] = TargetSpec(
        "bird", "bird", "Biological",
        parts=[Part("body", (0, 0, 0), 0.01, "tissue", 0, 4.0)],
        flapper=Flapper(),
        speed_range=(6, 16), alt_range=(10, 120),
        description="Pigeon-size bird (main false-alarm source)")

    L["car"] = TargetSpec(
        "car", "vehicle", "Metal",
        parts=[Part("body", (0, 0, 0), 10.0, "metal", 0, 5.0)],
        rotors=[Rotor(f"wheel{i}", (sx * 1.3, sy * 0.8, -0.4), 0.3, 0.2, 0.2, 0.0, 5, "metal", 0, 1,
                      axis=(0.0, 1.0, 0.0), n_pts=1, flash_rcs_pec_m2=0.01)
                for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)])],
        speed_range=(8, 25), alt_range=(1, 1),
        description="Passenger car on a road")
    return L


def mean_rcs_breakdown(spec: TargetSpec, wavelength: float) -> dict:
    """Average (incoherent) RCS split into rigid parts and rotating parts."""
    rigid = {}
    for p in spec.parts:
        rigid[p.name] = p.rcs_pec_m2 * material_reflectivity(p.material, p.thickness_m, wavelength)
    rot = 0.0
    for r in spec.rotors:
        rot += r.n_blades * _blade_flash_rcs(r, wavelength) * \
            material_reflectivity(r.material, r.thickness_m, wavelength) / max(r.n_pts, 1)
    if spec.flapper:
        rot += 2 * spec.flapper.rcs_m2
    total = sum(rigid.values()) + rot
    metal_parts = sum(v for k, v in rigid.items()
                      if MATERIALS[[p for p in spec.parts if p.name == k][0].material][0] is None)
    return {"total_m2": total, "total_dbsm": 10 * np.log10(total), "rotating_m2": rot,
            "rigid": rigid, "conductive_share": metal_parts / total}


def _blade_flash_rcs(r: Rotor, wavelength: float) -> float:
    if r.flash_rcs_pec_m2 is not None:
        return r.flash_rcs_pec_m2
    area = (r.radius - r.root) * r.chord
    return 4 * np.pi * area ** 2 / wavelength ** 2


# --------------------------------------------------------------------------
# Trajectories and target instances
# --------------------------------------------------------------------------
class Trajectory:
    """Piecewise-linear waypoints (time, x, y, z)."""

    def __init__(self, waypoints):
        w = np.asarray(waypoints, dtype=float)
        self.t = w[:, 0]
        self.p = w[:, 1:4]

    def pos(self, t):
        t = np.atleast_1d(t)
        return np.stack([np.interp(t, self.t, self.p[:, i]) for i in range(3)], axis=-1)

    def vel(self, t):
        t = np.atleast_1d(t)
        dt = 1e-3
        return (self.pos(t + dt) - self.pos(t - dt)) / (2 * dt)


def _rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _basis(axis):
    n = np.asarray(axis, float)
    n = n / np.linalg.norm(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2


@dataclass
class Target:
    spec: TargetSpec
    traj: Trajectory
    tid: int = 0
    phase_seed: int = 0

    def position(self, t):
        return self.traj.pos(t)

    def velocity(self, t):
        return self.traj.vel(t)

    def scatterers(self, t: np.ndarray, wavelength: float, rng: np.random.Generator):
        """Scatterer positions (S, M, 3) and real amplitudes sqrt(RCS) (S,)."""
        t = np.atleast_1d(t)
        tm = float(t[len(t) // 2])
        center = self.position(t)                       # (M,3)
        v = self.velocity(tm)[0]
        speed = float(np.linalg.norm(v))
        yaw = float(np.arctan2(v[1], v[0])) if np.linalg.norm(v[:2]) > 0.5 else 0.3 * self.tid
        Rz = _rot_z(yaw)
        pos_list, amp_list = [], []

        for p in self.spec.parts:
            refl = material_reflectivity(p.material, p.thickness_m, wavelength)
            fl = 10 ** (rng.normal(0, p.fluct_db) / 20) if p.fluct_db > 0 else 1.0
            off = Rz @ np.asarray(p.offset, float)
            pos_list.append(center + off[None, :])
            amp_list.append(np.sqrt(p.rcs_pec_m2 * refl) * fl)

        prng = np.random.default_rng(self.phase_seed)
        for r in self.spec.rotors:
            if r.active_when == "hover" and speed > 6:
                continue
            if r.active_when == "cruise" and speed <= 6:
                continue
            rpm = r.rpm
            if self.spec.cls == "vehicle":
                rpm = speed / (2 * np.pi * r.radius) * 60
            omega = r.direction * 2 * np.pi * rpm / 60
            refl = material_reflectivity(r.material, r.thickness_m, wavelength)
            sig = _blade_flash_rcs(r, wavelength) * refl
            e1, e2 = _basis(r.axis)
            e1, e2 = Rz @ e1, Rz @ e2
            hub = Rz @ np.asarray(r.hub, float)
            radii = np.linspace(r.root, r.radius, r.n_pts) if r.n_pts > 1 else np.array([r.radius])
            phi0 = prng.uniform(0, 2 * np.pi)
            for b in range(r.n_blades):
                th = omega * t + phi0 + 2 * np.pi * b / r.n_blades
                for rad in radii:
                    pts = center + hub[None, :] + rad * (np.cos(th)[:, None] * e1[None, :]
                                                         + np.sin(th)[:, None] * e2[None, :])
                    pos_list.append(pts)
                    amp_list.append(np.sqrt(sig) / len(radii))

        if self.spec.flapper:
            f = self.spec.flapper
            ey = Rz @ np.array([0, 1.0, 0])
            ph = prng.uniform(0, 2 * np.pi)
            z = f.amplitude * np.sin(2 * np.pi * f.freq_hz * t + ph)
            for s in (+1, -1):
                pts = center + s * f.span_offset * ey[None, :] + np.stack([0 * z, 0 * z, z], -1)
                pos_list.append(pts)
                amp_list.append(np.sqrt(f.rcs_m2) * 10 ** (rng.normal(0, 3) / 20))

        return np.stack(pos_list, 0), np.asarray(amp_list)
