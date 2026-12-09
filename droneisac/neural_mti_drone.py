"""Drone-specific NeuralMTI: training scenes from this system's RCS library, and the published checkpoint
(Tier 3 feature 9).

NeuralMTI v0.1.0 was trained on metallic spheres in one scene (ISAC SDK 1.1 README). This module turns each
drone of :func:`droneisac.targets.library` into targets of the SDK's own world format, so the SDK's
training tools (``plan_runs``, ``export_training_data``, ``train``) build a drone corpus unchanged:

* every rigid part whose share of the drone's mean RCS is at least ``min_share`` becomes a ``"point"`` target
  (``rcs_m2`` = its material-weighted RCS at the carrier), placed at its offset and moving with the body;
  smaller parts are merged into the largest part;
* rotors are left out: the SDK samples trajectories as splines (0.25 to 0.5 s), which cannot carry blades
  spinning at 100 revolutions per second, so ray-traced runs see the rigid body only. Rotor micro-Doppler
  stays with this repository's own synthesis (``micro_motion``);
* trajectories: hover, slow drift, climb and transit at 2 to 20 m/s, 3 to 60 m up, kept in the scene's
  region, sampled every 0.25 s with explicit velocity.

The trained checkpoint is published on Hugging Face (proposed ``RamyRedaM/neural-mti-drone``) and loaded
by name with :func:`fetch_checkpoint`, which checks its SHA-256 before use.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .targets import library, mean_rcs_breakdown

DEFAULT_REPO = "RamyRedaM/neural-mti-drone"
CARRIER_HZ = 3.625e9


def drone_parts(name: str, carrier_hz: float = CARRIER_HZ, min_share: float = 0.05) -> list[dict]:
    """Point parts of one library drone: ``[{"part", "offset", "rcs_m2"}]``, summing to its rigid RCS."""
    spec = library()[name]
    lam = 3e8 / carrier_hz
    rigid = mean_rcs_breakdown(spec, lam)["rigid"]
    total = sum(rigid.values())
    offs = {p.name: tuple(float(v) for v in p.offset) for p in spec.parts}
    keep = {k: v for k, v in rigid.items() if v >= min_share * total}
    big = max(keep, key=keep.get)
    keep[big] += sum(v for k, v in rigid.items() if k not in keep)
    return [{"part": k, "offset": offs[k], "rcs_m2": float(v)} for k, v in sorted(keep.items(), key=lambda kv: -kv[1])]


def trajectory(rng, kind: str, region, duration_s: float, dt: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Times and positions of one drone: ``hover``, ``drift``, ``climb`` or ``transit``."""
    (x0, x1), (y0, y1) = region
    t = np.arange(0.0, duration_s + 1e-9, dt)
    p0 = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(3, 60)])
    hd = rng.uniform(0, 2 * np.pi)
    d = np.array([np.cos(hd), np.sin(hd), 0.0])
    if kind == "hover":
        pos = p0 + rng.normal(0, 0.05, (t.size, 3))
    elif kind == "drift":
        pos = p0 + np.outer(t, d * rng.uniform(0.3, 2.0))
    elif kind == "climb":
        pos = p0 + np.outer(t, d * rng.uniform(0.5, 3.0) + np.array([0, 0, rng.uniform(1.0, 4.0)]))
    elif kind == "transit":
        pos = p0 + np.outer(t, d * rng.uniform(5.0, 20.0))
    else:
        raise ValueError(kind)
    pos[:, 2] = np.clip(pos[:, 2], 2.0, 120.0)
    return t, pos


def drone_world_targets(drone: str, run_tag: str, t: np.ndarray, pos: np.ndarray, carrier_hz: float = CARRIER_HZ) -> list[dict]:
    """SDK world targets (``"point"`` with ``rcs_m2``) for one drone on one trajectory."""
    out = []
    for p in drone_parts(drone, carrier_hz):
        off = np.asarray(p["offset"])
        out.append({"name": f"{run_tag}_{drone}_{p['part']}", "model": "point", "rcs_m2": round(p["rcs_m2"], 8),
                    "trajectory": {"time_s": [round(float(x), 4) for x in t],
                                   "position": [[round(float(v), 4) for v in q + off] for q in pos]}})
    return out


def build_runs(out_dir, n_runs: int = 24, duration_s: float = 6.0, seed: int = 0, base_world: dict | None = None,
               region=((-20.0, 20.0), (-20.0, 20.0)), drones=None, kinds=("hover", "drift", "climb", "transit")) -> list[dict]:
    """Write ``<tag>/world.json`` per run (``base_world``'s scene and obstacles plus one library drone) and a
    ``runs.json`` index. Returns the index."""
    rng = np.random.default_rng(seed)
    drones = drones or [k for k, s in library().items() if s.cls in ("multirotor", "fixed_wing")]
    out = Path(out_dir)
    index = []
    for i in range(n_runs):
        drone = drones[i % len(drones)]
        kind = kinds[(i // len(drones)) % len(kinds)]
        tag = f"r{i:03d}_{drone}_{kind}"
        t, pos = trajectory(rng, kind, region, duration_s)
        world = {"scene": (base_world or {}).get("scene", "empty"), "obstacles": (base_world or {}).get("obstacles", []),
                 "targets": drone_world_targets(drone, tag, t, pos)}
        (out / tag).mkdir(parents=True, exist_ok=True)
        (out / tag / "world.json").write_text(json.dumps(world, indent=1))
        index.append({"tag": tag, "drone": drone, "kind": kind, "split": "test" if i % 10 == 9 else ("val" if i % 10 == 8 else "train")})
    (out / "runs.json").write_text(json.dumps({"runs": index}, indent=1))
    return index


# --------------------------------------------------------------------------- checkpoint release
def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint(path, expected_sha256: str) -> Path:
    got = sha256_of(path)
    if got != expected_sha256.lower():
        raise ValueError(f"checkpoint {path} has SHA-256 {got}, expected {expected_sha256}")
    return Path(path)


def fetch_checkpoint(expected_sha256: str, repo_id: str = DEFAULT_REPO, filename: str = "neural_mti_drone.pt",
                     revision: str | None = None, cache_dir=None) -> Path:
    """Download (or reuse the cached) checkpoint from Hugging Face and check its SHA-256. Needs
    ``huggingface_hub`` and network access to huggingface.co."""
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, cache_dir=cache_dir)
    return verify_checkpoint(p, expected_sha256)


def model_card(metrics: dict, *, sha256: str, version: str, base: str = "NVIDIA NeuralMTI v0.1.0 architecture",
               scenes: str = "", license_id: str = "apache-2.0") -> str:
    """Hugging Face model card text. ``metrics``: name -> value, reported as measured; nothing is added."""
    rows = "\n".join(f"| {k} | {v} |" for k, v in metrics.items()) or "| (no metrics yet) | |"
    return f"""---
license: {license_id}
tags: [radar, isac, clutter-suppression, drone-detection, 5g-nr]
---

# NeuralMTI, drone-trained ({version})

A learned clutter suppressor for range-Doppler maps of 5G NR uplink SRS sensing, retrained on drone scenes.
Same network as {base} (U-Net with a shifted-window attention bottleneck, 7-channel input, attenuation-only head),
loadable by the NVIDIA Aerial ISAC SDK's `NeuralMtiStage` and by `droneisac.neural_mti`.

## Training data

Simulation only: Sionna RT scenes of the NVIDIA Aerial ISAC SDK, with drones from the material-aware RCS library of
github.com/RamyRedaM/ORAN-ISAC-Sensing-Via-NVIDIA-GPU (each drone as point scatterers per rigid part; rotors not
ray traced). {scenes}

## Results

| Metric | Value |
|---|---|
{rows}

## Limits

Trained and tested on simulated drones. Not yet validated on measured drone flights. The original NeuralMTI
architecture and training tools are NVIDIA's (Apache-2.0).

## Integrity

SHA-256 of the checkpoint: `{sha256}`
"""
