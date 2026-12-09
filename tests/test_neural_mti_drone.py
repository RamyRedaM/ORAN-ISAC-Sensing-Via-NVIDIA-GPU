"""Feature 9 tooling: drone scenes in the SDK's world format, checkpoint integrity, model card."""
import json

import numpy as np
import pytest

from droneisac.neural_mti_drone import (build_runs, drone_parts, model_card, sha256_of, trajectory,
                                        verify_checkpoint)
from droneisac.targets import library, mean_rcs_breakdown


def test_parts_keep_the_rigid_rcs():
    lam = 3e8 / 3.625e9
    for name, spec in library().items():
        if spec.cls not in ("multirotor", "fixed_wing"):
            continue
        parts = drone_parts(name)
        rigid = sum(mean_rcs_breakdown(spec, lam)["rigid"].values())
        assert abs(sum(p["rcs_m2"] for p in parts) - rigid) < 1e-9 * max(rigid, 1)
        assert all(p["rcs_m2"] > 0 for p in parts)


def test_trajectories():
    rng = np.random.default_rng(0)
    for k in ("hover", "drift", "climb", "transit"):
        t, p = trajectory(rng, k, ((-20, 20), (-20, 20)), 6.0)
        assert p.shape == (t.size, 3) and np.all(p[:, 2] >= 2.0)
    with pytest.raises(ValueError):
        trajectory(rng, "loop", ((-1, 1), (-1, 1)), 1.0)


def test_runs_load_in_the_sdk_world_format(tmp_path):
    idx = build_runs(tmp_path, n_runs=6, duration_s=2.0)
    assert len(idx) == 6 and (tmp_path / "runs.json").exists()
    w = json.loads((tmp_path / idx[0]["tag"] / "world.json").read_text())
    assert all(t["model"] == "point" and t["rcs_m2"] > 0 for t in w["targets"])
    try:
        from aerial_isac.pipeline.scenario_config import WorldConfig
    except ImportError:
        pytest.skip("NVIDIA ISAC SDK not installed")
    for r in idx:
        WorldConfig.from_json_file(tmp_path / r["tag"] / "world.json")


def test_checkpoint_hash_and_card(tmp_path):
    f = tmp_path / "w.pt"
    f.write_bytes(b"weights")
    h = sha256_of(f)
    assert verify_checkpoint(f, h) == f
    with pytest.raises(ValueError):
        verify_checkpoint(f, "0" * 64)
    card = model_card({"Pd at fixed false alarms, drones": "pending"}, sha256=h, version="test")
    assert h in card and "pending" in card and "license: apache-2.0" in card
