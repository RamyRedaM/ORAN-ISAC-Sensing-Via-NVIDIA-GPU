"""G10: the interfaces Tier 3 must not break keep every v0.8.0 field (new fields may be added)."""
import json
from pathlib import Path

from droneisac.regression import contract_diff, contract_snapshot

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_interfaces_unchanged():
    base = json.loads((ROOT / "results" / "baseline" / "v0.8.0" / "contracts.json").read_text())
    assert contract_diff(base, contract_snapshot(ROOT)) == []


def test_contract_diff_flags_removals_and_format_changes():
    base = {"a": ["x", "y"], "b": {"FMT": "<I"}}
    assert contract_diff(base, {"a": ["x", "y", "z"], "b": {"FMT": "<I"}}) == []
    assert contract_diff(base, {"a": ["x"], "b": {"FMT": "<H"}}) == ["a: removed ['y']", "b.FMT: '<I' -> '<H'"]
