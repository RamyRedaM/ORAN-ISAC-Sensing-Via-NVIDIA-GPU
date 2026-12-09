"""The system version is one number in three places, and the changelog has an entry for it."""
import re
from pathlib import Path

import droneisac

ROOT = Path(__file__).resolve().parents[1]


def test_version_is_consistent():
    v = droneisac.__version__
    assert re.search(rf'^version = "{re.escape(v)}"$', (ROOT / "pyproject.toml").read_text(), re.M)
    assert re.search(rf'^version: "{re.escape(v)}"$', (ROOT / "CITATION.cff").read_text(), re.M)
    log = (ROOT / "CHANGELOG.md").read_text()
    assert f"## [{v}]" in log and f"| **{v}** |" in log
