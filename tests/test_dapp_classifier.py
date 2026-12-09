"""The dApp core's optional uplink classifier: it labels tracks and never moves them."""
import tempfile
from pathlib import Path

import pytest

from droneisac.classify_tracks import CLASSES, TrackClassifier
from droneisac.dapp_core import SrsDappCore, replay_trace
from droneisac.srs_multistatic import SyntheticCapture

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "results" / "target_classes" / "track_classifier.pickle"


@pytest.mark.skipif(not MODEL.exists(), reason="run scripts/target_class_study.py first")
def test_classifier_labels_tracks_without_moving_them():
    clf = TrackClassifier.load(MODEL)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        SyntheticCapture(duration_s=2.4, seed=3).write(d)

        def run(classifier):
            core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu", classifier=classifier)
            frames = replay_trace(core, d / "srs_iq.trace")[1]
            return core, frames
        core, with_clf = run(clf)
        _, without = run(None)
    assert not core._cpi_maps                                   # every CPI's maps consumed, nothing kept
    stripped = [[{k: v for k, v in t.items() if k not in ("class", "class_confidence")} for t in f["tracks"]]
                for f in with_clf]
    assert stripped == [f["tracks"] for f in without]           # positions, ids, velocities unchanged
    labelled = 0
    for f in with_clf:
        for t in f["tracks"]:
            assert t["class"] in list(CLASSES) + ["unknown"]
            assert 0.0 <= t["class_confidence"] <= 1.0
            # confidence belongs to the reported class: zero only when nothing has been voted
            assert (t["class"] == "unknown") == (t["class_confidence"] == 0.0)
            labelled += t["class"] != "unknown"
    assert labelled > 0
