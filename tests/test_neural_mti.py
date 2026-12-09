"""NeuralMTI stage plumbing (needs the NVIDIA SDK and PyTorch; skipped otherwise)."""
import numpy as np
import pytest

from droneisac import neural_mti as N
from droneisac.srs_sensing import SyntheticSrsScene, align_to_direct_path

pytestmark = pytest.mark.skipif(not N.available(), reason="NVIDIA aerial-isac-sdk / PyTorch not installed")


def test_maps_and_tiled_filter(tmp_path):
    f = N.NeuralMtiFilter(N.placeholder_checkpoint(tmp_path / "p.pt"))
    sc = SyntheticSrsScene(n_slots=80, rx_chain_drift_hz=0.0)
    H, t = sc.generate()
    Ha, _ = align_to_direct_path(H, 60e3)
    for c in range(2):
        m = f.maps(Ha[:, c * 40:(c + 1) * 40, :])
        j = np.unravel_index(np.argmax(m.svd[:, :400]), m.svd[:, :400].shape)
        truth = sc.truth[c * 40 + 20]
        assert abs(m.path_m[j[1]] - truth[1]) < 3.0 and abs(m.rate_mps[j[0]] - truth[2]) < 0.5
        out = f.filter("L", m, t[c * 40], mode="tiled", max_path_m=400)
        assert out.shape == m.svd.shape and np.all(np.isfinite(out))
        assert np.array_equal(out[:, 400:], m.svd[:, 400:])           # beyond the tiles: untouched
        native = f.filter("N", m, t[c * 40], mode="native")
        assert np.array_equal(native[:, f.n:], m.svd[:, f.n:])         # native: first 107 bins only
