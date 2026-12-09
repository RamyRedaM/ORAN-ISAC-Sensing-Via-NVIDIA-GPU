"""The backend-generic SRS map (droneisac.srs_gpu) equals the NumPy reference chain."""
import numpy as np

from droneisac.srs_gpu import rd_map_xp
from droneisac.srs_sensing import (SrsDetectionConfig, SyntheticSrsScene, align_to_direct_path, cfar,
                                   doppler_band_stop, range_doppler, spatial_null)


def test_rd_map_matches_reference():
    sc = SyntheticSrsScene(n_slots=192, rx_chain_drift_hz=0.1)
    H, _ = sc.generate()
    cfg = SrsDetectionConfig()
    Hc = H[:, 32:160, :]
    Ha, _ = align_to_direct_path(Hc, 60e3)
    st = Ha.mean(axis=1)
    h = spatial_null(doppler_band_stop(Ha, 400, cfg.clutter_band_hz), st, 1)
    P, _, ax = range_doppler(h, 60e3, 400, sc.wavelength, cfg)
    dv, dm = abs(ax.rate_mps[1] - ax.rate_mps[0]), ax.excess_m[1]
    g = (int(np.ceil(cfg.guard_mps_m[0] / dv)), int(np.ceil(cfg.guard_mps_m[1] / dm)))
    tr = (min(int(np.ceil(cfg.train_mps_m[0] / dv)), P.shape[0] // 2 - 1),
          min(int(np.ceil(cfg.train_mps_m[1] / dm)), P.shape[1] // 2 - 1))
    hit, _ = cfar(P, g, tr, cfg.pfa, exclude_rows=np.abs(ax.rate_mps) <= cfg.clutter_band_hz * sc.wavelength)
    P2, hit2 = rd_map_xp(np.stack([Hc, Hc]), tone_spacing_hz=60e3, slot_rate_hz=400, wavelength_m=sc.wavelength, cfg=cfg)
    assert np.max(np.abs(P2[0] - P)) / P.max() < 1e-4
    assert np.array_equal(hit2[0], hit) and np.array_equal(hit2[1], hit)
    assert hit.sum() > 0
