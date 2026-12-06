"""Optional multi-target trackers built on the open-source Stone Soup framework (MIT licence).

They take the same fused position measurements as :class:`droneisac.tracker.Tracker`, so the
three trackers can be compared on identical inputs (``scripts/tracker_benchmark.py``):

* ``run_gnn``    the built-in constant-velocity Kalman tracker, global nearest neighbour
* ``run_jpda``   joint probabilistic data association (Stone Soup ``JPDA``), M-of-N initiation
* ``run_gmphd``  Gaussian-mixture PHD filter (Stone Soup point-process tracker)

Input: ``meas_seq`` is a list of ``(t_s, [ {"pos": (3,), "cov": (3, 3)}, ... ])`` per frame.
Output: one ``[n, 3]`` array of reported positions per frame.

Stone Soup is not a core dependency: ``pip install stonesoup``.
"""
from __future__ import annotations

import datetime as _dt

import numpy as np

from .tracker import Tracker

_T0 = _dt.datetime(2026, 1, 1)


def stonesoup_available() -> bool:
    try:
        import stonesoup  # noqa: F401
        return True
    except ImportError:
        return False


def _ts(t):
    return _T0 + _dt.timedelta(seconds=float(t))


def run_gnn(meas_seq, dt=0.1, **kw):
    trk = Tracker(dt, **kw)
    out = []
    for t, meas in meas_seq:
        conf = trk.step(meas, t)
        out.append(np.array([c.pos.copy() for c in conf]).reshape(-1, 3))
    return out


def _models(dt, accel_std):
    from stonesoup.models.transition.linear import CombinedLinearGaussianTransitionModel, ConstantVelocity
    from stonesoup.predictor.kalman import KalmanPredictor
    from stonesoup.updater.kalman import KalmanUpdater
    from stonesoup.models.measurement.linear import LinearGaussian
    q = accel_std ** 2 * dt          # white-noise acceleration intensity for one frame
    tm = CombinedLinearGaussianTransitionModel([ConstantVelocity(q)] * 3)
    mm = LinearGaussian(ndim_state=6, mapping=(0, 2, 4), noise_covar=np.eye(3) * 25.0)
    return tm, mm, KalmanPredictor(tm), KalmanUpdater(mm)


def _detections(meas_seq, mm):
    from stonesoup.types.detection import Detection
    from stonesoup.models.measurement.linear import LinearGaussian
    frames = []
    for t, meas in meas_seq:
        dets = set()
        for z in meas:
            cov = np.asarray(z["cov"], float)
            cov = 0.5 * (cov + cov.T) + 1e-3 * np.eye(3)
            model = LinearGaussian(ndim_state=6, mapping=(0, 2, 4), noise_covar=cov)
            dets.add(Detection(np.asarray(z["pos"], float).reshape(3, 1), timestamp=_ts(t),
                               measurement_model=model))
        frames.append((_ts(t), dets))
    return frames


def run_jpda(meas_seq, dt=0.1, accel_std=4.0, prob_detect=0.9, clutter_density=1e-7,
             min_points=3, delete_after=5):
    """JPDA with M-of-N style initiation (``min_points`` updates) and time-based deletion."""
    from stonesoup.hypothesiser.probability import PDAHypothesiser
    from stonesoup.dataassociator.probability import JPDA
    from stonesoup.hypothesiser.distance import DistanceHypothesiser
    from stonesoup.measures import Mahalanobis
    from stonesoup.dataassociator.neighbour import GNNWith2DAssignment
    from stonesoup.initiator.simple import MultiMeasurementInitiator
    from stonesoup.deleter.time import UpdateTimeStepsDeleter
    from stonesoup.tracker.simple import MultiTargetMixtureTracker
    from stonesoup.types.state import GaussianState

    tm, mm, predictor, updater = _models(dt, accel_std)
    hyp = PDAHypothesiser(predictor=predictor, updater=updater, clutter_spatial_density=clutter_density,
                          prob_detect=prob_detect)
    assoc = JPDA(hypothesiser=hyp)
    init_assoc = GNNWith2DAssignment(DistanceHypothesiser(predictor, updater, Mahalanobis(), missed_distance=4))
    prior = GaussianState(np.zeros((6, 1)), np.diag([10, 15, 10, 15, 10, 15]) ** 2.0)
    initiator = MultiMeasurementInitiator(prior_state=prior, measurement_model=mm,
                                          deleter=UpdateTimeStepsDeleter(2), data_associator=init_assoc,
                                          updater=updater, min_points=min_points)
    frames = _detections(meas_seq, mm)
    tracker = MultiTargetMixtureTracker(initiator=initiator, deleter=UpdateTimeStepsDeleter(delete_after),
                                        detector=frames, data_associator=assoc, updater=updater)
    out = []
    for _, tracks in tracker:
        out.append(np.array([np.asarray(tr.state_vector).ravel()[[0, 2, 4]] for tr in tracks]).reshape(-1, 3))
    return out


def run_gmphd(meas_seq, dt=0.1, accel_std=4.0, prob_detect=0.9, prob_survive=0.99, clutter_rate=1.0,
              birth_weight=0.1, extraction_threshold=0.5, region=((-200, 800), (-200, 800), (0, 300))):
    """GM-PHD filter. Births are spread over ``region``; reported targets are mixture components
    with weight above ``extraction_threshold``."""
    from stonesoup.hypothesiser.gaussianmixture import GaussianMixtureHypothesiser
    from stonesoup.hypothesiser.distance import DistanceHypothesiser
    from stonesoup.measures import Mahalanobis
    from stonesoup.updater.pointprocess import PHDUpdater
    from stonesoup.mixturereducer.gaussianmixture import GaussianMixtureReducer
    from stonesoup.tracker.pointprocess import PointProcessMultiTargetTracker
    from stonesoup.types.state import TaggedWeightedGaussianState

    tm, mm, predictor, updater = _models(dt, accel_std)
    vol = float(np.prod([b - a for a, b in region]))
    base = DistanceHypothesiser(predictor, updater, Mahalanobis(), missed_distance=16)
    hyp = GaussianMixtureHypothesiser(base, order_by_detection=True)
    phd_updater = PHDUpdater(updater, clutter_spatial_density=clutter_rate / vol, prob_detection=prob_detect,
                             prob_survival=prob_survive)
    reducer = GaussianMixtureReducer(prune_threshold=1e-6, pruning=True, merge_threshold=9, merging=True)
    centre = np.array([[np.mean(region[0])], [0], [np.mean(region[1])], [0], [np.mean(region[2])], [0]])
    spread = np.diag([np.ptp(region[0]) / 2, 20, np.ptp(region[1]) / 2, 20, np.ptp(region[2]) / 2, 10]) ** 2.0
    birth = TaggedWeightedGaussianState(centre, spread, weight=birth_weight, tag="birth", timestamp=_T0)
    frames = _detections(meas_seq, mm)
    tracker = PointProcessMultiTargetTracker(detector=frames, hypothesiser=hyp, updater=phd_updater,
                                             reducer=reducer, birth_component=birth,
                                             extraction_threshold=extraction_threshold)
    out = []
    for _, tracks in tracker:
        pts = [np.asarray(tr.state_vector).ravel()[[0, 2, 4]] for tr in tracks
               if getattr(tr.state, "weight", 1.0) >= extraction_threshold]
        out.append(np.array(pts).reshape(-1, 3))
    return out
