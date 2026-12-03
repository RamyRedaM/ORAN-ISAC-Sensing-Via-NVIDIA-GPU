"""Step 1 of the demo video: run the droneisac pipeline on the video's flight path and save
what the software panel shows (range-Doppler maps, per-link fixes, fused track).

    python scripts/video/precompute.py        # writes out/video_data.pkl
    python scripts/video/render.py            # writes media/ISAC_drone_mono_multistatic_15s.mp4
"""
import sys, pickle
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "out" / "video_data.pkl"
OUT.parent.mkdir(exist_ok=True)
from droneisac.config import NRConfig, Link
from droneisac.senf import make_site
from droneisac.targets import library, Target, Trajectory
from droneisac.channel import simulate_cpi, path_length, _unit
from droneisac.fronthaul import fronthaul_tap, FronthaulCfg
from droneisac.processing import process_cpi, LinkState
from droneisac.localize import fuse, single_link_position
from droneisac.tracker import Tracker
from droneisac.classify import train_and_evaluate, gated_burst, burst_features
from droneisac.scenario import demo_clutter

WAY = [(0, 230, 400, 70), (6, 300, 330, 70), (15, 330, 160, 75)]
cfg = NRConfig()
A = make_site("A", (0, 0, 25), 30); Bs = make_site("B", (600, 0, 25), 150); C = make_site("C", (300, 520, 25), 270)
links = [Link(C.access_ru, C.sensing_ru, si_isolation_db=95),
         Link(C.access_ru, A.sensing_ru, timing_offset_ns=20, cfo_hz=4),
         Link(C.access_ru, Bs.sensing_ru, timing_offset_ns=-55, cfo_hz=-10)]
L = {lk.name: lk for lk in links}
drone = Target(library()["mini_quad_plastic"], Trajectory(WAY), 1, 77)
clutter = demo_clutter()
clf, rep, _ = train_and_evaluate(40)
rng = np.random.default_rng(3)
states = {lk.name: LinkState() for lk in links}
trk = Tracker(0.1)
frames = []
for f in range(int(7.0 / 0.1) + 1):
    t0 = 8.0 + f * 0.1
    tc = t0 + cfg.n_slow * cfg.pri / 2
    outs, per = [], {}
    for lk in links:
        H, truth = simulate_cpi(cfg, lk, [drone], clutter, t0, rng)
        H = fronthaul_tap(H, FronthaulCfg(12))
        o = process_cpi(H, cfg, lk, states[lk.name], keep_maps=(lk is links[0]))
        outs.append(o)
        pts = [single_link_position(d, lk) for d in o["detections"]]
        per[lk.name] = [(d["path"], d["snr_db"], None if p is None else p.tolist()) for d, p in zip(o["detections"], pts)]
        if lk is links[0]:
            rd = o["rd_map_db"][:, :int(900 / cfg.path_bin)] - 10 * np.log10(o["noise_ref"] + 1e-30)
    meas = fuse(outs, L, multistatic=True)
    conf = trk.step(meas, tc)
    tr = min(conf, key=lambda x: np.linalg.norm(x.pos - drone.position(tc)[0]), default=None)
    cls = None
    if tr is not None and f % 3 == 0:
        d = tr.pos - C.access_ru.pos
        y = gated_burst(cfg, links[0], [drone], clutter, tc, float(path_length(links[0], tr.pos[None])[0]), _unit(d), rng)
        feat = burst_features(y, cfg, links[0], tr.pos, float(np.linalg.norm(tr.vel)), float(tr.pos[2]))
        lab, p = clf.predict(feat)
        tr.votes[lab] += p
    frames.append({"t": tc, "truth": drone.position(tc)[0].tolist(),
                   "fused": [m["pos"].tolist() for m in meas], "n_links": [m["n_links"] for m in meas],
                   "track": None if tr is None else {"pos": tr.pos.tolist(), "vel": tr.vel.tolist(),
                                                     "label": tr.label, "conf": (tr.votes[tr.label] / sum(tr.votes.values())) if tr.votes else 0,
                                                     "sigma": float(np.sqrt(np.trace(tr.P[:3, :3]) / 3))},
                   "per_link": per, "rd": rd.astype(np.float32)})
    print(f, round(tc, 2), "meas", len(meas), "track", None if tr is None else (np.round(tr.pos, 1), tr.label))
pickle.dump({"frames": frames, "way": WAY, "path_bin": cfg.path_bin, "doppler": cfg.doppler_axis.tolist(),
             "lam": cfg.wavelength}, open(OUT, "wb"))
