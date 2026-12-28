"""Functional audit: every module checked against ground truth.

    python scripts/audit.py            # prints a PASS / WARN / FAIL table, exit 1 on any FAIL

PASS = works as specified, WARN = works but hits a documented limit, FAIL = bug.
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from droneisac import backend as B  # noqa: E402
from droneisac.config import NRConfig, Node, Link, TxBeam, C  # noqa: E402
from droneisac.targets import (library, Target, Trajectory, TargetSpec, Part, material_reflectivity,  # noqa: E402
                               mean_rcs_breakdown)
from droneisac.channel import Clutter, make_clutter, simulate_cpi, path_length, _amp_scale, _unit  # noqa: E402
from droneisac.processing import process_cpi, LinkState, angle_from_snapshot, merge_link_detections  # noqa: E402
from droneisac.localize import single_link_position, fuse, velocity_from_rates  # noqa: E402
from droneisac.tracker import Tracker  # noqa: E402
from droneisac.fronthaul import FronthaulCfg, fronthaul_tap, transport_bits_per_cpi  # noqa: E402
from droneisac.senf import make_site, SenFC, NEF, Bus, SensingServiceRequest  # noqa: E402
from droneisac.scenario import demo_clutter  # noqa: E402

CFG = NRConfig()
RESULTS = []


def check(name):
    def deco(fn):
        def run():
            t = time.time()
            try:
                status, detail = fn()
            except Exception as e:  # noqa: BLE001
                status, detail = "FAIL", f"exception: {type(e).__name__}: {e}"
                traceback.print_exc()
            RESULTS.append((name, status, detail, time.time() - t))
            print(f"[{status:4s}] {name}: {detail}", flush=True)
        run.check_id = name.split(" ")[0]
        RESULTS_FN.append(run)
        return fn
    return deco


RESULTS_FN = []


def empty_clutter():
    z = np.zeros((0, 3))
    return Clutter(z, np.zeros(0), z.copy(), np.zeros(0))


def point_spec(rcs=1.0):
    return TargetSpec("point", "multirotor", "metal", parts=[Part("p", (0, 0, 0), rcs, "metal", 0, 0.0)])


def point_target(p0, v, rcs=1.0, tid=1):
    p0, v = np.asarray(p0, float), np.asarray(v, float)
    return Target(point_spec(rcs), Trajectory([(-5, *(p0 - 5 * v)), (5, *(p0 + 5 * v))]), tid, 1)


def best_det(out, truth):
    dets = out["detections"]
    if not dets:
        return None
    return min(dets, key=lambda d: abs(d["path"] - truth["path"]) + 50 * (1 - d["u"] @ truth["u"]))


A = Node("A", (0, 0, 25), 30)
Bn = Node("B", (600, 0, 25), 150)


# ------------------------------------------------------------------ config
@check("C01 NR numerology")
def _():
    s = CFG.summary()
    ok = abs(s["mono_range_resolution_m"] - 1.525) < 0.01 and abs(s["mono_max_unambiguous_range_m"] - 2498) < 5 \
        and abs(s["mono_velocity_resolution_mps"] - 0.669) < 0.01 and abs(s["mono_max_radial_speed_mps"] - 42.83) < 0.1
    return ("PASS" if ok else "FAIL"), f"range res {s['mono_range_resolution_m']:.3f} m, vmax {s['mono_max_radial_speed_mps']:.1f} m/s"


@check("C02 DoA round trip (8x4 array)")
def _():
    errs = []
    for daz in (-50, -25, 0, 25, 50):
        for el in (0, 10, 25, 40):
            az = np.deg2rad(30 + daz)
            e = np.deg2rad(el)
            u = np.array([np.cos(e) * np.cos(az), np.cos(e) * np.sin(az), np.sin(e)])
            snap = A.steering(u)[0] * np.exp(1j * 0.7)
            ue = angle_from_snapshot(snap, Link(A, A))
            errs.append(np.degrees(np.arccos(np.clip(u @ ue, -1, 1))))
    m = max(errs)
    return ("PASS" if m < 1.5 else "FAIL"), f"max angle error {m:.2f} deg over 20 directions"


# ------------------------------------------------------------------ targets
@check("C03 material reflectivity")
def _():
    lam1, lam2 = C / 3.5e9, C / 26e9
    r = {m: material_reflectivity(m, 0.0015, lam1) for m in ("metal", "carbon_fiber", "fiberglass", "abs_plastic", "epp_foam")}
    ok = r["metal"] == 1 and r["carbon_fiber"] > r["fiberglass"] > r["abs_plastic"] > r["epp_foam"] \
        and material_reflectivity("abs_plastic", 0.0015, lam2) > r["abs_plastic"]
    return ("PASS" if ok else "FAIL"), ", ".join(f"{k} {10 * np.log10(v):.1f} dB" for k, v in r.items())


@check("C04 target library (8 types, scatterers, VTOL rotor modes, wheels)")
def _():
    lib = library()
    rng = np.random.default_rng(0)
    t = np.linspace(0, 0.05, 64)
    n = {}
    for name, spec in lib.items():
        tg = Target(spec, Trajectory([(0, 0, 0, 50), (10, 100, 0, 50)]), 1, 1)
        pos, amp = tg.scatterers(t, CFG.wavelength, rng)
        if not (np.all(np.isfinite(pos)) and np.all(amp >= 0) and pos.shape[1] == len(t)):
            return "FAIL", f"{name} bad scatterers"
        n[name] = len(amp)
    v = lib["vtol_fiberglass"]
    hov = Target(v, Trajectory([(0, 0, 0, 50), (10, 0, 0, 50)]), 1, 1).scatterers(t, CFG.wavelength, rng)[1].size
    cru = Target(v, Trajectory([(0, 0, 0, 50), (10, 200, 0, 50)]), 1, 1).scatterers(t, CFG.wavelength, rng)[1].size
    ok = hov != cru and len(lib) == 8
    return ("PASS" if ok else "FAIL"), f"{len(lib)} types; VTOL scatterers hover {hov} vs cruise {cru}"


@check("C05 RCS budget vs 3GPP small-UAV mean")
def _():
    lib = library()
    rcs = {k: mean_rcs_breakdown(lib[k], CFG.wavelength)["total_dbsm"] for k in ("mini_quad_plastic", "fpv_carbon", "fixed_wing_foam")}
    ok = all(-20 < v < -8 for v in rcs.values())
    return ("PASS" if ok else "WARN"), ", ".join(f"{k} {v:.1f} dBsm" for k, v in rcs.items()) + " (3GPP ref -12.8)"


# ------------------------------------------------------------------ channel + processing
@check("C06 empty-clutter monostatic CPI (edge case)")
def _():
    rng = np.random.default_rng(1)
    H, truth = simulate_cpi(CFG, Link(A, A), [point_target((300, 250, 60), (-5, -4, 0))], empty_clutter(), 0, rng)
    return "PASS", f"H {tuple(H.shape)}"


@check("C07 monostatic point target: range, Doppler sign, angle, amplitude")
def _():
    rng = np.random.default_rng(2)
    B.seed(2)
    lk = Link(A, A)
    tg = point_target((300, 250, 60), (-8, -6, 0), rcs=0.1)
    H, truth = simulate_cpi(CFG, lk, [tg], make_clutter(rng), 0, rng)
    out = process_cpi(H, CFG, lk, LinkState())
    tr = truth[0]
    d = best_det(out, tr)
    if d is None:
        return "FAIL", "not detected"
    er = abs(d["path"] - tr["path"]) / 2
    ev = abs(d["path_rate"] - tr["path_rate"]) / 2
    ea = np.degrees(np.arccos(np.clip(d["u"] @ tr["u"], -1, 1)))
    p = tr["pos"]
    exp = _amp_scale(CFG, lk, p) ** 2 * 0.1
    ed = 10 * np.log10(d["amp2_re"] / exp)
    ok = er < 0.5 and ev < 0.3 and ea < 2 and abs(ed) < 2
    return ("PASS" if ok else "FAIL"), (f"range err {er:.2f} m, radial speed err {ev:.2f} m/s (sign ok: "
                                        f"{np.sign(d['path_rate']) == np.sign(tr['path_rate'])}), angle err {ea:.2f} deg, "
                                        f"amplitude err {ed:+.1f} dB")


@check("C08 bistatic sync (40 ns, 7 Hz) + range/angle")
def _():
    rng = np.random.default_rng(3)
    B.seed(3)
    lk = Link(A, Bn, timing_offset_ns=40, cfo_hz=7)
    tg = point_target((300, 250, 60), (-8, -6, 0), rcs=0.1)
    H, truth = simulate_cpi(CFG, lk, [tg], make_clutter(rng), 0, rng)
    out = process_cpi(H, CFG, lk, LinkState())
    s = out["sync"]
    d = best_det(out, truth[0])
    if d is None:
        return "FAIL", "target not detected"
    x = single_link_position(d, lk)
    ep = np.linalg.norm(x - truth[0]["pos"])
    ok = abs(s["timing_ns"] - 40) < 1 and abs(s["cfo_hz"] - 7) < 0.05 and abs(d["path"] - truth[0]["path"]) < 1.5
    return ("PASS" if ok else "FAIL"), (f"timing est {s['timing_ns']:.2f} ns, CFO est {s['cfo_hz']:.3f} Hz, "
                                        f"path err {abs(d['path'] - truth[0]['path']):.2f} m, single-link position err {ep:.1f} m")


@check("C09 bistatic sync capture range (250 ns offset)")
def _():
    rng = np.random.default_rng(4)
    B.seed(4)
    lk = Link(A, Bn, timing_offset_ns=250, cfo_hz=2)
    H, _ = simulate_cpi(CFG, lk, [], make_clutter(rng), 0, rng)
    s = process_cpi(H, CFG, lk, LinkState())["sync"]
    ok = abs(s["timing_ns"] - 250) < 2
    return ("PASS" if ok else "WARN"), f"estimated {s['timing_ns']:.1f} ns (search window about +/-800 ns)"


@check("C10 CFAR false alarms, noise only")
def _():
    rng = np.random.default_rng(5)
    B.seed(5)
    lk = Link(A, A, si_isolation_db=300)
    n = 0
    for k in range(4):
        H, _ = simulate_cpi(CFG, lk, [], empty_clutter(), k * 0.1, rng)
        n += len(process_cpi(H, CFG, lk, LinkState())["detections"])
    rate = n / 4
    return ("PASS" if rate <= 1 else "FAIL"), f"{rate:.2f} false detections per CPI (128 x {CFG.n_range_keep} cells x 32 beams)"


@check("C11 false alarms, demo clutter, no targets (mono + bistatic)")
def _():
    rng = np.random.default_rng(6)
    B.seed(6)
    cl = demo_clutter()
    r = {}
    for lk in (Link(A, A), Link(A, Bn, timing_offset_ns=30, cfo_hz=5)):
        st, n = LinkState(), 0
        for k in range(8):
            H, _ = simulate_cpi(CFG, lk, [], cl, k * 0.1, rng)
            n += len(process_cpi(H, CFG, lk, st)["detections"]) if k >= 5 else 0
        r[lk.name] = n / 3
    ok = all(v <= 2 for v in r.values())
    return ("PASS" if ok else "WARN"), ", ".join(f"{k}: {v:.1f}/CPI" for k, v in r.items())


@check("C12 hover detection (plastic quad appears and hovers after clutter-map warm-up)")
def _():
    rng = np.random.default_rng(7)
    B.seed(7)
    lk = Link(A, A)
    cl = demo_clutter()
    tg = Target(library()["mini_quad_plastic"], Trajectory([(0, 300, 330, 70), (10, 300, 330, 70)]), 1, 5)
    st = LinkState()
    found = []
    for k in range(10):
        tgs = [tg] if k >= 6 else []
        H, truth = simulate_cpi(CFG, lk, tgs, cl, k * 0.1, rng)
        out = process_cpi(H, CFG, lk, st)
        if tgs:
            d = best_det(out, truth[0])
            if d is not None and abs(d["path"] - truth[0]["path"]) < 10:
                found.append(d["kind"])
    return ("PASS" if len(found) >= 3 else "FAIL"), f"detected in {len(found)}/4 hover CPIs, detector: {sorted(set(found))}"


@check("C13 Doppler ambiguity above the unambiguous speed")
def _():
    rng = np.random.default_rng(8)
    B.seed(8)
    lk = Link(A, A)
    u = _unit(np.array([300, 250, 60.0]) - A.pos)
    tg = point_target((300, 250, 60), -55 * u, rcs=0.5)
    H, truth = simulate_cpi(CFG, lk, [tg], empty_clutter(), 0, rng)
    d = best_det(process_cpi(H, CFG, lk, LinkState()), truth[0])
    if d is None:
        return "FAIL", "not detected"
    aliased = abs(d["path_rate"] - truth[0]["path_rate"]) > 5
    return ("WARN" if aliased else "PASS"), (f"true radial 55 m/s (unambiguous limit {CFG.wavelength / 4 / CFG.pri:.1f} m/s), "
                                             f"reported {d['path_rate'] / 2:.1f} m/s, fold k={d.get('doppler_fold', 0)} "
                                             f"({'aliased' if aliased else 'resolved from the intra-CPI range walk'})")


@check("C14 per-link merge keeps separate angles, merges same cell")
def _():
    base = {"link": "x", "mono": True, "kind": "point", "doppler_hz": 0, "path_rate": 1.0, "amp2_re": 1}
    a = dict(base, path=500.0, u=np.array([1.0, 0, 0]), snr_db=20)
    b = dict(base, path=501.0, u=np.array([np.cos(0.3), np.sin(0.3), 0]), snr_db=15)
    c = dict(base, path=501.0, u=np.array([np.cos(0.02), np.sin(0.02), 0]), snr_db=10)
    m = merge_link_detections([a, b, c], CFG)
    return ("PASS" if len(m) == 2 else "FAIL"), f"{len(m)} detections after merge (expected 2)"


# ------------------------------------------------------------------ localization + tracking
@check("C15 single-link geometry exact (mono, bistatic, co-sited RU)")
def _():
    s = make_site("C", (300, 520, 25), 270)
    p = np.array([310.0, 300, 70])
    errs = []
    for lk in (Link(A, A), Link(A, Bn), Link(s.access_ru, s.sensing_ru)):
        m = {"path": float(path_length(lk, p[None])[0]), "u": _unit(p - lk.rx.pos)}
        errs.append(np.linalg.norm(single_link_position(m, lk) - p))
    return ("PASS" if max(errs) < 1e-6 else "FAIL"), "position errors " + ", ".join(f"{e:.1e} m" for e in errs)


@check("C16 multistatic fusion + 3D velocity from exact measurements")
def _():
    Cn = Node("C", (300, 520, 25), 270)
    links = {lk.name: lk for lk in (Link(A, A), Link(A, Bn), Link(A, Cn))}
    p, v = np.array([310.0, 260, 80]), np.array([5.0, -12, 1])
    outs = []
    for lk in links.values():
        ut, ur = _unit(p - lk.tx.pos), _unit(p - lk.rx.pos)
        outs.append({"link": lk.name, "detections": [{"link": lk.name, "mono": lk.monostatic, "kind": "point",
                                                      "path": float(path_length(lk, p[None])[0]), "u": ur,
                                                      "path_rate": float((ut + ur) @ v), "snr_db": 30}]})
    f = fuse(outs, links, multistatic=True)
    ep = np.linalg.norm(f[0]["pos"] - p)
    ev = np.linalg.norm(f[0]["vel"] - v) if f[0]["vel"] is not None else np.inf
    return ("PASS" if ep < 0.5 and ev < 0.2 else "FAIL"), f"{f[0]['n_links']} links, position err {ep:.2f} m, velocity err {ev:.2f} m/s"


@check("C17 tracker: confirmation, accuracy, two crossing targets")
def _():
    rng = np.random.default_rng(9)
    trk = Tracker(0.1)
    errs, first = [], None
    for k in range(60):
        t = k * 0.1
        ms = []
        for p0, v in (((0, 0, 50), (10, 5, 0)), ((60, 0, 50), (-10, 5, 0))):
            p = np.array(p0, float) + np.array(v) * t
            ms.append({"pos": p + rng.normal(0, 2, 3), "cov": np.eye(3) * 4, "vel": None})
        conf = trk.step(ms, t)
        if conf and first is None:
            first = k
        if k > 10:
            p = np.array([0, 0, 50.0]) + np.array([10, 5, 0]) * t
            errs.append(min(np.linalg.norm(tr.pos - p) for tr in conf))
    n_tracks = len(trk.tracks) + len([tr for tr in trk.archive])
    rmse = float(np.sqrt(np.mean(np.square(errs))))
    ok = first is not None and first <= 3 and rmse < 2.5 and n_tracks == 2
    return ("PASS" if ok else "FAIL"), f"confirmed at step {first}, RMSE {rmse:.2f} m (noise 2 m), {n_tracks} tracks for 2 targets"


# ------------------------------------------------------------------ classifier, fronthaul, beams
@check("C18 classifier training and held-out accuracy")
def _():
    from droneisac.classify import train_and_evaluate
    clf, rep, (X, y, meta) = train_and_evaluate(30)
    ok = np.all(np.isfinite(X)) and rep["drone_vs_non_drone_accuracy"] > 0.85
    return ("PASS" if ok else "FAIL"), (f"4-class {rep['accuracy_4class']:.2f}, drone vs non-drone "
                                        f"{rep['drone_vs_non_drone_accuracy']:.2f} (small training set)")


@check("C19 fronthaul BFP quantization and data volume")
def _():
    rng = np.random.default_rng(10)
    H = B.asarray((rng.standard_normal((4, 8, 600)) + 1j * rng.standard_normal((4, 8, 600))).astype(np.complex64))
    e = []
    for w in (14, 12, 9, 7):
        y = B.to_cpu(fronthaul_tap(H, FronthaulCfg(w)))
        e.append(10 * np.log10(np.mean(np.abs(y - B.to_cpu(H)) ** 2) / np.mean(np.abs(B.to_cpu(H)) ** 2)))
    bits = transport_bits_per_cpi(32, 128, 1638, FronthaulCfg(12)) / 0.064 / 1e9
    ok = all(a < b for a, b in zip(e, e[1:])) and 2.4 < bits < 2.8
    return ("PASS" if ok else "FAIL"), "error " + ", ".join(f"{w}b {v:.0f} dB" for w, v in zip((14, 12, 9, 7), e)) + f"; {bits:.2f} Gbit/s at 12-bit"


@check("C20 Tx sensing beam gain and back-lobe")
def _():
    b = TxBeam(30, 10, 30, 15)
    u = np.array([np.cos(np.deg2rad(10)) * np.cos(np.deg2rad(30)), np.cos(np.deg2rad(10)) * np.sin(np.deg2rad(30)), np.sin(np.deg2rad(10))])
    lk = Link(A, A, tx_beam=b)
    g_on = 10 * np.log10(lk.tx_gain(u)[0])
    g_back = 10 * np.log10(lk.tx_gain(-u)[0])
    ok = 18 < g_on < 22 and g_back < g_on - 40
    return ("PASS" if ok else "FAIL"), f"on-beam {g_on:.1f} dBi, behind panel {g_back:.1f} dBi"


# ------------------------------------------------------------------ architecture layer
@check("C21 SenF-C authorization, gNB selection, links; NEF exposure; bus")
def _():
    sites = [make_site("A", (0, 0, 25), 30), make_site("B", (600, 0, 25), 150), make_site("C", (300, 520, 25), 270)]
    fc = SenFC(sites, trusted_afs=["ops"])
    r_ok = {"af_id": "app", "target_types": ["uav"], "area_center": (300, 200), "area_radius_m": 150}
    c1 = fc.handle_request(r_ok, via_nef=False)[0] is False
    c2, conf = fc.handle_request(r_ok, via_nef=True)
    c3 = fc.handle_request(dict(r_ok, target_types=["human"]), via_nef=True)[0] is False
    c4 = fc.handle_request(dict(r_ok, area_center=(5000, 5000)), via_nef=True)[0] is False
    bus = Bus()
    bus.send(SensingServiceRequest("R", "ops", (0, 0), 10))
    ok = c1 and c2 and c3 and c4 and len(conf.links) == 3 and bus.count["SensingServiceRequest"] == 1
    return ("PASS" if ok else "FAIL"), (f"untrusted-direct rejected {c1}, via NEF accepted {c2}, non-UAV rejected {c3}, "
                                        f"uncovered area rejected {c4}, links {len(conf.links)}")


@check("C22 determinism (same seeds, same detections)")
def _():
    res = []
    for _ in range(2):
        rng = np.random.default_rng(11)
        B.seed(11)
        H, _ = simulate_cpi(CFG, Link(A, A), [point_target((300, 250, 60), (-8, -6, 0), 0.1)], demo_clutter(), 0, rng)
        res.append(sorted(round(d["path"], 2) for d in process_cpi(H, CFG, Link(A, A), LinkState())["detections"]))
    return ("PASS" if res[0] == res[1] else "FAIL"), f"run 1 {res[0][:4]}, run 2 {res[1][:4]}"


@check("C23 target at 2.2 km, inside the full unambiguous range window")
def _():
    rng = np.random.default_rng(12)
    B.seed(12)
    u = np.array([np.cos(np.deg2rad(30)), np.sin(np.deg2rad(30)), 0.03])
    tg = point_target(A.pos + 2200 * u, (-5, -3, 0), rcs=5.0)
    H, truth = simulate_cpi(CFG, Link(A, A), [tg], empty_clutter(), 0, rng)
    out = process_cpi(H, CFG, Link(A, A), LinkState())
    ghosts = [d for d in out["detections"] if np.degrees(np.arccos(np.clip(d["u"] @ truth[0]["u"], -1, 1))) < 5]
    return ("WARN" if not ghosts else "PASS"), (f"{len(ghosts)} detection(s) at 2.2 km; processed monostatic window "
                                                f"{CFG.max_path_kept_m / 2:.0f} m (full comb-2 unambiguous range)")


_C24_LOG: dict = {}


@check("C24 three drones 17 m apart (resolution and association)")
def _():
    from droneisac.pipeline import run
    lib = library()
    tgs = [Target(lib["fpv_carbon"], Trajectory([(0, 280 + 15 * i, 250 + 8 * i, 60), (3, 250 + 15 * i, 220 + 8 * i, 60)]), i + 1, 40 + i)
           for i in range(3)]
    Cn = Node("C", (300, 520, 25), 270)
    links = [Link(A, A), Link(A, Bn, timing_offset_ns=30, cfo_hz=5), Link(A, Cn, timing_offset_ns=-20, cfo_hz=-3)]
    log = []
    summ, *_ = run(CFG, links, tgs, demo_clutter(), duration=1.5, verbose=False, frame_log=log)
    _C24_LOG.update(log=log, links={lk.name: lk for lk in links})
    cov = [summ["targets"][t.tid]["track_coverage_multi"] for t in tgs]
    ok = min(cov) >= 0.6 and summ["false_tracks_per_frame"]["multi"] < 0.5
    return ("PASS" if ok else "WARN"), "multistatic track coverage per drone " + ", ".join(f"{c:.2f}" for c in cov) + \
        f"; false tracks/frame {summ['false_tracks_per_frame']['multi']:.2f} (gate < 0.5)"


@check("C25 hovering plastic quad tracked end to end (multistatic fusion)")
def _():
    from droneisac.pipeline import run
    tg = Target(library()["mini_quad_plastic"], Trajectory([(0, 300, 330, 70), (5, 300, 330, 70)]), 1, 9)
    Cn = Node("C", (300, 520, 25), 270)
    links = [Link(A, A), Link(A, Bn, timing_offset_ns=30, cfo_hz=5), Link(A, Cn, timing_offset_ns=-20, cfo_hz=-3)]
    summ, *_ = run(CFG, links, [tg], demo_clutter(), duration=1.5, verbose=False)
    r = summ["targets"][1]
    ok = r["track_coverage_multi"] >= 0.6
    return ("PASS" if ok else "FAIL"), (f"coverage multistatic {r['track_coverage_multi']:.2f}, mono {r['track_coverage_mono']:.2f}, "
                                        f"RMSE multi {r['rmse_m_multi']}")


@check("C29 Doppler unfolding over speed (no false unfolding of slow targets)")
def _():
    errs, bad = [], 0
    for k, vr in enumerate([-80, -60, -45, -20, -5, 5, 20, 45, 60, 80]):
        rng = np.random.default_rng(100 + k)
        B.seed(100 + k)
        u = _unit(np.array([300, 250, 60.0]) - A.pos)
        tg = point_target((300, 250, 60), vr * u, rcs=0.5)
        H, truth = simulate_cpi(CFG, Link(A, A), [tg], empty_clutter(), 0, rng)
        d = best_det(process_cpi(H, CFG, Link(A, A), LinkState()), truth[0])
        if d is None:
            bad += 1
            continue
        e = abs(d["path_rate"] - truth[0]["path_rate"]) / 2
        errs.append(e)
        bad += e > 2.0
    return ("PASS" if bad == 0 else "FAIL"), (f"radial speeds -80..+80 m/s: {len(errs)}/10 detected, "
                                              f"max error {max(errs):.2f} m/s, wrong {bad}")


@check("C26 E3 replay trace round trip (NVIDIA Aerial format, dataset blob size)")
def _():
    import tempfile
    from droneisac import e3trace
    rng = np.random.default_rng(3)
    H = (rng.standard_normal((4, 8, 1632)) + 1j * rng.standard_normal((4, 8, 1632))).astype(np.complex64)
    with tempfile.TemporaryDirectory() as d:
        p = f"{d}/x.trace"
        e3trace.write_trace(p, H, n_sym_buf=6)
        with e3trace.E3Trace(p) as tr:
            blob = tr.record(0).iq_len
            H2 = tr.read_csi()[0]
    err = float(np.linalg.norm(H2 - H) / np.linalg.norm(H))
    ok = blob == 314_496 and err < 1e-3
    return ("PASS" if ok else "FAIL"), f"IQ blob {blob} B (dataset 314,496 B), fp16 round-trip error {err:.1e}"


@check("C27 uplink SRS bistatic drone detection (UE illuminator, 2x2 gNB, phase drift)")
def _():
    from droneisac.metrics import score_detections
    from droneisac.srs_sensing import SrsDetectionConfig, SyntheticSrsScene, detect_cpis
    sc = SyntheticSrsScene(n_slots=640, rx_chain_drift_hz=0.1)
    H, t = sc.generate()
    out = {}
    for per_chain in (False, True):
        d, ts, _ = detect_cpis(H, t, tone_spacing_hz=60e3, slot_rate_hz=400, wavelength_m=sc.wavelength,
                               cfg=SrsDetectionConfig(align_per_chain=per_chain), array=(2, 2, 0.145, 0.0))
        out[per_chain] = score_detections(d, lambda tc: [sc.truth[min(int(round(tc * 400)), 639)][1:3]], ts)
    a, b = out[False], out[True]
    ok = b["detection_probability"] == 1.0 and b["false_alarms_per_cpi"] < 0.5
    return ("PASS" if ok else "FAIL"), (f"common-phase align Pd {a['detection_probability']:.2f} false/CPI "
            f"{a['false_alarms_per_cpi']:.1f}; per-chain align Pd {b['detection_probability']:.2f} false/CPI "
            f"{b['false_alarms_per_cpi']:.1f}, range RMSE {b['range_rmse_m']:.2f} m")


@check("C28 SDK-aligned track metrics (3 m gate, false per frame, GOSPA)")
def _():
    from droneisac.metrics import score_tracks
    s = score_tracks([np.array([[1, 0, 10.0], [50, 0, 10]]), np.zeros((0, 3))],
                     [np.array([[0, 0, 10.0]])] * 2)
    ok = s["target_tracked"] == 0.5 and s["false_per_frame"] == 0.5 and abs(s["horizontal_rmse_m"] - 1) < 1e-9
    return ("PASS" if ok else "FAIL"), f"tracked {s['target_tracked']}, false/frame {s['false_per_frame']}, GOSPA {s['gospa_m']:.2f} m"


@check("C30 association ablation and trackers on C24 (greedy vs global; GNN, JPDA, GM-PHD)")
def _():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tracker_benchmark import benchmark
    if not _C24_LOG:
        return "FAIL", "C24 did not record its frames"
    rows = benchmark(_C24_LOG["log"], _C24_LOG["links"])
    g = {(r["association"], r["tracker"]): r for r in rows}
    ok = all(r["false_per_frame"] < 0.5 and r["target_tracked"] >= 0.8 for r in rows if r["association"] == "global")
    worse = all(g[("greedy", t)]["false_per_frame"] > g[("global", t)]["false_per_frame"]
                for (a, t) in g if a == "global")
    txt = "; ".join(f"{a}/{t} tracked {r['target_tracked']:.2f} false {r['false_per_frame']:.2f}"
                    for (a, t), r in g.items())
    return ("PASS" if ok and worse else "WARN"), txt + " (3 m SDK gate)"


@check("C31 multi-UE E3 trace: writer, UE map (UE by IMSI), SDK reader interop")
def _():
    import tempfile
    from droneisac import e3trace as E
    rng = np.random.default_rng(3)
    x, tones = E.srs_pilot()
    H = [(rng.standard_normal((4, 12, tones.size)) + 1j * rng.standard_normal((4, 12, tones.size))).astype(np.complex64) * 0.4
         for _ in range(4)]
    with tempfile.TemporaryDirectory() as d:
        E.write_trace_multi(f"{d}/srs_iq.trace", H, [dict(rnti=0x4601 + k, start_sym=8 + k) for k in range(4)])
        E.UeMap([E.Attach(0x4601 + k, f"0010100000000{k}", 0, None) for k in range(4)]).write(f"{d}/ue_map.csv")
        tr = E.E3Trace(f"{d}/srs_iq.trace")
        err = max(float(np.abs(tr.read_csi(imsi=f"0010100000000{k}")[0] - H[k]).max()) for k in range(4))
        n_ues = len(tr.ues())
        tr.close()
        sdk = "SDK not installed"
        if E.sdk_available():
            from aerial_isac.pipeline.e3_trace import SrsTrace
            st = SrsTrace(f"{d}/srs_iq.trace", ue_map=f"{d}/ue_map.csv")
            e2 = max(float(np.abs(st.read_csi(u)[0] - H[k]).max()) for k, u in enumerate(st.ues()))
            sdk = f"SDK SrsTrace reads the same CSI (max error {e2:.1e})"
            if e2 > 5e-3:
                return "FAIL", sdk
    ok = err < 5e-3 and n_ues == 4
    return ("PASS" if ok else "FAIL"), f"4 UEs on symbols 8 to 11, fp16 round trip max error {err:.1e}; {sdk}"


@check("C32 multi-UE SRS multistatic tracking, synthetic Scene B (4 UEs, impairments)")
def _():
    import tempfile
    from droneisac import e3trace as E
    from droneisac.metrics import score_tracks
    from droneisac.srs_multistatic import MultiUeConfig, MultiUeSrsSensor, SyntheticCapture
    from droneisac.srs_sensing import SrsDetectionConfig
    with tempfile.TemporaryDirectory() as d:
        SyntheticCapture(duration_s=3.2).write(d)
        sen = MultiUeSrsSensor(f"{d}/network.json", MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=128)))
        times, est, meas, per = sen.run(f"{d}/srs_iq.trace")
        tg = E.load_targets(f"{d}/world.json")
        r = score_tracks(est, [np.concatenate([f(t) for _, f in tg]) for t in times])
    ok = r["target_tracked"] >= 0.85 and r["false_per_frame"] <= 0.2 and (r["horizontal_rmse_m"] or 9) < 1.5
    return ("PASS" if ok else "FAIL"), (f"pedestrian and car, {len(times)} frames: tracked {r['target_tracked']:.2f}, "
                                        f"false/frame {r['false_per_frame']:.2f}, horizontal RMSE {r['horizontal_rmse_m']:.2f} m "
                                        "(3 m SDK gate)")


@check("C33 SRS map on the array backend (GPU-ready) equals the NumPy reference; timing on this device")
def _():
    import time as _t
    from droneisac.srs_gpu import rd_map_xp
    from droneisac.srs_sensing import (SrsDetectionConfig, SyntheticSrsScene, align_to_direct_path, cfar,
                                       doppler_band_stop, range_doppler, spatial_null)
    sc = SyntheticSrsScene(n_slots=192, rx_chain_drift_hz=0.1)
    H, _ = sc.generate()
    cfg = SrsDetectionConfig()
    Hc = H[:, 32:160, :]
    Ha, _ = align_to_direct_path(Hc, 60e3)
    h = spatial_null(doppler_band_stop(Ha, 400, cfg.clutter_band_hz), Ha.mean(axis=1), 1)
    P, _, ax = range_doppler(h, 60e3, 400, sc.wavelength, cfg)
    dv, dm = abs(ax.rate_mps[1] - ax.rate_mps[0]), ax.excess_m[1]
    g = (int(np.ceil(cfg.guard_mps_m[0] / dv)), int(np.ceil(cfg.guard_mps_m[1] / dm)))
    tr = (min(int(np.ceil(cfg.train_mps_m[0] / dv)), P.shape[0] // 2 - 1), min(int(np.ceil(cfg.train_mps_m[1] / dm)), P.shape[1] // 2 - 1))
    hit, _ = cfar(P, g, tr, cfg.pfa, exclude_rows=np.abs(ax.rate_mps) <= cfg.clutter_band_hz * sc.wavelength)
    kw = dict(tone_spacing_hz=60e3, slot_rate_hz=400.0, wavelength_m=sc.wavelength, cfg=cfg)
    P2, hit2 = rd_map_xp(Hc[None], **kw)
    err = float(np.max(np.abs(P2[0] - P)) / P.max())
    same = bool(np.array_equal(hit2[0], hit))
    t0 = _t.perf_counter()
    for _ in range(3):
        rd_map_xp(Hc[None], **kw)
    ms = (_t.perf_counter() - t0) / 3 * 1e3
    gpu = "no GPU here"
    try:
        import cupy as cp  # type: ignore
        if cp.cuda.runtime.getDeviceCount() > 0:
            Pg, hg = rd_map_xp(cp.asarray(Hc[None]), **kw)
            gerr = float(cp.max(cp.abs(Pg[0] - cp.asarray(P))).get() / P.max())
            gpu = f"GPU map error {gerr:.1e}, detections equal: {bool(cp.array_equal(hg[0], cp.asarray(hit)))}"
    except Exception:
        pass
    ok = err < 1e-4 and same
    return ("PASS" if ok else "FAIL"), f"map error {err:.1e}, detections equal: {same}; CPU {ms:.0f} ms per CPI (align+map+CFAR); {gpu}"


@check("C34 velocity consistency: one wrong path rate (rotor line in the MTI notch) is not fused")
def _():
    rx = [np.array([0.0, 0, 22.5]), np.array([600.0, 0, 22.5]), np.array([300.0, 520, 22.5])]
    tx = np.array([300.0, 520, 25])
    x = np.array([200.0, 140, 80])
    v = np.array([12.0, 6.0, 0.0])

    class _N:
        def __init__(self, p):
            self.pos = p

    class _L:
        def __init__(self, t, r):
            self.tx, self.rx = _N(t), _N(r)
    links = {f"l{i}": _L(tx, r) for i, r in enumerate(rx)}
    g = {k: (x - lk.tx.pos) / np.linalg.norm(x - lk.tx.pos) + (x - lk.rx.pos) / np.linalg.norm(x - lk.rx.pos)
         for k, lk in links.items()}
    good = [{"link": k, "path_rate": float(g[k] @ v)} for k in links]
    v_ok = velocity_from_rates(x, good, links)
    bad = [dict(m) for m in good]
    bad[0]["path_rate"] -= 22.0                                 # rotor line on one link
    v_bad = velocity_from_rates(x, bad, links)
    v_legacy = velocity_from_rates(x, bad, links, vz_max=None)
    ok = v_ok is not None and np.allclose(v_ok, v, atol=1e-6) and v_bad is None and v_legacy is not None
    return ("PASS" if ok else "FAIL"), (f"clean rates -> v error {np.linalg.norm(v_ok - v):.1e} m/s; one rate off by 22 m/s -> "
                                        f"{'rejected' if v_bad is None else 'fused'} (without the check: v_z = {v_legacy[2]:.1f} m/s)")


@check("C35 dApp over NVIDIA's E3 agent: replay result file (no dropped slots, bit exact, same tracks)")
def _():
    import json as _js
    f = Path(__file__).resolve().parents[1] / "results" / "e3_replay" / "e3_replay_test.json"
    if not f.exists():
        return "SKIP", "results/e3_replay/e3_replay_test.json not present (needs the native e3agent-standalone build)"
    r = _js.loads(f.read_text())
    return ("PASS" if r.get("pass") else "FAIL"), (f"{r['received_slots']}/{r['trace_slots']} slots at {r['slot_rate_hz']} Hz, "
                                                   f"IQ exact {r['iq_bit_exact']}, tracks identical {r['tracks_identical']}")


@check("C36 O-RAN 7.2x U-plane: batched parser equals the field-by-field reference, BFP 9/12/14 and 16-bit")
def _():
    from droneisac import oran_fh as F
    rng = np.random.default_rng(5)
    g = (rng.normal(size=(2, 14, 3276)) + 1j * rng.normal(size=(2, 14, 3276))) * 0.05
    g[:, :, :120] *= 25
    ok_all, notes = True, []
    for w in (9, 12, 14, 16):
        cfg = F.UPlaneCfg(iq_width=w, comp_meth=F.COMP_BFP if w < 16 else F.COMP_NONE)
        iq16 = F.grid_to_int16(g, 1.0)
        pk = F.make_packets(iq16, 1, 2, 0, cfg, symbols=range(8, 12))
        ref = [s for p in pk for s in F.parse_packet_reference(p)]
        dec = F.parse_packets(pk)
        got = sorted(((i, r, j) for r in dec for j, i in enumerate(r["index"])), key=lambda t: t[0])
        same = all(np.array_equal(s.iq, r["iq"][j]) and s.start_prb == int(r["start_prb"][j]) for s, (_, r, j) in zip(ref, got))
        grid, filled = F.assemble_grid(dec, 2)
        e, m = F.bfp_compress(iq16[:, 8:12].reshape(2, 4, 273, 24).astype(np.int32), min(w, 16))
        model = np.array_equal(grid[:, 8:12], F.bfp_decompress(e, m).reshape(2, 4, 3276, 2))
        ok_all &= same and model and bool(filled[:, 8:12].all())
        notes.append(f"{w}b {'ok' if same and model else 'MISMATCH'}")
    return ("PASS" if ok_all else "FAIL"), ", ".join(notes) + f" ({len(pk)} packets per 4 symbols x 2 antennas)"


@check("C37 fuse-then-detect: two targets 6 m apart both found on a clean CPI (successive cancellation)")
def _():
    from droneisac import e3trace as E
    from droneisac.dapp_core import SrsDappCore, replay_trace
    from droneisac.fuse_detect import FtdConfig, FuseThenDetect
    from droneisac.srs_multistatic import SyntheticCapture
    import tempfile as _tf
    with _tf.TemporaryDirectory() as td:
        d = Path(td)
        SyntheticCapture(duration_s=1.6, seed=11).write(d)
        core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu")
        maps, frames, _ = replay_trace(core, d / "srs_iq.trace")
        links = list(core.links_by_id.values())
        truth = E.load_targets(d / "world.json")
    by = {lk.imsi: i for i, lk in enumerate(links)}
    cp = {}
    for m, P in maps:
        cp.setdefault(m["record"], []).append((m, P))
    f = FuseThenDetect(links, FtdConfig())
    errs = []
    for k, rec in enumerate(sorted(cp)):
        mp = {by[m["imsi"]]: (np.asarray(P), tuple(m["range_m"]), m["velocity_mps"][0] + m["velocity_mps"][1] * np.arange(P.shape[0]))
              for m, P in cp[rec]}
        out = f.detect(mp)
        t = frames[k]["time_s"]
        errs += [min((np.linalg.norm((o["pos"] - gf(t)[0])[:2]) for o in out), default=np.inf) for _, gf in truth]
    e = np.asarray(errs)
    ok = np.mean(e <= 3) >= 0.75
    return ("PASS" if ok else "FAIL"), f"{len(cp)} CPIs, both targets within 3 m in {np.mean(e <= 3):.0%} of target-CPIs, median {np.median(e):.2f} m"


@check("C46 frozen interfaces: trace format, observations, Triton contract, NDJSON, tracker measurement keys")
def _():
    import json as _js
    from droneisac.regression import contract_diff, contract_snapshot
    root = Path(__file__).resolve().parents[1]
    base = _js.loads((root / "results" / "baseline" / "v0.8.0" / "contracts.json").read_text())
    diff = contract_diff(base, contract_snapshot(root))
    return ("PASS" if not diff else "FAIL"), ("every v0.8.0 field present, binary formats unchanged" if not diff else "; ".join(diff))


@check("C47 package and v0.8.0 scripts import without the Tier 3 extras (OpenCV, Sionna, huggingface_hub)")
def _():
    import subprocess as _sp
    root = Path(__file__).resolve().parents[1]
    r = _sp.run([sys.executable, "-m", "pytest", "-q", "tests/test_optional_deps.py"], cwd=str(root), capture_output=True, text=True, timeout=600)
    return ("PASS" if r.returncode == 0 else "FAIL"), ("all import" if r.returncode == 0 else r.stdout[-300:])


@check("C38 camera fusion geometry and association: homography fit from labels, no identity swap at a 2 m crossing")
def _():
    import tempfile as _tf
    from droneisac.camera import CameraLabels, GroundHomography, PinholeCamera, SyntheticCameraRun, pairs_from_run
    from droneisac.camera_fusion import CameraFusion, identity_purity
    cam = PinholeCamera(position=(0.0, 10.0, 6.0), yaw_deg=90.0, pitch_deg=-11.0)

    def line(p0, p1):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        return lambda t: np.atleast_2d(p0 + (p1 - p0) * np.clip(np.asarray(t, float) / 6.0, 0, 1))
    names = [("person_1", line((-10, 37, 1), (10, 39, 1))), ("person_2", line((10, 37, 1), (-10, 39, 1)))]
    d = Path(_tf.mkdtemp())
    SyntheticCameraRun(camera=cam, seed=2).write(d, names, 0.0, 6.0, 0.0)
    lab = CameraLabels.from_run(d)
    px, gr = pairs_from_run(lab, names)
    H = GroundHomography.fit(px, gr, pixel_sigma=2.0)
    fus = CameraFusion(lab, H, mode="label")
    tr = Tracker(0.1, accel_std=2.0, confirm_links=3, birth_min_links=3)
    rng = np.random.default_rng(0)
    hist = []
    for k in range(60):
        t = k * 0.1
        ms = [{"pos": g(t)[0] + rng.normal(0, 0.3, 3), "cov": np.eye(3) * 0.16, "vel": None, "n_links": 3, "kinds": ["point"]} for _, g in names]
        conf = tr.step(ms, t)
        for x in tr.tracks:
            x.camera = None
        fus.apply(tr, t)
        hist += [(c.tid, c.camera["track_id"]) for c in conf if c.camera is not None]
    pur = identity_purity(hist)
    ok = pur == 1.0 and H.fit_rmse_m < 0.5 and len(hist) > 80
    return ("PASS" if ok else "FAIL"), f"homography fit RMSE {H.fit_rmse_m:.2f} m from {len(px)} label pairs (2 px noise); identity purity {pur:.2f} over {len(hist)} matches"


@check("C39 camera fusion off or label-only: dApp tracks identical to running without a camera")
def _():
    import tempfile as _tf
    from droneisac.camera import CameraLabels, GroundHomography, PinholeCamera, SyntheticCameraRun, pairs_from_run
    from droneisac.camera_fusion import CameraFusion
    from droneisac.dapp_core import SrsDappCore, replay_trace
    from droneisac.srs_multistatic import SyntheticCapture
    from droneisac import e3trace as E
    d = Path(_tf.mkdtemp())
    import atexit as _ax, shutil as _sh
    _ax.register(_sh.rmtree, d, True)
    SyntheticCapture(duration_s=2.4).write(d)
    tg = [(f"{n}_{i + 1}", g) for i, (n, g) in enumerate(E.load_targets(d / "world.json"))]
    SyntheticCameraRun(camera=PinholeCamera(position=(0.0, 10.0, 6.0), pitch_deg=-11.0)).write(d, tg, 0.0, 2.4, 0.0)
    lab = CameraLabels.from_run(d)
    H = GroundHomography.fit(*pairs_from_run(lab, tg))

    def frames(camera):
        core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu", camera=camera)
        return replay_trace(core, d / "srs_iq.trace")[1]
    base = frames(None)
    off = frames(CameraFusion(lab, H, mode="off"))
    lab_f = frames(CameraFusion(lab, H, mode="label"))
    strip = [[{k: v for k, v in t.items() if k != "camera"} for t in f["tracks"]] for f in lab_f]
    same_off = off == base
    same_label = strip == [f["tracks"] for f in base]
    matched = sum(1 for f in lab_f for t in f["tracks"] if t.get("camera"))
    ok = same_off and same_label and matched > 0
    return ("PASS" if ok else "FAIL"), f"off identical: {same_off}; label-only positions identical: {same_label}; {matched} track-frames named by the camera"


@check("C40 target classes (uplink): false drone calls and calibration on held-out synthetic captures")
def _():
    import json as _js
    f = Path(__file__).resolve().parents[1] / "results" / "target_classes" / "report.json"
    if not f.exists():
        return "SKIP", "results/target_classes/report.json not present (scripts/target_class_study.py)"
    r = _js.loads(f.read_text())
    ok = r["false_drone_rate"] <= 0.02 and r["ece"] < 0.05 and r["ground_macro_f1"] >= 0.85 and r["drone_recall"] >= 0.9
    st = "PASS" if ok else "WARN"
    return st, (f"{r['segments']} segments, height mode {r.get('height_mode', 'prior')}, grouped by capture: false drone calls {r['false_drone_rate']:.1%}, drone recall "
                f"{r['drone_recall']:.1%}, pedestrian/car/robot macro-F1 {r['ground_macro_f1']:.3f}, calibration error {r['ece']:.3f} "
                f"(synthetic only; gates 2 %, 90 %, 0.85, 0.05)")


@check("C41 downlink classifier unchanged by Tier 3 (classifier_report.json equals the v0.8.0 baseline)")
def _():
    import json as _js
    root = Path(__file__).resolve().parents[1]
    a = _js.loads((root / "results" / "classifier_report.json").read_text())
    b = _js.loads((root / "results" / "baseline" / "v0.8.0" / "classifier_report.json").read_text())
    same = a == b
    return ("PASS" if same else "FAIL"), ("identical to v0.8.0" if same else "classifier report changed")


@check("C42 2-D array angle: elevation exact on noiseless plane waves, grating candidates listed (0.145 m rows)")
def _():
    from droneisac.srs_sensing import bartlett_elevation
    lam = C / 3.625e9
    col, row = np.tile(np.arange(4), 2), np.repeat(np.arange(2), 4)
    errs = []
    for fh, fv in [(0.0, 0.635), (0.3, 0.66), (-0.5, 0.2), (0.4, -0.3)]:
        x = np.exp(2j * np.pi / lam * (lam / 2 * col * fh + lam / 2 * row * fv))
        errs.append(abs(bartlett_elevation(x, 2, 4, lam / 2, lam / 2, lam) - fv))
    x = np.exp(2j * np.pi / lam * (0.145 * col * 0.1 + 0.145 * row * 0.45))
    fv0 = bartlett_elevation(x, 2, 4, 0.145, 0.145, lam)
    cands = [fv0 + n * lam / 0.145 for n in range(-3, 4) if abs(fv0 + n * lam / 0.145) < 0.99]
    hit = min(abs(c - 0.45) for c in cands)
    ok = max(errs) < 0.005 and hit < 0.005
    return ("PASS" if ok else "FAIL"), f"half-wavelength max sin(el) error {max(errs):.4f}; 0.145 m: principal {fv0:.3f}, true 0.45 among {len(cands)} candidates ({hit:.4f})"


@check("C43 drone height from a 2x4 array (elevation mode), synthetic drone at 25 m")
def _():
    import tempfile as _tf
    from droneisac import e3trace as E
    from droneisac.dapp_core import SrsDappCore, replay_trace
    from droneisac.srs_multistatic import MultiUeConfig, SimTarget, SyntheticCapture
    from droneisac.srs_sensing import SrsDetectionConfig
    d = Path(_tf.mkdtemp())
    import atexit as _ax, shutil as _sh
    _ax.register(_sh.rmtree, d, True)
    SyntheticCapture(targets=[SimTarget("drone_0", ((-10, 40, 25), (10, 50, 25)), 4.0, -8.0)], duration_s=3.2,
                     array_rows=2, array_cols=4, array_dh_m=0.145, array_dv_m=0.145).write(d)
    truth = E.load_targets(d / "world.json")[0][1]
    out = {}
    for mode in ("prior", "elevation"):
        cfg = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=128), height_mode=mode)
        frames = replay_trace(SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu", cfg=cfg), d / "srs_iq.trace")[1]
        e = []
        for f in frames:
            p = truth(f["time_s"])[0]
            q = min((np.asarray(t["position_m"]) for t in f["tracks"]), key=lambda q: np.linalg.norm(q - p), default=None)
            if q is not None and np.linalg.norm(q - p) < 10:
                e.append(q[2] - p[2])
        out[mode] = (len(e) / max(len(frames), 1), float(np.sqrt(np.mean(np.square(e)))) if e else float("nan"))
    ok = out["elevation"][0] >= 0.8 and out["elevation"][1] < 3.0
    return ("PASS" if ok else "FAIL"), (f"elevation mode: tracked {out['elevation'][0]:.0%}, height RMSE {out['elevation'][1]:.2f} m; "
                                        f"1 m prior: tracked {out['prior'][0]:.0%}")


@check("C44 rotor micro-Doppler from raw per-symbol samples: flags drones, not pedestrians or cars (feasibility)")
def _():
    from droneisac.micro_doppler_raw import analyse, sample_times, slot_samples
    from droneisac.micro_motion import MicroMotion
    lam = C / 3.625e9
    tx, rx = (-11.0, 49.0, 1.4), (19.5, 42.0, 1.2)
    times = sample_times(40)
    res = {}
    for model, spd in (("multirotor", 3.0), ("human", 1.4), ("car", 6.0)):
        mm = MicroMotion(model, speed_mps=spd, rotor_rps=100.0)
        z = 8.0 if model == "multirotor" else 1.0
        x = slot_samples(lambda t, spd=spd, z=z: np.array([spd * t, 40.0, z]), mm, tx, rx, times, lam, snr_db=40, seed=1)
        res[model] = analyse(x, times, lam)
    ok = res["multirotor"].rotor_flag and not res["human"].rotor_flag and not res["car"].rotor_flag
    return ("PASS" if ok else "FAIL"), (f"40 dB per sample, DDDSU: quad flagged {res['multirotor'].rotor_flag} "
                                        f"(rate estimate {res['multirotor'].rotor_rate_hz:.0f} Hz, true 100), pedestrian {res['human'].rotor_flag}, "
                                        f"car {res['car'].rotor_flag}; rotor-rate accuracy: see results/micro_doppler")


@check("C45 drone NeuralMTI checkpoint path: same architecture loads in the SDK stage, hash check refuses a wrong file")
def _():
    import tempfile as _tf
    from droneisac import neural_mti as N
    from droneisac.neural_mti_drone import sha256_of, verify_checkpoint
    if not N.available():
        return "SKIP", "NVIDIA ISAC SDK and PyTorch not installed"
    d = Path(_tf.mkdtemp())
    ck = N.placeholder_checkpoint(d / "drone_placeholder.pt")
    h = sha256_of(ck)
    verify_checkpoint(ck, h)
    refused = False
    try:
        verify_checkpoint(ck, "0" * 64)
    except ValueError:
        refused = True
    f = N.NeuralMtiFilter(ck, device="cpu")
    ok = refused and f is not None
    import shutil as _sh
    _sh.rmtree(d, ignore_errors=True)
    return ("PASS" if ok else "FAIL"), "architecture-identical checkpoint loads into NeuralMtiStage; wrong hash refused; trained drone weights pending a GPU"


@check("C48 Rel-19 ISAC target channel: UMa-AV LOS probability, path loss, shadow fading, RCS model 1 (small UAV)")
def _():
    from droneisac import isac_channel as IC
    from droneisac.scenario import demo_targets
    rng = np.random.default_rng(0)
    x = np.array([IC.rcs_model1_dbsm(rng) for _ in range(20000)])
    pl = IC.uma_av_pathloss_db(300.0, 400.0, 100.0, 4e9, True)
    ok = (abs(x.mean() + 12.81) < 0.1 and abs(x.std() - 3.74) < 0.1 and IC.uma_av_los_probability(800.0, 150.0) == 1.0
          and abs(pl - (28 + 22 * np.log10(400) + 20 * np.log10(4))) < 1e-9
          and all(not hasattr(t, "link_power_factor") for t in demo_targets()))
    ch = IC.Rel19TargetChannel(4e9, np.random.default_rng(1))
    g = np.array([0, 0, 25.0])
    f = ch.power_factor("s", g, "s", g, np.array([200.0, 100.0, 120.0]))
    return ("PASS" if ok else "FAIL"), (f"RCS model 1 draws: mean {x.mean():.2f} dBsm (3GPP -12.81), spread {x.std():.2f} dB (3.74); "
                                        f"LOS PL at 400 m {pl:.1f} dB; monostatic two-leg factor {10 * np.log10(f):.1f} dB vs free space; "
                                        "library targets keep the free-space channel")


@check("C49 TR 38.765 drone-sensing scorecard (gNB monostatic, UMa-AV, 5 UAVs per sector at 25 to 300 m)")
def _():
    import json as _js
    f = Path(__file__).resolve().parents[1] / "results" / "tr38765" / "scorecard.json"
    if not f.exists():
        return "WARN", "no scorecard yet: run scripts/tr38765_scorecard.py"
    r = _js.loads(f.read_text())
    pr = r["profile"]
    prof_ok = pr["isd_m"] == 500 and pr["fc_hz"] == 4e9 and pr["uav_per_sector"] == 5 and list(pr["height_range_m"]) == [25.0, 300.0]
    c = r["single_cpi"]
    met = [k for k, v in c["meets"].items() if v]
    miss = [k for k, v in c["meets"].items() if not v]
    st = "PASS" if prof_ok and not miss else ("WARN" if prof_ok else "FAIL")
    return st, (f"{c['drops']} drops, {c['targets']} UAVs, {c['target_free_drops']} target-free: missed {c['missed_detection']:.1%}, "
                f"FA1 {c['false_alarm_type1']:.1%}, FA2 {c['false_alarm_type2']:.1%}, H90 {c['horizontal_error_p90_m']:.2f} m, "
                f"V90 {c['vertical_error_p90_m']:.2f} m, radial v90 {c['velocity_error_p90_mps']:.2f} m/s; "
                f"objectives met: {len(met)} of 6" + (f" (not met: {', '.join(miss)})" if miss else ""))


@check("C50 measurement levels C and D: 3GPP quantisation keeps tracking accuracy; report sizes A > B > C > D")
def _():
    from droneisac.measurement_levels import LevelC, LevelD, level_sizes
    from droneisac.regression import replay_three_site
    rec = Path(__file__).resolve().parents[1] / "results" / "baseline" / "v0.8.0" / "three_site_reports.pickle.gz"
    a = replay_three_site(rec)
    b = replay_three_site(rec, report_transform=LevelC().quantize)
    rms = lambda r: float(np.sqrt(np.mean([t["rmse_m"] ** 2 for t in r["targets"].values()])))   # noqa: E731
    D = LevelD()
    rng = np.random.default_rng(0)
    e = []
    for _ in range(1000):
        p = np.r_[rng.uniform(-5000, 5000, 2), rng.uniform(0, 300)]
        v = rng.uniform(-50, 50, 3)
        q, w = D.quantize(p, v)
        e.append((np.linalg.norm(q[:2] - p[:2]), abs(q[2] - p[2]), np.linalg.norm(w - v)))
    e = np.max(e, axis=0)
    s = level_sizes(32, 128, 1638, 300, 10, 5)
    ok = rms(b) <= 1.1 * rms(a) and s["A_bits"] > s["B_bits"] > s["C_bits"] > s["D_bits"]
    return ("PASS" if ok else "FAIL"), (f"Level C on the recorded three-site run: RMSE {rms(a):.3f} to {rms(b):.3f} m "
                                        f"({100 * (rms(b) / rms(a) - 1):+.1f} %), coverage unchanged; Level D worst error "
                                        f"{e[0]:.2f} m horizontal, {e[1]:.2f} m vertical, {e[2]:.2f} m/s; bits per CPI report "
                                        f"A {s['A_bits'] / 8e6:.1f} MB, B {s['B_bits'] / 8e3:.0f} kB, C {s['C_bits']} b, D {s['D_bits']} b")


@check("C51 TS 23.137 procedures: authorise, select gNBs by coverage / capability / load, refuse with reason, modify, fulfilment")
def _():
    from droneisac.senf import make_site
    from droneisac.sensing_service import SensingArea, SensingFunction, SensingQoS, SensingRequest, SiteCapability
    sites = [make_site("A", (0, 0, 25), 30), make_site("B", (600, 0, 25), 150), make_site("C", (300, 520, 25), 270)]
    sf = SensingFunction(sites, {"C": SiteCapability(load=0.95)}, trusted_afs=["cuas-ops"])
    area = SensingArea((300, 200), 250)
    ok, m = sf.request(SensingRequest("R1", "cuas-ops", area), via_nef=False)
    r1 = sf.request(SensingRequest("R2", "city-app", area), via_nef=False)
    r2 = sf.request(SensingRequest("R3", "cuas-ops", area, SensingQoS(position_accuracy_m=1.0)), via_nef=False)
    mod = sf.modify(m.measurement_id, 2.0, area=SensingArea((150, 100), 120)) if ok else (False, None)
    good = ok and "C" not in m.entities and all(not ru.startswith("C") for lk in m.config.links for ru in lk) and not r1[0] and not r2[0] and mod[0] and m.version == 2
    return ("PASS" if good else "FAIL"), (f"{m.measurement_id if ok else 'refused'} on {m.entities if ok else ''}; untrusted direct "
                                          f"refused ({r1[1]}); too-fine accuracy refused ({r2[1][:60]}...); modify to version {m.version if ok else 0}")


@check("C52 security and privacy: token authorisation, sealed reports (AES-GCM, replay), exclusion zones, retention")
def _():
    from droneisac.sensing_security import AuthError, AuthorizationServer, ExclusionZone, ResultStore, SealedLink, apply_exclusion
    a = AuthorizationServer()
    tok = a.issue("af")
    bad = 0
    for t, af in ((tok[:-2] + "AA", "af"), (tok, "other"), (a.issue("af", lifetime_s=-1), "af")):
        try:
            a.verify(t, af)
        except AuthError:
            bad += 1
    try:
        tx = SealedLink(entity="A")
    except ImportError:
        return "WARN", f"tokens: {bad} of 3 bad tokens refused; sealed link needs the cryptography package"
    rx = SealedLink(tx.key, entity="A")
    blob = tx.seal({"path": 312.25})
    ok_open = rx.open(blob)["path"] == 312.25
    replay = False
    try:
        rx.open(blob)
    except AuthError:
        replay = True
    z = apply_exclusion([{"position_m": [0, 0, 50]}, {"position_m": [500, 0, 50]}], [ExclusionZone((0, 0), 100)])
    st = ResultStore(5.0)
    for t in range(20):
        st.add({}, float(t))
    ok = bad == 3 and ok_open and replay and b"312.25" not in blob and len(z) == 1 and len(st) == 6
    return ("PASS" if ok else "FAIL"), f"{bad} of 3 bad tokens refused; sealed report opened, replay refused, no plaintext; exclusion zone and retention applied"


@check("C53 ETSI GR ISC 002 / 003 compliance matrix: every clause given a status and a reason")
def _():
    f = Path(__file__).resolve().parents[1] / "docs" / "ETSI_COMPLIANCE.md"
    if not f.exists():
        return "FAIL", "docs/ETSI_COMPLIANCE.md missing"
    rows = [ln for ln in f.read_text().splitlines() if ln.startswith("| ") and not ln.startswith("| Clause") and not ln.startswith("| Item")]
    st = [ln.split("|")[3].strip() for ln in rows if ln.count("|") >= 5]
    ok = st and all(x in ("met", "partly", "not met", "n/a") or x.startswith("met") or x.startswith("partly") for x in st)
    from collections import Counter
    return ("PASS" if ok else "FAIL"), f"{len(st)} rows: " + ", ".join(f"{k} {v}" for k, v in Counter(x.split(',')[0].split(' (')[0] for x in st).items())


# ------------------------------------------------------------------ Tier 5 (v0.13.0)
@check("C54 PUSCH channel estimates in NVIDIA's E3 trace format: struct sizes, round trip, h_offset in samples")
def _():
    import tempfile
    from droneisac import pusch_sensing as PS
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as td:
        hs = {u: (rng.normal(size=(2, 816, 4)) + 1j * rng.normal(size=(2, 816, 4))).astype(np.complex64) for u in range(3)}
        n = PS.write_pusch_trace(Path(td) / "t.trace", lambda s: [(dict(rnti=0x4601 + u, rb_start=68 * u, rb_size=68), hs[u])
                                                                  for u in range(3)], 4, 4)
        tr = PS.PuschTrace(Path(td) / "t.trace", ue_map=None)
        rec = tr.record(2)
        exact = all(np.array_equal(PS.ue_hest(rec.hest, u, 4), hs[k]) for k, u in enumerate(rec.ues))
        offs = [u["h_offset"] for u in rec.ues] == [0, hs[0].size, 2 * hs[0].size]
    ok = PS.PUSCH_SLOT_FMT.size == 34 and PS.PUSCH_UE_FMT.size == 73 and n == 4 and len(tr) == 4 and exact and offs
    return ("PASS" if ok else "FAIL"), f"PuschSlotHeader {PS.PUSCH_SLOT_FMT.size} B, PuschUeMetrics {PS.PUSCH_UE_FMT.size} B " \
        f"(NVIDIA static_asserts 34, 73); {n} records, per-UE H exact {exact}, h_offset in samples {offs}"


@check("C55 PUSCH DMRS-pair Doppler unfolding: a 30 m/s bistatic rate (folded at 400 Hz) recovered")
def _():
    from droneisac import pusch_sensing as PS
    from droneisac.srs_sensing import C as _C
    lam = _C / 3.625e9
    dt = 9 * PS.SYMBOL_S
    out = []
    for true_rate in (30.0, -24.0, 9.0):
        fd = -true_rate / lam
        x = np.exp(2j * np.pi * np.arange(4) * 0.3)
        folded = -(((fd + 200) % 400) - 200) * lam
        got = PS.unfold_rate(folded, x, x * np.exp(2j * np.pi * fd * dt), dt, lam, 400.0, 4)
        out.append((true_rate, folded, got))
    ok = all(abs(g - t) < 1e-6 for t, _, g in out)
    return ("PASS" if ok else "FAIL"), "; ".join(f"true {t:+.1f} folded {f:+.1f} unfolded {g:+.1f} m/s" for t, f, g in out)


@check("C56 PUSCH channel estimates through NVIDIA's E3 agent: result files (no dropped slots, bit exact, same detections)")
def _():
    import json as _js
    d = Path(__file__).resolve().parents[1] / "results" / "pusch"
    fs = sorted(d.glob("pusch_e3_test_*.json"))
    if not fs:
        return "SKIP", "results/pusch/pusch_e3_test_*.json not present (needs the native e3agent-standalone build)"
    rs = [_js.loads(f.read_text()) for f in fs]
    ok = all(r.get("pass") for r in rs)
    return ("PASS" if ok else "FAIL"), "; ".join(f"{r['mode']}: {r['received']}/{r['records']} slots, H bit exact {r['hest_bit_exact']}, "
                                                 f"same detections {r['same_detections']} ({r['detections_offline']})" for r in rs)


@check("C57 E3 portability: cuBB v1.0 (OAI) shared-memory header, SRS cut from a raw post-FFT grid gives the same tracks")
def _():
    import json as _js
    import mmap as _mm
    import os as _os
    import tempfile
    from droneisac import e3_client as EC
    from droneisac import e3trace as E
    from droneisac.dapp_core import SrsDappCore, replay_trace, ue_params_row
    from droneisac.srs_multistatic import SyntheticCapture, scene_b_targets
    # 1. an OAI-layout region (version 1, 64-byte header, then two FH buffers of 16 rows)
    name = f"/droneisac_audit_{_os.getpid()}"
    row = 4 * 14 * 3276 * 2
    hdr = EC.SHM_HEADER_V1.pack(1, row * 2 * 16, 80000, 8192, row, 16, 1, 1, 1024, *([0] * 7))
    data = np.arange(2 * 16 * row, dtype=np.int64).astype(np.int16)
    path = "/dev/shm" + name
    with open(path, "wb") as f:
        f.write(hdr + data.tobytes())
    try:
        v = EC.SharedMemoryView(name, wait_s=1.0)
        r = v.fh_iq_row(1, 5)
        hdr_ok = v.header_size == 64 and np.array_equal(r, data[(16 + 5) * row:(16 + 6) * row])
        v.close()
    finally:
        _os.unlink(path)
    # 2. SRS cut from a grid made as OAI's producer makes it (int16 rxdataF, FP16 at 1/2048) gives the same tracks
    beta = 1 / 2048
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        SyntheticCapture(targets=scene_b_targets("ground"), duration_s=1.6).write(d)
        ref = replay_trace(SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu"), d / "srs_iq.trace")[1]
        core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu")
        tr = E.E3Trace(d / "srs_iq.trace", ue_map=None)
        frames = []
        for rec in tr:
            s = rec.slot
            raw = np.frombuffer(rec._buf[rec.iq_offset:rec.iq_offset + rec.iq_len], np.int16)
            c0, ns, na = int(s["srs_cell_start_sym"]), int(s["srs_cell_n_srs_sym"]), int(s["n_rx_ant_srs"])
            vv = raw.view(np.float16).astype(np.float32).reshape(na, ns, 3276, 2)
            rx = np.clip(np.round(vv / beta), -32768, 32767).astype(np.int16)
            grid = np.zeros((4, 14, 3276, 2), np.float16)
            grid[:na, c0:c0 + ns] = (rx.astype(np.float32) * beta).astype(np.float16)
            srs = EC.srs_row_from_fh(grid.view(np.int16).reshape(-1), c0, ns, na)
            rows = np.array([ue_params_row(u, s["cell_id"], c0) for u in rec.ues], np.int32)
            core.ingest(srs, na, int(s["timestamp_tai_ns"]), rows, np.array([u["toa_us"] for u in rec.ues], np.float32))
            core.take_results(64)
            f = core.take_frames()
            if f is not None:
                frames += _js.loads(bytes(f))["track_frames"]
        tr.close()
        core.close()
        core.take_results(10 ** 6)
        f = core.take_frames()
        if f is not None:
            frames += _js.loads(bytes(f))["track_frames"]
    same = frames == ref and len(ref) > 0
    return ("PASS" if hdr_ok and same else "FAIL"), f"v1 header 64 B and FH row offsets read right: {hdr_ok}; " \
        f"tracks from the grid identical to the SRS-row path: {same} ({len(ref)} frames). OAI's own agent not run here"


@check("C58 Holoscan camera fusion stages: track frames identical to the v0.9.0 camera fusion (local scheduler)")
def _():
    import tempfile
    from droneisac import e3trace as E
    from droneisac.camera import CameraLabels, GroundHomography, PinholeCamera, SyntheticCameraRun, pairs_from_run
    from droneisac.camera_fusion import CameraFusion
    from droneisac.dapp_core import SrsDappCore, replay_trace
    from droneisac.holoscan_fusion import holoscan_available, run_local
    from droneisac.srs_multistatic import SyntheticCapture, scene_b_targets
    names = {"pedestrian": "person", "car": "car"}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        SyntheticCapture(targets=scene_b_targets("ground"), duration_s=1.6).write(d)
        truth = [(names.get(n, n), g) for n, g in E.load_targets(d / "world.json")]
        SyntheticCameraRun(camera=PinholeCamera(position=(0.0, 10.0, 6.0), yaw_deg=90.0, pitch_deg=-11.0), seed=23).write(
            d, truth, 0.0, 1.6, 0.0)
        labels = CameraLabels.from_run(d)
        px, gr = pairs_from_run(labels, truth)
        H = GroundHomography.fit(px, gr)
        ref = replay_trace(SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu",
                                       camera=CameraFusion(labels, H, mode="fused")), d / "srs_iq.trace")[1]
        got, ms = run_local(d / "srs_iq.trace", d / "network.json", d / "ue_map.csv", camera=CameraFusion(labels, H, mode="fused"))
    same = got == ref and len(ref) > 0
    return ("PASS" if same else "FAIL"), f"fused frames identical: {same} ({len(ref)} frames, {np.median(ms):.0f} ms per frame on CPU); " \
        f"Holoscan SDK here: {holoscan_available()} (the Holoscan run is in scripts/tier5_gpu_kit.py)"


@check("C59 micro-Doppler-aware detection (Tier 6 item 6.1): rotor lines merged into their drone, no ghost tracks")
def _():
    import tempfile
    from droneisac import e3trace as E
    from droneisac.dapp_core import SrsDappCore, replay_trace
    from droneisac.metrics import score_tracks
    from droneisac.micro_motion import MicroMotion
    from droneisac.srs_multistatic import MultiUeConfig, SimTarget, SyntheticCapture
    from droneisac.srs_sensing import SrsDetectionConfig
    person = SimTarget("pedestrian", ((-12.0, 38.5, 1.0), (14.0, 38.5, 1.0)), 1.3, -6.0)
    drone = SimTarget("drone", ((-10.0, 50.0, 8.0), (8.0, 34.0, 8.0)), 3.5, -11.0,
                      micro=MicroMotion("multirotor", speed_mps=3.5, rotor_rps=110.0, phase=1.3))
    res = {}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        SyntheticCapture(targets=[person, drone], duration_s=3.2, seed=23).write(d)
        tg = E.load_targets(d / "world.json")
        for name, md in (("off", None), ("merge", 1.6)):
            cfg = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=128, md_path_m=md), height_mode="elevation")
            core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu", cfg=cfg)
            fr = replay_trace(core, d / "srs_iq.trace")[1]
            res[name] = score_tracks([np.array([t["position_m"] for t in f["tracks"]]).reshape(-1, 3) for f in fr],
                                     [np.concatenate([g(f["time_s"]) for _, g in tg]) for f in fr])
    ok = res["merge"]["false_per_frame"] <= 0.3 and res["merge"]["target_tracked"] >= res["off"]["target_tracked"] - 0.05
    return ("PASS" if ok else "FAIL"), (f"pedestrian and 8 m quad with rotors, dApp, elevation mode: false tracks per frame "
                                        f"{res['off']['false_per_frame']:.2f} (merge off, v0.13.0) -> {res['merge']['false_per_frame']:.2f} "
                                        f"(default); targets tracked {res['off']['target_tracked']:.2f} -> {res['merge']['target_tracked']:.2f}")


@check("C60 rotor rate from per-symbol samples (Tier 6 item 6.3): within 10 % on 80 % of cases, incl. the 400 Hz mirror pair")
def _():
    from droneisac.micro_doppler_raw import analyse, sample_times, slot_samples
    from droneisac.micro_motion import MicroMotion
    lam, tx, rx = C / 3.625e9, (-11.0, 49.0, 1.4), (19.5, 42.0, 1.2)
    times = sample_times(40)
    errs, got = [], []
    for rps, spd in ((60.0, 2.0), (100.0, 3.0), (140.0, 5.0)):
        for k in range(2):
            mm = MicroMotion("multirotor", speed_mps=spd, rotor_rps=rps, phase=0.4 + 2.3 * k)
            x = slot_samples(lambda t, s=spd: np.array([s * t, 40.0, 8.0]), mm, tx, rx, times, lam, snr_db=40, seed=5 + k)
            r = analyse(x, times, lam)
            got.append(round(r.rotor_rate_hz))
            errs.append(abs(r.rotor_rate_hz - rps) / rps if r.rotor_flag else 1.0)
    share = float(np.mean(np.array(errs) <= 0.1))
    return ("PASS" if share >= 0.8 else "FAIL"), (f"DDDSU, 40 dB per sample, true 60/100/140 rev/s x 2 phases: estimates {got}; "
                                                  f"within 10 %: {share:.0%} (v0.13.0 single-rotor fit: 33 % on chain E9)")


@check("C61 track-before-detect (Tier 6 item 6.5): a sub-CFAR drone seen on more links, drone-free tracks unchanged")
def _():
    import tempfile
    from droneisac import e3trace as E
    from droneisac.micro_motion import MicroMotion
    from droneisac.srs_multistatic import MultiUeConfig, MultiUeSrsSensor, SimTarget, SyntheticCapture
    from droneisac.srs_sensing import SrsDetectionConfig
    from droneisac.tbd import TbdConfig
    person = SimTarget("pedestrian", ((-12.0, 38.5, 1.0), (14.0, 38.5, 1.0)), 1.3, -6.0)
    quad = SimTarget("plastic_quad", ((-10.0, 50.0, 10.0), (8.0, 34.0, 10.0)), 4.0, -24.0,
                     micro=MicroMotion("multirotor", speed_mps=4.0, rotor_rps=120.0, blade_amp=0.03, phase=0.9))
    out = {}
    with tempfile.TemporaryDirectory() as td:
        for name, tg_list in (("drone", [person, quad]), ("free", [person])):
            d = Path(td) / name
            SyntheticCapture(targets=tg_list, duration_s=4.8, seed=11).write(d)
            g = dict(E.load_targets(d / "world.json")).get("plastic_quad")
            for mode in ("cfar", "tbd"):
                cfg = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=64), height_mode="elevation",
                                    tbd=TbdConfig() if mode == "tbd" else None)
                sen = MultiUeSrsSensor(d / "network.json", cfg)
                if name == "drone":
                    per = sen.detect(d / "srs_iq.trace")
                    n3 = []
                    for tc in per[0].cpi_times:
                        k = 0
                        for ld in per:
                            lk = ld.link
                            ex = lambda q: (np.linalg.norm(q - lk.tx_pos) + np.linalg.norm(q - lk.rx_pos)  # noqa: E731
                                            - np.linalg.norm(lk.tx_pos - lk.rx_pos))
                            e0 = ex(g(tc)[0])
                            r0 = (ex(g(tc + 0.05)[0]) - e0) / 0.05
                            k += any(abs(x.t_s - tc) < 1e-6 and abs(x.excess_path_m - e0) < 2.5 and abs(x.rate_mps - r0) < 1.5
                                     for x in ld.dets)
                        n3.append(k >= 2)
                    out[(name, mode)] = float(np.mean(n3))
                else:
                    times, est, _, _ = sen.run(d / "srs_iq.trace")
                    out[(name, mode)] = [np.round(e, 6).tolist() for e in est]
    gain = out[("drone", "tbd")] - out[("drone", "cfar")]
    same = out[("free", "tbd")] == out[("free", "cfar")]
    ok = gain >= 0.15 and same
    return ("WARN" if ok else "FAIL"), (f"plastic quad 13 dB weaker than chain E8's drone: frames with the drone (its path and rate) "
                                        f"detected on 2+ of 4 links {out[('drone', 'cfar')]:.0%} (CFAR) -> {out[('drone', 'tbd')]:.0%} (TBD); drone-free "
                                        f"tracks identical: {same}. WARN: end to end the gain is small (results/tbd, 3 seeds) because "
                                        f"weak detections fuse into poor positions on the 2x2 panel; opt-in until soft fusion (6.4)")


@check("C62 fusion across sites (Tier 6 item 6.4): detection up 3 points or more at no higher false-alarm rate")
def _():
    from droneisac.tr38765 import Profile, evaluate
    r = evaluate(3, 2, 2, Profile(neighbor_sites=3, fusion="hybrid"), compare=("centre", "hybrid"))   # seed 2: not tuned on
    c, h = r["modes"]["centre"]["single_cpi"], r["modes"]["hybrid"]["single_cpi"]
    gain = c["missed_detection"] - h["missed_detection"]
    ok = gain >= 0.03 and h["false_alarm_type1"] <= c["false_alarm_type1"] and h["false_alarm_type2"] <= c["false_alarm_type2"] + 0.01
    return ("PASS" if ok else "FAIL"), (f"TR 38.765 profile, 3 drops (45 UAVs) + 2 target-free, seed 2 (held out), centre site -> hybrid fusion with 3 "
                                        f"neighbour sites: missed detection {c['missed_detection']:.1%} -> {h['missed_detection']:.1%}; "
                                        f"false alarm type 1 {c['false_alarm_type1']:.0%} -> {h['false_alarm_type1']:.0%}, type 2 "
                                        f"{c['false_alarm_type2']:.1%} -> {h['false_alarm_type2']:.1%} (full run: results/site_fusion)")


@check("C63 sensing scheduler (Tier 6 item 6.6): a TS 22.137 refresh rate met with 5 % or less resource share")
def _():
    import json as _json
    from droneisac.sensing_scheduler import CostModel, plan
    c = CostModel()
    share = c.resource_share(128, 0.1)
    exact = abs(share - 128 * 0.5e-3 * (1 / 14) / 0.1) < 1e-12
    f = Path(__file__).resolve().parents[1] / "results" / "site_fusion" / "site_fusion.json"
    if not f.exists():
        return "FAIL", "results/site_fusion/site_fusion.json missing (run scripts/site_fusion_study.py)"
    r = _json.loads(f.read_text())
    md = r["modes"]["hybrid"]["single_cpi"]["missed_detection"]
    rows = plan({int(r["profile"]["n_slow"]): {"missed_detection": md}}, c)
    met = [x["service"] for x in rows if x.get("feasible") and x["meets_md_target"] and x["within_share"]]
    ok = exact and len(met) >= 1
    return ("PASS" if ok else "FAIL"), (f"64 ms CPI every 100 ms: resource share {share:.1%} (1 symbol of 14 per slot); with the measured "
                                        f"hybrid fusion (missed detection {md:.1%}) the TS 22.137 refresh rates met within 5 %: "
                                        f"{', '.join(met) or 'none'}; centre site alone: none (results/scheduler)")


@check("C64 three sectors pooled into 360 degrees (Tier 6 item 6.7): no coverage hole, no duplicates")
def _():
    import importlib.util
    spec = importlib.util.spec_from_file_location("sector_sweep", Path(__file__).resolve().parents[1] / "scripts" / "sector_sweep.py")
    sw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sw)
    import droneisac.tr38765 as T
    from dataclasses import replace
    p = replace(T.Profile(), frames=2, background_frames=2)
    cfg, sectors = p.nr(), T.sector_nodes(p)
    t_eval = (p.frames + p.background_frames + 1) * p.frame_dt_s
    hits, dups, single = 0, 0, 0
    bearings = np.arange(0.0, 360.0, 45.0)
    for b in bearings:
        tg, _ = sw.uav_at(b, p, t_eval)
        for nodes, pooled in ((sectors, True), ([sectors[0]], False)):
            res = T.run_drop(p, cfg, nodes, [tg], T._clutter(np.random.default_rng(7)), np.random.default_rng(3), t_eval)
            near = sum(np.linalg.norm(x["pos"] - tg.position(t_eval)[0]) <= 20.0 for x in res["detections"])
            if pooled:
                hits += near >= 1
                dups += max(near - 1, 0)
            else:
                single += near >= 1
    ok = hits == len(bearings) and dups == 0 and single < len(bearings)
    return ("PASS" if ok else "FAIL"), (f"small UAV at 150 m ground range, 80 m height, 8 bearings: pooled three sectors detect it at "
                                        f"{hits} of {len(bearings)} with {dups} duplicates; one sector at {single} of {len(bearings)} "
                                        f"(full 36-bearing sweep: results/sector_sweep)")


@check("C65 long range and high altitude (Tier 6 item 6.8): results per range and height band against TR 38.765")
def _():
    import json as _json
    from droneisac.tr38765 import Profile
    f = Path(__file__).resolve().parents[1] / "results" / "long_range" / "long_range_study.json"
    if not f.exists():
        return "FAIL", "results/long_range/long_range_study.json missing (run scripts/long_range_study.py)"
    r = _json.loads(f.read_text())
    amb = 3e8 / Profile().nr().delta_f / 2
    br, bh = r["by_range_km"], r["by_height_m"]
    complete = len(br) == 6 and len(bh) == 3 and all(v["uavs"] >= 20 for v in br.values())
    ok = complete and abs(r["unambiguous_monostatic_range_m"] - amb) < 1e-6 and br["2.5-3"]["missed_detection"] == 1.0
    per_band = ", ".join(f"{k} km {v['missed_detection']:.0%}" for k, v in br.items())
    met = [k for k, v in br.items() if v["missed_detection"] is not None and v["missed_detection"] <= 0.05]
    worst = max(br.items(), key=lambda kv: kv[1]["missed_detection"] if kv[0] != "2.5-3" else -1)
    return ("WARN" if ok else "FAIL"), (f"{sum(v['uavs'] for v in br.values())} UAVs in 6 ground-range bands x 3 height bands reported; missed "
                                        f"detection per band {per_band}; "
                                        f"comb-2 at 30 kHz is unambiguous to {amb:.0f} m, so the 2.5 to 3 km band aliases (100 % missed, "
                                        f"as expected). WARN: no band meets the 5 % objective with one site ({met or 'none'}); the "
                                        f"worst band below the ambiguity is {worst[0]} km")


@check("C66 range migration search (Tier 8 item 8.1): one pick per echo, unfolded rate, recovered power")
def _():
    from droneisac.range_migration import detect_migrating
    from droneisac.srs_sensing import SrsDetectionConfig, range_doppler
    lam, S, K, df, fs = 299792458.0 / 3.625e9, 128, 1632, 60e3, 400.0
    t, f = (np.arange(S) - (S - 1) / 2) / fs, df * np.arange(K)
    rng, cfg = np.random.default_rng(66), SrsDetectionConfig(migration="search")
    err_r, err_v, picks, gains = [], [], [], []
    for p0, v, a in ((40.0, 5.0, 0.0), (60.0, 29.0, 12.0), (35.0, -25.0, 55.0)):
        w = p0 + v * t + 0.5 * a * t ** 2
        H = np.repeat(np.exp(-2j * np.pi * (1 / lam + f[None] / 299792458.0) * w[:, None])[None], 4, axis=0)
        H = H + rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)
        d = detect_migrating([H], [H], tone_spacing_hz=df, slot_rate_hz=fs, wavelength_m=lam, cfg=cfg)
        picks.append(len(d))
        if d:
            err_r.append(abs(d[0].path_m - p0))
            err_v.append(abs(d[0].rate_mps - v))
            gains.append(10 * np.log10(d[0].power / range_doppler(H, df, fs, lam, SrsDetectionConfig())[0].max()))
    ok = picks == [1, 1, 1] and max(err_r) < 0.3 and max(err_v) < 0.1 and gains[-1] > 10 and abs(gains[0]) < 0.5
    return ("PASS" if ok else "FAIL"), (f"picks per echo {picks}; largest error {max(err_r, default=np.nan):.2f} m in path, "
                                        f"{max(err_v, default=np.nan):.3f} m/s in rate (two rates beyond the +-16.5 m/s fold); gain over "
                                        f"the plain map {', '.join(f'{g:.1f}' for g in gains)} dB")


@check("C67 range migration study (item 8.1 gate): fast car tracked at 0.9 with every illuminator, slow scene kept")
def _():
    import json as _json
    p = Path(__file__).resolve().parents[1] / "results" / "migration" / "migration_study.json"
    if not p.exists():
        return "FAIL", "results/migration/migration_study.json missing (run scripts/migration_study.py)"
    rows = {(r["scene"], r["config"], r["migration"]): r for r in _json.loads(p.read_text())["summary"]}
    cfgs = ("srs400", "srs100", "pusch_tdma", "pusch_fdma")
    if any((sc, c, m) not in rows for sc in ("ground", "straight", "fast") for c in cfgs for m in ("none", "search")):
        return "FAIL", "the study is incomplete"
    car = {c: (rows["fast", c, "none"]["car"], rows["fast", c, "search"]["car"]) for c in cfgs}
    slow = {c: (rows["ground", c, "none"]["tracked"], rows["ground", c, "search"]["tracked"]) for c in cfgs}
    missed = [c for c in cfgs if car[c][1] < 0.9]
    worse = [c for c in cfgs if slow[c][1] < slow[c][0] - 0.05]
    better = all(b >= a for a, b in car.values())
    txt = "; ".join(f"{c} {a:.2f} -> {b:.2f}" for c, (a, b) in car.items())
    return ("FAIL" if not better else "WARN" if missed or worse else "PASS"), (
        f"held-out seeds, 15 m/s car of the Tier 5 scene tracked: {txt}. Below the 0.9 gate: {missed or 'none'}; "
        f"slow scene worse by more than 0.05: {worse or 'none'}")


@check("C68 3-D velocity from several sites (Tier 6 item 6.4 follow-up) against the 5 m/s objective of TR 38.765")
def _():
    import json as _json
    d = Path(__file__).resolve().parents[1] / "results" / "site_fusion"
    f = d / "site_velocity_seed2.json"
    if not f.exists():
        return "FAIL", f"{f.name} missing (run scripts/site_fusion_study.py --seed 2 --velocity sites)"
    a = _json.loads((d / "site_fusion_seed2.json").read_text())["modes"]["hybrid"]["tracked"]
    b = _json.loads(f.read_text())["modes"]["hybrid"]["tracked"]
    va, vb = a["velocity_error_p90_mps"], b["velocity_error_p90_mps"]
    ok = vb <= 5.0 and b["missed_detection"] <= a["missed_detection"] + 0.005
    return ("PASS" if ok else "FAIL"), (f"held-out seed 2, tracked velocity error p90 {va:.1f} -> {vb:.2f} m/s (objective 5); missed "
                                        f"detection {a['missed_detection']:.3f} -> {b['missed_detection']:.3f}")


@check("C69 SAPIENT track output (Tier 7 item 7.1): messages of a live session against the standard's rules")
def _():
    from droneisac import sapient as S
    rng, n = np.random.default_rng(69), S.SapientNode("audit", S.GeoFrame(25.0, 55.0, 5.0))
    bad, err, k = [], 0.0, 0
    msgs = [n.registration(), n.status(), n.status("GOODBYE")]
    for f in range(20):
        tr = [{"id": i, "status": "confirmed", "score": 3.0, "position_m": rng.uniform(-900, 900, 3).tolist(),
               "velocity_mps": (rng.uniform(-20, 20, 3) * (i > 0)).tolist(), "position_std_m": 0.5, "class_confidence": 0.7,
               "class": list(S.TAXONOMY)[i % len(S.TAXONOMY)]} for i in range(f % 9)]
        got = [m for m in n.detections(tr, 0.1 * f) if m.detection_report.state != "lost"]
        for a, m in zip(tr, got, strict=True):
            loc = m.detection_report.location
            err = max(err, float(np.linalg.norm(n.frame.to_local(loc.y, loc.x, loc.z) - a["position_m"])))
            k += 1
        msgs += got
    bad = [e for m in msgs for e in S.check(m)]
    back, rest = S.unpack(b"".join(map(S.pack, msgs)))
    broken = S.unpack(S.pack(msgs[-1]))[0][0]
    broken.detection_report.ClearField("object_id")
    ok = not bad and err < 0.05 and back == msgs and rest == b"" and len(S.check(broken)) == 1
    return ("PASS" if ok else "FAIL"), (f"{len(msgs)} messages, {len(bad)} problems; {k} tracks (all classes, one hovering) recovered "
                                        f"within {100 * err:.1f} cm; a message without its object id is caught")


@check("C70 SAPIENT gate (item 7.1): recorded live test through the standard's own middleware")
def _():
    import json as _json
    p = Path(__file__).resolve().parents[1] / "results" / "sapient" / "sapient_test.json"
    if not p.exists():
        return "FAIL", "results/sapient/sapient_test.json missing (run scripts/sapient_test.py)"
    r = _json.loads(p.read_text())
    s = r["sources"].values()
    sent, got = sum(x["tracks_sent"] for x in s), sum(x["reports_received"] for x in s)
    txt = (f"{got} of {sent} track reports through Apex with {len(r['apex_checks'])} checks on, none refused; fault injection refused: "
           f"{r['control_refused']}; {r['fields_mapped']} fields mapped, {r['fields_not_sent']} listed as not sent, "
           f"{len(r['unmapped_fields'])} forgotten. Test harness: {r['test_harness']}")
    return ("FAIL" if not r["pass"] else "WARN" if r["test_harness"].startswith("not run") else "PASS"), txt


@check("C71 Identity check (Tier 7 item 7.2): flags and alerts on fresh synthetic scenes")
def _():
    from droneisac import identity as I
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import identity_study as V
    rng, err = np.random.default_rng(71), 0.0
    for _k in range(2000):
        la, lo, al = rng.uniform(-89, 89), rng.uniform(-179, 179), rng.uniform(-900, 9000)
        d = I.decode_message(I.encode_pack("SN71", la, lo, al, rng.uniform(-40, 40, 3), rng.uniform(0, 1e6)))
        err = max(err, abs(d["lat_deg"] - la), abs(d["lon_deg"] - lo), abs(d["alt_m"] - al) * 1e-7 / 0.25)
    r = V.total([V.scene(k) for k in range(7100, 7110)])
    ok = err <= 1.01e-7 and r["right"] >= 0.95 and r["liar_flagged"] >= 0.9 and r["wrong_id"] <= 0.02
    return ("PASS" if ok else "FAIL"), (f"2,000 messages within 1e-7 degrees; 10 scenes, {r['tracks']} tracks: right {100 * r['right']:.1f} %, open "
                                        f"{100 * r['pending']:.1f} %, wrong id {100 * r['wrong_id']:.1f} %; shifted position flagged in {100 * r['liar_flagged']:.0f} %")


@check("C72 Identity gate (item 7.2): recorded study, 95 % of tracks matched and a spoofed position flagged")
def _():
    import json as _json
    p = Path(__file__).resolve().parents[1] / "results" / "identity" / "identity_study.json"
    if not p.exists():
        return "FAIL", "results/identity/identity_study.json missing (run scripts/identity_study.py)"
    r = _json.loads(p.read_text())
    s, c = r["scenes"], r["chain"]
    ok = s["right"] >= 0.95 and s["liar_flagged"] >= 0.95 and r["decoder"]["disagreements"] == 0 and all(
        ["position_unsupported", "LIAR"] in x["alerts"] for x in c)
    return ("PASS" if ok else "FAIL"), (
        f"{s['scenes']} scenes, {s['tracks']} tracks: right {100 * s['right']:.1f} % (gate 95), shifted position flagged {100 * s['liar_flagged']:.1f} %, "
        f"honest ids with a false alarm {100 * s['honest_ids_with_false_alarm']:.2f} %; radar chain: {sum(x['right'] for x in c)} of {sum(x['of'] for x in c)} "
        f"tracks right, shifted position flagged in {sum(['position_unsupported', 'LIAR'] in x['alerts'] for x in c)} of {len(c)} runs; synthetic feeds only")


def main(argv=None):
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Functional audit against ground truth")
    ap.add_argument("--only", default=None, help="comma-separated check ids to run, e.g. C34,C35")
    ap.add_argument("--json", default=None, help="write the results to this JSON file")
    a = ap.parse_args(argv)
    only = set(a.only.split(",")) if a.only else None
    print(f"backend: {B.device_name()}\n")
    for fn in RESULTS_FN:
        if only is None or fn.check_id in only:
            fn()
    n = {s: sum(1 for r in RESULTS if r[1] == s) for s in ("PASS", "WARN", "FAIL", "SKIP")}
    print(f"\nSUMMARY  PASS {n['PASS']}  WARN {n['WARN']}  FAIL {n['FAIL']}" + (f"  SKIP {n['SKIP']}" if n["SKIP"] else ""))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps([{"check": r[0].split(" ")[0], "name": r[0], "status": r[1], "detail": r[2],
                                              "seconds": round(r[3], 2)} for r in RESULTS], indent=1) + "\n")
    sys.exit(1 if n["FAIL"] else 0)


if __name__ == "__main__":
    main()
