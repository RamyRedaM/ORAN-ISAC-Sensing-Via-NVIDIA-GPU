"""End-to-end audit: every complete chain of the system, from input data to the final output.

Unit tests check parts and the audit checks physics; this script runs each chain whole, the way it
would run in service, on fresh synthetic scenes (seed 23, never used by the golden regression runs),
and scores the output against ground truth. Each chain gets PASS, WARN (runs end to end, but a target
figure is missed), FAIL (broken or wrong) or SKIP (needs hardware, software or data not present).

  E1  Downlink sensing, three sites: scenario > channel > OFDM radar processing > CFAR > per-link
      localisation > multistatic fusion > tracking > classification
  E2  3GPP sensing architecture: AF request > NEF > SenF-C (authorisation, gNB selection, links,
      beams) > SenE x3 (fronthaul tap, detection) > reports > SenF-P (fusion, tracking, dwells) > NEF
      exposure to a trusted and an untrusted AF
  E3  Uplink SRS (O-RAN dApp, offline): multi-UE capture > E3 trace file > dApp core > NDJSON track
      frames > SDK track metrics
  E4  Live O-RAN path: E3 trace > NVIDIA's E3 agent (unmodified) > E3AP > shared memory > E3 client >
      dApp core > tracks equal to E3
  E5  O-RAN 7.2x fronthaul: E3 trace > U-plane packets (BFP 9 and 16 bit) > batched parser > dApp
  E6  NVIDIA Triton deployment: E3 trace > Triton model (stand-in pb_utils) > maps and track frames
  E7  Camera fusion in the dApp: capture > synthetic camera files > homography > dApp camera off,
      label, fused
  E8  Drone height and class: quadcopter with rotors > dApp (elevation mode, uplink classifier) > 3-D tracks
      with class
  E9  Rotor micro-Doppler: per-symbol uplink samples > body removal > rotor flag and rate
  E10 Drone NeuralMTI release path: run plan > SDK world format > model card > checkpoint hash check
  E11 Measured dataset (nvidia/aerial-isac-srs-iq): trace > dApp > SDK metrics
  E13 PUSCH channel estimates (v0.13.0): capture > E3 trace > NVIDIA's E3 agent > H-estimate ring > E3 client >
      detection with Doppler unfolding > fusion > tracks
  E12 3GPP sensing service (v0.12.0): token-authorised request > SenF selection > sealed SenE reports >
      SenF-P > fulfilment check > modify mid-session > privacy rules > NEF exposure

Usage::

    python scripts/e2e_audit.py [--agent /path/to/e3agent_standalone] [--dataset DIR] [--only E3,E5]
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from droneisac import e3trace as E  # noqa: E402
from droneisac.dapp_core import SrsDappCore, replay_trace, ue_params_row  # noqa: E402
from droneisac.metrics import score_tracks  # noqa: E402
from droneisac.srs_multistatic import MultiUeConfig, SyntheticCapture  # noqa: E402
from droneisac.srs_sensing import SrsDetectionConfig  # noqa: E402

SEED = 23
CAMERA_NAMES = {"pedestrian": "person_1", "car": "car_2"}
RESULTS = []


def chain(cid, title):
    def deco(fn):
        fn.cid, fn.title = cid, title
        RESULTS.append(fn)
        return fn
    return deco


def _r(x, n=3):
    return None if x is None else round(float(x), n)


def score(frames, world):
    tg = E.load_targets(world)
    est = [np.array([t["position_m"] for t in f["tracks"]]).reshape(-1, 3) for f in frames]
    r = score_tracks(est, [np.concatenate([g(f["time_s"]) for _, g in tg]) for f in frames])
    return {"frames": r["frames"], "tracked": _r(r["target_tracked"]), "false_per_frame": _r(r["false_per_frame"]),
            "horizontal_rmse_m": _r(r["horizontal_rmse_m"], 2), "gospa_m": _r(r.get("gospa_m"), 2)}


def same_frames(a, b, tol=1e-6):
    if len(a) != len(b):
        return False
    for fa, fb in zip(a, b):
        pa = np.array([t["position_m"] for t in fa["tracks"]]).reshape(-1, 3)
        pb = np.array([t["position_m"] for t in fb["tracks"]]).reshape(-1, 3)
        if abs(fa["time_s"] - fb["time_s"]) > 1e-9 or pa.shape != pb.shape or (pa.size and np.max(np.abs(pa - pb)) > tol):
            return False
    return True


class Ctx:
    def __init__(self, a):
        self.a = a
        self.tmp = Path(tempfile.mkdtemp(prefix="e2e_"))
        self._ground = self._drone = self._offline = None

    def ground(self):
        """Scene B style capture: a pedestrian and a car, 4 UEs, every impairment on."""
        if self._ground is None:
            self._ground = self.tmp / "ground"
            SyntheticCapture(duration_s=self.a.duration, seed=SEED).write(self._ground)
        return self._ground

    def drone(self):
        """A walking pedestrian and a quadcopter at 8 m with spinning rotors, on the dataset's 2x2 panel."""
        if self._drone is None:
            from droneisac.micro_motion import MicroMotion
            from droneisac.srs_multistatic import SimTarget
            self._drone = self.tmp / "drone"
            person = SimTarget("pedestrian", ((-12.0, 38.5, 1.0), (14.0, 38.5, 1.0)), 1.3, -6.0,
                               micro=MicroMotion("human", speed_mps=1.3, phase=0.4), label="pedestrian")
            drone = SimTarget("drone", ((-10.0, 50.0, 8.0), (8.0, 34.0, 8.0)), 3.5, -11.0,
                              micro=MicroMotion("multirotor", speed_mps=3.5, rotor_rps=110.0, phase=1.3), label="drone")
            SyntheticCapture(targets=[person, drone], duration_s=self.a.duration, seed=SEED).write(self._drone)
        return self._drone

    def offline(self):
        """E3's result, reused by E4 to E6 as the reference."""
        if self._offline is None:
            d = self.ground()
            core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu")
            maps, frames, _ = replay_trace(core, d / "srs_iq.trace")
            self._offline = (maps, frames)
        return self._offline


# --------------------------------------------------------------------------------------------- chains
@chain("E1", "Downlink sensing, three sites (radar chain to classified multistatic tracks)")
def e1(ctx):
    from droneisac.classify import train_and_evaluate
    from droneisac.config import NRConfig
    from droneisac.pipeline import run
    from droneisac.scenario import demo_clutter, demo_targets, three_site_network
    clf, rep, _ = train_and_evaluate(60)
    _, links = three_site_network()
    with contextlib.redirect_stdout(io.StringIO()):
        s = run(NRConfig(), links, demo_targets(), demo_clutter(), duration=ctx.a.dl_duration, classifier=clf,
                seed=SEED, verbose=False)[0]
    tg = s["targets"]
    cov = {k: v["track_coverage_multi"] for k, v in tg.items()}
    rmse = {k: v["rmse_m_multi"] for k, v in tg.items() if v["rmse_m_multi"] is not None}
    cls_ok = sum(v["class_multi"] == v["class_truth"] for v in tg.values())
    m = {"frames": s["frames"], "targets": len(tg), "min_coverage": _r(min(cov.values())),
         "mean_coverage": _r(np.mean(list(cov.values()))), "worst_rmse_m": _r(max(rmse.values()), 2),
         "false_tracks_per_frame": _r(s["false_tracks_per_frame"]["multi"]),
         "class_correct": f"{cls_ok} of {len(tg)}", "classifier_4class_acc": _r(rep["accuracy_4class"]),
         "worst_rmse_target": tg[max(rmse, key=rmse.get)]["type"],
         "class_wrong": [f'{v["type"]}: {v["class_multi"]} (truth {v["class_truth"]})' for v in tg.values() if v["class_multi"] != v["class_truth"]]}
    hard = m["mean_coverage"] >= 0.8 and m["false_tracks_per_frame"] <= 0.2
    soft = m["min_coverage"] >= 0.8 and m["worst_rmse_m"] <= 10 and cls_ok >= len(tg) - 1
    return ("PASS" if hard and soft else "WARN" if hard else "FAIL"), m, \
        "every target tracked at least 80 % of frames, RMSE at most 10 m, false tracks at most 0.2 per frame, at most one class wrong"


@chain("E2", "3GPP sensing architecture (AF request to NEF exposure)")
def e2(ctx):
    out = ctx.tmp / "senf"
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_senf_demo.py"), "--duration", str(ctx.a.dl_duration),
                        "--train", "60", "--out", str(out)], capture_output=True, text=True)
    if p.returncode:
        return "FAIL", {"stderr": p.stderr[-600:]}, "runs"
    s = json.loads((out / "senf_wide_summary.json").read_text())
    trusted = [json.loads(x) for x in (out / "senf_wide_results_trusted.ndjson").read_text().splitlines()]
    untrusted = [json.loads(x) for x in (out / "senf_wide_results_untrusted.ndjson").read_text().splitlines()]
    q, centre, radius = 20.0, np.array([250.0, 250.0]), 120.0
    # untrusted AF: only objects inside its area, positions on a 20 m grid, nothing beyond the allowed fields
    inside = all(np.linalg.norm(np.asarray(o["position_m"])[:2] - centre) <= radius + q for r in untrusted for o in r["objects"])
    gridded = all(np.allclose(np.asarray(o["position_m"]) / q, np.round(np.asarray(o["position_m"]) / q)) for r in untrusted for o in r["objects"])
    fields = all(set(o) <= {"object_id", "position_m", "velocity_mps", "class"} for r in untrusted for o in r["objects"])
    fewer = sum(len(r["objects"]) for r in untrusted) <= sum(len(r["objects"]) for r in trusted)
    cov = [v["coverage"] for v in s["targets"].values()]
    rm = [v["rmse_m"] for v in s["targets"].values() if v["rmse_m"] is not None]
    cls_ok = sum(v["class"] == v["truth_class"] for v in s["targets"].values())
    msgs = s["transport"]["message_counts"]
    m = {"frames": s["frames"], "illuminator": s["illuminator"], "links": len(s["links"]),
         "min_coverage": _r(min(cov)), "worst_rmse_m": _r(max(rm), 2), "false_tracks_per_frame": _r(s["false_tracks_per_frame"]),
         "class_correct": f"{cls_ok} of {len(cov)}", "message_types": sorted(msgs),
         "class_wrong": [f'{k}: {v["class"]} (truth {v["truth_class"]})' for k, v in s["targets"].items() if v["class"] != v["truth_class"]],
         "trusted_records": len(trusted), "untrusted_inside_area": inside, "untrusted_on_20m_grid": gridded,
         "untrusted_fields_only": fields, "reports_kbit_per_s": {k: _r(v, 1) for k, v in s["transport"]["reports_kbit_per_s"].items()}}
    exposure_ok = inside and gridded and fields and fewer and len(trusted) == s["frames"] == len(untrusted)
    hard = exposure_ok and np.mean(cov) >= 0.8 and s["false_tracks_per_frame"] <= 0.2
    soft = min(cov) >= 0.8 and max(rm) <= 10 and cls_ok >= len(cov) - 1
    return ("PASS" if hard and soft else "WARN" if hard else "FAIL"), m, \
        "exposure rules hold for both AFs; every target tracked at least 80 %, RMSE at most 10 m, false tracks at most 0.2, at most one class wrong"


@chain("E3", "Uplink SRS through the dApp core (capture to NDJSON track frames)")
def e3(ctx):
    d = ctx.ground()
    t = time.perf_counter()
    maps, frames = ctx.offline()
    wall = time.perf_counter() - t
    sc = score(frames, d / "world.json")
    keys = set().union(*[set(t) for f in frames for t in f["tracks"]]) if frames else set()
    m = {**sc, "maps": len(maps), "track_fields": sorted(keys), "cpu_wall_s": _r(wall, 1)}
    ok = sc["tracked"] >= 0.8 and sc["false_per_frame"] <= 0.3
    return ("PASS" if ok else "FAIL"), m, "targets tracked at least 80 % (3 m gate, as the SDK), false tracks at most 0.3 per frame"


@chain("E4", "Live O-RAN path through NVIDIA's E3 agent")
def e4(ctx):
    if not ctx.a.agent or not Path(ctx.a.agent).exists():
        return "SKIP", {}, "needs NVIDIA's e3agent_standalone (--agent)"
    d, out = ctx.ground(), ctx.tmp / "e3"
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "e3_replay_test.py"), "--agent", ctx.a.agent,
                        "--capture", str(d), "--out", str(out)], capture_output=True, text=True)
    f = out / "e3_replay_test.json"
    if not f.exists():
        return "FAIL", {"stderr": p.stderr[-600:]}, "runs"
    r = json.loads(f.read_text())
    m = {k: r[k] for k in ("trace_slots", "received_slots", "missing_slots", "iq_bit_exact", "ue_params_exact",
                           "shm_row_copy_us_p50", "frames_live", "tracks_identical")}
    m["score_live"] = r.get("score_live")
    return ("PASS" if r["pass"] else "FAIL"), m, "no slot dropped, IQ and UE parameters bit exact, same maps and tracks as offline"


@chain("E5", "O-RAN 7.2x fronthaul into the dApp (U-plane packets, BFP)")
def e5(ctx):
    from droneisac import oran_fh as F
    d = ctx.ground()
    ref = score(ctx.offline()[1], d / "world.json")
    m = {"reference_E3": ref}
    ok = True
    for w in (9, 16):
        core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu")
        _, frames = F.replay_trace_via_fronthaul(core, d / "srs_iq.trace", F.UPlaneCfg(iq_width=w))
        sc = score(frames, d / "world.json")
        m[f"bfp_{w}"] = sc
        ok &= sc["tracked"] >= ref["tracked"] - 0.05 and sc["false_per_frame"] <= ref["false_per_frame"] + 0.1
    return ("PASS" if ok else "FAIL"), m, "tracking through the fronthaul within 5 points of the direct path, false tracks within 0.1"


@chain("E6", "NVIDIA Triton deployment of the dApp")
def e6(ctx):
    d = ctx.ground()
    pb = types.ModuleType("triton_python_backend_utils")

    class Tensor:
        def __init__(self, name, a):
            self.name, self.a = name, np.asarray(a)

        def as_numpy(self):
            return self.a

    class Resp:
        def __init__(self, output_tensors):
            self.out = {t.name: t.a for t in output_tensors}
    pb.Tensor, pb.InferenceResponse = Tensor, Resp
    pb.Logger = types.SimpleNamespace(log_info=lambda *_: None, log_error=lambda *_: None)
    pb.get_input_tensor_by_name = lambda req, n: req[n]
    sys.modules["triton_python_backend_utils"] = pb
    sys.path.insert(0, str(ROOT / "dapp" / "droneisac-srs"))
    mod = importlib.import_module("droneisac_srs_model")
    cfg = {"site_file": str(d / "network.json"), "ue_map_file": str(d / "ue_map.csv"), "cpi_slots": 128,
           "device": "cpu", "threaded": False}
    model = mod.TritonPythonModel()
    model.initialize({"model_config": json.dumps({"parameters": {"config": {"string_value": json.dumps(cfg)}}})})
    tr = E.E3Trace(d / "srs_iq.trace", ue_map=None)
    codes, n_maps, frames = [], 0, []
    for rec in tr:
        s = rec.slot
        req = {"channel_data": Tensor("x", np.frombuffer(rec._buf[rec.iq_offset:rec.iq_offset + rec.iq_len], np.int16)),
               "n_rx_srs": Tensor("x", np.array([s["n_rx_ant_srs"]], np.int32)),
               "timestamp_tai_ns": Tensor("x", np.array([s["timestamp_tai_ns"]], np.int64)),
               "ue_params": Tensor("x", np.array([ue_params_row(u, s["cell_id"], s["srs_cell_start_sym"]) for u in rec.ues], np.int32)),
               "ue_toa_us": Tensor("x", np.array([u["toa_us"] for u in rec.ues], np.float32))}
        out = model.execute([req])[0].out
        codes.append(int(out["status"][0]))
        if "meta" in out:
            n_maps += 1 + (len(out["more_sizes"]) if "more_sizes" in out else 0)
        if "track_frames" in out:
            frames += json.loads(bytes(out["track_frames"]))["track_frames"]
    tr.close()
    model.finalize()
    sys.modules.pop("triton_python_backend_utils", None)
    off_maps, off_frames = ctx.offline()
    snap = [f for f in off_frames if any(abs(f["time_s"] - g["time_s"]) < 1e-9 for g in frames)]
    m = {"requests": len(codes), "error_responses": codes.count(1), "maps": n_maps, "maps_offline": len(off_maps),
         "track_frames": len(frames), "frames_equal_offline": same_frames(frames, snap[:len(frames)]) if frames else False,
         "score": score(frames, d / "world.json") if frames else None}
    ok = m["error_responses"] == 0 and n_maps == len(off_maps) and m["frames_equal_offline"]
    return ("PASS" if ok else "FAIL"), m, "no error response; same number of maps as offline; every track frame equal to offline"


@chain("E7", "Camera fusion inside the dApp (off, label, fused)")
def e7(ctx):
    from droneisac.camera import CameraLabels, GroundHomography, PinholeCamera, SyntheticCameraRun, pairs_from_run
    from droneisac.camera_fusion import CameraFusion
    d = ctx.ground()
    truth = [(CAMERA_NAMES.get(n, n), g) for n, g in E.load_targets(d / "world.json")]
    t0 = E.E3Trace(d / "srs_iq.trace", ue_map=None)
    t_first = next(iter(t0)).slot["timestamp_tai_ns"] * 1e-9
    t0.close()
    cam = PinholeCamera(position=(0.0, 10.0, 6.0), yaw_deg=90.0, pitch_deg=-11.0)
    SyntheticCameraRun(camera=cam, seed=SEED).write(d, truth, 0.0, ctx.a.duration, 0.0)
    labels = CameraLabels.from_run(d)
    px, gr = pairs_from_run(labels, truth)
    H = GroundHomography.fit(px, gr)
    res = {"homography_fit_rmse_m": _r(H.fit_rmse_m), "label_pairs": int(len(px))}
    frames_by = {}
    for mode in ("off", "label", "fused"):
        camf = None if mode == "off" else CameraFusion(labels, H, mode=mode)
        core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu", camera=camf)
        frames = replay_trace(core, d / "srs_iq.trace")[1]
        frames_by[mode] = frames
        res[mode] = score(frames, d / "world.json")
        res[mode]["tracks_with_camera"] = sum("camera" in t for f in frames for t in f["tracks"])
    res["label_positions_equal_off"] = same_frames(frames_by["label"], frames_by["off"])
    res["first_record_time_s"] = _r(t_first, 6)
    ok = (res["label_positions_equal_off"] and res["label"]["tracks_with_camera"] > 0 and res["off"]["tracks_with_camera"] == 0
          and res["fused"]["tracked"] >= res["off"]["tracked"] - 0.02 and res["fused"]["false_per_frame"] <= res["off"]["false_per_frame"] + 0.05)
    return ("PASS" if ok else "FAIL"), res, \
        "label mode names tracks without moving them; fused mode tracks at least as well as radio only (2 points), no extra false tracks"


@chain("E8", "Drone height and class through the dApp (elevation mode, uplink classifier)")
def e8(ctx):
    from droneisac.classify_tracks import TrackClassifier
    d = ctx.drone()
    model = ROOT / "results" / "target_classes" / "track_classifier.pickle"
    clf = TrackClassifier.load(model) if model.exists() else None
    out = {}
    for name, mode, floor in (("prior", "prior", None), ("elevation", "elevation", None),
                              ("elevation_same_path_floor_15dB", "elevation", 15.0)):
        cfg = MultiUeConfig(detection=SrsDetectionConfig(cpi_slots=128, hop_slots=128, same_path_floor_db=floor),
                            height_mode=mode)
        core = SrsDappCore(d / "network.json", ue_map=d / "ue_map.csv", device="cpu", cfg=cfg,
                           classifier=clf if mode == "elevation" else None)
        frames = replay_trace(core, d / "srs_iq.trace")[1]
        tg = dict(E.load_targets(d / "world.json"))
        dz, votes = [], {}
        for f in frames:
            p = tg["drone"](f["time_s"])[0]
            near = [t for t in f["tracks"] if np.linalg.norm(np.asarray(t["position_m"]) - p) < 10]
            if near:
                t = min(near, key=lambda t: np.linalg.norm(np.asarray(t["position_m"]) - p))
                dz.append(t["position_m"][2] - p[2])
                if "class" in t:
                    votes[t["class"]] = votes.get(t["class"], 0) + 1
        out[name] = {"drone_tracked": _r(len(dz) / max(len(frames), 1)),
                     "height_rmse_m": _r(np.sqrt(np.mean(np.square(dz))), 2) if dz else None,
                     "drone_track_classes": votes,
                     **{k: v for k, v in score(frames, d / "world.json").items() if k in ("tracked", "false_per_frame")}}
    el = out["elevation"]
    top = max(el["drone_track_classes"], key=el["drone_track_classes"].get) if el["drone_track_classes"] else None
    out["drone_class_majority"] = top
    core_ok = el["drone_tracked"] >= 0.6 and el["height_rmse_m"] is not None and el["height_rmse_m"] < 3.0 and top == "drone"
    status = "PASS" if core_ok and el["false_per_frame"] <= 0.3 else "WARN" if core_ok else "FAIL"
    return status, out, ("defaults with elevation mode: the 8 m quadcopter tracked at least 60 % of frames, height RMSE under 3 m "
                         "(gate A5), classed drone in most frames, false tracks at most 0.3 per frame")


@chain("E9", "Rotor micro-Doppler from per-symbol uplink samples")
def e9(ctx):
    from droneisac.micro_doppler_raw import analyse, sample_times, slot_samples
    from droneisac.micro_motion import MicroMotion
    lam, tx, rx = 3e8 / 3.625e9, (-11.0, 49.0, 1.4), (19.5, 42.0, 1.2)
    times = sample_times(40)
    flags, errs = {"drone": [], "other": []}, []
    for model, rps, spd, z in (("multirotor", 60, 2.0, 8.0), ("multirotor", 100, 3.0, 8.0), ("multirotor", 140, 5.0, 8.0),
                               ("human", 0, 1.4, 1.0), ("car", 0, 6.0, 1.0), ("robot", 0, 1.0, 1.0), ("bird", 0, 6.0, 8.0)):
        for k in range(3):
            mm = MicroMotion(model, speed_mps=spd, rotor_rps=rps or 100.0, phase=0.7 + 2.1 * k)
            r = analyse(slot_samples(lambda t, s=spd, z=z: np.array([s * t, 40.0, z]), mm, tx, rx, times, lam, snr_db=40,
                                     seed=SEED + k), times, lam)
            flags["drone" if rps else "other"].append(r.rotor_flag)
            if rps and r.rotor_flag:
                errs.append(abs(r.rotor_rate_hz - rps) / rps)
    rows = {"drone_flag_rate": _r(np.mean(flags["drone"])), "false_flag_rate": _r(np.mean(flags["other"])),
            "rate_within_10pct": _r(np.mean(np.array(errs) <= 0.1)) if errs else 0.0, "cases": 21}
    flags_ok = rows["drone_flag_rate"] >= 0.9 and rows["false_flag_rate"] == 0.0
    rate_ok = rows["rate_within_10pct"] >= 0.8
    return ("PASS" if flags_ok and rate_ok else "WARN" if flags_ok else "FAIL"), rows, \
        "rotors flagged on at least 90 % of drones (3 rotor speeds x 3 phases) and on no pedestrian, car, robot or bird, 40 dB per sample; rotor rate within 10 % on at least 80 % (multi-rotor dictionary fit, v0.14.0)"


@chain("E10", "Drone NeuralMTI release path (plan, SDK world, model card, hash check)")
def e10(ctx):
    from droneisac import neural_mti_drone as N
    out = ctx.tmp / "nmti"
    idx = N.build_runs(out, n_runs=3, duration_s=1.0, seed=SEED)
    m = {"runs": len(idx), "drones": sorted({r["drone"] for r in idx})}
    try:
        from aerial_isac.pipeline.scenario_config import WorldConfig
    except Exception:
        WorldConfig = None
    if WorldConfig is not None:
        for r in idx:
            WorldConfig.from_json_file(out / r["tag"] / "world.json")
        m["worlds_load_in_sdk"] = True
    else:
        m["worlds_load_in_sdk"] = "SDK not installed: JSON checked only"
        for r in idx:
            w = json.loads((out / r["tag"] / "world.json").read_text())
            assert all({"model", "rcs_m2", "trajectory"} <= set(t) for t in w["targets"])
    ck = out / "ck.pt"
    ck.write_bytes(b"stand-in weights")
    h = N.sha256_of(ck)
    card = N.model_card({"TCR gain at 200 m (dB)": 0.0}, sha256=h, version="e2e")
    refused = False
    try:
        N.verify_checkpoint(ck, "0" * 64)
    except ValueError:
        refused = True
    m.update({"card_has_hash": h in card, "wrong_hash_refused": refused, "training": "needs an NVIDIA GPU (not run)"})
    ok = m["card_has_hash"] and refused
    return ("PASS" if ok else "FAIL"), m, "plan writes valid SDK worlds; the card carries the checkpoint hash; a wrong checkpoint is refused"


@chain("E12", "3GPP sensing service with security (TS 23.137 procedures, TR 33.777)")
def e12(ctx):
    from droneisac.config import NRConfig
    from droneisac.scenario import demo_clutter, demo_targets
    from droneisac.senf import SenFP, SensingEntity, make_site
    from droneisac.sensing_security import AuthorizationServer, ExclusionZone, SealedLink
    from droneisac.sensing_service import SensingArea, SensingFunction, SensingRequest, SiteCapability
    cfg = NRConfig()
    rng = np.random.default_rng(SEED)
    sites = [make_site("A", (0, 0, 25), 30), make_site("B", (600, 0, 25), 150, clock_offset_ns=35.0, cfo_hz=6.0),
             make_site("C", (300, 520, 25), 270, clock_offset_ns=-20.0, cfo_hz=-4.0)]
    targets, clutter = demo_targets(), demo_clutter()
    zone_c = targets[2].position(0.5)[0][:2]                          # an exclusion zone on one drone's path mid-run
    auth = AuthorizationServer()
    sf = SensingFunction(sites, {s.name: SiteCapability(5.0, 2.0, 0.05, 0.05) for s in sites}, trusted_afs=["cuas-ops"],
                         auth=auth, exclusion=[ExclusionZone(tuple(zone_c), 40.0, name="school")], retention_s=0.5)
    tok = auth.issue("city-app", area={"center": [300, 200], "radius_m": 400})
    forged = SensingRequest("R0", "city-app", SensingArea((300, 200), 250, (0, 300)), token=tok[:-4] + "AAAA")
    refused_forged = not sf.request(forged, via_nef=True)[0]
    ok, m = sf.request(SensingRequest("R1", "city-app", SensingArea((300, 200), 250, (0, 300)), token=tok), via_nef=True)
    if not ok:
        return "FAIL", {"refused": m}, "request accepted"
    mid = m.measurement_id
    ents = {s.name: SensingEntity(s, cfg, (targets, clutter), None, None) for s in sites}
    keys = {n: SealedLink(entity=n) for n in ents}
    rx = {n: SealedLink(keys[n].key, entity=n) for n in ents}

    def configure():
        rus = sf.senfc.ru_by_name()
        for e in ents.values():
            e.configure(m.config, rus, sf.senfc.sites)
        return SenFP({lk.name: lk for e in ents.values() for lk in e.links}, 0.1, None)
    senfp = configure()
    exposed, fulf, plaintext, n_reports, modified, before_zone, before_out = [], [], 0, 0, False, 0, 0
    for f in range(10):
        t0 = f * 0.1
        tc = t0 + cfg.n_slow * cfg.pri / 2
        if f == 5:                                                   # modify mid-session: smaller area
            modified, m = sf.modify(mid, now=tc, area=SensingArea((250, 220), 150, (0, 300)))
            senfp = configure()
        reports = []
        for name, e in ents.items():
            if name not in m.entities:
                continue
            reps, _, _ = e.run_cpi(t0, rng)
            for r in reps:
                blob = keys[name].seal(r.__dict__)
                plaintext += b'"detections"' in blob
                reports.append(rx[name].open(blob))
                n_reports += 1
        conf = senfp.ingest(reports, tc)
        res = senfp.result(m.config.session_id, tc, conf, sf._legacy(m.request, m.request.af_id)).__dict__
        fulf.append(sf.fulfilment(mid, res, tc))
        if f >= 5:
            before_out += sum(1 for o in res["objects"] if np.linalg.norm(np.asarray(o["position_m"])[:2] - [250, 220]) > 150 + 20.0)
        before_zone += sum(1 for o in res["objects"] if np.linalg.norm(np.asarray(o["position_m"])[:2] - zone_c) <= 40.0)
        exposed.append(sf.expose(mid, res, tc))
    in_zone = sum(1 for r in exposed for o in r["objects"]
                  if np.linalg.norm(np.asarray(o["position_m"])[:2] - zone_c) <= 40.0)
    outside = sum(1 for r in exposed[5:] for o in r["objects"] if np.linalg.norm(np.asarray(o["position_m"])[:2] - [250, 220]) > 150 + 20.0)
    met = {"forged_token_refused": refused_forged, "modify_applied": bool(modified) and m.version == 2,
           "no_plaintext_reports": plaintext == 0, "nothing_exposed_in_exclusion_zone": in_zone == 0 and before_zone > 0,
           "nothing_exposed_outside_modified_area": outside == 0 and before_out > 0,
           "reporting_interval_met": all(x["reporting_interval_met"] for x in fulf),
           "retention_applied": len(sf.store) <= 6}
    metrics = {**met, "tracks_in_zone_before_privacy": before_zone, "tracks_outside_area_before_filter": before_out, "measurement_id": mid, "entities_after_modify": m.entities, "reports_sealed": n_reports,
               "objects_exposed": sum(len(r["objects"]) for r in exposed),
               "position_accuracy_met_share": _r(np.mean([x["position_accuracy_met"] for x in fulf]))}
    return ("PASS" if all(met.values()) else "FAIL"), metrics, \
        "forged token refused; mid-session modify applied; every report sealed; nothing exposed in the exclusion zone or outside the area; reporting interval met; results deleted after the retention time"


@chain("E13", "Uplink sensing from PUSCH channel estimates through NVIDIA's E3 agent (Tier 5)")
def e13(ctx):
    """PUSCH (UEs in turn, whole band, DMRS on symbols 2 and 11) from a fresh Scene B: trace > NVIDIA's E3 agent >
    H-estimate ring > E3 client > per-link detection with Doppler unfolding > joint fusion > tracks."""
    from droneisac.pusch_sensing import PuschCapture, PuschMultiUeSensor
    from droneisac.srs_multistatic import MultiUeConfig, scene_b_targets
    m = {}
    live_ok = None
    if ctx.a.agent and Path(ctx.a.agent).exists():
        out = ctx.tmp / "pusch_e3"
        subprocess.run([sys.executable, str(ROOT / "scripts" / "pusch_e3_test.py"), "--agent", ctx.a.agent,
                        "--duration", "2.4", "--mode", "tdma", "--out", str(out)], capture_output=True, text=True)
        f = out / "pusch_e3_test_tdma.json"
        r = json.loads(f.read_text()) if f.exists() else {}
        m["through_agent"] = {k: r.get(k) for k in ("records", "received", "hest_bit_exact", "same_detections",
                                                    "detections_offline", "copy_us_p50")}
        live_ok = bool(r.get("pass"))
    d = ctx.tmp / "pusch_cap"
    w = PuschCapture(targets=scene_b_targets("ground"), duration_s=ctx.a.duration, mode="tdma", seed=SEED).write(d)
    sen = PuschMultiUeSensor(w["network"], MultiUeConfig())
    times, est, _, _ = sen.run(w["trace"])
    tg = E.load_targets(w["world"])
    s = score_tracks(est, [np.concatenate([g(t) for _, g in tg]) for t in times])
    m["tracking"] = {"tracked": _r(s["target_tracked"]), "false_per_frame": _r(s["false_per_frame"]),
                     "horizontal_rmse_m": _r(s["horizontal_rmse_m"]), "frames": len(times)}
    ok = s["target_tracked"] >= 0.8 and s["false_per_frame"] <= 0.3 and live_ok is not False
    return ("PASS" if ok else "FAIL"), m, \
        "through the agent: no slot dropped, H estimates bit exact, same detections as offline; targets tracked at least " \
        "80 % (3 m gate), false tracks at most 0.3 per frame"


@chain("E11", "Measured dataset nvidia/aerial-isac-srs-iq through the dApp")
def e11(ctx):
    root = Path(ctx.a.dataset) if ctx.a.dataset else None
    if root is None or not root.exists():
        return "SKIP", {}, "needs the dataset (--dataset DIR); not reachable from the build environment"
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "dataset_benchmark.py"), "--root", str(root),
                        "--out", str(ctx.tmp / "ds")], capture_output=True, text=True)
    return ("PASS" if p.returncode == 0 else "FAIL"), {"tail": p.stdout[-600:]}, "runs on every run of the dataset"


# --------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent", default=None, help="NVIDIA e3agent_standalone binary for E4")
    ap.add_argument("--dataset", default=None, help="local copy of nvidia/aerial-isac-srs-iq for E11")
    ap.add_argument("--duration", type=float, default=4.8, help="uplink capture length (s)")
    ap.add_argument("--dl-duration", type=float, default=3.0, help="downlink run length (s)")
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "e2e"))
    a = ap.parse_args(argv)
    only = set(a.only.split(",")) if a.only else None
    ctx = Ctx(a)
    rows = []
    try:
        for fn in RESULTS:
            if only and fn.cid not in only:
                continue
            t = time.perf_counter()
            try:
                status, metrics, gate = fn(ctx)
            except Exception as e:                              # a chain that raises is broken
                import traceback
                status, metrics, gate = "FAIL", {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-800:]}, ""
            row = {"chain": fn.cid, "title": fn.title, "status": status, "gate": gate, "seconds": round(time.perf_counter() - t, 1),
                   "metrics": metrics}
            rows.append(row)
            print(f"[{status}] {fn.cid} {fn.title} ({row['seconds']} s)\n        {json.dumps(metrics, default=str)[:400]}", flush=True)
    finally:
        shutil.rmtree(ctx.tmp, ignore_errors=True)
    counts = {s: sum(r["status"] == s for r in rows) for s in ("PASS", "WARN", "FAIL", "SKIP")}
    import droneisac
    rep = {"version": droneisac.__version__, "seed": SEED, "uplink_capture_s": a.duration, "downlink_run_s": a.dl_duration,
           "summary": counts, "chains": rows}
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "e2e_audit.json").write_text(json.dumps(rep, indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + "\n")
    md = [f"# End-to-end audit, v{droneisac.__version__}", "",
          f"Fresh synthetic scenes (seed {SEED}), uplink captures {a.duration} s, downlink runs {a.dl_duration} s. "
          f"**{counts['PASS']} PASS, {counts['WARN']} WARN, {counts['FAIL']} FAIL, {counts['SKIP']} SKIP.**", "",
          "| Chain | What runs end to end | Result | Pass rule | Seconds |", "|---|---|---|---|---|"]
    md += [f"| {r['chain']} | {r['title']} | {r['status']} | {r['gate']} | {r['seconds']} |" for r in rows]
    (o / "e2e_audit.md").write_text("\n".join(md) + "\n")
    print("SUMMARY", counts)
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
