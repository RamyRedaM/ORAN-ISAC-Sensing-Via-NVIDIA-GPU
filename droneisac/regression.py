"""Regression helpers: replay recorded per-link reports through fusion and tracking (golden check G3).

The full three-site run draws its noise in an order that depends on how many classification dwells
run, so a change that only removes false tracks also moves other targets a little. Replaying the
recorded detections of a frozen run through ``SenFP.ingest`` takes the radio simulation out: any
difference is a change in fusion or tracking, not a different noise draw.
"""
from __future__ import annotations

import gzip
import pickle
from pathlib import Path

import numpy as np


def save_reports(path, frames: list, links: dict, frame_times: list):
    """``frames``: per sensing entity and frame, ``{"t0", "site", "reports": [...]}``, 3 entries per frame."""
    with gzip.open(path, "wb") as f:
        pickle.dump({"frames": frames, "links": links, "times": list(frame_times)}, f, protocol=4)


def load_reports(path):
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def replay_three_site(path, rate_update: str = "fused", per_frame: int = 3, report_transform=None) -> dict:
    """Replay a recorded three-site run; returns per-target coverage, RMSE and false tracks per frame,
    scored as ``scripts/run_senf_demo.py`` scores them (nearest confirmed track within 30 m).
    ``report_transform``: optional function applied to each detection before fusion (Tier 4: Level C
    quantisation); None replays the recording unchanged."""
    from .scenario import demo_targets
    from .senf import SenFP
    rec = load_reports(path)
    tg = demo_targets()
    sen = SenFP(rec["links"], 0.1, None, rate_update=rate_update)
    errs = {t.tid: [] for t in tg}
    false = 0
    n = len(rec["times"])
    for i, tc in enumerate(rec["times"]):
        reps = [r for f in rec["frames"][per_frame * i:per_frame * i + per_frame] for r in f["reports"]]
        if report_transform is not None:
            reps = [dict(r, detections=[report_transform(d) for d in r["detections"]]) for r in reps]
        conf = sen.ingest(reps, tc)
        used = set()
        for t in tg:
            pt = t.position(tc)[0]
            best = min(conf, key=lambda tr: np.linalg.norm(tr.pos - pt), default=None)
            if best is not None and np.linalg.norm(best.pos - pt) < 30:
                errs[t.tid].append(float(np.linalg.norm(best.pos - pt)))
                used.add(best.tid)
        false += sum(1 for tr in conf if tr.tid not in used)
    return {"targets": {t.spec.name: {"coverage": round(len(errs[t.tid]) / n, 4),
                                      "rmse_m": round(float(np.sqrt(np.mean(np.square(errs[t.tid])))), 4) if errs[t.tid] else None}
                        for t in tg},
            "false_tracks_per_frame": round(false / n, 4)}


# --------------------------------------------------------------------------- frozen interfaces (G10)
def contract_snapshot(root: str | Path | None = None) -> dict:
    """Field names and formats of the interfaces Tier 3 must not break: the E3 trace records, the SDK
    observations entries, the Triton ``isac_srs`` contract, the NDJSON sensing result and the
    measurement dictionary the tracker reads. New fields may be added; none may be renamed or removed."""
    import json
    import re
    from . import e3trace as E
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    model = (root / "dapp" / "droneisac-srs" / "droneisac_srs_model.py").read_text()
    nd = [json.loads(line) for line in (root / "results" / "senf_wide_results_trusted.ndjson").read_text().splitlines() if line.strip()]
    obj = next(o for r in nd for o in r["objects"])
    from .localize import fuse
    return {
        "e3trace": {"FILE_HDR": E.FILE_HDR.format, "REC_HDR": E.REC_HDR.format, "BLOB_HDR": E.BLOB_HDR.format,
                    "SLOT_FMT": E.SLOT_FMT.format, "SLOT_FIELDS": list(E.SLOT_FIELDS),
                    "UE_FMT": E.UE_FMT.format, "UE_FIELDS": list(E.UE_FIELDS), "VERSION": E.VERSION_1_2},
        "observation_keys": _observation_keys(root),
        "triton_inputs": sorted(re.findall(r'"(\w+)"', re.search(r"^INPUTS = \((.*?)\)", model, re.M).group(1))),
        "triton_outputs": sorted(set(re.findall(r'Tensor\("(\w+)"', model))),
        "ndjson_result_keys": sorted(nd[0]),
        "ndjson_object_keys": sorted(obj),
        "fused_measurement_keys": sorted(_fused_keys(fuse)),
    }


def _observation_keys(root: Path) -> list:
    """Keys of one observation as ``srs_multistatic.export_observations`` writes it (read from its source)."""
    import inspect
    import re
    from . import srs_multistatic as S
    src = inspect.getsource(S.export_observations)
    block = re.search(r"obs = \[\{(.*?)\}\s*for d in", src, re.S).group(1)
    return sorted(set(re.findall(r'"(\w+)":', block)))


def _fused_keys(fuse) -> set:
    from .config import Node, Link
    tx = Node("tx", np.array([0.0, 0, 25]), 0)
    rx = Node("rx", np.array([0.0, 0, 22.5]), 0, rx_only=True, site="tx")
    lk = Link(tx, rx)
    det = {"link": "l", "mono": True, "kind": "point", "path": 400.0, "doppler_hz": 50.0, "path_rate": -4.0,
           "u": np.array([1.0, 0, 0]), "snr_db": 30.0, "support": ["point"]}
    out = fuse([{"link": "l", "detections": [det]}], {"l": lk}, multistatic=False)
    return set(out[0]) if out else set()


def contract_diff(base: dict, now: dict) -> list:
    """Problems only: a removed or renamed field, or a changed binary format. Added fields pass."""
    bad = []
    for k, v in base.items():
        if k not in now:
            bad.append(f"{k}: missing")
        elif isinstance(v, dict):
            for kk, vv in v.items():
                if now[k].get(kk) != vv:
                    bad.append(f"{k}.{kk}: {vv!r} -> {now[k].get(kk)!r}")
        elif isinstance(v, list):
            missing = sorted(set(v) - set(now[k]))
            if missing:
                bad.append(f"{k}: removed {missing}")
    return bad
