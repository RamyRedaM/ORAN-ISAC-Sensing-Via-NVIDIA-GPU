"""Tier 5 (v0.13.0): PUSCH channel-estimate sensing, E3 portability, Holoscan stages, GPU run kit."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from droneisac import e3_client as EC
from droneisac import pusch_sensing as PS
from droneisac.srs_sensing import C

ROOT = Path(__file__).resolve().parents[1]


def test_pusch_structs_match_nvidia_static_asserts():
    assert PS.PUSCH_SLOT_FMT.size == 34 and PS.PUSCH_UE_FMT.size == 73
    assert PS.dmrs_mask((2, 11)) == 0x0804 and PS.dmrs_symbols(0x0804) == (2, 11)


def test_pusch_trace_round_trip_per_ue_slices(tmp_path):
    rng = np.random.default_rng(1)
    hs = [(rng.normal(size=(2, 816, 4)) + 1j * rng.normal(size=(2, 816, 4))).astype(np.complex64) for _ in range(2)]
    n = PS.write_pusch_trace(tmp_path / "t.trace", lambda s: [(dict(rnti=0x4601 + u, rb_start=68 * u, rb_size=68), hs[u])
                                                              for u in range(2)] if s != 1 else [], 3, 4)
    tr = PS.PuschTrace(tmp_path / "t.trace", ue_map=None)
    assert n == 2 and len(tr) == 2                       # slot 1 schedules nobody: no record
    rec = tr.record(1)
    assert [u["h_offset"] for u in rec.ues] == [0, hs[0].size] and [u["h_size"] for u in rec.ues] == [h.size for h in hs]
    for u, h in zip(rec.ues, hs):
        assert np.array_equal(PS.ue_hest(rec.hest, u, 4), h)
    Hd, t, meta = tr.read_hest(0x4602)
    assert Hd.shape == (2, 4, 2, 408) and meta["rb_start"] == 68 and meta["dmrs_symbols"] == (2, 11)
    assert np.array_equal(Hd[0, :, 0, :], hs[1][0, ::2, :].T)          # DMRS subcarriers only


def test_row_cap_of_the_agent_is_enforced(tmp_path):
    big = np.zeros((4, 3276, 4), np.complex64)        # 52416 samples per UE; the row holds 209664: five do not fit
    with pytest.raises(ValueError):
        PS.write_pusch_trace(tmp_path / "x.trace", lambda s: [(dict(rnti=k), big) for k in range(5)], 1, 4)


@pytest.mark.parametrize("true_rate", [31.0, -27.5, 4.0, -15.0])
def test_unfold_picks_the_right_alias(true_rate):
    lam = C / 3.625e9
    dt = 9 * PS.SYMBOL_S
    fd = -true_rate / lam
    folded = -(((fd + 200) % 400) - 200) * lam
    x = np.exp(1j * np.arange(4))
    got = PS.unfold_rate(folded, x, x * np.exp(2j * np.pi * fd * dt), dt, lam, 400.0, 4)
    assert got == pytest.approx(true_rate, abs=1e-6)


def test_pusch_link_detects_the_fast_car_with_its_true_rate(tmp_path):
    """A car receding at 15 m/s from UE and gNB: bistatic rate about 22 m/s, far outside the +-4 m/s that one UE's
    100 Hz PUSCH sequence resolves (TDMA, four UEs). The DMRS pair recovers it; without it the rate folds."""
    from droneisac.srs_multistatic import SCENE_B_GNB, SCENE_B_UES, SimTarget
    from droneisac.srs_sensing import SrsDetectionConfig
    car = SimTarget("car", ((4.0, 30.0, 0.8), (4.0, -30.0, 0.8)), 15.0, 6.0)
    w = PS.PuschCapture(targets=[car], duration_s=0.4, mode="tdma", seed=3).write(tmp_path)
    Hd, t_ns, meta = PS.PuschTrace(w["trace"]).read_hest(0x4601)
    t = (t_ns - t_ns[0]) * 1e-9
    ue, gnb = np.asarray(SCENE_B_UES[0]), np.asarray(SCENE_B_GNB)
    got = {}
    for unfold in (True, False):
        cfg = PS.PuschDetectionConfig(detection=SrsDetectionConfig(cpi_slots=32, hop_slots=32), unfold=unfold)
        dets, times, _ = PS.detect_pusch(Hd, t, dmrs_dt_s=9 * PS.SYMBOL_S, tone_spacing_hz=meta["tone_spacing_hz"],
                                         slot_rate_hz=100.0, wavelength_m=C / 3.625e9, cfg=cfg)
        p = car.position(times[0])
        r1, r2 = np.linalg.norm(p - ue), np.linalg.norm(p - gnb)
        ex, rate = r1 + r2 - np.linalg.norm(ue - gnb), np.array([0, -15.0, 0]) @ ((p - ue) / r1 + (p - gnb) / r2)
        best = min(dets, key=lambda d: abs(d.excess_path_m - ex))
        assert abs(best.excess_path_m - ex) < 3.0
        got[unfold] = (best.rate_mps, rate)
    assert rate > 15.0
    assert abs(got[True][0] - got[True][1]) < 1.0          # unfolded: the true rate
    assert abs(got[False][0] - got[False][1]) > 10.0        # folded into +-4 m/s


def test_client_reads_the_v1_header_that_oai_writes():
    name = f"/droneisac_t5_{os.getpid()}"
    row = 4 * 14 * 3276 * 2
    data = (np.arange(2 * 16 * row) % 30000).astype(np.int16)
    with open("/dev/shm" + name, "wb") as f:
        f.write(EC.SHM_HEADER_V1.pack(1, row * 2 * 16, 80000, 8192, row, 16, 1, 1, 1024, *([0] * 7)) + data.tobytes())
    try:
        v = EC.SharedMemoryView(name, wait_s=1.0)
        assert v.header_size == 64 and v.version == 1
        assert np.array_equal(v.fh_iq_row(0, 3), data[3 * row:4 * row])
        v.close()
    finally:
        os.unlink("/dev/shm" + name)


def test_srs_row_from_fh_slices_the_srs_symbols():
    g = np.arange(4 * 14 * 3276 * 2, dtype=np.int64).astype(np.int16).reshape(4, 14, 3276, 2)
    r = EC.srs_row_from_fh(g.reshape(-1), 8, 4, 2)
    assert np.array_equal(r.reshape(2, 4, 3276, 2), g[:2, 8:12])


def test_pusch_streams_do_not_change_the_srs_subscription():
    assert "h_estimates" not in EC.SRS_STREAMS and "h_estimates" in EC.PUSCH_STREAMS
    assert EC.telemetry_ids(["h_estimates", "h_offset", "h_size"]) == [3, 37, 38]


def test_holoscan_stages_equal_the_dapp_replay(tmp_path):
    from droneisac.dapp_core import SrsDappCore, replay_trace
    from droneisac.holoscan_fusion import run_local
    from droneisac.srs_multistatic import SyntheticCapture, scene_b_targets
    SyntheticCapture(targets=scene_b_targets("ground"), duration_s=1.3).write(tmp_path)
    ref = replay_trace(SrsDappCore(tmp_path / "network.json", ue_map=tmp_path / "ue_map.csv", device="cpu"),
                       tmp_path / "srs_iq.trace")[1]
    got, _ = run_local(tmp_path / "srs_iq.trace", tmp_path / "network.json", tmp_path / "ue_map.csv")
    assert got == ref and len(ref) > 0


def test_gpu_kit_reports_missing_prerequisites_as_not_run(tmp_path):
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "tier5_gpu_kit.py"), "--steps", "dataset", "--out", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT)
    rep = json.loads(next(tmp_path.glob("gpu_kit_*.json")).read_text())
    assert p.returncode == 0 and rep["results"][0]["status"] == "NOT RUN" and "reason" in rep["results"][0]
