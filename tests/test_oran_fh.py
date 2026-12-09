"""O-RAN 7.2x U-plane: generator, reference parser and batched parser agree bit for bit."""
import numpy as np
import pytest

from droneisac import oran_fh as F


def _grid(seed=0, n_ant=2, n_sym=14):
    rng = np.random.default_rng(seed)
    g = (rng.normal(size=(n_ant, n_sym, 3276)) + 1j * rng.normal(size=(n_ant, n_sym, 3276))) * 0.05
    g[:, :, :96] *= 25
    return g


@pytest.mark.parametrize("w", [9, 12, 14, 16])
def test_bitpack_roundtrip(w):
    m = np.random.default_rng(w).integers(-(1 << (w - 1)), 1 << (w - 1), size=(5, 3, 24))
    assert np.array_equal(F._unpack_bits(F._pack_bits(m, w), 24, w), m)


@pytest.mark.parametrize("w", [9, 14, 16])
def test_batch_parser_equals_reference_and_bfp(w, tmp_path):
    cfg = F.UPlaneCfg(iq_width=w, comp_meth=F.COMP_BFP if w < 16 else F.COMP_NONE)
    iq16 = F.grid_to_int16(_grid(w), 1.0)
    pkts = F.make_packets(iq16, 7, 3, 1, cfg, eaxc_ids=[0x10, 0x11], symbols=range(8, 12))
    F.write_pcap(tmp_path / "u.pcap", pkts)
    pkts = F.read_pcap(tmp_path / "u.pcap")
    ref = [s for p in pkts for s in F.parse_packet_reference(p)]
    dec = F.parse_packets(pkts)
    got = sorted(((i, r, j) for r in dec for j, i in enumerate(r["index"])), key=lambda t: t[0])
    assert len(ref) == len(got)
    for s, (_, r, j) in zip(ref, got):
        assert (s.eaxc, s.frame, s.subframe, s.slot, s.symbol, s.start_prb) == (
            int(r["eaxc"][j]), int(r["frame"][j]), int(r["subframe"][j]), int(r["slot"][j]),
            int(r["symbol"][j]), int(r["start_prb"][j]))
        assert np.array_equal(s.iq, r["iq"][j]) and np.array_equal(s.exponents, r["exponents"][j])
    grid, filled = F.assemble_grid(dec, 2, eaxc_ids=[0x10, 0x11])
    assert filled[:, 8:12].all() and not filled[:, :8].any()
    e, m = F.bfp_compress(iq16[:, 8:12].reshape(2, 4, 273, 24).astype(np.int32), min(w, 16))
    assert np.array_equal(grid[:, 8:12], F.bfp_decompress(e, m).reshape(2, 4, 3276, 2))


def test_srs_extraction_quality():
    g = _grid(3)
    pkts = F.make_packets(F.grid_to_int16(g, 4.0), 0, 0, 0, F.UPlaneCfg(iq_width=9), symbols=range(8, 12))
    grid, _ = F.assemble_grid(F.parse_packets(pkts), 2)
    srs = F.extract_srs(grid, 8, 4, full_scale=4.0)
    ref = g[:, 8:12]
    # weak PRBs keep at least 30 dB SNR against BFP-9 quantization; PRBs next to strong clutter lose more
    weak = slice(240, 3276)
    snr = 10 * np.log10(np.sum(np.abs(ref[..., weak]) ** 2) / np.sum(np.abs(srs[..., weak] - ref[..., weak]) ** 2))
    assert srs.shape == (2, 4, 3276) and snr > 30


def test_doca_placeholder_states_requirements():
    with pytest.raises(NotImplementedError, match="DOCA"):
        F.DocaGpuNetIoSource()


def test_trace_through_fronthaul_still_tracks(tmp_path):
    from droneisac import e3trace as E
    from droneisac.dapp_core import SrsDappCore
    from droneisac.metrics import score_tracks
    from droneisac.srs_multistatic import SyntheticCapture
    SyntheticCapture(duration_s=2.4, cfo_hz=(0, 0, 0, 0), phase_drift_hz=0, ta_jitter_ns=0, rx_chain_drift_hz=0).write(tmp_path)
    core = SrsDappCore(tmp_path / "network.json", ue_map=tmp_path / "ue_map.csv", device="cpu")
    maps, frames = F.replay_trace_via_fronthaul(core, tmp_path / "srs_iq.trace", F.UPlaneCfg(iq_width=9))
    tg = E.load_targets(tmp_path / "world.json")
    est = [np.array([t["position_m"] for t in f["tracks"]]).reshape(-1, 3) for f in frames]
    r = score_tracks(est, [np.concatenate([g(f["time_s"]) for _, g in tg]) for f in frames])
    assert len(frames) >= 6 and r["target_tracked"] >= 0.8 and r["false_per_frame"] <= 0.3
