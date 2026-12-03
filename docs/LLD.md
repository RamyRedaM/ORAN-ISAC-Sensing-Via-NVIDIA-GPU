# Low-Level Design (LLD)

Companion to [HLD.md](HLD.md). Link identifiers **L1 to L11** are used in
[REQUIREMENTS.md](REQUIREMENTS.md) for per-link hardware and standards requirements.

---

## 1. Site hardware and links

<p align="center"><img src="diagrams/lld-site-hardware.png" alt="Site hardware and links L1 to L9" width="100%"/></p>

<sub>Figure: Site hardware and links L1 to L9. Editable source: [lld-site-hardware.mmd](diagrams/lld-site-hardware.mmd)</sub>

| Link | From to | Carries | Typical rate |
|---|---|---|---|
| L1 | Access RU to fronthaul switch | DL/UL IQ (U-plane), C-plane incl. sensing beam IDs, S-plane, M-plane | 10 to 100 Gbit/s |
| L2 | Sensing RU to fronthaul switch | UL IQ of the sensing REs, C-plane from DU, M-plane (Tx disabled) | about 2.6 Gbit/s sensing REs only at 12-bit BFP |
| L3 | Fronthaul switch to DU | Aggregated 7.2x traffic | 25 to 100 Gbit/s |
| L4 | Switch mirror to edge GPU NIC | Copy of L2 (C-plane + U-plane) | as L2 |
| L5 | Grandmaster to switch, RUs | PTP G.8275.1 + SyncE | under 10 Mbit/s |
| L6 | DU to CU / 5G Core | F1, NG | as today |
| L7 | SenF-C to gNB | Sensing operation configuration (TS 23.137 procedures) | kbit/s, event driven |
| L8 | SenF-C to edge GPU | Beam sweep plan, micro-Doppler dwell requests | about 20 kbit/s |
| L9 | Edge GPU to SenF-P | Sensing data reports, dwell features | about 0.2 Mbit/s per link |
| L10 | SenF to NEF, NEF to AF, SenF to trusted AF | SEN1, N33, SEN3 | about 0.15 Mbit/s per session |
| L11 | Between sites | Nothing beyond common GNSS/PTP time (bistatic needs time, not data) | 0 |

## 2. Sensing waveform

| Parameter | Value (n78 baseline) | Notes |
|---|---|---|
| Carrier / bandwidth | 3.5 GHz, 100 MHz (273 PRB) | other bands in [ROADMAP.md](ROADMAP.md) |
| SCS | 30 kHz | slot 0.5 ms |
| Sensing REs | comb-2 (1638 REs per symbol) | PRS / CSI-RS style known symbols |
| Occasions | 1 symbol per slot, 128 per CPI | CPI 64 ms, Doppler bin 15.6 Hz |
| Range resolution | 1.5 m monostatic | unambiguous 2.5 km (comb-2) |
| Velocity | 0.67 m/s resolution, 42.8 m/s max radial | |
| Micro-Doppler dwell | 2048 consecutive symbols on one cell | 28 kHz rate, 73 ms |

## 3. GPU processing pipeline (per link, per CPI)

<p align="center"><img src="diagrams/lld-gpu-pipeline.png" alt="GPU processing pipeline" width="100%"/></p>

<sub>Figure: GPU processing pipeline. Editable source: [lld-gpu-pipeline.mmd](diagrams/lld-gpu-pipeline.mmd)</sub>

| Step | Array shape | Main GPU primitive | Code |
|---|---|---|---|
| Ingest | 32 x 128 x 1638 | elementwise (BFP decode, LS) | `fronthaul.fronthaul_tap` |
| Sync | 32 x 128 | 1 x IFFT + phase fit | `processing.sync_correct` |
| Range IFFT | 32 x 128 x 2048 -> 1640 | cuFFT batched C2C | `processing.periodogram` |
| Doppler FFT | 32 x 128 x 1640 | cuFFT batched C2C | `processing.periodogram` |
| Beam FFT | 8 x 4 x 128 x 1640 | cuFFT 2D | `processing.periodogram` |
| CFAR | 128 x 1640 | `cupyx.scipy.ndimage.uniform_filter1d` | `processing.spatial_detect` |
| DoA | per detection | small FFT on host | `processing.angle_from_snapshot` |

Real-time budget: one CPI every 64 ms per link. CPU reference: about 0.5 s per link per CPI. The GPU target is
under 20 ms per link, so one edge GPU serves 3 links with margin. Optimisation backlog: batch all links in
one cuFFT plan, CUDA Graphs for the fixed pipeline, fused MTI + window kernel, CUDA streams per link,
zero-copy ingest through DOCA GPUNetIO.

## 4. Sensing session sequence

<p align="center"><img src="diagrams/lld-session-sequence.png" alt="Sensing session sequence" width="100%"/></p>

<sub>Figure: Sensing session sequence. Editable source: [lld-session-sequence.mmd](diagrams/lld-session-sequence.mmd)</sub>

## 5. Message schemas (wire format of the prototype)

```jsonc
// SensingServiceRequest (AF -> NEF -> SenF-C)
{"request_id": "R1", "af_id": "cuas-ops", "area_center": [300, 200], "area_radius_m": 250,
 "altitude_band_m": [0, 300], "target_types": ["uav"], "accuracy_m": 10, "refresh_s": 0.1, "duration_s": 10}

// SensingOperationConfig (SenF-C -> SenE)
{"session_id": "S1", "entities": ["A", "B", "C"],
 "links": [["C", "A-sense"], ["C", "B-sense"], ["C", "C-sense"]],
 "rs": {"pattern": "comb", "comb": 2, "n_prb": 273, "scs_khz": 30, "occasions_per_cpi": 128, "periodicity_ms": 0.5},
 "beam_mode": "wide", "report_level": "detections"}

// SensingDataReport (SenE -> SenF-P), one per link per CPI
{"session_id": "S1", "entity": "A", "link": "C->A-sense", "t": 4.0,
 "detections": [{"kind": "point", "path": 812.4, "doppler_hz": -41.2, "path_rate": 3.53,
                 "u": [-0.61, 0.79, 0.08], "snr_db": 31.2, "amp2_re": 1.2e-19, "n_lines": 3}],
 "sync": {"timing_ns": 20.1, "cfo_hz": 4.0}, "beam": null}

// SensingResult (SenF-P -> NEF / trusted AF)
{"session_id": "S1", "t": 4.03, "objects": [{"object_id": 7, "position_m": [281.2, 299.4, 60.3],
  "velocity_mps": [0.1, -0.2, 0.0], "class": "multirotor", "class_confidence": 0.82,
  "position_sigma_m": 2.1, "links": ["C->A-sense", "C->C-sense"]}],
 "fulfilment": {"accuracy_met": true, "objects": 8}}
```

## 6. Timing and synchronisation budget

| Item | Requirement | Reason |
|---|---|---|
| Monostatic (same site) | shared clock, no extra requirement | Tx and Rx RU on the same grandmaster |
| Bistatic relative time error before correction | under 50 ns (target), up to about 100 ns tolerated | 1 ns = 0.3 m of path; corrected on the direct path to about 0.1 ns in simulation |
| Bistatic CFO before correction | under 10 Hz | corrected on the direct path to under 0.01 Hz in simulation |
| Direct path | line of sight between illuminator and sensing RU | needed for the correction; without it, use a reference reflector or tighter PTP class |

## 7. Failure and degradation handling

| Condition | Detection | Behaviour |
|---|---|---|
| Bistatic link lost or no direct path | sync peak not found | SenF-P continues with remaining links; monostatic keeps coverage |
| Sensing RU saturation / AGC clipping | fronthaul peak-to-RMS check | raise back-off, report degraded quality in `fulfilment` |
| GPU overrun (CPI not done in 64 ms) | stage timers | drop to wide beam, skip dwells, keep detection |
| Accuracy not met | `position_sigma_m` above request | flag in `fulfilment`; SenF-C may add links or dwell |
