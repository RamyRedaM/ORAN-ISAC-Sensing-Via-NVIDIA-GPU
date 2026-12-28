# Roadmap

**Status, 28 December 2026 (v0.16.1):** Tiers up to 4 done in simulation; Tier 5 closed on CPU (1 of 7 done, 2 partly);
Tier 6 6 of 8 done, 1 partly, the classifier upgrade (6.2) open; Tiers 7 and 8 started (7.2 done, 7.1 and 8.1 partly);
Tiers 9 and 10 remaining. 14 of 42 items done, 5 partly, 23 remaining. Status per item and per programme phase: [README](../README.md#roadmap-and-sponsorship-opportunities).

## 1. Programme phases

<p align="center"><img src="diagrams/roadmap-phases.png" alt="Programme phases" width="100%"/></p>

<sub>Figure: Programme phases. Editable source: [roadmap-phases.mmd](diagrams/roadmap-phases.mmd)</sub>

| Phase | Months | Deliverable | Exit gate |
|---|---|---|---|
| P1 Real data and GPU | M0 to M2 | Ingest of real SRS / IQ captures (E3 trace reader and SRS chain done in v0.3.0; run on the OTA dataset next), CuPy pipeline profiled on DGX Spark, live dashboard | under 20 ms per link per CPI on GPU; tracks match dataset ground truth |
| P2 Live multistatic testbed | M2 to M6 | 2 to 3 sites on an O-RAN testbed, IQ tap, UE-SRS illuminators then gNB-to-gNB sensing slots | live track of a flying drone from 2 or more links |
| P3 Monostatic sensing RU | M6 to M12 | Receive-only sensing RU, isolation design, cancellation | plastic quad detected at 1 km or more |
| P4 Flight campaign and classifier | M4 to M12 | Labelled dataset (6+ drone types incl. plastic and foam), CNN micro-Doppler classifier | 90 % drone vs non-drone on real data |
| B1 n41 / n77 | M6 to M9 | Band parameters, RU support, field check | same KPIs as n78 |
| B2 FR3 cmWave | M9 to M15 | 7-8 GHz and 15 GHz models, larger arrays, wider bandwidth | sub-metre range resolution in trials |
| B3 FR2 mmWave | M12 to M18 | n257 / n258 short-range layer, more occasions per slot | 0.4 m resolution, hover detection in urban canyons |
| P5 Operator pilot | M12 to M18 | 3+ sites, exposure to a C-UAS / public-safety application | false-track rate agreed with the customer |

### Phase P1b: standards and ecosystem alignment (added December 2026)

Runs alongside P1 and P2. Each item comes from a review of related open-source work and recent publications, and
each has a measurable exit gate so results stay comparable with other groups.

| ID | Work item | Why | Exit gate |
|---|---|---|---|
| A1 | 3GPP Release 19 ISAC channel model (TR 38.901 target channel + background channel, UAV RCS, UMa-AV) as a channel option | Results comparable with 3GPP calibration and with published simulators | Single-link statistics match the TR 38.901 ISAC calibration within tolerance |
| A2 | Benchmark against open baselines: NIST 5GNRad (gNB monostatic UAV sensing) and OpenISAC (real-time OFDM-ISAC on SDR) | Independent reference for missed detection and position error | Same scenario, same KPIs, differences explained |
| A3 | Run the uplink SRS chain on the `nvidia/aerial-isac-srs-iq` OTA runs and compare with the SDK, including NeuralMTI from ISAC SDK 1.1 | First measured-data result; classical vs learned clutter suppression | KPIs reported with the SDK definitions (3 m gate). **v0.6.0:** multi-UE chain, SDK head-to-head on synthetic Scene B and the dataset runner are done; the measured run itself is pending (needs Hugging Face access) |
| A4 | Package Stage 1 + Stage 2 as an O-RAN dApp on the E3 interface (NVIDIA dApp framework or the OAI dApp framework) | Native Open RAN deployment path, next to the fronthaul tap | Detections delivered through E3 from a replayed trace |
| A5 | Several SRS illuminators (multi-UE) and a 2 x 4 planar gNB array in uplink mode | One bistatic pair cannot observe elevation | Height error under 3 m on synthetic and measured traces. **v0.10.0:** met on synthetic data with the 0.145 m 2x2 and 2x4 arrays (0.23 to 1.50 m), not everywhere with a half-wavelength 2x4 (3.23 m worst); measured traces pending |
| A6 | Multi-target tracker upgrade: JPDA and GM-PHD through the open-source Stone Soup framework, GOSPA scoring | Closes audit warning C24 (drones 17 m apart) | **Done in v0.5.0:** 0.00 false tracks per frame in C24 (was 1.4) |
| A7 | Ray-traced digital twin of a site (Sionna RT, NVIDIA Aerial Omniverse Digital Twin) instead of synthetic clutter | Realistic multipath and clutter Doppler | Clutter statistics match a measured site |
| A8 | Classifier validation on public micro-Doppler data (DIAT-µSAT, MMAUD) before flight data | Tests the feature set on real radar returns | Drone vs non-drone above 90 % on held-out real data |

**Done in v0.4.0:** Doppler ambiguity resolution from the intra-CPI range walk (audit C13, C29) and processing of
the full comb-2 unambiguous range, 2.5 km monostatic (audit C23).

### Tiers 8 to 10: planned after Tier 7 (December 2026 review)

A second review of 3GPP Rel-20 and the 6G study, ITU IMT-2030, ETSI ISG ISAC Release 2, O-RAN nGRG, NVIDIA Aerial
Sense and 2026 research gave 14 more items, about 53 person-weeks. Tier 8 comes first because each item changes
the reported results. The same release rule applies: audit, regression G1 to G11 and the end-to-end audit show no
earlier result changed.

| ID | Work item | Effort (weeks) | Test gate |
|---|---|---|---|
| 8.1 | Range migration compensation (keystone or range-walk correction) inside the CPI, SRS and PUSCH | 4 | 15 m/s car of the Tier 5 study tracked at 0.9 or better with every illuminator; G4 within 0.005 |
| 8.2 | Beyond-cyclic-prefix model and multi-target compensation (echoes later than the CP) | 5 | SINR loss within 1 dB of closed form; noise-floor rise below 1 dB with 3 targets after compensation |
| 8.3 | Trajectory-level false-track filter on multi-frame motion features | 4 | False tracks per frame halved against v0.13.0 at the same detection rate; no drone track lost in E1 to E13 |
| 8.4 | Self-interference model for monostatic sites (finite isolation, residual leakage) | 4 | Hover and static results at 3 isolation levels; moving targets unchanged within 0.02 |
| 8.5 | Optional chirp (LFM) sensing symbols beside OFDM for long range | 5 | Maps match theory; range compared with OFDM at equal energy |
| 9.1 | Rel-20 gNB-to-sensing-function signalling for Levels C and D (after Stage 3 freeze, March 2027) | 3 | Encode and decode against the frozen ASN.1; reports bit exact with Tier 4 output |
| 9.2 | 6G sensing modes TRP-to-UE and UE-to-TRP; AGV and human classes | 6 | Each mode a new end-to-end chain; detection and position error per class |
| 9.3 | ITU IMT-2030 ISAC scorecard beside the TR 38.765 one | 3 | Every requirement scored and linked to a result file |
| 9.4 | ETSI ISAC Release 2 compliance matrix (GR 005 to 009) | 1 | One row per new clause with a code or doc link |
| 10.1 | Spoofing and replay resistance (fake echoes, replayed slots, metasurface false targets) | 4 | 90 % or more of injected false targets flagged; below 2 % false flags on real drones |
| 10.2 | UE downlink IQ sensing layer | 6 | Downlink chain agrees with the SRS chain within 0.5 m on shared scenes |
| 10.3 | E3 messages aligned to the O-RAN nGRG dApp report; benchmark against cuSense | 3 | Fields mapped; latency and detection compared on the same scenes |
| 10.4 | External validation table against published field results | 2 | Each field result matched to a scenario of ours, the gap explained |
| 10.5 | Camera-cued beam steering (early fusion) | 3 | Time to first radio detection cut; no rise in false tracks |

Tier 7 item 7.1 (SAPIENT track output) moves to the front of Tier 7: shared counter-drone data standards are being
agreed between allied governments and SAPIENT is already a national standard.

**Done in v0.16.1:** identity check of the tracks against Remote ID and 3GPP identities (7.2, **gate met** on synthetic feeds:
96.5 % and 97.0 % of tracks right in two sets of 300 unseen scenes against 95 %, a shifted position flagged in 99.7 %;
15 of 16 tracks right on the radar chain; audit C71, C72). Open: a real Remote ID receiver and a network feed.

**Done in v0.16.0:** track output in SAPIENT, BSI Flex 335 v2.0 (7.1, **partly met**). Gate: "messages pass the SAPIENT test
harness; every track field mapped or listed as not sent". The second half is met (19 of 25 fields sent, 6 listed, audit C69).
For the first, 285 of 285 track reports passed Dstl's Apex middleware with all nine checks on (audit C70 WARN); the harness
itself is a Windows program and still has to be run: `scripts/sapient_test.py --connect <host>:<port>`.

**Done in v0.15.0:** range migration search (8.1, **partly met**: on held-out seeds the 15 m/s car is tracked at 1.00,
0.98 and 0.93 with SRS at 400/s, SRS at 100/s and whole-band PUSCH, 0.74 with quarter-band PUSCH against the 0.9 gate;
1.00 with all four on a straight road; audit C66, C67 WARN); 3-D velocity from several sites' radial speeds (the item
left open by 6.4: 23.3 to 0.76 m/s at the 90th percentile, held-out seed 2, audit C68). Both are options, off by
default, so G4 is unchanged. Open in 8.1: quarter-band PUSCH, false tracks at 100 slots/s, the dApp's batched path.

**Done in v0.14.1 (Tier 6, second release):** fusion across sites (6.4: hybrid fusion with 3 neighbour sites takes the
TR 38.765 missed detection from 15.0 % to 2.0 %, the 5 % objective met; held-out seed 2 16.0 % to 2.3 % with single-CPI type-1 false alarms 30 % to
40 %, one more of 10 target-free drops, removed by tracking; audit C62); sensing
scheduler (6.6: TS 22.137 categories 1, 2 and 4 met at 0.5 % to 4.6 % resource share per site with fusion, C63);
three sectors pooled (6.7: 36 of 36 bearings, no duplicates, C64); long range and high altitude (6.8: reported per
band, C65 WARN). Open in Tier 6: the classifier upgrade (6.2, needs a GPU), category 3 (0.05 s) with fusion, fusion across sites in the uplink chain (what track-before-detect needs).

**Done in v0.14.0 (Tier 6, first release: detection):** micro-Doppler-aware detection, on by default (6.1: rotor and
limb lines at a target's path from the same direction merged into it; chain E8 false tracks 5.3 to 0.07 per frame,
audit C59); rotor rate from per-symbol samples (6.3: multi-rotor dictionary fit; chain E9 3 to 9 of 9 within 10 %,
audit C60); track-before-detect, opt-in (6.5: a sub-CFAR drone seen on 2 or more links in 86 % of frames against 48 %,
audit C61 WARN, small end-to-end gain).

**Done in v0.13.0 (Tier 5, the part a CPU-only environment can do):** uplink sensing from PUSCH channel estimates
through NVIDIA's E3 agent, bit exact, with DMRS-pair Doppler unfolding (5.3); E3 portability to OpenAirInterface's
shared-memory layout and raw-grid stream on the dApp side (5.4, OAI's agent itself not yet run); camera fusion as a
Holoscan application (5.5, run on a GPU host); `scripts/tier5_gpu_kit.py` runs 5.1, 5.2, 5.5 and 5.6 on a DGX Spark
or GH200 and checks their gates. Open: everything that needs an NVIDIA GPU, Hugging Face or NVIDIA's 2027 RU tools. **Tier 5 closed on CPU (15 December 2026).** Carried
over, each with its unblocker: 5.1 first GPU run and timing, 5.2 drone NeuralMTI training and 5.5 Holoscan run (an
NVIDIA GPU host with CuPy, Holoscan and Sionna RT); 5.6 measured dataset and chain E11 (Hugging Face access); 5.4
OAI's own agent (libe3 with asn1c 1.5.1 or newer); 5.7 RU-level raw IQ (NVIDIA's 2027 RU tools).
`scripts/tier5_gpu_kit.py` runs 5.1, 5.2, 5.5 and 5.6 and checks their gates in one command.

**Done in v0.12.0 (Tier 4, standards alignment):** TR 38.765 profile and scorecard (4 of 6 objectives met in
simulation; missed detection 14 % and type-1 false alarm open); Rel-19 target channel (large scale) with RCS model 1;
measurement levels C and D; TS 23.137 procedures; security and privacy; ETSI GR ISC 002 / 003 compliance matrix.

**Done in v0.9.0 to v0.11.0 (Tier 3; A5 in simulation):** regression harness against frozen v0.8.0 results
(`scripts/regression_check.py`, G1 to G11); camera fusion with the dataset's camera label format; uplink classes
drone, pedestrian, car, robot, bird; drone height from the gNB array's elevation (A5 gate met in simulation by the
0.145 m arrays); rotor micro-Doppler from per-symbol samples (presence yes, rate not yet); drone NeuralMTI training and
release tooling. Pending: the measured dataset runs, a GPU for NeuralMTI training, flight data for the drone class.

**Done in v0.8.0 (A4 and Tier 2 deployability):** the dApp (`droneisac/dapp_core.py`, `dapp/droneisac-srs/`) as a
drop-in Triton model for NVIDIA's `isac-dapp-002`, tested end to end against NVIDIA's own E3 agent replaying a trace
(`scripts/e3_replay_test.py`: 2400 of 2400 slots at 400 slots/s, bit exact, tracks identical to offline); an O-RAN
7.2x U-plane parser with BFP on NumPy and CuPy and SRS extraction (`droneisac/oran_fh.py`), with a DOCA GPUNetIO
contract and a CPU fallback; the velocity-consistency fix that closes the printed PLA quad open item (85 % to
97.5 % tracked, RMSE 11.5 m to 0.44 m, false tracks 0.59 to 0 per frame); fuse-then-detect as an option
(`droneisac/fuse_detect.py`). A4's exit gate (detections through E3 from a replayed trace) is met. Pending: a live
cuBB L1, the GPU timing, adapters for OAI and OCUDU, and the DOCA receive path.

**Done in v0.7.0 (A3, NeuralMTI part; WP1 groundwork):** NeuralMTI as an optional stage, native and tiled past its
129 m span (`neural_mti.py`, `scripts/neural_mti_study.py`); the uplink SRS map on CuPy (`srs_gpu.py`) and a
same-machine timing comparison with the SDK's range-Doppler kernel (`scripts/gpu_rd_benchmark.py`). Pending:
the study with the trained weights and the timing on a DGX Spark or GH200.

**Done in v0.6.0 (A3, first part):** multi-UE uplink SRS multistatic sensing (`srs_multistatic.py`), a synthetic
Scene B capture in the dataset's file layout, a crossed head-to-head with the NVIDIA ISAC SDK 1.1 scored by the SDK's
own `score_tracks` (`scripts/scene_b_benchmark.py`), and a runner for the measured runs with NVIDIA's published
numbers alongside (`scripts/dataset_benchmark.py`). Three SRS detector bugs found on the way are fixed (AUDIT.md 9 to
11). Next: the measured runs, then NeuralMTI as an optional stage between the clutter band and the CFAR.

**Done in v0.5.0 (A6):** the C24 false tracks came from the multistatic association, not the tracker. Greedy
grouping paired detections of different drones across links, and with three links the three path sums can
always be fitted, so these ghosts looked precise. Association is now joint: every pairing is scored on path-sum
and angle residuals and the best disjoint set is kept. `scripts/tracker_benchmark.py` compares both associations
under GNN, Stone Soup JPDA and GM-PHD (audit C30). With greedy association the better trackers only reduce the
damage (2.0 to 3.3 false tracks per frame at the 3 m gate); with joint association all three reach zero.

## 2. Band roadmap: not only centimetre-wave

The same software runs on every 5G NR band: only `NRConfig` (carrier, bandwidth, SCS, slot) and the
array size change. `scripts/band_study.py` produces the table below with the same 64 ms CPI and one
sensing occasion per slot. Ranges are **noise-limited** for the plastic mini quad (Pd 0.9, Pfa 1e-6) under
the stated Tx power and arrays; real ranges will be set by clutter and isolation.

| Band | Bandwidth | Range res. | Velocity res. | Max radial speed | ABS shell reflectivity | Plastic quad RCS | Sensing array | Noise-limited range (Pd 0.9) |
|---|---|---|---|---|---|---|---|---|
| n41 (2.5 GHz TDD) | 100 MHz | 1.5 m | 0.903 m/s | 57.8 m/s | -22.7 dB | -15.6 dBsm | 8x4 | 2.27 km |
| n78 (3.5 GHz TDD) | 100 MHz | 1.5 m | 0.66 m/s | 42.2 m/s | -20.0 dB | -15.5 dBsm | 8x4 | 1.95 km |
| n77 (3.3-4.2 GHz TDD) | 100 MHz | 1.5 m | 0.601 m/s | 38.4 m/s | -19.1 dB | -15.5 dBsm | 8x4 | 1.85 km |
| FR3 cmWave (7.125-8.4 GHz) | 200 MHz | 0.75 m | 0.3 m/s | 38.4 m/s | -13.1 dB | -15.2 dBsm | 16x8 | 2.25 km |
| FR3 cmWave (14.8-15.35 GHz) | 400 MHz | 0.37 m | 0.156 m/s | 40.0 m/s | -12.0 dB | -14.9 dBsm | 16x8 | 1.38 km |
| n258 (26 GHz mmWave) | 400 MHz | 0.37 m | 0.09 m/s | 23.1 m/s | -12.0 dB | -14.5 dBsm | 16x16 | 1.15 km |
| n257 (28 GHz mmWave) | 400 MHz | 0.37 m | 0.084 m/s | 21.4 m/s | -12.0 dB | -14.4 dBsm | 16x16 | 1.1 km |

Assumptions: Tx power 46 dBm (FR1), 43 / 40 dBm (FR3), 35 dBm (FR2) over the carrier; FR3 bandwidths are
assumptions for 6G candidate bands; FR3 and FR2 use larger sensing arrays of similar physical size.

### What each band brings

* **n41 (2.5 GHz):** longest range and widest unambiguous speed; coarser velocity resolution; large TDD
  footprint in several markets.
* **n77 / n78 (3.3 to 4.2 GHz):** the baseline. Mature O-RAN RUs, 100 MHz carriers, about 2 km noise-limited
  range on a plastic quad.
* **FR3 cmWave (7 to 24 GHz):** the 6G candidate range. Twice to four times the bandwidth (0.75 to 0.37 m
  resolution), plastic shells 7 to 8 dB more reflective than at n78, larger arrays in the same aperture. The
  best balance of range and resolution for drone classification.
* **FR2 mmWave (n257 / n258):** centimetre-level detail and strong micro-Doppler, plastic shells as visible as
  at FR3, but shorter range. With one occasion per slot the unambiguous radial speed is only about 21 to
  23 m/s, below a fast FPV drone: FR2 sensing needs 2 to 4 sensing occasions per slot.

### Multi-band operation (later phase)

Detect and track on a low band (n41 / n78), then cue a co-sited FR3 or FR2 sensing layer for
classification and fine localisation. SenF-C already selects links and schedules dwells, so the
multi-band case is an extension of link selection, not a new architecture.

## 3. Engineering backlog

* GPU: batched cuFFT across links, CUDA Graphs, fused kernels, CUDA streams, DOCA GPUNetIO ingest.
* Detection: soft fusion in the uplink chain for track-before-detect (6.5); staggered sensing occasions as a second Doppler-unfolding method for weak fast targets.
* Classification: CNN on spectrograms, trained on flight data; open-set "unknown drone" class.
* Calibration: fit clutter and RCS models on recorded data; Sionna RT digital twin of each site.
* Robustness: interference from neighbour cells, multipath, rain clutter at FR2.
