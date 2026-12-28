# Functional Audit

**Date:** 9 December 2026 · **Backend:** CPU (NumPy); no NVIDIA GPU in the audit environment
**Reproduce:** `python scripts/audit.py` (72 checks, exit code 1 on any failure; `--json` writes the results) and `python scripts/regression_check.py --full` (golden checks G1 to G11 against v0.8.0) and the script runs below.

Every module was checked against ground truth (known target position, speed, angle, timing offset) and every
script was run end to end. PASS = works as specified, WARN = works but reaches a documented limit, FAIL = bug.

Function-level audit of every function (coverage, static analysis, targeted checks): [FUNCTION_AUDIT.md](FUNCTION_AUDIT.md). End-to-end audit of 11 complete chains: [../results/e2e/e2e_audit.md](../results/e2e/e2e_audit.md).

## 1. Result after fixes

**66 PASS · 6 WARN · 0 FAIL** in v0.16.1 (C70 WARN: the SAPIENT messages pass Dstl's middleware, the Windows test harness has not been run; C67 WARN: the range migration search meets its 0.9 gate with three of four illuminators; C65 WARN: one site meets no long-range band's missed-detection objective; C40 WARN: the uplink class gates are close but not all met on synthetic data; C49 WARN: TR 38.765 missed detection and type-1 false alarm not met; C61 WARN: track-before-detect sees a sub-CFAR drone on more links but gains little end to end). History: checks C01 to C25 before fixes: 17 PASS · 1 WARN · 5 FAIL; C26 to C28 added in v0.3.0; C13 and C23 fixed and C29 added in v0.4.0; C24 fixed and C30 added in v0.5.0; C31 and C32 added in v0.6.0; C33 in v0.7.0; C34 to C37 in v0.8.0; C38, C39, C46, C47 in v0.9.0; C40 to C44 in v0.10.0; C45 in v0.11.0; C48 to C53 in v0.12.0; C54 to C58 in v0.13.0; C59 to C61 in v0.14.0; C62 to C65 in v0.14.1; C66 to C68 in v0.15.0; C69 and C70 in v0.16.0; C71 and C72 in v0.16.1

| # | Check | Result | Measured |
|---|---|---|---|
| C01 | NR numerology | PASS | 1.525 m range resolution, 42.8 m/s max radial speed |
| C02 | Direction of arrival, 20 directions | PASS | max error 0.00 deg (was 1.71 deg) |
| C03 | Material reflectivity | PASS | metal 0 dB, carbon -1.5, fiberglass -14.3, ABS -20.1, foam -49.6 dB |
| C04 | Target library, VTOL rotor modes | PASS | 8 types; VTOL 55 scatterers hovering vs 19 cruising |
| C05 | RCS vs 3GPP small-UAV mean (-12.8 dBsm) | PASS | -15.5, -13.2, -15.7 dBsm |
| C06 | Scene without clutter | PASS | crashed before the fix |
| C07 | Monostatic point target | PASS | range 0.01 m, radial speed 0.14 m/s, angle 0.04 deg, amplitude -0.1 dB |
| C08 | Bistatic sync (40 ns, 7 Hz) | PASS | 39.3 ns, 7.001 Hz; single-link position error 0.3 m (was 14 m) |
| C09 | Sync capture range (250 ns) | PASS | 249.8 ns (failed at 164 ns before the fix) |
| C10 | CFAR false alarms, noise only | PASS | 0.0 per CPI |
| C11 | False alarms, clutter, no targets | PASS | 1.3 per CPI monostatic, 0.7 bistatic |
| C12 | Hover detection after clutter-map warm-up | PASS | 4/4 CPIs (point + static-change detectors) |
| C13 | Target faster than the unambiguous speed | PASS | 55 m/s radial reported as 55.8 m/s (fold k = -1 resolved from the intra-CPI range walk); was 29.9 m/s before v0.4.0 |
| C14 | Per-link merge | PASS | separate angles kept, same cell merged |
| C15 | Single-link geometry (mono, bistatic, co-sited RU) | PASS | exact |
| C16 | Multistatic fusion + 3D velocity | PASS | exact on exact input |
| C17 | Tracker, two crossing targets | PASS | confirmed at step 2, RMSE 1.32 m with 2 m noise, no track swap |
| C18 | Classifier (small training set) | PASS | 0.90 four-class, 0.93 drone vs non-drone |
| C19 | Fronthaul BFP and data volume | PASS | 12-bit -69 dB error, 2.59 Gbit/s per sensing RU |
| C20 | Tx sensing beam | PASS | 18.1 dBi on beam, -36.9 dBi behind the panel |
| C21 | SenF-C authorization, selection, links; NEF; bus | PASS | all rejection paths correct, 3 links |
| C22 | Determinism | PASS | identical detections with the same seeds |
| C23 | Target at 2.2 km | PASS | detected: the window now covers the full comb-2 unambiguous range (2.5 km monostatic); was 2 km before v0.4.0 |
| C24 | Three drones 17 m apart | PASS | coverage 0.87 per drone (the first 2 of 15 frames are the confirmation delay), 0.00 false tracks per frame; was 1.4 before v0.5.0 |
| C25 | Hovering plastic quad, multistatic end to end | PASS | coverage 0.87, RMSE 2.0 m |
| C29 | Doppler unfolding from -80 to +80 m/s radial | PASS | 10/10 detected, max speed error 1.13 m/s, no slow target unfolded by mistake |
| C33 | Uplink SRS map on the array backend (`srs_gpu.rd_map_xp`, NumPy or CuPy) against the NumPy reference chain | PASS | map error 1.9e-7, detections identical, 121 ms per CPI on the 2-thread CPU; on a GPU the same check runs on CuPy |
| C34 | Velocity consistency: three links, one path rate replaced by a rotor line (22 m/s off) | PASS | clean rates exact; the corrupted set is rejected (without the check it gives v_z = -52 m/s) |
| C35 | dApp over NVIDIA's E3 agent (`scripts/e3_replay_test.py` result file) | PASS | 2400 of 2400 slots at 400 slots/s, every IQ row bit exact, tracks identical to offline (SKIP if the native agent build is absent) |
| C36 | O-RAN 7.2x U-plane: batched parser against the field-by-field reference, BFP 9, 12, 14 bits and uncompressed 16-bit | PASS | bit exact at every width, decoded grid equals the BFP model |
| C37 | Fuse-then-detect, pedestrian and car about 6 m apart, clean capture | PASS | both within 3 m in 100 % of target-CPIs, median 1.39 m (successive cancellation) |
| C38 | Camera ground homography and association (synthetic camera, 2 px label noise) | PASS | homography fit RMSE 0.26 m from 120 label pairs (2 px noise); identity purity 1.00 over 120 matches |
| C39 | Camera fusion in the dApp: `off` and `label` leave tracks unchanged | PASS | off identical: True; label-only positions identical: True; 14 track-frames named by the camera |
| C40 | Uplink target classes on held-out synthetic captures (gates: false drone calls at most 2 %, drone recall at least 90 %, ground macro-F1 at least 0.85, calibration error under 0.05) | WARN | 364 segments, height mode elevation, grouped by capture: false drone calls 2.0%, drone recall 89.6%, pedestrian/car/robot macro-F1 0.845, calibration error 0.065 (synthetic only; gates 2 %, 90 %, 0.85, 0.05) |
| C41 | Downlink classifier unchanged by Tier 3 | PASS | identical to v0.8.0 |
| C42 | 2-D array elevation on plane waves, grating candidates (0.145 m rows) | PASS | half-wavelength max sin(el) error 0.0017; 0.145 m: principal -0.121, true 0.45 among 3 candidates (0.0008) |
| C43 | Drone height from a 2x4 array, elevation mode, drone at 25 m | PASS | elevation mode: tracked 100%, height RMSE 0.55 m; 1 m prior: tracked 0% |
| C44 | Rotor flag from per-symbol uplink samples (feasibility) | PASS | 40 dB per sample, DDDSU: quad flagged True (rate estimate 101 Hz, true 100), pedestrian False, car False; rotor-rate accuracy: see results/micro_doppler |
| C45 | Drone NeuralMTI checkpoint path (SKIP without the SDK) | PASS | architecture-identical checkpoint loads into NeuralMtiStage; wrong hash refused; trained drone weights pending a GPU |
| C46 | Frozen interfaces against v0.8.0: trace format, observations, Triton contract, NDJSON, tracker keys | PASS | every v0.8.0 field present, binary formats unchanged |
| C47 | Package and v0.8.0 scripts import without the Tier 3 extras | PASS | all import |
| C48 | Rel-19 ISAC target channel: UMa-AV LOS probability, path loss, shadow fading, RCS model 1 | PASS | RCS model 1 draws: mean -12.79 dBsm (3GPP -12.81), spread 3.73 dB (3.74); LOS PL at 400 m 97.3 dB; monostatic two-leg factor -2.0 dB vs free space; library targets keep the free-space channel |
| C49 | TR 38.765 drone-sensing scorecard (objectives: missed detection, false alarm types 1 and 2 at most 5 %; position errors 10 m, velocity 5 m/s at the 90th percentile) | WARN | 20 drops, 300 UAVs, 10 target-free: missed 14.0%, FA1 20.0%, FA2 1.1%, H90 0.27 m, V90 0.18 m, radial v90 0.38 m/s; objectives met: 4 of 6 (not met: missed_detection, false_alarm_type1) |
| C50 | Measurement levels C and D: 3GPP quantisation keeps tracking accuracy; report sizes per level | PASS | Level C on the recorded three-site run: RMSE 0.856 to 0.878 m (+2.6 %), coverage unchanged; Level D worst error 1.23 m horizontal, 0.50 m vertical, 0.54 m/s; bits per CPI report A 26.8 MB, B 2458 kB, C 638 b, D 613 b |
| C51 | TS 23.137 procedures: authorise, select by coverage, capability and load, refuse with reason, modify | PASS | SM-000001 on ['A', 'B']; untrusted direct refused (an AF outside the trusted domain must use the NEF); too-fine accuracy refused (cannot meet the request: A: position accuracy 10.0 m > reque...); modify to version 2 |
| C52 | Security and privacy: tokens, sealed reports, replay, exclusion zones, retention | PASS | 3 of 3 bad tokens refused; sealed report opened, replay refused, no plaintext; exclusion zone and retention applied |
| C53 | ETSI GR ISC 002 / 003 compliance matrix complete | PASS | 21 rows: partly 8, met 10, n/a 2, not met 1 |
| C54 | PUSCH channel estimates in NVIDIA's E3 trace format | PASS | `PuschSlotHeader` 34 B and `PuschUeMetrics` 73 B as NVIDIA's static_asserts; per-UE H estimates exact after the round trip; `h_offset` in samples |
| C55 | PUSCH DMRS-pair Doppler unfolding | PASS | +30.0 m/s (folded to -3.1 at 400 Hz) and -24.0 m/s (folded to +9.1) recovered exactly; +9.0 m/s unchanged |
| C56 | PUSCH H estimates through NVIDIA's E3 agent (result files) | PASS | FDMA and TDMA: 960 of 960 slots, every H estimate bit exact, the same detections as offline (88 and 98) |
| C57 | E3 portability: cuBB v1.0 (OAI) shared-memory header; SRS cut from a raw post-FFT grid | PASS | 64-byte header and FH row offsets read right; tracks from a grid built as OAI's producer builds it (int16, FP16 at 1/2048) identical to the SRS-row path. OAI's own agent not run |
| C58 | Holoscan camera fusion stages (local scheduler) | PASS | fused track frames identical to the v0.9.0 camera fusion; the Holoscan run itself needs the NVIDIA driver |
| C59 | Micro-Doppler-aware detection (Tier 6 item 6.1): rotor lines merged into their drone | PASS | pedestrian and an 8 m quad with rotors through the dApp in elevation mode: false tracks 3.70 per frame with v0.13.0 grouping, 0.20 with the default merge; targets tracked 0.95 and 0.90 |
| C60 | Rotor rate from per-symbol samples (Tier 6 item 6.3) | PASS | 60, 100 and 140 rev/s x 2 phases at 40 dB, DDDSU: all six estimates exact, including the 60 / 140 pair whose blade-pass rates alias about 400 Hz (v0.13.0 single-rotor fit: 3 of 9 on chain E9) |
| C61 | Track-before-detect (Tier 6 item 6.5) | WARN | plastic quad 13 dB weaker than chain E8's drone: frames with it detected (path and rate) on 2 or more of 4 links 48 % with CFAR, 86 % with TBD; drone-free tracks identical. End to end the gain is small (`results/tbd`, 3 seeds), so TBD is opt-in |
| C62 | Fusion across sites (Tier 6 item 6.4) | PASS | TR 38.765 profile, short run on held-out seed 2 (3 drops, 2 target-free): missed detection centre site -> hybrid with 3 neighbour sites, false alarms not higher; full runs in `results/site_fusion`: seed 0 15.0 % -> 2.0 %, seed 2 16.0 % -> 2.3 % (single-CPI type-1 false alarm one drop higher on seed 2) |
| C63 | Sensing scheduler (Tier 6 item 6.6) | PASS | resource share formula exact (64 ms every 0.1 s: 4.6 %); with the measured hybrid fusion, TS 22.137 categories 1, 2 and 4 met within 5 % |
| C64 | Three sectors pooled into 360 degrees (Tier 6 item 6.7) | PASS | 8 bearings: pooled sectors detect the UAV at every one with no duplicates; one sector misses some (full sweep: 36 of 36 against 19 of 36) |
| C65 | Long range and high altitude (Tier 6 item 6.8) | WARN | 180 UAVs reported per range and height band; the comb-2 ambiguity (2.5 km) confirmed; no band meets the 5 % missed-detection objective with one site |
| C66 | Range migration search (Tier 8 item 8.1) | PASS | one pick per echo for three known motions; largest error 0.01 m in path and 0.004 m/s in rate, two rates beyond the fold; up to 11.9 dB recovered |
| C67 | Range migration study, 0.9 gate | WARN | 15 m/s car tracked on held-out seeds: SRS 400/s 0.33 -> 1.00, SRS 100/s 0.52 -> 0.98, PUSCH TDMA 0.84 -> 0.93, PUSCH FDMA 0.12 -> 0.74 (below the gate); slow scene not worse |
| C68 | 3-D velocity from several sites | PASS | held-out seed 2, tracked velocity error p90 23.3 -> 0.76 m/s (objective 5); missed detection 2.0 % unchanged |
| C69 | SAPIENT messages of a session | PASS | 76 messages, 0 problems; 73 tracks (all classes, one hovering) recovered within 0.8 cm; a message without its object id is caught |
| C70 | SAPIENT gate, recorded live test | WARN | 783 of 783 track reports through Apex 4.2.0 with nine checks on, none refused; faulty message refused; 23 fields mapped, 7 listed as not sent; Windows test harness not run |
| C71 | Identity check, flags and alerts on fresh scenes | PASS | 2,000 messages within 1e-7 degrees; 10 scenes, 206 tracks: right 98.1 %, open 1.5 %, wrong id 0.5 %; shifted position flagged in 90 % |
| C72 | Identity gate, recorded study | PASS | 300 scenes, 6016 tracks: right 96.5 % (gate 95), shifted position flagged 99.7 %, honest ids with a false alarm 0.52 %; radar chain: 15 of 16 tracks right, shifted position flagged in 2 of 2 runs; synthetic feeds only |
| C31 | Multi-UE E3 trace: four UEs on SRS symbols 8 to 11, UE map, read back by this reader and by the SDK's `SrsTrace` | PASS | fp16 round trip max error 6.2e-4 in both readers |
| C32 | Multi-UE SRS multistatic tracking on a synthetic Scene B capture with impairments (pedestrian and car, 3.2 s) | PASS | tracked 0.95, 0.10 false tracks per frame, horizontal RMSE 1.16 m over 10 frames; gate: tracked ≥ 0.85, false ≤ 0.2, RMSE < 1.5 m (the SDK's measured Scene B results: 0.85 to 1.37 m) |
| C30 | Association ablation on the C24 frames: greedy vs joint association, each with GNN, Stone Soup JPDA and GM-PHD | PASS | greedy: 0.18 tracked, 2.1 to 2.5 false tracks per frame at the 3 m SDK gate; joint: 0.87 to 0.93 tracked, 0.00 false tracks for all three trackers |
| C26 | E3 replay trace round trip (NVIDIA Aerial format) | PASS | IQ blob 314,496 B as in the dataset, fp16 error 2e-4 |
| C27 | Uplink SRS bistatic detection with receive-chain phase drift | PASS | common-phase alignment 1.0 false alarm per CPI; per-chain alignment Pd 1.00, 0 false, range RMSE 0.44 m (after fixes 9 to 11; 6.2 before) |
| C28 | SDK-aligned track metrics | PASS | 3 m gate, false per frame and GOSPA match hand-computed values |

## 2. Scripts run end to end

| Script | Result | Notes |
|---|---|---|
| `pytest` (40 tests) | pass | |
| `e3_replay_test.py` | pass | NVIDIA's E3 agent (native build of `e3agent-standalone`) replays the default synthetic capture into the dApp: 2400 of 2400 slots, bit exact, tracks identical (C35) |
| `fronthaul_parser_benchmark.py` | pass | bit exact at 9, 12, 14 and 16 bits; NumPy 0.44 to 0.59 Gbit/s with BFP, 1.73 Gbit/s uncompressed on the 2-thread CPU; CuPy run pending |
| `fuse_detect_study.py` | pass | detect-then-fuse vs fuse-then-detect at echo offsets 0 to -50 dB, 2 seeds, per CPI and after tracking |
| `gpu_rd_benchmark.py` | pass | CPU reference in `results/gpu_benchmark/`; GPU run pending |
| `neural_mti_study.py --placeholder` | pass | plumbing only; trained weights not reachable here |
| `scene_b_benchmark.py` | pass | multi-UE head-to-head with the NVIDIA SDK 1.1 (SDK installed); 13 min on 2 CPU cores |
| `run_senf_demo.py --beam-mode wide` | pass | v0.8.0: every target 97.5 % covered, 0 false tracks per frame (was 0.59) |
| `run_senf_demo.py --beam-mode sweep` | pass | v0.8.0: every target 97.5 % covered, 0.04 false tracks per frame (was 0.60) |
| `run_senf_demo.py --iq-width 0` (no fronthaul model) | pass | |
| `run_demo.py` (link-level) | pass | |
| `fronthaul_study.py` | pass | 9-bit steered-beam bistatic: 440 detections per CPI vs 4 at 12-bit (reproduced) |
| `band_study.py` | pass | |
| `rcs_and_range.py` | pass | |
| `benchmark.py` | pass | CPU 0.56 to 0.81 s per link per CPI |
| `srs_trace_pipeline.py` (synthetic) | pass | |
| `tracker_benchmark.py` | pass | association ablation and GNN / JPDA / GM-PHD comparison (C30), with Stone Soup installed |
| `video/render.py` | pass | |
| `gpu_check.py` | exit 1 (expected) | no NVIDIA GPU in this environment; prints install steps |

## 3. Bugs found and fixed

| # | Bug | Effect | Fix |
|---|---|---|---|
| 1 | `channel._static_component` crashed when a scene had no static clutter | any clutter-free simulation failed (`need at least one array to stack`) | empty scenes return a zero static component |
| 2 | Direction of arrival quantized to the FFT grid | up to 1.7 deg azimuth error and coarser elevation; 14 m single-link bistatic position error | larger zero-padding (128 x 64) plus parabolic peak interpolation in both dimensions: 0.04 deg and 0.3 m |
| 3 | Bistatic sync searched only +/-25 range bins | timing offsets beyond about +/-200 ns were mis-estimated | search window widened to +/-100 bins (about +/-800 ns) |
| 4 | Lone monostatic clutter leaks next to the zero-Doppler notch became stationary false tracks | about 1 extra false track per frame in dense scenes | in multistatic mode, a single-link point hit with undefined Doppler is dropped unless the hover detectors support it; merged detections now record which detectors supported them |
| 5 | (hardening) multistatic grouping had no consistency check | wrong cross-link pairings could pass | association gate: a link whose path sum misses the fused position by more than 4 m is removed from the group |
| 6 | Doppler aliasing above 42.8 m/s radial (C13, v0.4.0) | fast targets reported with a wrong speed | `processing.unfold_doppler`: the target is beamformed, Doppler-compensated and range-refined in each half of the CPI; the range walk gives a coarse unambiguous rate that selects the fold number. Applied only above 15 dB SNR and when the coarse rate clearly disagrees, so slow targets are untouched (C29) |
| 7 | Range window fixed at 2 km monostatic (C23, v0.4.0) | targets from 2 to 2.5 km never processed | `NRConfig.max_path_m` defaults to the full unambiguous path (c / delta_f, 5 km bistatic). Link-level results unchanged: same RMSE and false-track rates as before |
| 8 | Ghost positions between closely spaced drones (C24, v0.5.0) | 1.4 false tracks per frame with three drones 17 m apart; at the 3 m SDK gate only 36 % of target-frames tracked | Cause: greedy multistatic grouping took the first detection of each link inside 45 m, often from a neighbouring drone. The path-sum gate (fix 5) could not catch it: with three links the three path sums can always be fitted, so the ghost looked precise. `localize.fuse` now scores every pairing of at most one detection per link on path-sum and angle residuals and keeps the best disjoint set (exact per connected component). Point groups with no Doppler on any link are dropped as clutter, like lone ones (fix 4). The link-level demo's multistatic false tracks fall from 0.15 to 0.04 per frame with unchanged RMSE. In the three-site architecture run the fast printed PLA quad loses 4 of 80 frames (coverage 0.90 to 0.85); the other seven targets are unchanged and false tracks are 0.59 vs 0.56 per frame |
| 9 | SRS CFAR extents read in the wrong order (v0.3.0 to v0.5.0) | The SDK writes extents as (m/s, m): training ±3.1 m/s and ±48.9 m, grouping 0.77 m/s and 6.1 m. `SrsDetectionConfig` read them as (m, m/s), so a target's range sidelobes were each called a detection: up to 4.5 false alarms per CPI per link on a clean multi-UE capture | Fields renamed `guard_mps_m`, `train_mps_m`, `group_mps_m` and read in the SDK's order (`test_cfar_extents_are_rate_then_path`). Single-link synthetic false alarms: A 16.0 to 6.0, B 10.6 to 3.2, C 10.3 to 1.5 per CPI |
| 10 | Zero-Doppler ghost at a fast target's range (found with fix 9) | The band stop subtracted the plain slow-time mean per tone. A finite window does not average a fast target's tone to zero, so about 1/N of it was removed as "clutter" and came back as a ghost next to zero Doppler, 45 dB under the target: about 1 false alarm per CPI | The band is fitted by Hann-weighted least squares (`doppler_band_stop(tapered=True)`); CFAR training also leaves out the emptied notch rows. Setting D back to 0 false alarms per CPI |
| 11 | Direct-path delay toggling between two bins | With the direct path between two delay bins, a target near it moved the integer peak from slot to slot. That jitter, a linear phase over the tones, modulated every echo | Sub-bin (parabolic) direct-path delay in `align_to_direct_path`; optional slow-time smoothing of the reference (`align_smooth_slots`) |
| 12 | Wrong fused velocity from one link (found in v0.8.0 while diagnosing the printed PLA quad) | The quad's path rate on link C to A is about 2 m/s, inside the MTI notch, so that link's detection at the right range came from a rotor line at about +240 Hz (22 m/s off) in every frame. With three links the 3D velocity fits any three rates exactly, so the existing residual test could not see it; the error went mostly into v_z (about 50 m/s). The track was born with that velocity at 2 m/s confidence and the 8 m/s consistency gate then rejected the correct velocities: the track coasted away between updates (11.5 m RMSE, 85 % coverage). The same happened to the foam fixed wing and, now and then, the heavy hexa | `localize.velocity_from_rates` rejects a fused velocity with \|v_z\| above 8 m/s (`vz_max`); in the logged three-site run every corrupted velocity had \|v_z\| above 4 m/s and no correct one did. Three-site run: PLA quad 0.85 to 0.975 coverage, 11.5 to 0.44 m RMSE; foam fixed wing 2.39 to 0.73 m; false tracks 0.59 to 0 per frame (C34). Optional per-link rate gating in the tracker (`rate_update="per_link"`) also fixes it without the vertical check |

## 4. Open issues (not yet fixed)

| Issue | Impact | Suggested fix |
|---|---|---|
| Closely spaced targets below 10 m | not yet tested; links may merge two drones into one detection | multi-target resolution in range-angle (super-resolution), track-level split and merge |
| Classifier subtype | fast plastic quads are labelled fixed wing (drone vs non-drone is right); the printed PLA quad flies at about 16 m/s and is still labelled fixed wing after the v0.8.0 velocity fix | train on flight data; add a CNN on spectrograms; weight speed less for multirotor vs fixed wing |
| ~~Fast plastic quad coverage (architecture run)~~ | **Closed in v0.8.0** (bug 12): 97.5 % coverage, 0.44 m RMSE | |
| GPU path not executed | CuPy code reviewed statically but never run (maps, dApp core, U-plane parser, fuse-then-detect) | run `scripts/gpu_check.py`, `gpu_rd_benchmark.py` and `fronthaul_parser_benchmark.py` on a DGX Spark / GH200 |
| Live E3 and fronthaul | E3 tested in replay against NVIDIA's agent; U-plane parser on generated packets only | a cuBB L1 with radios; a capture from a real RU |
| Fuse-then-detect ghosts | at strong echoes, persistent ghosts where two targets' ellipses cross survive the velocity filter and become tracks | Doppler-resolved fusion (position and velocity grid) or use it only for measurements detect-then-fuse leaves unexplained |
| CPU speed | 0.56 to 0.81 s per link per CPI vs a 64 ms budget | GPU execution, batched cuFFT, CUDA Graphs |
| Uplink target classes (C40 WARN) | synthetic only; drone recall 89.6 % (gate 90 %), false drone calls 2.0 % (at the 2 % limit), calibration error 0.065 (gate 0.05); pedestrian and robot confused | the measured dataset for pedestrians, cars and robots; flight data for drones; recalibrate after height mode; more features for pedestrian vs robot |
| ~~Rotor rate from per-symbol samples~~ | **Closed in v0.14.0** (C60, chain E9): multi-rotor fit, 100 % within 10 % in the micro-Doppler study (was 22 %) | |
| ~~Rotor ghost tracks, uplink~~ | **Closed in v0.14.0** (C59, chain E8): 5.3 -> 0.07 false tracks per frame | |
| Weak drones end to end (C61 WARN) | track-before-detect finds a sub-CFAR drone per link, but weak detections fuse into poor positions on the 2x2 panel: drone tracked 0.48 -> 0.54 at -24 dB (3 seeds) | fusion of detection statistics in the uplink chain (v0.14.1 has it on the TR 38.765 profile only); arrays with less grating ambiguity |
| Height with a half-wavelength 2x4 | 3.23 m height RMSE at 50 m distance and 10 m height (gate A5: 3 m) | prefer the 0.145 m row spacing; measured 2x4 data |
| TR 38.765 profile (C49 WARN) | single CPI: missed detection 14.0 % and type-1 false alarm 20 % (2 of 10 drops) against 5 %; tracked 3-D velocity 25 m/s against 5 m/s | change detector for slow and crossing drones; multistatic links for 3-D velocity (Tier 6, items 6.4 and 6.7); the full Rel-19 channel |
| Drone NeuralMTI | tooling only; not traced, trained or published | NVIDIA GPU with Sionna RT; user's Hugging Face token |
| Camera fusion on measured data | synthetic camera only; dataset ground truth comes from the camera | run on the dataset, score on camera-withheld segments |
| PUSCH sensing with a shared band (v0.13.0) | with the band split four ways (68 PRB, 24.5 MHz) range resolution is 6 m: Scene B tracked 0.80, 0.40 false tracks per frame against 1.00 and 0 for full-band turns | schedule sensing UEs on wide allocations; combine PUSCH with SRS; super-resolution in range |
| Fast targets in the uplink chains | a car at 15 m/s moves 4.8 m in a 0.32 s CPI: every illuminator tracks it under 90 % of frames; DMRS unfolding fixes the rate (88 % right) but not the range migration | keystone or range-walk compensation in the uplink chain; shorter CPIs for fast tracks (Tier 6) |
| OAI E3 agent not run (5.4) | client side done and tested on OAI's documented layout; the agent itself not built | build `libe3` (needs asn1c 1.5.1 or newer) and OAI's L1-KPM service model; run one trace through both agents |
| Tier 5 GPU items | 5.1, 5.2, 5.5 and 5.6 need an NVIDIA GPU, Hugging Face or the Holoscan SDK | `python scripts/tier5_gpu_kit.py` on a DGX Spark or GH200 |

## 5. GPU compatibility review (static)

All arrays in the heavy path are created with `xp` (CuPy or NumPy); host transfers happen only through
`backend.to_cpu` for small arrays (detection snapshots, maps for plotting). Random numbers use
`backend.randn`; CFAR uses `cupyx.scipy.ndimage`. No NumPy-only call on a device array was found. This
review cannot replace a run on a GPU: `scripts/gpu_check.py` compares CPU and GPU results on the same data.

## 6. Tier 3 regression record (v0.11.0)

Every v0.8.0 audit check and golden result rerun on the Tier 3 code (`scripts/audit.py --json`,
`scripts/regression_check.py --full` with NVIDIA's E3 agent, `scripts/audit_record.py`). PASS = same status as
v0.8.0, NEW = check added in Tier 3. No v0.8.0 check changed status and every golden result is identical or within
tolerance. Full output: `results/regression/v0.11.0.json` and `.md`.

| Check | v0.8.0 | Now | Verdict | Measured now |
|---|---|---|---|---|
| C01 | PASS | PASS | PASS | range res 1.525 m, vmax 42.8 m/s |
| C02 | PASS | PASS | PASS | max angle error 0.00 deg over 20 directions |
| C03 | PASS | PASS | PASS | metal 0.0 dB, carbon_fiber -1.5 dB, fiberglass -14.3 dB, abs_plastic -20.1 dB, epp_foam -49.6 dB |
| C04 | PASS | PASS | PASS | 8 types; VTOL scatterers hover 55 vs cruise 19 |
| C05 | PASS | PASS | PASS | mini_quad_plastic -15.5 dBsm, fpv_carbon -13.2 dBsm, fixed_wing_foam -15.7 dBsm (3GPP ref -12.8) |
| C06 | PASS | PASS | PASS | H (32, 128, 1638) |
| C07 | PASS | PASS | PASS | range err 0.01 m, radial speed err 0.14 m/s (sign ok: True), angle err 0.04 deg, amplitude err -0.1 dB |
| C08 | PASS | PASS | PASS | timing est 39.34 ns, CFO est 7.001 Hz, path err 0.22 m, single-link position err 0.3 m |
| C09 | PASS | PASS | PASS | estimated 249.8 ns (search window about +/-800 ns) |
| C10 | PASS | PASS | PASS | 0.00 false detections per CPI (128 x 2048 cells x 32 beams) |
| C11 | PASS | PASS | PASS | A->A: 1.3/CPI, A->B: 0.7/CPI |
| C12 | PASS | PASS | PASS | detected in 4/4 hover CPIs, detector: ['point', 'static_change'] |
| C13 | PASS | PASS | PASS | true radial 55 m/s (unambiguous limit 42.8 m/s), reported -55.8 m/s, fold k=-1 (resolved from the intra-CPI range walk) |
| C14 | PASS | PASS | PASS | 2 detections after merge (expected 2) |
| C15 | PASS | PASS | PASS | position errors 0.0e+00 m, 0.0e+00 m, 0.0e+00 m |
| C16 | PASS | PASS | PASS | 3 links, position err 0.00 m, velocity err 0.00 m/s |
| C17 | PASS | PASS | PASS | confirmed at step 2, RMSE 1.32 m (noise 2 m), 2 tracks for 2 targets |
| C18 | PASS | PASS | PASS | 4-class 0.90, drone vs non-drone 0.93 (small training set) |
| C19 | PASS | PASS | PASS | error 14b -79 dB, 12b -69 dB, 9b -51 dB, 7b -39 dB; 2.59 Gbit/s at 12-bit |
| C20 | PASS | PASS | PASS | on-beam 18.1 dBi, behind panel -36.9 dBi |
| C21 | PASS | PASS | PASS | untrusted-direct rejected True, via NEF accepted True, non-UAV rejected True, uncovered area rejected True, links 3 |
| C22 | PASS | PASS | PASS | run 1 [359.1, 783.54], run 2 [359.1, 783.54] |
| C23 | PASS | PASS | PASS | 1 detection(s) at 2.2 km; processed monostatic window 2498 m (full comb-2 unambiguous range) |
| C24 | PASS | PASS | PASS | multistatic track coverage per drone 0.87, 0.87, 0.87; false tracks/frame 0.00 (gate < 0.5) |
| C25 | PASS | PASS | PASS | coverage multistatic 0.87, mono 0.87, RMSE multi 2.0024378843987627 |
| C26 | PASS | PASS | PASS | IQ blob 314496 B (dataset 314,496 B), fp16 round-trip error 2.1e-04 |
| C27 | PASS | PASS | PASS | common-phase align Pd 1.00 false/CPI 1.0; per-chain align Pd 1.00 false/CPI 0.0, range RMSE 0.44 m |
| C28 | PASS | PASS | PASS | tracked 0.5, false/frame 0.5, GOSPA 2.23 m |
| C29 | PASS | PASS | PASS | radial speeds -80..+80 m/s: 10/10 detected, max error 1.13 m/s, wrong 0 |
| C30 | PASS | PASS | PASS | greedy/GNN tracked 0.18 false 2.47; greedy/JPDA tracked 0.18 false 2.27; greedy/GM-PHD tracked 0.18 false 2.07; global/GNN tracked 0.87 false 0.00; global/JPDA  |
| C31 | PASS | PASS | PASS | 4 UEs on symbols 8 to 11, fp16 round trip max error 6.2e-04; SDK SrsTrace reads the same CSI (max error 6.2e-04) |
| C32 | PASS | PASS | PASS | pedestrian and car, 10 frames: tracked 0.95, false/frame 0.10, horizontal RMSE 1.16 m (3 m SDK gate) |
| C33 | PASS | PASS | PASS | map error 1.9e-07, detections equal: True; CPU 142 ms per CPI (align+map+CFAR); no GPU here |
| C34 | PASS | PASS | PASS | clean rates -> v error 4.0e-15 m/s; one rate off by 22 m/s -> rejected (without the check: v_z = -52.0 m/s) |
| C35 | PASS | PASS | PASS | 2400/2400 slots at 400.0 Hz, IQ exact 2400, tracks identical True |
| C36 | PASS | PASS | PASS | 9b ok, 12b ok, 14b ok, 16b ok (24 packets per 4 symbols x 2 antennas) |
| C37 | PASS | PASS | PASS | 5 CPIs, both targets within 3 m in 80% of target-CPIs, median 0.96 m |
| C38 | - | PASS | NEW | homography fit RMSE 0.26 m from 120 label pairs (2 px noise); identity purity 1.00 over 120 matches |
| C39 | - | PASS | NEW | off identical: True; label-only positions identical: True; 14 track-frames named by the camera |
| C40 | - | WARN | NEW | 364 segments, height mode elevation, grouped by capture: false drone calls 2.0%, drone recall 89.6%, pedestrian/car/robot macro-F1 0.845, calibration error 0.06 |
| C41 | - | PASS | NEW | identical to v0.8.0 |
| C42 | - | PASS | NEW | half-wavelength max sin(el) error 0.0017; 0.145 m: principal -0.121, true 0.45 among 3 candidates (0.0008) |
| C43 | - | PASS | NEW | elevation mode: tracked 100%, height RMSE 0.55 m; 1 m prior: tracked 0% |
| C44 | - | PASS | NEW | 40 dB per sample, DDDSU: quad flagged True (rate estimate 101 Hz, true 100), pedestrian False, car False; rotor-rate accuracy: see results/micro_doppler |
| C45 | - | PASS | NEW | architecture-identical checkpoint loads into NeuralMtiStage; wrong hash refused; trained drone weights pending a GPU |
| C46 | - | PASS | NEW | every v0.8.0 field present, binary formats unchanged |
| C47 | - | PASS | NEW | all import |

| Regression check | Result | Detail |
|---|---|---|
| G1 | PASS | 58 passed |
| G2 | PASS | 46 PASS of 47; new checks C38, C39, C40, C41, C42, C43, C44, C45, C46, C47 |
| G3 | PASS | identical |
| G4 | PASS | wide: false 0.000, min coverage 0.975; sweep: false 0.037, min coverage 0.975 |
| G5 | PASS | identical |
| G6 | PASS | identical |
| G7 | PASS | trace identical; 2400/2400 slots, gates {'no_dropped_slots': True, 'bit_exact': True, 'same_tracks_as_offline': True} |
| G8 | PASS | bit exact True; 9b 0.49 Gbit/s, 12b 0.60 Gbit/s, 14b 0.67 Gbit/s, 16b 1.76 Gbit/s |
| G9 | PASS | identical |
| G10 | PASS | no field removed or renamed |
| G11 | PASS | all modules and scripts import without the Tier 3 extras |
