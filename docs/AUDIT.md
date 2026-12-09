# Functional Audit

**Date:** 9 December 2026 · **Backend:** CPU (NumPy); no NVIDIA GPU in the audit environment
**Reproduce:** `python scripts/audit.py` (37 checks, exit code 1 on any failure) and the script runs below.

Every module was checked against ground truth (known target position, speed, angle, timing offset) and every
script was run end to end. PASS = works as specified, WARN = works but reaches a documented limit, FAIL = bug.

## 1. Result after fixes

**37 PASS · 0 WARN · 0 FAIL** (checks C01 to C25 before fixes: 17 PASS · 1 WARN · 5 FAIL; C26 to C28 added in v0.3.0; C13 and C23 fixed and C29 added in v0.4.0; C24 fixed and C30 added in v0.5.0; C31 and C32 added in v0.6.0; C33 in v0.7.0; C34 to C37 in v0.8.0)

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

## 5. GPU compatibility review (static)

All arrays in the heavy path are created with `xp` (CuPy or NumPy); host transfers happen only through
`backend.to_cpu` for small arrays (detection snapshots, maps for plotting). Random numbers use
`backend.randn`; CFAR uses `cupyx.scipy.ndimage`. No NumPy-only call on a device array was found. This
review cannot replace a run on a GPU: `scripts/gpu_check.py` compares CPU and GPU results on the same data.
