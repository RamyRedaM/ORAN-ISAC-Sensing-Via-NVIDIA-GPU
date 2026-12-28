# DroneISAC: Low-Level Design

<table>
<tr><td><b>Document</b></td><td>DISAC-LLD-001, Low-Level Design</td></tr>
<tr><td><b>Issue</b></td><td>2.12, 28 December 2026</td></tr>
<tr><td><b>Status</b></td><td>Research prototype</td></tr>
<tr><td><b>Author</b></td><td>Ramy Reda (Master's research, Electrical Engineering, Electrical Communications)</td></tr>
<tr><td><b>Parent</b></td><td><a href="HLD.md">DISAC-HLD-001</a>. Link identifiers L1 to L12 are also used in <a href="REQUIREMENTS.md">REQUIREMENTS.md</a></td></tr>
</table>

| Issue | Date | Change |
|---|---|---|
| 1.0 | Nov 2026 | Site hardware, waveform, GPU pipeline, message schemas |
| 2.0 | Dec 2026 | Interface catalogue with L12 (E3). Uplink SRS pipeline. E3 replay trace format. SDK-aligned KPIs. Module map and verification matrix |
| 2.1 | Dec 2026 | Joint multistatic association in `localize.py`; optional Stone Soup trackers; tracker benchmark (v0.5.0) |
| 2.2 | Dec 2026 | Multi-UE SRS multistatic sensing (section 5.1), UE map, SDK observations exchange; three SRS detector fixes (v0.6.0) |
| 2.3 | Dec 2026 | Uplink SRS map on CuPy (`srs_gpu.py`); NeuralMTI optional stage, native and range-tiled (`neural_mti.py`) (v0.7.0) |
| 2.12 | Dec 2026 | v0.16.1: `identity.py`; section 5.7 and verification row |
| 2.11 | Dec 2026 | v0.16.0: `sapient.py`, `sapient_bsi335/`; section 5.6 and verification row |
| 2.10 | Dec 2026 | v0.15.0: `range_migration.py`, `migration` options and `fold_alts` in `srs_sensing`, joint folds in `srs_multistatic`; `tr38765.site_rates`; section 5.5 and verification rows |
| 2.9 | Dec 2026 | Tier 6 (v0.14.1): `ProcParams.weak_pfa` and weak candidates; `tr38765` neighbour sites and `combine_sites`; `sensing_scheduler.py`; `localize.pool_sectors`, `scenario.three_sector_site`; section 5.4 and verification rows |
| 2.8 | Dec 2026 | Tier 6 (v0.14.0): micro-Doppler-aware grouping (`srs_sensing.merge_lines`, step 7a, in `srs_sensing`, `srs_gpu`, `pusch_sensing`); multi-rotor rate fit in `micro_doppler_raw`; `tbd.py` and step 7b; TBD confirmation rule in `tracker.py`; section 5.3 and verification rows |
| 2.7 | Dec 2026 | Tier 5: `pusch_sensing.py` (PUSCH records, synthetic captures, DMRS-pair detector, `PuschMultiUeSensor`), `holoscan_fusion.py`; `e3_client.py` PUSCH H-estimate path, cuBB v1.0 header, flat indications, `srs_row_from_fh`; section 5.2 and the PUSCH rows of section 6 (v0.13.0) |
| 2.6 | Dec 2026 | Tier 4: `isac_channel.py`, `tr38765.py`, `measurement_levels.py`, `sensing_service.py`, `sensing_security.py`; optional hooks `Target.link_power_factor`, `ArrayCfg.spacing_v_wl`, `replay_three_site(report_transform=)` (v0.12.0) |
| 2.5 | Dec 2026 | Tier 3: `regression.py`, `camera.py`, `camera_fusion.py`, `micro_motion.py`, `classify_tracks.py`, `micro_doppler_raw.py`, `neural_mti_drone.py`; elevation in `srs_sensing`/`srs_gpu`, height mode and array layouts in `srs_multistatic`, `Tracker.update_only`, camera and classifier options in `dapp_core`, FH IQ rows in `e3_client` (v0.9.0 to v0.11.0) |
| 2.4 | Dec 2026 | dApp core and E3AP client (`dapp_core.py`, `e3_client.py`); O-RAN 7.2x U-plane parser (`oran_fh.py`); fuse-then-detect (`fuse_detect.py`); vertical-speed check in `localize.velocity_from_rates`; per-link rate updates in `tracker.py` (v0.8.0) |

---

## Contents

1. [Site hardware and interfaces](#1-site-hardware-and-interfaces)
2. [Sensing waveforms](#2-sensing-waveforms)
3. [Downlink GPU pipeline](#3-downlink-gpu-pipeline-m1-m2)
4. [Sensing session sequence](#4-sensing-session-sequence)
5. [Uplink SRS pipeline](#5-uplink-srs-pipeline-m3)
6. [E3 replay trace format](#6-e3-replay-trace-format)
7. [Message schemas](#7-message-schemas)
8. [Performance metrics](#8-performance-metrics)
9. [Timing and synchronisation budget](#9-timing-and-synchronisation-budget)
10. [Failure and degradation handling](#10-failure-and-degradation-handling)
11. [Software module map](#11-software-module-map)
12. [Verification matrix](#12-verification-matrix)

---

## 1. Site hardware and interfaces

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="diagrams/lld-site-hardware-dark.png"/><img src="diagrams/lld-site-hardware.png" alt="Site hardware and links" width="100%"/></picture></p>
<p align="center"><sub><b>Figure 1.</b> Site hardware and links L1 to L12. Source: <a href="diagrams/src/diagrams.py">diagrams.py</a></sub></p>

| Link | From to | Protocol / standard | Carries | Typical rate |
|---|---|---|---|---|
| L1 | Access RU to fronthaul switch | O-RAN 7.2x CUS + M-plane | DL/UL IQ, C-plane with sensing beam IDs | 10 to 100 Gbit/s |
| L2 | Sensing RU to fronthaul switch | O-RAN 7.2x, Tx disabled | UL IQ of the sensing REs, C-plane, M-plane | about 2.6 Gbit/s at 12-bit BFP |
| L3 | Fronthaul switch to DU | O-RAN 7.2x | Aggregated fronthaul | 25 to 100 Gbit/s |
| L4 | Switch mirror to edge GPU NIC | Port mirror, eCPRI | Copy of L2, C-plane + U-plane | as L2 |
| L5 | Grandmaster to switch and RUs | ITU-T G.8275.1 PTP + SyncE | Time and frequency | under 10 Mbit/s |
| L6 | DU to CU / 5G Core | F1, NG | Normal RAN traffic | as today |
| L7 | SenF-C to gNB | TS 23.137 procedures | Sensing operation configuration | kbit/s, event driven |
| L8 | SenF-C to edge GPU | Prototype JSON (section 7) | Beam sweep plan, micro-Doppler dwells | about 20 kbit/s |
| L9 | Edge GPU to SenF-P | Prototype JSON (section 7) | Sensing data reports, dwell features | about 0.2 Mbit/s per link |
| L10 | SenF to NEF to AF | SEN1, N33, SEN3 | Sensing results | about 0.15 Mbit/s per session |
| L11 | Between sites | n/a | Nothing beyond common GNSS/PTP time | 0 |
| L12 | DU (GPU L1) to edge GPU, **optional** | E3 shared memory / dApp, E3 replay trace for offline use | SRS IQ grid, channel estimates, per-UE SRS metrics | about 1 Gbit/s per cell (314,496 B x 400 SRS/s) |

## 2. Sensing waveforms

| Parameter | Downlink sensing RS (M1, M2) | Uplink SRS (M3, dataset numerology) |
|---|---|---|
| Band / carrier | n78, 3.5 GHz (other bands in [ROADMAP.md](ROADMAP.md)) | n48, 3.625 GHz |
| Bandwidth, SCS | 100 MHz (273 PRB), 30 kHz | 100 MHz (273 PRB), 30 kHz |
| Pattern | comb 2, 1638 REs per symbol | comb 2, C_SRS 61 (272 PRB), 1632 pilot tones, n_ID 40 |
| Occasions | 1 symbol per slot (2000 /s), 128 per CPI | every 2.5 ms (400 /s), 128 per CPI |
| CPI | 64 ms | 0.32 s |
| Range resolution | 1.5 m (monostatic) | 3.06 m of bistatic path (tone spacing 60 kHz) |
| Unambiguous range | 2.5 km | 5 km of path |
| Doppler | bin 15.6 Hz, ±1 kHz | bin 3.1 Hz, ±200 Hz |
| Velocity | 0.67 m/s resolution, 42.8 m/s max radial | 0.26 m/s rate resolution, ±16.6 m/s rate |
| Receive array | 8 x 4 sensing RU | 2 x 2 (0.145 m) or 1 x 4 |

## 3. Downlink GPU pipeline (M1, M2)

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="diagrams/lld-gpu-pipeline-dark.png"/><img src="diagrams/lld-gpu-pipeline.png" alt="GPU pipeline" width="100%"/></picture></p>
<p align="center"><sub><b>Figure 2.</b> Downlink GPU pipeline per link and per CPI. Source: <a href="diagrams/src/diagrams.py">diagrams.py</a></sub></p>

| Step | Array shape | GPU primitive | Function |
|---|---|---|---|
| Ingest | 32 x 128 x 1638 | elementwise (BFP decode, LS) | `fronthaul.fronthaul_tap` |
| Sync | 32 x 128 | IFFT + phase fit, ±800 ns capture | `processing.sync_correct` |
| Clutter removal | 32 x 128 x 1638 | mean removal, or Doppler band stop when `ProcParams.clutter_band_hz > 0` | `processing.periodogram` |
| Range IFFT | 32 x 128 x 2048 to 1640 | cuFFT batched C2C | `processing.periodogram` |
| Doppler FFT | 32 x 128 x 1640 | cuFFT batched C2C | `processing.periodogram` |
| Beam FFT | 8 x 4 x 128 x 1640 | cuFFT 2D | `processing.periodogram` |
| CFAR | 128 x 1640 | `cupyx.scipy.ndimage.uniform_filter1d` | `processing.spatial_detect` |
| DoA | per detection | zero-padded FFT + parabolic refinement | `processing.angle_from_snapshot` |

**Real-time budget.** One CPI every 64 ms per link. The CPU reference takes about 0.5 s per link per CPI.
The GPU target is under 20 ms per link, so one edge GPU serves three links with margin. Optimisation backlog:
- one cuFFT plan for all links
- CUDA Graphs for the fixed pipeline
- a fused MTI and window kernel
- one CUDA stream per link
- zero-copy ingest through DOCA GPUNetIO

## 4. Sensing session sequence

<p align="center"><img src="diagrams/lld-session-sequence.png" alt="Session sequence" width="85%"/></p>
<p align="center"><sub><b>Figure 3.</b> Sensing session sequence (TS 23.137 roles). Source: <a href="diagrams/lld-session-sequence.mmd">lld-session-sequence.mmd</a></sub></p>

## 5. Uplink SRS pipeline (M3)

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="diagrams/lld-srs-pipeline-dark.png"/><img src="diagrams/lld-srs-pipeline.png" alt="Uplink SRS pipeline" width="100%"/></picture></p>
<p align="center"><sub><b>Figure 4.</b> Uplink SRS bistatic pipeline. Source: <a href="diagrams/src/diagrams.py">diagrams.py</a></sub></p>

| Step | Operation | Default | Function |
|---|---|---|---|
| 1 | Read the slot record and slice the UE's SRS symbol from the `[A, n_sym, 3276]` fp16 grid | | `e3trace.E3Trace` |
| 2 | Despread: `H = Y[tones] * conj(x)`, with x the TS 38.211 Zadoff-Chu pilot | comb 2, C_SRS 61, n_ID 40 | `e3trace.srs_pilot`, `E3Trace.read_csi` |
| 3 | Find the direct path in each slot's delay profile (8x oversampled, sub-bin parabolic peak). Remove its delay (UE timing advance) and phase | phase per receive chain | `srs_sensing.align_to_direct_path` |
| 4 | Remove all slow-time components inside ±band around zero Doppler (band basis fitted by Hann-weighted least squares) | 0.78 Hz | `srs_sensing.doppler_band_stop` |
| 5 | Project out the strongest spatial signatures of the slow-time mean channel | rank 1 | `srs_sensing.spatial_null` |
| 6 | Delay IFFT (Hann, 2x oversampled), Doppler FFT (Hann, 2x), power summed over antennas | | `srs_sensing.range_doppler` |
| 7 | 2D CA-CFAR (training ±3.1 m/s and ±48.9 m, notch rows excluded), local maxima, grouping within 0.77 m/s and 6.1 m | Pfa 1e-10 | `srs_sensing.cfar`, `detect_cpis` |
| 7a | **v0.14.0:** micro-Doppler-aware grouping: a weaker peak within 1.6 m of a stronger kept peak's path whose antenna snapshot correlates at 0.8 or more becomes a line of it (rates and relative powers kept on the detection) | on | `srs_sensing.merge_lines` |
| 7b | **v0.14.0, optional:** track-before-detect on the CFAR-normalised map (section 5.3) | off | `tbd.LinkTbd` |
| 8 | Bartlett DoA on the unprojected cube. Flagged as ambiguous when spacing exceeds λ/2 | | `srs_sensing.bartlett_azimuth` |

**Why per-chain alignment (decision D8).** Each receive chain's phase drift multiplies every path on that chain.
A common-phase reference removes only the average drift, so the leftover spreads the static clutter across
every Doppler bin. The zero-Doppler band and the rank-1 null cannot remove that skirt. Referencing each chain
to its own direct path removes the drift exactly. The array signature of the direct path is then put back,
so angles are kept.

Synthetic result: UE-to-gNB SRS link, 2x2 array, 25 static scatterers, drone at 15 m/s,
chain drift 0.1 Hz/√s, 1280 slots. Run `python scripts/srs_trace_pipeline.py`; results are in
`results/srs_trace/synthetic_summary.json`.

| Setting | Pd | False alarms per CPI | Excess-path RMSE |
|---|---|---|---|
| A. No clutter suppression | 1.00 | 6.0 | 0.39 m |
| B. Slow-time mean removal | 1.00 | 3.2 | 0.39 m |
| C. Band ±0.78 Hz + spatial null rank 1 (SDK measured-data setting) | 1.00 | 1.5 | 0.51 m |
| D. C + per-chain direct-path alignment | **1.00** | **0.0** | **0.39 m** |

Numbers since v0.6.0, after three detector fixes (AUDIT.md bugs 9 to 11). Until v0.5.0 the CFAR extents
were read in the wrong order, which inflated false alarms in A to C (16.0, 10.6, 10.3).

<p align="center"><img src="../results/srs_trace/srs_rd_maps.png" alt="SRS range-Doppler maps" width="100%"/></p>
<p align="center"><sub><b>Figure 5.</b> Range-Doppler maps for settings A to D. The drone is at 48 m excess path and +12 m/s.</sub></p>

**Limits.** The chain-drift model is a simulation assumption: chains that share one LO drift together, and then
common-phase alignment is enough. Over long records, drift biases the angle by a few degrees, because the kept
array signature is a mean over the record. The cure is a short reference window, or the direct-path signature
predicted from the known UE position in `network.json`.

### 5.1 Multi-UE multistatic SRS (v0.6.0)

Several UEs transmit SRS to one gNB panel on their own symbols (Scene B: four phones on symbols 8 to 11). Each
UE-to-gNB pair is a bistatic link; `droneisac/srs_multistatic.py` fuses them.

| Step | Operation | Default | Function |
|---|---|---|---|
| 1 | Name each UE by IMSI through `ue_map.csv` (RNTIs change when a phone re-attaches) and tie it to its `network.json` node | | `e3trace.UeMap`, `E3Trace.read_csi(imsi=)` |
| 2 | Per link: steps 1 to 8 above, read in chunks of 8192 slots so a long run fits in memory; CPIs of all links put on one frame grid | 128-slot CPI every 0.32 s | `MultiUeSrsSensor.detect` |
| 3 | Per detection: points on its path ellipse at the height prior, along every grating-lobe candidate of its azimuth | height 1.0 m (0.75 m for cars) | `_ellipse_points`, `_az_candidates` |
| 4 | Hypotheses: every set of at most one detection per link whose candidates lie within 6 m of each other | | `fuse_frame` |
| 5 | Each hypothesis solved by Gauss-Newton on the path sums and the height prior; scored on path residuals (σ 1 m), the nearest azimuth candidate (σ 6°, capped at 3σ) and the fit of the path rates to one 2-D velocity (σ 0.35 m/s) | gain 11.34 per member | `_solve`, `_member_cost`, `_velocity` |
| 6 | Best set of disjoint hypotheses by exact weighted cover, as in the downlink fusion; groups of at least 2 links kept; positions closer than 2 m merged | | `localize._best_partition`, `_merge` |
| 7 | Kalman tracker: birth only from 3 or more links, immediately confirmed when 3 or more links agree | accel 2 m/s², vertical 0.3 m/s² | `tracker.Tracker(confirm_links=3, birth_min_links=3)` |

**Exchange with the NVIDIA SDK.** `export_observations` writes this chain's per-link detections as an
`aerial-isac-detection-results/4` file, so the SDK's `score` and `track` read them as their own, and
`import_observations` reads the SDK's detections into this fusion. `scripts/scene_b_benchmark.py` crosses the two
detectors and the two trackers on synthetic Scene B captures, scored by the SDK's `score_tracks`;
`scripts/dataset_benchmark.py` runs the chain on the measured runs.

### 5.2 Uplink sensing from PUSCH channel estimates (v0.13.0)

The gNB estimates each scheduled UE's channel on the PUSCH DMRS symbols to decode its data; `droneisac/pusch_sensing.py`
senses from those estimates as NVIDIA's E3 agent carries them (Aerial Sense level 2).

| Step | Operation | Default | Function |
|---|---|---|---|
| 1 | Per uplink slot, the agent's H-estimate row: every scheduled UE's `[n_dmrs, n_subcarrier, n_bs_ants, n_layers]` float32 complex block at `h_offset` (samples), announced by the `h_estimates` reference (buffer half, row, byte offset) | DMRS on symbols 2 and 11 (`dmrs_symb_pos` 0x0804) | `E3Client.pusch_slots`, `PuschTrace`, `collect_hest` |
| 2 | One UE's estimates on its DMRS subcarriers (type 1, every other subcarrier: independent noise, 60 kHz spacing), one sequence per DMRS position, at the UE's scheduling rate | most common allocation kept | `collect_hest` |
| 3 | Each sequence through the SRS chain: direct-path alignment per chain, zero-Doppler band stop, spatial null, range-Doppler map | as section 5 | `detect_pusch` |
| 4 | Maps of the DMRS positions summed; CFAR, peaks, grouping as section 5 | | `detect_pusch` |
| 5 | Doppler unfolding: phase of `sum conj(X_a) X_b` at the peak over the 0.32 ms between the two DMRS snapshots, unambiguous to +-1.5 kHz, picks the alias of the folded Doppler | up to 4 windows each side | `unfold_rate` |
| 6 | Joint fusion and tracking as section 5.1 | 0.32 s CPI, 0.16 s hop | `PuschMultiUeSensor` |

Scheduling sets the trade-off (`scripts/pusch_study.py`, synthetic Scene B): UEs in turn with the whole band
(98 MHz, 200 snapshots per second per UE) tracked as well as SRS every uplink slot (1.00, no false tracks, 0.25 m);
the band split four ways (24.5 MHz, 800 snapshots per second) gives 6 m range cells and tracks less (0.80).

### 5.3 Micro-Doppler grouping, rotor rate and track-before-detect (v0.14.0)

**Grouping (step 7a, Tier 6 item 6.1).** After CFAR and the 0.77 m/s by 6.1 m grouping, the kept peaks are visited
strongest first. A peak whose path is within `md_path_m` (1.6 m) of an earlier host and whose antenna snapshot (cube
before the null) has a normalised correlation `|a^H b| / (|a| |b|)` of at least `md_corr_min` (0.8) with the host's
is a micro-Doppler line of that host: it is reported in `SrsDetection.md_rates_mps` and `md_rel_db` instead of as a
detection. Real targets on one path but in different directions stay apart. `md_path_m=None` restores v0.13.0.

**Rotor rate (Tier 6 item 6.3).** `micro_doppler_raw.fit_rotor_rate`: (1) body Doppler as the strongest single tone
over all samples of all slots (`body_tone`, +-1 kHz, 0.5 Hz steps), removed once; (2) for each rate on a 0.5 Hz grid
(20 to 250 rev/s) and tip Doppler (300 to 3600 Hz), least-squares projection on `n_phase` (12) columns
`sum_b exp(j (D/f) cos(2 pi f t + phi + 2 pi b / n_blades))` plus a constant; (3) octave check: 2, 3 and 4 times
the best rate replace it when their residual is within `octave_tol` (1.1) of the best; (4) refinement at a fifth of
the grid step. The rotor flag (off-body band test) is unchanged.

**Track-before-detect (step 7b, Tier 6 item 6.5).** `tbd.LinkTbd` keeps a score map per link:
`S_k = min(z_k, z_cap) + gamma * T(S_{k-1})`, where `T` takes the maximum over `+-a_max dt` in rate and `+-1` cell in
path and shifts each rate row by `rate * dt` along the path axis (rate is the derivative of the excess path).
Defaults: gamma 0.8, a_max 6 m/s^2, z_cap 10, z_min 3, warm-up 3 CPIs, at most 3 declarations per map. Cells within
3 m of a CFAR detection's or line's path at any rate, and within 7.5 m and 1.6 m/s of one, are blanked before the
recursion and never declared. The threshold gives `pfa_map` (0.02) declarations per map on noise maps made by the
detector itself (`sampler`): white noise streamed with the data's CPI length and hop through the same band stop,
FFTs and CFAR, with the antenna number matched to the data's normalised variance over the first 8 CPIs; cached per
geometry. Declarations are `SrsDetection(tbd=True)`, exempt from `min_snr_db`; a fused measurement containing one
carries `tbd`, and `Tracker` then confirms the track only by M-of-N hits, not by link count. Off by default
(`MultiUeConfig.tbd`).

### 5.4 Fusion across sites, sensing scheduler, sector pooling (v0.14.1)

**Weak candidates.** `ProcParams.weak_pfa` (None by default) adds a second CA-CFAR level in `spatial_detect`: peaks
above `alpha(weak_pfa) * mu`, outside the strong regions dilated by 2 cells, become `point` detections with
`weak=True` and `cfar_margin_db` (dB to the strong threshold, negative). `merge_link_detections` merges the strong
detections exactly as before, then appends each weak one not inside a kept cell.

**Neighbour sites (`tr38765`).** `Profile.neighbor_sites` 3 (at 30, 150, 270 degrees) or 6, at the inter-site
distance, each one 8 x 4 sector with its boresight on the centre site, `site=f"site{k}"`. `run_drop` groups links by
site, runs `fuse(multistatic=False)` and `pool_sectors` per site, strong and weak separately, then `combine_sites`.

**`combine_sites(site_meas, p)`.** `centre`: the centre site's strong detections. Neighbour detections (and the
centre's weak ones) count only inside the centre hexagon enlarged by `cell_margin_m` (30 m). `hard`: plus every
neighbour strong detection farther than `soft_gate_m` (30 m) from a kept one. `hybrid`: candidates farther than 30 m
from the centre's detections, strongest first, grouped across distinct sites within 30 m; a group is declared if it
has `soft_min_sites` (2) sites and `10 log10(sum 10^(snr/10))` of at least `soft_sum_db` (14 dB), or is one strong
neighbour detection with `snr_db >= solo_snr_db` (25 dB); position = SNR-weighted mean; `soft_sites` lists the
sites. Thresholds tuned on the last CPI of seeds 0 and 1, checked on seed 2.

**Scheduler (`sensing_scheduler`).** `CostModel.resource_share(N, T) = N t_slot s_occ / 14 / T`;
`throughput_lost_bps = share * B * eta * dl_share` (100 MHz, 5 bit/s/Hz assumed, DDDSU 0.743). `plan(measured)`: per
TS 22.137 refresh period T, CPIs with `N t_slot <= T` shortest first; the first with missed detection at most 5 %,
else the lowest. `doppler_floor_mps(N) = (notch_bins + 1) lambda / (2 N t_slot)`.

**Sector pooling.** `localize.pool_sectors(meas, blind_rate)`: rank Doppler detections first, then by `amp2_re`; drop
a copy within 3 m of range and 2 m/s of path rate (modulo the blind rate) of a kept one, and a no-Doppler detection
within 12 m of a moving one. `scenario.three_sector_site(site, pos)` builds the three nodes.

### 5.5 Range migration search and 3-D velocity (v0.15.0)

**Search** (`range_migration.detect_migrating`, called by `detect_cpis` and `detect_pusch` when `migration="search"`):

1. Window in slow time, then keystone per Doppler fold `m` (chirp-z resampling about the CPI centre). The window comes
   first: an unwindowed CPI leaves interpolation errors that appear as false echoes at half the slot rate.
2. Path accelerations `a` in steps of `2 lambda / T^2` up to 60 m/s^2; range-Doppler map and CFAR per `(m, a)`.
   Rates beyond 35 m/s are discarded. For PUSCH the DMRS phase must point to the same fold.
3. Candidates strongest first. The echoes already picked are fitted per antenna by least squares; a candidate is kept
   if at least 50 % of its power is not explained by them and that part passes the CFAR threshold. The pick is refined
   by one parabolic step in path, rate and acceleration.
4. The picks are subtracted from the CSI and steps 1 to 3 run once more (share threshold 25 %).
5. `fold_alts` lists the other folds with their power relative to the pick (SRS only).

**Joint folds** (`MultiUeSrsSensor._joint_folds`): for three or more links, the combination of folds with the lowest rate
residual against one velocity, plus 2 per dB that a link found its fold weaker; folds more than 3 dB weaker are left out.

**3-D velocity** (`tr38765.site_rates`): the nearest detection of each site within 15 m of a fused measurement adds
`(site, gradient, path rate)` to it; the tracker applies them with `rate_update="per_link"`.

### 5.6 SAPIENT output (v0.16.0)

**Messages** (`sapient.SapientNode`): the descriptor set of Dstl's definitions is loaded into its own descriptor pool, so no
generated code is needed and another copy of the definitions in the process does not clash. Ids: node, a version 4 style UUID
derived from its name (stable across restarts); objects and reports, ULIDs. All reports of a frame carry one timestamp, track
time plus the epoch. Positions: local east-north-up to WGS84 through Earth-centred coordinates; errors in degrees.

**Session** (`sapient.SapientClient`, TCP client, 32-bit little endian length prefix): registration, wait up to 30 s for the
acknowledgement, status "new", then detections; status at the registered interval; tasks answered in a background thread;
"goodbye" and 0.5 s of reading before the connection closes. After a re-registration the next status counts as new.

**Checks** (`sapient.check`): mandatory fields, choices, UUID and ULID formats from the annotations in the proto files, plus the
rules of the test harness's source that apply to registration, status, detection and task acknowledgement.

### 5.7 Identity check (v0.16.1)

**Feeds.** `RemoteIdReceiver` decodes Basic ID and Location messages, single or packed; the time stamp (tenths of a second after the
hour) is resolved to the hour nearest to reception. Network identities enter as `IdentityReport` with `source="network"`.

**Matching** (`IdentityChecker.update`, once per track frame). For each id the last 5 reports are compared with the track at the
reports' own times. The mean residual in position and velocity, weighted by the declared accuracy (95 % bounds turned into one
sigma) and the track's error, gives a squared distance; averaging is not assumed to shrink errors, because GNSS errors last longer
than the window. Pairs above 22 are excluded. The Hungarian method assigns ids to tracks; a pairing counts only if the next best
assignment is at least 6 worse, else the track stays pending. Remote ID is settled first; network ids follow it where they fit.

**Alerts** must hold for 1 s: a claim inside coverage with no track near it, one id at two distant places, a second id on a matched
track; a report more than 3 s old at reception is a replay at once. For a claim without a track, an undeclared track that moves at
the same velocity up to 500 m away is named as the likely sender, as a hint.

## 6. E3 replay trace format

This format is implemented byte for byte in `droneisac/e3trace.py`, following [R6]. All fields are
little-endian and packed.

| Structure | Size | Fields (in wire order) |
|---|---|---|
| FileHeader | 16 B | `magic` = "E3RT", `version` = 0x010200, `shm_layout_version`, reserved |
| RecordHeader | 8 B | `tag` (1 PUSCH, 2 SRS), reserved, `payload_len` |
| PuschSlotHeader | 34 B | `timestamp_ns`, `timestamp_tai_ns`, `sfn`, `slot`, `cell_id`, `n_rx_ant`, `n_rx_ant_srs`, `n_cells`, `n_bs_ants`, reserved, `n_ue`, `n_prb_ul_bwp` (v0.13.0) |
| PuschUeMetrics | 73 B | `rnti`, ..., `rb_start`, `rb_size`, ..., `n_layers`, ..., `h_offset`, `h_size` (samples), `n_subcarriers`, `n_dmrs_estimates`, `dmrs_symb_pos`, `timing_advance`, `cfo_hz`, ... (31 fields). Body: slot header, UE metrics, `fh` blob, `hest` blob (v0.13.0) |
| SrsSlotHeader | 32 B | `timestamp_ns`, `timestamp_tai_ns`, `sfn`, `slot`, `cell_id`, `n_cells`, `n_rx_ant_srs`, `srs_cell_start_sym`, `srs_cell_n_srs_sym`, `n_srs_ue`, `n_prb_ul_bwp` |
| SrsUeMetrics | 74 B | `rnti`, `wideband_snr`, ..., `toa_us`, `comb_size`, `comb_offset`, `start_sym`, `cyclic_shift`, ..., `sequence_id`, `config_idx`, ... (34 fields) |
| Blob | 4 B + len | IQ grid `[n_rx, n_sym, 3276]`, fp16 interleaved I/Q, subcarrier fastest. Then per UE: `srs_hest`, `srs_rb_snr` (len 0 = absent) |

| Operation | API |
|---|---|
| Open and index a trace (memory-mapped) | `E3Trace(path)`, `len(tr)`, `tr.rntis()` |
| One UE's comb CSI `[antenna, slot, tone]` | `tr.read_csi(rnti, start, stop)` returns `H, t_s, toa_us, ue_cfg` |
| Export simulated CSI for E3 agent replay | `write_trace(path, H, slot_rate_hz=400, n_sym_buf=6)` |
| Run geometry and ground truth | `load_network("network.json")`, `load_targets("targets.json")` |

A dataset record holds 4 antennas x 6 symbols x 3276 subcarriers = 314,496 bytes of IQ. Audit check C26
confirms the writer produces exactly this size, and that the fp16 round-trip error is 2e-4.

## 7. Message schemas

These are the wire formats of the prototype (JSON). A production system would carry them on the TS 23.137
service operations.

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

// SrsDetection (uplink SRS chain, per CPI)
{"t_s": 0.16, "excess_path_m": 68.3, "rate_mps": -15.6, "snr_db": 21.3, "az_deg": -57.3, "az_ambiguous": false}

// SensingResult (SenF-P -> NEF / trusted AF)
{"session_id": "S1", "t": 4.03, "objects": [{"object_id": 7, "position_m": [281.2, 299.4, 60.3],
  "velocity_mps": [0.1, -0.2, 0.0], "class": "multirotor", "class_confidence": 0.82,
  "position_sigma_m": 2.1, "links": ["C->A-sense", "C->C-sense"]}],
 "fulfilment": {"accuracy_met": true, "objects": 8}}
```

## 8. Performance metrics

The metric definitions follow the aerial-isac-sdk ([R8]), so DroneISAC numbers can be compared directly with
NVIDIA's published OTA results. They are implemented in `droneisac/metrics.py`.

| KPI | Definition | Function |
|---|---|---|
| `target_tracked` | Share of target-frames with an assigned estimate (Hungarian, horizontal gate 3 m) | `score_tracks` |
| `false_per_frame` | Unassigned estimates per frame (ghosts and duplicates) | `score_tracks` |
| `frames_with_false_track`, `false_track_share` | How often a frame has a false track; share of reports that are false | `score_tracks` |
| `horizontal_rmse_m`, `within_1m`, `vertical_rmse_m` | Errors of assigned estimates only | `score_tracks` |
| `gospa_m` | GOSPA per frame (p = 2, c = 3 m, α = 2), averaged | `score_tracks` |
| `detection_probability`, `false_alarms_per_cpi` | Detection matched when excess path is within 3 m and rate within 1 m/s | `score_detections` |

The project's earlier coverage metric used a 30 m gate. That metric is kept in the demo summaries for
continuity. The 3 m SDK metric is stricter, and it is the one to quote when comparing with other systems.

## 9. Timing and synchronisation budget

| Item | Requirement | Reason |
|---|---|---|
| Monostatic (same site) | Shared clock, nothing more | Tx and Rx RU on the same grandmaster |
| Bistatic time error before correction | Under 50 ns target, about 100 ns tolerated (±800 ns capture) | 1 ns = 0.3 m of path. Corrected on the direct path to about 0.1 ns in simulation |
| Bistatic CFO before correction | Under 10 Hz | Corrected on the direct path to under 0.01 Hz in simulation |
| Uplink SRS | No network timing requirement | Timing advance and UE oscillator phase are removed per slot on the direct path |
| Direct path | Line of sight between illuminator and receiver | Needed for correction. Otherwise use a reference reflector or a tighter PTP class |

## 10. Failure and degradation handling

| Condition | Detection | Behaviour |
|---|---|---|
| Bistatic link lost or no direct path | Sync peak not found | SenF-P continues with the remaining links. Monostatic keeps coverage |
| Sensing RU saturation or AGC clipping | Fronthaul peak-to-RMS check | Raise back-off. Report degraded quality in `fulfilment` |
| GPU overrun (CPI not done in 64 ms) | Stage timers | Drop to wide beam, skip dwells, keep detection |
| Accuracy not met | `position_sigma_m` above the request | Flag in `fulfilment`. SenF-C may add links or dwells |
| SRS UE leaves or changes RNTI | UE missing from slot records | Close the CPI. Re-key via `ue_map.csv` (IMSI) |
| Corrupt or foreign trace | Magic, version or length check | Reject the file with a clear error |

## 11. Software module map

| Module | Responsibility |
|---|---|
| `backend.py` | CuPy/NumPy switch, GPU detection, `DRONEISAC_GPU=0` forces the CPU |
| `config.py` | NR numerology, arrays, nodes, links, transmit beams |
| `targets.py` | Material-aware target models, 8-type library, trajectories |
| `channel.py` | Clutter, wind, multipath, CPI and burst simulation |
| `fronthaul.py` | O-RAN BFP compression tap, transport budget |
| `processing.py` | Downlink Stage 1 and Stage 2 |
| `srs_sensing.py` | Uplink SRS chain and synthetic SRS scene. **v0.14.0:** `merge_lines` (micro-Doppler grouping, also used by `srs_gpu` and `pusch_sensing`), optional `tbd` state in `detect_cpis` |
| `e3trace.py` | **New.** E3 replay trace reader/writer, SRS pilot, `network.json` and `targets.json` loaders |
| `metrics.py` | **New.** SDK-aligned detection and track KPIs |
| `srs_gpu.py` | **v0.7.0:** uplink SRS map (alignment, band, null, map, CFAR) on NumPy or CuPy, batched over UEs or CPIs |
| `isac_channel.py` | **v0.12.0:** Rel-19 ISAC target channel, large scale: UMa-AV LOS probability, path loss and shadow fading per leg (TR 36.777 Annex B), RCS model 1; applied as a power factor on the free-space radar equation, only for targets that carry it |
| `tr38765.py` | **v0.12.0:** TR 38.765 Annex A profile, drops on the centre site, three-sector monostatic run with a learned clutter map, sector merge, Hungarian association, scorecard with the TR 38.765 metric definitions |
| `measurement_levels.py` | **v0.12.0:** Level C1 (delay 2^k Tc, Doppler as radial velocity in 1 km/h, angles 0.1 deg, power 0.5 dB) and Level D (TS 23.032 position and velocity) encode, decode and bit counts |
| `sensing_service.py` | **v0.12.0:** TS 23.137 procedures over SenF-C and the NEF: request, selection by coverage / capability / load, Sensing Measurement ID, modify, release, fulfilment, exposure |
| `sensing_security.py` | **v0.12.0:** HMAC-SHA256 bearer tokens (scope, area, expiry), AES-256-GCM sealed reports with counters, exclusion zones, result retention |
| `regression.py` | **v0.9.0:** replay of recorded three-site reports through fusion and tracking (golden check G3); snapshot and diff of the frozen interfaces (G10) |
| `camera.py`, `camera_fusion.py` | **v0.9.0:** dataset camera files, clock lookup, ground homography (DLT and RANSAC) with pixel-noise covariance, synthetic pinhole camera; Hungarian association, modes `off`, `label`, `fused` |
| `micro_motion.py` | **v0.10.0:** moving parts per class (limbs, car body and wheels, robot wheels, rotor blades, propeller, wings) for synthetic captures |
| `classify_tracks.py` | **v0.10.0:** track features (kinematics, height, per-UE Doppler column), calibrated random forest with an `unknown` answer |
| `micro_doppler_raw.py` | **v0.14.0:** body tone over the window, multi-rotor dictionary rate fit with octave check (`fit_rotor_rate`). **v0.10.0:** per-symbol samples in uplink slots, body removal, rotor flag (relative to body and floor) |
| `sensing_scheduler.py` | **v0.14.1:** cost model, TS 22.137 refresh rates, `plan`, `tradeoff`, Doppler floor (section 5.4) |
| `range_migration.py` | **v0.15.0:** keystone, acceleration bank, energy test, subtraction (section 5.5); optional |
| `sapient.py` | **v0.16.0:** SAPIENT node, client, message checks, field map (section 5.6); optional |
| `identity.py` | **v0.16.1:** Remote ID decoder, identity check, alerts (section 5.7); optional |
| `tbd.py` | **v0.14.0:** track-before-detect per link: score recursion along rate-consistent paths, noise-map calibration, CFAR blanking (section 5.3) |
| `neural_mti_drone.py` | **v0.11.0:** library drones as SDK point targets per rigid part, run planning, checkpoint SHA-256 check, Hugging Face loader, model card |
| `dapp_core.py` | **v0.8.0:** `SrsDappCore`: slot-by-slot ingest of the E3 SRS row (fp16 IQ, UE table, ToA), per-UE despreading, CPI clock, batched maps and detections, UE-link fusion and tracking; `replay_trace` emulates the E3 replay |
| `pusch_sensing.py` | **v0.13.0:** PUSCH records of the E3 trace (writer, reader, per-UE slices), synthetic Scene B PUSCH captures (FDMA, TDMA), DMRS-pair detector with Doppler unfolding, `PuschMultiUeSensor` |
| `holoscan_fusion.py` | **v0.13.0:** slot source, sensing with late camera fusion and frame sink as plain stages and as Holoscan operators; `run_local` without Holoscan |
| `e3_client.py` | **v0.13.0:** PUSCH H-estimate rows (`pusch_slots`, `PUSCH_STREAMS`); the cuBB v1.0 header (version 1, 64 B) that OpenAirInterface writes; flat L1-KPM indications; `srs_row_from_fh`. **v0.8.0:** E3AP client for NVIDIA's E3 agent: setup (REQ/REP 5555), subscription (PUB/SUB 5557/5556, NVIDIA KPM ran function 2, telemetry ID = stream bit + 1), SRS IQ rows copied from `/e3_ran_buffers` (200-byte header, then FH, PUSCH, H-est, SRS-IQ halves) |
| `oran_fh.py` | **v0.8.0:** O-RAN 7.2x U-plane: packet generator, field-by-field reference parser, batched parser (NumPy or CuPy, three-byte window bit unpack), BFP per PRB, grid assembly, SRS extraction, pcap I/O, CPU receive path, DOCA GPUNetIO contract |
| `fuse_detect.py` | **v0.8.0:** fuse-then-detect on a position grid: robust z-score per link along range, trimmed-mean fusion, k_min links, successive cancellation, path-sum refinement, velocity-consistency ghost filter |
| `neural_mti.py` | **v0.7.0:** NVIDIA NeuralMTI v0.1.0 as an optional stage on 40-slot CPIs (128 x 4096 FFT): `native` (0 to 129 m) or `tiled` (overlapping 107-bin tiles, own history per tile) |
| `srs_multistatic.py` | **v0.6.0:** multi-UE uplink SRS: synthetic Scene B captures, joint association across UE links, SDK observations exchange |
| `localize.py` | Multistatic fusion. **v0.8.0:** a fused velocity whose vertical speed exceeds 8 m/s is rejected (one wrong link rate, typically a rotor line while the body sits in the MTI notch, lands mostly in v_z). **v0.5.0:** joint association: every pairing of at most one detection per link is refined and scored on path-sum and angle residuals; the highest-scoring disjoint set is solved exactly per connected component |
| `tracker.py`, `stonesoup_trackers.py` | Built-in GNN Kalman tracker (**v0.14.0:** a measurement with TBD detections confirms only by M-of-N hits; **v0.8.0:** optional `rate_update="per_link"` or `"hybrid"`: each link's path rate as a gated scalar measurement); optional Stone Soup JPDA and GM-PHD on the same measurements |
| `classify.py` | Micro-Doppler classification |
| `senf.py` | TS 23.137 functions and message bus |

## 12. Verification matrix

| Requirement | Verified by |
|---|---|
| E3 trace layout matches `replay_format.hpp` (16, 8, 32, 74 B structs) | `tests/test_e3trace.py::test_struct_sizes_match_replay_format` |
| Dataset IQ blob size and fp16 round trip | Audit C26, `test_trace_roundtrip` |
| SRS pilot numerology (1632 tones, comb 2) | `test_srs_pilot_matches_dataset_numerology` |
| Band stop removes in-band and keeps out-of-band Doppler | `test_band_stop_and_spatial_null` |
| Uplink SRS detection with phase drift | Audit C27, `test_synthetic_srs_link_detects_drone` |
| KPI definitions (3 m gate, false per frame) | Audit C28, `test_score_tracks_sdk_definitions` |
| Downlink chain, fusion, tracking, classifier | Audit C01 to C25 ([AUDIT.md](AUDIT.md)) |
| Doppler unfolding and full range window | Audit C13, C23, C29, `test_range_window_covers_unambiguous_path` |
| Multistatic association: no ghosts between closely spaced drones | Audit C24, C30, `tests/test_association.py` |
| Multi-UE trace, UE map, SDK reader interop | Audit C31, `test_multi_ue_roundtrip`, `test_ue_map_follows_reattach` |
| SRS map on the GPU backend | Audit C33, `tests/test_srs_gpu.py` |
| NeuralMTI stage plumbing | `tests/test_neural_mti.py` (SDK installed) |
| Multi-UE SRS multistatic tracking | Audit C32, `test_scene_b_tracking_and_sdk_exchange`, `scripts/scene_b_benchmark.py` |
| PUSCH trace layout (34 and 73 B), round trip, agent row cap | Audit C54, `tests/test_tier5.py` |
| PUSCH Doppler unfolding | Audit C55, `test_unfold_picks_the_right_alias`, `test_pusch_link_detects_the_fast_car_with_its_true_rate` |
| PUSCH H estimates through NVIDIA's E3 agent | Audit C56, end-to-end chain E13, `scripts/pusch_e3_test.py` |
| OAI shared-memory layout and grid-to-SRS path | Audit C57, `test_client_reads_the_v1_header_that_oai_writes`, `test_srs_row_from_fh_slices_the_srs_symbols` |
| Holoscan camera fusion stages | Audit C58, `test_holoscan_stages_equal_the_dapp_replay`; on a GPU host `scripts/tier5_gpu_kit.py --steps holoscan` |
| Rotor lines merged into their target (no ghost tracks) | Audit C59, end-to-end chain E8, `test_lines_from_one_direction_merge_and_other_directions_stay`, `test_merge_and_floor_remove_rotor_ghosts_and_keep_the_targets` |
| Rotor rate from per-symbol samples | Audit C60, end-to-end chain E9, `test_rotor_rate_resolves_the_400_hz_mirror_pair`, `scripts/micro_doppler_study.py` |
| Track-before-detect | Audit C61, `test_tbd_*` in `tests/test_tier6.py`, `scripts/tbd_study.py` |
| Fusion across sites (TR 38.765) | Audit C62, `test_fusion_modes`, `test_hybrid_needs_two_sites_for_a_weak_or_modest_neighbour`, `scripts/site_fusion_study.py` |
| Sensing scheduler | Audit C63, `test_cost_model`, `test_plan_picks_the_shortest_cpi_that_meets_the_target`, `scripts/scheduler_study.py` |
| Sector pooling | Audit C64, `test_pool_sectors_keeps_one_copy_per_target`, `scripts/sector_sweep.py` |
| Long range and high altitude | Audit C65, `scripts/long_range_study.py` |
| Range migration search, joint folds | Audit C66, C67, `tests/test_v0150.py`, `scripts/migration_study.py` |
| 3-D velocity from several sites | Audit C68, `scripts/site_fusion_study.py --velocity sites` |
| SAPIENT output | Audit C69, C70, `tests/test_sapient.py`, `scripts/sapient_test.py` |
| Identity check | Audit C71, C72, `tests/test_identity.py`, `scripts/identity_study.py` |
