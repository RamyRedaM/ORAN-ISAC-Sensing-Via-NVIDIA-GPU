# Limitations and Validation Status

This page lists, without softening, what the current version does not yet prove. Every number in the
README and the design documents is a simulation result or a design target until it is confirmed in
hardware.

## 1. Why every result so far comes from the CPU and not the GPU

* **No NVIDIA GPU in the development environment.** The code was written and run in a cloud Linux
  workspace that has no NVIDIA GPU, no CUDA driver and no `nvidia-smi`. CuPy needs a CUDA device, so it
  cannot run there.
* **The code chooses the backend at start-up.** `droneisac/backend.py` tries CuPy and falls back to NumPy
  when no CUDA device is found. Every published run therefore used the NumPy (CPU) path.
* **The GPU path is written but not executed.** All heavy steps go through `xp` (CuPy or NumPy) and
  `cupyx.scipy.ndimage`, so the same code should run on a GPU. It has not been tested there, so:
  * small CuPy / NumPy differences (advanced indexing, random-number API, `ndimage` modes) may need fixes;
  * no GPU timing exists yet. The real-time claim is a target, not a measurement.
* **CPU speed today:** about 0.7 to 0.8 s of processing per link per CPI, against a real-time budget of 64 ms per
  CPI. Real time needs roughly a 10 to 15 times speed-up per link. The GPU target is under 20 ms per link.
* **What it takes:** follow [GPU_SETUP.md](GPU_SETUP.md) on a DGX Spark, GH200 or any CUDA GPU (driver 580+,
  `pip install "cupy-cuda13x[ctk]"`), then run `python scripts/gpu_check.py`. It compares the GPU path with the
  CPU path on the same data and reports the speed-up. This is work package WP1 / phase P1 of the roadmap.

## 2. Data

* **Simulation only.** No real radio data has been processed. The public NVIDIA SRS dataset and own
  recordings are planned for phase P1.
* **Small scenarios.** Three sites, eight targets and 8 s per run; statistics such as RMSE and coverage come
  from one run per configuration.

## 3. Physical models

* **Target RCS and materials:** engineering estimates. Dielectric parts use half-space and thin-sheet
  reflectivity formulas; no full-wave or anechoic RCS data yet.
* **Micro-Doppler:** blades and motor bells are point scatterers; blade flash and motor-bell features are
  simplified.
* **Narrow-band target model:** the whole target sits in one range bin for the subcarrier phase.
* **Propagation:** free-space radar equation, no multipath, flat-earth clutter, simple foliage motion; not
  yet calibrated against the 3GPP TR 38.901 Rel-19 ISAC channel model.
* **Birds and cars:** simple models used only as confusers.

## 4. Hardware assumptions not yet proven

* **Monostatic isolation:** 95 dB between the access RU and the co-sited sensing RU is assumed.
* **Sensing RU:** 32 receive elements (8 x 4), noise figure 5 dB, fixed gain within each 64 ms CPI.
* **Bistatic reception:** in a synchronised TDD network, the receiving site transmits its own downlink at
  the same time. The simulator assumes it can still receive, which in practice needs sensing slots with that
  site muted, uplink-slot sensing or UE illuminators.
* **Direct path:** bistatic timing and CFO correction need line of sight between the illuminator and the
  sensing RU.
* **Fronthaul:** block floating point over 6-RE blocks, ideal AGC, no packet loss or jitter.

## 5. Processing and algorithms

* **Classifier:** trained and tested on the same simulator (95 % 4-class, 97 % drone vs non-drone); it
  will be lower on real data. The fast PLA quad is still classified as fixed wing.
* **Tracker:** constant-velocity Kalman filter with global nearest neighbour; JPDA and GM-PHD (Stone Soup) are
  available for comparison. No IMM or track-before-detect yet.
* **Closely spaced targets:** multistatic detections are associated jointly across links (all pairings scored,
  best disjoint set kept). Three drones 17 m apart give no false tracks (audit C24, C30). Spacing below about
  10 m, and more targets than the links can separate in range and angle, are not yet tested.
* **Doppler ambiguity:** resolved from the range walk inside each CPI (audit C13, C29). It needs about 15 dB SNR;
  weaker fast targets keep an aliased speed until the tracker confirms them.
* **Range window:** the full comb-2 unambiguous range is processed (2.5 km monostatic, 5 km bistatic path).
  Longer ranges need a denser sensing comb or a second waveform.
* **Detection thresholds:** CFAR factors are set by analysis, not tuned on recorded clutter.
* **Beam sweep:** one search pattern and one dwell policy; not optimised.

## 6. Architecture layer

* **TS 23.137 roles are modelled functionally.** Message content follows the roles in the specification but is
  not a bit-exact implementation of any 3GPP protocol.
* **SenF-C / SenF-P interface:** not standardised; the prototype uses its own JSON messages.
* **Transport:** an in-process bus measures message sizes; no real network, security or authentication.
* **NEF:** area filtering and coarsening only; no full authorisation or charging.

## 7. Band study

* Ranges in the band table are noise-limited for assumed transmit powers and array sizes.
* FR3 (cmWave) bandwidths are assumptions for 6G candidate bands.
* FR2 needs more sensing occasions per slot to follow fast drones; this is not yet implemented.

## 8. How each limitation is closed

| Limitation | Closed by | Roadmap |
|---|---|---|
| No GPU measurement | Benchmark and profile on DGX Spark / GH200 | P1 / WP1 |
| No real data | Ingest public SRS captures, then own recordings | P1, P2 |
| Model assumptions | Calibrate against recordings and TR 38.901; anechoic RCS of drones | P1, P4 |
| Isolation and sensing RU | Build and measure the receive-only sensing RU | P3 / WP3 |
| Bistatic in TDD | Sensing-slot scheduling or UE illuminators on a testbed | P2 / WP2 |
| Classifier on simulated data | Flight campaign and retraining | P4 / WP4 |
| Bands beyond n78 | Band-specific RUs or channel sounders | B1 to B3 / WP5 |

## Multi-UE uplink sensing (v0.6.0)

* **Measured data not yet run here.** The multi-UE chain and the dataset runner are tested on synthetic captures in
  the dataset's exact file layout. The build environment cannot reach Hugging Face, so the measured Scene B runs
  (`scripts/dataset_benchmark.py`) still have to be run on a machine that can.
* **Synthetic impairments are a model.** The per-chain phase drift that separates this chain from the SDK chain in
  the head-to-head is an assumption; chains that share one local oscillator drift together, and then both chains
  cope.
* **Ground targets only.** The fusion places targets at a height prior, like the SDK tracker. Drones at unknown
  height need a vertical aperture (roadmap item A5).
* **2x2 panel ambiguity.** The 0.145 m spacing is 1.75 wavelengths, so azimuth has grating-lobe candidates; the
  fusion carries all of them and lets the path sums decide, but two targets on the same ellipses can still swap.

## NeuralMTI and GPU timing (v0.7.0)

* **No NeuralMTI result yet.** The stage, its range-tiled extension and the study run end to end, but only with an
  untrained network of v0.1.0's architecture; the trained weights are on Hugging Face, which this build environment
  cannot reach.
* **Tiling is an extension, not NVIDIA's method.** NeuralMTI v0.1.0 is trained on 0 to 129 m of path. Sliding it
  along range is formally sound (convolutional network, per-window noise floor) but untested until the study runs
  with the weights.
* **Timing is CPU-only so far.** The range-Doppler comparison with the SDK was run on a 2-thread cloud CPU. NVIDIA's
  published 2.4 ms (DGX Spark) and 1.6 ms (GH200) per map do not state their workload, so only runs of
  `scripts/gpu_rd_benchmark.py` on the same GPU compare like with like.

## Deployability on O-RAN (v0.8.0)

* **E3 tested against NVIDIA's agent in replay, not a live L1.** The dApp was fed by NVIDIA's unmodified
  `e3_agent.cpp` (standalone harness, native build) replaying a synthetic trace: no dropped slots, bit-exact IQ,
  identical tracks. A cuBB L1 with real radios has not been used. The E3AP client was written from the agent's
  source; other agents (OAI, OCUDU) need their own adapter, and none is written.
* **Not real time on a CPU.** Receiving and copying a slot takes about 1 ms, but processing a 4-UE CPI takes about
  1.1 s on the 2-core CPU used here against a 0.32 s hop; the GPU path (`srs_gpu.py`) is needed and has not run on
  a GPU.
* **Fronthaul parser on synthetic packets only.** The O-RAN 7.2x U-plane parser is bit exact against its own
  reference and generator; it has not read packets from a real RU or a capture from a third-party DU. It covers
  eCPRI IQ data messages, one section per message, BFP (`udCompMeth` 1) and uncompressed 16-bit with a dynamic
  compression header; static compression headers, section extensions, beamforming weights and C-plane messages are
  not parsed. On the 2-thread CPU it parses BFP at about 0.4 to 0.6 Gbit/s, enough for SRS-only forwarding of one
  100 MHz 4-antenna cell but not for every uplink symbol; the CuPy run is pending.
* **DOCA GPUNetIO is a stated contract, not code.** `DocaGpuNetIoSource` documents the intended receive path (NIC
  queues in GPU memory, persistent kernel, `parse_batch` on CuPy) and raises `NotImplementedError`; it needs the
  DOCA SDK, a ConnectX or BlueField NIC and a GPU.
* **Fuse-then-detect is an option, not the default.** On synthetic Scene B it finds more weak targets per CPI, and at
  the weakest echo tested it is the only chain that keeps tracks; at stronger echoes, persistent ghosts where two
  targets' ellipses cross make it worse than detect-then-fuse after tracking. The velocity-consistency filter
  removes most but not all of them.
* **Fast quad classification.** The printed PLA quad is now tracked in 97.5 % of frames, but it flies at about
  16 m/s and the classifier still labels it fixed wing; this is a classifier limit (speed is a strong feature), not
  a tracking one.

## Tier 3 (v0.9.0 to v0.11.0)

* **Simulation and synthetic data only.** The Hugging Face dataset and a GPU were not reachable from the build
  environment. Camera fusion ran on a synthetic camera writing the dataset's file layout; classes, height and rotor
  micro-Doppler on synthetic captures. The measured-data paths are written but not run.
* **Camera ground truth.** The dataset's ground truth is derived from the camera, so camera-fused tracks cannot be
  scored against it without bias; score them on camera-withheld segments and keep radio-only accuracy as the
  headline.
* **Drone class from simulation.** The measured data holds no drones; drone recall and false drone calls are
  simulated figures until flight data exists. The shortcut test (can a model tell simulated from measured
  non-drones?) needs the dataset.
* **Height.** Gate A5 (under 3 m) is met in simulation by the dataset's 2x2 and a 2x4 at 0.145 m, not everywhere by
  a half-wavelength 2x4 (3.2 m at 50 m distance, 10 m height). Measured confirmation needs a 2x4 array and drones.
* **Rotor rate in simulation only.** Rotor presence is flagged from per-symbol samples at 40 dB per sample with no
  false flags, and since v0.14.0 the rotor rate is within 10 % in every case of the micro-Doppler study (multi-rotor
  fit; 35 of 38 on a wider sweep with 2 and 3 blades, 3-blade rotors sometimes read at half rate). All rotors of a
  drone are assumed to share one rate. The per-symbol model assumes all symbols are usable (SRS, DMRS, or
  re-modulated PUSCH) and one range bin after beamforming.
* **Drone NeuralMTI not trained.** The scene builder, run plan, training hand-over and release tools are in place;
  tracing and training need an NVIDIA GPU and Sionna RT, the upload needs the user's token. Rotors are not ray
  traced (the SDK's trajectory splines are too coarse).
* **Rotor ghost tracks in the uplink chain: closed in v0.14.0.** A drone's spinning blades spread its echo across
  the Doppler axis at one path length; matching those peaks across UEs made ghost tracks (5.3 per frame in the E8
  scene). Lines at a target's path from the same direction are now merged into it (0.07 per frame). Two real
  targets on one path in the same direction (within the 2x2 panel's resolution) would also merge.
* **Weak drones (v0.14.0).** Optional track-before-detect sees a drone a few dB under the CFAR threshold on more
  links (48 % to 86 % of frames on 2 or more links), but weak detections fuse into poor positions with the 2x2
  panel, so the end-to-end gain is small; it is off by default. The fusion across sites of v0.14.1 is not yet in
  the uplink chain.

## v0.16.1: identity check

* **Synthetic feeds only.** No Remote ID receiver and no operator network have been connected. The Monte Carlo uses modelled
  tracks; the radar chain was run four times with eight targets.
* **Position, not identity.** A drone that sends another's id from its own true position passes. Remote ID is usually unsigned, and
  authentication messages are not evaluated.
* **Small offsets pass.** Nine in ten are caught from 15, 30 and 80 m at a declared accuracy of 3, 10 and 30 m.
* **Close formations.** With another drone 8 to 20 m beside it, a lying drone is called non-cooperative in 57 % to 62 % of cases.
* **Missed honest drones raise an alert**, because the check cannot tell a missed drone from an invented one. The coverage given to
  the checker must therefore be where detection is reliable.
* A verdict takes about 4 s, the time to see a few reports.

## v0.16.0: SAPIENT output

* **Test harness not run.** Dstl's Apex middleware accepts the messages with all its checks on; the official test harness
  runs on Windows only. `droneisac.sapient.check` transcribes its rules for the messages a sensor sends; it is not the harness.
* **No detection probability.** The tracker does not estimate one, so the field is left out. A middleware set to filter on
  detection confidence may drop the reports.
* **Accuracy units.** The standard does not say in which unit the errors of a longitude and latitude are given; degrees are
  sent, and the registration says so.
* **Class "drone"** does not tell rotary from fixed wing and is sent as Air Vehicle without a subclass. Robots are "Other".
* **Hovering.** A rate of exactly 0 counts as missing in the harness's rules, so it is sent as 1 um/s.
* One node for the whole system; tasks can start, stop and query, not steer; no encryption (outside the standard).

## v0.15.0: range migration search

* **The 0.9 gate is not met with quarter-band PUSCH** (0.74 on held-out seeds): 24 MHz gives cells of about 12 m and 6 dB
  less energy than the whole band.
* **More false tracks in places.** On the loop scene they rise for three of four illuminators; at 100 slots/s also on
  the slow scene (0.14 to 0.67 per frame), because the range walk separates neighbouring folds by only about 1 dB.
* **Cost.** About 4 s per link and CPI on a 2-core CPU. Not in the dApp's batched path, not with
  track-before-detect or `keep_maps`.
* **Scenes.** Synthetic. The loop turns its corners in no time, which no real car can do. Parameters were chosen on seed
  11 and checked on seeds 12 and 13, two seeds only.

## Tier 6, v0.14.1

* **Fusion across sites is on the TR 38.765 profile only.** Neighbour sites are monostatic and fused at the detection
  level (hybrid rule). Their radial speeds are combined into one 3-D velocity only with `velocity="sites"` (v0.15.0);
  the default keeps the 23 m/s error at the 90th percentile. The hybrid thresholds were tuned on seeds 0 and 1 and checked on seed 2.
* **Scheduler cost is a model.** One reference-signal symbol of 14 per slot, 100 MHz, DDDSU and an assumed 5 bit/s/Hz;
  no scheduler interaction with real traffic. TS 22.137 category 3 (0.05 s refresh) is not yet measured with fusion.
* **Long range with one site.** Missed detection rises past 1 km (23 % at 1 to 1.5 km, 77 % at 2 to 2.5 km); position
  errors pass 10 m near 1.5 km; the comb-2 reference signal at 30 kHz is ambiguous beyond 2.5 km.

