<div align="center">

# Open-RAN-ISAC-Sensing-Via-NVIDIA-GPU


### Turning the 5G network into a drone radar: GPU-accelerated monostatic and multistatic ISAC

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](requirements.txt)
[![GPU](https://img.shields.io/badge/NVIDIA%20GPU-CuPy%20%7C%20CUDA%2012%2F13-76B900.svg)](docs/REQUIREMENTS.md#4-software-stack)
[![3GPP](https://img.shields.io/badge/3GPP-TS%2023.137%20Rel--20-0A66C2.svg)](docs/HLD.md#4-logical-architecture-3gpp-ts-23137-mapping)
[![O-RAN](https://img.shields.io/badge/O--RAN-7.2x%20fronthaul-6E3FA3.svg)](docs/REQUIREMENTS.md#3-standards-needed-on-each-link-to-tap-the-signal)
[![Status](https://img.shields.io/badge/status-research%20prototype-orange.svg)](#research-context)

</div>

**Open RAN ISAC drone sensing on NVIDIA GPUs.** The 5G network becomes a radar for small drones: gNB downlink
signals and phones' uplink SRS are turned into detected, classified 3-D drone tracks, following 3GPP TS 23.137,
O-RAN 7.2x and NVIDIA Aerial interfaces. All signal processing runs on an NVIDIA GPU through CuPy (NumPy on a CPU
when no GPU is present).

> **Research context.** This project is under research for the Author's Master's study in Electrical
> Engineering, Electrical Communications. It is shared with R&D teams in industry to invite review,
> collaboration and sponsorship. Every result below is from simulation or synthetic data on a CPU unless stated.

---

## Contents

1. [At a glance](#at-a-glance) · [Roadmap at a glance](#roadmap-at-a-glance) · [See it in action](#see-it-in-action) · [Why this matters](#why-this-matters)
2. [Features](#features)
   1. [Downlink monostatic and multistatic sensing](#1-downlink-monostatic-and-multistatic-sensing)
   2. [Uplink SRS sensing on NVIDIA's data format](#2-uplink-srs-sensing-on-nvidias-data-format)
   3. [NeuralMTI as an optional stage](#3-neuralmti-as-an-optional-stage)
   4. [Deploying on O-RAN: dApp, E3 and fronthaul into the GPU](#4-deploying-on-o-ran-dapp-e3-and-fronthaul-into-the-gpu)
   5. [Camera fusion, target classes, drone height, rotor micro-Doppler](#5-camera-fusion-target-classes-drone-height-rotor-micro-doppler)
   6. [Alignment with 3GPP and ETSI](#6-alignment-with-3gpp-and-etsi) · [Sample outputs](#sample-outputs)
   7. [NVIDIA Aerial Sense: PUSCH sensing, E3 portability, Holoscan, GPU run kit](#7-nvidia-aerial-sense-pusch-sensing-e3-portability-holoscan-gpu-run-kit) · [Tier 5 sample outputs](#tier-5-sample-outputs)
   8. [Tier 6: detection, micro-Doppler and weak drones](#8-tier-6-detection-micro-doppler-and-weak-drones) · [Tier 6 sample outputs](#tier-6-sample-outputs) · [v0.14.1: fusion, scheduling, coverage, range](#tier-6-second-release-v0141-fusion-scheduling-coverage-range) · [v0.15.0: fast targets, 3-D velocity](#v0150-fast-targets-in-the-uplink-chain-3-d-velocity-from-several-sites)
   9. [Tier 7: output for counter-drone systems (SAPIENT, identity)](#9-tier-7-output-for-counter-drone-systems-sapient-identity) · [Identity sample outputs](#identity-sample-outputs)
3. [System architecture](#system-architecture)
4. [Running on NVIDIA GPUs](#running-on-nvidia-gpus)
5. [Getting started](#getting-started): [Quick start](#quick-start) · [Software per network element](#software-per-network-element) · [Hardware and standards](#hardware-and-standards) · [Band roadmap](#band-roadmap) · [Repository layout](#repository-layout)
6. [Test cases and audit](#test-cases-and-audit)
7. [Validation status and limitations](#validation-status-and-limitations)
8. [Release history](#release-history)
9. [Roadmap and sponsorship opportunities](#roadmap-and-sponsorship-opportunities): [Tier status](#development-tiers) · [Every item](#every-item-tiers-4-to-10) · [Programme phases](#programme-phases-to-an-operator-pilot) · [Work packages](#work-packages-open-to-sponsors-and-partners)
10. [Research context](#research-context) · [Citation and license](#citation-and-license) · [References](#references)

---

## At a glance

**Current version: 0.16.1** (`droneisac.__version__`). Each release is a git tag; [CHANGELOG.md](CHANGELOG.md) lists
the changes and a version matrix (HLD and LLD issue, audit result, test count, NVIDIA components tested against).

What the system does:

* **Senses with the network that is already there.** Downlink monostatic (a receive-only sensing RU beside the access
  RU), bistatic and multistatic (neighbouring sites), and uplink sensing with phones as illuminators, from their SRS
  or from the PUSCH channel estimates the gNB already makes to decode their data.
* **Sees non-cooperative and plastic drones.** No UE on the drone; plastic, PLA and foam airframes are seen through
  their metal motors, battery and electronics.
* **Detects, locates, tracks and classifies.** Range-Doppler-beam processing, CFAR with rotor and hover detectors,
  micro-Doppler-aware grouping, optional track-before-detect for weak drones, joint multistatic association, 3-D
  Kalman tracking, micro-Doppler classes and rotor rate.
* **Plugs into O-RAN and NVIDIA Aerial.** E3 dApp tested against NVIDIA's own E3 agent (SRS rows and PUSCH channel
  estimates, bit exact), O-RAN 7.2x fronthaul parser, NVIDIA E3 trace format and ISAC SDK observations, optional
  NeuralMTI, camera fusion as a Holoscan application; the dApp side also reads OpenAirInterface's E3 layout.
* **Speaks 3GPP.** TS 23.137 roles and procedures, TR 38.765 evaluation profile and metrics, Rel-19 target channel,
  measurement levels C and D, TR 33.777 security, ETSI GR ISC compliance matrix.
* **Speaks SAPIENT.** Tracks as BSI Flex 335 v2.0 detection reports for counter-drone fusion nodes, tested live through
  Dstl's own middleware.
* **Knows declared drones from unknown ones.** Tracks checked against Remote ID and 3GPP drone identities; false positions
  raise an alert (synthetic feeds).
* **Is checked at five levels.** 152 tests, 72 audit checks, 11 regression golden checks, a function-level audit
  and 13 end-to-end chains.

Headline results (simulation, CPU):

| Result | Value |
|---|---|
| Track coverage, 8 mixed targets incl. plastic and foam, full architecture run | **97.5 %** every target (v0.8.0; was 85 to 98 %) |
| Position RMSE, full architecture run | **0.4 to 2.9 m** (median 0.6 m; was 0.4 to 11.5 m) |
| False tracks, full architecture run | **0 per frame** (8 targets; was 0.59) |
| Classification, held-out simulated bursts | **95 %** 4-class, **97 %** drone vs non-drone |
| Noise-limited monostatic range, plastic mini quad at n78 (Pd 0.9) | **about 1.95 km** (Monte Carlo Pd 1.0 at 1.5 km) |
| Share of a plastic drone's echo from battery, motors and electronics | **90 to 100 %** (airframe alone is 20 to 30 dB weaker) |
| Transport saved by edge processing | **about 15,000x** (7.8 Gbit/s raw IQ vs 0.53 Mbit/s of reports, 3 links) |
| Fronthaul bits needed | **12-bit BFP**: 9-bit gives 441 false detections per CPI on a bistatic link with a steered beam, 12-bit gives 4 |
| Multi-UE uplink SRS, synthetic Scene B, 4 phones (audit C32) | **100 % tracked, 0 false tracks**, 0.22 m RMSE; NVIDIA SDK chain on the same clean capture 94 %, 0.27 m |
| dApp fed by NVIDIA's E3 agent replaying a trace (audit C35) | **2400 of 2400 slots** at 400 slots/s, bit exact, tracks identical to offline |
| TR 38.765 drone-sensing profile, 300 UAVs in 20 drops, single CPI (audit C49) | **4 of 6 objectives met**: position error p90 0.27 m horizontal, 0.18 m vertical; radial velocity 0.38 m/s; type-2 false alarm 1.1 %. Not met: missed detection 14 %, type-1 false alarm 20 % (objectives 5 %) |
| Report size per CPI on the TR 38.765 profile: Level A (raw IQ, one sector) vs Level C (9 paths, one sector) vs Level D (13 objects, whole site) | **26.8 MB vs 72 bytes vs 190 bytes**; tracking accuracy with Level C reports within 2.6 % of full precision (audit C50) |
| Sensing service with security, end-to-end chain E12 | forged token refused, every report sealed, **no track inside an exclusion zone ever exposed** |
| Uplink sensing from PUSCH channel estimates through NVIDIA's E3 agent (audit C56, chain E13) | **960 of 960 slots bit exact**, same detections as offline; Scene B with UEs in turn on the whole band: **tracked 1.00, 0 false tracks, 0.25 m**, as good as SRS every uplink slot |
| Rotor drone in the uplink dApp chain (chain E8, v0.14.0) | **0.07 false tracks per frame** (was 5.3 from rotor lines), drone tracked every frame, height RMSE 1.8 m |
| Rotor rate from per-symbol uplink samples (chain E9, v0.14.0) | **9 of 9 drones within 10 %** (was 3 of 9) |
| TR 38.765 missed detection with fusion across sites (v0.14.1) | **2.0 %** with hybrid fusion of 3 neighbour sites (15.0 % at the centre site alone; objective 5 %); held-out seed 2: 2.3 % |
| 15 m/s car in the uplink chain, range migration search on (v0.15.0, held-out seeds) | tracked **1.00** with SRS at 400/s (was 0.33), 0.98 at 100/s (0.52), 0.93 with whole-band PUSCH (0.84); 0.74 with quarter-band PUSCH (0.12), below the 0.9 gate |
| Tracked 3-D velocity with 3 neighbour sites (v0.15.0, held-out seed) | **0.76 m/s** at the 90th percentile (was 23.3; objective 5) |
| Identity check, tracks with the right verdict (v0.16.1, synthetic feeds, two unseen sets) | **96.5 % and 97.0 %** (gate 95 %); shifted position flagged in 99.7 % |
| SAPIENT track output through Dstl's middleware, all its checks on (item 7.1, re-run at v0.16.1) | **783 of 783 track reports** arrived, none refused; official Windows test harness still to be run |
| Functional audit (`scripts/audit.py`, 72 checks) | **66 pass, 6 warnings (C40, C49, C61, C65, C67, C70), 0 failures** ([AUDIT.md](docs/AUDIT.md)) |

**Open items:**

* **Not yet run on hardware or measured data.** No NVIDIA GPU and no access to the measured `aerial-isac-srs-iq`
  dataset in the build environment. The first GPU run, drone NeuralMTI training, the Holoscan run and the dataset run
  are packaged in one run kit (`scripts/tier5_gpu_kit.py`).
* **Not yet on a live network.** The dApp has run against NVIDIA's E3 agent in replay, not on a live cuBB L1;
  OpenAirInterface's own E3 agent has not been run.
* **One site alone misses too much.** On the TR 38.765 profile one site misses 14 % of drones (objective 5 %), and 23 %
  or more beyond about 1 km. Fusion with 3 neighbouring sites brings that to about 2 % inside the cell.
* **False alarms.** Single-CPI type-1 false alarms stay above the 5 % objective, with or without fusion (tracking
  removes them).
* **Fast targets.** The range migration search is an option, slow on a CPU and not yet in the dApp; it adds false
  tracks at 100 slots/s and misses its gate with quarter-band PUSCH.
* **Weak drones and classes.** Track-before-detect finds weak drones per link but adds little end to end on the uplink
  chain; the uplink class gates are close but not all met (audit C40).

Full list: [Validation status](#validation-status-and-limitations) and [AUDIT.md](docs/AUDIT.md).

## Roadmap at a glance

**14 of 42 items done, 5 partly, 23 remaining** (28 December 2026, v0.16.1). "Done" means built and passing its test gate in
simulation; nothing has run on an NVIDIA GPU, on measured data or on a live network yet.

| Tier | Theme | Done | Partly | Remaining | Status |
|---|---|---|---|---|---|
| Up to 3 | Simulator, uplink SRS, dApp and fronthaul, camera fusion, classes | all | | | Done |
| 4 | Alignment with 3GPP and ETSI | 6 | 0 | 0 | Done |
| 5 | NVIDIA Aerial Sense and the first GPU run | 1 | 2 | 4 | Closed on CPU; waits for hardware and access |
| 6 | Detection, classification, fusion, scheduling | 6 | 1 | 1 | Nearly done; the last item needs a GPU |
| 7 | Integration for counter-drone operations | 1 | 1 | 5 | **In progress** |
| 8 | Sensing fidelity and signal processing | 0 | 1 | 4 | Started |
| 9 | Standards alignment, Rel-20 to 6G | 0 | 0 | 4 | Not started |
| 10 | Security, platform and field benchmarks | 0 | 0 | 5 | Not started |

**Latest:** 7.2, identity check of the tracks against Remote ID and 3GPP drone identities (v0.16.1).
**Next:** 7.3, fusion with passive RF sensors.

Details: [tiers and progress by release](#development-tiers), [every item with its result](#every-item-tiers-4-to-10),
[phases to an operator pilot](#programme-phases-to-an-operator-pilot), [work packages for sponsors](#work-packages-open-to-sponsors-and-partners).

## See it in action

<p align="center">
  <a href="media/ISAC_drone_mono_multistatic_15s.mp4"><img src="media/isac_demo_preview.gif" alt="ISAC demo: monostatic and multistatic drone sensing with live track" width="100%"/></a>
</p>
<p align="center"><b><a href="media/ISAC_drone_mono_multistatic_15s.mp4">Watch the full-quality video (MP4, 1920x1080, 15 s)</a></b></p>

**What the video shows, second by second:**

| Time | Scene | What happens in the system |
|---|---|---|
| 0 to 2.5 s | Three gNB sites, overlapping n78 cells | Each site has an **access RU** (transmits), a **receive-only sensing RU** and an **edge NVIDIA GPU** |
| 2.5 to 6 s | **Monostatic** | A plastic mini quad flies into the middle of gNB C's serving cell. C's access RU transmits the downlink; the echo from the drone returns to C's co-sited sensing RU, which streams IQ samples to the edge GPU. The drone is detected |
| 6 to 10 s | **Multistatic** | The drone moves into the area where the cells overlap. The same downlink echo now also reaches the sensing RUs at gNB A and gNB B (dashed bistatic paths). Each site's GPU sends detection reports to SenF-P |
| 10 to 15 s | **Split screen: sensing software** | The processing chain runs: IQ tap, Stage 1 range-Doppler periodogram, Stage 2 CFAR and angle estimation, 3-link fusion, tracking and classification. The track map shows each link's position fixes and the fused track, with position, altitude, speed, heading and accuracy |

The software panel is **real simulator output**, not artwork: `scripts/video/precompute.py` runs this repository's
pipeline on the drone's flight path (gNB C illuminating, sensing RUs at A, B and C, 12-bit fronthaul) and
`scripts/video/render.py` draws the frames. Over the run the fused track stayed within 0.35 m of the true
position on average. The classifier output is shown as "UAV (drone)": on this fast plastic quad the subtype
classifier says fixed wing, a known limitation.

## Why this matters

Small drones fly low and slowly in cluttered urban airspace, where dedicated radars are costly to deploy densely.
Many are made of plastic, 3D-printed PLA or foam, which keeps them light and hard to see. Mobile networks already
cover that airspace with thousands of synchronised, high-bandwidth transmitters, and 3GPP Release 20 (TS 23.137)
now defines how a gNB can act as a sensing entity for **aerial-object detection and tracking**. This repository is
an open, vendor-agnostic reference implementation: from the 5G NR reference signal, through an O-RAN fronthaul tap
and NVIDIA GPU processing, to classified 3-D tracks exposed to applications through standard interfaces.

---

## Features

Each feature below follows the same pattern: what it does, how it works, the measured result and its status. Every
option added after v0.8.0 is off by default, so earlier results do not change unless it is turned on.

### 1. Downlink monostatic and multistatic sensing

**What it does.** Each gNB's downlink is the radar signal. The echo is received by a receive-only sensing RU at the
same site (monostatic) and at neighbouring sites (bistatic); the Sensing Function fuses all links into 3-D tracks
and classifies them.

**How it works.**

* **Per link, on the GPU** ([`processing.py`](droneisac/processing.py)): timing and carrier offset taken from the
  direct path, clutter map and MTI, range IFFT, Doppler FFT and 8x4 beam FFT; then 2-D CA-CFAR, a rotor "stripe"
  CFAR, a learned change detector for hovering drones, and 2-D angle of arrival.
* **Doppler and range.** Fast targets are unfolded from their range walk inside each 64 ms CPI (verified to
  80 m/s); the full unambiguous window gives 2.0 to 2.5 km monostatic coverage.
* **Across links** ([`localize.py`](droneisac/localize.py)): every pairing of detections is scored on path sums and
  angles, and the best set that uses each detection once is kept (joint association); positions by Gauss-Newton;
  a fused velocity climbing or sinking faster than 8 m/s is rejected as a rotor line.
* **Tracks and classes**: 3-D constant-velocity Kalman tracking, random-forest classes from micro-Doppler bursts.
* **Physics behind it** ([`targets.py`](droneisac/targets.py), [`channel.py`](droneisac/channel.py)): six drone
  types (plastic mini quad, printed PLA quad, carbon FPV, foam fixed wing, fiberglass VTOL, carbon hexacopter) plus
  bird and car; frequency-dependent reflectivity of metal, carbon, fiberglass, plastics and foam; rotating blades,
  motors, wings and wheels; Tx-to-Rx leakage, clock errors and O-RAN block floating point.

**Result.** Three sites, 8 mixed targets, 80 frames (`scripts/run_senf_demo.py --beam-mode wide`). The v0.8.0
velocity check fixed the printed PLA quad, whose path rate on one link fell in the MTI notch so a rotor line was
taken for its body:

| Target | Class | Track coverage v0.7.0 | Track coverage v0.8.0 | RMSE v0.7.0 | RMSE v0.8.0 |
|---|---|---|---|---|---|
| Mini quad, plastic | multirotor | 97.5 % | **97.5 %** | 1.78 m | 2.89 m |
| **Printed PLA quad** | multirotor | **85.0 %** | **97.5 %** | **11.54 m** | **0.44 m** |
| FPV quad, carbon | multirotor | 97.5 % | **97.5 %** | 0.77 m | 0.62 m |
| Fixed wing, foam | fixed wing | 97.5 % | **97.5 %** | 2.39 m | 0.73 m |
| Hexacopter, carbon, heavy | multirotor | 95.0 % | **97.5 %** | 0.42 m | 0.42 m |
| VTOL, fiberglass | fixed wing | 97.5 % | **97.5 %** | 0.42 m | 0.39 m |
| Bird | bird | 97.5 % | **97.5 %** | 0.83 m | 0.82 m |
| Car | vehicle | 97.5 % | **97.5 %** | 0.60 m | 0.59 m |
| **False tracks per frame** | | **0.59** | **0** | | |

97.5 % is the ceiling of this run (no track exists before confirmation). With steered beams and track dwells
(`--beam-mode sweep`) false tracks are 0.04 per frame, so the wide beam stays the default. Three drones 17 m apart:
joint association removes the ghost tracks for every tracker tried (`scripts/tracker_benchmark.py`, 3 m gate):

<p align="center"><img src="results/tracker_benchmark/tracker_benchmark.png" alt="Greedy vs joint association with GNN, JPDA and GM-PHD trackers" width="100%"/></p>

<table>
<tr>
<td width="50%"><img src="results/scene_tracks.png" alt="Tracks, monostatic vs multistatic"/><br/><sub>Confirmed tracks, monostatic only vs multistatic fusion, coloured by class</sub></td>
<td width="50%"><img src="results/rcs_budget.png" alt="RCS budget"/><br/><sub>Where the echo comes from: plastic and foam drones are seen through their metal internals</sub></td>
</tr>
<tr>
<td><img src="results/micro_doppler.png" alt="Micro-Doppler"/><br/><sub>Micro-Doppler signatures at 28 kHz symbol rate</sub></td>
<td><img src="results/range_doppler.png" alt="Range-Doppler maps"/><br/><sub>Range-Doppler maps: monostatic and two bistatic links</sub></td>
</tr>
<tr>
<td><img src="results/fronthaul_bits.png" alt="Fronthaul bits"/><br/><sub>Small-drone SNR vs fronthaul IQ width</sub></td>
<td><img src="results/detection_range.png" alt="Detection range"/><br/><sub>Pd vs range per drone type at n78 (analytic and Monte Carlo)</sub></td>
</tr>
<tr>
<td><img src="results/range_azimuth_fan.png" alt="Range-azimuth map"/><br/><sub>Stage 2 range-azimuth map of the monostatic link</sub></td>
<td><sub>Per-run outputs: <code>results/senf_wide_summary.json</code>, <code>results/senf_sweep_summary.json</code>, and the NDJSON result streams as seen by a trusted and an untrusted AF.</sub></td>
</tr>
</table>

**Option: fuse-then-detect for weak targets** ([`fuse_detect.py`](droneisac/fuse_detect.py)). Links are fused on a
position grid before detection, with a minimum-link rule, successive cancellation and a velocity check against
ghosts. Detect-then-fuse / fuse-then-detect on synthetic Scene B as echoes weaken (`scripts/fuse_detect_study.py`):

| Echo offset | Found within 10 m per CPI | False per CPI | Tracked | False tracks per frame | GOSPA |
|---|---|---|---|---|---|
| 0 dB | 0.95 / 1.00 | 0.23 / 0.13 | 0.87 / 0.87 | 0.00 / 0.67 | 0.63 / 2.38 |
| -30 dB | 0.93 / 0.98 | 0.13 / 0.20 | 0.77 / 0.57 | 0.00 / 0.90 | 1.00 / 2.79 |
| -38 dB | 0.90 / 0.97 | 0.20 / 0.13 | 0.43 / 0.45 | 0.00 / 0.97 | 2.25 / 3.05 |
| -44 dB | 0.85 / 0.93 | 0.10 / 0.17 | 0.32 / 0.43 | 0.00 / 0.23 | 2.46 / 2.50 |
| -50 dB | 0.65 / 0.67 | 0.13 / 0.10 | 0.00 / 0.32 | 0.00 / 0.00 | 3.00 / 2.51 |

It finds as many targets per CPI, but after tracking it only helps at the weakest echo; at stronger echoes its
ghosts become tracks. It stays an option.

**Status.** Simulation on CPU. Isolation of 95 dB between access and sensing RU is assumed; bistatic TDD assumes the
receiving site can listen while the network transmits.

### 2. Uplink SRS sensing on NVIDIA's data format

**What it does.** Phones' and CPEs' uplink SRS become the radar signal, heard by an ordinary gNB array. The system
reads and writes NVIDIA Aerial's **E3 replay trace**, the format of the over-the-air
[`nvidia/aerial-isac-srs-iq`](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq) dataset (n48, 3.625 GHz,
100 MHz, 400 SRS per second), so the same chain runs on simulated and measured captures.

**How it works.** Per UE link ([`srs_sensing.py`](droneisac/srs_sensing.py)): zero-Doppler band stop, static spatial
null, per-receive-chain direct-path alignment (added on top of NVIDIA's chain), CFAR and angle. Across UEs
([`srs_multistatic.py`](droneisac/srs_multistatic.py)): four phones give four ellipses through every target; each
combination of detections is scored on path sums, the panel's azimuth with all grating candidates and one common
velocity, and solved with the same exact cover as the downlink. A track is confirmed once three links agree.
The SRS map also runs batched on CuPy ([`srs_gpu.py`](droneisac/srs_gpu.py)), equal to the reference cell for cell.

What was reused or aligned from NVIDIA's repositories:

| What was reused or aligned from NVIDIA's repositories | DroneISAC function |
|---|---|
| E3 trace layout from `replay_format.hpp` (FileHeader, SrsSlotHeader 32 B, SrsUeMetrics 74 B, fp16 IQ blob), one or several UEs per record | `e3trace.E3Trace`, `write_trace`, `write_trace_multi` |
| Dataset `ue_map.csv` (RNTI to IMSI over time) | `e3trace.UeMap`, `E3Trace.read_csi(imsi=)` |
| SRS pilot per TS 38.211 (comb 2, C_SRS 61, 1632 tones) and least-squares despreading | `e3trace.srs_pilot`, `E3Trace.read_csi` |
| SDK `network.json` and `targets.json` run files | `e3trace.load_network`, `e3trace.load_targets` |
| Measured-data clutter suppression: zero-Doppler band ±0.78 Hz, static spatial null rank 1, CFAR Pfa 1e-10 | `srs_sensing.doppler_band_stop`, `spatial_null`, `detect_cpis` |
| KPI definitions: 3 m gate, `target_tracked`, `false_per_frame`, GOSPA | `metrics.score_tracks`, `metrics.score_detections` |
| SDK observations file (`aerial-isac-detection-results/4`) and its published Scene B settings (`examples/ota`) | `srs_multistatic.export_observations`, `import_observations`, `scripts/scene_b_benchmark.py` |
| **Added on top:** per-receive-chain direct-path alignment | `srs_sensing.align_to_direct_path` |

**Result, one link** (2x2 array, receive-chain phase drift):

| Synthetic UE-to-gNB SRS link (2x2 array, receive-chain phase drift) | Pd | False alarms per CPI |
|---|---|---|
| Slow-time mean removal | 1.00 | 3.2 |
| Band ±0.78 Hz + spatial null rank 1 | 1.00 | 1.5 |
| Same + per-chain direct-path alignment | **1.00** | **0.0** |

<p align="center"><img src="results/srs_trace/srs_rd_maps.png" alt="SRS range-Doppler maps" width="100%"/></p>

**Result, four UEs, head to head with the NVIDIA ISAC SDK 1.1.** A synthetic capture in the dataset's exact layout
with Scene B's geometry (4 UEs, 2x2 panel, pedestrian and car). Detectors and trackers are crossed through the SDK's
observations format, and every row is scored by the SDK's own `score_tracks` (`scripts/scene_b_benchmark.py`):

| Capture | Detector + tracker | Tracked | False tracks per frame | Horizontal RMSE | GOSPA |
|---|---|---|---|---|---|
| Clean | **this system + this system** | **1.000** | **0.000** | **0.22 m** | **0.29 m** |
| Clean | SDK + SDK | 0.944 | 0.000 | 0.27 m | 0.57 m |
| Clean | this detector + SDK tracker | 0.639 | 0.000 | 0.21 m | 1.55 m |
| Clean | SDK detector + this tracker | 0.750 | 0.444 | 0.77 m | 1.83 m |
| Impaired | **this system + this system** | **1.000** | **0.000** | **0.22 m** | **0.29 m** |
| Impaired | SDK + SDK | 0.444 | 0.222 | 2.00 m | 3.07 m |

<p align="center"><img src="results/scene_b/scene_b_benchmark.png" alt="Multi-UE SRS head to head with the NVIDIA SDK" width="100%"/></p>

How to read it: on clean data the SDK's detector is the more sensitive (Pd 0.92 against 0.86 per link); the fused
result is better here because the joint association also uses azimuth and rate consistency. The impaired capture
uses this project's own impairment model; of its effects, only a phase drift per receive chain breaks the SDK chain,
and the per-chain alignment here removes it. NVIDIA's own results show that the real Scene B radios do not break its
chain, so that row measures robustness to one modelled effect, not the SDK on real data.

**Status.** Synthetic captures accepted by the SDK's tools. The measured Scene B runs 002 to 006 are the next step;
`scripts/dataset_benchmark.py` prints NVIDIA's published numbers beside them (tracked 0.67 to 1.00, false tracks
0.003 to 0.72 per frame, RMSE 0.85 to 1.37 m):

```bash
pip install huggingface_hub
python scripts/dataset_benchmark.py --download --root ~/aerial-isac-srs-iq --runs 004   # one run, about 15 GB
python scripts/dataset_benchmark.py --root ~/aerial-isac-srs-iq                         # runs 002 to 006
```

```bash
python scripts/srs_trace_pipeline.py                        # synthetic SRS link -> E3 trace -> read back -> detect -> score
python scripts/srs_trace_pipeline.py --trace run-002/srs_iq.trace \
    --network run-002/network.json --targets run-002/targets.json   # a measured run of the dataset
```

| Synthetic UE-to-gNB SRS link (2x2 array, receive-chain phase drift) | Pd | False alarms per CPI |

Design details: [HLD section 7](docs/HLD.md#7-nvidia-aerial-interoperability),
[LLD sections 5 and 6](docs/LLD.md#5-uplink-srs-pipeline-m3).

### 3. NeuralMTI as an optional stage

**What it does.** NVIDIA's NeuralMTI (ISAC SDK 1.1, early access v0.1.0), a learned clutter suppressor, as a stage of
the SRS chain ([`neural_mti.py`](droneisac/neural_mti.py)).

**How it works.** `native` runs the SDK stage exactly as NVIDIA does (path lengths 0 to about 129 m, the span it was
trained on). `tiled`, this project's extension, slides the same convolutional network along range in overlapping
tiles, each normalised to its own noise floor, to reach drones further out. `scripts/neural_mti_study.py` compares
both with the SVD baseline and this system's band-stop chain for drones at 60 to 400 m of excess path.

```bash
pip install -e /path/to/aerial-isac-sdk[measured]
python -c "from aerial_isac.pipeline.neural_mti.weights import download_weights; download_weights()"
python scripts/neural_mti_study.py --checkpoint checkpoints/neural_mti_v0.1.0.pt
```

**Status.** Runs end to end with an untrained network of the same architecture. The trained weights sit on Hugging
Face, which the build environment cannot reach, so **no NeuralMTI result is published yet**.

### 4. Deploying on O-RAN: dApp, E3 and fronthaul into the GPU

**What it does.** Two ways into a live network: as an E3 dApp beside the DU, and straight from the O-RAN 7.2x
fronthaul into the GPU.

**dApp** (`dapp/droneisac-srs/`, [`dapp_core.py`](droneisac/dapp_core.py), [`e3_client.py`](droneisac/e3_client.py)).
A drop-in `isac_srs` Triton model for NVIDIA's `isac-dapp-002`; the framework and contract stay as NVIDIA ships them.
Tested with NVIDIA's unmodified `e3_agent.cpp` (standalone harness) replaying a trace into the same shared memory and
E3AP ports a live cuBB L1 serves (`scripts/e3_replay_test.py`, steps in
[dapp/droneisac-srs/README.md](dapp/droneisac-srs/README.md)):

| Gate | Result |
|---|---|
| No dropped slots at the trace's pace | 2400 of 2400 slots at 400 slots/s, no gaps in TAI time |
| Bit exact | every IQ row and every UE parameter equal to the trace |
| Same tracks as the offline replay | 72 maps and 18 track frames identical (tracked 1.00, 0 false, RMSE 0.60 m) |
| Shared-memory row copy (210 kB) | 0.8 ms median, 1.8 ms 99th percentile, inside the 2.5 ms slot |

**Fronthaul parser** ([`oran_fh.py`](droneisac/oran_fh.py)). Decodes O-RAN 7.2x U-plane packets (eCPRI, block
floating point per PRB) with array operations only, so the batched parser runs unchanged on CuPy; a field-by-field
parser is the reference. One 100 MHz, 4-antenna cell (`scripts/fronthaul_parser_benchmark.py`, 2-thread CPU):

| IQ width | Packet | Batched = reference | NumPy parse rate | Needed: SRS symbols only / every UL symbol |
|---|---|---|---|---|
| 9 bit BFP | 3844 B | yes | 0.44 Gbit/s | 0.40 / 1.39 Gbit/s |
| 12 bit BFP | 5068 B | yes | 0.52 Gbit/s | 0.52 / 1.83 Gbit/s |
| 14 bit BFP | 5884 B | yes | 0.59 Gbit/s | 0.61 / 2.12 Gbit/s |
| 16 bit, uncompressed | 6564 B | yes | 1.73 Gbit/s | 0.68 / 2.37 Gbit/s |

A trace sent through 9-bit fronthaul and this parser into the dApp still tracks every target with no false tracks.

**Status.** Real time needs the GPU: on the 2-core CPU a 4-UE CPI takes about 1.1 s against a 0.32 s hop, and every
uplink symbol or several cells exceed the CPU parse rate. Not yet run on a live cuBB L1 or a real RU capture; the
DOCA GPUNetIO receive path is a documented contract (`DocaGpuNetIoSource`).

### 5. Camera fusion, target classes, drone height, rotor micro-Doppler

Four Tier 3 features (v0.9.0 to v0.11.0), on synthetic data: the measured dataset holds no drones and no 2x4 array.

**Camera fusion** ([`camera.py`](droneisac/camera.py), [`camera_fusion.py`](droneisac/camera_fusion.py)). Pixel
labels from the dataset's camera files are mapped to the ground with a fitted homography and matched with radio
tracks. Modes `off` (default), `label` (names tracks, never moves them) and `fused` (camera points update tracks,
never start them). Synthetic camera on a 6 m pole, pedestrian (`scripts/camera_fusion_study.py`):

| Scenario | Radio only | Camera fused | Identity purity (label mode) |
|---|---|---|---|
| Nominal | 100 %, 1 track id(s), GOSPA 0.72 m | 100 %, 1 track id(s), GOSPA 0.27 m | 1.00 |
| Pedestrian's radio lost for 2.5 s | 92 %, 2 track id(s), GOSPA 1.19 m | 100 %, 1 track id(s), GOSPA 0.28 m | 1.00 |
| Pedestrian hidden from the camera for 2 s | 100 %, 1 track id(s), GOSPA 0.72 m | 100 %, 1 track id(s), GOSPA 0.30 m | 1.00 |

**Target classes** ([`classify_tracks.py`](droneisac/classify_tracks.py)). Uplink tracks are named drone, pedestrian,
car, robot, bird or unknown from kinematics, height and the Doppler column at the track's range. Held-out synthetic
captures, 5 folds grouped by capture (`scripts/target_class_study.py`):

| Held-out result | Height from the 1 m prior (290 segments) | Height solved, elevation mode (364 segments) | Gate |
|---|---|---|---|
| False drone calls on non-drone segments | 0.9 % | 2.0 % (6 of 297) | at most 2 % |
| Drones recognised | 87.9 % | 89.6 % | at least 90 % |
| Pedestrian, car, robot macro-F1 | 0.82 | 0.85 (0.845) | at least 0.85 |
| Calibration error (ECE) | 0.031 | 0.065 | under 0.05 |
| Accuracy, five classes | 82.8 % | 85.2 % | |

Close to the gates, **not all met** (audit C40, WARN). Main confusions: pedestrian with robot, and a few birds and
robots called drones.

**Drone height from the array** (`height_mode="elevation"`). The UEs and the gNB are all near 1.3 m, so path sums
cannot see height and the default places targets at 1 m. Elevation from the array's rows solves it
(`scripts/height_study.py`, drone at 10, 30 and 60 m height):

| gNB array | Tracked, 1 m prior | Tracked, elevation mode | Height RMSE, elevation mode | Positions under 3 m |
|---|---|---|---|---|
| 2x2 at 0.145 m (dataset) | 22 % | 93 % | 0.39 to 1.07 m | 6 of 6 |
| 2x4 at half wavelength | 33 % | 87 % | 1.16 to 3.23 m | 5 of 6 |
| 2x4 at 0.145 m | 33 % | 100 % | 0.23 to 1.50 m | 6 of 6 |

Roadmap gate A5 (under 3 m) is met by both 0.145 m arrays.

**Rotor micro-Doppler from per-symbol samples** ([`micro_doppler_raw.py`](droneisac/micro_doppler_raw.py)). Symbols
35.7 us apart see blade tips 1 to 4 kHz from the body, which 400 Hz SRS folds away
(`scripts/micro_doppler_study.py`):

| TDD layout | SNR per sample | Drones flagged | Others flagged | Rotor rate within 10 % (v0.13.0 -> v0.14.0) |
|---|---|---|---|---|
| DDDSU, 1 uplink slot | 30 dB | 44 % | 0 % | 0 % -> **100 %** |
| DDDSU, 1 uplink slot | 40 dB | 100 % | 0 % | 22 % -> **100 %** |
| DDDSU, 1 uplink slot | 50 dB | 100 % | 0 % | 22 % -> **100 %** |
| 3 consecutive uplink slots | 30 dB | 89 % | 0 % | 25 % -> **100 %** |
| 3 consecutive uplink slots | 40 dB | 100 % | 0 % | 22 % -> **100 %** |
| 3 consecutive uplink slots | 50 dB | 100 % | 0 % | 22 % -> **100 %** |

Rotor presence works at 40 dB per sample with no false flags. Rotor **rate** works since v0.14.0 (Tier 6 item 6.3):
a multi-rotor fit replaced the single-rotor one, see [section 8](#8-tier-6-detection-micro-doppler-and-weak-drones).

**Drone NeuralMTI tooling** ([`neural_mti_drone.py`](droneisac/neural_mti_drone.py)). Library drones as SDK point
targets in the SDK's own world format, run plan, training hand-over, model card and a hash-checked loader. Training
and publishing need an NVIDIA GPU and a Hugging Face token: **nothing trained or published yet**.

### 6. Alignment with 3GPP and ETSI

**What it does.** Tier 4 (v0.12.0) makes the results comparable with 3GPP's own drone-sensing evaluation and lines
the sensing service up with the Release 20 architecture.

**Result on the TR 38.765 profile** (20 drops, 300 UAVs, UMa-AV, 500 m ISD, 4 GHz, 100 MHz, five UAVs per sector at
25 to 300 m, speeds to 180 km/h, RCS model 1; [docs/TR38765_PROFILE.md](docs/TR38765_PROFILE.md)). Single-CPI
detection meets 4 of the 6 objectives:

| Metric (TR 38.765, gNB monostatic, small UAVs) | Objective | Single CPI | Tracked |
|---|---|---|---|
| Missed detection | 5 % | 14.0 % | 13.7 % |
| False alarm, type 1 (target-free drops) | 5 % | 20.0 % (2 of 10) | 0.0 % |
| False alarm, type 2 (unassociated detections) | 5 % | 1.1 % | 0.4 % |
| Horizontal / vertical error, 90th percentile | 10 m | 0.27 m / 0.18 m | 5.6 m / 3.0 m |
| Velocity error, 90th percentile | 5 m/s | 0.38 m/s (radial) | 25.0 m/s (3-D) |

Misses are mostly slow or crossing drones in the clutter notch; tracked 3-D velocity is poor because one monostatic
site measures only radial speed. Since v0.14.1, hybrid fusion with three neighbouring sites brings missed detection to
2.0 % (met; 2.3 % on a held-out seed, with one more single-CPI false alarm in 10 target-free drops) ([section 8](#tier-6-second-release-v0141-fusion-scheduling-coverage-range)).

| Item | What was added | Result |
|---|---|---|
| 4.1 TR 38.765 profile and scorecard | `droneisac/tr38765.py`, `scripts/tr38765_scorecard.py` | Above; audit C49 (WARN: 2 objectives not met) |
| 4.2 TR 38.901 Rel-19 target channel | `droneisac/isac_channel.py`: UMa-AV LOS probability, path loss and shadow fading per leg, RCS model 1 (-12.81 dBsm, 3.74 dB) | Large-scale part only (no clusters and rays, no stochastic background); audit C48 |
| 4.3 Measurement levels C and D | `droneisac/measurement_levels.py`: delay in 2^k Tc, Doppler as radial velocity in 1 km/h, angles in 0.1 deg; TS 23.032 position and velocity | Level C on the recorded three-site run: RMSE +2.6 %, coverage unchanged; Level D within 1.2 m and 0.5 m/s; audit C50 |
| 4.4 TS 23.137 procedures | `droneisac/sensing_service.py`: request content, gNB selection by coverage, capability and load, Sensing Measurement ID, modify, release, fulfilment | Audit C51; end-to-end chain E12 |
| 4.5 Security and privacy (TR 33.777, ETSI GR ISC 004) | `droneisac/sensing_security.py`: signed tokens with scope and area, AES-256-GCM sealed reports with replay protection, exclusion zones, retention | Audit C52; E12: forged token refused, no plaintext report, 6 tracks in an exclusion zone never exposed |
| 4.6 ETSI compliance matrix | [docs/ETSI_COMPLIANCE.md](docs/ETSI_COMPLIANCE.md): GR ISC 003 and GR ISC 002 clause by clause | 10 met, 8 partly, 1 not met (rain attenuation), 2 not applicable; audit C53 |

#### Sample outputs

From real runs of the v0.12.1 code (`python scripts/tier4_samples.py`, about 4 minutes on a 2-core CPU); files in
[results/tier4_samples/](results/tier4_samples/), snippets shortened with `...` and otherwise unchanged.

**One TR 38.765 drop.** The centre site's three sectors, 15 UAVs at random positions, heights and speeds, one CPI.
13 of the 15 are detected with no false detection. The two misses show the main open item: both fly at under
2 m/s (one at 48 m height, 174 m from the site, one at 270 m height), so their radial speed is under 0.6 m/s and
their echo falls inside the clutter notch.

<p align="center"><img src="results/tier4_samples/tr38765_drop.png" alt="One TR 38.765 drop: detected and missed UAVs, top view and range-height view" width="100%"/></p>

**Scorecard against the six TR 38.765 objectives** (`results/tr38765/scorecard.json`, 20 drops, 300 UAVs, 10
target-free drops). The red line is the objective; below it is met. Single-CPI detection meets the position,
velocity and type-2 false alarm objectives; tracking removes the type-1 false alarms but cannot give a 3-D
velocity from one monostatic site.

<p align="center"><img src="results/tier4_samples/tr38765_scorecard.png" alt="TR 38.765 scorecard: single CPI and tracked against the objectives" width="100%"/></p>

**A sensing report at Level C and Level D** ([level_c_d_report.json](results/tier4_samples/level_c_d_report.json)).
Level C carries each detected path with 3GPP quantisation; Level D carries each object in TS 23.032 fields, here
decoded again next to the value before encoding (error 0.2 to 0.5 m, under 0.1 m/s):

```json
"level_C1": {
  "link": "S1->S1", "paths_in_report": 9,
  "paths": [
    {"kind": "point", "delay_units_2^2Tc": 576, "path_m": 351.319, "radial_velocity_kmh": 10,
     "azimuth_deg": 51.4, "zenith_deg": 52.5, "snr_db": 63.0},
    {"kind": "point", "delay_units_2^2Tc": 859, "path_m": 523.929, "radial_velocity_kmh": -108,
     "azimuth_deg": 40.8, "zenith_deg": 75.4, "snr_db": 55.5},
    ...
"level_D": {
  "reference_point": {"lat_deg": 25.0, "lon_deg": 55.0},
  "objects": [
    {"object_id": 1,
     "ts23032_fields": {"lat_sign": 0, "lat_n": 2330260, "lon_n": 2563225, "alt_dir": 0, "alt_m": 132,
                        "h_speed_kmh": 18, "bearing_deg": 98, "v_dir": 0, "v_speed_kmh": 5},
     "decoded_position_m": [86.044, 108.877, 132.0],   "position_before_m": [86.248, 108.937, 132.291],
     "decoded_velocity_mps": [4.951, -0.696, 1.389],   "velocity_before_mps": [4.873, -0.717, 1.317]},
    ...
"bytes_per_report": {"A_bytes": 26836998.0, "B_bytes": 4702214.0, "C_bytes": 72.4, "D_bytes": 189.6}
```

**A TS 23.137 sensing session** ([sensing_service_flow.json](results/tier4_samples/sensing_service_flow.json)).
An untrusted application (`city-app`) asks through the NEF for UAV sensing over a 250 m circle; four other
requests are refused with the reason; gNB C is left out because it has no sensing resources left; at 0.43 s the
area is modified; every 100 ms the SenF reports whether the QoS is met and exposes only objects inside the area,
never inside the exclusion zone:

```json
"request": {"request_id": "R1", "af_id": "city-app",
  "area": {"center": [300.0, 200.0], "radius_m": 250.0, "altitude_m": [0.0, 300.0]},
  "qos": {"position_accuracy_m": 10.0, "velocity_accuracy_mps": 5.0, "max_missed_detection": 0.15,
          "max_false_alarm": 0.05, "reporting_interval_s": 0.1},
  "time_window": [0.0, 600.0], "target_types": ["uav"], "token": "eyJhbGciOiJIUzI1NiIsInR5...",
  "area_ts23032": {"shape": "ellipsoid point with uncertainty circle", "lat_deg": 25.0018055,
                   "lon_deg": 55.0029718, "radius_m": 250.0, "altitude_m": [0.0, 300.0]}},
"refused": {
  "untrusted AF straight to SenF": "an AF outside the trusted domain must use the NEF",
  "forged token": "not authorised: bad signature",
  "missed-detection limit below capability": "cannot meet the request: A: missed detection 0.14 > limit 0.05; ...",
  ...},
"accepted": {"measurement_id": "SM-000001", "selected_gnbs": ["A", "B"],
  "excluded": "C: no sensing resources left (load 95 %)",
  "links": [["A", "A-sense"], ["A", "B-sense"]],
  "reference_signal": {"pattern": "comb", "comb": 2, "n_prb": 273, "scs_khz": 30.0,
                       "occasions_per_cpi": 128, "periodicity_ms": 0.5}},
"modified": {"ok": true, "version": 2, "effective_from_s": 0.432,
  "history": [{"version": 1, "entities": ["A", "B"], "area": {"center": [300.0, 200.0], "radius_m": 250.0, ...},
               "until_s": 0.432}]},
"frame_5": {"t_s": 0.532, "objects_from_senf_p": 8,
  "fulfilment": {"measurement_id": "SM-000001", "version": 2, "objects_in_area": 7,
    "position_accuracy_met": true, "worst_position_sigma_m": 5.7, "reporting_interval_met": true,
    "in_time_window": true, "missed_detection_declared": 0.14, "false_alarm_declared": 0.05},
  "exposed_to_city_app": {"session_id": "S2", "t": 0.532, "objects": [
    {"object_id": 1, "position_m": [210.0, 50.0, 90.0], "velocity_mps": [24.6, 3.6, 1.9], "class": "unknown"},
    ...  6 objects: object 3 is inside the exclusion zone and never exposed; positions are on the
         10 m grid of the requested accuracy, and confidence and uncertainty are not given to an untrusted AF
```

**A sealed sensing report** ([sealed_report.txt](results/tier4_samples/sealed_report.txt)). What crosses the
link from a gNB (SenE A) to the SenF is ciphertext with a counter that the receiver checks, so a replayed or
altered report is rejected; only the SenF holding the key can open it:

```text
Sealed SenE A -> SenF report (AES-256-GCM): 8-byte counter | 12-byte nonce | ciphertext + tag
2859 bytes, first 96 as hex:
00 00 00 00 00 00 00 01 5a 94 80 a6 91 78 2e d4 03 37 cc 56 6f 6f 19 35 3b 45 83 28 61 62 72 1a
28 d9 d5 e6 64 3e 38 ad f4 46 fc e5 76 3d 34 ab 76 42 8b e5 af 2b 46 c2 d3 5c d4 03 69 ce 5d 14
37 59 e3 aa b2 25 36 0f 11 e8 1d e4 f7 db 4a 30 91 4c ec 95 94 cf 5e b8 86 a7 65 c5 8b 0d 18 2e

The same report after opening (first detection shown):
{"session_id": "S1", "entity": "A", "link": "A->A-sense", "t": 0.0,
 "detections": [{"link": "A->A-sense", "mono": true, "kind": "point", "path": 434.637..., "doppler_hz": -574.09...,
                 "path_rate": 49.174..., "snr_db": 55.02..., "n_lines": 9, ...}], "sync": null, "beam": null}
```

### 7. NVIDIA Aerial Sense: PUSCH sensing, E3 portability, Holoscan, GPU run kit

**What it does.** Tier 5 (v0.13.0) lines the system up with NVIDIA Aerial Sense's four sensing levels and prepares
the first run on NVIDIA hardware. Three items are built and tested here; the items that need an NVIDIA GPU, Hugging
Face or the Holoscan SDK, which this build environment does not have, run on a GPU host with one command.

| Item | What was done | Status |
|---|---|---|
| 5.1 First GPU run and timing | Run kit: GPU against CPU, time per link per CPI (gate 20 ms), range-Doppler timing next to NVIDIA's published 2.4 ms (DGX Spark) and 1.6 ms (GH200) | **needs a GPU**: `tier5_gpu_kit.py --steps gpu` |
| 5.2 Drone NeuralMTI | Run kit: trace (Sionna RT), train from NVIDIA's v0.1.0 weights, study on held-out drone scenes, model card with SHA-256, upload only on request | **needs a GPU and Hugging Face** |
| 5.3 Sensing from PUSCH channel estimates | `pusch_sensing.py`; through NVIDIA's E3 agent, bit exact | **done** (C54 to C56, E13) |
| 5.4 dApp on other E3 implementations | Client side for OpenAirInterface's E3 agent: its shared-memory header and raw-grid stream | **dApp side done** (C57); OAI's agent itself not yet run |
| 5.5 Camera fusion on Holoscan | `holoscan_fusion.py`: the v0.9.0 fusion as Holoscan operators | **stages verified** (C58); Holoscan run needs a GPU |
| 5.6 Measured dataset (chain E11) | Run kit: every labelled Scene B run next to NVIDIA's results, and chain E11 | **needs Hugging Face** |
| 5.7 RU-level raw IQ for rotors | | waits for NVIDIA's RU tools (planned for 2027) |

**Sensing from PUSCH channel estimates** ([`pusch_sensing.py`](droneisac/pusch_sensing.py), Aerial Sense level 2).
To decode a UE's data the gNB estimates its uplink channel on the PUSCH DMRS symbols. Those estimates carry the
same echoes as an SRS sounding, so the SRS chain runs on them, with two additions:

* **Two snapshots per slot.** With DMRS on symbols 2 and 11, each uplink slot gives two channel estimates 0.32 ms
  apart. Each DMRS position forms its own sequence through the clutter chain, and the two maps are summed before
  CFAR. The phase between the two snapshots at a peak measures the Doppler unambiguously to about ±1.5 kHz. That
  picks the right alias of a Doppler folded by the 400 Hz slot rate (±16.5 m/s at 3.6 GHz).
* **Scheduling.** A UE is sensed on the PRBs and in the slots it is given. `fdma` shares the band between the UEs
  in every uplink slot; `tdma` gives each UE the whole band in turn.

On the wire the estimates travel exactly as NVIDIA's E3 agent carries them: PUSCH records of the E3 replay trace,
replayed into the agent's H-estimate ring in shared memory and read from each indication's `h_estimates` reference
([`e3_client.py`](droneisac/e3_client.py), `pusch_slots`). Through NVIDIA's unmodified agent
(`scripts/pusch_e3_test.py`):

| Scheduling | Slots received | H estimates bit exact | Detections live vs offline | Row copy, median |
|---|---|---|---|---|
| FDMA, 4 UEs x 68 PRB | 960 of 960 | 960 of 960 | identical (88) | under 1 ms |
| TDMA, whole band in turn | 960 of 960 | 960 of 960 | identical (98) | 0.14 ms |

**Result against SRS** (`scripts/pusch_study.py`, synthetic Scene B, four UEs, 2x2 panel, two seeds of 4.8 s):

| Scene | Illuminator | Snapshots per UE | Bandwidth | Tracked | False tracks per frame | RMSE | Rates within 1 m/s |
|---|---|---|---|---|---|---|---|
| Ground (Scene B) | SRS every uplink slot (dataset setting) | 400 /s | 98 MHz | 1.00 | 0.00 | 0.30 m | 90 % |
| | SRS every fourth uplink slot | 100 /s | 98 MHz | 0.93 | 0.14 | 0.80 m | 61 % |
| | PUSCH FDMA | 800 /s | 24.5 MHz | 0.80 | 0.40 | 1.40 m | 82 % |
| | **PUSCH TDMA** | 200 /s | 98 MHz | **1.00** | **0.00** | **0.25 m** | **98 %** |
| Fast car, 15 m/s | SRS every uplink slot | 400 /s | 98 MHz | 0.86 | 1.24 | 0.95 m | 56 % |
| | PUSCH FDMA, unfolded / folded | 800 /s | 24.5 MHz | 0.29 / 0.29 | 0.33 / 0.33 | 1.27 m | **88 % / 53 %** |
| | PUSCH TDMA | 200 /s | 98 MHz | 0.53 | 0.48 | 0.42 m | 78 % |

<p align="center"><img src="results/pusch/pusch_study.png" alt="Uplink sensing from SRS and from PUSCH channel estimates" width="100%"/></p>

With the whole band in turn, PUSCH tracks Scene B as well as SRS from every UE in every slot, with one
illumination fewer to schedule. Sharing the band four ways gives 6 m range cells and tracks less well. The DMRS
pair corrects most folded rates (53 % to 88 % right). It does not improve the fast car's tracking: in a 0.32 s
CPI the car moves 4.8 m, which smears its echo over several range cells for every illuminator. Range-walk
compensation is a Tier 6 item. The gate "tracking at least as good as SRS at a higher update rate" is therefore
met on Scene B (TDMA) but not at a higher snapshot rate, and NVIDIA's indoor PUSCH dataset has not been scored
(Hugging Face not reachable).

**dApp on other E3 implementations** (5.4). OpenAirInterface ships an E3 agent (`openair2/E3AP`, on top of the
WINES Lab `libe3` library) whose L1-KPM service model is meant to be wire compatible with NVIDIA's. Reading its
source showed three differences a dApp has to handle, now handled in [`e3_client.py`](droneisac/e3_client.py):

| | NVIDIA E3 agent | OpenAirInterface E3 agent | This client |
|---|---|---|---|
| Shared-memory header | v1.1.0, 200 B, SRS regions appended | cuBB v1.0 (version 1), 64 B | layout chosen by the version field |
| Indication | `protocolData.cells[]`, SRS rows by reference | one flat object, raw grid by reference | both |
| Uplink data | SRS IQ rows, PUSCH H estimates | post-FFT grid `[ant][sym][prb][sc]` FP16 at 1/2048 | `srs_row_from_fh` cuts the SRS symbols out of the grid |
| PUSCH and H-estimate regions | written every uplink slot | one row each, kept for header parity and never written | PUSCH sensing (5.3) needs NVIDIA's agent; on OAI the dApp senses from SRS |

Fed with a grid built the way OAI's producer builds it (int16 samples, FP16 at 1/2048, same layout), the unchanged
dApp core gives track frames identical to the SRS-row path (audit C57). The run against OAI's agent itself is
open: it needs `libe3` and a recent `asn1c` built, which was not possible here.

**Camera fusion on Holoscan** (5.5, [`holoscan_fusion.py`](droneisac/holoscan_fusion.py), Aerial Sense level 3).
The uplink dApp with the v0.9.0 late camera fusion becomes three Holoscan operators: slot source, sensing with
fusion, frame sink. Each operator's work is a plain class, so the same stages run without Holoscan in the
scheduler's order and give track frames identical to the v0.9.0 fusion (audit C58). The Holoscan SDK needs the
NVIDIA driver even to import. On this CPU a track frame takes about 0.45 to 0.6 s against a 0.32 s hop, so the
latency gate needs the GPU.

**GPU run kit** ([`scripts/tier5_gpu_kit.py`](scripts/tier5_gpu_kit.py)). One command on a DGX Spark, GH200 or
CUDA workstation runs 5.1, 5.2, 5.5 and 5.6 and checks each against its gate. A missing prerequisite is reported
as NOT RUN with its reason, never as a pass. It writes `results/tier5/gpu_kit_<host>.md`:

```bash
pip install -r requirements.txt "cupy-cuda13x[ctk]" holoscan
python scripts/tier5_gpu_kit.py --steps gpu holoscan
python scripts/tier5_gpu_kit.py --steps dataset --dataset ~/aerial-isac-srs-iq --download
python scripts/tier5_gpu_kit.py --steps nmti --work ~/nmti-drone --init-checkpoint checkpoints/neural_mti_v0.1.0.pt
```

#### Tier 5 sample outputs

From real runs of the v0.13.0 code (`python scripts/tier5_samples.py --agent build/e3agent_standalone`, about
3 minutes on a 2-core CPU; files in [results/tier5_samples/](results/tier5_samples/), numbers in
[samples.json](results/tier5_samples/samples.json)). All of it is simulation except the transfer through NVIDIA's
agent, which is a real run of NVIDIA's code on synthetic data.

**One link, one CPI, three illuminators.** The same pedestrian and car on the UE 1 to gNB link after clutter removal.
SRS and PUSCH TDMA use the whole band, so their range cells are 1.2 m. PUSCH FDMA has a quarter of the band, so its
cells are 4.9 m and both targets merge into one wide ridge. TDMA's map spans only ±4.1 m/s because one UE transmits
in every fourth slot (100 Hz); faster echoes fold into that window, and the DMRS pair unfolds them.

<p align="center"><img src="results/tier5_samples/pusch_maps.png" alt="Range-Doppler maps from SRS, PUSCH FDMA and PUSCH TDMA on one link" width="100%"/></p>

**Tracks from each illuminator.** Synthetic Scene B, 4.8 s, seed 11, every confirmed track position plotted over the
truth. SRS (RMSE 0.18 m) and PUSCH TDMA (0.30 m) follow both paths closely. PUSCH FDMA also keeps both targets in
this seed (1.00 tracked, no false tracks) but wanders by more than a metre (1.37 m), the cost of 4.9 m range cells.
Across two seeds it tracked 0.80 ([results/pusch/](results/pusch/)).

<p align="center"><img src="results/tier5_samples/pusch_tracks.png" alt="Scene B tracks from SRS, PUSCH TDMA and PUSCH FDMA" width="100%"/></p>

**What the DMRS pair fixes.** Fast-car scene: every detection on the four links, matched to its target, plotted as
reported against true bistatic rate. True rates reach ±30 m/s. A 400 Hz sequence resolves only ±16.5 m/s (shaded),
so SRS and folded PUSCH put the fast echoes on wrong aliases: the red crosses wrapped back into the band, 55 % and
54 % right. With the phase between the two DMRS snapshots, PUSCH gets 88 % right, including the ±30 m/s echoes on
the diagonal.

<p align="center"><img src="results/tier5_samples/pusch_unfolding.png" alt="Reported against true bistatic rate: SRS, PUSCH folded, PUSCH unfolded" width="100%"/></p>

**Through NVIDIA's E3 agent.** 960 slots per scheduling mode replayed by NVIDIA's unmodified agent into its
H-estimate ring and copied out by this client: every slot bit exact, about 204 KiB per slot. The copy takes a median
of 51 µs (FDMA) and 109 µs (TDMA), against a 500 µs slot. A few copies on this shared 2-core CPU take longer than a
slot (99th percentile 0.17 and 0.55 ms); the ring is 140 rows deep, so none was lost.

<p align="center"><img src="results/tier5_samples/pusch_e3_transfer.png" alt="Copy time per slot out of the H-estimate ring, FDMA and TDMA" width="100%"/></p>

**Where a dApp finds its data.** The shared memory as each E3 agent lays it out. NVIDIA's sizes come from its live
header; OAI's come from its source. NVIDIA writes SRS rows and PUSCH channel estimates. OAI writes the post-FFT grid
and keeps small PUSCH and H-estimate regions only for header parity. The client reads the version field to pick the
layout, and cuts the SRS symbols out of OAI's grid for the same dApp core.

<p align="center"><img src="results/tier5_samples/e3_memory_layouts.png" alt="Shared-memory layouts of NVIDIA's and OpenAirInterface's E3 agents" width="100%"/></p>

**Camera fusion as a Holoscan graph.** The three operators, and the time the SensingFusion stage takes per track
frame on this CPU, run by the local scheduler. All 15 frames are identical to the v0.9.0 fusion. A frame takes a
median 0.41 s, over the 0.32 s hop, so real time needs the GPU run in the kit.

<p align="center"><img src="results/tier5_samples/holoscan_graph.png" alt="Holoscan camera fusion graph and time per track frame" width="100%"/></p>

**The GPU run kit on a machine without a GPU** reports, rather than passes, what it cannot run
(`results/tier5/gpu_kit_<host>.md`):

```text
# Tier 5 GPU run kit, vm

droneisac 0.13.0, 2026-12-15 12:24

| Item | Status | Gates |
|---|---|---|
| 5.1 | NOT RUN | no usable NVIDIA GPU (gpu_check.py exit 1): Python 3.13.18 NumPy 2.5.3 CuPy not importable: No module named 'cupy' Install: pip install 'cupy-cuda13x[ctk]' (or cupy-cuda12x[ctk] on CUDA 12) |
| 5.5 | NOT RUN | Holoscan SDK not importable (pip install holoscan; needs the NVIDIA driver) |
| 5.6 | NOT RUN | --dataset not given (local copy of nvidia/aerial-isac-srs-iq) |
| 5.2 | NOT RUN | step trace failed: tracing needs Sionna RT: Python package 'sionna' is not available here |
```

---

### 8. Tier 6: detection, micro-Doppler and weak drones

**What it does.** Tier 6 (v0.14.x) improves detection, classification, fusion and scheduling. Release v0.14.0 delivered
the three detection items; v0.14.1 adds fusion across sites, the sensing scheduler, 360-degree sector pooling and
long-range cases ([below](#tier-6-second-release-v0141-fusion-scheduling-coverage-range)). The classifier upgrade
(6.2, v0.14.2) needs a GPU to train.

**Added value at a glance** (same scenes, same seeds, v0.13.0 against v0.14.0, simulation on CPU):

| What it fixes | Measure | v0.13.0 | v0.14.0 |
|---|---|---|---|
| Rotor lines reported as targets | False tracks per frame, rotor drone through the dApp (chain E8) | 5.33 | **0.07** |
| | Drone tracked / classed as drone (chain E8) | 100 % / 8 of 15 frames | 100 % / **13 of 15 frames** |
| Rotor rate wrong for 4-rotor drones | Rotor rate within 10 % (chain E9, 9 drones) | 3 of 9 | **9 of 9** |
| | Rotor rate within 10 %, micro-Doppler study (40 dB, both TDD layouts) | 22 % | **100 %** |
| Small drone under the CFAR threshold | Frames with the weak drone seen on 2+ of 4 links (opt-in TBD) | 48 % | **86 %** |
| | Tracks on a drone-free scene with TBD on | | identical |
| Cost on earlier results | Scene B position error, impaired capture (regression G6) | 0.224 m | 0.240 m |
| | Ground scene GOSPA (chains E3 to E7) | 0.32 m | 0.48 m |

![False tracks before and after the micro-Doppler merge](results/tier6_samples/e8_frames.png)

The left map is v0.13.0: every rotor line becomes a detection, and lines matched across UEs scatter ghost tracks up to
40 m away. The middle map is v0.14.0 on the same capture: two clean tracks on the truth paths. Right: false tracks
per frame.

| Item | What was done | Status |
|---|---|---|
| 6.1 Micro-Doppler-aware detection | A weaker peak at a stronger one's path (within 1.6 m) whose antenna snapshot points the same way (correlation 0.8 or more) is a rotor or limb line of that target: merged into it, its rate and power kept as the detection's micro-Doppler signature. On by default in every detector (`srs_sensing`, `srs_gpu`, `pusch_sensing`); replaces the same-path floor | **done** (C59, chain E8 now PASS) |
| 6.3 Rotor-rate fix | Body removed as one Doppler tone over the whole window, then a multi-rotor dictionary fit (any blade count) with an octave check | **done** (C60, chain E9 now PASS) |
| 6.5 Track-before-detect | `tbd.py`: dynamic programming over each link's range-rate maps, the path forced to follow the measured rate; threshold from noise streamed through the same processing; strong targets and their sidelobes left to CFAR; TBD-made tracks confirmed only by M-of-N hits | **opt-in** (C61 WARN): finds the weak drone per link, small gain end to end |

**6.1: rotor lines merged, not dropped.** Spinning blades spread a drone's echo over many Doppler bins at its own path
length. Reported one by one and matched across UEs, they made ghost tracks (5.3 per frame on chain E8). The v0.11.2
same-path floor dropped weaker peaks and was off by default, because a weaker real target on the same path would go
too. The merge also checks direction: two real targets on one path but at different angles stay apart. Chain E8 with
default settings: **false tracks 5.33 -> 0.07 per frame**, drone tracked every frame, height RMSE 1.77 m (gate 3 m),
classed drone in 13 of 15 frames (was 8). The 1 m height-prior mode (v0.8.0 default, for ground targets) no longer
tracks the 8 m drone by chance associations of rotor lines (100 % -> 13 %), as it should not: drones need
`height_mode="elevation"`.

**6.3: why rotor rate failed and what fixed it.** A quadcopter has four rotors at one rate but different phases;
v0.13.0 fitted one two-blade rotor and missed 2 of 3 drones. Two causes: the blades together echo as strongly as the
body, so removing the body slot by slot also removed part of the rotor signal; and with one uplink slot every 2.5 ms,
blade-pass rates F and 400 - F Hz look alike (60 and 140 rev/s are such a pair). The body is now removed as one tone
over all slots, and each rotor is modelled as ``sum_b exp(j k cos(2 pi f t + phi + 2 pi b / n))`` over a grid of
phases: inside a slot the micro-Doppler sweeps at a speed relative to its width of ``2 pi f``, whatever the blade
length, which separates the aliases. Rotor rate within 10 %: chain E9 **3 of 9 -> 9 of 9**; the micro-Doppler study
**22 % -> 100 %** at 40 dB; on a wider sweep (40 to 230 rev/s, 2 and 3 blades, 25 and 40 dB) 35 of 38 flagged cases.

**6.5: track-before-detect, honest result.** Per link the recursion keeps the best score of any admissible path:
the measured bistatic rate is the time derivative of the excess path, so a real target moves ``rate x hop`` metres
of path between CPIs and noise does not. Calibrating the threshold took three corrections, each measured on a
drone-free capture: noise streamed through the same window, FFTs and CFAR (the two-fold oversampling correlates
cells, and overlapping CPIs correlate maps), the antenna number matched to the data's own spread, and strong targets
with their range sidelobes blanked before the recursion. On a plastic quad 13 dB weaker than chain E8's drone, the
frames in which 2 or more of 4 links see it rise from 48 % (CFAR) to 86 % (TBD), with drone-free tracks identical
(C61). End to end the gain is small, because weak detections fuse into poor positions on the 2x2 panel
(`scripts/tbd_study.py`, 3 seeds, dApp path):

| Drone echo | Drone tracked, CFAR -> TBD | False tracks per frame, CFAR -> TBD |
|---|---|---|
| -20 dB | 0.83 -> 0.85 | 0.94 -> 1.12 |
| -24 dB | 0.48 -> 0.54 | 0.64 -> 0.57 |
| -28 dB | 0.70 -> 0.77 | 0.40 -> 0.29 |
| none (drone-free) | | 0.03 -> 0.02 |

So TBD ships off by default (`MultiUeConfig(tbd=TbdConfig())` turns it on). The fusion across sites of v0.14.1 (item
6.4) runs on the TR 38.765 profile; bringing it to this uplink chain, to turn the per-link gain into tracks, is open.

#### Tier 6 sample outputs

From `python scripts/tier6_samples.py` on the v0.14.0 code ([`results/tier6_samples`](results/tier6_samples)): rotor rate, one link's range-rate map with the merged lines, the TBD study and the per-link view.

![Rotor rate, v0.13.0 against v0.14.0](results/tier6_samples/rotor_rate.png)

![Rotor lines merged into their target](results/tier6_samples/md_merge.png)

![Track-before-detect study](results/tier6_samples/tbd_study.png)

![Weak drone per link, CFAR against track-before-detect](results/tier6_samples/tbd_links.png)

Per link, TBD fills two long gaps on UE ..0001 where the drone is under the CFAR threshold (blue), so it is seen on
2 or more links in 86 % of CPIs instead of 48 %. Turning those detections into an accurate track
still needs soft fusion in the uplink chain.

#### Tier 6, second release (v0.14.1): fusion, scheduling, coverage, range

| Item | What was done | Gate | Status |
|---|---|---|---|
| 6.4 Soft and hybrid fusion across sites | The TR 38.765 profile can add 3 or 6 neighbouring sites (the sector facing the centre cell). Hybrid fusion: the centre site's detections stand alone; neighbour detections and the centre's weak candidates (a second, looser CFAR level) count when two sites support them with enough summed SNR, or when one neighbour sees a clear echo | missed detection down 3 points or more, false alarms not up | **met**: 15.0 % -> **2.0 %**, false alarms 30 % / 2.2 % -> 30 % / 1.9 %; held-out seed 2: 16.0 % -> 2.3 %, single-CPI type-1 false alarm 30 % -> 40 % (one drop of 10), tracked false alarms not higher (C62) |
| 6.6 Sensing scheduler with communication cost | `sensing_scheduler.py`: resource share and throughput lost per CPI length and refresh period; detection measured on the profile at 16 to 128 ms CPIs; the shortest CPI that meets 5 % missed detection per TS 22.137 refresh rate | a TS 22.137 refresh rate at 5 % or less overhead | **met** with hybrid fusion: categories 1, 2 and 4 (1, 0.2, 0.1 s) at 0.5 %, 2.3 %, 4.6 % (C63) |
| 6.7 Three sectors pooled into 360 degrees | `localize.pool_sectors` (from the v0.12.0 profile, now general) and `scenario.three_sector_site` | no coverage hole in a full azimuth sweep | **met**: 36 of 36 bearings, 0 duplicates (one sector: 19 of 36) (C64) |
| 6.8 Long range and high altitude | `scripts/long_range_study.py`: 180 UAVs in six ground-range bands to 3 km, heights 25 to 300 m | results per range and height band against the TR 38.765 objectives | **reported** (C65 WARN: one site meets no band's 5 % missed-detection objective) |

**Added value at a glance** (v0.14.0 against v0.14.1, same profile, simulation on CPU):

| What it fixes | Measure | v0.14.0 | v0.14.1 |
|---|---|---|---|
| Drones crossing a site's beam fall in its clutter notch | TR 38.765 missed detection, single CPI (300 UAVs, seed 0) | 15.0 % (objective 5 %, not met) | **2.0 % (met)**, hybrid fusion with 3 neighbour sites |
| | Missed detection, tracked | 12.7 % | **1.0 %** |
| | False alarm type 1 / type 2, single CPI | 30 % / 2.2 % | 30 % / **1.9 %** (held-out seed 2: 30 -> 40 % / 4.6 -> 4.0 %) |
| No cost of sensing reported | Resource share for a 0.1 s refresh (TS 22.137 category 4) at 2 % missed detection | not modelled | **4.6 % per site, 17 Mbit/s** of a 371 Mbit/s cell (assumed 5 bit/s/Hz) |
| A one-sector site is blind behind itself | Bearings detected in a 360-degree sweep, duplicates | 19 of 36 | **36 of 36, 0 duplicates** |
| Range limits unknown | Missed detection by ground range, one site | not measured | 17 % (0.25-0.5 km), 10 % (0.5-1), 23 % (1-1.5), 43 % (1.5-2), 77 % (2-2.5 km); 100 % beyond 2.5 km (comb-2 range ambiguity) |

![Fusion across sites on the TR 38.765 profile](results/tier6_samples/site_fusion.png)

The hybrid thresholds were tuned on seeds 0 and 1; on seed 2, which tuning never saw, missed detection goes from
16.0 % to 2.3 % (tracked 14.7 % to 2.0 %), with one more single-CPI type-1 false alarm (3 to 4 of 10 target-free
drops) that tracking removes. Hard fusion (the union of every site's decisions) also finds the missed drones, but doubles the single-CPI false alarms
(30 % to 60 %). Hybrid fusion keeps them at the centre site's level: a neighbour's detection needs a second site's
support, or a clear echo. Tracked 3-D velocity was still poor in this release (23 m/s at the 90th percentile);
[v0.15.0](#v0150-fast-targets-in-the-uplink-chain-3-d-velocity-from-several-sites) combines the sites' radial speeds.

![Sensing scheduler](results/tier6_samples/scheduler.png)

At one site, a longer CPI narrows the clutter notch (Doppler floor 7.0 m/s at 16 ms, 1.8 m/s at 64 ms, 0.9 m/s at
128 ms): missed detection falls from 29 % to 16 % to 10 %, never to the 5 % target, and 128 ms does not fit a 0.1 s
refresh. Fusion across sites is what meets it, at the profile's 64 ms CPI. TS 22.137 category 3 (0.05 s refresh)
needs a CPI of 32 ms or less with fusion, not yet measured.

![Full azimuth sweep around one site](results/tier6_samples/sector_sweep.png)

Without pooling, a neighbouring sector sees the drone through its back lobe at the right range and Doppler but the
wrong angle: 21 duplicate reports and 52 other detections in the sweep. Pooling keeps the strongest copy.

![Long range and high altitude](results/tier6_samples/long_range.png)

One site with a small UAV (RCS about -13 dBsm): missed detection rises past 1 km and position errors pass the 10 m
objective near 1.5 km; low drones (25 to 100 m) are missed most, the Rel-19 channel's lower line-of-sight probability
near the ground. Fusion across sites (6.4) and longer CPIs (6.6) are the levers; a sparser comb or a longer symbol
would extend the 2.5 km ambiguity.

#### v0.15.0: fast targets in the uplink chain, 3-D velocity from several sites

Two options, both off by default, so every earlier result stands as published.

**Range migration search** (roadmap item 8.1, `SrsDetectionConfig(migration="search")`, SRS and PUSCH). A 15 m/s car
crosses several metres of path inside one 0.32 s processing interval and its Doppler drifts, so the plain
range-Doppler map smears its echo and folds its speed. The search refocuses the echo:

1. a keystone transform removes the range walk, one per Doppler fold;
2. a bank of path accelerations removes the Doppler drift;
3. each echo found is subtracted, and the remainder is searched once more for weaker targets beside it;
4. the links settle the Doppler fold together, because all of them must agree on one velocity.

| Share of time tracked (held-out seeds 12 and 13) | SRS 400/s | SRS 100/s | PUSCH in turn, whole band | PUSCH, quarter band |
|---|---|---|---|---|
| 15 m/s car, loop with instant corners (gate scene, 0.9 asked) | 0.33 to **1.00** | 0.52 to **0.98** | 0.84 to **0.93** | 0.12 to 0.74 (**not met**) |
| 15 m/s car, straight road | 0.36 to **1.00** | 0.50 to **1.00** | 1.00 to 1.00 | 1.00 to 1.00 |
| Pedestrian beside the car, loop scene | 0.97 to 1.00 | 0.12 to 0.60 | 0.21 to 0.86 | 0.45 to 0.43 |
| False tracks per frame, loop scene | 0.53 to 0.47 | 0.55 to 1.05 | 0.33 to 0.45 | 0.03 to 0.69 |
| 4 m/s car and pedestrian, both tracked | 1.00 to 1.00 | 0.95 to 0.97 | 1.00 to 1.00 | 0.73 to 1.00 |

![Range migration search](results/migration/migration_study.png)

**Sample: what the search does to one echo.** A synthetic echo at 60 m, 29 m/s and 12 m/s² (one car, no other target).
The plain map smears it and folds its speed; the refocused map shows one peak, 5.5 dB stronger, at the
true path and speed.

![One echo, plain and refocused](results/v0150_samples/refocus.png)

**Sample: tracks on the straight road** (SRS at 400 slots/s, held-out seed 12, 14 frames). Without the search the car
is tracked in 5 and 18 false track positions appear; with it, in all 14, with none.

![Tracks with and without the search](results/v0150_samples/tracks.png)

**What it does not solve.** PUSCH on a quarter of the band misses the gate on the loop scene: 24 MHz leaves cells of
about 12 m and 6 dB less energy. False tracks rise for three of the four illuminators on that scene, and at 100
slots/s also on slow scenes (0.14 to 0.67 per frame), because neighbouring folds differ by only about 1 dB there. The
loop turns its corners in no time, which no real car can do. The search takes about 4 s per link and interval on a
2-core CPU, and the dApp's batched path does not support it yet. Parameters were chosen on seed 11.

**3-D velocity from several sites** (`Profile(velocity="sites")`, TR 38.765 profile with neighbour sites). One site
measures only the speed towards itself. Now each site's radial speed updates the same track:

| Tracked drones, 90th percentile, held-out seed 2 | v0.14.1 | Speeds from all sites | Objective |
|---|---|---|---|
| 3-D velocity error | 23.3 m/s | **0.76 m/s** | 5 m/s |
| Horizontal error | 5.3 m | **0.52 m** | 10 m |
| Vertical error | 3.2 m | **0.39 m** | 10 m |
| Missed detection, type-1 and type-2 false alarms | 2.0 %, 0 %, 0.6 % | unchanged | 5 % |

![3-D velocity from several sites](results/site_fusion/site_velocity.png)

**Sample: one drop, every drone's velocity** (seed 3, one drop only; the table above holds the full study). The speed
towards one site leaves most of the velocity unknown; the speeds from four sites fix all of it: median 3-D error
13.1 to 0.33 m/s.

![Velocity of every drone in one drop](results/v0150_samples/velocity.png)

With it, tracked results with 3 neighbour sites meet **all six TR 38.765 objectives** in simulation; the single-CPI
type-1 false alarm (40 % on this seed) still does not.

### 9. Tier 7: output for counter-drone systems (SAPIENT, identity)

Counter-drone systems combine sensors of many makers in one *fusion node*. SAPIENT (BSI Flex 335 v2.0) is the UK
standard for that interface: Protobuf messages over TCP. Since v0.16.0 the system can join such a network as one radar
node (roadmap item 7.1, `droneisac/sapient.py`), fed by the uplink dApp or by the 3GPP sensing function.

```mermaid
sequenceDiagram
    participant S as ISAC system (radar node)
    participant F as Fusion node or middleware
    S->>F: Registration (what the node is, sees and classifies)
    F->>S: Registration acknowledgement
    S->>F: Status report (then at a fixed interval)
    loop every track frame
        S->>F: Detection report per confirmed track
    end
    F->>S: Task (Status, Registration, Start, Stop)
    S->>F: Task acknowledgement, accepted or rejected with a reason
    S->>F: Status "goodbye"
```

```python
from droneisac.sapient import GeoFrame, SapientClient, SapientNode

node = SapientNode("Site 1", GeoFrame(lat_deg=25.0, lon_deg=55.0, alt_m=5.0), height_measured=False)
with SapientClient(node, "fusion-node.example", 5020) as link:
    for frame in track_frames:                  # from SrsDappCore.take_frames()
        link.send(node.from_dapp(frame))        # or node.from_result(result) for the sensing function
```

| Our track | In the detection report |
|---|---|
| Track number | `object_id`, one ULID while the track lives; a last report with state "lost" when it ends |
| Position, accuracy | WGS84 longitude, latitude, height, with one-sigma errors (exact conversion, Earth's curvature included) |
| Velocity | East, north, up in m/s |
| Class, confidence | Core taxonomy: multirotor is Air Vehicle / UAV Rotary Wing, bird is Animal / Bird, and so on |
| Updates, supporting links, camera match | `track_info` and `object_info` |

**Live test** (`scripts/sapient_test.py`, simulation): tracks of three scenes went over TCP through **Apex, the
middleware published by the standard's authors at Dstl, unmodified and with all nine of its message checks on**, to a
small fusion node that compared them with the originals.

| Scene | Track reports sent | Arrived | Refused | Largest position error added |
|---|---|---|---|---|
| Uplink dApp, drone and pedestrian, height measured | 31 | 31 | 0 | 7 mm |
| Uplink dApp, pedestrian and car, height not measured | 30 | 30 | 0 | 6 mm |
| Sensing function, eight targets, three sites, with identities | 722 | 722 | 0 | 8 mm |

A message with two faults put in on purpose was refused, tasks were answered, and an unknown task was rejected. Of 30
fields in our outputs, 23 are sent and 7 are listed as not sent, each with its reason (`FIELD_MAP`). Real messages:
[sample_messages.json](results/sapient/sample_messages.json).

**Sample: the picture at the fusion node.** Drawn only from the messages it decoded: 224 detection reports of 8 objects in
3 s (downlink scene, three sites, simulation). Each track starts unclassified and gets its class after a few frames. The
classes shown are the system's own verdicts, not the truth.

![Tracks as the fusion node receives them](results/sapient/fusion_node_map.png)

**Sample: one live session**, uplink scene, every message at its own time. Hollow dots: the unknown task is rejected, and
at the end the tracks are reported lost and the node says goodbye.

![Messages of one live session](results/sapient/session.png)

**Rules built in.** A height that comes from a prior is left out rather than sent as a measurement. A track that enters
an exclusion zone goes silent, without the "lost" report that would give it away. The number of track updates is sent as
a count, not as a detection probability, which the tracker does not estimate.

#### Identity check: is the drone declared? (v0.16.1)

In many countries drones must broadcast an id and position (Remote ID, about once per second), and a 5G network can know
the drones it serves (3GPP TS 23.256). `droneisac/identity.py` compares both with the radar tracks (roadmap item 7.2) and gives every
track one flag:

| Flag | Meaning |
|---|---|
| `cooperative` | A declared drone is at this place and moves like the track. The id is attached, marked *self-declared* (Remote ID) or *authenticated by the network* |
| `non_cooperative` | Seen for at least 4 s, and nobody declares it |
| `not_applicable` | Classified as a bird, person or vehicle, which carries no id |
| `pending` | Too early, not clear between two drones, or no identity feed at all |

It also raises an alert when the radar contradicts a declaration: a declared position with no drone there, one id in two
places, two ids on one drone, or an old message sent again. Flags and alerts go out over SAPIENT.

**Test gate:** 95 % or more of the tracks matched correctly, and a spoofed position flagged. **Met**, on synthetic identity
feeds. Two sets of 300 scenes that were not used for tuning (8 to 25 drones each, modelled tracks):

| | First set | Second set |
|---|---|---|
| Tracks with the right verdict (gate 95 %) | **96.5 %** | **97.0 %** |
| Left open | 2.8 % | 2.0 % |
| Wrong verdict | 0.8 % | 1.0 % |
| of which a wrong id attached | 0.2 % | 0.3 % |
| Drone that shifts its position by 50 to 300 m: alert | **99.7 %** | **99.7 %** |
| Declared drone that does not exist: alert | 100.0 % | 99.7 % |
| Copied id: alert | 95.3 % | 94.7 % |
| Honest drone with a false alarm | 0.5 % | 0.6 % |
| For comparison: nearest declared position, best distance limit (40 m) | 92.4 % | 92.0 % |

**Against simple matching.** Giving each track the nearest declared position never reaches the gate, whatever distance limit is
chosen: a tight limit loses honest drones, a wide one attaches ids to the wrong tracks.

![Identity check against nearest-position matching](results/identity/identity_methods.png)

##### Identity sample outputs

**Sample: verdict on every track** of the radar chain, after 8 s.

![Verdict on every track of the radar chain](results/identity/identity_map.png)

**On the radar chain** (three sites, eight targets, two runs) 15 of 16 tracks got the right verdict and the other was left
open; the false position was flagged in both runs, with the right track named as its likely sender.

**Sample: the same run over time.** Birds and vehicles are cleared after 0.5 s. Declared drones are confirmed after about 3 to
4 s, the undeclared one at 4.2 s and the lying one at 5.8 s; the alerts start at 4.0 s and 4.7 s. Track 2 broke at 3.7 s and
its drone came back as track 9, which had to be confirmed again.

![When each track gets its verdict](results/identity/identity_timeline.png)

**Sample: how large a false position must be.** The limit follows the accuracy that the drone itself declares.

![How large a false position must be to be seen](results/identity/identity_offset.png)

**Sample: what the fusion node receives** (another run of 9 s, shortened; the field names are SAPIENT's). The alert gives the
false position and points to the track that probably sent it:

```json
{"timestamp": "2027-01-15T08:00:06.332Z",
 "alert": {"alert_type": "ALERT_TYPE_WARNING", "status": "ALERT_STATUS_ACTIVE",
           "description": "Declared position without a drone (remote_id, id LIAR)",
           "location": {"x": 55.0031233, "y": 25.002199, "z": 110.51},
           "associated_detection": [{"object_id": "01MCC5RM00D355W0B00Z8HZA7B"}]}}
```

A drone whose declaration fits its track, 5.7 m apart:

```json
{"timestamp": "2027-01-15T08:00:08.932Z",
 "detection_report": {"object_id": "01MCC5RM00Y3TYCS5ZV1ZDP7WN", "id": "SN-4",
   "location": {"x": 55.0025547, "y": 25.0022315, "z": 123.81},
   "object_info": [{"type": "identity", "value": "cooperative"},
                   {"type": "identity assurance", "value": "self-declared"},
                   {"type": "declared position offset", "value": "5.68"}],
   "classification": [{"type": "Air Vehicle", "sub_class": [{"type": "UAV Fixed Wing", "confidence": 0.89}]}]}}
```

Both alerts and one full report per kind of verdict: [sample_messages.json](results/identity/sample_messages.json), made by
`scripts/identity_samples.py`; the figures come from `scripts/identity_figures.py`.

**What it does not do.**

* It shows that a declared *position* is false, not that an *identity* is genuine: a drone that sends someone else's id from its
  own true position passes. Remote ID is usually unsigned.
* Small lies pass: nine in ten are caught from 15 m at 3 m declared accuracy, 30 m at 10 m and 80 m at 30 m.
* A drone that lies about its position while another flies 8 to 20 m beside it is itself called non-cooperative in only
  57 % to 62 % of cases; the alert still comes.
* An honest drone that the radar misses inside its coverage raises an alert too. That was so for all 116 such drones, 2 % of the honest ones.
* Synthetic feeds only: no real Remote ID receiver and no operator network connected. The message decoder agrees with the open
  reference library on 20,000 random messages in both directions. The operator's name and place are never decoded.

#### Status of the SAPIENT item

**What is open.** The official **test harness has not been run**: it is a Windows program. Its published rules for these
messages are transcribed in `droneisac.sapient.check`, but that is not the harness, so item 7.1 counts as partly done.
On a Windows PC: start the harness, then `python scripts/sapient_test.py --connect <host>:<port>`. SAPIENT defines no
security of its own; use a protected network or a TLS tunnel.

## System architecture

The design follows the 3GPP TS 23.137 functional split in a vendor-agnostic layout. Each gNB site keeps its normal
**access RU** and adds a **receive-only sensing RU** a few metres away. An **O-RAN 7.2x fronthaul tap** feeds the
sensing RU's IQ to an **edge NVIDIA GPU**, which reports detections to the core-side **Sensing Function** (SenF-C
and SenF-P); the NEF exposes results to applications.

### High-level design

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/hld-logical-architecture-dark.png"/><img src="docs/diagrams/hld-logical-architecture.png" alt="High-level design" width="100%"/></picture></p>

<p align="center"><sub><b>Figure 1.</b> High-level design: one gNB site (SenE) and the core-side sensing functions. Editable source: <a href="docs/diagrams/src/diagrams.py">diagrams.py</a></sub></p>

### Low-level design (site)

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/lld-site-hardware-dark.png"/><img src="docs/diagrams/lld-site-hardware.png" alt="Low-level design, site" width="100%"/></picture></p>

<p align="center"><sub><b>Figure 2.</b> Low-level design of one site, links L1 to L12. Editable source: <a href="docs/diagrams/src/diagrams.py">diagrams.py</a></sub></p>

### Data sources and NVIDIA Aerial interoperability

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/hld-nvidia-integration-dark.png"/><img src="docs/diagrams/hld-nvidia-integration.png" alt="Data sources and NVIDIA Aerial interoperability" width="100%"/></picture></p>

<p align="center"><sub><b>Figure 3.</b> Live fronthaul IQ, the simulator, NVIDIA E3 replay traces and the E3 agent all feed the same sensing chains. Editable source: <a href="docs/diagrams/src/diagrams.py">diagrams.py</a></sub></p>

Legend for all diagrams: blue = RAN, green = edge GPU processing, purple = core / sensing function,
grey = external, orange = timing, dashed grey = standard RAN out of scope, dashed green = optional NVIDIA Aerial component.
Colours and type follow GitHub's Primer palette, and each figure switches automatically between a light and a dark version with your GitHub theme.
Every link is labelled with its LLD identifier (L1 to L12) and its interface or protocol (O-RAN 7.2x eCPRI, PTP G.8275.1, F1, NG, SEN1, SEN3, N33, E3).

Full documents:

* **[HLD.md](docs/HLD.md)** (DISAC-HLD-001, Issue 2.6): goals, system context, TS 23.137 mapping, sensing modes, deployment, NVIDIA Aerial interoperability, data flow, design decisions, performance, risks, glossary
* **[LLD.md](docs/LLD.md)** (DISAC-LLD-001, Issue 2.7): interface catalogue L1 to L12, waveforms, downlink GPU pipeline, uplink SRS and PUSCH pipelines, E3 trace format, message schemas, KPI definitions, timing budget, failure handling, module map, verification matrix
* **[REQUIREMENTS.md](docs/REQUIREMENTS.md)**: minimum hardware, per-link requirements, standards per link, software stack, KPIs
* **[ROADMAP.md](docs/ROADMAP.md)**: phases, multi-band plan, engineering backlog
* **[TR38765_PROFILE.md](docs/TR38765_PROFILE.md)** and **[ETSI_COMPLIANCE.md](docs/ETSI_COMPLIANCE.md)**: the 3GPP evaluation profile and the ETSI clause-by-clause matrix
* **[GPU_SETUP.md](docs/GPU_SETUP.md)**: driver, CUDA and CuPy requirements, install and verification on NVIDIA GPUs
* **[AUDIT.md](docs/AUDIT.md)** and **[FUNCTION_AUDIT.md](docs/FUNCTION_AUDIT.md)**: audit checks C01 to C58, bugs found and fixed, open issues, function-level coverage

## Running on NVIDIA GPUs

Every array operation goes through one backend module ([`droneisac/backend.py`](droneisac/backend.py)) that selects
**CuPy** when a CUDA device is available and NumPy otherwise, so the same pipeline runs on a DGX Spark, a GH200 or a
workstation GPU without changes. Small per-target steps stay on the CPU. **The published results were produced on a
CPU** (no NVIDIA GPU in the development environment); `scripts/gpu_check.py` verifies the GPU path against the CPU
on first run.

### What runs on the GPU

| Stage | Operation | GPU implementation | Data per link per CPI |
|---|---|---|---|
| Channel synthesis (simulation) | target, clutter, leakage, noise on 32 x 128 x 1638 REs | RE-grid assembly in CuPy elementwise kernels, cuBLAS matrix products and `cupy.random`; per-scatterer slow-time sums on the CPU (small) | 27 MB complex64 |
| Fronthaul tap | AGC, 16-bit and block floating point quantization | CuPy elementwise and reductions | 27 MB |
| Stage 1: sync | direct-path timing and CFO estimation and correction | cuFFT + elementwise | 32 x 128 samples |
| Stage 1: periodogram | MTI, Hann windows, range IFFT (2048), Doppler FFT (128), 8 x 4 beam FFT | batched cuFFT (C2C, complex64) | 4,096 + 52,480 + 209,920 FFTs |
| Stage 1: clutter map | zero-Doppler beam map per transmit beam | cuFFT + reductions | 32 x 1640 |
| Stage 2: detection | 2D CA-CFAR, rotor stripe CFAR, hover change detector | `cupyx.scipy.ndimage.uniform_filter1d` (float32), reductions | 128 x 1640 map |
| Stage 2: maps | range-azimuth map | cuFFT | 64 x 1640 |
| Stage 2: output | detection peaks and antenna snapshots | one device-to-host copy per CPI | a few kB |
| SenF-P (CPU) | fusion, tracking, classification | NumPy / scikit-learn | detections only |

The heavy maths stays in GPU memory from the IQ samples to the detection list; only a few kilobytes per link
per CPI return to the CPU. By a rough count, Stage 1 is about 1 GFLOP per link per 64 ms CPI, about
15 GFLOP/s per link in real time, which is a small fraction of any of the target GPUs.

### Supported NVIDIA platforms

| Platform | Architecture | Install | Role |
|---|---|---|---|
| NVIDIA DGX Spark | GB10 Blackwell (sm_121), aarch64, CUDA 13 | `pip install "cupy-cuda13x[ctk]"` | edge sensing processor per site (1 to 3 links) |
| NVIDIA GH200 | Hopper (sm_90), aarch64 | `pip install "cupy-cuda13x[ctk]"` | multi-carrier, massive MIMO, multi-band |
| Workstations / servers | RTX 20 to 50 series, data-centre GPUs | `pip install "cupy-cuda13x[ctk]"` (driver 580+) | development and offline studies |
| Older GPUs (Pascal, Volta) | sm_60, sm_70 | `pip install "cupy-cuda12x[ctk]"` (driver 525+) | development only |

Requirements: NVIDIA driver 580+ (CUDA 13) or 525+ (CUDA 12), Python 3.10 to 3.14, NumPy 2.0 to 2.4,
CuPy 14. Full details and troubleshooting in **[GPU_SETUP.md](docs/GPU_SETUP.md)**.

### Run and verify on the GPU

```bash
pip install -r requirements.txt "cupy-cuda13x[ctk]"
python -c "from droneisac import backend as B; print(B.device_name())"   # prints your GPU, e.g. NVIDIA GB10
python scripts/gpu_check.py      # same data on CPU and GPU: detections must match, prints the speed-up
python scripts/benchmark.py      # per-stage timing per link against the 64 ms real-time budget
python scripts/run_senf_demo.py --out out/
```

`DRONEISAC_GPU=0` forces the CPU; `CUDA_VISIBLE_DEVICES` selects the GPU.

### Processing chain

```
Fronthaul IQ (BFP) -> LS channel estimate H[32 antennas x 128 slots x 1638 REs]          (GPU)
 Stage 1  bistatic sync -> clutter map -> MTI -> range IFFT -> Doppler FFT -> 8x4 beam FFT (GPU)
 Stage 2  2D CA-CFAR + rotor stripe CFAR + hover change detector -> 2D DoA -> merge       (GPU, DoA on CPU)
SenF-P    joint multistatic association + Gauss-Newton fusion -> 3D Kalman tracking -> classifier (CPU)
```

### GPU status

The GPU path is complete in code and is exercised by `scripts/gpu_check.py`, but the published results were
produced on a CPU because the development environment had no NVIDIA GPU.
The CPU reference takes about 0.7 to 0.8 s per link per CPI (0.74 to 0.82 s measured on a 2-core cloud CPU, Dec. 2026); the GPU target
is under 20 ms per link. Measured GPU timings will be added here after the first run on a DGX Spark or GH200.

### Range-Doppler timing against the NVIDIA SDK (v0.7.0)

NVIDIA reports about 2.4 ms per range-Doppler map on DGX Spark and 1.6 ms on GH200 for ISAC SDK 1.1, without
saying what a map holds (CPI, FFT sizes, antennas, steps). `scripts/gpu_rd_benchmark.py` therefore times both
implementations **on identical CSI, on the same machine**, for two stated workloads: the SDK's Scene B setting
(4 antennas x 128 slots x 1632 tones, clutter band and spatial null, FFT 2048 x 256) and NeuralMTI's grid
(4 x 40 x 1632, FFT 4096 x 128). The uplink SRS map runs on any backend through
[`droneisac/srs_gpu.py`](droneisac/srs_gpu.py), which equals the NumPy reference cell for cell (audit C33) and
takes batches of UEs or CPIs in one call.

| Workload | This system: map | This system: map + CFAR | This system: alignment + map + CFAR | NVIDIA SDK: map |
|---|---|---|---|---|
| SDK Scene B setting | 51 ms | 82 ms | 148 ms | 33 ms |
| NeuralMTI grid | 22 ms | 52 ms | 68 ms | 29 ms |

Reference run on a 2-thread cloud CPU, batch 1, median of 15
([`results/gpu_benchmark`](results/gpu_benchmark)). On this CPU the two maps cost about the same; the GPU figures
come from running the same script on a DGX Spark or GH200 (`python scripts/gpu_rd_benchmark.py`), which also
times the host-to-device copy and four UEs per batch.

---

## Getting started

### Quick start

```bash
git clone https://github.com/RamyRedaM/ORAN-ISAC-Sensing-Via-NVIDIA-GPU.git
cd ORAN-ISAC-Sensing-Via-NVIDIA-GPU
pip install -r requirements.txt
pip install "cupy-cuda13x[ctk]"          # optional: NVIDIA GPU, driver 580+ (cupy-cuda12x[ctk] for CUDA 12)
python scripts/gpu_check.py              # verifies the GPU path against the CPU, prints the speed-up
pytest -q                                # 100 tests
```

Run each feature (outputs go to `out/`; sample outputs of every script are in [`results/`](results)):

```bash
# 1. Downlink sensing
python scripts/run_senf_demo.py --out out/ --beam-mode wide    # full architecture run, 3 sites, 8 targets
python scripts/run_senf_demo.py --out out/ --beam-mode sweep   # steered sensing beams + track dwells
python scripts/run_demo.py --out out/                          # link-level demo and plots
python scripts/rcs_and_range.py --out out/                     # RCS budget and Pd vs range
python scripts/fronthaul_study.py --out out/                   # fronthaul bit-width study
python scripts/band_study.py --out out/                        # n41 / n77 / n78 / FR3 / FR2 table
python scripts/tracker_benchmark.py                            # association and trackers (pip install stonesoup)
python scripts/fuse_detect_study.py                            # detect-then-fuse vs fuse-then-detect

# 2. Uplink SRS sensing
python scripts/srs_trace_pipeline.py                           # one SRS link on an E3 replay trace
python scripts/scene_b_benchmark.py                            # four UEs vs the NVIDIA SDK (SDK optional)
python scripts/dataset_benchmark.py --download --root ~/aerial-isac-srs-iq --runs 004   # measured run (huggingface_hub)

# 3. NeuralMTI
python scripts/neural_mti_study.py --checkpoint checkpoints/neural_mti_v0.1.0.pt        # needs the SDK and weights

# 4. O-RAN deployment
python scripts/e3_replay_test.py --agent build/e3agent_standalone --capture cap   # dApp vs NVIDIA's E3 agent
python scripts/fronthaul_parser_benchmark.py                   # U-plane parser: bit exactness and Gbit/s

# 5. Camera, classes, height, rotors
python scripts/camera_fusion_study.py                          # radio tracks fused with camera labels
python scripts/target_class_study.py --captures 40             # drone / pedestrian / car / robot / bird
python scripts/height_study.py                                 # drone height from 2x2 and 2x4 arrays
python scripts/micro_doppler_study.py                          # rotor flag and rate from per-symbol uplink samples
python scripts/neural_mti_drone.py plan                        # drone NeuralMTI run plan (training needs a GPU)

# 6. 3GPP and ETSI alignment
python scripts/tr38765_scorecard.py --drops 20 --empty 10      # TR 38.765 drone-sensing scorecard
python scripts/tier4_samples.py                                # sample outputs of the Tier 4 features

# 7. NVIDIA Aerial Sense (Tier 5)
python scripts/pusch_e3_test.py --agent build/e3agent_standalone   # PUSCH H estimates through NVIDIA's E3 agent
python scripts/pusch_study.py                                  # uplink sensing from PUSCH against SRS
python scripts/tier5_gpu_kit.py --steps gpu holoscan           # GPU host: the items that need a GPU
python scripts/tier5_samples.py --agent build/e3agent_standalone  # sample outputs of the Tier 5 features

# 8. Tier 6: detection, micro-Doppler, weak drones
python scripts/micro_doppler_study.py                          # rotor flag and rotor rate (6.3)
python scripts/tbd_study.py                                    # track-before-detect against CFAR only (6.5)
python scripts/site_fusion_study.py                            # fusion across sites on TR 38.765 (6.4)
python scripts/scheduler_study.py                              # sensing scheduler and its cost (6.6)
python scripts/sector_sweep.py                                 # 360-degree sweep, one sector vs pooled (6.7)
python scripts/long_range_study.py                             # 0.25 to 3 km, 25 to 300 m (6.8)
python scripts/tier6_samples.py                                # sample outputs of the Tier 6 features

# v0.15.0: fast targets, 3-D velocity
python scripts/migration_study.py --jobs 2                     # range migration search against its gate (8.1), hours on a CPU
python scripts/site_fusion_study.py --seed 2 --velocity sites  # 3-D velocity from several sites
python scripts/v0150_figures.py                                # figures of the two studies
python scripts/v0150_samples.py                                # sample simulations (echo, tracks, one drop)

# 9. Tier 7: SAPIENT output
python scripts/sapient_test.py --apex-python apexenv/bin/python  # live test through Dstl's Apex middleware (setup in the script)
python scripts/sapient_samples.py --apex-python apexenv/bin/python  # the two sample figures of a live session
python scripts/identity_study.py                                  # identity check on synthetic feeds (7.2), about 20 minutes on 2 cores
python scripts/identity_figures.py                                # its two figures

# Timing and checks
python scripts/benchmark.py                                    # per-CPI timing on the active device
python scripts/gpu_rd_benchmark.py                             # range-Doppler timing vs the NVIDIA SDK
python scripts/audit.py                                        # 72 ground-truth checks: PASS / WARN / FAIL
python scripts/regression_check.py --fast                      # golden checks against frozen v0.8.0 results
python scripts/e2e_audit.py --agent <e3agent_standalone>       # 13 end-to-end chains on fresh scenes
```

`DRONEISAC_GPU=0` forces the CPU. GPU requirements and troubleshooting: **[GPU_SETUP.md](docs/GPU_SETUP.md)**.

### Software per network element

Where to get the software for every element of the [system design](#system-architecture). Open-source software is
listed wherever it exists; RU and switch firmware comes from the hardware vendor.

| Network element | Software | Download | Notes |
|---|---|---|---|
| **Access RU** (O-RAN 7.2x, Tx + Rx) | RU firmware + O-RAN M-plane | from the RU vendor | any O-RAN 7.2x Cat-A / Cat-B RU |
| **Sensing RU** (Rx only) | RU firmware, Tx disabled via M-plane | from the RU vendor | same RU type, configured receive-only |
| **Fronthaul library** (DU side of 7.2x) | O-RAN FHI library used by OpenAirInterface | <https://github.com/openairinterface/o-du-phy> | needed for an OAI-based DU |
| **Fronthaul switch / timing** | linuxptp (`ptp4l`, `phc2sys`) | <https://linuxptp.sourceforge.net/> | switch firmware (T-BC, mirroring) from the switch vendor |
| **DU, GPU L1** | NVIDIA Aerial CUDA-Accelerated RAN | <https://github.com/nvidia/aerial-cuda-accelerated-ran> | GPU-accelerated L1/L2 |
| **DU / CU, L2-L3** | OpenAirInterface RAN (gNB, DU, CU) | <https://gitlab.eurecom.fr/oai/openairinterface5g> (mirror: <https://github.com/OPENAIRINTERFACE/openairinterface5g>) | supports O-RAN 7.2 fronthaul |
| **GPU pipeline toolchain** | NVIDIA Aerial Framework | <https://docs.nvidia.com/aerial/framework/latest> | Python-to-CUDA pipelines on Aerial platforms |
| **5G Core** | Open5GS | <https://github.com/open5gs/open5gs> | |
| **5G Core** | OAI CN5G | <https://gitlab.eurecom.fr/oai/cn5g> | |
| **5G Core incl. NEF** | free5GC | <https://github.com/free5gc/free5gc> | NEF since v3.4.4; use 4.2.2 or newer (NEF authorization fixes) |
| **Edge GPU server: OS** | DGX OS (preinstalled on DGX Spark) or Ubuntu 22.04 / 24.04 | <https://docs.nvidia.com/dgx/> · <https://ubuntu.com/download/server> | |
| **Edge GPU server: driver** | NVIDIA driver 580+ (CUDA 13) | <https://www.nvidia.com/Download/index.aspx> | 525+ for CUDA 12 |
| **Edge GPU server: CUDA** | CUDA Toolkit 13.x (optional with CuPy `[ctk]`) | <https://developer.nvidia.com/cuda-downloads> | |
| **Edge GPU server: array library** | CuPy 14 (`cupy-cuda13x` / `cupy-cuda12x`) | <https://pypi.org/project/cupy-cuda13x/> | see [GPU_SETUP.md](docs/GPU_SETUP.md) |
| **Edge GPU server: IQ ingest** | NVIDIA DOCA (GPUNetIO) | <https://developer.nvidia.com/doca-downloads> | NIC-to-GPU packet path (ConnectX / BlueField); packets are decoded by `droneisac/oran_fh.py` (CuPy), the DOCA receive path itself is not written yet |
| **SenE Stage 1 + Stage 2, SenF-C, SenF-P, NEF / AF simulation** | this repository (`droneisac`) | <https://github.com/RamyRedaM/ORAN-ISAC-Sensing-Via-NVIDIA-GPU> | `git clone` + `pip install -r requirements.txt` |
| **SenF platform** | Kubernetes, NATS or Apache Kafka | <https://kubernetes.io/releases/download/> · <https://nats.io/download/> · <https://kafka.apache.org/downloads> | for a distributed SenF-C / SenF-P deployment |
| **E3 agent (trace replay into dApps)** | NVIDIA Aerial E3 agent standalone (`cuPHY-CP/e3agent-standalone`) | <https://github.com/NVIDIA/aerial-cuda-accelerated-ran> | replays `.trace` files written by `droneisac.e3trace.write_trace`; builds natively (libzmq, cppzmq, fmt, nlohmann_json, yaml-cpp); tested with this dApp in v0.8.0 |
| **Sensing dApp** (v0.8.0) | NVIDIA `isac-dapp-002` container with this repository's `isac_srs` model | <https://github.com/NVIDIA/aerial-isac-sdk> (container) · this repository, `dapp/droneisac-srs/` | Triton model, Dockerfile and config; steps in [dapp/droneisac-srs/README.md](dapp/droneisac-srs/README.md) |
| **Reference ISAC SDK and data** | NVIDIA Aerial ISAC SDK, `aerial-isac-srs-iq` dataset | <https://github.com/NVIDIA/aerial-isac-sdk> · <https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq> | real SRS captures with ground truth |
| **Digital twin / ray tracing** | NVIDIA Sionna; Aerial Omniverse Digital Twin | <https://github.com/NVlabs/sionna> · <https://developer.nvidia.com/topics/telecommunications/ai-aerial> | site calibration |
| **Python** | Python 3.10 to 3.14 | <https://www.python.org/downloads/> | |

### Hardware and standards

Summary below; complete tables with the reasoning in **[REQUIREMENTS.md](docs/REQUIREMENTS.md)**.

| Block | Minimum | Recommended |
|---|---|---|
| Access RU | O-RAN 7.2x Cat-A, n78 100 MHz, 4T4R | Cat-B massive MIMO for steered sensing beams |
| Sensing RU | 7.2x RU, Tx disabled, 8 Rx, fixed gain per CPI, BFP 12 bit or more | 32 Rx (8 x 4) for azimuth and elevation |
| Isolation | 95 dB access-to-sensing RU | 100 dB or more |
| Fronthaul | 25 GbE per RU, PTP T-BC Class C, port mirroring of C+U plane | O-RAN fronthaul switch |
| Timing | GNSS + PTP grandmaster per site | relative time error under 50 ns between sensing sites |
| Edge GPU | NVIDIA DGX Spark 128 GB + ConnectX-7 | NVIDIA GH200 + BlueField-3 |
| Sensing Function | 16 vCPU, 64 GB, Kubernetes | redundant pair |

| Link | Standards needed to tap or carry the signal |
|---|---|
| RU to switch to DU (L1 to L3) | O-RAN.WG4.CUS (incl. BFP compression), O-RAN.WG4.MP, eCPRI v2.0, IEEE 802.3 |
| Fronthaul mirror to GPU (L4) | O-RAN CUS / eCPRI parsing of **both** C-plane and U-plane; DOCA GPUNetIO ingest |
| Time (L5) | IEEE 1588-2019, ITU-T G.8275.1, G.8262, G.8272, G.8273.2 (Class C or better), G.8271.1 |
| Air interface | 3GPP TS 38.211 (PRS, CSI-RS, SRS), TS 38.104, Rel-20 ISAC RAN work |
| gNB to Sensing Function (L7, L9) | 3GPP TS 23.137 (Rel-20), TS 22.137 |
| Exposure (L10) | N33 northbound APIs (TS 29.522 family), SEN1, SEN3 |
| Evaluation | 3GPP TR 38.901 Rel-19 ISAC channel model |

Software: Ubuntu 22.04 / 24.04 or DGX OS, NVIDIA driver 580+ with CUDA 13.0 to 13.2 (or driver 525+ with CUDA 12),
CuPy 14 (`cupy-cuda13x` / `cupy-cuda12x`), Python 3.10 to 3.14, NumPy 2.0 to 2.4, SciPy, scikit-learn;
optional NVIDIA Aerial CUDA-Accelerated RAN, DOCA GPUNetIO, Sionna RT, OpenAirInterface, Open5GS, linuxptp.

### Band roadmap

The same pipeline runs on every NR band. From `scripts/band_study.py` (64 ms CPI, one occasion per slot,
noise-limited range for the plastic mini quad):

| Band | Bandwidth | Range res. | Max radial speed | ABS shell reflectivity | Noise-limited range |
|---|---|---|---|---|---|
| n41 (2.5 GHz) | 100 MHz | 1.5 m | 57.8 m/s | -22.7 dB | 2.27 km |
| n78 (3.5 GHz) | 100 MHz | 1.5 m | 42.2 m/s | -20.0 dB | 1.95 km |
| n77 (3.3 to 4.2 GHz) | 100 MHz | 1.5 m | 38.4 m/s | -19.1 dB | 1.85 km |
| FR3 cmWave (7.125 to 8.4 GHz) | 200 MHz (assumed) | 0.75 m | 38.4 m/s | -13.1 dB | 2.25 km |
| FR3 cmWave (14.8 to 15.35 GHz) | 400 MHz (assumed) | 0.37 m | 40.0 m/s | -12.0 dB | 1.38 km |
| n258 (26 GHz mmWave) | 400 MHz | 0.37 m | 23.1 m/s | -12.0 dB | 1.15 km |
| n257 (28 GHz mmWave) | 400 MHz | 0.37 m | 21.4 m/s | -12.0 dB | 1.10 km |

Low bands give range, FR3 gives the best balance of range and resolution, and mmWave gives centimetre detail
but needs several sensing occasions per slot to follow fast drones. Details in **[ROADMAP.md](docs/ROADMAP.md)**.

### Repository layout

```
droneisac/
  backend.py     CuPy / NumPy switch, GPU ndimage
  config.py      NR numerology, RUs (access / receive-only), sites, Tx sensing beams, links
  targets.py     materials, drone / bird / car scatterer models, trajectories, RCS budget
  channel.py     per-link CPI synthesis: targets, clutter, foliage, direct path, leakage, noise, clock errors
  fronthaul.py   O-RAN 7.2x IQ tap: AGC, 16-bit, block floating point, data volume
  processing.py  Stage 1 periodogram and Stage 2 detection, DoA, range-azimuth map
  srs_sensing.py uplink SRS bistatic chain (band stop, spatial null, CFAR, DoA) and synthetic SRS scene
  srs_multistatic.py  multi-UE SRS: synthetic Scene B captures, joint association across UE links, SDK observations exchange
  srs_gpu.py     uplink SRS map on NumPy or CuPy (batched), identical to the reference
  neural_mti.py  NVIDIA NeuralMTI as an optional stage, native or tiled over range
  e3trace.py     NVIDIA Aerial E3 replay trace reader / writer, SRS pilot, network.json / targets.json
  dapp_core.py   the uplink chain as a dApp: slot ingest, CPI clock, batched maps, UE-link fusion, tracks
  e3_client.py   E3AP client for NVIDIA's E3 agent (setup, subscription, SRS IQ and fronthaul IQ from shared memory)
  regression.py  replay of recorded detections and frozen-interface snapshot for the regression harness
  camera.py      dataset camera files, ground homography, synthetic pinhole camera
  camera_fusion.py  radio tracks matched and fused with camera labels (off, label, fused)
  micro_motion.py   moving parts per target class for synthetic captures
  classify_tracks.py  uplink track classes (drone, pedestrian, car, robot, bird, unknown)
  micro_doppler_raw.py  rotor flag and rate from per-symbol uplink samples
  neural_mti_drone.py  drone scenes, checkpoint check and loader for a drone NeuralMTI
  isac_channel.py      Rel-19 ISAC target channel, large scale: UMa-AV LOS, path loss, shadow fading, RCS model 1
  tr38765.py           TR 38.765 drone-sensing profile, drops and scorecard
  measurement_levels.py  TR 38.765 measurement levels C and D with 3GPP quantisation
  sensing_service.py   TS 23.137 procedures: request, selection, Sensing Measurement ID, modify, fulfilment
  sensing_security.py  token authorisation, sealed reports, exclusion zones, retention
  pusch_sensing.py     PUSCH channel estimates: E3 trace records, synthetic captures, DMRS-pair detector, multi-UE sensor
  holoscan_fusion.py   camera fusion as Holoscan operators (and the same stages without Holoscan)
  tbd.py               track-before-detect per link for weak drones (Tier 6, opt-in)
  sensing_scheduler.py sensing resource share and throughput cost against TS 22.137 refresh rates (Tier 6)
  oran_fh.py     O-RAN 7.2x U-plane: generator, reference and batched (CuPy-ready) parsers, BFP, SRS extraction
  fuse_detect.py fuse-then-detect on a position grid (optional detector)
  metrics.py     KPIs aligned with aerial-isac-sdk (3 m gate, false per frame, GOSPA)
  localize.py    monostatic / bistatic geometry, joint multistatic association, Gauss-Newton fusion, 3D velocity
  identity.py    Remote ID decoder and identity check of the tracks (v0.16.1)
  sapient.py     tracks as SAPIENT messages (BSI Flex 335 v2.0) and the connection to a fusion node; sapient_bsi335/ holds Dstl's message definitions (v0.16.0)
  range_migration.py  keystone and acceleration search for fast targets (v0.15.0, optional)
  tracker.py     3D constant-velocity Kalman filter with GNN association
  stonesoup_trackers.py  optional JPDA and GM-PHD trackers (Stone Soup) on the same fused measurements
  classify.py    micro-Doppler features, range-gate search, random forest
  senf.py        TS 23.137 roles: SensingEntity, SenF-C, SenF-P, NEF, message bus
  scenario.py    demo network and targets
  pipeline.py    link-level end-to-end loop
scripts/         run_senf_demo, srs_trace_pipeline, fronthaul_study, band_study, rcs_and_range, run_demo,
                 tracker_benchmark, scene_b_benchmark, dataset_benchmark, neural_mti_study, gpu_rd_benchmark,
                 e3_replay_test, fronthaul_parser_benchmark, fuse_detect_study, camera_fusion_study,
                 target_class_study, height_study, micro_doppler_study, neural_mti_drone,
                 tr38765_scorecard, tier4_samples, pusch_e3_test, pusch_study, tier5_gpu_kit, tier5_samples, tbd_study, site_fusion_study, scheduler_study, sector_sweep, long_range_study, tier6_samples, migration_study, v0150_figures, v0150_samples, sapient_test, sapient_samples, identity_study, identity_figures, e2e_audit, benchmark, gpu_check, audit, audit_record, regression_check;
                 video/ (precompute.py + render.py for the demo video)
dapp/            droneisac-srs: Triton model, Dockerfile and config for NVIDIA's isac-dapp-002
media/           demo video (MP4), GIF preview and poster
CHANGELOG.md     changes per release and the system version matrix
docs/            HLD, LLD, REQUIREMENTS, ROADMAP, GPU_SETUP, AUDIT; diagrams/ (PNG; sources in diagrams/src/diagrams.py)
results/         sample outputs (plots, JSON, NDJSON result streams)
tests/           unit tests
```

---

## Test cases and audit

The system is checked at five levels. Each level has its own command and answers a different question:

| Level | Command | Question it answers | Result (v0.16.1) |
|---|---|---|---|
| Unit and integration tests | `python -m pytest -q` | Does each building block do what its documentation says? | 152 passed |
| Audit checks | `python scripts/audit.py` | Does the physics and the system match ground truth? | 66 PASS, 6 WARN, 0 FAIL |
| Regression golden checks | `python scripts/regression_check.py --full` | Did a new feature change any earlier result? | 11 PASS (G6 against the values accepted in v0.14.0) |
| Function-level audit | coverage over all of the above | Was every function actually run and checked? | 410 of 421 package functions traced, the other 11 run in a separate process; 94 % of statements (v0.12.1, before the Tier 5 modules) |
| End-to-end audit | `python scripts/e2e_audit.py --agent <e3agent>` | Does every complete chain work, from input data to the final output, on scenes it has never seen? | 11 PASS, 1 WARN, 0 FAIL, 1 SKIP (13 chains) |

A test fails or passes on its own; an audit check reports PASS, WARN (works, but a target figure is not met yet) or
FAIL with the measured number; a golden check compares against the frozen v0.8.0 results in
`results/baseline/v0.8.0/`. All results are from simulation or synthetic data on CPU unless stated.

### Unit and integration tests (pytest)

152 test cases in 27 files under `tests/`. Tests that need the NVIDIA ISAC SDK or PyTorch skip themselves when those
are not installed.

| Area | Files | What the test cases check |
|---|---|---|
| Radar basics | `test_basic.py` | Plastic reflects less than metal; a monostatic link detects a plastic quad; a bistatic link with clock offsets synchronises and fuses |
| Architecture (SenF) | `test_architecture.py` | Fronthaul BFP error grows as the bit width shrinks; a co-sited sensing RU acts as monostatic; transmit beam gain; sensing-function authorisation and link set-up; the exposure function coarsens data for untrusted consumers |
| Association and tracking | `test_association.py`, `test_velocity_consistency.py` | Closely spaced drones give no ghost positions and use every link; the GNN tracker runs on fused data; one wrong path rate (a rotor line in the clutter notch) is rejected by the vertical check and by per-link gating |
| Uplink SRS sensing and E3 traces | `test_e3trace.py`, `test_multiue.py`, `test_srs_gpu.py` | Trace structures match NVIDIA's replay format byte for byte; SRS pilots match the dataset's numerology; trace write and read round trip; clutter band-stop and spatial null; a synthetic SRS link detects a drone; SDK track scoring definitions; multi-UE traces and UE re-attach; CFAR extents; Scene B tracking and SDK exchange; the GPU-ready map equals the NumPy reference |
| O-RAN deployment | `test_dapp.py`, `test_e3_client.py`, `test_oran_fh.py` | The dApp core tracks a replayed trace; the Triton model contract; E3 shared-memory offsets against a file laid out like the agent's; O-RAN 7.2x U-plane bit packing, batched parser equal to the reference, SRS extraction quality, tracking through the fronthaul path |
| Camera fusion (Tier 3) | `test_camera_fusion.py` | Ground homography exact without noise and consistent with pixel noise; camera clock lookup at gaps and ends; synthetic camera files; label mode never swaps identities or moves tracks; fused mode survives a long radio drop-out and the camera never creates tracks |
| Target classes (Tier 3) | `test_track_classes.py`, `test_dapp_classifier.py` | Class names; every micro-motion model moves; Doppler-column features; segment time units in seconds; the classifier answers `unknown` below 0.5 and is calibrated; in the dApp the classifier labels tracks and never moves, renames or drops one, and the confidence belongs to the reported class |
| NeuralMTI and drone NeuralMTI | `test_neural_mti.py`, `test_neural_mti_drone.py` | NeuralMTI maps and tiled filter (with the SDK); drone parts keep the rigid-body RCS; trajectories; generated scenes load with the SDK's own `WorldConfig`; checkpoint hash check and model card |
| Interfaces and packaging | `test_contracts.py`, `test_optional_deps.py`, `test_version.py` | No v0.8.0 field removed or renamed in traces, observations, Triton contract, NDJSON or tracker keys; everything imports without the Tier 3 extras; one version number in three places with a changelog entry |
| Tier 4: 3GPP and ETSI alignment (v0.12.0) | `test_tier4.py` | UMa-AV LOS probability, path loss and shadow fading; RCS model 1 statistics; one shared draw for the two monostatic legs; drops follow the TR 38.765 profile; metrics follow the TR 38.765 definitions; Level C and D quantisation steps and round trip; Level C keeps tracking accuracy; tokens, sealed link, exclusion and retention; TS 23.137 request, refusals, modify, fulfilment and exposure |
| Tier 5: NVIDIA Aerial Sense (v0.13.0) | `test_tier5.py` | PUSCH trace structs equal NVIDIA's (34 and 73 B); per-UE H-estimate slices round trip; the agent's row cap enforced; DMRS-pair unfolding picks the right alias; a car receding at 15 m/s keeps its true 22 m/s rate (folded without the pair); OAI's 64-byte shared-memory header read right; SRS symbols cut from a raw grid; PUSCH streams leave the SRS subscription unchanged; Holoscan stages equal the dApp replay; the GPU kit reports missing prerequisites as NOT RUN |
| Tier 6: fusion, scheduler, sectors (v0.14.1) | `test_tier6_v0141.py` | Neighbour sites face the centre; centre / hard / hybrid fusion keep the right detections (a weak candidate needs a second site, a modest neighbour echo alone does not count, a clear one does, nothing outside the cell); resource-share formula; the plan picks the shortest CPI that meets the target and only CPIs that fit the refresh period; the Doppler floor halves when the CPI doubles; a three-sector site; sector pooling keeps one copy per target |
| Tier 6: detection (v0.14.0) | `test_tier6.py` | The body's Doppler found as one tone; rotor rate right for the 60 and 140 rev/s pair that aliases about 400 Hz; lines from one direction merge into their target and other directions stay; merge on and TBD off by default; TBD declares a weak mover that follows its own rate, keeps noise declarations near the design rate and leaves CFAR targets and their sidelobes alone; a TBD-made track needs M-of-N hits |
| Identity check (v0.16.1) | `test_identity.py` | Remote ID messages survive and faulty ones never raise; the operator message is not decoded; each flag and each alert as specified; nothing called non-cooperative without a feed; drones that cannot be told apart stay open; an id returns after a track break; nothing from an exclusion zone in the alerts |
| SAPIENT output (v0.16.0) | `test_sapient.py` | Every message type passes the standard's rules and survives the wire in small pieces; each kind of fault is found; values, ids and "lost" reports as specified; no height sent from a prior; nothing reveals a track in an exclusion zone; session order, tasks, refused registration |
| Fast targets and 3-D velocity (v0.15.0) | `test_v0150.py` | One echo gives one pick with its true path, unfolded rate and acceleration; more than 10 dB of smeared power recovered; a weak slow target beside a fast one kept; noise alone gives nothing; the default chain unchanged; links settle a Doppler fold together; three sites' radial speeds give a 3-D velocity |
| Rotor ghost tracks (v0.11.2, v0.14.0) | `test_same_path_floor.py` | With a rotor drone, v0.13.0 grouping gives more than 3 ghost tracks per frame; the same-path floor halves them; the default micro-Doppler merge brings them to 0.3 or less; every target kept |
| Function-level audit additions | `test_function_audit.py` | Doppler axis; reference smoothing keeps the carrier offset and removes target Doppler; link profile ignores the notch; downlink classifier save and load; CPU backend; checkpoint download refuses a wrong hash; tracker hybrid rate mode keeps 97.5 % coverage; report saving; U-plane PRB size and pcap packet source; camera class; model card command |

### Audit checks C01 to C72

`scripts/audit.py` runs 72 checks against analytic ground truth or recorded results and prints the measured value
next to each verdict (`--only C40` runs one, `--json` saves them). Full table with numbers: [docs/AUDIT.md](docs/AUDIT.md).

| Group | Checks | What is checked |
|---|---|---|
| Waveform and physics | C01 to C05, C13, C23, C29 | NR numerology (range and velocity resolution); angle of arrival round trip; material reflectivity (metal to foam); target library; RCS against the 3GPP small-UAV mean; Doppler folding and unfolding; a target at 2.2 km inside the unambiguous window |
| Detection | C06 to C12 | Empty-clutter CPI; monostatic point target (range, Doppler sign, angle, amplitude); bistatic synchronisation (40 ns, 7 Hz, and 250 ns capture range); CFAR false alarms with noise only and with clutter; a hovering plastic quad after clutter-map warm-up |
| Fusion, tracking, classes | C14 to C18, C24, C25, C30, C34, C37 | Per-link merging; exact single-link and multistatic geometry with 3D velocity; tracker confirmation and crossing targets; downlink classifier accuracy; three drones 17 m apart; association ablation (GNN, JPDA, GM-PHD); velocity consistency; fuse-then-detect for targets 6 m apart |
| Architecture and system | C19 to C22 | Fronthaul BFP quantisation and data volume; transmit beam gain and back-lobe; sensing-function authorisation and exposure; determinism (same seeds, same detections) |
| Uplink SRS and NVIDIA formats | C26 to C28, C31 to C33 | E3 trace round trip in NVIDIA's format; uplink SRS drone detection with phase drift; SDK-aligned track metrics; multi-UE traces and SDK reader interop; synthetic Scene B tracking; GPU-ready SRS map equal to the reference |
| O-RAN deployment | C35, C36 | dApp through NVIDIA's E3 agent (no dropped slots, bit exact, same tracks); O-RAN 7.2x U-plane parser equal to the reference |
| Tier 3 | C38 to C45 | Camera homography and association; camera fusion off or label-only leaves tracks unchanged; uplink classes (C40, WARN: gates close but not all met on synthetic data); downlink classifier unchanged; elevation and grating candidates; drone height at 25 m; rotor flag from raw samples; drone NeuralMTI checkpoint path |
| Protection of earlier work | C46, C47 | Frozen interfaces; imports without optional extras |
| Tier 5 | C54 to C58 | PUSCH trace format; DMRS-pair Doppler unfolding; PUSCH estimates through NVIDIA's E3 agent; OAI shared-memory layout and grid-to-SRS path; Holoscan camera fusion stages |
| Tier 6 | C59 to C65 | Rotor lines merged into their drone (C59: false tracks 3.7 to 0.2 per frame); rotor rate within 10 % including the 400 Hz mirror pair (C60); track-before-detect finds a sub-CFAR drone on more links with drone-free tracks identical (C61, WARN: small end-to-end gain); fusion across sites lowers TR 38.765 missed detection by 3 points or more at no higher false alarm (C62); the scheduler meets a TS 22.137 refresh rate within 5 % resource share (C63); three pooled sectors cover 360 degrees without duplicates (C64); long-range results reported per band (C65, WARN: one site meets no band's objective) |
| v0.16.1 | C71, C72 | Identity flags and alerts on fresh scenes (C71); the recorded study against its gate (C72) |
| v0.16.0 | C69, C70 | SAPIENT messages of a session against the standard's rules (C69); the recorded live test through Dstl's middleware (C70, WARN: the Windows test harness has not been run) |
| v0.15.0 | C66 to C68 | Range migration search on known echoes (C66); the fast-car study against its 0.9 gate (C67, WARN: quarter-band PUSCH below it); 3-D velocity from several sites within 5 m/s on a held-out seed (C68) |
| Tier 4 | C48 to C53 | Rel-19 target channel and RCS model 1; TR 38.765 scorecard (C49, WARN: missed detection and type-1 false alarm not met); measurement levels C and D; TS 23.137 procedures; security and privacy; ETSI compliance matrix |

### Regression golden checks G1 to G11

`scripts/regression_check.py` reruns the v0.8.0 workloads on the current code and compares with the frozen results
(`--fast` runs G1, G2, G3, G10 and G11 in about 15 minutes; `--full` runs all eleven, about an hour on a 2-core CPU).
Records: [v0.11.0](results/regression/v0.11.0.md), [v0.12.0](results/regression/v0.12.0.md), [v0.12.1](results/regression/v0.12.1.md), [v0.13.0](results/regression/v0.13.0.md), [v0.14.0](results/regression/v0.14.0.md), [v0.14.1](results/regression/v0.14.1.md), [v0.15.0](results/regression/v0.15.0.md), [v0.16.0](results/regression/v0.16.0.md), [v0.16.1](results/regression/v0.16.1.md).
An intended change to a frozen result is recorded with its before and after value in
[`results/baseline/accepted_changes.json`](results/baseline/accepted_changes.json) and in the CHANGELOG (design rule
5); the exact checks then compare against the accepted value, so any further drift still fails. v0.14.0 accepted four
G6 values (Scene B RMSE and GOSPA, 0.224 to 0.222 m and 0.224 to 0.240 m) from the micro-Doppler merge.

| Check | What it reruns | Pass rule |
|---|---|---|
| G1 | Test suite | all pass |
| G2 | Audit checks | no v0.8.0 check changes status |
| G3 | Recorded three-site detections through fusion and tracking | identical |
| G4 | Three-site wide and sweep runs | coverage and false tracks within tolerance |
| G5 | Single-link demo | identical |
| G6 | Synthetic Scene B benchmark (SRS, 4 UEs) | identical |
| G7 | Default capture trace hash, and the dApp through NVIDIA's E3 agent | trace identical; no dropped slots, bit exact, same tracks |
| G8 | O-RAN 7.2x U-plane parser benchmark | bit exact; speed at least 90 % of the baseline (timing: sensitive to the machine's load) |
| G9 | Tracker benchmark (GNN, JPDA, GM-PHD) | identical |
| G10 | Frozen interfaces | no field removed or renamed |
| G11 | Imports without the Tier 3 extras | all import |

### Function-level audit

**Latest run (v0.12.1, 14 December 2026).** The package was traced while the tests, the 53 audit checks, the 12
end-to-end chains and the scorecard, demo and camera scripts ran, and `pyflakes` scanned the package, scripts and
tests. 410 of the 421 functions in `droneisac/` ran and were checked (94 % of statements). Of the other 11, ten (the
E3 client and the dApp worker thread) run in the E3 replay subprocess that chain E4 and golden check G7 start, both
passing bit exact, and one draws range-azimuth maps for plots only. `pyflakes` found no undefined name and no
unused variable; it lists 15 unused imports, 5 of them deliberate checks for optional packages. Nothing was broken,
so no code changed.

**First full audit (v0.11.1).** Every one of the 514 functions in `droneisac/` and `scripts/` was traced while the tests, the audit, the full
regression and every other script ran, and the code was scanned with `pyflakes`. 506 functions ran and were checked
(350 of 351 in the package, 93 % of all statements inside functions). The other 8 need a GPU, the NVIDIA ISAC SDK,
the measured dataset or a live fronthaul stream. Findings: one bug fixed (in the dApp the class confidence could
belong to a different class than the reported one), about ten untested functions now tested and working as
documented, six unused variables removed; no result changed. Details: [docs/FUNCTION_AUDIT.md](docs/FUNCTION_AUDIT.md).

### End-to-end audit

`scripts/e2e_audit.py` runs each complete chain of the system whole, from input data to the final output, the way it
would run in service. The scenes are new (seed 23), never used by the golden checks, so this tests the system, not
its memory of earlier runs. Thirteen chains (E12 added in v0.12.0, E13 in v0.13.0) are scored against ground truth.
On v0.14.0 chains E1, E2 and E10 to E12 are identical to the v0.13.0 record; E8 and E9 move from WARN to PASS
(Tier 6); the micro-Doppler merge moves the ground scene of E3 to E7 slightly (GOSPA 0.32 to 0.48 m, from 1 m on
the car's track in the last 3 of 15 frames; tracked share and false tracks unchanged). Record: [results/e2e/e2e_audit.md](results/e2e/e2e_audit.md),
numbers in `results/e2e/e2e_audit.json`.

| Chain | What runs end to end | Result | Measured |
|---|---|---|---|
| E1 | Downlink, three sites: scenario, channel, OFDM radar processing, CFAR, localisation, multistatic fusion, tracking, classification | WARN | all 8 targets tracked 93 % of a 3 s run, 0 false tracks; the car's RMSE is 11.7 m (gate 10 m); printed PLA quad classed fixed wing |
| E2 | 3GPP architecture: AF request, NEF, SenF-C (authorisation, gNB selection, links, beams), 3 SenEs, SenF-P (fusion, tracking, dwells), NEF exposure | PASS | 8 targets 93 %, worst RMSE 0.98 m, 0 false; the untrusted AF gets only its area, positions on a 20 m grid and only the allowed fields |
| E3 | Uplink SRS: 4-UE capture, E3 trace file, dApp core, NDJSON track frames, SDK track metrics | PASS | 100 % tracked, 0 false, 0.24 m horizontal RMSE, GOSPA 0.48 m (0.32 m in v0.13.0) |
| E4 | Live O-RAN: NVIDIA's unmodified E3 agent, E3AP, shared memory, E3 client, dApp | PASS | 1920 of 1920 slots, bit exact, tracks identical to E3 |
| E5 | O-RAN 7.2x fronthaul: U-plane packets with BFP 9 and 16 bit, batched parser, dApp | PASS | same tracking as E3 at both widths |
| E6 | NVIDIA Triton deployment of the dApp | PASS | 1920 requests, no error, 60 maps and every track frame equal to E3 |
| E7 | Camera fusion inside the dApp: camera files, homography, modes off, label, fused | PASS | label mode names 30 tracks without moving them; fused 100 % tracked, RMSE 0.24 to 0.19 m |
| E8 | Drone height and class: quadcopter at 8 m with spinning rotors, dApp in elevation mode with the uplink classifier | PASS | drone tracked every frame, height RMSE 1.77 m, classed drone in 13 of 15 frames; **0.07 false tracks per frame** (5.3 in v0.13.0, before the micro-Doppler merge) |
| E9 | Rotor micro-Doppler from per-symbol uplink samples | PASS | rotors flagged on every drone and no other target; rotor rate within 10 % on **9 of 9** (3 of 9 in v0.13.0) |
| E10 | Drone NeuralMTI release path: run plan, SDK world format, model card, checkpoint hash | PASS | worlds load in the NVIDIA ISAC SDK; wrong checkpoint refused; training needs a GPU |
| E11 | Measured dataset through the dApp | SKIP | the dataset is not reachable from the build environment |
| E12 | 3GPP sensing service with security (v0.12.0): signed request, gNB selection, sealed reports, fulfilment, modify mid-session, exclusion zone, retention, NEF | PASS | forged token refused; 30 reports sealed, none in plaintext; 6 tracks inside an exclusion zone and 6 outside the modified area never exposed |
| E13 | Uplink sensing from PUSCH channel estimates (v0.13.0): Scene B capture, E3 trace PUSCH records, NVIDIA's E3 agent, H-estimate ring, E3 client, DMRS-pair detection, fusion, tracking | PASS | 960 of 960 slots, H estimates bit exact, same detections as offline; tracked 1.00, 0 false tracks, 0.24 m RMSE |

**Finding from E8 (v0.11.2), closed in v0.14.0: rotor lines became ghost tracks.** Spinning blades spread the
drone's echo over many Doppler bins at its own path length. The detector reported each bin, and matching them across
UEs made ghost positions, typically 20 m away, up to 177 m (5.3 false tracks per frame). The v0.11.2 same-path floor
(dropping peaks 15 dB below a stronger one at the same path) cut that to 1.1 and stayed off by default. v0.14.0
merges such lines into their target when they also come from the same direction (Tier 6 item 6.1,
[section 8](#8-tier-6-detection-micro-doppler-and-weak-drones)): 0.07 per frame with default settings.

## Validation status and limitations

| Area | Status |
|---|---|
| **GPU execution** | **Not yet run on a GPU.** The development environment had no NVIDIA GPU or CUDA driver, so CuPy could not run and every result used the NumPy (CPU) fallback. The GPU code path is written but untested; `scripts/gpu_check.py` verifies it against the CPU on first run ([GPU_SETUP.md](docs/GPU_SETUP.md)) |
| Processing speed | CPU: about 0.7 to 0.8 s per link per 64 ms CPI. Real time needs about 10 to 15 times more speed; the GPU target is under 20 ms per link. Uplink SRS map: 22 to 51 ms on a 2-thread CPU, comparable with the NVIDIA SDK's own kernel on the same machine |
| NeuralMTI | Stage and range tiling verified with an untrained network only; the study with NVIDIA's trained weights is pending |
| Data | Simulation only. Synthetic captures are written in the measured dataset's exact layout and accepted by the SDK's tools; the measured Scene B runs are the next step (`scripts/dataset_benchmark.py`), then own recordings |
| Multi-UE uplink sensing | Ground targets at a height prior by default, like the SDK tracker; `height_mode="elevation"` (v0.10.0) solves drone height from the array's rows, under 3 m in simulation with the 0.145 m arrays (roadmap A5), not yet on measured data. The impairment that separates the two chains, a phase drift per receive chain, is a model assumption |
| Target and clutter models | Engineering assumptions; to be calibrated against measured data. The TR 38.765 profile uses the TR 38.901 Rel-19 large-scale target channel (UMa-AV LOS probability, path loss, shadow fading, RCS model 1); clusters and rays and the stochastic background are not modelled yet, and rain attenuation is not modelled |
| 3GPP TR 38.765 objectives | 4 of 6 met with single-CPI detection at one site; missed detection (14 %) and type-1 false alarm (20 %, 2 of 10 target-free drops) are above the 5 % objectives. With hybrid fusion of 3 neighbouring sites (v0.14.1) missed detection is 2.0 %, met; the fusion thresholds were tuned on seeds 0 and 1 and checked on seed 2. Beyond about 1 km one site misses 23 % or more; tracked 3-D velocity from one monostatic site is 25 m/s at the 90th percentile (objective 5 m/s), 0.76 m/s with the radial speeds of 4 sites (v0.15.0, `velocity="sites"`, held-out seed 2). One seed, 20 drops: confidence intervals are wide |
| 3GPP procedures and security | TS 23.137 procedures and TR 33.777 security follow the published Stage 2 and study texts as a model inside one process, not a networked 5G core; keys are generated locally, not from a key-management service |
| PUSCH sensing (v0.13.0) | Synthetic estimates (LS on the DMRS subcarriers, linear in between), one layer, a fixed allocation per UE; bit exact through NVIDIA's E3 agent in replay; not yet on a live cuBB L1 or NVIDIA's indoor PUSCH dataset. Sharing the band between UEs costs range resolution |
| Other E3 implementations | The dApp side reads OpenAirInterface's shared-memory layout and raw-grid stream (tested on a grid built as OAI's producer builds it); OAI's agent itself not yet run |
| Holoscan | Camera fusion stages verified without Holoscan; the Holoscan run needs the NVIDIA driver |
| Monostatic hardware | 95 dB access-to-sensing RU isolation is assumed, not measured |
| Bistatic in TDD | Assumes the receiving site can listen while the network transmits; needs sensing slots or UE illuminators in practice |
| Classifier | Downlink and uplink (v0.10.0) classifiers trained and tested on simulated data; the measured data has no drones, so the drone class needs flight data |
| Rotor lines, uplink | Merged into their target since v0.14.0 (chain E8: 0.07 false tracks per frame, was 5.3). Two real targets at one path and in one direction (within the 2x2 panel's resolution) would also merge |
| Weak drones (v0.14.0) | Optional track-before-detect sees a drone below the CFAR threshold on more links (48 % to 86 % of frames on 2 or more links), but weak detections fuse into poor positions on the 2x2 panel: small end-to-end gain, off by default. The fusion across sites of v0.14.1 is not yet in the uplink chain |
| Identity check (v0.16.1) | Synthetic feeds only, no real Remote ID receiver or operator network. Finds false positions, not stolen ids; small offsets pass; an honest drone that the radar misses raises an alert |
| SAPIENT output (v0.16.0) | Accepted by Dstl's Apex middleware on simulated tracks; the official test harness (Windows only) not run, no trial with a third-party fusion node. One node per system, no steering by tasks, no encryption (outside the standard) |
| Fast targets, uplink (v0.15.0) | Optional range migration search: the 15 m/s car reaches the 0.9 gate with 3 of 4 illuminators (quarter-band PUSCH 0.74). More false tracks at 100 slots/s, about 4 s per link and interval on a CPU, not yet in the dApp's batched path |
| Camera fusion and rotor micro-Doppler | Camera fusion tested on a synthetic camera in the dataset's layout, not yet on the dataset; rotor flag and, since v0.14.0, rotor rate from per-symbol samples work in simulation (all rotors of a drone at one rate assumed) |
| Drone NeuralMTI | Tooling only; not trained or published (needs a GPU) |
| Doppler ambiguity | Resolved from the range walk inside each CPI (up to at least 80 m/s radial); needs about 15 dB SNR |
| O-RAN deployment | dApp tested against NVIDIA's E3 agent in replay (bit exact, no dropped slots); not yet on a live cuBB L1. U-plane parser bit exact on generated packets; not yet on a real RU capture. DOCA GPUNetIO receive is a documented contract only |
| Closely spaced targets | Three drones 17 m apart: no false tracks with joint multistatic association (audit C24, C30); not yet tested below 10 m spacing or with more targets than links can separate |

Treat every number in this repository as a design target until it is confirmed in hardware.

## Release history

Full details per release, and the version matrix, in [CHANGELOG.md](CHANGELOG.md).

| Release | Main change | Effect |
|---|---|---|
| **v0.16.1** | Identity check against Remote ID and 3GPP drone identities (item 7.2) | Right verdict on 96.5 % and 97.0 % of tracks in two unseen sets (gate 95 %); shifted position flagged in 99.7 %; synthetic feeds |
| **v0.16.0** | Track output in SAPIENT, BSI Flex 335 v2.0 (item 7.1, partly) | 285 of 285 track reports accepted by Dstl's Apex middleware with all checks on; official test harness (Windows) open |
| **v0.15.0** | Range migration search for fast targets in the uplink chain (item 8.1, optional); 3-D velocity from several sites (optional) | 15 m/s car tracked 0.33 to 1.00 with SRS at 400/s, gate met by 3 of 4 illuminators; tracked velocity error 23.3 to 0.76 m/s |
| **v0.14.1** | Tier 6: fusion across sites (hybrid), sensing scheduler with communication cost, three-sector pooling, long-range study | TR 38.765 missed detection 15.0 % to 2.0 % (met); TS 22.137 categories 1, 2, 4 within 5 % resource share; 36 of 36 bearings |
| v0.14.0 | Tier 6, detection: micro-Doppler-aware grouping (on by default), multi-rotor rate fit, optional track-before-detect | Chain E8 false tracks 5.3 to 0.07 per frame; rotor rate 3 to 9 of 9 within 10 %; TBD finds weak drones per link, small end-to-end gain |
| **v0.13.0** | Tier 5: sensing from PUSCH channel estimates through NVIDIA's E3 agent with DMRS-pair Doppler unfolding; dApp side of OpenAirInterface's E3 layout; camera fusion as Holoscan operators; GPU run kit | PUSCH bit exact through the agent; Scene B as good as SRS (tracked 1.00, 0 false tracks) |
| **v0.12.1** | Tier 4 sample outputs; SenF-C builds links only from the gNBs it selected (fix) | No result changed |
| **v0.12.0** | Tier 4: TR 38.765 profile and scorecard, Rel-19 target channel, measurement levels C and D, TS 23.137 procedures, security and privacy, ETSI compliance matrix | 4 of 6 TR 38.765 objectives met |
| **v0.11.2** | End-to-end audit of 11 chains; optional same-path floor | Rotor ghost tracks found in the uplink chain: 5.3 to 1.1 per frame with the floor on |
| **v0.11.1** | Function-level audit of all 514 functions | One dApp classifier output bug fixed; results unchanged |
| **v0.11.0** | Drone NeuralMTI tooling | Ready to train; weights not trained yet |
| **v0.10.0** | Uplink target classes, drone height from elevation, rotor flag from per-symbol samples | 89.6 % drones recognised, 2.0 % false drone calls; height under 3 m |
| **v0.9.0** | Regression harness (G1 to G11) and camera fusion | Pedestrian with 2.5 s radio loss: 92 % to 100 % tracked |
| **v0.8.0** | O-RAN dApp tested against NVIDIA's E3 agent; fronthaul parser; velocity consistency; fuse-then-detect option | 2400 of 2400 slots bit exact; PLA quad 85 % to 97.5 %, false tracks 0.59 to 0 |
| **v0.7.0** | NeuralMTI stage; SRS chain on the GPU; range-Doppler timing vs the NVIDIA SDK | Integration verified; GPU run pending |
| **v0.6.0** | Multi-UE uplink SRS sensing; head to head with the NVIDIA ISAC SDK; dataset runner; three SRS detector fixes | 100 % tracked, 0 false tracks on synthetic Scene B |
| **v0.5.0** | Joint multistatic association; Stone Soup tracker benchmark | Three drones 17 m apart: false tracks 1.4 to 0 per frame |
| **v0.4.0** | Doppler unfolding; full unambiguous range window | 55 m/s reported as 55.8 m/s (was 29.9); coverage 2.0 to 2.5 km |
| **v0.3.0** | NVIDIA E3 trace reader and writer; uplink SRS bistatic sensing; SDK-aligned KPIs | False alarms 1.5 to 0 per CPI with per-chain alignment |
| **v0.2.1** | Functional audit of every module and script | 5 bugs fixed; audit 17 pass, 5 fail before, 22 pass, 3 warn after |
| **v0.1.0** | First release: monostatic and multistatic links, material-aware drone models, processing, fusion, tracking, classification, TS 23.137 roles | Simulator baseline |

**Corrections in v0.6.0.** Testing the multi-UE chain against the NVIDIA SDK exposed three faults in the uplink SRS
detector that had been in place since v0.3.0. They are fixed, and every SRS figure was re-run afterwards:

| Fault | Effect before the fix | Fix |
|---|---|---|
| CFAR extents copied from the SDK's `detection.json` were read in the wrong order: the SDK writes (m/s, m), the code read (m, m/s) | A target's range sidelobes were reported as extra detections: single-link false alarms 10.3 per CPI with the SDK setting, up to 4.5 per CPI per link on a clean multi-UE capture | Fields renamed `guard_mps_m`, `train_mps_m`, `group_mps_m` and read in the SDK order. False alarms now 1.5 per CPI, still 0 with per-chain alignment |
| The zero-Doppler band was removed with a plain slow-time mean | About 1/N of every fast target leaked into the "clutter" and came back as a ghost at its range next to zero speed, about 1 false alarm per CPI | Band fitted by Hann-weighted least squares; CFAR training also leaves out the emptied notch rows |
| Direct-path delay estimated to the nearest bin | With the direct path between two bins, a nearby target moved the peak from slot to slot, and the jitter modulated every echo | Sub-bin (parabolic) peak; optional slow-time smoothing of the reference |

## Roadmap and sponsorship opportunities

Status on 28 December 2026, at v0.16.1. "Done" means built and passing its test gate **in simulation**; nothing has
run on an NVIDIA GPU, on measured data or on a live network yet. Work items, gates and history:
[ROADMAP.md](docs/ROADMAP.md).

### Development tiers

| Tier | Theme | Release | Effort (weeks) | Items done | Status |
|---|---|---|---|---|---|
| Up to 3 | Simulator, uplink SRS, dApp and fronthaul, camera fusion, classes, drone height | v0.1.0 to v0.11.0 | | | **Done** in simulation |
| 4 | Alignment with 3GPP and ETSI | v0.12.x | 16 | 6 of 6 | **Done** |
| 5 | NVIDIA Aerial Sense and the first GPU run | v0.13.x | 13 + NVIDIA tools | 1 of 7, 2 partly | **Closed on CPU**; the rest waits for hardware and access |
| 6 | Detection, classification, fusion, scheduling | v0.14.x | 22 | 6 of 8, 1 partly | **Nearly done**; the classifier upgrade needs a GPU |
| 7 | Integration for counter-drone operations | v0.16.x | 12 | 1 of 7, 1 partly | **Started**: 7.2 done, 7.1 partly; 7.3 next |
| 8 | Sensing fidelity and signal processing | v0.15.0, v0.17.x | 22 | 0 of 5, 1 partly | **Started** with 8.1; the rest can follow in any order |
| 9 | Standards alignment, Rel-20 to 6G | v0.18.x | 13 | 0 of 4 | **Remaining**; 9.1 waits for the Rel-20 Stage 3 freeze (March 2027) |
| 10 | Security, platform and field benchmarks | v0.19.x | 18 | 0 of 5 | **Remaining** |

**Progress by release:**

| Release | Date | Roadmap items closed | Items done so far |
|---|---|---|---|
| v0.12.x | 13 Dec 2026 | Tier 4, all six items | 6 of 42 |
| v0.13.0 | 14 Dec 2026 | 5.3; 5.4 and 5.5 partly | 7 of 42 |
| v0.14.0 | 18 Dec 2026 | 6.1, 6.3; 6.5 partly | 9 of 42 |
| v0.14.1 | 20 Dec 2026 | 6.4, 6.6, 6.7, 6.8 | 13 of 42 |
| v0.15.0 | 27 Dec 2026 | 8.1 partly; 3-D velocity, left open by 6.4, closed | 13 of 42, 4 partly |
| v0.16.0 | 28 Dec 2026 | 7.1 partly | 13 of 42, 5 partly |
| **v0.16.1** | 28 Dec 2026 | 7.2 | 14 of 42, 5 partly |

**Next:** 7.3, fusion with passive RF sensors. Of the 23 remaining items, 12 can start now on a CPU (7.3 to 7.6, 8.2, 8.4, 8.5, 9.2, 10.1,
10.2, 10.4, 10.5) and 4 need an NVIDIA GPU host (5.1, 5.2, 6.2, 8.3). The others wait for access, partners or standards: the
measured dataset (5.6), NVIDIA's RU tools (5.7), a flight campaign (7.7), the Rel-20 freeze (9.1), ITU and ETSI documents
(9.3, 9.4) and cuSense (10.3). Among the partly done items, 7.1 needs a run of the SAPIENT test harness on a Windows PC and
5.5 a GPU host.

Tiers 4 to 10 hold 42 improvements, about 116 person-weeks for one researcher: **14 done, 5 partly done, 23
remaining**. They come from two reviews of 3GPP, ETSI, ITU, O-RAN, NVIDIA Aerial and 2026 research (28 items, then 14
more in December 2026). A release ships only when the audit, regression G1 to G11 and the end-to-end audit show no
unintended change; intended changes are recorded with before and after values.

### Every item, Tiers 4 to 10

| Item | Status | Result, or what it needs |
|---|---|---|
| **Tier 4** TR 38.765 profile and scorecard; Rel-19 target channel; measurement levels C and D; TS 23.137 procedures; security and privacy; ETSI compliance matrix | Done | v0.12.0; one site meets 4 of 6 TR 38.765 objectives |
| **5.1** First GPU run and timing | Remaining | NVIDIA GPU host; run kit ready |
| **5.2** Train and publish the drone NeuralMTI | Remaining | NVIDIA GPU host, Sionna RT; run kit ready |
| **5.3** Sensing from PUSCH channel estimates | Done | v0.13.0; bit exact through NVIDIA's E3 agent |
| **5.4** dApp on other E3 implementations | Partly | OpenAirInterface layout read on the dApp side; its own agent needs asn1c 1.5.1 or newer |
| **5.5** Camera fusion on Holoscan | Partly | stages verified without Holoscan; the run needs an NVIDIA GPU host |
| **5.6** Measured dataset (chain E11) | Remaining | Hugging Face access; run kit ready |
| **5.7** RU-level raw IQ for rotors | Remaining | NVIDIA's 2027 RU tools |
| **6.1** Micro-Doppler-aware detection | Done | v0.14.0; false tracks 5.3 to 0.07 per frame (chain E8) |
| **6.2** Classifier upgrade | Remaining | GPU to train; closes audit warning C40 |
| **6.3** Rotor-rate fix | Done | v0.14.0; 9 of 9 drones within 10 % (chain E9) |
| **6.4** Fusion across sites | Done | v0.14.1; missed detection 15.0 % to 2.0 % (held-out seed 16.0 % to 2.3 %) |
| **6.5** Track-before-detect | Partly | v0.14.0, opt-in; finds weak drones per link, small gain end to end |
| **6.6** Sensing scheduler with communication cost | Done | v0.14.1; TS 22.137 categories 1, 2 and 4 within 5 % of the downlink; category 3 (0.05 s) open |
| **6.7** Three sectors pooled to 360 degrees | Done | v0.14.1; 36 of 36 bearings, no duplicates |
| **6.8** Long range and high altitude | Done | v0.14.1; results reported per band; one site alone misses the 5 % objective in every band |
| **7.1** Track output in SAPIENT (BSI Flex 335) | Partly | v0.16.0; every field mapped, every track report accepted by Dstl's middleware; the test harness needs a Windows PC |
| **7.2** Identity check against TS 23.256 and Remote ID | Done | v0.16.1; 96.5 % of tracks right (gate 95 %), shifted position flagged in 99.7 %; synthetic feeds |
| **7.3** Fusion with passive RF sensors | Remaining | CPU |
| **7.4** No-fly-zone alerts and an operator view | Remaining | CPU |
| **7.5** Latency and continuity figures | Remaining | CPU |
| **7.6** One non-drone TR 22.837 use case | Remaining | CPU |
| **7.7** Drone flight campaign | Remaining | partner network, drones, permits |
| **8.1** Range migration compensation | Partly | v0.15.0, opt-in; 15 m/s car at 0.93 to 1.00 with 3 of 4 illuminators, 0.74 with quarter-band PUSCH (gate 0.9) |
| **8.2** Beyond-cyclic-prefix model and multi-target compensation | Remaining | CPU |
| **8.3** Trajectory-level false-track filter | Remaining | GPU to train |
| **8.4** Monostatic self-interference model | Remaining | CPU |
| **8.5** Optional chirp sensing symbols | Remaining | CPU, lower priority |
| **9.1** Rel-20 gNB-to-sensing-function signalling | Remaining | Stage 3 freeze March 2027, ASN.1 June 2027 |
| **9.2** 6G TRP-to-UE and UE-to-TRP modes, AGV and human classes | Remaining | CPU |
| **9.3** ITU IMT-2030 ISAC scorecard | Remaining | published ITU evaluation guidelines |
| **9.4** ETSI ISAC Release 2 matrix (GR 005 to 009) | Remaining | published reports |
| **10.1** Spoofing and replay resistance | Remaining | CPU |
| **10.2** UE downlink IQ sensing layer | Remaining | CPU; GPU for scale |
| **10.3** O-RAN nGRG dApp alignment, cuSense benchmark | Remaining | cuSense access |
| **10.4** Validation against published field results | Remaining | CPU |
| **10.5** Camera-cued beam steering | Remaining | CPU |

**Also open:** fusion across sites for the uplink chain, which today runs on the TR 38.765 profile only, and the range
migration search in the dApp's batched path. The 3-D velocity left open by v0.14.1 is closed in v0.15.0 (23.3 to
0.76 m/s at the 90th percentile with 3 neighbour sites, objective 5 m/s).

### Programme phases to an operator pilot

The tiers above are software. The programme plan covers 18 months and adds hardware, sites and flights:

| Phase | Months | Status |
|---|---|---|
| P1 Real data and GPU | M0 to M2 | **In progress**: trace reader, SRS chain and dataset runner done; GPU profiling and measured data open |
| P1b Standards and ecosystem alignment | alongside P1, P2 | **In progress**: A4 (dApp) and A6 (tracker) done; A5 (height) met in simulation; A1 (channel model) and A3 (dataset) partly; A2, A7, A8 not started |
| P2 Live multistatic testbed | M2 to M6 | Not started; needs O-RAN sites and an IQ tap |
| P3 Monostatic sensing RU | M6 to M12 | Not started; needs RF hardware |
| P4 Flight campaign and classifier | M4 to M12 | Not started; classifier trained on simulated data only |
| B1 to B3 Bands n41 / n77, FR3, FR2 | M6 to M18 | Not started in hardware; band study done in simulation |
| P5 Operator pilot | M12 to M18 | Not started |

### Work packages open to sponsors and partners

| Work package | What a sponsor gets | Typical contribution |
|---|---|---|
| WP1 GPU real-time port | Profiled real-time pipeline on DGX Spark / GH200 | GPU hardware, engineering time |
| WP2 O-RAN testbed integration | Live multistatic sensing on 2 to 3 sites with fronthaul tap | RUs, DU, fronthaul switch, lab access |
| WP3 Monostatic sensing RU | Isolation design and measured performance | RF hardware, antenna range |
| WP4 Drone flight campaign | Labelled multi-band dataset incl. plastic and foam drones | Drones, flight permits, test range |
| WP5 Multi-band extension | n41, n77, FR3 cmWave and FR2 mmWave results | Band-specific RUs or channel sounders |
| WP6 Operator pilot | End-to-end pilot with exposure to a C-UAS application | Sites, spectrum, operations |
| WP7 Standards and ecosystem alignment | Full 3GPP Release 19 ISAC channel model (clusters, rays and background; the large-scale part is done in v0.12.0), benchmarks against open ISAC baselines, NeuralMTI comparison | Joint research, GPU time, testbed access |

Sponsors can shape priorities, get early access to results and datasets, and co-author publications.

## Research context

This project is under research for the **Author's Master's study in Electrical Engineering, Electrical
Communications**. It builds on the Author's work on 3GPP ISAC for low-altitude drone detection and on
GPU-accelerated RAN.

**Author:** Ramy Reda, telecommunications engineering and programme management, Dubai, UAE.
GitHub: [@RamyRedaM](https://github.com/RamyRedaM). For collaboration or sponsorship, please open an issue
in this repository or contact the Author through GitHub.

## Citation and license

If you use this work, please cite it using [`CITATION.cff`](CITATION.cff).

Released under the [Apache License 2.0](LICENSE).

NVIDIA, Aerial, DGX, ConnectX, BlueField, CUDA and DOCA are trademarks of NVIDIA Corporation. 3GPP, O-RAN and
ETSI specifications are the property of their organisations. Mentions of products and standards are for
technical reference only and do not imply endorsement or affiliation. This repository contains no
confidential or vendor-proprietary information.

## References

Numbered for citation in papers and reports built on this repository. Specification links point to the
official 3GPP, O-RAN, ITU-T, IEEE and ETSI pages; versions are those current when the work was done.

### 3GPP specifications and reports

1. 3GPP TS 23.137, *Integrated Sensing and Communication; Stage 2* (Release 20), V20.0.0, Sep. 2026. <https://www.3gpp.org/ftp/specs/PDF/2026-09/Rel-20/23_series/23137-k00.pdf>
2. 3GPP TS 22.137, *Service requirements for Integrated Sensing and Communication; Stage 1* (Release 21), V21.0.0, Sep. 2026. <https://www.3gpp.org/ftp/specs/PDF/2026-09/Rel-21/22_series/22137-l00.pdf>
3. 3GPP TR 22.837, *Feasibility study on Integrated Sensing and Communication*. <https://www.3gpp.org/DynaReport/22837.htm>
4. 3GPP TR 23.700-14, *Study on Integrated Sensing and Communication* (Release 20, Stage 2 study baseline for TS 23.137). <https://www.3gpp.org/DynaReport/23700-14.htm>
5. 3GPP TR 38.901, *Study on channel model for frequencies from 0.5 to 100 GHz*, V19.0.0 (Release 19, clause 7.9 ISAC channel model). <https://www.3gpp.org/DynaReport/38901.htm>
6. 3GPP TS 38.211, *NR; Physical channels and modulation* (PRS, CSI-RS, SRS). <https://www.3gpp.org/DynaReport/38211.htm>
7. 3GPP TS 38.104, *NR; Base Station (BS) radio transmission and reception*. <https://www.3gpp.org/DynaReport/38104.htm>
8. 3GPP TS 38.101-1 and TS 38.101-2, *NR; UE radio transmission and reception, Part 1 (FR1) and Part 2 (FR2)*: band definitions for n41, n77, n78, n257, n258. <https://www.3gpp.org/DynaReport/38101-1.htm>, <https://www.3gpp.org/DynaReport/38101-2.htm>
9. 3GPP TS 29.522, *5G System; Network Exposure Function Northbound APIs* (N33). <https://www.3gpp.org/DynaReport/29522.htm>
10. 3GPP TS 38.470, *NG-RAN; F1 general aspects and principles*. <https://www.3gpp.org/DynaReport/38470.htm>
11. 3GPP TS 38.410, *NG-RAN; NG general aspects and principles*. <https://www.3gpp.org/DynaReport/38410.htm>
12. EURECOM, *Evaluation assumptions and performance evaluation for ISAC*, 3GPP TSG RAN WG1 #123, R1-2508618, Nov. 2025 (Rel-19 UAV evaluation parameters, small-UAV RCS of -12.81 dBsm). <https://www.eurecom.edu/publication/8495/download/comsys-publi-8495.pdf>
13. EURECOM, *Evaluation assumptions and performance evaluation for ISAC*, 3GPP TSG RAN WG1 #124, R1-2600363, Feb. 2026. <https://www.eurecom.edu/publication/8604/download/comsys-publi-8604.pdf>

### O-RAN, transport and timing standards

14. O-RAN Alliance, O-RAN.WG4.CUS, *Control, User and Synchronization Plane Specification* (7.2x split, block floating point compression). <https://specifications.o-ran.org/>
15. O-RAN Alliance, O-RAN.WG4.MP, *Management Plane Specification* (NETCONF / YANG). <https://specifications.o-ran.org/>
16. CPRI Cooperation, *eCPRI Specification V2.0*. <http://www.cpri.info/spec.html>
17. IEEE Std 1588-2019, *IEEE Standard for a Precision Clock Synchronization Protocol for Networked Measurement and Control Systems*. <https://standards.ieee.org/ieee/1588/6825/>
18. ITU-T G.8275.1, *Precision time protocol telecom profile for phase/time synchronization with full timing support from the network*. <https://www.itu.int/rec/T-REC-G.8275.1>
19. ITU-T G.8262, *Timing characteristics of synchronous equipment slave clock* (SyncE). <https://www.itu.int/rec/T-REC-G.8262>
20. ITU-T G.8272, *Timing characteristics of primary reference time clocks*. <https://www.itu.int/rec/T-REC-G.8272>
21. ITU-T G.8273.2, *Timing characteristics of telecom boundary clocks and telecom time subordinate clocks for use with full timing support from the network*. <https://www.itu.int/rec/T-REC-G.8273.2>
22. ITU-T G.8271.1, *Network limits for time synchronization in packet networks with full timing support from the network*. <https://www.itu.int/rec/T-REC-G.8271.1>
23. ETSI GR ISC 003 V1.1.1, *Integrated Sensing And Communications (ISAC); System and RAN Architectures*, Feb. 2026. <https://etsi.org/deliver/etsi_gr/ISC/001_099/003/01.01.01_60/gr_isc003v010101p.pdf>

### NVIDIA software, datasets and documentation

24. NVIDIA, *Aerial ISAC SDK* (release v1.1.0, Nov. 2026), GitHub. <https://github.com/NVIDIA/aerial-isac-sdk>
25. NVIDIA, *aerial-isac-srs-iq* dataset (SRS I/Q captures with synchronized video and ground truth), Hugging Face. <https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq>
26. NVIDIA, *NVIDIA AI Aerial* (Aerial CUDA-Accelerated RAN, Aerial Framework, Aerial Omniverse Digital Twin, Sionna). <https://developer.nvidia.com/topics/telecommunications/ai-aerial>
27. NVIDIA, *Aerial CUDA-Accelerated RAN*, GitHub. <https://github.com/nvidia/aerial-cuda-accelerated-ran>
28. NVIDIA, *Aerial Framework documentation*. <https://docs.nvidia.com/aerial/framework/latest>
29. NVIDIA, *CUDA Toolkit release notes* and *CUDA minor version compatibility*. <https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/>, <https://docs.nvidia.com/deploy/cuda-compatibility/>
30. NVIDIA, *Navigating GPU architecture support: a guide for NVIDIA CUDA developers*. <https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers>
31. CuPy developers, *CuPy installation guide* (v14). <https://docs.cupy.dev/en/stable/install.html>

### Publications

32. "Toward native ISAC support in O-RAN architectures for 6G," arXiv:2603.03607, 2026. <https://arxiv.org/abs/2603.03607>
33. "ISAC in 3GPP: evolution toward 6G," arXiv:2608.15283, 2026. <https://arxiv.org/abs/2608.15283>
34. "Integrated sensing and communication in 3GPP: evolution from 5G-Advanced to 6G," arXiv:2608.11606, 2026. <https://arxiv.org/abs/2608.11606>
35. "Integrated sensing and communication in 3GPP: standardization, performance evaluation, and experimental validation toward 6G," arXiv:2610.22995, 2026. <https://arxiv.org/abs/2610.22995>
36. "From radio measurements to sensing services: a 3GPP perspective on multi-UAV tracking with networked ISAC," arXiv:2611.10355, 2026. <https://arxiv.org/abs/2611.10355>
37. "A comprehensive survey of 3GPP Release 19 ISAC channel modeling: from empirical features to unified methodology and standardized simulator," arXiv:2512.03506, 2025. <https://arxiv.org/abs/2512.03506>
38. "TiamiTwin: a digital twin for bistatic ISAC drone sensing, validated against measurements," arXiv:2609.22709, 2026. <https://arxiv.org/abs/2609.22709>
39. "SESO-ISAC: service-aware end-to-end sensing orchestration for 6G ISAC," arXiv:2609.06089, 2026. <https://arxiv.org/abs/2609.06089>
40. "Architecture considerations for ISAC in 6G," arXiv:2508.13736, 2025. <https://arxiv.org/abs/2508.13736>
41. C. Sturm and W. Wiesbeck, "Waveform design and signal processing aspects for fusion of wireless communications and radar sensing," *Proceedings of the IEEE*, vol. 99, no. 7, pp. 1236-1259, 2011.
42. F. Liu, Y. Cui, C. Masouros, J. Xu, T. X. Han, Y. C. Eldar and S. Buzzi, "Integrated sensing and communications: toward dual-functional wireless networks for 6G and beyond," *IEEE Journal on Selected Areas in Communications*, vol. 40, no. 6, pp. 1728-1767, 2022.

### Radar and tracking background

43. V. C. Chen, *The Micro-Doppler Effect in Radar*, 2nd ed., Artech House, 2019.
44. M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014.
45. M. I. Skolnik (ed.), *Radar Handbook*, 3rd ed., McGraw-Hill, 2008.
46. Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley, 2001.

### Author's related work

47. R. Reda, "Turning the 5G Network into a Radar: How 3GPP's ISAC Enables Low-Altitude Drone Detection for Public Safety," white paper, Aug. 2026.

### NVIDIA Aerial E3 interface, dApps and metrics

48. D. Villa, M. Belgiovine, N. Hedberg, M. Polese, C. Dick and T. Melodia, "Programmable and GPU-Accelerated Edge Inference for Real-Time ISAC on NVIDIA ARC-OTA," arXiv:2512.06493, Dec. 2025. <https://arxiv.org/abs/2512.06493>
49. NVIDIA, *E3 agent standalone: trace format* (`cuPHY-CP/e3agent-standalone/docs/trace_format.md`, `include/replay_format.hpp`), Aerial CUDA-Accelerated RAN, Apache-2.0. <https://github.com/NVIDIA/aerial-cuda-accelerated-ran>
50. NVIDIA, *dApp Framework*, Aerial CUDA-Accelerated RAN documentation. <https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/dapp_framework/index.html>
51. Á. F. García-Fernández, M. Rahmathullah and L. Svensson, "Generalized optimal sub-pattern assignment metric," *Proc. 20th Int. Conf. Information Fusion (FUSION)*, 2017. arXiv:1601.05585. <https://arxiv.org/abs/1601.05585>

### Related open work used for roadmap phase P1b

52. Y. Liu *et al.*, "A Comprehensive Survey of 3GPP Release 19 ISAC Channel Modeling: From Empirical Features to Unified Methodology and Standardized Simulator," arXiv:2512.03506, 2025. <https://arxiv.org/abs/2512.03506>
53. 5GNRad: NR gNB monostatic sensing for the UAV use case on the Release 19 channel model (NIST and partners), arXiv:2604.02205, 2026. <https://arxiv.org/abs/2604.02205>
54. Z. Zhou, C. Zhang, X. Xu and Y. Zeng, "OpenISAC: An Open-Source Real-Time Experimentation Platform for OFDM-ISAC," arXiv:2601.03535, 2026. <https://github.com/zhouzhiwen2000/OpenISAC>
55. "dApps: Enabling Real-Time AI-Based Open RAN Control," arXiv:2501.16502 (OAI-based dApp framework). <https://github.com/wineslab/dApp-framework>
56. "5G ISAC-Based UAV Detection and 3-D Tracking Using Uplink Sounding Reference Signals on an End-to-End O-RAN Simulation Testbed," arXiv:2608.05826, 2026. <https://arxiv.org/abs/2608.05826>
57. Stone Soup: open-source framework for tracking and state estimation (ISIF). <https://stonesoup.readthedocs.io>
58. NVIDIA, Aerial Sense and ISAC SDK 1.1 (NeuralMTI, sample dApps), NVIDIA Technical Blog, 2026. <https://developer.nvidia.com/blog/?p=125809>
59. H. C. Kumawat *et al.*, "DIAT-μSAT: Small Aerial Targets' Micro-Doppler Signatures and Their Classification Using CNN," IEEE GRSL, vol. 19, 2022 (dataset on IEEE DataPort).

### Multi-UE uplink sensing and the SDK head-to-head (v0.6.0)

60. NVIDIA, *Aerial ISAC SDK: over-the-air examples* (`examples/ota`: Scene B detection and tracker settings and published results per run), release 1.1.0, Apache-2.0. <https://github.com/NVIDIA/aerial-isac-sdk/tree/main/examples/ota>
61. NVIDIA, *aerial-isac-neural-mti* model card (NeuralMTI learned clutter suppression, early access), Hugging Face. <https://huggingface.co/nvidia/aerial-isac-neural-mti>

### 3GPP and ETSI documents behind Tier 4 (v0.12.0)

62. 3GPP TR 38.765, *Study on Integrated Sensing And Communication (ISAC) for NR* (Release 20): UAV evaluation profile, metrics, objectives and measurement levels. Implemented from draft V0.3.0 (Feb. 2026). <https://www.3gpp.org/DynaReport/38765.htm>
63. 3GPP TR 33.777, *Study on security and privacy aspects of integrated sensing and communication* (Release 20), V20.0.0, Sep. 2026. <https://www.3gpp.org/ftp/specs/PDF/2026-09/Rel-20/33_series/33777-k00.pdf>
64. 3GPP TS 23.032, *Universal Geographical Area Description (GAD)*: position and velocity encodings used at measurement level D. <https://www.3gpp.org/DynaReport/23032.htm>
65. 3GPP TR 36.777, *Enhanced LTE support for aerial vehicles*: UMa-AV LOS probability, path loss and shadow fading. <https://www.3gpp.org/DynaReport/36777.htm>
66. ETSI GR ISC 002 V1.1.1, *Integrated Sensing And Communications (ISAC); Channel Modelling, Measurements and Evaluation Methodology*, Aug. 2025. <https://www.etsi.org/deliver/etsi_gr/ISC/001_099/002/01.01.01_60/gr_isc002v010101p.pdf>
67. ETSI GR ISC 004 V1.1.1, *Integrated Sensing And Communications (ISAC); security, privacy, trustworthiness and sustainability*, Feb. 2026. <https://etsi.org/deliver/etsi_gr/ISC/001_099/004/01.01.01_60/gr_isc004v010101p.pdf>

### Software behind Tier 5 (v0.13.0)

68. NVIDIA, *E3 agent standalone* (`cuPHY-CP/e3agent-standalone`: replay of PUSCH records into the H-estimate ring, `replay_format.hpp`, `e3_types.hpp`), Aerial CUDA-Accelerated RAN, Apache-2.0. <https://github.com/NVIDIA/aerial-cuda-accelerated-ran>
69. OpenAirInterface Software Alliance, *E3 Agent for dApps* (`openair2/E3AP`, L1-KPM service model, `e3_ran_buffers`), openairinterface5g. <https://github.com/OpenAirInterface/openairinterface5g>
70. WINES Lab, *libe3: vendor-neutral E3AP library* (JSON and ASN.1 encodings, interoperability notes for OAI, Aerial and OCUDU). <https://github.com/wineslab/libe3>
71. NVIDIA, *Holoscan SDK User Guide*. <https://docs.nvidia.com/holoscan/sdk-user-guide/>

### SAPIENT output (v0.16.0)

72. BSI Flex 335 v2.0:2024-03, *SAPIENT network of autonomous sensors and effectors, Interface control document, Specification*. <https://www.bsigroup.com/siteassets/pdf/en/insights-and-media/insights/brochures/bsi-flex-335.pdf>
73. Dstl, *SAPIENT Proto Files*, Apache License 2.0. <https://github.com/dstl/SAPIENT-Proto-Files>
74. Dstl, *Apex SAPIENT Middleware* 4.2.0, Apache License 2.0. <https://github.com/dstl/Apex-SAPIENT-Middleware>
75. Dstl, *BSI Flex 335 v2 Test Harness* 5.2.4, Apache License 2.0. <https://github.com/dstl/BSI-Flex-335-v2-Test-Harness>

### Identity check (v0.16.1)

76. ASTM F3411-22a, *Standard Specification for Remote ID and Tracking*, 2022. <https://store.astm.org/f3411-22a.html>
77. ETSI TS 123 256 V19.5.0, *Support of Uncrewed Aerial Systems (UAS) connectivity, identification and tracking; Stage 2* (3GPP TS 23.256, Release 19), January 2026. <https://www.etsi.org/deliver/etsi_ts/123200_123299/123256/19.05.00_60/ts_123256v190500p.pdf>
78. *Open Drone ID core C library*, Apache License 2.0, used as the reference decoder. <https://github.com/opendroneid/opendroneid-core-c>
