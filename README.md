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

> **Research context.** This project is under research for the Author's Master's study in Electrical
> Engineering, Electrical Communications. It is shared with R&D teams in industry to invite review,
> collaboration and sponsorship.

> **Built for NVIDIA GPUs.** All sensing signal processing (channel synthesis, FFTs, beamforming, CFAR)
> runs on an NVIDIA GPU through CuPy and CUDA (cuFFT, cuBLAS, `cupyx.scipy.ndimage`). The same code falls back
> to NumPy on a CPU when no GPU is present. Target platforms: NVIDIA DGX Spark (GB10), GH200 and any CUDA
> GPU from the RTX 20 series up. See [Running on NVIDIA GPUs](#running-on-nvidia-gpus).

---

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

---

## Software downloads per network element

Where to get the software for every element of the [system design](#system-architecture). Open-source software
is listed wherever it exists; RU and switch firmware comes from the hardware vendor.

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

---

## Contents

0. [See it in action](#see-it-in-action) · [Software downloads per network element](#software-downloads-per-network-element)
1. [What's new](#whats-new) · [Corrections in v0.6.0](#corrections-in-v060)
2. [Why this matters](#why-this-matters)
3. [What the simulator does](#what-the-simulator-does)
4. [Key results](#key-results)
5. [System architecture](#system-architecture)
6. [Measured-data path: NVIDIA Aerial E3 traces and uplink SRS sensing](#measured-data-path-nvidia-aerial-e3-traces-and-uplink-srs-sensing)
   · [Multi-UE uplink sensing, head to head with the NVIDIA SDK](#multi-ue-uplink-sensing-head-to-head-with-the-nvidia-sdk)
   · [NeuralMTI as an optional stage, beyond its 129 m span](#neuralmti-as-an-optional-stage-beyond-its-129-m-span)
   · [Deploying on O-RAN: dApp, E3 and fronthaul into the GPU](#deploying-on-o-ran-dapp-e3-and-fronthaul-into-the-gpu-v080)
   · [Tier 3: camera fusion, target types, drone height, rotor micro-Doppler, drone NeuralMTI](#tier-3-camera-fusion-all-target-types-drone-height-rotor-micro-doppler-drone-neuralmti-v090-to-v0110)
   · [Tier 4: alignment with 3GPP and ETSI](#tier-4-alignment-with-3gpp-and-etsi-v0120) · [Tier 4 sample outputs](#tier-4-sample-outputs)
7. [Running on NVIDIA GPUs](#running-on-nvidia-gpus)
8. [Hardware, software and standards](#hardware-software-and-standards)
9. [Band roadmap: n41, n77, n78, FR3 cmWave, FR2 mmWave](#band-roadmap)
10. [Quick start](#quick-start)
11. [Repository layout](#repository-layout)
12. [Test cases and audit](#test-cases-and-audit)
   · [Unit and integration tests](#unit-and-integration-tests-pytest) · [Audit checks C01 to C53](#audit-checks-c01-to-c53) · [Regression golden checks G1 to G11](#regression-golden-checks-g1-to-g11) · [Function-level audit](#function-level-audit-v0111) · [End-to-end audit](#end-to-end-audit-v0112)
13. [Validation status and limitations](#validation-status-and-limitations)
14. [Roadmap and sponsorship opportunities](#roadmap-and-sponsorship-opportunities)
15. [Research context](#research-context)
16. [Citation and license](#citation-and-license)
17. [References](#references)

---

## What's new

**Current version: 0.12.1** (`droneisac.__version__`). Every release is a git tag (`v0.1.0` to `v0.12.1`);
[CHANGELOG.md](CHANGELOG.md) lists the changes per version and a version matrix: the HLD and LLD issue, audit
result, test count and the NVIDIA components each system version was tested against.

Each release is checked by the functional audit (`scripts/audit.py`) against ground truth. Every figure below
is from simulation on CPU.

| Release | Improvement | Effect |
|---|---|---|
| **v0.12.1** (Dec 2026) | **Tier 4 sample outputs** from real runs ([details](#tier-4-sample-outputs)): one TR 38.765 drop, the scorecard chart, a Level C and D report, a TS 23.137 session and a sealed report; one fix: SenF-C builds links only from the gNBs it selected | No result changed; the fix is checked by `test_tier4.py`, audit C51 and end-to-end chain E12 |
| **v0.12.0** (Dec 2026) | **Tier 4, alignment with 3GPP and ETSI**: TR 38.765 drone-sensing profile and scorecard, Rel-19 RCS model 1 and UMa-AV target channel, measurement levels C and D with 3GPP quantisation, TS 23.137 procedures, security and privacy, ETSI compliance matrix ([details](#tier-4-alignment-with-3gpp-and-etsi-v0120)) | TR 38.765 objectives: 4 of 6 met (position 0.27 m / 0.18 m, radial velocity 0.38 m/s, type-2 false alarm 1.1 %); missed detection 14 % and type-1 false alarm not met |
| **v0.11.2** (Dec 2026) | **End-to-end audit** of 11 complete chains ([details](#end-to-end-audit-v0112)) | 7 PASS, 3 WARN, 0 FAIL, 1 SKIP; found rotor ghost tracks in the uplink chain; optional same-path floor cuts them 4 to 7 times |
| **v0.11.1** (Dec 2026) | **Function-level audit** of all 514 functions ([docs/FUNCTION_AUDIT.md](docs/FUNCTION_AUDIT.md)) | 506 run and checked (the rest need a GPU, the SDK or the dataset); one dApp classifier output bug fixed; results unchanged |
| **v0.11.0** (Dec 2026) | **Drone NeuralMTI tooling** (`droneisac/neural_mti_drone.py`): library drones as SDK point targets, run plan, training hand-over, model card and a hash-checked Hugging Face loader | Ready to train; **weights not trained or published yet** (needs an NVIDIA GPU and the user's token) ([details](#tier-3-camera-fusion-all-target-types-drone-height-rotor-micro-doppler-drone-neuralmti-v090-to-v0110)) |
| **v0.10.0** (Dec 2026) | **Target classes, drone height, rotor micro-Doppler**: drone, pedestrian, car, robot, bird or unknown on uplink tracks; height from the gNB array's elevation (`height_mode="elevation"`); rotor flag from per-symbol uplink samples | classes on held-out synthetic captures: 89.6 % of drones recognised, 2.0 % false drone calls (gates close, not all met); height under 3 m with the 0.145 m arrays (A5 in simulation); rotors flagged on every drone, no other target, at 40 dB per sample; rotor rate not yet reliable |
| **v0.9.0** (Dec 2026) | **Regression harness and camera fusion**: golden checks G1 to G11 against frozen v0.8.0 results; radio tracks fused with the dataset's camera labels (modes off, label, fused) | Pedestrian with 2.5 s of lost radio: radio only 92 % and 2 track ids, camera fused 100 % and 1 id; v0.8.0 results unchanged |
| **v0.8.0** (Dec 2026) | **O-RAN dApp, tested against NVIDIA's own E3 agent** (`droneisac/dapp_core.py`, `droneisac/e3_client.py`, `dapp/droneisac-srs/`): a drop-in `isac_srs` Triton model for NVIDIA's `isac-dapp-002`. NVIDIA's unmodified `e3_agent.cpp` (standalone harness, built natively) replays a trace; the dApp sets up and subscribes over E3AP and reads the SRS IQ rows from the agent's shared memory (`scripts/e3_replay_test.py`) | **2400 of 2400 slots at 400 slots/s, every IQ row bit exact, tracks identical to offline**; real time needs the GPU ([details](#deploying-on-o-ran-dapp-e3-and-fronthaul-into-the-gpu-v080)) |
| | **Fronthaul straight into the GPU** (`droneisac/oran_fh.py`): O-RAN 7.2x U-plane generator, a field-by-field reference parser and a batched parser that runs unchanged on CuPy, BFP 9/12/14 bits and 16-bit, SRS extraction into the dApp's input, pcap and raw-socket CPU fallback, DOCA GPUNetIO receive contract | Batched parser **bit exact** with the reference at every width (C36); NumPy 0.44 to 0.59 Gbit/s with BFP, about 1x one cell's SRS-only load; a trace sent through 9-bit fronthaul still tracks every target |
| | **Velocity consistency in the multistatic fusion** (`localize.velocity_from_rates`): a fused velocity climbing or sinking faster than 8 m/s is rejected. Found by diagnosing the printed PLA quad: inside the MTI notch on one link, its rotor line was read as the body's Doppler | Three-site run: **PLA quad 85 % to 97.5 % tracked, RMSE 11.5 m to 0.44 m; false tracks 0.59 to 0 per frame**; every target now 97.5 % ([per-target table](#key-results), bug 12 in [AUDIT.md](docs/AUDIT.md), C34) |
| | **Fuse-then-detect** as an option (`droneisac/fuse_detect.py`): per-link robust z-score, trimmed-mean fusion on a position grid, minimum-link rule, successive cancellation and a velocity-consistency ghost filter; compared with detect-then-fuse as targets get weaker (`scripts/fuse_detect_study.py`) | At the weakest echo tested (-50 dB) the only chain that keeps tracks (32 % vs 0 %, no false tracks); at stronger echoes its ghosts make it worse after tracking, so detect-then-fuse stays the default |
| **v0.7.0** (Dec 2026) | **NeuralMTI as an optional stage** (`neural_mti.py`): the SDK stage as NVIDIA runs it, and a range-tiled form that takes the network past its 0 to 129 m training span; study of drones at 60 to 400 m against SVD and this system's chain (`scripts/neural_mti_study.py`) | Integration verified with an untrained network of the same architecture; results wait for the trained weights ([details](#neuralmti-as-an-optional-stage-beyond-its-129-m-span)) |
| | **Uplink SRS chain on the GPU** (`srs_gpu.py`): alignment, clutter band, spatial null, map and CFAR on NumPy or CuPy, batched over UEs; identical to the reference cell for cell (C33) | The whole SRS map stays on the device |
| | **Range-Doppler timing against the NVIDIA SDK** on identical CSI and the same machine, for two stated workloads (`scripts/gpu_rd_benchmark.py`) | 2-thread CPU: map 51 ms vs SDK 33 ms (Scene B setting), 22 ms vs 29 ms (NeuralMTI grid); GPU run pending ([details](#range-doppler-timing-against-the-nvidia-sdk-v070)) |
| **v0.6.0** (Dec 2026) | **Multi-UE uplink SRS multistatic sensing** (`srs_multistatic.py`): every phone is an illuminator; the four UE-to-gNB links are associated jointly with the v0.5 exact-cover method, using path sums, a height prior, the grating-ambiguous azimuth and rate consistency. Tracks are born only from 3 or more agreeing links and confirmed at once, like the SDK's birth rule (`Tracker(birth_min_links=3, confirm_links=3)`) | Synthetic Scene B (4 UEs, pedestrian and car): **100 % tracked, 0 false tracks**, 0.22 m RMSE, with or without radio impairments |
| | **Head to head with the NVIDIA Aerial ISAC SDK 1.1** on the same capture, detectors and trackers crossed through the SDK's own observations format, all scored by the SDK's `score_tracks` (`scripts/scene_b_benchmark.py`) | Clean capture: this chain 1.00 tracked, GOSPA 0.29 m; SDK chain 0.94, GOSPA 0.57 m. With a phase drift per receive chain the SDK chain tracks 44 % ([details](#multi-ue-uplink-sensing-head-to-head-with-the-nvidia-sdk)) |
| | **Dataset runner** for the measured Scene B runs 002 to 006, with NVIDIA's published results side by side (`scripts/dataset_benchmark.py`, optional download from Hugging Face, reads a 15 GB run in chunks) | Ready for the 130 GB dataset on a machine that can reach Hugging Face |
| | **Multi-UE E3 traces**: writer for several UEs on their own SRS symbols (streamed slot by slot), per-slot `toa_us` as a gNB reports it, `ue_map.csv` so a phone is followed by IMSI when its RNTI changes; checked against the SDK's own reader (C31) | Synthetic captures in the dataset's exact layout that the SDK's tools accept |
| | **SDK observations exchange** (`export_observations`, `import_observations`) | The SDK's `score` and `track` read this system's detections, and this fusion reads the SDK's |
| | **Three SRS detector fixes**: CFAR extents read in the SDK's (m/s, m) order; Hann-weighted clutter-band fit; sub-bin direct-path delay | Single-link false alarms per CPI with the SDK setting: 10.3 to 1.5, per-chain alignment still 0 |
| **v0.5.0** (Dec 2026) | **Joint multistatic association.** Every pairing of detections across links is scored on path length and angle; the best set that uses each detection once is kept (`localize.fuse`) | Three drones 17 m apart: false tracks **1.4 to 0** per frame (audit C24). Link-level demo, multistatic: **0.15 to 0.04** false tracks per frame |
| | **Tracker benchmark** with the open-source Stone Soup framework: built-in GNN vs JPDA vs GM-PHD, each with old and new association (`scripts/tracker_benchmark.py`, [figure](#key-results)) | Shows the association, not the tracker, was the limit: with the new association all three trackers reach 0 false tracks and 93 to 97 % tracked at the 3 m SDK gate |
| | Doppler-free point groups on all links dropped as clutter (swaying trees) | Removes a persistent static ghost in dense scenes |
| **v0.4.0** (Dec 2026) | **Doppler unfolding** from the range walk inside each 64 ms CPI (`processing.unfold_doppler`) | Fast targets get the right speed: 55 m/s radial reported as 55.8 m/s (was 29.9). Verified from -80 to +80 m/s with no wrong corrections (C13, C29) |
| | **Full unambiguous range window** processed by default | Monostatic coverage **2.0 to 2.5 km** (5 km bistatic path); a 2.2 km target is now detected (C23) |
| | **Roadmap phase P1b**: eight standards and ecosystem items with measurable exit gates ([ROADMAP.md](docs/ROADMAP.md)) | 3GPP Rel-19 channel model, open baselines, NeuralMTI comparison, O-RAN dApp, height from uplink, tracker upgrade (done in v0.5.0), digital twin, public micro-Doppler data |
| **v0.3.0** (Dec 2026) | **NVIDIA Aerial interoperability**: reader and writer for the E3 replay trace format of the `aerial-isac-srs-iq` OTA dataset, `network.json` / `targets.json` loaders | The system can run on NVIDIA's measured data with the same input format |
| | **Uplink SRS bistatic sensing** (mode M3): Doppler band stop, static spatial null, per-receive-chain direct-path alignment | Synthetic trace with receive-chain phase drift: false alarms **1.5 to 0** per CPI, Pd 1.00 (C27; figures after the v0.6.0 detector fixes) |
| | **KPIs aligned with the aerial-isac-sdk** (3 m gate, false tracks per frame, GOSPA) | Results here and NVIDIA's can be compared directly |
| | HLD / LLD issue 2.0 and redrawn schematics: every link with its ID, interface and protocol, automatic light and dark versions | Interface catalogue L1 to L12 |
| **v0.2.x** (Dec 2026) | **Functional audit** of every module and script, 5 fixes (empty-scene crash, DoA quantisation, bistatic sync window, clutter leaks, cross-link consistency gate) | Audit before fixes: 17 pass, 5 fail. Now **33 pass, 0 warnings, 0 failures** |

**Open items:** the measured dataset, the trained NeuralMTI weights and the GPU timings all need a machine with Hugging Face access or an NVIDIA GPU; the measured dataset has not been run yet (this build environment cannot reach Hugging Face); the dApp has run against NVIDIA's E3 agent in replay but not yet on a live cuBB L1, and the GPU path has not yet run on NVIDIA hardware. The printed PLA quad open item is closed in v0.8.0. Tier 3 open items: rotor ghost tracks in the uplink chain (reduced, not removed, by the same-path floor), drone NeuralMTI training and upload (GPU and token), camera fusion and classes on the measured dataset, flight data for the drone class, and rotor-rate estimation. Tier 4 open items: on the TR 38.765 profile, missed detection (14 %, mostly slow or crossing drones in the clutter notch) and the type-1 false alarm of single-CPI detection (2 of 10 target-free drops) do not yet meet the 5 % objectives, and the tracked 3-D velocity of one monostatic site is poor; the Rel-19 target channel is large-scale only; rain attenuation (ETSI GR ISC 003) is not modelled. Details are in [AUDIT.md](docs/AUDIT.md).

### Corrections in v0.6.0

Testing the multi-UE chain against the NVIDIA SDK exposed three faults in the uplink SRS detector that had been in
place since v0.3.0. They are fixed, and every SRS figure in this README and in the docs was re-run afterwards.

| Fault | Effect before the fix | Fix |
|---|---|---|
| CFAR extents copied from the SDK's `detection.json` were read in the wrong order: the SDK writes (m/s, m), the code read (m, m/s) | A target's range sidelobes were reported as extra detections: single-link false alarms 10.3 per CPI with the SDK setting, up to 4.5 per CPI per link on a clean multi-UE capture | Fields renamed `guard_mps_m`, `train_mps_m`, `group_mps_m` and read in the SDK order. False alarms now 1.5 per CPI, still 0 with per-chain alignment |
| The zero-Doppler band was removed with a plain slow-time mean | About 1/N of every fast target leaked into the "clutter" and came back as a ghost at its range next to zero speed, about 1 false alarm per CPI | Band fitted by Hann-weighted least squares; CFAR training also leaves out the emptied notch rows |
| Direct-path delay estimated to the nearest bin | With the direct path between two bins, a nearby target moved the peak from slot to slot, and the jitter modulated every echo | Sub-bin (parabolic) peak; optional slow-time smoothing of the reference |

Also corrected: the v0.3.0 row above used to say false alarms fell "6.2 to 0" per CPI with per-chain alignment; with
the fixed detector the figure is 1.5 to 0. The Hugging Face trace format needs no v1.1 reader: the dataset and the
SDK both use v1.2.

## Why this matters

Small drones fly low, slowly and often in cluttered urban airspace, where dedicated radars are costly to
deploy densely. Many are built from plastic, 3D-printed PLA or foam to keep weight down, which also makes
them hard to see. Mobile networks already cover that airspace with thousands of synchronised,
high-bandwidth transmitters. 3GPP Release 20 (TS 23.137) now defines how a gNB can act as a sensing entity
for **aerial-object detection and tracking**.

This repository is an open, vendor-agnostic reference implementation of that idea: from the 5G NR
reference signal, through an O-RAN fronthaul tap and NVIDIA GPU processing, to classified 3D tracks
exposed to applications through standard interfaces.

## What the simulator does

| Capability | Details |
|---|---|
| **Sensing modes** | Monostatic (access RU + co-sited receive-only sensing RU), bistatic / multistatic (neighbouring sites' sensing RUs), and uplink SRS bistatic or multistatic (one or several UEs or CPEs as illuminators, heard by an ordinary gNB array) |
| **Non-cooperative targets** | Any reflector; no UE on the drone is needed |
| **Drone diversity** | Plastic mini quad, 3D-printed PLA quad, carbon FPV racer, EPP foam fixed wing, fiberglass VTOL, carbon heavy hexacopter, plus bird and car confusers |
| **Material physics** | Half-space and thin-sheet reflectivity for metal, carbon, fiberglass, ABS / PC, nylon, PLA and foam; frequency dependent |
| **Micro-Doppler** | Propeller blades, motor bells, wings and wheels as rotating scatterers; 28 kHz dwell bursts; random-forest classifier |
| **Hovering targets** | Rotor-line detection, rotor "stripe" CFAR and a learned clutter-map change detector |
| **Real RAN effects** | Tx-to-Rx isolation, bistatic timing offset and CFO (estimated and removed on the direct path), O-RAN block floating point quantization |
| **3GPP architecture** | SenE, SenF-C, SenF-P, NEF and AF roles of TS 23.137, with a JSON wire format and measured message sizes; the Rel-20 procedures (request with area, QoS and time window, gNB selection by coverage, capability and load, Sensing Measurement ID, modify, release, fulfilment) |
| **3GPP evaluation profile** | TR 38.765 drone sensing (gNB monostatic, UMa-AV, 500 m ISD, 4 GHz, 100 MHz, five UAVs per sector at 25 to 300 m) with its metrics: missed detection, type-1 and type-2 false alarm, horizontal, vertical and velocity error at the 90th percentile |
| **3GPP target channel** | TR 38.901 Rel-19: UMa-AV LOS probability, path loss and shadow fading on each leg, RCS model 1 for small UAVs (large-scale part) |
| **Measurement levels** | Reports at Level C (per path: delay in 2^k Tc, radial velocity in 1 km/h, angles in 0.1 deg, power) and Level D (per object: TS 23.032 position and velocity), with sizes beside Levels A and B |
| **Security and privacy** | Signed tokens with scope and area (TR 33.777), AES-256-GCM sealed reports with replay protection, exclusion zones and retention limits (ETSI GR ISC 004); ETSI GR ISC 002 and 003 compliance matrix |
| **GPU** | All heavy maths through CuPy (cuFFT, cupyx.ndimage) on any NVIDIA GPU; NumPy fallback on CPU. The uplink SRS map (alignment, clutter band, spatial null, map, CFAR) also runs on CuPy, batched over UEs (`srs_gpu.py`) |
| **Multi-band** | n41, n77, n78, FR3 cmWave and FR2 mmWave parameter sets |
| **Measured data** | Reads and writes NVIDIA Aerial E3 replay traces (`srs_iq.trace`), the format of the `aerial-isac-srs-iq` OTA dataset, for one or several UEs; loads its `network.json`, `targets.json` and `ue_map.csv`; runs the labelled Scene B runs with NVIDIA's published results alongside |
| **Clutter suppression** | Slow-time mean (MTI), zero-Doppler band stop (Hann-weighted fit), static spatial null, per-receive-chain direct-path alignment with a sub-bin delay |
| **Learned clutter suppression (optional)** | NVIDIA NeuralMTI v0.1.0 as a stage of the SRS chain, as NVIDIA runs it (0 to 129 m) or tiled along range to reach drones further out (`neural_mti.py`) |
| **Multistatic association** | Exact weighted cover over all pairings of detections across links, for the downlink sites and for several uplink UEs; Stone Soup JPDA and GM-PHD for comparison |
| **Comparable KPIs** | Track and detection metrics with the same definitions as the aerial-isac-sdk (3 m gate, false per frame, GOSPA); detections exchanged in the SDK's observations format and scored by its own `score_tracks` when it is installed |

## Key results

All figures are from simulation on CPU (see [limitations](#validation-status-and-limitations)).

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
| Steered sensing beams + track dwells vs one wide beam | similar (**0.04 vs 0** false tracks per frame, v0.8.0); kept as an option |
| Uplink SRS bistatic, synthetic E3 trace with receive-chain phase drift | **Pd 1.00, 0 false alarms per CPI**, excess-path RMSE 0.39 m |
| Multi-UE uplink SRS, synthetic Scene B, 4 phones (audit C32) | **100 % tracked, 0 false tracks**, 0.22 m RMSE; NVIDIA SDK chain on the same clean capture 94 %, 0.27 m |
| Range-Doppler map time, same CSI and same 2-thread CPU as the NVIDIA SDK | 51 ms vs 33 ms (SDK Scene B setting); 22 ms vs 29 ms (NeuralMTI grid); GPU run pending |
| Three drones 17 m apart, multistatic (audit C24) | **0 false tracks per frame** with joint association (1.4 with the earlier greedy grouping) |
| dApp fed by NVIDIA's E3 agent replaying a trace (audit C35) | **2400 of 2400 slots** at 400 slots/s, bit exact, tracks identical to offline |
| O-RAN 7.2x U-plane parser, batched vs reference (audit C36) | **bit exact** at 9, 12, 14 and 16 bits; 0.44 to 0.59 Gbit/s with BFP on 2 CPU threads; GPU pending |
| TR 38.765 drone-sensing profile, 300 UAVs in 20 drops, single CPI (audit C49) | **4 of 6 objectives met**: position error p90 0.27 m horizontal, 0.18 m vertical; radial velocity 0.38 m/s; type-2 false alarm 1.1 %. Not met: missed detection 14 %, type-1 false alarm 20 % (objectives 5 %) |
| Report size per CPI on the TR 38.765 profile: Level A (raw IQ, one sector) vs Level C (9 paths, one sector) vs Level D (13 objects, whole site) | **26.8 MB vs 72 bytes vs 190 bytes**; tracking accuracy with Level C reports within 2.6 % of full precision (audit C50) |
| Sensing service with security, end-to-end chain E12 | forged token refused, every report sealed, **no track inside an exclusion zone ever exposed** |
| Functional audit (`scripts/audit.py`, 53 checks) | **51 pass, 2 warnings (C40, C49), 0 failures** ([AUDIT.md](docs/AUDIT.md)) |

**Three-site architecture run, before and after v0.8.0.** Same scenario (3 sites, 8 targets, 80 frames,
wide beam), only the velocity-consistency fix changed (`scripts/run_senf_demo.py --beam-mode wide`). 97.5 % is
the ceiling of this run: no track exists in the first frames, before confirmation.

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

With steered beams and track dwells (`--beam-mode sweep`) the PLA quad goes from 75 % to 97.5 % (RMSE 11.96 m to
0.74 m) and false tracks from 0.60 to 0.04 per frame. The mini quad's RMSE rises from 1.78 m to 2.89 m in the wide
run; replaying the identical recorded detections through the new fusion leaves it unchanged at 1.78 m, so the
difference comes from a different noise draw (fewer false tracks mean fewer classification dwells, which shifts the
random sequence), not from the fix. Why the PLA quad was lost is explained in
[Deploying on O-RAN](#deploying-on-o-ran-dapp-e3-and-fronthaul-into-the-gpu-v080).

**Closely spaced drones (roadmap item A6).** Three drones 17 m apart are seen by one monostatic and two
bistatic links. When detections are grouped first-come across links, a drone's detection on one link is
often paired with its neighbour's on another. With three links the three path sums can always be fitted, so
these ghosts look precise. Joint association scores every pairing on path sums and angles and keeps the best
disjoint set. Better trackers (Stone Soup JPDA, GM-PHD) only reduce the damage from bad association. Fixing
the association removes it for all three trackers (`scripts/tracker_benchmark.py`, 3 m SDK gate):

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

## System architecture

The design follows the 3GPP TS 23.137 functional split and a vendor-agnostic proof-of-concept layout. Each gNB
site keeps its normal **access RU** and adds a **receive-only sensing RU** a few metres away. An **O-RAN 7.2x
fronthaul tap** feeds the sensing RU's IQ to an **edge NVIDIA GPU**, which reports detections to the core-side
**Sensing Function**.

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

* **[HLD.md](docs/HLD.md)** (DISAC-HLD-001, Issue 2.2): goals, system context, TS 23.137 mapping, sensing modes, deployment, NVIDIA Aerial interoperability, data flow, design decisions, performance, risks, glossary
* **[LLD.md](docs/LLD.md)** (DISAC-LLD-001, Issue 2.2): interface catalogue L1 to L12, waveforms, downlink GPU pipeline, uplink SRS pipeline (single and multi-UE), E3 trace format, message schemas, KPI definitions, timing budget, failure handling, module map, verification matrix
* **[REQUIREMENTS.md](docs/REQUIREMENTS.md)**: minimum hardware, per-link requirements, standards per link, software stack, KPIs
* **[ROADMAP.md](docs/ROADMAP.md)**: phases, multi-band plan, engineering backlog
* **[GPU_SETUP.md](docs/GPU_SETUP.md)**: driver, CUDA and CuPy requirements, install and verification on NVIDIA GPUs
* **[AUDIT.md](docs/AUDIT.md)**: functional audit of every module (37 checks), bugs found and fixed, open issues

## Measured-data path: NVIDIA Aerial E3 traces and uplink SRS sensing

DroneISAC now reads and writes the **E3 replay trace** format of NVIDIA Aerial CUDA-Accelerated RAN. This is
the format of the over-the-air [`nvidia/aerial-isac-srs-iq`](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq)
dataset (n48, 3.625 GHz, 100 MHz, 400 SRS per second, 2x2 and 1x4 gNB arrays). It gives the project two things:

* **Validation on real radio data.** Measured SRS IQ runs through a new uplink SRS bistatic chain (sensing mode M3).
* **A bridge to the NVIDIA stack.** Any simulated channel can be exported as a trace that the E3 agent replays
  into a dApp as if it were live RAN telemetry.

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

```bash
python scripts/srs_trace_pipeline.py                        # synthetic SRS link -> E3 trace -> read back -> detect -> score
python scripts/srs_trace_pipeline.py --trace run-002/srs_iq.trace \
    --network run-002/network.json --targets run-002/targets.json   # a measured run of the dataset
```

| Synthetic UE-to-gNB SRS link (2x2 array, receive-chain phase drift) | Pd | False alarms per CPI |
|---|---|---|
| Slow-time mean removal | 1.00 | 3.2 |
| Band ±0.78 Hz + spatial null rank 1 | 1.00 | 1.5 |
| Same + per-chain direct-path alignment | **1.00** | **0.0** |

<p align="center"><img src="results/srs_trace/srs_rd_maps.png" alt="SRS range-Doppler maps" width="100%"/></p>

The code is independent, needs NumPy only, and the SDK is not a dependency. Design details are in
[HLD section 7](docs/HLD.md#7-nvidia-aerial-interoperability) and [LLD sections 5 and 6](docs/LLD.md#5-uplink-srs-pipeline-m3).
Several UEs at once are covered in the next section.

## Multi-UE uplink sensing, head to head with the NVIDIA SDK

NVIDIA's second sample dApp in ISAC SDK 1.1 (`isac-dapp-002`) does multistatic tracking from every UE in a cell. This
release adds the same capability here, built on the system's own detector and joint association, and compares the
two on identical input.

**How it works** (`droneisac/srs_multistatic.py`). Each phone's SRS reaches the gNB panel as one bistatic link, so
four phones give four ellipses through every target. Per CPI, every combination of at most one detection per link
is solved for a position at a height prior and scored on the path-sum residuals, the 2x2 panel's azimuth (with all
its grating-lobe candidates), and how well the path rates fit one velocity. The best set of combinations that uses
each detection once is kept (the same exact cover as the downlink fusion), and a track is confirmed at once when three
or more links agree.

**The comparison** (`scripts/scene_b_benchmark.py`). A synthetic capture is written in the dataset's exact layout
(`srs_iq.trace`, `ue_map.csv`, `network.json`, `world.json`) with Scene B's geometry: four UEs, a gNB with a 2x2 panel,
a walking pedestrian and a car. Both detectors and both trackers are crossed. Detections move between them through
the SDK's own observations format, and every row is scored by the SDK's `score_tracks` (3 m gate). The SDK runs with
the settings NVIDIA publishes for Scene B (`examples/ota`).

| Capture | Detector + tracker | Tracked | False tracks per frame | Horizontal RMSE | GOSPA |
|---|---|---|---|---|---|
| Clean | **this system + this system** | **1.000** | **0.000** | **0.22 m** | **0.29 m** |
| Clean | SDK + SDK | 0.944 | 0.000 | 0.27 m | 0.57 m |
| Clean | this detector + SDK tracker | 0.639 | 0.000 | 0.21 m | 1.55 m |
| Clean | SDK detector + this tracker | 0.750 | 0.444 | 0.77 m | 1.83 m |
| Impaired | **this system + this system** | **1.000** | **0.000** | **0.22 m** | **0.29 m** |
| Impaired | SDK + SDK | 0.444 | 0.222 | 2.00 m | 3.07 m |

<p align="center"><img src="results/scene_b/scene_b_benchmark.png" alt="Multi-UE SRS head to head with the NVIDIA SDK" width="100%"/></p>

How to read it:

* **On clean data the SDK's detector is the more sensitive one** (Pd 0.92 against 0.86 per link, by the SDK's
  `score`). The fused result is better here because the joint association also uses the panel's azimuth and the rate
  consistency, which the SDK tracker does not use, and confirms a track as soon as three links agree.
* **The impaired capture is this project's own impairment model**: carrier offsets up to 44 Hz, oscillator phase
  drift, 15 ns timing-advance jitter (reported per slot in `toa_us`, as a gNB does) and a phase drift of 0.1 Hz/√s
  per receive chain. With all of them, the SDK detector's Pd per link falls from 0.92 to 0.71 and its false alarms
  rise from 0.5 to 10.2 per snapshot. Tried one at a time, the SDK chain absorbs the carrier offset, the phase drift
  and the timing jitter; the per-chain drift alone accounts for the loss, and the per-chain alignment of this chain
  removes it. NVIDIA's own results on the measured runs (below) show
  that the real Scene B radios do not break its chain, so this row measures robustness to that one effect, not the
  SDK on real data.
* Each half of a chain is tuned for its own other half: mixing detector and tracker costs both.

**Measured data next.** `scripts/dataset_benchmark.py` runs the same chain on the measured Scene B runs (002 to 006)
and prints NVIDIA's published numbers beside it (tracked 0.67 to 1.00, false tracks 0.003 to 0.72 per frame,
RMSE 0.85 to 1.37 m, depending on run and estimator). The dataset sits on Hugging Face, which this build environment
cannot reach, so that run is the next step:

```bash
pip install huggingface_hub
python scripts/dataset_benchmark.py --download --root ~/aerial-isac-srs-iq --runs 004   # one run, about 15 GB
python scripts/dataset_benchmark.py --root ~/aerial-isac-srs-iq                         # runs 002 to 006
```

## NeuralMTI as an optional stage, beyond its 129 m span

NVIDIA's NeuralMTI (ISAC SDK 1.1, early access v0.1.0) is a learned clutter suppressor that cleans each CPI's
range-Doppler map after rank-1 SVD. Two facts from its model card and code shape how it can be used here:

* it was trained on simulation only, on metallic spheres of about 1 m in one city scene, and its card shows a small
  margin on 3GPP UAV targets (+22.8 against +22.3 dB target-to-clutter ratio);
* it sees path lengths from 0 to about 129 m only: the SDK stage crops the map there and refuses a longer window.

[`droneisac/neural_mti.py`](droneisac/neural_mti.py) puts the network into this system's SRS chain two ways:
`native`, the SDK stage exactly as NVIDIA runs it, and `tiled`, the same network slid along range in overlapping
107-bin tiles, each with its own noise floor and history, stitched at the tile centres. The tiled form is this
project's extension: the network is convolutional and normalises every input to its window's noise floor, so a
far tile is formally like a near one. Whether it behaves the same on drones and long-range clutter is what
[`scripts/neural_mti_study.py`](scripts/neural_mti_study.py) measures, against the SVD baseline and this system's
band-stop chain, for drones at 60 to 400 m of excess path.

```bash
pip install -e /path/to/aerial-isac-sdk[measured]
python -c "from aerial_isac.pipeline.neural_mti.weights import download_weights; download_weights()"
python scripts/neural_mti_study.py --checkpoint checkpoints/neural_mti_v0.1.0.pt
```

**Status:** the stage, the tiling and the study run end to end (checked with an untrained network of v0.1.0's
architecture, `--placeholder`, and `tests/test_neural_mti.py`). The trained weights sit on Hugging Face, which this
build environment cannot reach, so **no NeuralMTI result is published yet**; the study's figures will be added
from the first run with the weights.

## Deploying on O-RAN: dApp, E3 and fronthaul into the GPU (v0.8.0)

Two ways into a live network, both now implemented and tested on replayed or generated data.

**1. As an E3 dApp next to the DU.** `dapp/droneisac-srs/` replaces the `isac_srs` Triton model of NVIDIA's
`isac-dapp-002` with this system's chain (`droneisac/dapp_core.py`); the dApp framework and the Triton contract
stay as NVIDIA ships them. The E3 side was tested with NVIDIA's own agent: the standalone harness compiles the
unmodified `e3_agent.cpp` (built natively here, no CUDA or Docker needed) and replays a trace into the same shared
memory and E3AP ports a live cuBB L1 serves. `droneisac/e3_client.py` sets up, subscribes (NVIDIA KPM ran
function 2) and copies each SRS IQ row out of `/e3_ran_buffers` as its indication arrives
(`scripts/e3_replay_test.py`, steps in [dapp/droneisac-srs/README.md](dapp/droneisac-srs/README.md)):

| Gate | Result |
|---|---|
| No dropped slots at the trace's pace | 2400 of 2400 slots at 400 slots/s, no gaps in TAI time |
| Bit exact | every IQ row and every UE parameter equal to the trace |
| Same tracks as the offline replay | 72 maps and 18 track frames identical (tracked 1.00, 0 false, RMSE 0.60 m) |
| Shared-memory row copy (210 kB) | 0.8 ms median, 1.8 ms 99th percentile, inside the 2.5 ms slot |

Inference ran after the pass: on the 2-core CPU here a 4-UE CPI takes about 1.1 s against a 0.32 s hop, so real
time needs the GPU path. A live cuBB L1 has not been used yet.

**2. From the fronthaul, straight into the GPU.** `droneisac/oran_fh.py` decodes O-RAN 7.2x U-plane packets
(eCPRI IQ data, one section per message, dynamic compression header, block floating point per PRB). The batched
parser uses array operations only (a three-byte window per value instead of per-bit work), so it runs unchanged on
CuPy over a NIC ring that already sits in GPU memory; a field-by-field parser is the reference.
One 100 MHz, 4-antenna cell at 30 kHz (`scripts/fronthaul_parser_benchmark.py`, 2-thread CPU):

| IQ width | Packet | Batched = reference | NumPy parse rate | Needed: SRS symbols only / every UL symbol |
|---|---|---|---|---|
| 9 bit BFP | 3844 B | yes | 0.44 Gbit/s | 0.40 / 1.39 Gbit/s |
| 12 bit BFP | 5068 B | yes | 0.52 Gbit/s | 0.52 / 1.83 Gbit/s |
| 14 bit BFP | 5884 B | yes | 0.59 Gbit/s | 0.61 / 2.12 Gbit/s |
| 16 bit, uncompressed | 6564 B | yes | 1.73 Gbit/s | 0.68 / 2.37 Gbit/s |

At 9 and 12 bits the CPU just keeps up with SRS-only forwarding (14 bits falls slightly short); every uplink
symbol, or several cells, needs the CuPy run (pending). The receive path itself is a CPU fallback (pcap or raw socket); the DOCA GPUNetIO path is written down as
a contract (`DocaGpuNetIoSource`) and needs the DOCA SDK and a ConnectX or BlueField NIC. Sending every slot of a
trace through 9-bit fronthaul and this parser into the dApp still tracks every target with no false tracks.

**The printed PLA quad, diagnosed and fixed.** This quad was tracked 85 % of the time with an 11.5 m RMSE and was
expected to need fuse-then-detect. Logging every link showed otherwise: links B and C saw it in every frame at
31 to 34 dB. On link A its path rate is about 2 m/s, inside the MTI notch, so the detection there came from a rotor
line 22 m/s off. With three links the 3D velocity fits any three rates exactly, so the error could not be seen in
the residuals; it went into the vertical speed (about 50 m/s), the track was born with it, and the tracker's gate then
rejected the correct velocities. A fused velocity climbing or sinking faster than 8 m/s is now rejected
(`localize.velocity_from_rates`, audit C34). Three-site run: PLA quad 97.5 % tracked, RMSE 0.44 m; foam fixed wing
2.39 m to 0.73 m; false tracks 0.59 to 0 per frame. Its class is still fixed wing: it flies at about 16 m/s, a
classifier limit.

**Fuse-then-detect for weak targets** (`droneisac/fuse_detect.py`, after arXiv 2607.11955). Each link's map becomes a
robust z-score along range; every grid position reads its own bistatic path on every link; the trimmed mean over
links must exceed a threshold with at least 3 links in support. Targets are taken one at a time with successive
cancellation, refined on the path sums, and dropped if the links' Doppler does not fit one velocity (a ghost where
two targets' ellipses cross). Synthetic Scene B, pedestrian and car with echoes weakened step by step, two seeds,
detect-then-fuse / fuse-then-detect (`scripts/fuse_detect_study.py`; tracks with 3-of-5 confirmation, 3 m gate):

| Echo offset | Found within 10 m per CPI | False per CPI | Tracked | False tracks per frame | GOSPA |
|---|---|---|---|---|---|
| 0 dB | 0.95 / 1.00 | 0.23 / 0.13 | 0.87 / 0.87 | 0.00 / 0.67 | 0.63 / 2.38 |
| -30 dB | 0.93 / 0.98 | 0.13 / 0.20 | 0.77 / 0.57 | 0.00 / 0.90 | 1.00 / 2.79 |
| -38 dB | 0.90 / 0.97 | 0.20 / 0.13 | 0.43 / 0.45 | 0.00 / 0.97 | 2.25 / 3.05 |
| -44 dB | 0.85 / 0.93 | 0.10 / 0.17 | 0.32 / 0.43 | 0.00 / 0.23 | 2.46 / 2.50 |
| -50 dB | 0.65 / 0.67 | 0.13 / 0.10 | 0.00 / 0.32 | 0.00 / 0.00 | 3.00 / 2.51 |

Per CPI, fuse-then-detect finds as many or more targets at similar false-alarm rates. After tracking it only helps
at the weakest echo, where it is the only chain that keeps tracks; at stronger echoes, ghosts that pass the velocity
filter persist and become tracks. It is therefore an option, not the default.

## Tier 3: camera fusion, all target types, drone height, rotor micro-Doppler, drone NeuralMTI (v0.9.0 to v0.11.0)

Tier 3 adds four features, each behind an option whose default keeps the v0.8.0 behaviour. Everything below is
simulation or synthetic data unless stated: the measured dataset holds no drones and no 2x4 array, and the
Hugging Face dataset and a GPU were not reachable from the build environment.

**Regression harness first (R0).** `results/baseline/v0.8.0/` freezes every v0.8.0 result, and
`scripts/regression_check.py` reruns eleven golden checks against it (G1 tests, G2 audit, G3 a deterministic replay
of the recorded three-site detections, G4 to G9 the published runs, G10 frozen interfaces, G11 imports without the
Tier 3 extras). A release ships only when all pass or a changed result is explained in `CHANGELOG.md`; the record
per release is in [docs/AUDIT.md](docs/AUDIT.md).

**8. Camera fusion** (`droneisac/camera.py`, `droneisac/camera_fusion.py`). Reads the dataset's camera files
(`image_labels_pov1.json`, `video_sync_pov1.json`, `targets.json`), maps pixel labels to the ground with a
homography fitted from labelled frames, and matches them with radio tracks (Hungarian, chi-square gate). Modes:
`off` (default), `label` (names tracks, positions untouched) and `fused` (camera points update tracks, never start
them). Synthetic Scene B with a camera on a 6 m pole (`scripts/camera_fusion_study.py`), pedestrian:

| Scenario | Radio only | Camera fused | Identity purity (label mode) |
|---|---|---|---|
| Nominal | 100 %, 1 track id(s), GOSPA 0.72 m | 100 %, 1 track id(s), GOSPA 0.27 m | 1.00 |
| Pedestrian's radio lost for 2.5 s | 92 %, 2 track id(s), GOSPA 1.19 m | 100 %, 1 track id(s), GOSPA 0.28 m | 1.00 |
| Pedestrian hidden from the camera for 2 s | 100 %, 1 track id(s), GOSPA 0.72 m | 100 %, 1 track id(s), GOSPA 0.30 m | 1.00 |

The ground error of the fitted homography (0.30 m) equals the 2-pixel label noise; no identity swaps in any run.
On the measured dataset its ground truth comes from the camera, so fused tracks must be scored on camera-withheld
segments (supported, `withhold=`); that run needs the dataset.

**10. All target types** (`droneisac/classify_tracks.py`, `droneisac/micro_motion.py`). Uplink tracks are named
drone, pedestrian, car, robot, bird or unknown from kinematics, height and each UE map's Doppler column at the
track's range. Synthetic captures now carry micro-motion (limbs, car body and wheels, robot wheels, rotor blades,
wings). Held-out captures (`scripts/target_class_study.py`, grouped by capture):

| Held-out result | Height from the 1 m prior (290 segments) | Height solved, elevation mode (364 segments) | Gate |
|---|---|---|---|
| False drone calls on non-drone segments | 0.9 % | 2.0 % (6 of 297) | at most 2 % |
| Drones recognised | 87.9 % | 89.6 % | at least 90 % |
| Pedestrian, car, robot macro-F1 | 0.82 | 0.85 (0.845) | at least 0.85 |
| Calibration error (ECE) | 0.031 | 0.065 | under 0.05 |
| Accuracy, five classes | 82.8 % | 85.2 % | |

Close to the gates but **not all met**, on synthetic data only: with height solved more drone segments are kept and
recognised, but false drone calls reach the 2 % limit and calibration gets worse. The main confusions are pedestrian
with robot (similar speed and size) and a few birds and robots called drones. Height ranks low in the features
(0.06); radar cross-section, the number of Doppler lines and the off-body Doppler energy rank highest. 40 captures,
5 folds grouped by capture; every number is from simulation.

**11a. Drone height from the array** (`height_mode="elevation"` in `MultiUeConfig`). The four UEs and the gNB sit at
1.2 to 1.4 m, so path sums cannot see height; the v0.8.0 fusion places every target at 1 m. Detections now carry
the rows' elevation (2-D Bartlett), fusion builds 3-D candidates from every grating pair and solves height with
elevation residuals. One drone crossing in front of the gNB at 10, 30 and 60 m height, 25 and 50 m away
(`scripts/height_study.py`):

| gNB array | Tracked, 1 m prior | Tracked, elevation mode | Height RMSE, elevation mode | Positions under 3 m |
|---|---|---|---|---|
| 2x2 at 0.145 m (dataset) | 22 % | 93 % | 0.39 to 1.07 m | 6 of 6 |
| 2x4 at half wavelength | 33 % | 87 % | 1.16 to 3.23 m | 5 of 6 |
| 2x4 at 0.145 m | 33 % | 100 % | 0.23 to 1.50 m | 6 of 6 |

The 1 m prior only keeps drones at 10 m (with a 9 m height error). The wider 0.145 m spacing beats half a wavelength:
its larger vertical aperture is more precise, and the UEs' path sums pick the right grating lobe. Roadmap gate A5
(under 3 m) is met by both 0.145 m arrays, not by the half-wavelength 2x4 at 50 m and 10 m height (3.23 m).

**11b. Rotor micro-Doppler from raw per-symbol samples** (`droneisac/micro_doppler_raw.py`; `E3Client` can
subscribe to the fronthaul `iq_samples` stream). Inside an uplink slot the symbols are 35.7 us apart, so blade tips
show up 1 to 4 kHz from the body, which 400 Hz SRS folds away. Feasibility on synthetic per-symbol samples
(`scripts/micro_doppler_study.py`, quads at 60, 100 and 140 rev/s against pedestrians, cars, robots and birds):

| TDD layout | SNR per sample | Drones flagged | Others flagged | Rotor rate within 10 % |
|---|---|---|---|---|
| DDDSU, 1 uplink slot | 30 dB | 44 % | 0 % | 0 % |
| DDDSU, 1 uplink slot | 40 dB | 100 % | 0 % | 22 % |
| DDDSU, 1 uplink slot | 50 dB | 100 % | 0 % | 22 % |
| 3 consecutive uplink slots | 30 dB | 89 % | 0 % | 25 % |
| 3 consecutive uplink slots | 40 dB | 100 % | 0 % | 22 % |
| 3 consecutive uplink slots | 50 dB | 100 % | 0 % | 22 % |

Rotor presence works at 40 dB per sample (30 dB with three consecutive uplink slots) with no false flags. The rotor
**rate** does not: about a quarter of estimates fall within 10 %, so that gate is not met. A 0.5 ms slot gives only
2 kHz resolution and DDDSU samples the rotation at 400 Hz; a longer contiguous uplink window, full time-domain
samples, or a better rotor model is needed.

**9. Drone NeuralMTI: tooling ready, training pending a GPU** (`droneisac/neural_mti_drone.py`,
`scripts/neural_mti_drone.py`). Every library drone becomes point targets per rigid part, with its material-weighted
RCS, in the SDK's own world format (checked with the SDK's `WorldConfig` loader); `plan`, `trace`, `train`
(optionally fine-tuning from NVIDIA's v0.1.0 weights), `card` and `publish` steps; a hash-checked loader for the
published checkpoint (`RamyRedaM/neural-mti-drone`, proposed). Rotors cannot be ray traced on the SDK's 0.25 s
trajectory splines, so the scenes are rotor-free. Tracing, training and the upload need an NVIDIA GPU, Sionna RT
and the user's Hugging Face token; nothing has been trained or published yet.

## Tier 4: alignment with 3GPP and ETSI (v0.12.0)

Tier 4 makes the results comparable with 3GPP's own drone-sensing evaluation and lines the service up with the
Release 20 architecture. On the TR 38.765 profile, with single-CPI detections, the system meets 4 of the 6
objectives; it misses 14 % of the drones and raises a false alarm in 2 of 10 target-free drops.

| Metric (TR 38.765, gNB monostatic, small UAVs) | Objective | Single CPI | Tracked |
|---|---|---|---|
| Missed detection | 5 % | 14.0 % | 13.7 % |
| False alarm, type 1 (target-free drops) | 5 % | 20.0 % (2 of 10) | 0.0 % |
| False alarm, type 2 (unassociated detections) | 5 % | 1.1 % | 0.4 % |
| Horizontal / vertical error, 90th percentile | 10 m | 0.27 m / 0.18 m | 5.6 m / 3.0 m |
| Velocity error, 90th percentile | 5 m/s | 0.38 m/s (radial) | 25.0 m/s (3-D) |

20 drops with 300 UAVs, UMa-AV, 500 m inter-site distance, 4 GHz, 100 MHz, five UAVs per sector at 25 to 300 m,
speeds to 180 km/h, RCS model 1. Misses are mostly slow or crossing drones in the clutter notch; tracked 3-D
velocity is poor because one monostatic site measures only radial speed. Profile, deviations and sources:
[docs/TR38765_PROFILE.md](docs/TR38765_PROFILE.md).

| Item | What was added | Result |
|---|---|---|
| 4.1 TR 38.765 profile and scorecard | `droneisac/tr38765.py`, `scripts/tr38765_scorecard.py` | Above; audit C49 (WARN: 2 objectives not met) |
| 4.2 TR 38.901 Rel-19 target channel | `droneisac/isac_channel.py`: UMa-AV LOS probability, path loss and shadow fading per leg, RCS model 1 (-12.81 dBsm, 3.74 dB) | Large-scale part only (no clusters and rays, no stochastic background); audit C48 |
| 4.3 Measurement levels C and D | `droneisac/measurement_levels.py`: delay in 2^k Tc, Doppler as radial velocity in 1 km/h, angles in 0.1 deg; TS 23.032 position and velocity | Level C on the recorded three-site run: RMSE +2.6 %, coverage unchanged; Level D within 1.2 m and 0.5 m/s; audit C50 |
| 4.4 TS 23.137 procedures | `droneisac/sensing_service.py`: request content, gNB selection by coverage, capability and load, Sensing Measurement ID, modify, release, fulfilment | Audit C51; end-to-end chain E12 |
| 4.5 Security and privacy (TR 33.777, ETSI GR ISC 004) | `droneisac/sensing_security.py`: signed tokens with scope and area, AES-256-GCM sealed reports with replay protection, exclusion zones, retention | Audit C52; E12: forged token refused, no plaintext report, 6 tracks in an exclusion zone never exposed |
| 4.6 ETSI compliance matrix | [docs/ETSI_COMPLIANCE.md](docs/ETSI_COMPLIANCE.md): GR ISC 003 and GR ISC 002 clause by clause | 10 met, 8 partly, 1 not met (rain attenuation), 2 not applicable; audit C53 |

Everything new is off by default: the earlier chains run as before (regression G1 to G11 and end-to-end E1 to E11).

### Tier 4 sample outputs

The outputs below come from real runs of the v0.12.1 code (`python scripts/tier4_samples.py`, about 4 minutes on a
2-core CPU, seed 0 for the drop and seed 23 for the service session). The files are in
[results/tier4_samples/](results/tier4_samples/); the snippets are shortened with `...` and otherwise unchanged.
All of it is simulation.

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

## Running on NVIDIA GPUs

The simulator is written to run on NVIDIA GPUs. Every array operation goes through one backend module
([`droneisac/backend.py`](droneisac/backend.py)) that selects **CuPy** when a CUDA device is available and
NumPy otherwise. All heavy array code calls `xp` instead of NumPy, so the identical pipeline runs on a DGX
Spark, a GH200 or a workstation GPU without changes. Small per-target and per-detection steps stay on the CPU
where a GPU would not help.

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
The CPU reference takes 0.5 to 0.9 s per link per CPI; the GPU target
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

## Hardware, software and standards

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

## Band roadmap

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

## Quick start

```bash
git clone https://github.com/RamyRedaM/ORAN-ISAC-Sensing-Via-NVIDIA-GPU.git
cd ORAN-ISAC-Sensing-Via-NVIDIA-GPU
pip install -r requirements.txt
pip install "cupy-cuda13x[ctk]"               # NVIDIA GPU, driver 580+ (cupy-cuda12x[ctk] for CUDA 12)
python scripts/gpu_check.py                   # verifies the GPU path against the CPU, prints the speed-up

python scripts/run_senf_demo.py --out out/ --beam-mode wide    # full architecture run, 3 sites, 8 targets
python scripts/run_senf_demo.py --out out/ --beam-mode sweep   # steered sensing beams + track dwells
python scripts/fronthaul_study.py --out out/                   # fronthaul bit-width study
python scripts/band_study.py --out out/                        # n41 / n77 / n78 / FR3 / FR2 table
python scripts/rcs_and_range.py --out out/                     # RCS budget and Pd vs range
python scripts/run_demo.py --out out/                          # link-level demo and plots
python scripts/benchmark.py                                    # per-CPI timing on the active device
python scripts/srs_trace_pipeline.py                           # uplink SRS sensing on an E3 replay trace
pip install stonesoup                                          # optional: JPDA and GM-PHD trackers
python scripts/tracker_benchmark.py                            # closely spaced drones: association and tracker comparison
python scripts/scene_b_benchmark.py                           # multi-UE SRS vs the NVIDIA SDK (SDK optional)
pip install huggingface_hub                                    # optional: measured dataset download
python scripts/dataset_benchmark.py --download --root ~/aerial-isac-srs-iq --runs 004   # a measured Scene B run
python scripts/gpu_rd_benchmark.py                            # range-Doppler timing vs the NVIDIA SDK, same CSI
python scripts/neural_mti_study.py --checkpoint checkpoints/neural_mti_v0.1.0.pt   # NeuralMTI beyond 129 m (SDK + weights)
python scripts/e3_replay_test.py --agent build/e3agent_standalone --capture cap   # dApp vs NVIDIA's E3 agent (see dapp/droneisac-srs)
python scripts/fronthaul_parser_benchmark.py                   # O-RAN 7.2x U-plane parser: bit exactness and Gbit/s
python scripts/fuse_detect_study.py                            # detect-then-fuse vs fuse-then-detect, weak targets
python scripts/camera_fusion_study.py                          # radio tracks fused with camera labels (synthetic camera)
python scripts/target_class_study.py --captures 40             # drone / pedestrian / car / robot / bird on uplink tracks
python scripts/height_study.py                                 # drone height from 2x2 and 2x4 arrays
python scripts/micro_doppler_study.py                          # rotor flag from per-symbol uplink samples
python scripts/neural_mti_drone.py plan                        # drone NeuralMTI: scenes and run plan (trace/train need a GPU)
python scripts/audit.py                                        # 47 ground-truth checks: PASS / WARN / FAIL
python scripts/regression_check.py --fast                      # golden checks against the frozen v0.8.0 results
python scripts/e2e_audit.py --agent <e3agent_standalone>      # 12 end-to-end chains on fresh scenes
python scripts/tr38765_scorecard.py --drops 20 --empty 10   # TR 38.765 drone-sensing scorecard
python scripts/tier4_samples.py                             # sample outputs of the Tier 4 features
pytest -q
```

`DRONEISAC_GPU=0` forces the CPU. GPU requirements per platform (DGX Spark, GH200, RTX), driver and CUDA
versions and troubleshooting: **[GPU_SETUP.md](docs/GPU_SETUP.md)**. Sample outputs of every script are in
[`results/`](results).

## Repository layout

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
  oran_fh.py     O-RAN 7.2x U-plane: generator, reference and batched (CuPy-ready) parsers, BFP, SRS extraction
  fuse_detect.py fuse-then-detect on a position grid (optional detector)
  metrics.py     KPIs aligned with aerial-isac-sdk (3 m gate, false per frame, GOSPA)
  localize.py    monostatic / bistatic geometry, joint multistatic association, Gauss-Newton fusion, 3D velocity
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
                 tr38765_scorecard, tier4_samples, e2e_audit, benchmark, gpu_check, audit, audit_record, regression_check;
                 video/ (precompute.py + render.py for the demo video)
dapp/            droneisac-srs: Triton model, Dockerfile and config for NVIDIA's isac-dapp-002
media/           demo video (MP4), GIF preview and poster
CHANGELOG.md     changes per release and the system version matrix
docs/            HLD, LLD, REQUIREMENTS, ROADMAP, GPU_SETUP, AUDIT; diagrams/ (PNG; sources in diagrams/src/diagrams.py)
results/         sample outputs (plots, JSON, NDJSON result streams)
tests/           unit tests
```

## Test cases and audit

The system is checked at five levels. Each level has its own command, and each answers a different question:

| Level | Command | Question it answers | Result (v0.12.1) |
|---|---|---|---|
| Unit and integration tests | `python -m pytest -q` | Does each building block do what its documentation says? | 87 passed |
| Audit checks | `python scripts/audit.py` | Does the physics and the system match ground truth? | 51 PASS, 2 WARN, 0 FAIL |
| Regression golden checks | `python scripts/regression_check.py --full` | Did a new feature change any earlier result? | 11 PASS in v0.12.0 (all identical or within tolerance) |
| Function-level audit | coverage over all of the above | Was every function actually run and checked? | 506 of 514 functions (v0.11.1) |
| End-to-end audit | `python scripts/e2e_audit.py --agent <e3agent>` | Does every complete chain work, from input data to the final output, on scenes it has never seen? | 8 PASS, 3 WARN, 0 FAIL, 1 SKIP (12 chains) |

A test fails or passes on its own; an audit check reports PASS, WARN (works, but a target figure is not met yet) or
FAIL with the measured number; a golden check compares against the frozen v0.8.0 results in
`results/baseline/v0.8.0/`. All results are from simulation or synthetic data on CPU unless stated.

### Unit and integration tests (pytest)

87 test cases in 21 files under `tests/`. Tests that need the NVIDIA ISAC SDK or PyTorch skip themselves when those
are not installed.

| Area | Files | What the test cases check |
|---|---|---|
| Radar basics | `test_basic.py` | Plastic reflects less than metal; a monostatic link detects a plastic quad; a bistatic link with clock offsets synchronises and fuses |
| Architecture (SenF) | `test_architecture.py` | Fronthaul BFP error grows as the bit width shrinks; a co-sited sensing RU acts as monostatic; transmit beam gain; sensing-function authorisation and link set-up; the exposure function coarsens data for untrusted consumers |
| Association and tracking | `test_association.py`, `test_velocity_consistency.py` | Closely spaced drones give no ghost positions and use every link; the GNN tracker runs on fused data; one wrong path rate (a rotor line in the clutter notch) is rejected by the vertical check and by per-link gating |
| Uplink SRS sensing and E3 traces | `test_e3trace.py`, `test_multiue.py`, `test_srs_gpu.py` | Trace structures match NVIDIA's replay format byte for byte; SRS pilots match the dataset's numerology; trace write and read round trip; clutter band-stop and spatial null; a synthetic SRS link detects a drone; SDK track scoring definitions; multi-UE traces and UE re-attach; CFAR extents; Scene B tracking and SDK exchange; the GPU-ready map equals the NumPy reference |
| O-RAN deployment | `test_dapp.py`, `test_e3_client.py`, `test_oran_fh.py` | The dApp core tracks a replayed trace; the Triton model contract; E3 shared-memory offsets against a file laid out like the agent's; O-RAN 7.2x U-plane bit packing, batched parser equal to the reference, SRS extraction quality, tracking through the fronthaul path |
| Camera fusion (Tier 3, feature 8) | `test_camera_fusion.py` | Ground homography exact without noise and consistent with pixel noise; camera clock lookup at gaps and ends; synthetic camera files; label mode never swaps identities or moves tracks; fused mode survives a long radio drop-out and the camera never creates tracks |
| Target classes (feature 10) | `test_track_classes.py`, `test_dapp_classifier.py` | Class names; every micro-motion model moves; Doppler-column features; segment time units in seconds; the classifier answers `unknown` below 0.5 and is calibrated; in the dApp the classifier labels tracks and never moves, renames or drops one, and the confidence belongs to the reported class |
| Drone NeuralMTI (feature 9) | `test_neural_mti.py`, `test_neural_mti_drone.py` | NeuralMTI maps and tiled filter (with the SDK); drone parts keep the rigid-body RCS; trajectories; generated scenes load with the SDK's own `WorldConfig`; checkpoint hash check and model card |
| Interfaces and packaging | `test_contracts.py`, `test_optional_deps.py`, `test_version.py` | No v0.8.0 field removed or renamed in traces, observations, Triton contract, NDJSON or tracker keys; everything imports without the Tier 3 extras; one version number in three places with a changelog entry |
| Tier 4: 3GPP and ETSI alignment (v0.12.0) | `test_tier4.py` | UMa-AV LOS probability, path loss and shadow fading; RCS model 1 statistics; one shared draw for the two monostatic legs; drops follow the TR 38.765 profile; metrics follow the TR 38.765 definitions; Level C and D quantisation steps and round trip; Level C keeps tracking accuracy; tokens, sealed link, exclusion and retention; TS 23.137 request, refusals, modify, fulfilment and exposure |
| Rotor ghost tracks (v0.11.2) | `test_same_path_floor.py` | The same-path floor is off by default; with a rotor drone it cuts ghost tracks by more than half and keeps every target |
| Function-level audit additions | `test_function_audit.py` | Doppler axis; reference smoothing keeps the carrier offset and removes target Doppler; link profile ignores the notch; downlink classifier save and load; CPU backend; checkpoint download refuses a wrong hash; tracker hybrid rate mode keeps 97.5 % coverage; report saving; U-plane PRB size and pcap packet source; camera class; model card command |

### Audit checks C01 to C53

`scripts/audit.py` runs 53 checks against analytic ground truth or recorded results and prints the measured value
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
| Tier 4 | C48 to C53 | Rel-19 target channel and RCS model 1; TR 38.765 scorecard (C49, WARN: missed detection and type-1 false alarm not met); measurement levels C and D; TS 23.137 procedures; security and privacy; ETSI compliance matrix |

### Regression golden checks G1 to G11

`scripts/regression_check.py` reruns the v0.8.0 workloads on the current code and compares with the frozen results
(`--fast` runs G1, G2, G3, G10 and G11 in about 15 minutes; `--full` runs all eleven, about an hour on a 2-core CPU).
Records: [results/regression/v0.11.0.md](results/regression/v0.11.0.md), [results/regression/v0.12.0.md](results/regression/v0.12.0.md).

| Check | What it reruns | Pass rule |
|---|---|---|
| G1 | Test suite | all pass |
| G2 | Audit checks | no v0.8.0 check changes status |
| G3 | Recorded three-site detections through fusion and tracking | identical |
| G4 | Three-site wide and sweep runs | coverage and false tracks within tolerance |
| G5 | Single-link demo | identical |
| G6 | Synthetic Scene B benchmark (SRS, 4 UEs) | identical |
| G7 | Default capture trace hash, and the dApp through NVIDIA's E3 agent | trace identical; no dropped slots, bit exact, same tracks |
| G8 | O-RAN 7.2x U-plane parser benchmark | bit exact |
| G9 | Tracker benchmark (GNN, JPDA, GM-PHD) | identical |
| G10 | Frozen interfaces | no field removed or renamed |
| G11 | Imports without the Tier 3 extras | all import |

### Function-level audit (v0.11.1)

Every one of the 514 functions in `droneisac/` and `scripts/` was traced while the tests, the audit, the full
regression and every other script ran, and the code was scanned with `pyflakes`. 506 functions ran and were checked
(350 of 351 in the package, 93 % of all statements inside functions). The other 8 need a GPU, the NVIDIA ISAC SDK,
the measured dataset or a live fronthaul stream. Findings: one bug fixed (in the dApp the class confidence could
belong to a different class than the reported one), about ten untested functions now tested and working as
documented, six unused variables removed; no result changed. Details: [docs/FUNCTION_AUDIT.md](docs/FUNCTION_AUDIT.md).

### End-to-end audit (v0.11.2)

`scripts/e2e_audit.py` runs each complete chain of the system whole, from input data to the final output, the way it
would run in service. The scenes are new (seed 23), never used by the golden checks, so this tests the system, not
its memory of earlier runs. Twelve chains (E12 added in v0.12.0) are scored against ground truth. Record: [results/e2e/e2e_audit.md](results/e2e/e2e_audit.md),
numbers in `results/e2e/e2e_audit.json`.

| Chain | What runs end to end | Result | Measured |
|---|---|---|---|
| E1 | Downlink, three sites: scenario, channel, OFDM radar processing, CFAR, localisation, multistatic fusion, tracking, classification | WARN | all 8 targets tracked 93 % of a 3 s run, 0 false tracks; the car's RMSE is 11.7 m (gate 10 m); printed PLA quad classed fixed wing |
| E2 | 3GPP architecture: AF request, NEF, SenF-C (authorisation, gNB selection, links, beams), 3 SenEs, SenF-P (fusion, tracking, dwells), NEF exposure | PASS | 8 targets 93 %, worst RMSE 0.98 m, 0 false; the untrusted AF gets only its area, positions on a 20 m grid and only the allowed fields |
| E3 | Uplink SRS: 4-UE capture, E3 trace file, dApp core, NDJSON track frames, SDK track metrics | PASS | 100 % tracked, 0 false, 0.24 m horizontal RMSE |
| E4 | Live O-RAN: NVIDIA's unmodified E3 agent, E3AP, shared memory, E3 client, dApp | PASS | 1920 of 1920 slots, bit exact, tracks identical to E3 |
| E5 | O-RAN 7.2x fronthaul: U-plane packets with BFP 9 and 16 bit, batched parser, dApp | PASS | same tracking as E3 at both widths |
| E6 | NVIDIA Triton deployment of the dApp | PASS | 1920 requests, no error, 60 maps and every track frame equal to E3 |
| E7 | Camera fusion inside the dApp: camera files, homography, modes off, label, fused | PASS | label mode names 30 tracks without moving them; fused 100 % tracked, RMSE 0.24 to 0.19 m |
| E8 | Drone height and class: quadcopter at 8 m with spinning rotors, dApp in elevation mode with the uplink classifier | **WARN** | height RMSE 1.54 m (prior mode 7.05 m), classed drone; but **5.3 false tracks per frame from rotor lines** (see below) |
| E9 | Rotor micro-Doppler from per-symbol uplink samples | WARN | rotors flagged on every drone and no other target; rotor rate within 10 % on 33 % (known open item) |
| E10 | Drone NeuralMTI release path: run plan, SDK world format, model card, checkpoint hash | PASS | worlds load in the NVIDIA ISAC SDK; wrong checkpoint refused; training needs a GPU |
| E11 | Measured dataset through the dApp | SKIP | the dataset is not reachable from the build environment |
| E12 | 3GPP sensing service with security (v0.12.0): signed request, gNB selection, sealed reports, fulfilment, modify mid-session, exclusion zone, retention, NEF | PASS | forged token refused; 30 reports sealed, none in plaintext; 6 tracks inside an exclusion zone and 6 outside the modified area never exposed |

**Finding from E8: rotor lines become ghost tracks in the uplink chain.** Spinning blades spread the drone's echo over
many Doppler bins at the drone's own path length. The detector reports each bin, and matching them across UEs makes
ghost positions, typically 20 m away, up to 177 m. The target-class study scored classes, not false tracks, so it
was not seen before. v0.11.2 adds an option, `SrsDetectionConfig(same_path_floor_db=15)`, that drops a peak more
than 15 dB below a stronger peak at the same path. It cuts false tracks from 5.3 to 1.1 per frame on this drone
(7.0 to 1.0 with rotors alone, 1.3 to 0.7 with a walking pedestrian) and keeps every target. It stays **off by
default**: turning it on changes the frozen Scene B results slightly (RMSE 0.20 to 0.22 m) and could hide a weaker
real target sharing a path with a stronger one. Recommended for drone scenes; the remaining ghosts are an open item.

## Validation status and limitations

The main points:

| Area | Status |
|---|---|
| **GPU execution** | **Not yet run on a GPU.** The development environment had no NVIDIA GPU or CUDA driver, so CuPy could not run and every result used the NumPy (CPU) fallback. The GPU code path is written but untested; `scripts/gpu_check.py` verifies it against the CPU on first run ([GPU_SETUP.md](docs/GPU_SETUP.md)) |
| Processing speed | CPU: 0.6 to 0.9 s per link per 64 ms CPI. Real time needs about 10 to 15 times more speed; the GPU target is under 20 ms per link. Uplink SRS map: 22 to 51 ms on a 2-thread CPU, comparable with the NVIDIA SDK's own kernel on the same machine |
| NeuralMTI | Stage and range tiling verified with an untrained network only; the study with NVIDIA's trained weights is pending |
| Data | Simulation only. Synthetic captures are written in the measured dataset's exact layout and accepted by the SDK's tools; the measured Scene B runs are the next step (`scripts/dataset_benchmark.py`), then own recordings |
| Multi-UE uplink sensing | Ground targets at a height prior by default, like the SDK tracker; `height_mode="elevation"` (v0.10.0) solves drone height from the array's rows, under 3 m in simulation with the 0.145 m arrays (roadmap A5), not yet on measured data. The impairment that separates the two chains, a phase drift per receive chain, is a model assumption |
| Target and clutter models | Engineering assumptions; to be calibrated against measured data. The TR 38.765 profile uses the TR 38.901 Rel-19 large-scale target channel (UMa-AV LOS probability, path loss, shadow fading, RCS model 1); clusters and rays and the stochastic background are not modelled yet, and rain attenuation is not modelled |
| 3GPP TR 38.765 objectives | 4 of 6 met with single-CPI detection; missed detection (14 %) and type-1 false alarm (20 %, 2 of 10 target-free drops) are above the 5 % objectives; tracked 3-D velocity from one monostatic site is 25 m/s at the 90th percentile (objective 5 m/s). One seed, 20 drops: confidence intervals are wide |
| 3GPP procedures and security | TS 23.137 procedures and TR 33.777 security follow the published Stage 2 and study texts as a model inside one process, not a networked 5G core; keys are generated locally, not from a key-management service |
| Monostatic hardware | 95 dB access-to-sensing RU isolation is assumed, not measured |
| Bistatic in TDD | Assumes the receiving site can listen while the network transmits; needs sensing slots or UE illuminators in practice |
| Classifier | Downlink and uplink (v0.10.0) classifiers trained and tested on simulated data; the measured data has no drones, so the drone class needs flight data |
| Camera fusion and rotor micro-Doppler | Camera fusion tested on a synthetic camera in the dataset's layout, not yet on the dataset; rotor flag from per-symbol samples works in simulation, rotor rate does not yet |
| Drone NeuralMTI | Tooling only; not trained or published (needs a GPU) |
| Doppler ambiguity | Resolved from the range walk inside each CPI (up to at least 80 m/s radial); needs about 15 dB SNR |
| O-RAN deployment | dApp tested against NVIDIA's E3 agent in replay (bit exact, no dropped slots); not yet on a live cuBB L1. U-plane parser bit exact on generated packets; not yet on a real RU capture. DOCA GPUNetIO receive is a documented contract only |
| Closely spaced targets | Three drones 17 m apart: no false tracks with joint multistatic association (audit C24, C30); not yet tested below 10 m spacing or with more targets than links can separate |

Treat every number in this repository as a design target until it is confirmed in hardware.

## Roadmap and sponsorship opportunities

Eighteen months to an operator pilot ([ROADMAP.md](docs/ROADMAP.md)). Work packages open to sponsors and partners:

| Work package | What a sponsor gets | Typical contribution |
|---|---|---|
| WP1 GPU real-time port | Profiled real-time pipeline on DGX Spark / GH200 | GPU hardware, engineering time |
| WP2 O-RAN testbed integration | Live multistatic sensing on 2 to 3 sites with fronthaul tap | RUs, DU, fronthaul switch, lab access |
| WP3 Monostatic sensing RU | Isolation design and measured performance | RF hardware, antenna range |
| WP4 Drone flight campaign | Labelled multi-band dataset incl. plastic and foam drones | Drones, flight permits, test range |
| WP5 Multi-band extension | n41, n77, FR3 cmWave and FR2 mmWave results | Band-specific RUs or channel sounders |
| WP6 Operator pilot | End-to-end pilot with exposure to a C-UAS application | Sites, spectrum, operations |
| WP7 Standards and ecosystem alignment | 3GPP Release 19 ISAC channel model, benchmarks against open ISAC baselines, O-RAN dApp packaging, NeuralMTI comparison | Joint research, GPU time, testbed access |

Sponsors can shape priorities, get early access to results and datasets, and co-author publications.

**Improvement tiers after Tier 3.** A review of 3GPP Rel-19 and Rel-20, ETSI ISG ISAC, O-RAN, NVIDIA Aerial and
2026 research gave 28 improvements in four tiers, about 63 person-weeks for one researcher. Each item has an effort
estimate and a test gate; a release ships only when the audit, regression G1 to G11 and the end-to-end audit show
no earlier result changed.

| Tier | Theme | Release | Effort (weeks) | Status | Main items |
|---|---|---|---|---|---|
| 4 | Alignment with 3GPP and ETSI | v0.12.x | 16 | **Done** (v0.12.0, v0.12.1) | TR 38.765 profile and scorecard; Rel-19 target channel; measurement levels C and D; TS 23.137 procedures; security and privacy; ETSI compliance matrix |
| 5 | NVIDIA Aerial Sense and the first GPU run | v0.13.x | 13 + NVIDIA tools | Needs an NVIDIA GPU and Hugging Face access | first GPU run and timing; train and publish the drone NeuralMTI; sensing from PUSCH channel estimates; dApp on other E3 implementations; camera fusion on Holoscan; measured dataset (chain E11); RU-level raw IQ for rotors |
| 6 | Detection, classification, fusion, scheduling | v0.14.x | 22 | Planned | micro-Doppler-aware detection (replaces the same-path floor); classifier upgrade; rotor-rate fix; soft fusion across sites; track-before-detect; sensing scheduler with communication cost; three sectors pooled to 360 deg; long-range and high-altitude cases |
| 7 | Integration for counter-drone operations | v0.15.x | 12 | Planned | track output in SAPIENT (BSI Flex 335); identity cross-check against TS 23.256 UAV identity and Remote ID; fusion with passive RF sensors; no-fly-zone alerts and an operator view; latency and continuity figures; one non-drone TR 22.837 use case; drone flight campaign |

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
