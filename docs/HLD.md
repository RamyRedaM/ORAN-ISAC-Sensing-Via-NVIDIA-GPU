# DroneISAC: High-Level Design

<table>
<tr><td><b>Document</b></td><td>DISAC-HLD-001, High-Level Design</td></tr>
<tr><td><b>System</b></td><td>GPU-accelerated 5G NR Integrated Sensing and Communication (ISAC) for low-altitude drone detection</td></tr>
<tr><td><b>Issue</b></td><td>2.11, 28 December 2026</td></tr>
<tr><td><b>Status</b></td><td>Research prototype. Validated in simulation; the measured-data path is implemented and unit tested</td></tr>
<tr><td><b>Author</b></td><td>Ramy Reda (Master's research, Electrical Engineering, Electrical Communications)</td></tr>
<tr><td><b>Companion documents</b></td><td><a href="LLD.md">LLD</a> · <a href="REQUIREMENTS.md">Requirements</a> · <a href="ROADMAP.md">Roadmap</a> · <a href="AUDIT.md">Audit</a> · <a href="LIMITATIONS.md">Limitations</a> · <a href="GPU_SETUP.md">GPU setup</a></td></tr>
</table>

**Revision history**

| Issue | Date | Change |
|---|---|---|
| 1.0 | Nov 2026 | First release: TS 23.137 mapping, deployment view, data flow |
| 1.1 | Dec 2026 | Results refreshed after the functional audit |
| 2.0 | Dec 2026 | Document control, requirement identifiers, interface catalogue. New uplink SRS sensing mode. Interoperability with NVIDIA Aerial (E3 replay traces, aerial-isac-sdk metrics). Restyled diagrams |
| 2.1 | Dec 2026 | Doppler unfolding and full range window (v0.4.0). Joint multistatic association closes risk R4 (v0.5.0) |
| 2.2 | Dec 2026 | Mode M3 extended to several UEs at once; head-to-head with the NVIDIA ISAC SDK 1.1 (v0.6.0) |
| 2.11 | Dec 2026 | v0.16.1: identity check of the tracks against broadcast Remote ID and 3GPP drone identities, with alerts for contradicted declarations, sent on over SAPIENT (item 7.2) |
| 2.10 | Dec 2026 | v0.16.0: SAPIENT (BSI Flex 335 v2.0) output towards counter-drone fusion nodes, from the dApp's tracks or the sensing function's results after exposure control (item 7.1, partly: official test harness open) |
| 2.9 | Dec 2026 | v0.15.0: optional range migration search in the uplink chains for fast targets (item 8.1, partly met); optional 3-D velocity from several sites' radial speeds on the TR 38.765 profile (23.3 to 0.76 m/s, objective met) |
| 2.8 | Dec 2026 | Tier 6, second release (v0.14.1): fusion across sites on the TR 38.765 profile (hybrid: missed detection 15 % to 2 %, objective met); sensing scheduler with communication cost against TS 22.137 refresh rates; three-sector pooling as a general step; long-range and high-altitude study |
| 2.7 | Dec 2026 | Tier 6, first release (v0.14.0): micro-Doppler-aware detection (rotor and limb lines merged into their target, on by default; closes risk R8); rotor rate from per-symbol samples by a multi-rotor fit; optional track-before-detect for weak drones (risk R9) |
| 2.6 | Dec 2026 | Tier 5 (v0.13.0): uplink sensing from PUSCH channel estimates (Aerial Sense level 2) through NVIDIA's E3 agent, with DMRS-pair Doppler unfolding; E3 portability to the cuBB v1.0 shared-memory layout and raw-grid streams of OpenAirInterface's E3 agent (client side); camera fusion as a Holoscan application (Aerial Sense level 3); a run kit for the GPU, NeuralMTI, Holoscan and measured-dataset items |
| 2.5 | Dec 2026 | Tier 4 (v0.12.0): TR 38.765 profile and scorecard; Rel-19 ISAC target channel (large scale) and RCS model 1; measurement levels C and D with 3GPP quantisation; TS 23.137 procedures (request content, gNB selection, Sensing Measurement ID, modify, fulfilment); security and privacy (TR 33.777, ETSI GR ISC 004); ETSI compliance matrix |
| 2.4 | Dec 2026 | Tier 3 (v0.9.0 to v0.11.0): regression harness against frozen v0.8.0 results; camera fusion with the dataset's camera labels; uplink target classes (drone, pedestrian, car, robot, bird); drone height from the gNB array's elevation; rotor micro-Doppler from per-symbol uplink samples (feasibility); drone NeuralMTI training and release tooling |
| 2.3 | Dec 2026 | Deployment on O-RAN (v0.8.0): the uplink chain as an E3 dApp in NVIDIA's isac-dapp-002, tested against NVIDIA's E3 agent; fronthaul into the GPU through an O-RAN 7.2x U-plane parser; velocity consistency in the multistatic fusion; fuse-then-detect option |

---

## Contents

1. [Purpose and scope](#1-purpose-and-scope)
2. [Design goals](#2-design-goals)
3. [System context](#3-system-context)
4. [Logical architecture](#4-logical-architecture-3gpp-ts-23137-mapping)
5. [Sensing modes](#5-sensing-modes)
6. [Deployment view](#6-deployment-view)
7. [NVIDIA Aerial interoperability](#7-nvidia-aerial-interoperability)
8. [End-to-end data flow](#8-end-to-end-data-flow)
9. [Key design decisions](#9-key-design-decisions)
10. [Performance summary](#10-performance-summary)
11. [Risks and open issues](#11-risks-and-open-issues)
12. [Terms and abbreviations](#12-terms-and-abbreviations)
13. [References](#13-references)

---

## 1. Purpose and scope

This document describes the architecture of DroneISAC. DroneISAC turns an existing 5G NR network into a
sensor for drones flying below 300 m. It is written for R&D and engineering teams who need to judge
three things: whether the approach is feasible, how it fits a standard network, and what it would take to deploy.

**In scope:** monostatic, bistatic and multistatic sensing from gNBs. Processing on NVIDIA GPUs at the
edge. Fusion, tracking and classification in the core-side sensing function. Exposure to applications.

**Out of scope:** counter-measures, the radio design of the sensing RU, and commercial OSS/BSS integration.

The design is **vendor agnostic**. It relies only on standard O-RAN 7.2x fronthaul and the 3GPP Release 19/20
sensing architecture. NVIDIA GPUs are the reference compute platform.

## 2. Design goals

| ID | Goal | How the design meets it |
|---|---|---|
| G1 | Detect non-cooperative drones, including plastic, 3D-printed and foam airframes | Echo-based sensing, so the target carries no UE. Material-aware RCS models. Rotor micro-Doppler |
| G2 | Reuse the mobile network with minimum new hardware | One receive-only sensing RU per site, next to the existing access RU, on standard O-RAN 7.2x |
| G3 | Monostatic and multistatic sensing from the same sites | Each sensing RU hears its own site (monostatic) and neighbouring sites (bistatic) |
| G4 | Real-time operation | Stage 1 and Stage 2 run on an edge NVIDIA GPU per site, inside the 64 ms CPI |
| G5 | Standards alignment | Functional split of 3GPP TS 23.137 (SenE, SenF-C, SenF-P, NEF, AF) |
| G6 | Low transport load | Only detection reports leave the site: kbit/s instead of Gbit/s of raw IQ |
| G7 | Vendor neutrality | Any O-RAN 7.2x RU and DU. NVIDIA GPU for the sensing maths |
| G8 | Validation on measured radio data | Reader for NVIDIA Aerial E3 replay traces. Detection and tracking metrics aligned with the aerial-isac-sdk |

## 3. System context

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="diagrams/hld-system-context-dark.png"/><img src="diagrams/hld-system-context.png" alt="System context" width="100%"/></picture></p>
<p align="center"><sub><b>Figure 1.</b> System context. Source: <a href="diagrams/src/diagrams.py">diagrams.py</a></sub></p>

The network lights up the airspace with its normal downlink, and with scheduled sensing reference signals.
Dedicated sensing RUs receive the echoes. Each site turns them into detections at the edge. A central function
fuses the detections into tracks, and applications consume those tracks through the standard exposure interfaces.

**Diagram legend (all figures):**
blue = RAN, green = edge GPU processing, purple = core / sensing function,
grey = external, orange = timing, dashed grey = standard RAN out of scope, dashed green = optional NVIDIA Aerial component.
Colours and type follow GitHub's Primer palette, and each figure switches automatically between a light and a dark version with your GitHub theme.
Every link is labelled with its LLD identifier (L1 to L12) and its interface or protocol (O-RAN 7.2x eCPRI, PTP G.8275.1, F1, NG, SEN1, SEN3, N33, E3).

## 4. Logical architecture (3GPP TS 23.137 mapping)

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="diagrams/hld-logical-architecture-dark.png"/><img src="diagrams/hld-logical-architecture.png" alt="Logical architecture" width="100%"/></picture></p>
<p align="center"><sub><b>Figure 2.</b> Logical architecture and TS 23.137 functional split. Source: <a href="diagrams/src/diagrams.py">diagrams.py</a></sub></p>

| Function | Responsibility (TS 23.137) | Realisation in this design | Code |
|---|---|---|---|
| SenE (gNB) | Receive configuration, generate and collect measurements, report to SenF-P | gNB, sensing RU and edge GPU. Reports detections and micro-Doppler features | `senf.SensingEntity` |
| SenF-C | Authorize requests, select gNBs, configure sensing | Coverage-based gNB selection, illuminator choice, link set, beam sweep and dwells | `senf.SenFC` |
| SenF-P | Collect reports, generate results | Joint multistatic association and Gauss-Newton fusion, 3D Kalman/GNN tracking (JPDA, GM-PHD optional), random-forest classification | `senf.SenFP` |
| NEF | Expose to untrusted AFs | Area filtering and position coarsening | `senf.NEF` |
| AF | Consume results | Trusted (direct, SEN3) or untrusted (through NEF, N33) | prototype client |

## 5. Sensing modes

| Mode | Illuminator | Receiver | Observable | Status |
|---|---|---|---|---|
| M1 Monostatic | Site's own access RU (downlink) | Co-sited receive-only sensing RU | Range, Doppler, 2D angle | Implemented, simulated |
| M2 Bistatic / multistatic downlink | Access RU of one site | Sensing RUs of neighbouring sites | Bistatic path, path rate, angle. 3D velocity when fused | Implemented, simulated |
| M3 Uplink SRS bistatic / multistatic | One or several UEs or fixed CPEs transmitting periodic SRS | Ordinary gNB array (2x2 or 1x4) | Excess bistatic path, range rate, angle per UE link; position and velocity when several UEs are fused | Implemented. Runs on E3 replay traces (simulated or measured); several UEs fused jointly since v0.6.0 |

M3 needs no new radio hardware. It uses the SRS that the gNB already receives for channel sounding. This is
the sensing mode of the NVIDIA over-the-air dataset ([R7]). It complements M1 and M2: it is low cost and
available today, but its resolution and coverage are lower.

## 6. Deployment view

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="diagrams/hld-deployment-dark.png"/><img src="diagrams/hld-deployment.png" alt="Deployment view" width="100%"/></picture></p>
<p align="center"><sub><b>Figure 3.</b> Deployment view, three sites sharing GNSS/PTP time. Source: <a href="diagrams/src/diagrams.py">diagrams.py</a></sub></p>

* **Monostatic.** The illuminating site's own sensing RU sits 2 to 3 m below the access RU and shares its clock.
  It needs high Tx-to-Rx isolation (at least 95 dB in this design) but no inter-site synchronization.
* **Bistatic and multistatic.** Sensing RUs at neighbouring sites receive the same downlink. They need GNSS/PTP
  time. The residual timing offset and CFO are removed using the line-of-sight direct path.
* **Uplink SRS.** No extra hardware. The UE's timing advance and oscillator phase are removed on the direct path,
  per receive chain (see LLD section 5).

## 7. NVIDIA Aerial interoperability

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="diagrams/hld-nvidia-integration-dark.png"/><img src="diagrams/hld-nvidia-integration.png" alt="NVIDIA Aerial interoperability" width="100%"/></picture></p>
<p align="center"><sub><b>Figure 4.</b> Data sources and interoperability with NVIDIA Aerial. Source: <a href="diagrams/src/diagrams.py">diagrams.py</a></sub></p>

| NVIDIA component | Licence | What this design uses | Where |
|---|---|---|---|
| Aerial CUDA-Accelerated RAN, E3 agent (standalone) and E3 replay trace format | Apache-2.0 | Byte-exact reader and writer of SRS records (`E3RT`, v1.2.0). Simulated channels can be replayed into a dApp | `droneisac/e3trace.py` |
| `nvidia/aerial-isac-srs-iq` dataset | CC BY 4.0 | Measured SRS IQ (n48, 100 MHz, 400 SRS/s, 2x2 and 1x4 arrays) as validation input, with `network.json` and `targets.json` | `scripts/srs_trace_pipeline.py --trace` |
| aerial-isac-sdk | Apache-2.0 | Clutter-suppression settings for measured data (zero-Doppler band 0.78 Hz, static spatial null rank 1, CFAR Pfa 1e-10). KPI definitions (3 m gate, `target_tracked`, `false_per_frame`, GOSPA) | `droneisac/srs_sensing.py`, `droneisac/metrics.py` |
| dApp framework (`isac-dapp-002`) and Aerial Data Lake ([R9]) | Apache-2.0 | **v0.8.0:** the uplink chain as a drop-in `isac_srs` Triton model; E3AP setup and subscription to NVIDIA's E3 agent, SRS IQ rows read from its shared memory (link L12) | `dapp/droneisac-srs/`, `droneisac/dapp_core.py`, `droneisac/e3_client.py` |
| E3 agent standalone harness (unmodified `e3_agent.cpp`) | Apache-2.0 | **v0.8.0:** built natively and used to replay a trace into the dApp: 2400 of 2400 slots at 400 slots/s, bit exact, tracks identical to offline | `scripts/e3_replay_test.py` |

All interoperability code is independent and needs NumPy only. The SDK is an optional comparison baseline,
not a dependency.

## 8. End-to-end data flow

| Step | Where | What | Rate (one site, 3 links) |
|---|---|---|---|
| 1 | Access RU | Downlink plus sensing reference signal (comb 2, one occasion per slot) | n/a |
| 2 | Sensing RU | Echoes received, 7.2x U-plane IQ, BFP 12-bit | about 2.6 Gbit/s per sensing RU (sensing REs only) |
| 3 | Fronthaul switch | Mirrors the sensing RU's C-plane and U-plane to the edge GPU | as step 2 |
| 4 | Edge GPU Stage 1 | Sync, clutter map, MTI or Doppler band stop, range-Doppler, beams | stays in GPU memory |
| 5 | Edge GPU Stage 2 | CFAR, rotor and hover detectors, DoA, range-azimuth map | stays in GPU memory |
| 6 | SenE to SenF-P | Sensing data reports | about 0.18 Mbit/s per link (measured) |
| 7 | SenF-P | Fusion, tracking, classification from micro-Doppler dwells | n/a |
| 8 | SenF-P to NEF to AF | Sensing results at the requested refresh rate (10 Hz) | about 0.15 Mbit/s |

## 9. Key design decisions

| ID | Decision | Alternatives considered | Rationale |
|---|---|---|---|
| D1 | Dedicated receive-only sensing RU per site | Full-duplex access RU. SDR receiver | Works with today's TDD gNBs. Isolation is achievable by spacing and RF design |
| D2 | Fronthaul IQ tap as the primary data path | DU-internal data through E3/dApp | Independent of the DU vendor. The E3 path is supported as a second source (D7) |
| D3 | Edge GPU per site | Central GPU cluster | Raw IQ is about four orders of magnitude larger than reports |
| D4 | 12-bit BFP for sensing streams | 9-bit, common for communication | 9-bit breaks bistatic links with a steered beam (441 vs 4 false detections per CPI) |
| D5 | Wide sensing beam by default, sweep as an option | Sweep plus track dwells only | Similar false-track rate in simulation (0.56 vs 0.60 per frame). Sweep halves search revisit |
| D6 | TS 23.137 functional split | Monolithic sensing server | Matches the standard. SenF-P can run in the operator cloud |
| D7 | Support E3 replay traces and SDK metrics | Own formats only | Gives measured-data validation now, and results that can be compared with NVIDIA's published numbers |
| D8 | Per-receive-chain direct-path alignment for SRS | Common phase only | Removes independent chain phase drift. Simulation: false alarms drop from 10.3 to 0 per CPI (LLD section 5) |

## 10. Performance summary

Simulation results after the functional audit (37 PASS, 0 WARN, 0 FAIL). Details are in [AUDIT.md](AUDIT.md).

| Scenario | Coverage / Pd | Accuracy | False rate |
|---|---|---|---|
| Three-site architecture run, 8 targets (v0.8.0) | 97.5 % track coverage, every target | RMSE 0.4 to 2.9 m (PLA quad 11.5 m to 0.44 m) | 0 tracks per frame (was 0.59) |
| Link-level, monostatic | n/a | RMSE 0.2 to 5.4 m | 0.68 tracks per frame |
| Link-level, multistatic | n/a | RMSE 0.5 to 9.5 m | 0.04 tracks per frame |
| Uplink SRS bistatic (synthetic E3 trace, 2x2, chain drift 0.1 Hz) | Pd 1.00 | excess path RMSE 0.39 m, rate RMSE 0.17 m/s | 0 per CPI |
| Classifier (4 classes / drone vs non-drone) | 95 % / 97 % | n/a | n/a |

For reference, NVIDIA's published OTA results with the same KPI definitions (track within 3 m) are 0.72 to
1.00 of target-frames tracked, with 0.85 to 1.10 m horizontal RMSE ([R8]). Running DroneISAC on those
captures is the next step of roadmap phase P1.

## 11. Risks and open issues

| ID | Risk | Impact | Mitigation |
|---|---|---|---|
| R1 | All headline results are simulated | Credibility | Measured-data path (section 7). Run on the OTA dataset next |
| R2 | Not yet profiled on a GPU | Real-time claim not proven | CuPy backend ready. `scripts/benchmark.py` on DGX Spark or GH200 ([GPU_SETUP.md](GPU_SETUP.md)) |
| R3 | Doppler aliasing above 42.8 m/s radial | Fast fixed-wing targets | Mitigated in v0.4.0: unfolding from the intra-CPI range walk (audit C13, C29) |
| R4 | Closely spaced drones | Ghost positions between drones 17 m apart (1.4 false tracks per frame) | Mitigated in v0.5.0: joint multistatic association, 0 false tracks (audit C24, C30); below 10 m spacing still open |
| R5 | The dataset's 0.145 m panel spacing is 1.75 wavelengths | Ambiguous SRS angles | Flag the ambiguity. Resolve it with multistatic geometry or the known UE position |
| R6 | The dApp and the fronthaul parser have run on replayed and synthetic data only | Live integration effort unknown | E3 tested against NVIDIA's own agent (v0.8.0); next: a cuBB L1, a real RU capture, and the GPU path |
| R7 | A slow drone body inside the MTI notch: its rotor line is read as the body's Doppler on one link | Wrong fused velocity, a track that coasts away (the printed PLA quad, 11.5 m RMSE before v0.8.0) | Mitigated in v0.8.0: vertical-speed plausibility of the fused velocity (audit C34); optional per-link rate gating in the tracker |
| R8 | A rotor drone's blade lines reported as separate detections in the uplink chain | Ghost tracks (5.3 per frame on end-to-end chain E8) | Closed in v0.14.0: lines at a target's path from the same direction are merged into it (audit C59; E8 0.07 per frame) |
| R9 | A small drone a few dB under the CFAR threshold on every CPI | Never reported | Partly mitigated in v0.14.0: optional track-before-detect sees it on more links (audit C61); end-to-end gain small; the fusion across sites of v0.14.1 (Tier 6 item 6.4) is not yet in the uplink chain |

## 12. Terms and abbreviations

| Term | Meaning |
|---|---|
| AF | Application Function |
| BFP | Block floating point (O-RAN IQ compression) |
| CFAR / CA-CFAR | Constant false alarm rate / cell-averaging CFAR |
| CPI | Coherent processing interval (128 slots, 64 ms downlink. 128 SRS, 0.32 s uplink) |
| dApp | Distributed application running next to the DU with real-time PHY/MAC access (O-RAN nGRG) |
| DoA | Direction of arrival |
| E3 | Interface between the RAN and dApps. The E3 agent exposes PHY data in shared memory |
| E3 replay trace | Binary file (`E3RT`) that the standalone E3 agent replays as live telemetry |
| GOSPA | Generalized optimal sub-pattern assignment metric |
| MTI | Moving target indication (slow-time mean removal) |
| NEF | Network Exposure Function |
| SenE / SenF-C / SenF-P | Sensing Entity / Sensing Function control / processing (TS 23.137) |
| SRS | Sounding Reference Signal (TS 38.211 6.4.1.4) |

## 13. References

| ID | Reference |
|---|---|
| R1 | 3GPP TS 23.137, Architecture enhancements for Integrated Sensing and Communication |
| R2 | 3GPP TR 22.837, Feasibility study on ISAC (use cases and requirements) |
| R3 | 3GPP TS 38.211, NR physical channels and modulation (SRS, 6.4.1.4) |
| R4 | O-RAN.WG4.CUS, Control, user and synchronization plane specification (7.2x) |
| R5 | ITU-T G.8275.1, PTP telecom profile for phase/time synchronization |
| R6 | NVIDIA Aerial CUDA-Accelerated RAN, `cuPHY-CP/e3agent-standalone/docs/trace_format.md` and `include/replay_format.hpp` (Apache-2.0), github.com/NVIDIA/aerial-cuda-accelerated-ran |
| R7 | NVIDIA, Aerial ISAC SRS IQ dataset (CC BY 4.0), huggingface.co/datasets/nvidia/aerial-isac-srs-iq |
| R8 | NVIDIA, aerial-isac-sdk, `examples/ota/README.md` (Apache-2.0), github.com/NVIDIA/aerial-isac-sdk |
| R9 | D. Villa et al., Programmable and GPU-Accelerated Edge Inference for Real-Time ISAC on NVIDIA ARC-OTA, arXiv:2512.06493 |

The full bibliography (59 entries) is in the [README](../README.md#references).
