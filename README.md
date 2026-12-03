<div align="center">

# Nvidia-Open-Source-ISAC-simulator

### Turning the 5G network into a drone radar: GPU-accelerated monostatic and multistatic ISAC

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](requirements.txt)
[![GPU](https://img.shields.io/badge/NVIDIA%20GPU-CuPy%20%7C%20CUDA%2012%2F13-76B900.svg)](docs/REQUIREMENTS.md#4-software-stack)
[![3GPP](https://img.shields.io/badge/3GPP-TS%2023.137%20Rel--20-0A66C2.svg)](docs/HLD.md#3-logical-architecture-3gpp-ts-23137-mapping)
[![O-RAN](https://img.shields.io/badge/O--RAN-7.2x%20fronthaul-6E3FA3.svg)](docs/REQUIREMENTS.md#3-standards-needed-on-each-link-to-tap-the-signal)
[![Status](https://img.shields.io/badge/status-research%20prototype-orange.svg)](#research-context)

</div>

> **Research context.** This project is under research for the Author's Master's study in Electrical
> Engineering, Electrical Communications. It is shared with R&D teams in industry to invite review,
> collaboration and sponsorship.

---

## Contents

1. [Why this matters](#why-this-matters)
2. [What the simulator does](#what-the-simulator-does)
3. [Key results](#key-results)
4. [System architecture](#system-architecture)
5. [Signal processing on the GPU](#signal-processing-on-the-gpu)
6. [Hardware, software and standards](#hardware-software-and-standards)
7. [Band roadmap: n41, n77, n78, FR3 cmWave, FR2 mmWave](#band-roadmap)
8. [Quick start](#quick-start)
9. [Repository layout](#repository-layout)
10. [Validation status and limitations](#validation-status-and-limitations)
11. [Roadmap and sponsorship opportunities](#roadmap-and-sponsorship-opportunities)
12. [Research context](#research-context)
13. [Citation and license](#citation-and-license)

---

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
| **Sensing modes** | Monostatic (access RU + co-sited receive-only sensing RU) and bistatic / multistatic (neighbouring sites' sensing RUs) |
| **Non-cooperative targets** | Any reflector; no UE on the drone is needed |
| **Drone diversity** | Plastic mini quad, 3D-printed PLA quad, carbon FPV racer, EPP foam fixed wing, fiberglass VTOL, carbon heavy hexacopter, plus bird and car confusers |
| **Material physics** | Half-space and thin-sheet reflectivity for metal, carbon, fiberglass, ABS / PC, nylon, PLA and foam; frequency dependent |
| **Micro-Doppler** | Propeller blades, motor bells, wings and wheels as rotating scatterers; 28 kHz dwell bursts; random-forest classifier |
| **Hovering targets** | Rotor-line detection, rotor "stripe" CFAR and a learned clutter-map change detector |
| **Real RAN effects** | Tx-to-Rx isolation, bistatic timing offset and CFO (estimated and removed on the direct path), O-RAN block floating point quantization |
| **3GPP architecture** | SenE, SenF-C, SenF-P, NEF and AF roles of TS 23.137, with a JSON wire format and measured message sizes |
| **GPU** | All heavy maths through CuPy (cuFFT, cupyx.ndimage) on any NVIDIA GPU; NumPy fallback on CPU |
| **Multi-band** | n41, n77, n78, FR3 cmWave and FR2 mmWave parameter sets |

## Key results

All figures are from simulation on CPU (see [limitations](#validation-status-and-limitations)).

| Result | Value |
|---|---|
| Track coverage, 8 mixed targets incl. plastic and foam, full architecture run | **94 to 97 %** |
| Position RMSE, multistatic fusion | **0.3 to 10.7 m** (median about 2.3 m) |
| Classification, held-out simulated bursts | **95 %** 4-class, **97 %** drone vs non-drone |
| Noise-limited monostatic range, plastic mini quad at n78 (Pd 0.9) | **about 1.95 km** (Monte Carlo Pd 1.0 at 1.5 km) |
| Share of a plastic drone's echo from battery, motors and electronics | **90 to 100 %** (airframe alone is 20 to 30 dB weaker) |
| Transport saved by edge processing | **about 15,000x** (7.8 Gbit/s raw IQ vs 0.53 Mbit/s of reports, 3 links) |
| Fronthaul bits needed | **12-bit BFP**: 9-bit gives 441 false detections per CPI on a bistatic link with a steered beam, 12-bit gives 4 |
| Steered sensing beams + track dwells vs one wide beam | false tracks **0.76 -> 0.48** per frame; foam fixed-wing RMSE **2.5 -> 1.2 m** |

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

<p align="center"><img src="docs/diagrams/readme-hld.png" alt="High-level design" width="100%"/></p>

<sub>Figure: High-level design. Editable source: [readme-hld.mmd](docs/diagrams/readme-hld.mmd)</sub>

### Low-level design (site)

<p align="center"><img src="docs/diagrams/readme-lld-site.png" alt="Low-level design, site" width="100%"/></p>

<sub>Figure: Low-level design, site. Editable source: [readme-lld-site.mmd](docs/diagrams/readme-lld-site.mmd)</sub>

Full documents:

* **[HLD.md](docs/HLD.md)**: goals, system context, TS 23.137 mapping, deployment, data flow, design decisions
* **[LLD.md](docs/LLD.md)**: site wiring and links L1 to L11, waveform, GPU pipeline with array shapes, session sequence, message schemas, timing budget, failure handling
* **[REQUIREMENTS.md](docs/REQUIREMENTS.md)**: minimum hardware, per-link requirements, standards per link, software stack, KPIs
* **[ROADMAP.md](docs/ROADMAP.md)**: phases, multi-band plan, engineering backlog
* **[LIMITATIONS.md](docs/LIMITATIONS.md)**: what is not yet proven, and why results are from the CPU
* **[GPU_SETUP.md](docs/GPU_SETUP.md)**: driver, CUDA and CuPy requirements, install and verification on NVIDIA GPUs

## Signal processing on the GPU

```
Fronthaul IQ (BFP) -> LS channel estimate H[32 antennas x 128 slots x 1638 REs]
 Stage 1  bistatic sync (direct path) -> clutter map -> MTI -> range IFFT -> Doppler FFT -> 8x4 beam FFT
 Stage 2  2D CA-CFAR + rotor stripe CFAR + hover change detector -> 2D DoA -> per-link merge -> report
SenF-P    Gauss-Newton multistatic fusion -> 3D Kalman / GNN tracking -> micro-Doppler dwell -> classifier
```

Every heavy step is a batched cuFFT or a `cupyx.scipy.ndimage` filter in `complex64` / `float32`. The CPU
reference takes about 0.5 s per link per 64 ms CPI; the GPU target is under 20 ms per link.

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
git clone https://github.com/RamyRedaM/Nvidia-Open-Source-ISAC-simulator.git
cd Nvidia-Open-Source-ISAC-simulator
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
  localize.py    monostatic / bistatic geometry, multistatic Gauss-Newton fusion, 3D velocity
  tracker.py     3D constant-velocity Kalman filter with GNN association
  classify.py    micro-Doppler features, range-gate search, random forest
  senf.py        TS 23.137 roles: SensingEntity, SenF-C, SenF-P, NEF, message bus
  scenario.py    demo network and targets
  pipeline.py    link-level end-to-end loop
scripts/         run_senf_demo, fronthaul_study, band_study, rcs_and_range, run_demo, benchmark, gpu_check
docs/            HLD, LLD, REQUIREMENTS, ROADMAP, LIMITATIONS, GPU_SETUP; diagrams/ (PNG + editable .mmd)
results/         sample outputs (plots, JSON, NDJSON result streams)
tests/           unit tests
```

## Validation status and limitations

The full list is in **[LIMITATIONS.md](docs/LIMITATIONS.md)**. The main points:

| Area | Status |
|---|---|
| **GPU execution** | **Not yet run on a GPU.** The development environment had no NVIDIA GPU or CUDA driver, so CuPy could not run and every result used the NumPy (CPU) fallback. The GPU code path is written but untested; `scripts/gpu_check.py` verifies it against the CPU on first run ([GPU_SETUP.md](docs/GPU_SETUP.md)) |
| Processing speed | CPU: 0.6 to 0.9 s per link per 64 ms CPI. Real time needs about 10 to 15 times more speed; the GPU target is under 20 ms per link |
| Data | Simulation only; real SRS captures and own recordings come next (phase P1) |
| Target and clutter models | Engineering assumptions; to be calibrated against measured data and TR 38.901 Rel-19 |
| Monostatic hardware | 95 dB access-to-sensing RU isolation is assumed, not measured |
| Bistatic in TDD | Assumes the receiving site can listen while the network transmits; needs sensing slots or UE illuminators in practice |
| Classifier | Trained and tested on simulated data; needs flight data |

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
