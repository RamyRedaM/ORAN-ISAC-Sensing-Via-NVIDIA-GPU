# High-Level Design (HLD)

**System:** GPU-accelerated 5G NR Integrated Sensing and Communication (ISAC) for low-altitude drone detection
**Scope:** monostatic and multistatic sensing from commercial-grade gNBs, vendor agnostic, NVIDIA GPU processing
**Status:** research prototype (simulation validated; hardware integration on the roadmap)

---

## 1. Design goals

| # | Goal | How the design meets it |
|---|---|---|
| G1 | Detect non-cooperative drones, including plastic, 3D-printed and foam airframes | Echo-based sensing (no UE on the target), material-aware models, rotor micro-Doppler |
| G2 | Reuse the mobile network with minimum new hardware | One receive-only sensing RU per site next to the existing access RU; standard O-RAN 7.2x fronthaul |
| G3 | Monostatic and multistatic from the same sites | Each sensing RU hears its own site (monostatic) and neighbouring sites (bistatic) |
| G4 | Real time | Stage 1 and Stage 2 on an edge NVIDIA GPU per site, inside the 64 ms CPI |
| G5 | Standards alignment | Functional split of 3GPP TS 23.137 (SenE, SenF-C, SenF-P, NEF, AF) |
| G6 | Low transport load | Only detection reports leave the site: kbit/s instead of Gbit/s of raw IQ |
| G7 | Vendor neutrality | Any O-RAN 7.2x RU and DU; NVIDIA GPU for the sensing maths |

## 2. System context

```mermaid
flowchart LR
  DRONE(["Drones, birds, vehicles<br/>(targets, no UE needed)"])
  NET["Mobile network sites<br/>gNB + sensing RU + edge GPU"]
  SENF["Sensing Function<br/>SenF-C + SenF-P"]
  NEF["NEF"]
  AF1["Trusted AF<br/>C-UAS / public safety operations"]
  AF2["Untrusted AF<br/>third-party application"]
  CORE["5G Core"]
  DRONE -. "RF echo of the 5G downlink" .-> NET
  NET -- "sensing data reports" --> SENF
  SENF -- "sensing operation configuration" --> NET
  NET --- CORE
  SENF -- "SEN3" --- AF1
  SENF -- "SEN1" --- NEF
  NEF -- "N33" --- AF2
```

The network illuminates the airspace with its normal downlink (plus scheduled sensing reference signals),
receives the echoes on dedicated sensing RUs, turns them into detections at the edge and fuses them centrally
into tracks that applications consume through standard exposure interfaces.

## 3. Logical architecture (3GPP TS 23.137 mapping)

```mermaid
flowchart TB
  subgraph RAN["RAN, per gNB site: Sensing Entity (SenE)"]
    direction LR
    ARU["Access RU<br/>Tx + Rx"]
    SRU["Sensing RU<br/>Rx only"]
    DU["DU / gNB"]
    GPU["Edge GPU sensing processor<br/>Stage 1 periodogram<br/>Stage 2 detection"]
    ARU --- DU
    SRU --- DU
    SRU -. "IQ tap" .-> GPU
  end
  subgraph CN["Core network side"]
    SENFC["SenF-C: sensing control<br/>request authorization<br/>gNB discovery and selection<br/>link, beam and dwell planning"]
    SENFP["SenF-P: sensing processing<br/>report collection<br/>multistatic fusion, tracking<br/>classification, result generation"]
    NEF["NEF: exposure"]
  end
  AF["AF: sensing client"]
  AF -- "sensing service request" --> NEF --> SENFC
  SENFC -- "sensing operation configuration" --> DU
  SENFC -- "beam and dwell plan" --> GPU
  GPU -- "sensing data reports" --> SENFP
  SENFC -. "internal, not standardized" .- SENFP
  SENFP -- "sensing results" --> NEF --> AF
```

| Function | Responsibility (TS 23.137) | This design |
|---|---|---|
| SenE (gNB) | Receive configuration, generate and collect sensing measurements, report to SenF-P | gNB + sensing RU + edge GPU; reports detections and micro-Doppler features |
| SenF-C | Receive and authorize requests, select gNBs, configure sensing | Coverage-based gNB selection, illuminator choice, mono + bistatic link set, beam sweep and track dwells |
| SenF-P | Collect reports, generate results | Gauss-Newton multistatic fusion, 3D Kalman tracking, random-forest classification, quality check |
| NEF | Expose to untrusted AFs | Area filtering and position coarsening |
| AF | Consume results | Trusted (direct) or untrusted (through NEF) |

## 4. Deployment view

```mermaid
flowchart LR
  subgraph S1["Site A"]
    A1["Access RU"]; A2["Sensing RU"]; A3["Edge GPU"]
  end
  subgraph S2["Site B"]
    B1["Access RU"]; B2["Sensing RU"]; B3["Edge GPU"]
  end
  subgraph S3["Site C (illuminator for this session)"]
    C1["Access RU"]; C2["Sensing RU"]; C3["Edge GPU"]
  end
  C1 == "monostatic" ==> C2
  C1 == "bistatic" ==> A2
  C1 == "bistatic" ==> B2
  A3 & B3 & C3 -- "reports" --> P["SenF-P (regional DC)"]
  Q["SenF-C"] -- "config" --> S1 & S2 & S3
  T["GNSS / PTP time"] -.-> S1 & S2 & S3
```

* **Monostatic:** the illuminating site's own sensing RU, 2 to 3 m below the access RU, shares its clock.
  Needs high Tx-to-Rx isolation (at least 95 dB in this design) but no inter-site sync.
* **Bistatic / multistatic:** sensing RUs at neighbouring sites receive the same downlink. They need
  GNSS / PTP time; residual timing offset and CFO are removed on the line-of-sight direct path.
* **Benefit of multistatic:** in the link-level demo, position error fell from 3 to 13 m (monostatic only) to
  0.5 to 4 m for targets seen by two or more links, and one CPI gives the full 3D velocity vector.

## 5. End-to-end data flow

| Step | Where | What | Rate (one site, 3 links) |
|---|---|---|---|
| 1 | Access RU | Transmits downlink + sensing reference signal (comb-2, one occasion per slot) | n/a |
| 2 | Sensing RU | Receives echoes, 7.2x U-plane IQ, BFP 12 bit | about 2.6 Gbit/s per sensing RU (sensing REs only) |
| 3 | Fronthaul switch | Mirrors C-plane + U-plane of the sensing RU to the edge GPU | same as step 2 |
| 4 | Edge GPU Stage 1 | Sync, clutter map, MTI, range-Doppler periodogram, beams | stays in GPU memory |
| 5 | Edge GPU Stage 2 | CFAR, rotor and hover detectors, DoA, range-azimuth map | stays in GPU memory |
| 6 | SenE -> SenF-P | Sensing data reports (JSON in the prototype) | about 0.18 Mbit/s per link (measured) |
| 7 | SenF-P | Fusion, tracking, classification via micro-Doppler dwells | n/a |
| 8 | SenF-P -> NEF -> AF | Sensing results at the requested refresh rate (10 Hz) | about 0.15 Mbit/s |

## 6. Key design decisions

| Decision | Alternatives considered | Rationale |
|---|---|---|
| Dedicated receive-only sensing RU per site | Full-duplex access RU; SDR receiver | Works with today's TDD gNBs; isolation achievable by spacing + RF design |
| Fronthaul IQ tap | DU-internal channel estimates (dApp / E3) | Independent of DU vendor; the dApp path is supported as a second data source |
| Edge GPU per site | Central GPU cluster | Raw IQ is about 4 orders of magnitude larger than reports |
| 12-bit BFP for sensing streams | 9-bit (common for communication) | 9-bit breaks bistatic links with a steered beam (441 false detections per CPI vs 4) |
| Wide sensing beam by default, sweep as option | Beam sweep + track dwells | Sweep cut false tracks from 0.76 to 0.48 per frame in simulation but halves the search revisit; both are implemented |
| TS 23.137 functional split | Monolithic sensing server | Matches the standard; lets SenF-P run in the operator cloud |

See [LLD.md](LLD.md) for the hardware wiring, GPU pipeline and message schemas, and
[REQUIREMENTS.md](REQUIREMENTS.md) for hardware, software and standards per link.
