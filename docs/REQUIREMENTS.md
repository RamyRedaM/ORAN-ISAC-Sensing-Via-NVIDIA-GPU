# Hardware, Software and Standards Requirements

Link identifiers **L1 to L12** refer to the site diagram in [LLD.md](LLD.md). Values marked *target* are design
targets derived from the simulator; values marked *min* are the minimum to run the reference configuration
(n78, 100 MHz, 3 sites, 3 links per session). All figures are to be confirmed in hardware trials.

---

## 1. Minimum hardware per block

| Block | Minimum | Recommended | Key requirement for sensing |
|---|---|---|---|
| Access RU | O-RAN 7.2x Cat-A RU, n78 100 MHz, 4T4R, 40 W | Cat-B massive MIMO (32T32R or 64T64R) for steered sensing beams | DU must schedule known sensing REs (PRS / CSI-RS style) and signal beam IDs on the C-plane |
| Sensing RU | O-RAN 7.2x RU with transmitter disabled (M-plane), 8 Rx | 32 Rx (8 x 4) for azimuth and elevation | NF at most 5 dB; **fixed gain during a CPI** (no AGC steps inside 64 ms); UL BFP of at least 12 bits or uncompressed 16-bit |
| RU isolation | 95 dB access-to-sensing RU (*target*) | 100 dB or more | 2 to 3 m vertical spacing, RF filtering, optional digital cancellation of the known transmit signal |
| Fronthaul switch | 25 GbE per RU, 100 GbE uplink | O-RAN fronthaul switch with T-BC | port mirroring of C-plane + U-plane without changing timing; PTP T-BC Class C |
| Timing | GNSS receiver + PTP grandmaster per site (PRTC-B) | Enhanced PRTC with holdover | bistatic relative time error under 50 ns (*target*) before correction |
| Edge sensing server | NVIDIA DGX Spark 128 GB (GB10) with ConnectX-7 | NVIDIA GH200 server with BlueField-3 / ConnectX-7 | GPUDirect RDMA from NIC to GPU; 64 GB RAM; 1 TB NVMe for CPI recording |
| SenF-C / SenF-P | 16 vCPU, 64 GB RAM, Kubernetes node | Redundant pair, optional GPU for ML inference | Low-latency link to edge sites (under 20 ms) |
| Test kit | 6 drone types incl. plastic, PLA, foam; RTK GNSS ground truth | Corner reflectors, spectrum analyser, anechoic RCS data | Flight permits from the aviation authority |

## 2. Requirements per link

| Link | Physical | Capacity (*min*) | Latency | Sync | Notes |
|---|---|---|---|---|---|
| L1 Access RU - switch | 25GBASE-SR/LR fibre | 25 Gbit/s | per O-RAN 7.2x transport window | PTP G.8275.1 + SyncE | Carries the sensing beam ID in C-plane |
| L2 Sensing RU - switch | 25GBASE-SR/LR fibre | 25 Gbit/s (sensing REs need about 2.6 Gbit/s at 12-bit BFP; full band all symbols needs more) | per 7.2x window | PTP G.8275.1 + SyncE | UL only; Tx path disabled via M-plane |
| L3 Switch - DU | 25/100 GbE | sum of RUs | per 7.2x window | PTP | unchanged by sensing |
| L4 Mirror - edge GPU | 25/100 GbE to SmartNIC | equal to L2 | under 1 ms to GPU memory | hardware timestamps preserved | must mirror **both** C-plane (which PRBs, symbols, beams) and U-plane (IQ) |
| L5 Time | GNSS antenna + PTP | n/a | n/a | G.8272 PRTC, G.8275.1 profile | relative TE under 50 ns between sensing sites (*target*) |
| L6 Backhaul | as today | as today | as today | n/a | F1 / NG unchanged |
| L7 SenF-C - gNB | IP transport | about 10 kbit/s | under 100 ms | NTP sufficient | TS 23.137 sensing operation configuration |
| L8 SenF-C - edge GPU | IP transport | about 20 kbit/s | under 50 ms (one CPI) | NTP | beam and dwell plans (implementation specific) |
| L9 Edge GPU - SenF-P | IP transport | 0.25 Mbit/s per link (measured 0.18) | under 50 ms | NTP / PTP for report timestamps | sensing data reports |
| L10 Exposure | IP | about 0.2 Mbit/s per session | under 100 ms | n/a | SEN1 / N33 / SEN3 |
| L11 Inter-site | none | 0 | n/a | common GNSS/PTP time only | bistatic needs time, not data |
| L12 E3 (optional) | shared memory on the DU host, or E3 replay trace offline | about 1 Gbit/s per cell at 400 SRS/s (314,496 B per slot) | under 1 ms (dApp framework overhead about 150 us) | slot TAI timestamps | NVIDIA Aerial E3 agent / dApp, pre-standard O-RAN dApp interface |

**Why the edge GPU:** forwarding L2 to a central site costs about 2.6 Gbit/s per sensing RU (7.8 Gbit/s
measured for 3 links at 12-bit BFP), while L9 carries about 0.18 Mbit/s per link: roughly 15,000 times less.

## 3. Standards needed on each link to tap the signal

| Link | What must be tapped or configured | Standards |
|---|---|---|
| L1, L2, L3 | 7.2x split IQ (U-plane), section and beam control (C-plane), RU configuration incl. Tx disable and carrier set-up (M-plane) | O-RAN.WG4.CUS (Control, User and Synchronization Plane, incl. block floating point compression and `udCompHdr` / `iqWidth`), O-RAN.WG4.MP (M-plane, NETCONF / YANG), eCPRI Specification v2.0 (IQ data and real-time control messages), IEEE 802.3 |
| L4 | Passive copy of the sensing RU's C-plane and U-plane, parsed on the GPU | Same as L2 for parsing; mirroring is a switch feature (SPAN / ERSPAN) or a passive optical tap; GPU ingest via NVIDIA DOCA GPUNetIO (software, not a standard) |
| L5 | Time and frequency | IEEE 1588-2019 (PTP), ITU-T G.8275.1 (telecom profile, full timing support), ITU-T G.8262 (SyncE), ITU-T G.8272 (PRTC), ITU-T G.8273.2 (T-BC / T-TSC classes, Class C or better), ITU-T G.8271.1 (network limits), O-RAN WG4 sync topologies LLS-C1 to C3 |
| Air interface | Known sensing reference symbols on the downlink; UL SRS for UE-assisted modes | 3GPP TS 38.211 (PRS, CSI-RS, SRS), TS 38.104 (BS RF requirements and bands), Rel-20 ISAC RAN work items |
| L6 | Unchanged | 3GPP TS 38.470 (F1), TS 38.410 (NG) |
| L7, L9 | Sensing operation configuration and sensing data reporting between gNB (SenE) and SenF | 3GPP TS 23.137 (Rel-20, ISAC Stage 2), TS 22.137 (service requirements); RAN3 protocol work in progress |
| L8 | Beam and dwell plan to the edge processor | Implementation specific (SenF-C / SenF-P interface is not standardized in TS 23.137) |
| L10 | Exposure to applications | 3GPP N33 northbound APIs (TS 29.522 family), SEN1 (NEF - SenF), SEN3 (trusted AF - SenF) |
| L12 / alternative data source | SRS IQ and channel estimates from inside a GPU DU instead of the IQ tap | NVIDIA Aerial dApp framework / E3 interface (pre-standard, O-RAN dApp studies); E3 replay trace v1.2.0 for offline data |
| Evaluation | Channel and target models used for performance claims | 3GPP TR 38.901 Rel-19 ISAC channel model (target RCS, clutter) |

Regulatory (all links): sensing on licensed spectrum needs the operator's spectrum licence conditions to
allow it; flight trials need aviation-authority permits; data handling needs a privacy assessment.

## 4. Software stack

| Layer | Required | Optional / alternatives |
|---|---|---|
| OS | Ubuntu 22.04 or 24.04, or DGX OS | RHEL 9 |
| GPU | NVIDIA driver 580+ with CUDA 13.0 to 13.2, or driver 525+ with CUDA 12.x; GPU of compute capability 7.5+ for CUDA 13 | details in [GPU_SETUP.md](GPU_SETUP.md) |
| Sensing processing | Python 3.10 to 3.14, NumPy 2.0 to 2.4, SciPy, scikit-learn, matplotlib, **CuPy 14** (`cupy-cuda13x[ctk]` / `cupy-cuda12x[ctk]`) | PyTorch for CNN micro-Doppler, Triton Inference Server |
| Fronthaul ingest | NVIDIA DOCA GPUNetIO (or DPDK + gpudev), O-RAN CUS / eCPRI parser | passive capture to PCAP for offline replay |
| Time | linuxptp (`ptp4l`, `phc2sys`) on the edge server | |
| RAN | Any O-RAN 7.2x DU and RUs | NVIDIA Aerial CUDA-Accelerated RAN (GPU L1) + OpenAirInterface L2/L3 |
| Core | Any 5G SA core | Open5GS, OAI CN, core simulator for lab |
| SenF-C / SenF-P | Containers on Kubernetes, REST / gRPC, message bus (Kafka or NATS) | in-process bus for simulation (this repo) |
| Calibration / digital twin | | NVIDIA Sionna RT, NVIDIA Aerial Omniverse Digital Twin |
| Datasets | | NVIDIA `aerial-isac-srs-iq` (Hugging Face) for real SRS captures |

## 5. Performance requirements (targets)

| Metric | Target | Simulated today |
|---|---|---|
| Detection, plastic mini quad, monostatic | Pd 0.9 at 1.5 km | Pd 1.0 at 1.5 km (Monte Carlo) |
| Track coverage, 8 mixed targets | 90 % | 85 to 98 % (the fast printed PLA quad is at 85 %) |
| Position accuracy, multistatic | under 10 m | 0.4 to 11.5 m RMSE (median 0.8 m) |
| Classification, drone vs non-drone | 90 % on real data | 97 % on simulated data |
| False tracks | under 1 per frame per session | 0.59 per frame |
| Latency, echo to result | under 200 ms | one CPI (64 ms) + fusion |
| Processing time per link per CPI | under 20 ms on GPU | about 500 ms on CPU (GPU not yet measured) |
