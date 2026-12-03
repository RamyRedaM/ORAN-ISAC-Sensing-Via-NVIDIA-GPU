# Roadmap

## 1. Programme phases

```mermaid
gantt
  dateFormat  YYYY-MM
  axisFormat  M%m
  title Phases (illustrative kickoff Jan 2027, 18 months to an operator pilot)
  section Foundation
  P1 Real data and GPU port (n78)          :p1, 2027-01, 2M
  section RAN integration
  P2 Live multistatic testbed (n78)        :p2, after p1, 4M
  P3 Monostatic sensing RU + isolation     :p3, 2027-07, 6M
  section Data and AI
  P4 Flight campaign and classifier        :p4, 2027-05, 8M
  section Bands
  B1 n41 and n77 port                      :b1, 2027-07, 3M
  B2 FR3 cmWave (7-8 GHz, 15 GHz)          :b2, 2027-10, 6M
  B3 FR2 mmWave (n257 / n258)              :b3, 2028-01, 6M
  section Pilot
  P5 Operator pilot, 3+ sites              :p5, 2028-01, 6M
```

| Phase | Months | Deliverable | Exit gate |
|---|---|---|---|
| P1 Real data and GPU | M0 to M2 | Ingest of real SRS / IQ captures, CuPy pipeline profiled on DGX Spark, live dashboard | under 20 ms per link per CPI on GPU; tracks match dataset ground truth |
| P2 Live multistatic testbed | M2 to M6 | 2 to 3 sites on an O-RAN testbed, IQ tap, UE-SRS illuminators then gNB-to-gNB sensing slots | live track of a flying drone from 2 or more links |
| P3 Monostatic sensing RU | M6 to M12 | Receive-only sensing RU, isolation design, cancellation | plastic quad detected at 1 km or more |
| P4 Flight campaign and classifier | M4 to M12 | Labelled dataset (6+ drone types incl. plastic and foam), CNN micro-Doppler classifier | 90 % drone vs non-drone on real data |
| B1 n41 / n77 | M6 to M9 | Band parameters, RU support, field check | same KPIs as n78 |
| B2 FR3 cmWave | M9 to M15 | 7-8 GHz and 15 GHz models, larger arrays, wider bandwidth | sub-metre range resolution in trials |
| B3 FR2 mmWave | M12 to M18 | n257 / n258 short-range layer, more occasions per slot | 0.4 m resolution, hover detection in urban canyons |
| P5 Operator pilot | M12 to M18 | 3+ sites, exposure to a C-UAS / public-safety application | false-track rate agreed with the customer |

## 2. Band roadmap: not only centimetre-wave

The same software runs on every 5G NR band: only `NRConfig` (carrier, bandwidth, SCS, slot) and the
array size change. `scripts/band_study.py` produces the table below with the same 64 ms CPI and one
sensing occasion per slot. Ranges are **noise-limited** for the plastic mini quad (Pd 0.9, Pfa 1e-6) under
the stated Tx power and arrays; real ranges will be set by clutter and isolation.

| Band | Bandwidth | Range res. | Velocity res. | Max radial speed | ABS shell reflectivity | Plastic quad RCS | Sensing array | Noise-limited range (Pd 0.9) |
|---|---|---|---|---|---|---|---|---|
| n41 (2.5 GHz TDD) | 100 MHz | 1.5 m | 0.903 m/s | 57.8 m/s | -22.7 dB | -15.6 dBsm | 8x4 | 2.27 km |
| n78 (3.5 GHz TDD) | 100 MHz | 1.5 m | 0.66 m/s | 42.2 m/s | -20.0 dB | -15.5 dBsm | 8x4 | 1.95 km |
| n77 (3.3-4.2 GHz TDD) | 100 MHz | 1.5 m | 0.601 m/s | 38.4 m/s | -19.1 dB | -15.5 dBsm | 8x4 | 1.85 km |
| FR3 cmWave (7.125-8.4 GHz) | 200 MHz | 0.75 m | 0.3 m/s | 38.4 m/s | -13.1 dB | -15.2 dBsm | 16x8 | 2.25 km |
| FR3 cmWave (14.8-15.35 GHz) | 400 MHz | 0.37 m | 0.156 m/s | 40.0 m/s | -12.0 dB | -14.9 dBsm | 16x8 | 1.38 km |
| n258 (26 GHz mmWave) | 400 MHz | 0.37 m | 0.09 m/s | 23.1 m/s | -12.0 dB | -14.5 dBsm | 16x16 | 1.15 km |
| n257 (28 GHz mmWave) | 400 MHz | 0.37 m | 0.084 m/s | 21.4 m/s | -12.0 dB | -14.4 dBsm | 16x16 | 1.1 km |

Assumptions: Tx power 46 dBm (FR1), 43 / 40 dBm (FR3), 35 dBm (FR2) over the carrier; FR3 bandwidths are
assumptions for 6G candidate bands; FR3 and FR2 use larger sensing arrays of similar physical size.

### What each band brings

* **n41 (2.5 GHz):** longest range and widest unambiguous speed; coarser velocity resolution; large TDD
  footprint in several markets.
* **n77 / n78 (3.3 to 4.2 GHz):** the baseline. Mature O-RAN RUs, 100 MHz carriers, about 2 km noise-limited
  range on a plastic quad.
* **FR3 cmWave (7 to 24 GHz):** the 6G candidate range. Twice to four times the bandwidth (0.75 to 0.37 m
  resolution), plastic shells 7 to 8 dB more reflective than at n78, larger arrays in the same aperture. The
  best balance of range and resolution for drone classification.
* **FR2 mmWave (n257 / n258):** centimetre-level detail and strong micro-Doppler, plastic shells as visible as
  at FR3, but shorter range. With one occasion per slot the unambiguous radial speed is only about 21 to
  23 m/s, below a fast FPV drone: FR2 sensing needs 2 to 4 sensing occasions per slot.

### Multi-band operation (later phase)

Detect and track on a low band (n41 / n78), then cue a co-sited FR3 or FR2 sensing layer for
classification and fine localisation. SenF-C already selects links and schedules dwells, so the
multi-band case is an extension of link selection, not a new architecture.

## 3. Engineering backlog

* GPU: batched cuFFT across links, CUDA Graphs, fused kernels, CUDA streams, DOCA GPUNetIO ingest.
* Detection: track-before-detect for very small RCS, Doppler-ambiguity resolution with staggered occasions.
* Classification: CNN on spectrograms, trained on flight data; open-set "unknown drone" class.
* Calibration: fit clutter and RCS models on recorded data; Sionna RT digital twin of each site.
* Robustness: interference from neighbour cells, multipath, rain clutter at FR2.
