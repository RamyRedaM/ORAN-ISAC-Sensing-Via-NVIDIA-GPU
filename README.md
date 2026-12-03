# Nvidia-Open-Source-ISAC-simulator

NVIDIA GPU based open source monostatic & multistatic ISAC sensing simulator for drone detection (Python package: `droneisac`).

GPU-ready 5G NR ISAC prototype for detecting, locating, tracking and classifying drones of
different shapes and materials, **including plastic, 3D-printed and foam airframes**, with
**monostatic and multistatic** sensing from gNB cells.

It is a simulation-first reference design, inspired by NVIDIA's Aerial ISAC SDK
(SRS-based multistatic, Range-Doppler dApps) and extended where that SDK stops:

| Capability | NVIDIA Aerial ISAC SDK 1.1 | This prototype |
|---|---|---|
| Sensing topology | Multistatic, UE SRS received by the gNB | gNB **monostatic** (DL echo) **plus** gNB-to-gNB **bistatic / multistatic** |
| Targets that carry no UE | Not covered (sensing uses the UE's own uplink) | Any reflector: non-cooperative drones, birds, cars |
| Drone body models | Generic targets in the dataset | 6 drone types: plastic mini quad, PLA printed quad, carbon FPV, foam fixed wing, fiberglass VTOL, carbon hexa; plus bird and car |
| Materials | Not modelled | Material and thickness-aware reflectivity (metal, carbon, fiberglass, ABS/PC, nylon, PLA, EPP foam) |
| Hovering targets | Static clutter removal also removes a hovering target | Rotor-line point detection, rotor "stripe" detector, static-change detector on a learned clutter map |
| Micro-Doppler | Not in v1.1 | Rotor blades, motor bells, wings, wheels; 28 kHz burst; random-forest classifier |
| Bistatic sync | Timing / frequency drift correction | Timing offset and CFO estimated on the direct path |
| Localization | Multistatic tracking | Mono range+angle, bistatic ellipse+angle, Gauss-Newton multistatic fusion, 3D velocity from one CPI |
| Platform | GH200, DGX Spark, CUDA 13 | CuPy on any CUDA GPU, NumPy fallback on CPU |

## Processing chain

```
LS channel estimate H[antenna, slot, subcarrier]  (from cuPHY / E3 / dataset / simulator)
  -> bistatic sync (direct path: timing offset + CFO)
  -> clutter map (zero-Doppler, per beam)          -> static-change detector (hover)
  -> MTI -> Hann -> range IFFT -> Doppler FFT -> 8x4 beam FFT
  -> 2D CA-CFAR (moving targets) + rotor stripe CFAR (multirotors, incl. hover)
  -> peak refinement + 2D DoA -> per-link merge
  -> monostatic / bistatic positions -> multistatic Gauss-Newton fusion (+3D velocity)
  -> 3D Kalman tracker (GNN, M-of-N confirmation)
  -> range-gated 2048-symbol burst -> micro-Doppler features -> random forest class
```

## Layout

```
droneisac/
  backend.py     CuPy / NumPy switch (DRONEISAC_GPU=0 forces CPU)
  config.py      NR numerology (n78, 100 MHz, 30 kHz), gNB nodes, 8x4 arrays, links
  targets.py     materials, drone / bird / car scatterer models, trajectories, RCS budget
  channel.py     per-link CPI synthesis: targets, clutter, foliage, direct path, SI, noise, clock errors
  processing.py  sync, MTI, RD, beams, CFAR, rotor and hover detectors, DoA
  localize.py    mono / bistatic geometry, multistatic fusion, velocity
  tracker.py     3D CV Kalman + Hungarian association
  classify.py    burst features, gate search, random forest training
  scenario.py    3-site demo network and 8 targets
  pipeline.py    end-to-end loop and metrics
scripts/
  run_demo.py        8 s, 3 links, 8 targets: tracks, RD maps, micro-Doppler, metrics
  rcs_and_range.py   RCS budget per drone type and Pd vs range (analytic + Monte Carlo)
  benchmark.py       per-CPI stage timing on the active device
tests/test_basic.py
```

## Run

```bash
pip install -r requirements.txt            # numpy scipy scikit-learn matplotlib
pip install cupy-cuda12x                   # or cupy-cuda13x on CUDA 13 (GH200 / DGX Spark)
python scripts/run_demo.py --out out/
python scripts/rcs_and_range.py --out out/
python scripts/benchmark.py
pytest -q
```

## Results from the CPU run (simulation, see limitations)

* All 8 targets tracked for 97 % of the run, plastic and foam drones included.
* Multistatic fusion cut position error from 3 to 13 m (mono) to 0.5 to 1.4 m for most targets.
* Noise-limited monostatic Pd 0.9 range at n78: about 1.95 km for the plastic mini quad and the
  foam fixed wing (Monte Carlo agrees up to 1.5 km; the processed window ends at 2 km).
* Plastic and foam drones are visible because 90 to 100 % of their echo comes from the battery,
  motors and electronics. The airframe alone is 20 to 30 dB weaker.
* Classifier on held-out simulated bursts: 95 % 4-class, 97 % drone vs non-drone. Plastic quads and
  the foam fixed wing are the hardest (about 89 %). In the demo 7 of 8 tracks got the right class
  (the fast PLA quad was called fixed wing).
* CPU: about 0.5 s per link per 64 ms CPI. Real time needs the GPU path (not measured here).

## Limitations (read before trusting numbers)

* All results are simulated. RCS values, rotor models and clutter are engineering assumptions;
  they need calibration with measured data (NVIDIA's SRS dataset, anechoic RCS, field trials).
* Monostatic sensing assumes a full-duplex or separate receive panel with about 110 dB isolation.
  Commercial TDD gNBs do not do this today.
* Narrow-band target model (target smaller than a range bin), no multipath, flat-earth clutter.
* No CUDA kernels are hand-tuned yet; the CuPy path has not been benchmarked on a GPU here.
* The E3 / Aerial dApp interface is not implemented: `simulate_cpi` is the data source to replace.

## Sample results

Generated by `scripts/run_demo.py` and `scripts/rcs_and_range.py`, stored in `results/`:

![Tracks: monostatic vs multistatic](results/scene_tracks.png)
![RCS budget per drone type](results/rcs_budget.png)
![Range-Doppler maps](results/range_doppler.png)
![Micro-Doppler signatures](results/micro_doppler.png)
![Detection range](results/detection_range.png)

## License

Apache License 2.0, see `LICENSE`.
