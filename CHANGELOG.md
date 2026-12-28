# Changelog

All notable changes to the system, one entry per release. Versions follow [Semantic Versioning](https://semver.org/)
(0.x: research prototype, interfaces may still change). Each release is a git tag (`v0.8.0`, ...) on the commit
named in the matrix. The version in `pyproject.toml`, `droneisac.__version__` and `CITATION.cff` is the same number and is
checked by a unit test.

## Version matrix

What each system version was released and verified with. "Tests" counts the unit tests collected by `pytest` at the
release commit; "Audit" is the result of `scripts/audit.py` recorded in [docs/AUDIT.md](docs/AUDIT.md) at that commit.

| System version | Date | Commit | HLD issue | LLD issue | Audit | Tests | NVIDIA components tested against |
|---|---|---|---|---|---|---|---|
| **0.16.1** | 2026-12-28 | tag `v0.16.1` | 2.11 | 2.12 | 66 PASS, 6 WARN, 0 FAIL (C40, C49, C61, C65, C67, C70) | 152 | as 0.16.0 |
| 0.16.0 | 2026-12-28 | tag `v0.16.0` | 2.10 | 2.11 | 64 PASS, 6 WARN, 0 FAIL (C40, C49, C61, C65, C67, C70) | 140 | as 0.15.0; Dstl Apex SAPIENT middleware 4.2.0 |
| 0.15.0 | 2026-12-27 | tag `v0.15.0` | 2.9 | 2.10 | 63 PASS, 5 WARN, 0 FAIL (C40, C49, C61, C65, C67) | 129 | as 0.14.1; two new options, both off by default |
| 0.14.1 | 2026-12-20 | tag `v0.14.1` | 2.8 | 2.9 | 61 PASS, 4 WARN, 0 FAIL (C40, C49, C61, C65) | 119 | as 0.14.0; TR 38.765 profile optionally with 3 or 6 neighbour sites and hybrid fusion |
| 0.14.0 | 2026-12-18 | tag `v0.14.0` | 2.7 | 2.8 | 58 PASS, 3 WARN, 0 FAIL (C40, C49, C61) | 111 | as 0.13.0; dApp with the micro-Doppler merge and optional TBD through NVIDIA's E3 agent (G7: 2400 of 2400 slots, bit exact, same tracks as offline; chain E13 PUSCH bit exact) |
| 0.13.0 | 2026-12-14 | tag `v0.13.0` | 2.6 | 2.7 | 56 PASS, 2 WARN, 0 FAIL (C40, C49) | 100 | NVIDIA E3 agent standalone (PUSCH H-estimate ring, bit exact), E3 trace v1.2.0 PUSCH records; OAI L1-KPM shared-memory layout (header v1); Holoscan 5.1 run kit (not run: no GPU) |
| 0.12.1 | 2026-12-13 | tag `v0.12.1` | 2.5 | 2.6 | 51 PASS, 2 WARN, 0 FAIL (C40, C49) | 87 | as 0.12.0; sample outputs of the Tier 4 features |
| 0.12.0 | 2026-12-13 | tag `v0.12.0` | 2.5 | 2.6 | 51 PASS, 2 WARN, 0 FAIL (C40, C49) | 87 | as 0.11.2; TR 38.765 profile, TR 38.901 Rel-19 RCS model 1, TS 23.137 procedures |
| 0.11.2 | 2026-12-13 | tag `v0.11.2` | 2.4 | 2.5 | 46 PASS, 1 WARN, 0 FAIL (C40) | 72 | as 0.11.1; end-to-end audit 7 PASS, 3 WARN, 0 FAIL, 1 SKIP |
| 0.11.1 | 2026-12-10 | tag `v0.11.1` | 2.4 | 2.5 | 46 PASS, 1 WARN, 0 FAIL (C40) | 70 | as 0.11.0 |
| 0.11.0 | 2026-12-09 | tag `v0.11.0` | 2.4 | 2.5 | 46 PASS, 1 WARN, 0 FAIL (C40) | 58 | as 0.10.0; drone NeuralMTI scenes validated with the SDK's `WorldConfig` loader; regression G1 to G11 pass, G7 through NVIDIA's E3 agent |
| **0.10.0** | 2026-12-09 | tag `v0.10.0` | 2.3 | 2.4 | 45 PASS, 1 WARN, 0 FAIL (C40) | 54 | as 0.9.0; E3 agent fronthaul `iq_samples` stream layout (offset test against a file laid out like the agent's shared memory) |
| 0.9.0 | 2026-12-09 | tag `v0.9.0` | 2.3 | 2.4 | 41 PASS, 0 WARN, 0 FAIL | 48 | as 0.8.0; camera fusion tested on a synthetic camera in the dataset's file layout |
| 0.8.0 | 2026-12-09 | tag `v0.8.0` | 2.3 | 2.4 | 37 PASS, 0 WARN, 0 FAIL | 40 | E3 agent standalone (unmodified `e3_agent.cpp`, E3AP 1.0.0), `isac-dapp-002` Triton contract, ISAC SDK 1.1, E3 trace v1.2.0 |
| 0.7.0 | 2026-12-09 | `202f1a8` | 2.2 | 2.3 | 33 PASS, 0 WARN, 0 FAIL | 25 | ISAC SDK 1.1 (range-Doppler timing, NeuralMTI v0.1.0 architecture), E3 trace v1.2.0 |
| 0.6.0 | 2026-12-09 | `0869dde` | 2.2 | 2.2 | 32 PASS, 0 WARN, 0 FAIL | 23 | ISAC SDK 1.1 (head-to-head, `score_tracks`, observations format), E3 trace v1.2.0 |
| 0.5.0 | 2026-12-06 | `5152b84` | 2.1 | 2.1 | 30 PASS, 0 WARN, 0 FAIL | 19 | E3 trace format, SDK KPI definitions |
| 0.4.0 | 2026-12-06 | `ff1cc7c` | 2.0 | 2.0 | 28 PASS, 1 WARN, 0 FAIL | 16 | E3 trace format, SDK KPI definitions |
| 0.3.0 | 2026-12-03 | `3b0a0f6` | 2.0 | 2.0 | 25 PASS, 3 WARN, 0 FAIL | 15 | E3 trace format (first reader and writer), SDK KPI definitions |
| 0.2.1 | 2026-12-03 | `3f1293e` | 1.1 | 1.0 | 22 PASS, 3 WARN, 0 FAIL | 8 | none |
| 0.1.0 | 2026-12-03 | `5656326` | 1.0 (added after the release, `9413c7b`) | 1.0 (same) | no audit yet | 3 | none |

Headline system results per version (simulation, CPU), so a figure in the README can be traced to the release that
produced it:

| System version | Three-site run: track coverage | Three-site run: false tracks per frame | Multi-UE uplink SRS (synthetic Scene B) |
|---|---|---|---|
| 0.14.0 | 97.5 % every target (unchanged, G4) | 0 | 100 % tracked, 0 false; RMSE 0.224 -> 0.222 m (clean), 0.224 -> 0.240 m (impaired), accepted under rule 5 (G6); rotor drone (E8) 0.07 false tracks per frame, was 5.3 |
| 0.9.0 to 0.13.0 | 97.5 % every target (unchanged, regression G4) | 0 | 100 % tracked, 0 false (unchanged, G6); drone height under 3 m with 0.145 m arrays in elevation mode |
| 0.8.0 | 97.5 % every target (PLA quad 0.44 m RMSE) | 0 | 100 % tracked, 0 false; same through NVIDIA's E3 agent (bit exact) |
| 0.7.0 | 85 to 97.5 % (PLA quad 85 %, 11.5 m RMSE) | 0.59 | 100 % tracked, 0 false |
| 0.6.0 | 85 to 97.5 % | 0.59 | 100 % tracked, 0 false (first release) |
| 0.5.0 | 85 to 97.5 % | 0.59 | n/a |
| 0.4.0 | 90 to 97.5 % | 0.56 | n/a |

---

## [Unreleased]

## [0.16.1] - 2026-12-28

Roadmap item 7.2. New and optional; no earlier result changes.

### Added
- `droneisac/identity.py`: decoder for broadcast Remote ID (ASTM F3411), `IdentityChecker`, which flags each track cooperative,
  non-cooperative, not applicable or pending against Remote ID and 3GPP (TS 23.256) identities, and alerts for declared
  positions that the radar contradicts, copied ids, second ids and replayed messages. Synthetic feeds, two sets of 300
  unseen scenes: 96.5 % and 97.0 % of tracks right (gate 95 %), a shifted position flagged in 99.7 % of
  scenes in both. **Gate met; item 7.2 done.**
- SAPIENT output of identities (`id`, `object_info`) and alerts (`SapientNode.alerts`); 783 of 783 track reports and all alerts
  accepted by Dstl's Apex middleware. An alert that touches an exclusion zone is not sent.
- `scripts/identity_study.py`, `scripts/identity_figures.py`; audit checks C71 and C72; `tests/test_identity.py`.

### Known limits
- Synthetic identity feeds only. The check finds false positions, not stolen identities. Offsets below about 15 m (80 m
  at 30 m declared accuracy) are not reliably seen. An honest drone that the radar misses raises an alert.

## [0.16.0] - 2026-12-28

Roadmap item 7.1, the first of Tier 7. New output only; no earlier result changes.

### Added
- `droneisac/sapient.py`: the system as a SAPIENT radar node (BSI Flex 335 v2.0). Registration, status, detection reports
  from the dApp's track frames and the sensing function's results, task answers, a TCP client with the standard's session
  order, `check()` for messages, and `FIELD_MAP`, which places all 25 fields of the two outputs (19 sent, 6 not, each with
  its reason). Heights from a prior are not sent; exclusion zones hold here too.
- `droneisac/sapient_bsi335/`: Dstl's message definitions, unchanged, Apache License 2.0, and their compiled descriptor.
  Optional dependency: `pip install droneisac[sapient]` (protobuf).
- `scripts/sapient_test.py`: live test through Dstl's Apex middleware 4.2.0, unmodified, all nine message checks on: 285 of
  285 track reports of three simulated scenes arrived, none refused; a faulty message was refused.
- `scripts/sapient_samples.py`: map and session figures from the messages that a fusion node decoded.
- Audit checks C69 and C70, `tests/test_sapient.py`.

### Known limits
- **The official test harness has not been run** (Windows only), so item 7.1 is recorded as partly done and C70 as WARN.
- Tasks: only Status, Registration, Start and Stop. No detection probability is sent, because the tracker does not
  estimate one; a middleware that filters on it may drop the reports.

## [0.15.0] - 2026-12-27

Roadmap item 8.1 and the 3-D velocity left open by v0.14.1. Both are options and off by default, so no earlier result
changes.

### Added
- `droneisac/range_migration.py` and `SrsDetectionConfig(migration="search")` for the SRS and PUSCH chains: keystone
  transform per Doppler fold, path-acceleration bank, an energy test that tells a second target from an image of the
  first, subtraction of the echoes found and a second sweep. Detections carry `accel_mps2` and `fold_alts`; with three
  or more links the fusion settles the Doppler folds jointly. Held-out seeds 12 and 13, 15 m/s car of the Tier 5
  scene: tracked 0.33 to 1.00 (SRS 400/s), 0.52 to 0.98 (SRS 100/s), 0.84 to 0.93 (PUSCH TDMA), 0.12 to 0.74 (PUSCH
  FDMA). **The 0.9 gate is met by three of four illuminators, so item 8.1 is recorded as partly met.**
- `Profile(velocity="sites")` on the TR 38.765 profile: every site's radial speed updates the track. Held-out seed 2,
  hybrid fusion, 3 neighbour sites: tracked velocity error 23.3 to 0.76 m/s at the 90th percentile (objective 5),
  horizontal 5.3 to 0.52 m, vertical 3.2 to 0.39 m; missed detection and false alarms unchanged.
- `scripts/migration_study.py`, `scripts/v0150_figures.py`, `scripts/v0150_samples.py` (README samples), `--velocity` in `scripts/site_fusion_study.py`; audit
  checks C66 to C68; `tests/test_v0150.py`.

### Known limits
- False tracks rise with the search on the loop scene for three of four illuminators, and at 100 slots/s also on the
  slow scene (0.14 to 0.67 per frame).
- The search takes about 4 s per link and CPI on a 2-core CPU; it is not available in the dApp's batched path,
  with track-before-detect or with `keep_maps`, which raise `NotImplementedError`.

### Changed (documents only, no code change since v0.14.1)
- README roadmap rewritten: status per tier (13 of 42 items done, 3 partly, 26 remaining), per item with result or
  what it needs, and per programme phase; open items as a short list.
- Statements that predated v0.14.1 corrected: fusion across sites runs on the TR 38.765 profile, not yet in the uplink
  chain that track-before-detect uses; its single-CPI type-1 false alarm was one drop in 10 higher on the held-out seed.

## [0.14.1] - 2026-12-20

Tier 6, second release: items 6.4, 6.6, 6.7 and 6.8 of the Tier 6 plan.

### Added
- **6.4 Fusion across sites** (`tr38765.neighbor_nodes`, `combine_sites`, `Profile.neighbor_sites` / `fusion` /
  `soft_*` / `solo_snr_db` / `cell_margin_m`): the TR 38.765 profile can add 3 or 6 neighbouring sites (each with the
  sector facing the centre cell) and fuse them `hard` (union of decisions) or `hybrid` (centre detections alone;
  neighbour detections and the centre's weak candidates need two sites with a summed SNR of 14 dB, or one neighbour
  at 25 dB or more; only inside the centre cell). `processing.ProcParams.weak_pfa`: a second, looser CFAR level whose
  candidates are marked `weak` and never change the strong detections. `evaluate(..., compare=(...))` scores several
  modes on the same simulated CPIs. `scripts/site_fusion_study.py`, `results/site_fusion/`.
- **6.6 Sensing scheduler** (`droneisac/sensing_scheduler.py`): resource share and throughput lost per CPI length
  and refresh period (one symbol of 14 per slot; 100 MHz, DDDSU, 5 bit/s/Hz assumed), TS 22.137 refresh rates for
  categories 1 to 4, `plan()` choosing the shortest CPI that meets a missed-detection target, `tradeoff()`,
  `doppler_floor_mps()`. `scripts/scheduler_study.py` measures the profile at 16 to 128 ms CPIs,
  `results/scheduler/`.
- **6.7 Sector pooling**: `localize.pool_sectors` (the v0.12.0 profile's sector merge, now general;
  `tr38765._merge_sectors` is an alias) and `scenario.three_sector_site`. `scripts/sector_sweep.py`,
  `results/sector_sweep/`.
- **6.8 Long range and high altitude**: `scripts/long_range_study.py` (six ground-range bands to 3 km, three height
  bands), `results/long_range/`.
- Audit checks C62 to C65; `tests/test_tier6_v0141.py` (8 tests); `scripts/tier6_samples.py` figures 6 to 9.

### Changed
- `tr38765.score_drop`: a single-CPI radial velocity is scored from the detecting site (the same origin as before
  for the centre site). `run_drop` groups links by site and merges strong and weak detections separately.
- `processing.merge_link_detections`: weak candidates are merged after, and never into, the strong detections.

### Results (before -> after, simulation)
- TR 38.765 profile, seed 0, 300 UAVs, 10 target-free drops: missed detection 15.0 % (centre site) -> 2.0 % (hybrid,
  3 neighbour sites), objective 5 % now met; false alarm type 1 30 % -> 30 %, type 2 2.2 % -> 1.9 %; tracked missed
  detection 12.7 % -> 1.0 %. Hard fusion: 1.3 % missed but type-1 false alarms 60 %. Thresholds tuned on seeds 0 and 1;
  held-out seed 2: missed 16.0 % -> 2.3 % (tracked 14.7 % -> 2.0 %), type 2 4.6 % -> 4.0 %, single-CPI type 1
  30 % -> 40 % (one more of 10 target-free drops; tracked 0 % -> 0 %).
- Scheduler: centre site alone, missed detection 29 % / 20 % / 16 % / 10 % at 16 / 32 / 64 / 128 ms CPIs; with hybrid
  fusion TS 22.137 categories 1, 2 and 4 met at 0.46 %, 2.3 % and 4.6 % resource share per site.
- Azimuth sweep: one sector 19 of 36 bearings; three sectors not pooled 36 with 21 duplicates; pooled 36 with 0.
- Long range, one site: missed detection 17 / 10 / 23 / 43 / 77 % from 0.25 to 2.5 km, 100 % beyond the 2.5 km
  comb-2 ambiguity; 90th-percentile position error passes 10 m between 1.5 and 2 km.

### Effect on earlier results
- None: the profile's default (centre site, no weak candidates) runs the same code path (audit C49 gives the v0.12.0
  scorecard, 14.0 % missed detection, exactly).

### Verified
- Unit tests 119 passed; audit 61 PASS, 4 WARN (C40, C49, C61, C65), 0 FAIL; regression G1 to G11 all PASS (G1 and G8
  on rerun, `results/regression/v0.14.1.md`); end-to-end 11 PASS, 1 WARN (E1), 0 FAIL, 1 SKIP (E11), as in v0.14.0.

## [0.14.0] - 2026-12-18

Tier 6, first release (detection): items 6.1, 6.3 and 6.5 of the Tier 6 plan. Also carries the 15 December Tier 5
close-out (GPU run, drone NeuralMTI, Holoscan run, measured dataset, OAI's own agent and RU-level IQ carried over,
each with its unblocker, in `docs/ROADMAP.md`) and the Tiers 8 to 10 roadmap from the December 2026 review.

### Added
- **6.1 Micro-Doppler-aware detection** (`srs_sensing.merge_lines`, used by `detect_cpis`, `srs_gpu.detect_batch` and
  `pusch_sensing`). A weaker peak within `md_path_m` (1.6 m) of a stronger kept peak's path whose antenna snapshot
  correlates at `md_corr_min` (0.8) or more is merged into it as a micro-Doppler line; `SrsDetection.md_rates_mps` and
  `md_rel_db` carry the lines. **On by default**; `md_path_m=None` restores v0.13.0. Replaces the same-path floor
  (kept as an option). Chain E8: false tracks 5.33 -> 0.07 per frame, drone tracked every frame, height RMSE 1.77 m.
- **6.5 Track-before-detect** (`droneisac/tbd.py`): per-link score recursion along rate-consistent paths, threshold
  from noise streamed through the detector's own processing with the antenna number matched to the data's spread,
  CFAR targets and their sidelobes blanked; in `detect_cpis(tbd=)`, `detect_batch(tbds=)`, `SrsDappCore` and
  `MultiUeSrsSensor` through `MultiUeConfig.tbd`. **Off by default.** `SrsDetection.tbd`; dApp observations carry
  `"tbd": true`.
- `scripts/tbd_study.py` (CFAR against TBD, 3 seeds, `results/tbd/tbd_study.json`); `scripts/tier6_samples.py`
  (`results/tier6_samples`: rotor rate, merged lines on a range-rate map, the TBD study, chain E8 frame by frame,
  the weak drone per link; `--only` remakes single figures).
- Audit checks C59 (merge), C60 (rotor rate), C61 (TBD, WARN). `tests/test_tier6.py` (10 tests).

### Changed
- **6.3 Rotor rate** (`micro_doppler_raw.fit_rotor_rate`, `body_tone`): the body is removed as one Doppler tone over the
  whole window and the rate comes from a multi-rotor dictionary fit (any blade count) with an octave check; the
  v0.13.0 single two-blade rotor fit is gone. Chain E9 rate within 10 %: 3 of 9 -> 9 of 9 (PASS); micro-Doppler
  study 22 % -> 100 %. `analyse()` keeps its interface; `RotorEstimate.match` is now the explained energy share.
- `Tracker`: a measurement that includes TBD detections (`"tbd": true`) confirms a track only by M-of-N hits, not by
  link count.
- `tests/test_same_path_floor.py` now compares v0.13.0 grouping, the floor and the default merge.
- Chain E9 gate text: the rotor rate is no longer a known open item.

### Effect on earlier results (design rule 5: intended, before -> after)
- Chain E8 (rotor drone, dApp, elevation mode): false tracks 5.33 -> 0.07 per frame; height RMSE 1.54 -> 1.77 m; classed
  drone 8 -> 13 of 15 frames. In the 1 m height-prior mode (ground targets) the 8 m drone is no longer tracked by
  chance associations of rotor lines (100 % -> 13 % of frames); drones need `height_mode="elevation"`.
- Chain E9: rotor rate within 10 % 3 -> 9 of 9. Micro-Doppler study: 22 % -> 100 % at 40 dB.
- Regression G6 (synthetic Scene B, frozen since v0.8.0): horizontal RMSE 0.2237 -> 0.2222 m (clean capture) and
  0.2235 -> 0.2402 m (impaired), GOSPA 0.2859 -> 0.2807 m and 0.2859 -> 0.2960 m; tracked share and false tracks
  unchanged. The extended pedestrian and car spread Doppler peaks that now merge. Recorded in
  `results/baseline/accepted_changes.json`, which the regression check reads.
- Chains E3 to E7 (ground scene, seed 23): GOSPA 0.32 -> 0.48 m and E4 within 1 m 1.00 -> 0.93, from a 1 m shift of the
  car's track in the last 3 of 15 frames (a weak peak 44 dB under the car, merged, had been used by the joint
  association); tracked share, false tracks and horizontal RMSE unchanged. Chain E13 (PUSCH): 98 -> 94 offline
  detections, tracks unchanged.
- Unchanged: downlink results (G3, G4, G5, G9 identical or within tolerance), the trace and the dApp through NVIDIA's
  E3 agent (G7), interfaces (G10), chains E1, E2, E10 to E12.

### Verified
- Unit tests 111 passed; audit 58 PASS, 3 WARN (C40, C49, C61), 0 FAIL; regression G1 to G11: 10 PASS with G6 against
  the accepted values, G8 FAIL on timing only (bit exact; the v0.13.0 code fails the same way on this VM,
  `results/regression/v0.14.0.md`); end-to-end 11 PASS, 1 WARN (E1), 0 FAIL, 1 SKIP (E11).

## [0.13.0] - 2026-12-14

Tier 5, NVIDIA Aerial Sense and the first GPU run: the items this build environment can run (no NVIDIA GPU; Hugging
Face, NVIDIA's download server and the OpenAirInterface GitLab not reachable), and a one-command run kit for the rest.

### Added
- **5.3 Sensing from PUSCH channel estimates** (`droneisac/pusch_sensing.py`, Aerial Sense level 2). PUSCH records
  in NVIDIA's E3 replay trace format (`PuschSlotHeader` 34 B, `PuschUeMetrics` 73 B, `hest` blob
  `[n_dmrs, n_subcarrier, n_bs_ants, n_layers]`, `h_offset`/`h_size` in samples); synthetic Scene B PUSCH captures
  (`fdma`: band shared every uplink slot, `tdma`: UEs in turn with the whole band; DMRS on symbols 2 and 11, LS on
  the DMRS subcarriers); a detector that runs the SRS clutter chain on each DMRS position and uses the phase
  between the two snapshots (0.32 ms apart) to unfold the Doppler beyond the +-200 Hz of a 400 Hz sequence;
  `PuschMultiUeSensor` (same fusion and tracker as SRS). `E3Client.pusch_slots` reads the H-estimate ring of the
  agent's shared memory from each indication's `h_estimates` reference (`PUSCH_STREAMS`).
  - `scripts/pusch_e3_test.py`: through NVIDIA's unmodified E3 agent, 960 of 960 slots, every H estimate bit exact,
    the same detections as offline (both scheduling modes).
  - `scripts/pusch_study.py`: against SRS on Scene B and a fast-car scene (`results/pusch/`).
- **5.4 E3 portability, client side** (`droneisac/e3_client.py`): the cuBB v1.0 shared-memory header (version 1,
  64 B) that OpenAirInterface's E3 agent writes, besides NVIDIA's v1.1.0 (200 B); OAI's flat L1-KPM indication;
  `srs_row_from_fh` cuts the SRS symbols out of a raw post-FFT grid so the unchanged dApp core runs on a RAN that
  streams only the grid. OAI's own agent was not run: building it needs `libe3` and a newer `asn1c`.
- **5.5 Camera fusion on Holoscan** (`droneisac/holoscan_fusion.py`): slot source, sensing with late camera fusion,
  frame sink as Holoscan operators; the same stages run without Holoscan (`run_local`) and give track frames
  identical to the v0.9.0 camera fusion. Holoscan itself needs the NVIDIA driver to import, so it was not run here.
- **Run kit** `scripts/tier5_gpu_kit.py` for a GPU host: 5.1 (GPU equal to CPU, 20 ms per link per CPI, timing
  next to NVIDIA's published figures), 5.2 (drone NeuralMTI trace, train, study, card, optional upload),
  5.5 (Holoscan run, identical frames, latency) and 5.6 (measured dataset, chain E11), each checked against its
  gate; a missing prerequisite is reported as NOT RUN with its reason.
- Audit checks C54 to C58, end-to-end chain E13, `tests/test_tier5.py` (13 tests).

### Verified
- Regression G1 to G11: 11 PASS (`results/regression/v0.13.0.md`); audit 56 PASS, 2 WARN (C40, C49), 0 FAIL; end-to-end
  9 PASS, 3 WARN, 0 FAIL, 1 SKIP, chains E1 to E12 identical to the v0.12.0 record; 100 tests.

### Added after the tag (README)
- `scripts/tier5_samples.py` and `results/tier5_samples/`: range-Doppler maps from SRS, PUSCH FDMA and TDMA on one link;
  Scene B tracks per illuminator; reported against true rate (DMRS-pair unfolding); copy time per slot through
  NVIDIA's E3 agent; the shared-memory layouts of NVIDIA's and OAI's agents (OAI never writes its PUSCH and
  H-estimate regions); the Holoscan graph with time per frame; the GPU kit's report on a machine without a GPU.

### Not done (needs what this environment lacks)
- 5.1 first GPU run, 5.2 drone NeuralMTI training, 5.5 the Holoscan run, 5.6 the measured dataset: the run kit does
  them on a GPU host. 5.4 against OAI's running agent: needs `libe3` and `asn1c` built. 5.7: NVIDIA's RU tools are
  planned for 2027.

### Checked on 0.12.1, before this release (14 December 2026)
- Regression G1 to G11 11 PASS (`results/regression/v0.12.1.md`); audit 51 PASS, 2 WARN, 0 FAIL; end-to-end 8 PASS,
  3 WARN, 0 FAIL, 1 SKIP, every measured value identical to the v0.12.0 record; function-level trace 410 of 421
  package functions, 94 % of statements; `pyflakes` only unused imports.
- README corrected (release history, test labels, refreshed counts, CPU timing re-measured, rotor ghost
  limitation, references 62 to 67); `docs/TR38765_PROFILE.md` placeholder draft links replaced.

## [0.12.1] - 2026-12-13

### Fixed
- `SensingFunction` (TS 23.137 procedures): SenF-C now builds the sensing links from the selected gNBs only. Before,
  a gNB excluded for load or capability was dropped from the entity list but could still appear as the illuminator
  of a link. Found while producing the sample outputs; test `test_tier4.py` and audit C51 now check the links too.

### Added
- `scripts/tier4_samples.py` and `results/tier4_samples/`: sample outputs of the Tier 4 features from real runs (one
  TR 38.765 drop, the scorecard chart, a Level C and Level D report with sizes, a TS 23.137 session with refusals,
  modify, fulfilment and exposure, and a sealed report). Shown in the README.
- README updated throughout for Tier 4 (capabilities, key results, validation status, roadmap Tiers 4 to 7).

## [0.12.0] - 2026-12-13

Tier 4: alignment with 3GPP Rel-19 / Rel-20 and ETSI ISG ISAC. Every new feature is off by default; the
earlier chains, results and interfaces are unchanged.

### Added
- **TR 38.765 profile and scorecard** (`droneisac/tr38765.py`, `scripts/tr38765_scorecard.py`, `results/tr38765/`,
  `docs/TR38765_PROFILE.md`): UMa-AV, 500 m ISD, 4 GHz, 100 MHz, 5 small UAVs per sector at 25 to 300 m, gNB
  monostatic sensing, scored with the TR 38.765 definitions. Single CPI: 4 of 6 objectives met (position 0.27 m
  horizontal and 0.18 m vertical, radial velocity 0.38 m/s at the 90th percentile, type-2 false alarm 1.1 %);
  not met: missed detection 14.0 % and type-1 false alarm 20 % (2 of 10 target-free drops). Deviations stated.
- **Rel-19 ISAC target channel, large scale** (`droneisac/isac_channel.py`): UMa-AV LOS probability, path loss
  and shadow fading per leg (TR 36.777 Annex B), RCS model 1 for a small UAV (-12.81 dBsm, 3.74 dB). Applies
  only to targets that carry it; no clusters and rays, no stochastic background.
- **Measurement levels C and D** (`droneisac/measurement_levels.py`): Level C1 per path (delay in 2^k Tc,
  Doppler as radial velocity in 1 km/h, angles in 0.1 deg, power in 0.5 dB) and Level D per object (TS 23.032
  ellipsoid point with altitude and horizontal-with-vertical velocity); report sizes per level. On the recorded
  three-site run Level C changes the RMSE by +2.6 % with coverage unchanged.
- **TS 23.137 procedures** (`droneisac/sensing_service.py`): request with time window, area with altitude
  (TS 23.032 shape), accuracy and missed-detection / false-alarm limits; gNB selection by coverage, capability
  and load with stated reasons; Sensing Measurement ID; modify with versions; release; fulfilment check;
  exposure through privacy rules and the NEF.
- **Security and privacy** (`droneisac/sensing_security.py`, TR 33.777, ETSI GR ISC 004): HMAC-signed bearer
  tokens with scope and area, AES-256-GCM sealed SenE-to-SenF reports with replay protection (optional
  `cryptography`, extra `security`), exclusion zones, result retention.
- **ETSI compliance matrix** (`docs/ETSI_COMPLIANCE.md`): GR ISC 003 and GR ISC 002 clause by clause.
- End-to-end chain **E12** (3GPP sensing service with security); audit checks **C48 to C53**;
  `tests/test_tier4.py` (15 tests).

### Changed
- HLD issue 2.5, LLD issue 2.6, ROADMAP, AUDIT (C48 to C53).
- Optional hooks, default unchanged: `Target.link_power_factor` (used only by Rel-19 targets),
  `ArrayCfg.spacing_v_wl` (None = as before), `regression.replay_three_site(report_transform=...)`.

## [0.11.2] - 2026-12-13

End-to-end audit of 11 complete chains on fresh scenes (`scripts/e2e_audit.py`, `results/e2e/`): 7 PASS, 3 WARN,
0 FAIL, 1 SKIP (measured dataset not reachable).

### Found
- Uplink chain with a rotor drone: spinning blades spread the echo over many Doppler bins at one path, and matching
  them across UEs makes ghost tracks (5.3 per frame with a quadcopter and a pedestrian, up to 177 m away). Not seen
  before because the class study scored classes only.

### Added
- `SrsDetectionConfig.same_path_floor_db` (both the NumPy and the batched GPU-ready path): drops a peak more than
  this many dB below a stronger peak at the same path. At 15 dB: ghost tracks 5.3 to 1.1 per frame, every target
  kept. **Off by default** (it changes frozen Scene B results slightly and could hide a weaker target sharing a
  path). `tests/test_same_path_floor.py`.
- `scripts/e2e_audit.py`: chains E1 to E11 (downlink radar chain; 3GPP architecture to NEF exposure; uplink SRS
  dApp; live E3 agent; O-RAN 7.2x fronthaul; Triton; camera fusion in the dApp; drone height and class; rotor
  micro-Doppler; drone NeuralMTI release path; measured dataset).

### Changed
- Nothing by default: audit and regression results as in 0.11.1.

## [0.11.1] - 2026-12-10

Function-level audit of all 514 functions (`docs/FUNCTION_AUDIT.md`): 506 run and checked, the 8 others need a GPU,
the SDK, the measured dataset or a live fronthaul stream.

### Fixed
- dApp uplink classifier: `class_confidence` could belong to a different class than `class`; it is now the reported
  class's share of the track's votes, as in `senf.SenFP` (`unknown` and 0.0 before the first vote).

### Added
- `tests/test_dapp_classifier.py` (the classifier labels tracks and never changes them) and
  `tests/test_function_audit.py` (hybrid rate mode, reference smoothing, link profile, Doppler axis, downlink
  classifier save and load, U-plane PRB size, pcap packet source, report saving, checkpoint download hash check,
  model card command).

### Changed
- README chapter "Test cases and audit": the four test levels, the 70 test cases by area, the 47 audit checks by
  group, the 11 regression golden checks and the function-level audit.
- Six unused local variables removed. Results unchanged: audit 46 PASS, 1 WARN (C40), 0 FAIL, as in 0.11.0;
  regression G1, G5, G7, G10, G11 identical.

## [0.11.0] - 2026-12-09

Tier 3, feature 9: drone NeuralMTI training and release tooling. Training and publishing are pending an NVIDIA GPU
and the user's Hugging Face token, so this release ships the tools, not the weights.

### Added
- `droneisac/neural_mti_drone.py`, `scripts/neural_mti_drone.py`: every library drone as SDK point targets per
  rigid part with its material-weighted RCS, in the SDK's world format (validated by the SDK's own `WorldConfig`
  loader in `tests/test_neural_mti_drone.py`); steps `plan`, `trace`, `train` (optional `--init-checkpoint` from
  NVIDIA's v0.1.0 weights), `card` and `publish` (needs `--confirm` and `HF_TOKEN`); SHA-256 checked loader for the
  proposed `RamyRedaM/neural-mti-drone` checkpoint, `huggingface_hub` imported only when used. Audit C45 (SKIP
  without the SDK).

### Changed
- Nothing in earlier results (regression G1 to G11 as in 0.10.0).
- Documents for all of Tier 3: README, HLD issue 2.4, LLD issue 2.5, LIMITATIONS, ROADMAP, AUDIT (checks C38 to C47
  and the Tier 3 regression record).

## [0.10.0] - 2026-12-09

Tier 3, features 10 and 11 together. The plan had them as separate releases; they ship as one because the class
features use the height from feature 11 and the micro-motion added for feature 11's synthetic data, so neither
could be verified alone.

### Added
- **Target classes** (`droneisac/classify_tracks.py`, `droneisac/micro_motion.py`): drone, pedestrian, car, robot,
  bird or `unknown` (calibrated probability under 0.5) from track kinematics, height and each UE map's Doppler
  column at the track's range; synthetic captures carry moving parts per class (limbs, car body and wheels, robot
  wheels, rotor blades, propeller, wings). `SrsDappCore(classifier=...)` adds `class` and `class_confidence` to
  track records only when a classifier is given. `scripts/target_class_study.py`, `results/target_classes/`:
  40 held-out synthetic captures with height solved: 89.6 % of drones recognised, 2.0 % false drone calls, ground macro-F1 0.845, calibration error 0.065; gates (90 %, 2 %, 0.85, 0.05) close but not all met. The 1 m height prior gives 87.9 %, 0.9 %, 0.82, 0.031. Audit C40, C41 (downlink classifier unchanged).
- **Drone height from the array** (`height_mode="elevation"`): 2-D Bartlett elevation per detection
  (`srs_sensing.bartlett_elevation`, also in the batched GPU path), 3-D candidates from every grating pair, height
  solved with elevation residuals; array layouts `n_rows`, `n_cols`, `dh_m`, `dv_m` for synthetic captures.
  `scripts/height_study.py`, `results/height/`: gate A5 (under 3 m) met by the dataset's 2x2 and a 2x4 at 0.145 m,
  not by a half-wavelength 2x4 at 50 m distance and 10 m height (3.23 m). Audit C42, C43.
- **Rotor micro-Doppler from per-symbol samples** (`droneisac/micro_doppler_raw.py`): samples in uplink slots,
  body removal, rotor flag relative to body and floor, two-blade rate matched filter; `E3Client` can subscribe to
  the fronthaul `iq_samples` stream (`FH_STREAMS`, `fh_slots`). `scripts/micro_doppler_study.py`: rotors flagged
  for every drone and no other target at 40 dB per sample; rotor-rate gate **not met** (about 22 % within 10 %).
  Audit C44.
- `scripts/audit_record.py`: Tier 3 regression record for `docs/AUDIT.md`.

### Fixed
- Audit and study scripts left temporary captures on disk (one filled the disk); every script now removes them.

### Changed
- Default behaviour unchanged: `height_mode="prior"` is the default and the default capture trace is byte
  identical (G7); regression G1 to G11 pass (record in `docs/AUDIT.md`).
- The documents for all of Tier 3 (README, HLD issue 2.4, LLD issue 2.5, LIMITATIONS, ROADMAP, AUDIT) are updated
  in the 0.11.0 commit.

## [0.9.0] - 2026-12-09

Tier 3, feature 8 (camera fusion), with the regression harness built first (work package R0).

### Added
- **Regression harness** (`scripts/regression_check.py`, `droneisac/regression.py`, `results/baseline/v0.8.0/`):
  golden checks G1 to G11 against the frozen v0.8.0 results, including a deterministic replay of the recorded
  three-site detections (G3), frozen-interface checks (G10, audit C46) and imports without the Tier 3 extras
  (G11, audit C47). `scripts/audit.py` gains `--only` and `--json`.
- **Camera fusion** (`droneisac/camera.py`, `droneisac/camera_fusion.py`): loaders for the dataset's
  `image_labels_pov*.json`, `video_sync_pov*.json` and `targets.json`; time lookup that never freezes on the
  first or last frame; ground homography fitted from labels (DLT and RANSAC) with a pixel-noise covariance;
  Hungarian association with a chi-square gate; modes `off` (default), `label`, `fused`. A synthetic pinhole
  camera writes the dataset's file layout. `Tracker.update_only` adds camera positions to existing tracks
  without births. `SrsDappCore(camera=...)` adds a `camera` field to track frames only when fusion is on.
- `scripts/camera_fusion_study.py`, `results/camera_fusion/`: synthetic Scene B, 2.5 s radio dropout of the
  pedestrian: radio only breaks the track (2 track ids, 92 % tracked), fused keeps one track (100 %); no
  identity swaps in any run. Audit C38, C39.

### Changed
- Nothing in the v0.8.0 results (G3, G7, G10, G11 identical; C39 shows `off` and `label` leave dApp tracks
  unchanged).

## [0.8.0] - 2026-12-09

Tier 2: making the system deployable on O-RAN.

### Added
- **O-RAN dApp** (`droneisac/dapp_core.py`, `dapp/droneisac-srs/`): the uplink chain as a drop-in `isac_srs` Triton
  model for NVIDIA's `isac-dapp-002`, with Dockerfile and config block.
- **E3AP client** (`droneisac/e3_client.py`) and **end-to-end test against NVIDIA's own E3 agent**
  (`scripts/e3_replay_test.py`): 2400 of 2400 slots at 400 slots/s, every IQ row bit exact, tracks identical to
  the offline replay (audit C35).
- **O-RAN 7.2x U-plane parser** (`droneisac/oran_fh.py`): packet generator, field-by-field reference parser, batched
  parser that runs on CuPy, BFP 9/12/14 bits and 16-bit, SRS extraction, pcap and raw-socket CPU receive path, DOCA
  GPUNetIO receive contract; bit exact at every width (audit C36); `scripts/fronthaul_parser_benchmark.py`.
- **Fuse-then-detect** option (`droneisac/fuse_detect.py`) with successive cancellation and a velocity-consistency
  ghost filter; `scripts/fuse_detect_study.py` compares it with detect-then-fuse as targets get weaker (audit C37).
- Tracker option `rate_update="per_link"` / `"hybrid"`: each link's path rate as a gated scalar measurement.
- `CHANGELOG.md`, `droneisac.__version__`, git tags for every release.

### Fixed
- **Wrong fused velocity from one link** (bug 12): a slow drone body inside the MTI notch on one link was replaced
  by its rotor line; with three links the error went into the vertical speed and the track locked onto it.
  `localize.velocity_from_rates` now rejects a fused velocity with |v_z| above 8 m/s (audit C34). Three-site run:
  printed PLA quad 85 % to 97.5 % tracked, RMSE 11.5 m to 0.44 m; false tracks 0.59 to 0 per frame.

### Changed
- Results regenerated: three-site wide and sweep runs, link-level demo.
- HLD issue 2.3, LLD issue 2.4; audit 33 to 37 checks; tests 25 to 40.

## [0.7.0] - 2026-12-09

### Added
- NeuralMTI as an optional stage (`droneisac/neural_mti.py`), native and range-tiled past its 129 m span;
  `scripts/neural_mti_study.py` (results wait for the trained weights).
- Uplink SRS map on NumPy or CuPy (`droneisac/srs_gpu.py`), identical to the reference (audit C33).
- Range-Doppler timing against the NVIDIA SDK on the same CSI and machine (`scripts/gpu_rd_benchmark.py`).

## [0.6.0] - 2026-12-09

### Added
- Multi-UE uplink SRS multistatic sensing (`droneisac/srs_multistatic.py`), synthetic Scene B captures in the
  dataset's layout, SDK observations exchange.
- Head-to-head with the NVIDIA ISAC SDK 1.1 (`scripts/scene_b_benchmark.py`) and a runner for the measured
  dataset (`scripts/dataset_benchmark.py`).
- Multi-UE E3 traces with per-slot ToA and `ue_map.csv`.

### Fixed
- SRS CFAR extents read in the SDK's (m/s, m) order (bug 9); Hann-weighted clutter band (bug 10); sub-bin direct-path
  delay (bug 11).

## [0.5.0] - 2026-12-06

### Added
- Joint multistatic association (`localize.fuse`): three drones 17 m apart, false tracks 1.4 to 0 per frame (C24).
- Stone Soup tracker benchmark (GNN, JPDA, GM-PHD) (`scripts/tracker_benchmark.py`, C30).

## [0.4.0] - 2026-12-06

### Added
- Doppler unfolding from the range walk inside each CPI (C13, C29).
- Full unambiguous range window: 2.5 km monostatic (C23).
- Roadmap phase P1b.

## [0.3.0] - 2026-12-03

### Added
- NVIDIA Aerial interoperability: E3 replay trace reader and writer, `network.json` / `targets.json` loaders.
- Uplink SRS bistatic sensing (mode M3) and SDK-aligned KPIs.
- HLD and LLD issue 2.0 with the interface catalogue.

## [0.2.1] - 2026-12-03

### Added
- Functional audit of every module and script (`scripts/audit.py`).

### Fixed
- Empty-scene crash, DoA quantisation, bistatic sync window, clutter leaks, cross-link consistency gate (bugs 1 to 5).

## [0.1.0] - 2026-12-03

### Added
- GPU-ready 5G NR ISAC drone detection simulator: monostatic and multistatic links, material-aware drone models,
  Stage 1 and Stage 2 processing, fusion, tracking and micro-Doppler classification; 3GPP TS 23.137 roles, O-RAN
  fronthaul tap, HLD, LLD and requirements followed in `9413c7b`.
