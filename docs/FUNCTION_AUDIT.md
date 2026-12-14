# Function-level audit (v0.11.1, 10 December 2026)

Every function and method in `droneisac/` and `scripts/` (514), checked for three things: was it executed by
something that checks its output, does static analysis find a fault in it, and do the system's results stay the same
after the fixes below. `scripts/video/` (the explainer-video renderer) is outside the scope.


## Re-run on v0.12.1 (14 December 2026)

The package (`droneisac/`, now 421 functions with the Tier 4 modules) was traced while the test suite (87 tests),
the 53 audit checks, the 12 end-to-end chains (with NVIDIA's E3 agent) and short runs of the TR 38.765 scorecard,
the sweep-beam architecture demo, the link demo and the camera study ran. Result: **410 of 421 functions run and
checked, 94 % of statements.** The 11 others: nine `E3Client` methods and the dApp worker thread run inside the E3
replay subprocess of chain E4 and golden check G7 (both bit exact), and `range_azimuth_map` runs only when maps are
kept for plots. The full regression (G1 to G11) passed 11 of 11. `pyflakes` found 15 unused imports (5 of them
optional-package availability checks) and no other finding. No code was changed.

## How it was done

1. **Inventory.** Every `def` in the 54 files, found from the source tree (not from documentation).
2. **Execution with coverage**, counted from each function's body (a function counts as run only if a statement in
   its body ran, not its `def` line):
   - the test suite (70 tests);
   - the 47 audit checks (`scripts/audit.py`);
   - the full regression harness, G1 to G11, including G7 through NVIDIA's unmodified E3 agent;
   - every other script, run once with short settings (studies, benchmarks, band and range tables, fronthaul study,
     drone NeuralMTI plan and card, and the expected refusals: no dataset, no GPU, publish without `--confirm`).
3. **Static analysis** (`pyflakes`) over the package, scripts and tests.
4. **Targeted checks** for every library function that nothing had reached, plus a comparison of the dApp's online
   classifier against the offline study path.
5. **Re-verification** after the fixes: full test suite, all 47 audit checks, regression G1, G5, G7, G10 and G11.

## Result

| | Functions | Run and checked | Statements run inside functions |
|---|---|---|---|
| Library (`droneisac/`) | 351 | 350 | 95 % |
| Scripts | 163 | 156 | 88 % |
| **All** | **514** | **506** | **93 %** |

The 8 functions not run all need something this environment does not have:

| Function | Needs |
|---|---|
| `E3Client.fh_slots` | a live E3 agent publishing the fronthaul `iq_samples` stream (its shared-memory layout is tested) |
| `dataset_benchmark.download`, `.process`, `.score` | the Hugging Face `aerial-isac-srs-iq` dataset (the no-dataset error path is run) |
| `gpu_check.run_link` | CuPy and an NVIDIA GPU |
| `neural_mti_drone._need`, `cmd_trace`, `cmd_train` | an NVIDIA GPU, Sionna RT and the ISAC SDK |

CuPy branches inside run functions are also not executed here (static review only, as in `AUDIT.md` section 5).

## Findings

| # | Where | Finding | Severity | Action |
|---|---|---|---|---|
| F1 | `dapp_core.SrsDappCore._classify` (v0.10.0) | Never executed by any test, audit check or study. Running it showed that `class` (the track's accumulated vote) and `class_confidence` (the latest segment's probability, possibly for another class) could disagree: a track reported as `car` with the confidence of a `robot` prediction | **Bug** | Fixed: `class_confidence` is now the reported class's share of the track's votes, the same rule as `senf.SenFP`; `unknown` with 0.0 until a segment has voted. New test `test_dapp_classifier.py` also proves the classifier never moves, renames or drops a track |
| F2 | `tracker.Tracker` `rate_update="hybrid"` | Never executed (v0.8.0 option). Checked on the recorded three-site run: the consistent-rates branch is taken 171 times, coverage stays 97.5 % for every target, false tracks unchanged | Untested, no fault | Test added |
| F3 | `srs_sensing._smooth_reference`, `fuse_detect.link_profile`, `config.NRConfig.doppler_axis`, `classify.DroneClassifier` predict/save/load, `oran_fh.UPlaneCfg.prb_bytes`, `oran_fh.CpuPacketSource`, `regression.save_reports`, `camera_fusion.camera_class_of`, `neural_mti_drone.fetch_checkpoint`, `scripts/neural_mti_drone.py card` | Not reached by earlier tests | Untested, no fault | Tests added (`test_function_audit.py`); each behaves as documented (a pure carrier offset passes `_smooth_reference` unchanged and a fast target leak is cut by more than 10 times; a wrong checkpoint hash is refused) |
| F4 | `srs_sensing.py`, `pipeline.py`, `rcs_and_range.py`, `srs_trace_pipeline.py` | Six local variables computed and never used | Dead code | Removed; results unchanged (G5 identical, audit identical) |
| F5 | `pipeline.py` target class | The per-target class pools the votes of every track that ever covered the target, not only its main track | Observation | Kept: it is the documented scoring of the v0.8.0 results; changing it would change frozen results |
| F6 | 15 unused imports | Three are deliberate availability probes (`stonesoup`, `torch`, `aerial_isac`); the rest are harmless leftovers | Cosmetic | Left unchanged |

No function raised an unexpected error. No audit check changed status (46 PASS, 1 WARN: C40, the class gates on
synthetic data, as in v0.11.0). Every golden result rerun is identical.

## Coverage per file

| File | Functions | Run | Statements run |
|---|---|---|---|
| `droneisac/backend.py` | 10 | 10 | 59 % |
| `droneisac/camera.py` | 16 | 16 | 91 % |
| `droneisac/camera_fusion.py` | 7 | 7 | 94 % |
| `droneisac/channel.py` | 10 | 10 | 100 % |
| `droneisac/classify.py` | 10 | 10 | 100 % |
| `droneisac/classify_tracks.py` | 11 | 11 | 93 % |
| `droneisac/config.py` | 26 | 26 | 100 % |
| `droneisac/dapp_core.py` | 16 | 16 | 89 % |
| `droneisac/e3_client.py` | 14 | 13 | 77 % |
| `droneisac/e3trace.py` | 32 | 32 | 92 % |
| `droneisac/fronthaul.py` | 3 | 3 | 100 % |
| `droneisac/fuse_detect.py` | 8 | 8 | 97 % |
| `droneisac/localize.py` | 13 | 13 | 95 % |
| `droneisac/metrics.py` | 3 | 3 | 98 % |
| `droneisac/micro_doppler_raw.py` | 4 | 4 | 100 % |
| `droneisac/micro_motion.py` | 3 | 3 | 100 % |
| `droneisac/neural_mti.py` | 5 | 5 | 96 % |
| `droneisac/neural_mti_drone.py` | 8 | 8 | 100 % |
| `droneisac/oran_fh.py` | 22 | 22 | 95 % |
| `droneisac/pipeline.py` | 2 | 2 | 96 % |
| `droneisac/processing.py` | 15 | 15 | 98 % |
| `droneisac/regression.py` | 7 | 7 | 98 % |
| `droneisac/scenario.py` | 4 | 4 | 100 % |
| `droneisac/senf.py` | 19 | 19 | 97 % |
| `droneisac/srs_gpu.py` | 8 | 8 | 96 % |
| `droneisac/srs_multistatic.py` | 27 | 27 | 97 % |
| `droneisac/srs_sensing.py` | 16 | 16 | 99 % |
| `droneisac/stonesoup_trackers.py` | 7 | 7 | 97 % |
| `droneisac/targets.py` | 14 | 14 | 99 % |
| `droneisac/tracker.py` | 11 | 11 | 99 % |
| `scripts/audit.py` | 59 | 59 | 96 % |
| `scripts/audit_record.py` | 1 | 1 | 90 % |
| `scripts/band_study.py` | 1 | 1 | 100 % |
| `scripts/benchmark.py` | 1 | 1 | 100 % |
| `scripts/camera_fusion_study.py` | 4 | 4 | 100 % |
| `scripts/dataset_benchmark.py` | 5 | 2 | 22 % |
| `scripts/e3_replay_test.py` | 3 | 3 | 91 % |
| `scripts/fronthaul_parser_benchmark.py` | 5 | 5 | 93 % |
| `scripts/fronthaul_study.py` | 1 | 1 | 100 % |
| `scripts/fuse_detect_study.py` | 5 | 5 | 100 % |
| `scripts/gpu_check.py` | 3 | 2 | 16 % |
| `scripts/gpu_rd_benchmark.py` | 8 | 8 | 86 % |
| `scripts/height_study.py` | 2 | 2 | 97 % |
| `scripts/micro_doppler_study.py` | 1 | 1 | 100 % |
| `scripts/neural_mti_drone.py` | 7 | 4 | 61 % |
| `scripts/neural_mti_study.py` | 6 | 6 | 97 % |
| `scripts/rcs_and_range.py` | 5 | 5 | 100 % |
| `scripts/regression_check.py` | 15 | 15 | 84 % |
| `scripts/run_demo.py` | 5 | 5 | 98 % |
| `scripts/run_senf_demo.py` | 2 | 2 | 100 % |
| `scripts/scene_b_benchmark.py` | 9 | 9 | 97 % |
| `scripts/srs_trace_pipeline.py` | 5 | 5 | 69 % |
| `scripts/target_class_study.py` | 5 | 5 | 93 % |
| `scripts/tracker_benchmark.py` | 5 | 5 | 100 % |
