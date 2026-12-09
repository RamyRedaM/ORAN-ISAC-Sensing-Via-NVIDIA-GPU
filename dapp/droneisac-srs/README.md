# droneisac-srs: this system's sensing as an O-RAN dApp

A drop-in replacement for the `isac_srs` Triton model of NVIDIA's `isac-dapp-002`. The dApp framework,
the E3 subscription and the Triton contract stay as NVIDIA ships them; only the model changes. Inside,
`droneisac.dapp_core.SrsDappCore` despreads every UE's SRS, cuts CPIs on a cell-wide slot clock, makes
the range-Doppler map and detections per UE (`srs_gpu.detect_batch`, CuPy when a GPU is present), fuses
the UE links and tracks.

## What is in this folder

| File | Purpose |
|---|---|
| `droneisac_srs_model.py` | `TritonPythonModel` with the same inputs and outputs as NVIDIA's `isac_srs_model.py` |
| `Dockerfile` | Builds on NVIDIA's `isac-dapp-002` image and swaps the model in |
| `config/isac_srs_block.json` | The `application.isac_srs` block for `app_config.json` |

Triton contract (unchanged): inputs `channel_data` (INT16 view of the fp16 SRS IQ row), `n_rx_srs`,
`timestamp_tai_ns`, `ue_params [-1, 12]`, `ue_toa_us`; outputs `status[4]`, `meta` (JSON), `rd_map`,
`track_frames` (JSON `{"track_frames": [...]}`), `more_meta`, `more_rd_map`, `more_sizes`.

## Tested here: NVIDIA's E3 agent replaying a trace into this dApp

The E3 side was tested with NVIDIA's own agent, not a mock. `cuPHY-CP/e3agent-standalone` compiles the
unmodified `data_lake/e3_agent.cpp` and replays a recorded trace into the same shared memory and E3AP
ports a live cuBB L1 serves. It builds natively without CUDA or Docker:

```bash
# dependencies (from source, any prefix): libzmq, cppzmq, fmt, nlohmann_json, yaml-cpp
cmake -B build -S cuPHY-CP/e3agent-standalone -DCMAKE_PREFIX_PATH=$PREFIX \
      -DCMAKE_CXX_FLAGS="-include fmt/ranges.h"      # needed with fmt 11 or later (fmt::join moved)
cmake --build build -j
```

Then, from this repository:

```bash
python -c "from droneisac.srs_multistatic import SyntheticCapture; SyntheticCapture().write('cap')"
python scripts/e3_replay_test.py --agent build/e3agent_standalone --capture cap --out results/e3_replay
```

`scripts/e3_replay_test.py` starts the agent in replay mode (`wait_for_subscriber`), sets up and
subscribes over E3AP with `droneisac.e3_client.E3Client` (REQ 5555, SUB 5556, PUB 5557, NVIDIA KPM ran
function 2), copies each SRS IQ row out of `/e3_ran_buffers` as its indication arrives, and checks:

| Gate | Result (`results/e3_replay/e3_replay_test.json`) |
|---|---|
| No dropped slots at the trace's pace | 2400 of 2400 slots at 400 slots/s, no gaps in TAI time |
| Bit exact | every IQ row and every UE parameter equal to the trace |
| Same tracks as offline | 72 maps and 18 track frames identical to `replay_trace` (tracked 1.00, 0 false, RMSE 0.60 m) |

Shared-memory row copy (210 kB) takes 0.8 ms median and 1.8 ms at the 99th percentile on this machine,
inside the 2.5 ms slot. Inference runs after the pass in this test: on the 2-core CPU used here a 4-UE CPI
takes about 1.1 s against a 0.32 s budget, so real-time operation needs the GPU. The live test on a cuBB
L1 and the GPU timing are pending.

## Deploying in NVIDIA's container

1. Build NVIDIA's image (`aerial-isac-sdk/dapps/isac-dapp-002`, `./restart_script.sh -b`).
2. From the root of this repository:
   `docker build -f dapp/droneisac-srs/Dockerfile -t isac-dapp-002-droneisac:latest .`
3. Replace `application.isac_srs` in the dApp's `app_config.json` with `config/isac_srs_block.json`, and
   put the site's `network.json` and `ue_map.csv` next to it.
4. Deploy with NVIDIA's script (`deploy_isac_srs_model.py --model-template` pointing at
   `isac_srs_model.py`, which the Dockerfile has replaced).
5. Against the standalone agent: `restart_e3agent_standalone.sh -t <trace> --wait-subscriber`, and set the
   dApp's `ipc_mode` to `container:e3agent-standalone`.

## Portability to other E3 agents

`SrsDappCore.ingest()` needs only: the cell's SRS IQ for one slot (`[n_rx, n_srs_sym, 3276]` fp16
complex), a TAI timestamp, the per-UE SRS parameters (12 columns) and the gNB's time of arrival per UE.

* **OpenAirInterface (OAI), OCUDU or any other DU with an E3 agent:** a thin adapter maps that agent's
  SRS indication to the inputs above. Two things to check per stack: whether it delivers the raw cell
  grid or per-UE channel estimates (with estimates, the despreading step is skipped), and its E3AP
  framing; `droneisac/e3_client.py` follows NVIDIA's agent (JSON over ZMQ REQ/REP and PUB/SUB, telemetry
  identifiers from `e3::StreamType`), which other agents need not share.
* **Without an E3 agent**: `droneisac/oran_fh.py` decodes O-RAN 7.2x U-plane packets and extracts the SRS
  symbols, so the same core can run from a fronthaul tap (`oran_fh.replay_trace_via_fronthaul`).

None of the adapters for OAI or OCUDU is written yet.
