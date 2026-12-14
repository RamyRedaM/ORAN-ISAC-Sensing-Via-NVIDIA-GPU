# Running the simulator on an NVIDIA GPU

The code selects its array backend at start-up: CuPy on an NVIDIA GPU when one is usable, NumPy on the CPU
otherwise (`droneisac/backend.py`). Nothing in the code has to change; the machine needs a driver, CUDA and
CuPy. Versions below were checked in December 2026.

## 1. Requirements

| Item | Requirement | Notes |
|---|---|---|
| GPU | NVIDIA, Turing (compute capability 7.5) or newer for CUDA 13 | Maxwell, Pascal and Volta lost offline-compilation and library support in CUDA 13.0; use CUDA 12 for those |
| GPU memory | 8 GB or more | about 300 to 400 MB per link per CPI (estimate); the 3-link demo fits easily |
| NVIDIA driver | 580 or newer for CUDA 13.x; 525 or newer for CUDA 12.x | from the CUDA minor-version compatibility table |
| CUDA Toolkit | 12.0 to 12.9 or 13.0 to 13.2 | optional: `cupy-cuda13x[ctk]` installs the needed CUDA libraries from PyPI |
| CuPy | 14.x: `cupy-cuda13x` (CUDA 13) or `cupy-cuda12x` (CUDA 12) | install exactly one CuPy package |
| Python | 3.10 to 3.14 | |
| NumPy | 2.0 to 2.4 | CuPy 14 is tested on NumPy 2.0 to 2.4 (pinned in `requirements.txt`) |
| SciPy, scikit-learn, matplotlib | as in `requirements.txt` | CPU side (clustering, classifier, plots) |
| OS | Linux x86_64 or aarch64; Ubuntu 22.04 / 24.04 recommended | CuPy also ships Windows x86_64 wheels; Ubuntu 20.04 is dropped by recent CUDA 13 releases |

## 2. Platform notes

| Platform | GPU / architecture | What to install | Remarks |
|---|---|---|---|
| NVIDIA DGX Spark | GB10 Blackwell, compute capability 12.1 (sm_121), aarch64, CUDA 13 | `cupy-cuda13x` | Packages built for CUDA 12 fail to import on DGX Spark (libcudart.so.12 missing); keep DGX OS and the driver updated (owners reported batch-load crashes on older 580.95 / 580.126 drivers, fixed in 580.173) |
| NVIDIA GH200 | Hopper (sm_90), aarch64 (SBSA) | `cupy-cuda13x` (or `cupy-cuda12x`) | the reference platform for multi-carrier and massive MIMO sensing |
| x86 workstation | RTX 20, 30, 40 or 50 series, or data-centre GPUs | `cupy-cuda13x` with driver 580+ | RTX 20 (Turing) is the oldest generation supported by CUDA 13 |
| Older GPUs (GTX 10 series, V100) | Pascal, Volta | `cupy-cuda12x` with driver 525+ | CUDA 12 only |

## 3. Install and verify

```bash
# 0. driver present? (must list the GPU and a driver of 580+ for CUDA 13)
nvidia-smi

# 1. Python environment
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip setuptools
pip install -r requirements.txt

# 2. CuPy with the CUDA libraries from PyPI (only the driver is needed system-wide)
pip install "cupy-cuda13x[ctk]"          # CUDA 13 machines (DGX Spark, GH200, RTX 20-50)
# pip install "cupy-cuda12x[ctk]"        # CUDA 12 machines

# 3. CuPy sees the GPU
python -c "import cupy; cupy.show_config()"

# 4. The simulator uses the GPU, and GPU results match the CPU
python scripts/gpu_check.py              # exit code 0 = verified
python scripts/benchmark.py              # per-stage timing per link
pytest -q
```

`scripts/gpu_check.py` prints the driver, CUDA runtime, CuPy and GPU details, then processes the same CPI of
every link on the CPU and on the GPU. It passes when the detections match and the range-Doppler maps agree
within 0.5 dB, and it reports the speed-up against the 64 ms real-time budget.

## 4. Switching backends

| Want | Do |
|---|---|
| Force the CPU | `DRONEISAC_GPU=0 python scripts/run_senf_demo.py ...` |
| Use the GPU | default when CuPy and a CUDA device are found |
| Choose a GPU | `CUDA_VISIBLE_DEVICES=1 python ...` |
| Check which backend runs | `python -c "from droneisac import backend as B; print(B.device_name())"` |

## 5. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `device_name()` prints `CPU (NumPy)` | CuPy not installed, or no CUDA device visible | run step 3; check `nvidia-smi` and `CUDA_VISIBLE_DEVICES` |
| `cudaErrorInsufficientDriver` | driver older than the CUDA version of the CuPy wheel | update the driver (580+ for CUDA 13) or use `cupy-cuda12x` |
| `libcudart.so.12: cannot open shared object` on DGX Spark | a CUDA 12 build on a CUDA 13 system | uninstall it and install `cupy-cuda13x` |
| Two CuPy packages installed | e.g. `cupy-cuda12x` and `cupy-cuda13x` together | `pip freeze \| grep cupy`, keep one |
| Very slow first CPI | cuFFT plan creation and kernel compilation | normal; the benchmark and the check skip a warm-up run |
| `gpu_check.py` reports a mismatch | a CuPy / NumPy behaviour difference in untested code | open an issue with the full output |

## 6. Expected performance (to be measured)

CPU reference: about 0.7 to 0.8 s per link per CPI (0.74 to 0.82 s measured on a 2-core cloud CPU, Dec. 2026). Real time needs under 64 ms per link per CPI; the design target
is under 20 ms per link on a DGX Spark or GH200. No GPU measurement exists yet: please share
`gpu_check.py` and `benchmark.py` output from your platform.

## References

* CuPy installation guide: <https://docs.cupy.dev/en/stable/install.html>
* CUDA minor version compatibility: <https://docs.nvidia.com/deploy/cuda-compatibility/620/minor-version-compatibility.html>
* CUDA architecture support guide: <https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers>
* DGX Spark compute capability: <https://forums.developer.nvidia.com/t/dgx-spark-gb10-cuda-compute-capability/342864>
