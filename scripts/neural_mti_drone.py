"""Drone-specific NeuralMTI (Tier 3 feature 9): plan, trace, train, card, publish.

    python scripts/neural_mti_drone.py plan  --out DS/plan [--runs 24 --base-world WORLD.json]
    python scripts/neural_mti_drone.py trace --plan DS/plan --dataset DS          # NVIDIA GPU, Sionna RT, SDK
    python scripts/neural_mti_drone.py train --dataset DS --out DS/train           # NVIDIA GPU, SDK
    python scripts/neural_mti_drone.py card  --checkpoint CKPT --metrics EVAL.json --out DS/card
    python scripts/neural_mti_drone.py publish --checkpoint CKPT --card DS/card/README.md --confirm

``plan`` runs anywhere and checks every world with the SDK's own ``WorldConfig`` loader when the SDK is
installed. ``trace`` and ``train`` hand over to the SDK's NeuralMTI tools and stop with a clear message when a
GPU, Sionna RT or the SDK is missing. ``publish`` uploads to Hugging Face only with ``--confirm`` and a token in
``HF_TOKEN``: the user approves every upload.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from droneisac.neural_mti_drone import DEFAULT_REPO, build_runs, model_card, sha256_of  # noqa: E402


def _need(module: str, why: str):
    try:
        __import__(module)
    except Exception:
        sys.exit(f"{why}: Python package '{module}' is not available here")


def cmd_plan(a):
    base = json.loads(Path(a.base_world).read_text()) if a.base_world else None
    idx = build_runs(a.out, n_runs=a.runs, duration_s=a.duration, seed=a.seed, base_world=base)
    checked = "SDK not installed: worlds not validated"
    try:
        from aerial_isac.pipeline.scenario_config import WorldConfig
        for r in idx:
            WorldConfig.from_json_file(Path(a.out) / r["tag"] / "world.json")
        checked = f"all {len(idx)} worlds load with the SDK's WorldConfig"
    except ImportError:
        pass
    print(f"{len(idx)} runs in {a.out}; {checked}")


def cmd_trace(a):
    _need("sionna", "tracing needs Sionna RT")
    _need("aerial_isac", "tracing needs the NVIDIA Aerial ISAC SDK")
    import torch
    if not torch.cuda.is_available():
        sys.exit("tracing needs an NVIDIA GPU (torch.cuda.is_available() is False)")
    cmd = [sys.executable, "-m", "aerial_isac.pipeline.neural_mti.export_training_data", "--dataset", a.dataset]
    print("running:", " ".join(cmd))
    sys.exit(subprocess.call(cmd))


def cmd_train(a):
    _need("aerial_isac", "training needs the NVIDIA Aerial ISAC SDK")
    import torch
    if not torch.cuda.is_available():
        sys.exit("training needs an NVIDIA GPU (torch.cuda.is_available() is False)")
    cmd = [sys.executable, "-m", "aerial_isac.pipeline.neural_mti.train", "--dataset", a.dataset, "--out", a.out]
    if a.init_checkpoint:
        cmd += ["--init-checkpoint", a.init_checkpoint]          # fine-tune from NVIDIA's v0.1.0 weights
    print("running:", " ".join(cmd))
    sys.exit(subprocess.call(cmd))


def cmd_card(a):
    import droneisac
    metrics = json.loads(Path(a.metrics).read_text()) if a.metrics else {}
    sha = sha256_of(a.checkpoint)
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "README.md").write_text(model_card(metrics, sha256=sha, version=f"droneisac v{droneisac.__version__}"))
    (o / "checkpoint.sha256").write_text(sha + "\n")
    print(f"model card and SHA-256 written to {o}")


def cmd_publish(a):
    if not a.confirm:
        sys.exit("publishing needs --confirm (the user approves each upload)")
    if not os.environ.get("HF_TOKEN"):
        sys.exit("publishing needs a Hugging Face write token in HF_TOKEN")
    _need("huggingface_hub", "publishing needs huggingface_hub")
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(a.repo, repo_type="model", exist_ok=True)
    api.upload_file(path_or_fileobj=a.checkpoint, path_in_repo="neural_mti_drone.pt", repo_id=a.repo)
    api.upload_file(path_or_fileobj=a.card, path_in_repo="README.md", repo_id=a.repo)
    print(f"published to https://huggingface.co/{a.repo} (SHA-256 {sha256_of(a.checkpoint)})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--out", required=True)
    p.add_argument("--runs", type=int, default=24)
    p.add_argument("--duration", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--base-world", default=None, help="an SDK world.json whose scene and obstacles are kept")
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("trace")
    p.add_argument("--plan", required=True)
    p.add_argument("--dataset", required=True)
    p.set_defaults(fn=cmd_trace)
    p = sub.add_parser("train")
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init-checkpoint", default=None, help="start from these weights (e.g. NeuralMTI v0.1.0)")
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("card")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--metrics", default=None)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_card)
    p = sub.add_parser("publish")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--card", required=True)
    p.add_argument("--repo", default=DEFAULT_REPO)
    p.add_argument("--confirm", action="store_true")
    p.set_defaults(fn=cmd_publish)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
