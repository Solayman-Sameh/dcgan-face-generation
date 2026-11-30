"""Guarded 2-GPU Kaggle stages for 64x64 DCGAN training. Opening the notebook does not launch any stage."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from .checkpointing import now
from .data import audit, read_manifest, select_subset, subset_hash
from .files import atomic_json, read_json, run_lock
from .provenance import ROOT, environment

CONFIG = ROOT / "configs" / "dcgan64.json"
CONTRACT = ROOT / "configs" / "experiment.json"
EXPERIMENT = "dcgan64-celeba"


def preflight():
    runtime = environment(torch.cuda.device_count(), "cuda")
    if len(runtime["gpu_names"]) != 2 or not all("T4" in name for name in runtime["gpu_names"]):
        raise RuntimeError(f"Select GPU T4 x2. Visible devices: {runtime['gpu_names']}")
    if not torch.distributed.is_nccl_available():
        raise RuntimeError("PyTorch must support NCCL")
    for rank in range(2):
        probe = torch.ones(256, device=f"cuda:{rank}").mul_(2).sum().item()
        if probe != 512:
            raise RuntimeError(f"CUDA probe failed on rank {rank}")
    print(json.dumps(runtime, indent=2))
    return runtime


def training_command(args, smoke, repair=False):
    info = args.work / "preflight"
    dataset = read_json(info / "dataset_audit.json")
    run = args.work / ("distributed_smoke" if smoke else EXPERIMENT)
    checkpoint = run / "checkpoint_last.pt"
    contract = read_json(CONTRACT)
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
        "--module", "scripts.train", "--expect-gpus", "2", "--config", str(CONFIG),
        "--manifest", str(info / "dataset_manifest.json"), "--dataset-root", dataset["dataset_root"],
        "--out", str(run), "--stage", "smoke" if smoke else "baseline",
        "--epochs", str(1 if smoke else contract["target_epochs"]),
        "--limit", str(256 if smoke else contract["training_images"]),
    ]
    if smoke:
        command += ["--max-batches", "2"]
    else:
        command += ["--contract", str(CONTRACT)]
    if checkpoint.exists():
        command += ["--resume", str(checkpoint)]
    elif repair or run.exists():
        raise FileNotFoundError(f"No committed checkpoint at {checkpoint}; preserve the directory and choose a fresh work root")
    if repair:
        command += ["--repair"]
    if args.seconds is not None and not smoke and not repair:
        command += ["--seconds", str(args.seconds), "--margin", str(args.margin)]
    return run, command


def launch(args, smoke, repair=False):
    preflight()
    run, command = training_command(args, smoke, repair)
    try:
        subprocess.run(command, cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS="1"), check=True)
    except subprocess.CalledProcessError:
        path = run / "run_manifest.json"
        try:
            with run_lock(run):
                if path.is_file():
                    tracking = read_json(path)
                    if tracking["status"] not in ("complete", "evaluated"):
                        tracking.update(status="failed", end_time=now())
                        atomic_json(path, tracking)
        except (OSError, ValueError, KeyError) as exc:
            print(f"Could not update failure status: {exc}", file=sys.stderr)
        raise
    print(json.dumps(read_json(run / "run_manifest.json"), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "audit", "smoke", "smoke-repair", "train", "repair"))
    parser.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--work", type=Path, default=Path("/kaggle/working/dcgan64"))
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--margin", type=float, default=1.25)
    args = parser.parse_args()
    args.work = args.work.resolve()
    if args.stage == "preflight":
        preflight()
    elif args.stage == "audit":
        contract = read_json(CONTRACT)
        output = args.work / "preflight"
        summary = audit(args.input, output, contract["dataset_reference"])
        if summary["manifest_sha256"] != contract["dataset_manifest_sha256"]:
            raise ValueError("CelebA path/count manifest differs from expected dataset contract")
        config = read_json(CONFIG)
        selected = select_subset(read_manifest(output / "dataset_manifest.json"),
                                 "train", contract["training_images"], config["seed"])
        digest = subset_hash(selected)
        if digest != contract["training_subset_sha256"]:
            raise ValueError("Selected CelebA training subset differs from expected contract")
        summary.update(training_images=len(selected), training_subset_sha256=digest)
        atomic_json(output / "dataset_audit.json", summary)
        print(json.dumps(summary, indent=2))
    else:
        launch(args, smoke=args.stage.startswith("smoke"), repair=args.stage.endswith("repair"))


if __name__ == "__main__":
    main()
