"""Versioned training state and recovery of derived epoch artifacts."""
import csv
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import torch

from .files import atomic_json, atomic_path, atomic_text, read_json, sha256
from scripts.generate import image_grid, images_from_tensor

VERSION = 2
METRIC_FIELDS = ["epoch", "step", "loss_d", "loss_g", "d_real", "d_fake"]


def now():
    return datetime.now(timezone.utc).isoformat()


def save_state(path, state):
    with atomic_path(path) as temporary:
        with temporary.open("wb") as handle:
            torch.save(state, handle)


def atomic_copy(source, path):
    with atomic_path(path) as temporary:
        shutil.copyfile(source, temporary)


def load_state(path):
    try:
        with ZipFile(path) as archive:
            corrupt = archive.testzip()
            if corrupt:
                raise ValueError(f"CRC mismatch in {corrupt}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise ValueError("Expected a mapping")
        return state
    except Exception as exc:
        raise ValueError(f"Unreadable or corrupted training checkpoint {path}: {exc}") from exc


def capture_rng(device):
    return {
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def validate_state(state, signature, *, allow_legacy=False):
    """Check saved state against independently computed run identity."""
    legacy = state.get("format_version") == 1 and allow_legacy
    if not legacy and state.get("format_version") != VERSION:
        raise ValueError("Unknown checkpoint version or unverified legacy checkpoint")
    saved = state.get("signature", {})
    if saved.get("world_size") != signature["world_size"]:
        raise ValueError("Checkpoint world size differs")
    historical_keys = ("config", "stage", "world_size", "steps_per_epoch",
                       "dataset_manifest_sha256", "subset_sha256")
    target = {key: signature[key] for key in historical_keys} if legacy else signature
    if saved != target:
        raise ValueError("Incompatible checkpoint configuration, dataset, runtime, or source provenance")
    epoch, step = state.get("epoch_completed"), state.get("global_step")
    epoch_size = saved["steps_per_epoch"]
    if type(epoch) is not int or epoch < 1 or type(step) is not int or step != epoch * epoch_size:
        raise ValueError("Inconsistent epoch and step counts")
    metrics = state.get("metrics", [])
    if len(metrics) != step:
        raise ValueError("Checkpoint metrics count differs from global step")
    for index, row in enumerate(metrics, 1):
        if (set(row) != set(METRIC_FIELDS) or row["step"] != index
                or row["epoch"] != 1 + (index - 1) // epoch_size
                or not all(math.isfinite(row[key]) for key in METRIC_FIELDS[2:])):
            raise ValueError(f"Invalid metrics row at step {index}")
    rng = state.get("rng_by_rank", [])
    if len(rng) != saved["world_size"]:
        raise ValueError("Expected one RNG stream per rank")
    if any(not valid_rng(row.get("cpu")) or
           ((not valid_rng(row.get("cuda"))) if signature["backend"] == "cuda" else row.get("cuda") is not None)
           for row in rng):
        raise ValueError("Invalid rank RNG state")
    if not legacy and any(not valid_rng(row.get("loader")) for row in rng):
        raise ValueError("Invalid DataLoader RNG state")
    config = saved["config"]
    scaler = state.get("scaler_state_dict")
    if not isinstance(scaler, dict) or bool(scaler) != (config["mixed_precision"] and signature["backend"] == "cuda"):
        raise ValueError("Checkpoint AMP scaler state differs")
    if scaler and (not math.isfinite(scaler.get("scale", math.nan)) or scaler["scale"] <= 0):
        raise ValueError("Invalid AMP scale")
    if not isinstance(state.get("run_id"), str) or not isinstance(state.get("started"), str):
        raise ValueError("Missing checkpoint run metadata")
    names = ("generator_state_dict", "discriminator_state_dict")
    for name in names:
        tensors = state.get(name)
        if not isinstance(tensors, dict) or not tensors or not all(
            isinstance(value, torch.Tensor) and torch.isfinite(value).all() for value in tensors.values()
        ):
            raise ValueError(f"Invalid model state: {name}")
    for model in ("g", "d"):
        validate_adam(state.get(f"optimizer_{model}_state_dict", {}), config, model, step)
    fixed_shapes = {"fixed_noise": (config["fixed_count"], config["latent_dim"], 1, 1),
                    "fixed_reference": (config["fixed_count"], 3, 64, 64)}
    for key, shape in fixed_shapes.items():
        tensor = state.get(key)
        if not isinstance(tensor, torch.Tensor) or tensor.shape != shape or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid {key}")
    if not legacy:
        experiment = state.get("experiment", {})
        if not isinstance(experiment.get("target_epochs"), int) or epoch > experiment["target_epochs"]:
            raise ValueError("Checkpoint exceeds its recorded target")
        first = state.get("first_epoch")
        if type(first) is not int or not 1 <= first <= epoch:
            raise ValueError("Invalid archive epoch range")
        if (state.get("parent") is None and first != 1 or
                state.get("parent") is not None and first != state["parent"]["epoch"] + 1):
            raise ValueError("Checkpoint lineage disagrees with the archive range")
        if not isinstance(state.get("environment"), dict):
            raise ValueError("Checkpoint lacks recorded execution environment")
    return state


def valid_rng(value):
    return isinstance(value, torch.Tensor) and value.dtype == torch.uint8 and value.ndim == 1 and value.numel() > 0


def validate_adam(optimizer, config, model, step):
    groups = optimizer.get("param_groups", [])
    if len(groups) != 1 or not optimizer.get("state"):
        raise ValueError(f"Missing Adam state for {model}")
    group = groups[0]
    if group["lr"] != config[f"lr_{model}"] or tuple(group["betas"]) != tuple(config["betas"]):
        raise ValueError(f"Incompatible Adam settings for {model}")
    if set(group["params"]) != set(optimizer["state"]):
        raise ValueError(f"Incomplete Adam states for {model}")
    for item in optimizer["state"].values():
        if not {"step", "exp_avg", "exp_avg_sq"} <= item.keys():
            raise ValueError(f"Incomplete Adam buffers for {model}")
        counter = float(item["step"])
        # The historical AMP path rejects non-finite gradients before stepping Adam.
        if counter != step or any(not torch.isfinite(item[key]).all() for key in ("exp_avg", "exp_avg_sq")):
            raise ValueError(f"Invalid Adam step or moments for {model}")


def load_source(path, signature, out, *, fork, legacy_sha256=None):
    state = load_state(path)
    if state.get("format_version") == 1:
        if not fork or not legacy_sha256 or sha256(path) != legacy_sha256:
            raise ValueError("Legacy checkpoints require a new fork directory and the expected SHA-256")
    if fork == (state.get("run_id") == out.name):
        raise ValueError("A fork needs a distinct run ID; a resume needs the original run ID")
    validate_state(state, signature, allow_legacy=bool(legacy_sha256))
    return state


def save_metrics(path, metrics):
    with atomic_path(path) as temporary:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
            writer.writeheader()
            writer.writerows(metrics)


def generator_export(state):
    config = state["signature"]["config"]
    # Keep the existing Face Studio inference format and trained-model stage.
    return {
        "format_version": 1, "kind": "dcgan-generator", "run_id": state["run_id"],
        "latent_dim": config["latent_dim"], "width": config["width"],
        "epoch": state["epoch_completed"], "global_step": state["global_step"],
        "stage": "baseline",
        "state_dict": {name: value.cpu() for name, value in state["generator_state_dict"].items()},
    }


def publish_generator(path, state):
    expected = generator_export(state)
    if path.is_file():
        try:
            with ZipFile(path) as archive:
                if archive.testzip():
                    raise ValueError("Invalid generator CRC")
            actual = torch.load(path, map_location="cpu", weights_only=True)
            weights = actual.pop("state_dict")
            metadata = {key: value for key, value in expected.items() if key != "state_dict"}
            expected_weights = expected["state_dict"]
            if actual == metadata and weights.keys() == expected_weights.keys() and all(
                weights[key].equal(value.cpu()) for key, value in expected_weights.items()
            ):
                return
        except Exception:
            # Derived export is replaceable. The full checkpoint has already been verified.
            pass
    save_state(path, expected)


def restore_evaluation(run, prior):
    """Keep the evaluated status only while every measured epoch still matches."""
    try:
        evaluation = run / "evaluation"
        report = read_json(evaluation / "fid_kid.json")
        summary = read_json(evaluation / "summary.json")
        if report["checkpoints"] != prior["evaluation_metrics"]:
            return False
        for epoch, scores in report["checkpoints"].items():
            if (sha256(run / f"checkpoint_epoch_{int(epoch):04}.pt") != scores["training_checkpoint_sha256"]
                    or sha256(run / f"generator_epoch_{int(epoch):04}.pt") != scores["sha256"]):
                return False
        required = [evaluation / "matched_galleries.png",
                    evaluation / "summary.json",
                    *(run / "plots" / f"{name}.png" for name in (
                        "training_losses", "discriminator_scores", "fid_vs_epoch", "kid_vs_epoch"))]
        if not all(path.is_file() for path in required):
            return False
        _ = summary
        selection = prior["selected_checkpoint"]
        best_epoch = str(selection["epoch"])
        if any(selection.get(key) != value for key, value in report["checkpoints"][best_epoch].items()):
            return False
        atomic_copy(run / f"generator_epoch_{int(best_epoch):04}.pt", run / "generator_best_fid.pt")
        atomic_json(run / "best_checkpoint.json", selection)
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def publish_epoch(run, state, *, latest=False):
    epoch = state["epoch_completed"]
    last = run / "checkpoint_last.pt"
    archive = run / f"checkpoint_epoch_{epoch:04}.pt"
    # Last is authoritative. The current epoch archive can always be rebuilt from it.
    if latest:
        atomic_copy(last, archive)
    publish_generator(run / f"generator_epoch_{epoch:04}.pt", state)
    sample = image_grid(images_from_tensor(state["fixed_reference"]))
    with atomic_path(run / "samples" / f"epoch_{epoch:04}.png") as temporary:
        sample.save(temporary)


def write_tracking(run, state, status, gaps=()):
    signature = state["signature"]
    experiment = state["experiment"]
    epoch = state["epoch_completed"]
    existing = run / "run_manifest.json"
    prior = {}
    if existing.exists():
        try:
            prior = read_json(existing)
        except (ValueError, OSError):
            pass
    manifest = {
        **experiment, "run_id": state["run_id"], "configuration": signature["config"],
        "training_subset_hash": signature["subset_sha256"], "signature": signature,
        "source_hashes": signature["source_hashes"], "environment": state["environment"],
        "start_time": state["started"], "end_time": state["saved_at"] if status in ("complete", "evaluated") else None,
        "status": status, "completed_epochs": epoch, "global_steps": state["global_step"],
        "epoch_timing": state["epoch_timing"], "session_startup_seconds": state["session_startup_seconds"],
        "checkpoint_paths": [f"checkpoint_epoch_{e:04}.pt" for e in range(state["first_epoch"], epoch + 1)
                             if f"checkpoint_epoch_{e:04}.pt" not in gaps],
        "latest_checkpoint": "checkpoint_last.pt", "checkpoint_sha256": sha256(run / "checkpoint_last.pt"),
        "recovery_gaps": list(gaps), "evaluation_metrics": None,
        "selected_checkpoint": None, "selection_reason": None, "lineage": state["parent"],
    }
    if (status == "complete" and prior.get("checkpoint_sha256") == manifest["checkpoint_sha256"]
            and prior.get("status") == "evaluated" and not gaps and restore_evaluation(run, prior)):
        for key in ("status", "evaluation_metrics", "selected_checkpoint", "selection_reason"):
            manifest[key] = prior[key]
    atomic_json(existing, manifest)
    return manifest


def reconcile(run, state, status):
    """Rebuild derived files and report missing historical state."""
    epoch = state["epoch_completed"]
    latest = run / "checkpoint_last.pt"
    gaps = []
    for earlier in range(state["first_epoch"], epoch):
        path = run / f"checkpoint_epoch_{earlier:04}.pt"
        try:
            previous = load_state(path)
            validate_state(previous, state["signature"])
            if (previous["epoch_completed"] != earlier or previous["run_id"] != state["run_id"]
                    or previous["metrics"] != state["metrics"][:previous["global_step"]]
                    or previous["started"] != state["started"] or previous["parent"] != state["parent"]):
                raise ValueError("Archive epoch or run lineage mismatch")
        except (ValueError, OSError, KeyError, TypeError) as exc:
            gaps.append(path.name)
            print(f"UNRECOVERABLE: {path.name}; its past model/sample cannot be reconstructed from last: {exc}",
                  flush=True)
        else:
            publish_epoch(run, previous)
    publish_epoch(run, state, latest=True)
    publish_generator(run / "generator_last.pt", state)
    save_state(run / "fixed_noise.pt", state["fixed_noise"])
    save_metrics(run / "metrics.csv", state["metrics"])
    signature = state["signature"]
    atomic_json(run / "config.json", signature["config"])
    atomic_json(run / "source_hashes.json", signature["source_hashes"])
    atomic_json(run / "environment.json", state["environment"])
    if not (run / "samples" / "epoch_0000.png").exists() and state["first_epoch"] == 1:
        print("UNRECOVERABLE: epoch_0000.png; no epoch-zero checkpoint is retained", flush=True)
    if not latest.exists():
        raise RuntimeError("Authoritative checkpoint disappeared")
    return write_tracking(run, state, status, gaps)
