"""Export or restore a checked, relative-path-only run archive."""
import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .checkpointing import load_state, validate_state
from .files import atomic_path, read_json, run_lock, sha256
from scripts.generate import generate, load_generator

ROOT_FILES = {
    "checkpoint_last.pt", "generator_last.pt", "generator_best_fid.pt", "best_checkpoint.json",
    "config.json", "environment.json", "fixed_noise.pt", "metrics.csv", "run_manifest.json",
    "source_hashes.json", "train_subset.txt",
}
EVALUATION_FILES = {"evaluation/fid_kid.json", "evaluation/summary.json",
                    "evaluation/matched_galleries.png"}
PLOT_FILES = {"plots/training_losses.png", "plots/discriminator_scores.png",
              "plots/fid_vs_epoch.png", "plots/kid_vs_epoch.png"}
PATTERNS = re.compile(
    r"(?:checkpoint|generator)_epoch_[0-9]{4}\.pt|samples/epoch_[0-9]{4}\.png|"
    r"evaluation/epoch_[0-9]{4}_seed_900[1-4]\.png"
)


def permitted(name):
    return name in ROOT_FILES | EVALUATION_FILES | PLOT_FILES or PATTERNS.fullmatch(name) is not None


def verified_entries(archive):
    names = archive.namelist()
    if len(names) != len(set(names)) or "SHA256SUMS.json" not in names:
        raise ValueError("Duplicate ZIP entries or missing checksum manifest")
    hashes = json.loads(archive.read("SHA256SUMS.json"))
    if set(names) != {*hashes, "SHA256SUMS.json"}:
        raise ValueError("Archive contents differ from checksum manifest")
    for name, expected in hashes.items():
        if not permitted(name) or not re.fullmatch("[0-9a-f]{64}", expected):
            raise ValueError(f"Unexpected archive member or checksum: {name}")
        with archive.open(name) as handle:
            # Reading to EOF also verifies the ZIP CRC.
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Artifact checksum mismatch: {name}")
    return hashes


def export_run(run, output):
    from .evaluate import verify_completed

    tracking = read_json(run / "run_manifest.json")
    status = tracking["status"]
    if status in ("complete", "evaluated"):
        state, tracking = verify_completed(run)
    elif status in ("interrupted", "failed"):
        state = load_state(run / "checkpoint_last.pt")
        validate_state(state, state["signature"])
        if (tracking["checkpoint_sha256"] != sha256(run / "checkpoint_last.pt")
                or state["run_id"] != run.name or tracking["global_steps"] != state["global_step"]):
            raise ValueError("Repair the interrupted checkpoint companions before export")
    else:
        raise ValueError("Only committed runs can be exported")
    if output.resolve().is_relative_to(run.resolve()):
        raise ValueError("Place the archive outside the run directory")
    latest_model, latest_meta = load_generator(run / "generator_last.pt")
    if (latest_meta["run_id"] != run.name or latest_meta["epoch"] != state["epoch_completed"]
            or latest_meta["global_step"] != state["global_step"] or
            not all(value.equal(state["generator_state_dict"][key])
                    for key, value in latest_model.state_dict().items())):
        raise ValueError("Latest generator differs from the authoritative training checkpoint")
    generate(latest_model, latest_meta, 9001, 2)
    required = {"checkpoint_last.pt", "generator_last.pt", "config.json", "environment.json",
                "fixed_noise.pt", "metrics.csv", "run_manifest.json", "source_hashes.json", "train_subset.txt"}
    if any(not (run / name).is_file() for name in required):
        raise ValueError("Missing committed companions. Run checkpoint repair before export")
    with (run / "metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (rows != [{name: str(value) for name, value in row.items()} for row in state["metrics"]]
            or read_json(run / "config.json") != state["signature"]["config"]
            or read_json(run / "environment.json") != state["environment"]
            or read_json(run / "source_hashes.json") != state["signature"]["source_hashes"]):
        raise ValueError("Run companions do not match the checkpoint. Repair before export")
    if status == "evaluated":
        selection = read_json(run / "best_checkpoint.json")
        metric_report = read_json(run / "evaluation" / "fid_kid.json")
        if (selection != tracking["selected_checkpoint"] or
                metric_report["checkpoints"] != tracking["evaluation_metrics"] or
                sha256(run / "generator_best_fid.pt") != selection["sha256"] or
                sha256(run / selection["training_checkpoint"]) != selection["training_checkpoint_sha256"]):
            raise ValueError("Best generator or evaluation metadata failed verification")
        for epoch, scores in metric_report["checkpoints"].items():
            if (sha256(run / f"generator_epoch_{int(epoch):04}.pt") != scores["sha256"]
                    or sha256(run / f"checkpoint_epoch_{int(epoch):04}.pt") != scores["training_checkpoint_sha256"]):
                raise ValueError(f"Evaluated epoch {epoch} no longer matches the measured artifacts")
        model, meta = load_generator(run / "generator_best_fid.pt")
        generate(model, meta, 9001, 2)
    entries = {}
    committed_paths = set(tracking["checkpoint_paths"])
    committed_epochs = {int(Path(name).stem.rsplit("_", 1)[1]) for name in committed_paths}
    for epoch in committed_epochs:
        names = (f"checkpoint_epoch_{epoch:04}.pt", f"generator_epoch_{epoch:04}.pt", f"samples/epoch_{epoch:04}.png")
        if not all((run / name).is_file() for name in names):
            raise ValueError(f"Epoch {epoch} is missing a companion. Run checkpoint repair before export")
    evaluation_epochs = set(state["experiment"].get("evaluation_epochs", []))
    for path in sorted(run.rglob("*")):
        name = path.relative_to(run).as_posix()
        if not path.is_file() or path.is_symlink() or not permitted(name):
            continue
        evaluation_file = name.startswith(("evaluation/", "plots/")) or name in {
            "best_checkpoint.json", "generator_best_fid.pt"}
        if evaluation_file and status != "evaluated":
            continue
        if name.startswith("evaluation/epoch_"):
            epoch = int(re.search(r"epoch_([0-9]{4})", name)[1])
            if epoch not in evaluation_epochs:
                continue
        if not evaluation_file and "epoch_" in name:
            epoch = int(Path(name).stem.rsplit("_", 1)[1])
            if epoch and epoch not in committed_epochs:
                continue
        entries[name] = sha256(path)
    with atomic_path(output) as temporary:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            for name in entries:
                archive.write(run / name, name)
            archive.writestr("SHA256SUMS.json", json.dumps(entries, indent=2) + "\n")
        with ZipFile(temporary) as archive:
            verified_entries(archive)
    return {"archive": str(output), "files": len(entries), "sha256": sha256(output), "status": status}


def restore_archive(archive_path, run):
    if run.exists():
        raise FileExistsError(f"Restore needs a new run directory: {run}")
    run.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive, tempfile.TemporaryDirectory(dir=run.parent) as temporary:
        entries = verified_entries(archive)
        staging = Path(temporary) / "run"
        staging.mkdir()
        if "checkpoint_last.pt" not in entries or "run_manifest.json" not in entries:
            raise ValueError("Expected a resumable archive")
        for name in entries:
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, path.open("xb") as destination:
                shutil.copyfileobj(source, destination)
        if read_json(staging / "run_manifest.json")["run_id"] != run.name:
            raise ValueError("Restore with the original run directory name")
        staging.rename(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "restore"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--zip", type=Path, required=True)
    args = parser.parse_args()
    with run_lock(args.run):
        if args.action == "restore":
            restore_archive(args.zip, args.run)
        else:
            print(json.dumps(export_run(args.run, args.zip), indent=2))


if __name__ == "__main__":
    main()
