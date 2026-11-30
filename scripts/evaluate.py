"""Evaluate trained 64x64 DCGAN checkpoints, build plots, and select the best FID model."""
import argparse
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from scripts.generate import load_generator  # noqa: F401
from .checkpointing import atomic_copy, load_state, validate_state
from .files import atomic_json, atomic_path, read_json, run_lock, sha256
from .provenance import ROOT
from .quantitative import GALLERY_SEEDS, PROTOCOL, evaluate, galleries, load_candidates, write_gallery


def ranked(report, policy):
    if len(policy) != 3 or set(policy) != {"fid", "kid_mean", "epoch"} or policy[0] != "fid":
        raise ValueError("Select by FID first, with KID and epoch as explicit tie-breakers")
    entries = [(int(epoch), row) for epoch, row in report["checkpoints"].items()]
    return min(entries, key=lambda item: tuple(item[0] if field == "epoch" else item[1][field]
                                              for field in policy))


def save_figure(fig, path):
    with atomic_path(path) as temporary:
        fig.savefig(temporary, dpi=140)
    plt.close(fig)


def training_plots(run, rows):
    medians = {
        str(epoch): {field: statistics.median(float(row[field]) for row in rows if int(row["epoch"]) == epoch)
                     for field in ("loss_g", "loss_d", "d_real", "d_fake")}
        for epoch in sorted({int(row["epoch"]) for row in rows})
    }
    plans = (
        ("training_losses.png", "DCGAN Training Losses", "BCE loss", ("loss_g", "loss_d"), ("Generator (G)", "Discriminator (D)")),
        ("discriminator_scores.png", "Discriminator Scores Before Update", "Mean sigmoid score",
         ("d_real", "d_fake"), ("D(real)", "D(fake)")),
    )
    steps = [int(row["step"]) for row in rows]
    for file, title, ylabel, fields, labels in plans:
        fig, axis = plt.subplots(figsize=(9, 4.2), layout="constrained")
        if rows:
            for key, text in zip(fields, labels):
                axis.plot(steps, [float(row[key]) for row in rows], linewidth=0.75, label=text)
            axis.legend()
        axis.set_title(title)
        axis.set_xlabel("Global training step")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.2)
        save_figure(fig, run / "plots" / file)
    return medians


def metric_plots(run, measured):
    for key, file, title in (("fid", "fid_vs_epoch.png", "FID by Evaluated Epoch"),
                             ("kid_mean", "kid_vs_epoch.png", "KID by Evaluated Epoch")):
        fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
        points = sorted((int(epoch), row[key]) for epoch, row in measured["checkpoints"].items())
        if points:
            axis.plot(*zip(*points), marker="o", color="#C2410C", linewidth=2.0, label="Measured")
        axis.set(xlabel="Epoch", ylabel=title.split()[0], title=title)
        axis.grid(alpha=0.2)
        axis.legend()
        save_figure(fig, run / "plots" / file)


def summarize(run, latest, measured, tiles, unique):
    policy = latest["experiment"]["selection_policy"]
    best_epoch, best_values = ranked(measured, policy)
    output = run / "evaluation"
    cells = [(f"Epoch {epoch} | Seed {seed}", tiles[epoch][seed])
             for seed in GALLERY_SEEDS for epoch in tiles]
    write_gallery(output / "matched_galleries.png", cells, len(tiles))
    medians = training_plots(run, latest["metrics"])
    metric_plots(run, measured)
    cfg = latest["signature"]["config"]
    values = measured["checkpoints"]
    summary = {
        "status": "evaluated",
        "protocol_id": PROTOCOL,
        "configuration": {
            "lr_g": cfg["lr_g"],
            "lr_d": cfg["lr_d"],
            "training_images": latest["experiment"].get("training_images", 30720),
            "target_epochs": latest["experiment"].get("target_epochs", 9),
        },
        "best_epoch": best_epoch,
        "best_measured_fid": min(row["fid"] for row in values.values()),
        "best_measured_kid": min(row["kid_mean"] for row in values.values()),
        "runtime": {
            "pytorch": measured.get("torch"),
            "pillow": measured.get("pillow"),
            "numpy": measured.get("numpy"),
        },
        "training_step_medians_by_epoch": medians,
        "pixel_unique_out_of_256": unique,
    }
    atomic_json(output / "summary.json", summary)
    return best_epoch, best_values


def verify_completed(run):
    state = load_state(run / "checkpoint_last.pt")
    validate_state(state, state["signature"])
    registry = read_json(run / "run_manifest.json")
    if (registry["checkpoint_sha256"] != sha256(run / "checkpoint_last.pt")
            or registry["run_id"] != run.name or state["run_id"] != run.name
            or registry["status"] not in ("complete", "evaluated")
            or state["epoch_completed"] != state["experiment"]["target_epochs"]):
        raise ValueError("Expected the authoritative checkpoint and manifest from a completed run")
    return state, registry


def evaluate_run(run, dataset_root, manifest):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    latest, tracking = verify_completed(run)
    if sha256(manifest) != latest["signature"]["dataset_manifest_sha256"]:
        raise ValueError("Evaluation dataset manifest differs from the training manifest")
    evaluation_sources = {
        **{f"scripts/{name}": sha256(ROOT / "scripts" / name)
           for name in ("evaluate.py", "quantitative.py", "data.py", "generate.py", "models.py")},
    }
    if any(latest["signature"]["source_hashes"].get(name) != digest
           for name, digest in evaluation_sources.items()):
        raise ValueError("Evaluation source does not match the released checkpoint provenance")
    epochs = latest["experiment"]["evaluation_epochs"]
    candidates = load_candidates([run / f"generator_epoch_{epoch:04}.pt" for epoch in epochs], expected_run=run.name)
    if list(candidates) != sorted(epochs):
        raise ValueError("Evaluation inputs do not match the planned epoch set")
    hashes = {}
    for epoch, (model, meta, path) in candidates.items():
        checkpoint = run / f"checkpoint_epoch_{epoch:04}.pt"
        state = load_state(checkpoint)
        validate_state(state, latest["signature"])
        if (state["run_id"] != run.name or state["epoch_completed"] != epoch or
                state["global_step"] != meta["global_step"] or state["started"] != latest["started"] or
                state["metrics"] != latest["metrics"][:state["global_step"]] or
                any(not torch.equal(tensor, state["generator_state_dict"][name])
                    for name, tensor in model.state_dict().items())):
            raise ValueError(f"Generator does not match the full checkpoint: {path}")
        hashes[str(epoch)] = sha256(checkpoint)
    output = run / "evaluation"
    metrics = evaluate(candidates, dataset_root, manifest, output)
    metrics["evaluation_source_sha256"] = evaluation_sources
    for epoch, digest in hashes.items():
        metrics["checkpoints"][epoch]["training_checkpoint_sha256"] = digest
    atomic_json(output / "fid_kid.json", metrics)
    tiles, unique = galleries(candidates, output, "epoch")
    best, scores = summarize(run, latest, metrics, tiles, unique)
    atomic_copy(candidates[best][2], run / "generator_best_fid.pt")
    selection = {"epoch": best, "selection_rule": latest["experiment"]["selection_policy"],
                 "selection_reason": "Minimum measured FID among evaluated epochs; ties use KID then epoch.",
                 **scores, "generator": "generator_best_fid.pt",
                 "training_checkpoint": f"checkpoint_epoch_{best:04}.pt"}
    atomic_json(run / "best_checkpoint.json", selection)
    tracking.update(status="evaluated", evaluation_metrics=metrics["checkpoints"],
                    selected_checkpoint=selection, selection_reason=selection["selection_reason"])
    atomic_json(run / "run_manifest.json", tracking)
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "dataset-root", "manifest"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    with run_lock(args.run):
        print(evaluate_run(args.run, args.dataset_root, args.manifest))


if __name__ == "__main__":
    main()
