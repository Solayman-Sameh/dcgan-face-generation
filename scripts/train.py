"""Train 64x64 DCGAN with recoverable epoch commits."""
import argparse
import math
import os
import signal
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from .checkpointing import (
    VERSION, capture_rng, generator_export, load_source, now, publish_epoch,
    reconcile, restore_rng, save_metrics, save_state, write_tracking,
)
from .data import FaceDataset, read_manifest, select_subset, subset_hash
from .files import atomic_json, atomic_path, atomic_text, read_json, run_lock, sha256
from scripts.generate import image_grid, images_from_tensor, seeded_noise
from scripts.models import Discriminator, Generator, initialize
from .provenance import environment, source_hashes


def unwrap(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def step_adam(loss, model, optimizer, scaler):
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Non-finite training loss")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    norm = nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    if not norm.item():
        raise FloatingPointError("Zero gradient norm")
    scaler.step(optimizer)


@contextmanager
def frozen_discriminator(discriminator):
    """Use rank-local running statistics and keep the gradient path to G."""
    model = unwrap(discriminator)
    modes = [(module, module.training) for module in model.modules()]
    flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    model.eval().requires_grad_(False)
    try:
        yield model
    finally:
        for parameter, enabled in flags:
            parameter.requires_grad_(enabled)
        for module, training in modes:
            module.training = training


def train_step(real, noise, generator, discriminator, opt_g, opt_d, scaler):
    criterion = nn.functional.binary_cross_entropy_with_logits
    amp = scaler.is_enabled()
    device_type = real.device.type
    opt_d.zero_grad(set_to_none=True)
    opt_g.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device_type, enabled=amp):
        fake = generator(noise)
        d_real, d_fake = discriminator(torch.cat((real, fake.detach()))).chunk(2)
        loss_d = criterion(d_real, torch.ones_like(d_real)) + criterion(d_fake, torch.zeros_like(d_fake))
    step_adam(loss_d, discriminator, opt_d, scaler)

    # The generator needs gradients through D's operations, while D's parameters
    # and BatchNorm buffers stay fixed. Bypass the DDP wrapper for this pass.
    with frozen_discriminator(discriminator) as frozen_d:
        with torch.autocast(device_type=device_type, enabled=amp):
            score_g = frozen_d(fake)
            loss_g = criterion(score_g, torch.ones_like(score_g))
        step_adam(loss_g, generator, opt_g, scaler)
    scaler.update()
    return torch.stack([loss_d.detach(), loss_g.detach(),
                        d_real.detach().float().sigmoid().mean(),
                        d_fake.detach().float().sigmoid().mean()])


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "manifest", "dataset-root", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--stage", choices=("smoke", "pilot", "baseline"), default="baseline")
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--expect-gpus", type=int, default=0)
    parser.add_argument("--seconds", type=float, help="Optional time limit for this invocation")
    parser.add_argument("--margin", type=float, default=1.25)
    parser.add_argument("--repair", action="store_true", help="Verify/rebuild saved files without a training update")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", type=Path)
    resume.add_argument("--fork-from", type=Path)
    parser.add_argument("--legacy-sha256", help="Expected version-one checkpoint SHA-256 (legacy fork only)")
    args = parser.parse_args()
    if args.repair and not args.resume:
        parser.error("--repair requires --resume")
    if args.legacy_sha256 and not args.fork_from:
        parser.error("--legacy-sha256 requires --fork-from")
    return args


@contextmanager
def run_directory(args, rank):
    """Only rank zero can reserve an output directory or publish artifacts."""
    if rank != 0:
        yield
        return
    with run_lock(args.out):
        if args.resume:
            if args.resume.resolve() != (args.out / "checkpoint_last.pt").resolve():
                raise ValueError("Resume requires this directory's authoritative checkpoint_last.pt")
        elif args.out.exists():
            raise FileExistsError(f"Choose a new output directory: {args.out}")
        yield


def train(args):
    start = time.monotonic()
    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    available = torch.cuda.device_count()
    device = torch.device("cuda", local_rank) if available else torch.device("cpu")
    if args.expect_gpus and (available != args.expect_gpus or world != args.expect_gpus):
        raise RuntimeError(f"Expected {args.expect_gpus} GPUs and ranks, found {available} GPUs / {world} ranks")
    if world > 1 and (world > available or local_rank >= available):
        raise RuntimeError("Training needs one visible CUDA device per rank")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    stop = [False]

    def stop_at_boundary(_signum, _frame):
        stop[0] = True

    previous_handler = signal.signal(signal.SIGTERM, stop_at_boundary)
    try:
        if world > 1:
            dist.init_process_group("nccl", device_id=device)
        with run_directory(args, rank):
            run(args, rank, world, device, start, stop)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        signal.signal(signal.SIGTERM, previous_handler)


def recipe(args, world, device):
    config = read_json(args.config)
    manifest = read_manifest(args.manifest)
    selected = select_subset(manifest, "train", args.limit, config["seed"])
    batch, remainder = divmod(config["global_batch"], world)
    if remainder or batch < 2 or args.epochs < 1 or args.max_batches < 0:
        raise ValueError("Invalid batch split, epoch count, or batch limit")
    if not math.isfinite(args.margin) or args.margin < 1 or (
        args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0)
    ):
        raise ValueError("Invalid wall-clock budget or safety margin")
    steps = len(selected) // config["global_batch"]
    if not steps:
        raise ValueError("Dataset must provide one complete global batch")
    runtime = environment(world, device.type)
    signature = {
        "config": config, "stage": args.stage, "world_size": world,
        "steps_per_epoch": min(steps, args.max_batches or steps),
        "dataset_manifest_sha256": sha256(args.manifest), "subset_sha256": subset_hash(selected),
        "source_hashes": source_hashes(args.config, args.contract), "backend": device.type,
        "training_runtime": {key: runtime[key] for key in ("python", "pytorch", "cuda", "cudnn", "gpu_names")},
        "data_runtime": {key: runtime["packages"][key] for key in ("Pillow", "numpy")},
    }
    experiment = {
        "experiment_id": args.out.name, "experiment_description": f"DCGAN {args.stage}",
        "parent_experiment": None, "dataset_reference": manifest["source"],
        "random_seed": config["seed"], "target_epochs": args.epochs, "training_images": len(selected),
        "evaluation_protocol": None,
    }
    if args.out.name == "dcgan64-celeba" and not args.contract:
        raise ValueError("The production run ID requires its validated experiment contract")
    if args.contract:
        contract = read_json(args.contract)
        expected_path = Path(__file__).resolve().parent.parent / "configs" / "dcgan64.json"
        expected = read_json(expected_path)
        observed = {
            "experiment_id": args.out.name, "world_size": world, "target_epochs": args.epochs,
            "training_images": len(selected), "dataset_reference": manifest["source"],
            "dataset_manifest_sha256": signature["dataset_manifest_sha256"],
            "training_subset_sha256": signature["subset_sha256"],
        }
        if (any(contract[key] != value for key, value in observed.items())
                or config != expected or args.max_batches or args.stage != "baseline" or args.fork_from
                or args.expect_gpus != 2 or device.type != "cuda"
                or any("T4" not in name for name in runtime["gpu_names"])):
            raise ValueError("Contract check requires the verified CelebA subset and manifest, fresh lineage, "
                             "2 T4 ranks, 9 full epochs, and matching hyperparameters")
        experiment.update(contract)
    return config, selected, batch, runtime, signature, experiment


def next_epoch_estimate(timing):
    warm = [row["training_seconds"] + row.get("artifact_seconds", 0)
            for row in timing if not row["cold_start"]]
    return statistics.median(warm[-5:]) if len(warm) >= 2 else None


def run(args, rank, world, device, clock_start, stop):
    config, selected, batch_size, runtime, signature, experiment = recipe(args, world, device)
    steps = signature["steps_per_epoch"]
    torch.set_num_threads(1 if world > 1 else min(torch.get_num_threads(), 4))
    torch.manual_seed(config["seed"])
    generator = Generator(config["latent_dim"], config["width"]).apply(initialize).to(device)
    discriminator = Discriminator(config["width"]).apply(initialize).to(device)
    if world > 1:
        generator = DistributedDataParallel(generator, device_ids=[device.index])
        discriminator = DistributedDataParallel(discriminator, device_ids=[device.index])
    opt_g = torch.optim.Adam(generator.parameters(), lr=config["lr_g"], betas=config["betas"])
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=config["lr_d"], betas=config["betas"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and config["mixed_precision"],
                                  init_scale=1024)
    torch.manual_seed(config["seed"] + rank)
    fixed = seeded_noise(config["fixed_count"], config["latent_dim"], config["seed"]).to(device)
    data = FaceDataset(args.dataset_root, selected)
    sampler = DistributedSampler(data, num_replicas=world, rank=rank, seed=config["seed"], drop_last=True)
    loader_rng = torch.Generator().manual_seed(config["seed"] + rank)
    loader = DataLoader(data, batch_size=batch_size, sampler=sampler, drop_last=True,
                        num_workers=config["workers_per_gpu"], pin_memory=device.type == "cuda",
                        generator=loader_rng,
                        multiprocessing_context="spawn" if world > 1 and config["workers_per_gpu"] else None)

    metrics, timing, startup = [], [], []
    epoch_completed, global_step, first_epoch = 0, 0, 1
    started, parent = now(), None
    state = None
    last = args.out / "checkpoint_last.pt"
    source = args.fork_from or args.resume
    if source:
        state = load_source(source, signature, args.out, fork=bool(args.fork_from),
                            legacy_sha256=args.legacy_sha256)
        epoch_completed, global_step, metrics = state["epoch_completed"], state["global_step"], state["metrics"]
        if args.epochs < epoch_completed or (args.fork_from and args.epochs == epoch_completed):
            raise ValueError("Requested epoch target is incompatible with the checkpoint")
        if args.contract and (state["experiment"] != experiment or state["parent"] is not None):
            raise ValueError("Checkpoint does not match the expected fresh experimental lineage")
        if args.fork_from:
            first_epoch = epoch_completed + 1
            parent = {"run_id": state["run_id"], "epoch": epoch_completed, "global_step": global_step,
                      "checkpoint_sha256": sha256(source), "format_version": state["format_version"]}
            experiment["parent_experiment"] = state["run_id"]
        else:
            started, parent, first_epoch = state["started"], state["parent"], state["first_epoch"]
            experiment["parent_experiment"] = state["experiment"]["parent_experiment"]
            timing, startup = state["epoch_timing"], state["session_startup_seconds"]
        for model, opt, key, optim in ((generator, opt_g, "generator", "g"),
                                      (discriminator, opt_d, "discriminator", "d")):
            unwrap(model).load_state_dict(state[f"{key}_state_dict"], strict=True)
            opt.load_state_dict(state[f"optimizer_{optim}_state_dict"])
            for parameter, buffers in opt.state.items():
                for name in ("exp_avg", "exp_avg_sq"):
                    if buffers[name].shape != parameter.shape or buffers[name].dtype != parameter.dtype:
                        raise ValueError(f"Invalid {key} Adam moment shape or dtype")
        scaler.load_state_dict(state["scaler_state_dict"])
        torch.testing.assert_close(state["fixed_noise"], fixed.cpu(), atol=0, rtol=0)
        torch.testing.assert_close(fixed_reference(generator, fixed), state["fixed_reference"], atol=1e-5, rtol=1e-4)
        saved_rng = state["rng_by_rank"][rank]
        restore_rng(saved_rng, device)
        if "loader" in saved_rng:
            loader_rng.set_state(saved_rng["loader"])
        print(f"RESUME VERIFIED rank={rank} epoch={epoch_completed} step={global_step}", flush=True)

    if rank == 0:
        if not args.resume:
            args.out.mkdir()
        if args.resume:
            # Preserve a completed target on a verification rerun, and record an explicit extension on its next commit.
            recovery_status = "complete" if epoch_completed == state["experiment"]["target_epochs"] else "interrupted"
            reconcile(args.out, state, recovery_status)
            atomic_text(args.out / "train_subset.txt", "\n".join(selected) + "\n")
        else:
            atomic_json(args.out / "run_manifest.json", {
                **experiment, "status": "running", "start_time": started,
                "completed_epochs": 0, "global_steps": 0, "signature": signature,
            })
            atomic_text(args.out / "train_subset.txt", "\n".join(selected) + "\n")
            if not args.fork_from:
                with atomic_path(args.out / "samples" / "epoch_0000.png") as path:
                    image_grid(images_from_tensor(fixed_reference(generator, fixed))).save(path)
    if world > 1:
        dist.barrier()
    if args.repair or epoch_completed == args.epochs:
        return

    startup = [*startup, round(time.monotonic() - clock_start, 3)]
    previous_cycle = None
    for epoch in range(epoch_completed + 1, args.epochs + 1):
        current = time.monotonic()
        if rank == 0 and previous_cycle is not None:
            timing[-1]["artifact_seconds"] = round(max(0.0, current - previous_cycle -
                                                        timing[-1]["training_seconds"]), 3)
        elapsed_session = current - clock_start
        estimate = next_epoch_estimate(timing)
        stop_here = stop[0] or args.seconds is not None and (
            elapsed_session >= args.seconds or estimate is not None and
            elapsed_session + args.margin * estimate >= args.seconds
        )
        if world > 1:
            decision = torch.tensor(int(stop_here), device=device)
            dist.all_reduce(decision, op=dist.ReduceOp.MAX)
            stop_here = bool(decision.item())
        if stop_here:
            if rank == 0:
                if last.exists():
                    write_tracking(args.out, state, "interrupted")
                else:
                    manifest = read_json(args.out / "run_manifest.json")
                    atomic_json(args.out / "run_manifest.json", {**manifest, "status": "interrupted"})
                print(f"STOPPED at {epoch - 1}/{args.epochs} epochs (time budget or stop signal)", flush=True)
            return

        sampler.set_epoch(epoch)
        start_epoch = time.monotonic()
        previous_cycle = start_epoch
        for batch_index, real in enumerate(loader, 1):
            real = real.to(device, non_blocking=True)
            if batch_index == 1 and (
                real.shape != (batch_size, 3, 64, 64) or real.dtype != torch.float32
                or not bool(torch.isfinite(real).all() and (real.abs() <= 1).all())
            ):
                raise ValueError("Unexpected image batch shape or normalization")
            noise = torch.randn(len(real), config["latent_dim"], 1, 1, device=device)
            values = train_step(real, noise, generator, discriminator, opt_g, opt_d, scaler)
            if world > 1:
                dist.reduce(values, dst=0, op=dist.ReduceOp.SUM)
            global_step += 1
            if rank == 0:
                loss_d, loss_g, d_real, d_fake = (values / world).tolist()
                metrics.append(dict(epoch=epoch, step=global_step, loss_d=loss_d, loss_g=loss_g,
                                    d_real=d_real, d_fake=d_fake))
                if batch_index % 50 == 0 or batch_index == steps:
                    print(f"epoch {epoch:02} batch {batch_index}/{steps} D {loss_d:.4f} G {loss_g:.4f}", flush=True)
            if batch_index >= steps:
                break
        if global_step != epoch * steps:
            raise RuntimeError("Loader ended before the expected number of complete batches")
        elapsed = time.monotonic() - start_epoch
        rng = {**capture_rng(device), "loader": loader_rng.get_state()}
        streams = [None] * world if rank == 0 else None
        if world > 1:
            dist.gather_object(rng, streams, dst=0)
            for model in (generator, discriminator):
                for buffer in model.buffers():
                    dist.broadcast(buffer, src=0)
        else:
            streams = [rng]
        if rank == 0:
            timing.append({"epoch": epoch, "training_seconds": round(elapsed, 3),
                           "images_per_second": round(steps * config["global_batch"] / max(elapsed, 1e-9), 2),
                           "cold_start": epoch == epoch_completed + 1})
            state = {
                "format_version": VERSION, "signature": signature, "run_id": args.out.name,
                "started": started, "saved_at": now(), "epoch_completed": epoch,
                "global_step": global_step, "first_epoch": first_epoch, "parent": parent,
                "experiment": experiment, "environment": runtime, "epoch_timing": timing,
                "session_startup_seconds": startup, "generator_state_dict": unwrap(generator).state_dict(),
                "discriminator_state_dict": unwrap(discriminator).state_dict(),
                "optimizer_g_state_dict": opt_g.state_dict(), "optimizer_d_state_dict": opt_d.state_dict(),
                "scaler_state_dict": scaler.state_dict(), "fixed_noise": fixed.cpu(),
                "fixed_reference": fixed_reference(generator, fixed), "metrics": metrics,
                "rng_by_rank": streams,
            }
            save_state(last, state)
            publish_epoch(args.out, state, latest=True)
            save_state(args.out / "generator_last.pt", generator_export(state))
            save_state(args.out / "fixed_noise.pt", state["fixed_noise"])
            save_metrics(args.out / "metrics.csv", metrics)
            for name, value in (("config", config), ("source_hashes", signature["source_hashes"]),
                                ("environment", runtime)):
                atomic_json(args.out / f"{name}.json", value)
            gaps = [f"checkpoint_epoch_{item:04}.pt" for item in range(first_epoch, epoch)
                    if not (args.out / f"checkpoint_epoch_{item:04}.pt").is_file()]
            write_tracking(args.out, state, "complete" if epoch == args.epochs else "running", gaps)
        if world > 1:
            dist.barrier()


@torch.inference_mode()
def fixed_reference(generator, fixed):
    model = unwrap(generator)
    was_training = model.training
    try:
        return model.eval()(fixed).cpu()
    finally:
        model.train(was_training)


if __name__ == "__main__":
    train(get_args())
