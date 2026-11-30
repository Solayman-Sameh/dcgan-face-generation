"""Inception-v3 FID/KID evaluation and matched fixed-seed galleries for 64x64 DCGAN."""
import argparse
import math
import time
from importlib.metadata import version
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from .data import FaceDataset, read_manifest, select_subset, subset_hash
from .files import atomic_json, atomic_path, sha256
from scripts.generate import generate, image_grid, load_generator, seeded_noise

PROTOCOL = "celeba-val5000-torch-fidelity-inception2048-v1"
REFERENCE_SHA = "b0677c9b221c620f80f2f6c516ec4531bc8066cd542b89de1bbf993dae046b83"
REAL_COUNT, BATCH, KID_SUBSETS, KID_SIZE = 5000, 64, 50, 1000
REAL_SEED, FAKE_SEED, KID_SEED = 20261119, 20261120, 20261121
METRIC_VERSIONS = {"torchmetrics": "1.8.2", "torch-fidelity": "0.3.0"}
GALLERY_SEEDS = (9001, 9002, 9003, 9004)
INCEPTION_SHA256 = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"


def uint8_images(tensors):
    return tensors.float().clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8)


def check_dependencies():
    for name, expected in METRIC_VERSIONS.items():
        actual = version(name)
        if actual != expected:
            raise RuntimeError(f"Evaluation protocol requires {name}=={expected}; found {actual}")
    from torchmetrics.image.fid import FrechetInceptionDistance, NoTrainInceptionV3
    from torchmetrics.image.kid import KernelInceptionDistance
    return FrechetInceptionDistance, NoTrainInceptionV3, KernelInceptionDistance


def ensure_inception_weights():
    from torch_fidelity.feature_extractor_inceptionv3 import URL_INCEPTION_V3

    path = Path(torch.hub.get_dir()) / "checkpoints" / URL_INCEPTION_V3.rsplit("/", 1)[1]
    if not path.is_file():
        try:
            with atomic_path(path) as temporary:
                torch.hub.download_url_to_file(URL_INCEPTION_V3, str(temporary), hash_prefix=INCEPTION_SHA256)
        except OSError as exc:
            raise RuntimeError("Download the official torch-fidelity Inception weights or provide TORCH_HOME") from exc
    if sha256(path) != INCEPTION_SHA256:
        raise ValueError(f"Incorrect official Inception weights checksum: {path}")


def metric_stack(device):
    frechet, inception, kernel = check_dependencies()

    class InceptionFeatures(torch.nn.Identity):
        num_features = 2048

    ensure_inception_weights()
    extractor = inception("inception-v3-compat", ["2048"], antialias=True).to(device).eval()
    extractor.requires_grad_(False)
    fid = frechet(feature=InceptionFeatures(), reset_real_features=False).to(device)
    kid = kernel(feature=InceptionFeatures(), subsets=KID_SUBSETS, subset_size=KID_SIZE,
                 reset_real_features=False).to(device)
    return extractor, fid.eval(), kid.eval()


def load_candidates(paths, *, expected_run=None):
    candidates = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing evaluated generator: {path}")
        model, metadata = load_generator(path)
        epoch = metadata["epoch"]
        if type(epoch) is not int or epoch < 1 or epoch in candidates:
            raise ValueError(f"Invalid or duplicate epoch {epoch}")
        if expected_run and metadata["run_id"] != expected_run:
            raise ValueError(f"Unexpected run ID in {path}")
        candidates[epoch] = (model, metadata, path)
    if not candidates:
        raise ValueError("Supply at least one generator")
    return dict(sorted(candidates.items()))


@torch.inference_mode()
def activate_reference(loader, extractor, fid, kid, device):
    count = 0
    for batch in loader:
        features = extractor(uint8_images(batch.to(device, non_blocking=True)))
        fid.update(features, real=True)
        kid.update(features, real=True)
        count += len(batch)
    return count


@torch.inference_mode()
def score_model(model, latent_dim, count, batch_size, extractor, fid, kid, device):
    model.to(device).eval()
    try:
        latents = seeded_noise(count, latent_dim, FAKE_SEED)
        processed = 0
        for batch in latents.split(batch_size):
            generated = model(batch.to(device))
            features = extractor(uint8_images(generated))
            fid.update(features, real=False)
            kid.update(features, real=False)
            processed += len(batch)
        fid_value = fid.compute().item()
        # PyTorch uses the default CPU/CUDA RNG for reproducible KID sampling.
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if device.type == "cuda" else []):
            torch.manual_seed(KID_SEED)
            kid_mean, kid_std = (value.item() for value in kid.compute())
        values = {"fid": fid_value, "kid_mean": kid_mean, "kid_std": kid_std}
        if processed != count or not all(math.isfinite(value) for value in values.values()):
            raise ValueError("Metric output must be finite and cover the requested fake sample count")
        return values
    finally:
        model.cpu()
        fid.reset()
        kid.reset()


def write_gallery(path, cells, columns):
    """Arrange equal-size gallery tiles as (label, tile) pairs."""
    width, height = cells[0][1].size
    rows = math.ceil(len(cells) / columns)
    canvas = Image.new("RGB", (columns * (width + 8), rows * (height + 32)), "#141c28")
    draw = ImageDraw.Draw(canvas)
    for index, (label, tile) in enumerate(cells):
        col, row = index % columns, index // columns
        x, y = 4 + col * (width + 8), row * (height + 32)
        draw.text((x, y + 7), label, fill="white")
        canvas.paste(tile, (x, y + 24))
    with atomic_path(path) as temporary:
        canvas.save(temporary)


def galleries(candidates, output, prefix):
    tiles, unique = {}, {}
    for epoch, (model, meta, _) in candidates.items():
        tiles[epoch], pixels = {}, set()
        for seed in GALLERY_SEEDS:
            images = generate(model, meta, seed, 64)
            pixels.update(image.tobytes() for image in images)
            tile = image_grid(images)
            tiles[epoch][seed] = tile
            with atomic_path(output / f"{prefix}_epoch_{epoch:04}_seed_{seed}.png") as temporary:
                tile.save(temporary)
        unique[str(epoch)] = len(pixels)
    return tiles, unique


def evaluate(candidates, dataset_root, manifest_path, output, *, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    manifest = read_manifest(manifest_path)
    names = select_subset(manifest, "validation", REAL_COUNT, REAL_SEED)
    digest = subset_hash(names, trailing_newline=True)
    if digest != REFERENCE_SHA:
        raise ValueError("Validation reference hash differs from expected reference subset; metrics would not be consistent")
    start = time.monotonic()
    extractor, fid, kid = metric_stack(device)
    loader = DataLoader(FaceDataset(dataset_root, names), batch_size=BATCH, num_workers=2,
                        pin_memory=device.type == "cuda",
                        multiprocessing_context="spawn" if device.type == "cuda" else None)
    if activate_reference(loader, extractor, fid, kid, device) != REAL_COUNT:
        raise ValueError("Unexpected real sample count")
    summary = {
        "schema_version": 1, "protocol_id": PROTOCOL, "real_partition": "official CelebA validation",
        "real_seed": REAL_SEED, "fake_seed": FAKE_SEED, "reference_sha256": digest,
        "real_count": REAL_COUNT, "fake_count_per_model": REAL_COUNT, "batch": BATCH,
        "feature": "torch-fidelity Inception v3, 2048 features", "feature_antialias": True,
        "feature_weights_sha256": INCEPTION_SHA256,
        "input": "RGB uint8, 64x64, same [-1,1] rounding for real and fake. TorchMetrics Inception resizing.",
        "kid_subsets": KID_SUBSETS, "kid_subset_size": KID_SIZE, "kid_subset_seed": KID_SEED,
        "device": str(device), "torch": str(torch.__version__), "torchvision": version("torchvision"),
        "torchmetrics": version("torchmetrics"), "torch_fidelity": version("torch-fidelity"),
        "pillow": version("Pillow"), "numpy": version("numpy"), "cuda": torch.version.cuda,
        "dataset_manifest_sha256": sha256(manifest_path),
        "real_preparation_seconds": round(time.monotonic() - start, 2), "checkpoints": {},
    }
    for epoch, (model, metadata, path) in candidates.items():
        checkpoint_start = time.monotonic()
        values = score_model(model, metadata["latent_dim"], REAL_COUNT, BATCH, extractor, fid, kid, device)
        summary["checkpoints"][str(epoch)] = {
            "run_id": metadata["run_id"], "global_step": metadata["global_step"], "sha256": sha256(path),
            **values, "seconds": round(time.monotonic() - checkpoint_start, 2),
        }
        print("METRIC", epoch, summary["checkpoints"][str(epoch)], flush=True)
    summary["elapsed_seconds"] = round(time.monotonic() - start, 2)
    atomic_json(output / "fid_kid.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("weights", type=Path, nargs="+")
    args = parser.parse_args()
    candidates = load_candidates(args.weights)
    evaluate(candidates, args.dataset_root, args.manifest, args.output)
    tiles, _ = galleries(candidates, args.output, "generated")
    cells = [(f"Epoch {epoch} | Seed {seed}", tiles[epoch][seed])
             for seed in GALLERY_SEEDS for epoch in candidates]
    write_gallery(args.output / "matched_galleries.png", cells, len(candidates))


if __name__ == "__main__":
    main()
