import argparse
from pathlib import Path

import torch
from PIL import Image

try:
    from .models import Generator
except ImportError:
    from scripts.models import Generator


def seeded_noise(count, latent_dim, seed):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(count, latent_dim, 1, 1, generator=rng)


def images_from_tensor(batch):
    pixels = batch.detach().cpu().float().clamp(-1, 1).add(1).mul(127.5)
    return [Image.fromarray(array) for array in pixels.round().byte().permute(0, 2, 3, 1).numpy()]


def image_grid(images, columns=8):
    columns = min(columns, len(images))
    rows = (len(images) + columns - 1) // columns
    width, height = images[0].size
    canvas = Image.new("RGB", (columns * width, rows * height), (17, 20, 28))
    for index, image in enumerate(images):
        canvas.paste(image, ((index % columns) * width, (index // columns) * height))
    return canvas


def load_generator(checkpoint):
    artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if artifact.get("kind") != "dcgan-generator" or artifact.get("global_step", 0) < 1:
        raise ValueError("Expected a trained DCGAN generator export")
    if artifact.get("format_version") == 1 and artifact.get("stage") == "baseline":
        model = Generator(artifact["latent_dim"], artifact["width"])
    else:
        raise ValueError("Unsupported DCGAN generator format or architecture")
    model.load_state_dict(artifact["state_dict"], strict=True)
    return model.eval(), {key: value for key, value in artifact.items() if key != "state_dict"}


@torch.inference_mode()
def generate(model, metadata, seed, count):
    if not 0 <= seed <= 2**32 - 1 or not 1 <= count <= 64:
        raise ValueError("Seed must be in [0, 4294967295] and count in [1, 64]")
    output = model(seeded_noise(count, metadata["latent_dim"], seed))
    if not torch.isfinite(output).all():
        raise ValueError("Generator output contains non-finite values")
    return images_from_tensor(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=9001)
    parser.add_argument("--count", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model, metadata = load_generator(args.weights)
    args.out.mkdir(parents=True, exist_ok=True)
    images = generate(model, metadata, args.seed, args.count)
    for index, image in enumerate(images, start=1):
        image.save(args.out / f"synthetic_seed{args.seed}_{index:03}.png")
    image_grid(images).save(args.out / f"synthetic_seed{args.seed}_grid.png")


if __name__ == "__main__":
    main()
