import argparse
import csv
import json
import os
import random
from collections import Counter
from pathlib import Path, PurePosixPath
import re

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


from .files import atomic_json, atomic_text, read_json, sha256, text_sha256

PARTITIONS = ("train", "validation", "test")
OFFICIAL_COUNTS = dict(zip(PARTITIONS, (162770, 19867, 19962)))
IMAGE_NAME = re.compile(r"[0-9]{6}\.jpg")


def find_partition_csv(root):
    matches = []
    for folder, directories, filenames in os.walk(root):
        directories[:] = [name for name in directories if name != "img_align_celeba"]
        if "list_eval_partition.csv" in filenames:
            matches.append(Path(folder) / "list_eval_partition.csv")
    if len(matches) != 1 or matches[0].is_symlink():
        raise ValueError(f"Expected one regular CelebA partition CSV, found {matches}")
    return matches[0]


def safe_image_path(name):
    if not isinstance(name, str):
        return False
    path = PurePosixPath(name)
    return (path.as_posix() == name and path.parts[:-1] in
            (("img_align_celeba",), ("img_align_celeba", "img_align_celeba"))
            and IMAGE_NAME.fullmatch(path.name) is not None)


def relative_names(root):
    aligned = root / "img_align_celeba"
    if not aligned.is_dir() or aligned.is_symlink():
        raise ValueError(f"Expected regular aligned-image directory at {aligned}")
    files = {}
    layouts = set()
    for folder, dirs, names in os.walk(aligned):
        path = Path(folder)
        for name in dirs:
            if path != aligned or name != "img_align_celeba" or (path / name).is_symlink():
                raise ValueError(f"Unexpected directory layout: {path / name}")
        for name in names:
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            image = path / name
            relative = image.relative_to(root).as_posix()
            if not safe_image_path(relative):
                raise ValueError(f"Unexpected image path: {relative}")
            if name in files:
                raise ValueError(f"Duplicate image filename: {name}")
            files[name] = relative
            layouts.add(path)
    if not files or len(layouts) != 1:
        raise ValueError("Expected exactly one populated aligned-image directory")
    return files


def partition_rows(partition_csv, files):
    partitions = {name: [] for name in PARTITIONS}
    seen = {}
    with partition_csv.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["image_id", "partition"]:
            raise ValueError("Expected the image_id,partition CSV header")
        for row in reader:
            line = reader.line_num
            filename, part = row["image_id"], row["partition"]
            if None in row or not filename or not IMAGE_NAME.fullmatch(filename):
                raise ValueError(f"Malformed image ID at CSV line {line}: {filename!r}")
            if part not in ("0", "1", "2"):
                raise ValueError(f"Invalid partition ID at CSV line {line}: {part!r}")
            if filename in seen:
                detail = "across partitions" if seen[filename] != part else "within partition"
                raise ValueError(f"Duplicate image ID {filename} {detail} at CSV line {line}")
            if filename not in files:
                raise ValueError(f"Partition lists missing file {filename} (line {line})")
            seen[filename] = part
            partitions[PARTITIONS[int(part)]].append(files[filename])
    if set(seen) != set(files):
        missing = sorted(set(files) - set(seen))
        raise ValueError(f"Image count mismatch: {len(missing)} images have no partition, e.g. {missing[:3]}")
    return {name: sorted(items) for name, items in partitions.items()}


def read_manifest(path):
    manifest = read_json(path)
    partitions = manifest["partitions"]
    if set(partitions) != set(PARTITIONS):
        raise ValueError("Manifest must contain train, validation and test")
    seen = set()
    for partition in PARTITIONS:
        items = partitions[partition]
        if not isinstance(items, list) or not items:
            raise ValueError(f"Empty or invalid {partition} partition")
        for item in items:
            if not safe_image_path(item):
                raise ValueError(f"Unsafe manifest path: {item!r}")
            name = PurePosixPath(item).name
            if name in seen:
                raise ValueError(f"Duplicate filename in manifest: {name}")
            seen.add(name)
        if items != sorted(items):
            raise ValueError(f"Manifest {partition} paths are not in historical order")
    return manifest


def select_subset(manifest, partition, count, seed):
    items = manifest["partitions"][partition]
    if not 0 < count <= len(items):
        raise ValueError(f"Sample count {count} exceeds the available {partition} partition")
    return random.Random(seed).sample(items, count)


def subset_hash(names, trailing_newline=False):
    return text_sha256("\n".join(names) + ("\n" if trailing_newline else ""))


def audit(root, output, source, seed=42, *, expected_counts=OFFICIAL_COUNTS, expected_size=(178, 218)):
    csv_path = find_partition_csv(root.resolve())
    dataset_root = csv_path.parent
    files = relative_names(dataset_root)
    partitions = partition_rows(csv_path, files)
    counts = {name: len(items) for name, items in partitions.items()}
    if not all(counts.values()) or expected_counts is not None and counts != expected_counts:
        raise ValueError(f"Unexpected partition counts: got {counts}, expected {expected_counts}")
    dimensions = {}
    for split in ("train", "validation"):
        inspected = random.Random(seed).sample(partitions[split], min(64, counts[split]))
        sizes = Counter()
        for item in inspected:
            try:
                with Image.open(dataset_root / item) as image:
                    image.load()
                    if image.size != expected_size or image.format != "JPEG":
                        raise ValueError(f"Expected JPEG {expected_size}, got {image.format} {image.size}")
                    sizes[f"{image.width}x{image.height} {image.mode}"] += 1
            except (OSError, ValueError) as exc:
                raise ValueError(f"Invalid {split} image {item}: {exc}") from exc
        dimensions[split] = dict(sizes)
    manifest = output / "dataset_manifest.json"
    # Preserve canonical serialization and key order for deterministic manifest hashing.
    atomic_text(manifest, json.dumps({"source": source, "partitions": partitions}))
    summary = {
        "source": source, "dataset_root": str(dataset_root), "counts": counts,
        "decoded_dimensions": dimensions, "partition_csv_sha256": sha256(csv_path),
        "manifest_sha256": sha256(manifest),
        "transform": "EXIF orientation, RGB, square center crop, bilinear 64x64, float32 [-1, 1]",
    }
    atomic_json(output / "dataset_audit.json", summary)
    return summary


class FaceDataset(Dataset):
    def __init__(self, root, filenames):
        self.root = Path(root)
        self.filenames = filenames

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        path = self.root / self.filenames[index]
        try:
            with Image.open(path) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                side = min(rgb.size)
                left, top = (rgb.width - side) // 2, (rgb.height - side) // 2
                cropped = rgb.crop((left, top, left + side, top + side))
                resized = cropped.resize((64, 64), Image.Resampling.BILINEAR)
                pixels = np.array(resized, dtype=np.float32)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Unable to decode {path}") from exc
        return torch.from_numpy(pixels).permute(2, 0, 1).contiguous().div_(127.5).sub_(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.output, args.source), indent=2))
