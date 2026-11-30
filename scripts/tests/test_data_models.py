import sys
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch import nn

from scripts.data import FaceDataset, audit, read_manifest, select_subset, subset_hash
from scripts.generate import seeded_noise
from scripts.models import Discriminator, Generator, initialize
from scripts.train import frozen_discriminator, train_step

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)


def fixture(root):
    aligned = root / "img_align_celeba" / "img_align_celeba"
    aligned.mkdir(parents=True)
    rows = []
    for index in range(1, 9):
        part = 0 if index <= 4 else 1 if index <= 6 else 2
        name = f"{index:06}.jpg"
        Image.new("RGB", (178, 218), (255, index * 20, 0)).save(aligned / name)
        rows.append((name, part))
    return aligned, rows


def write_csv(root, rows):
    with (root / "list_eval_partition.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "partition"])
        writer.writerows(rows)


class DataTests(unittest.TestCase):
    def setUp(self):
        area = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(area) / "data"
        self.output = Path(area) / "audit"
        self.aligned, self.rows = fixture(self.root)

    def audit(self, rows=None, counts=None):
        write_csv(self.root, self.rows if rows is None else rows)
        return audit(self.root, self.output, "fixture", expected_counts=counts)

    def test_valid_manifest_and_tensor(self):
        summary = self.audit()
        self.assertEqual(summary["counts"], {"train": 4, "validation": 2, "test": 2})
        manifest = read_manifest(self.output / "dataset_manifest.json")
        train = select_subset(manifest, "train", 3, 42)
        self.assertEqual(train, select_subset(manifest, "train", 3, 42))
        self.assertEqual(subset_hash(train), subset_hash(list(train)))
        self.assertFalse(set(train) & set(manifest["partitions"]["validation"]))
        image = FaceDataset(self.root, train)[0]
        self.assertEqual(image.shape, (3, 64, 64))
        self.assertEqual(image.dtype, torch.float32)
        self.assertTrue((image.abs() <= 1).all())

    def test_duplicate_id(self):
        for part in (0, 1):
            with self.subTest(part=part), self.assertRaisesRegex(ValueError, "Duplicate image ID"):
                self.audit(self.rows + [("000001.jpg", part)])

    def test_malformed_partition_and_id(self):
        checks = [(("000001.jpg", part), "Invalid partition ID") for part in (-1, 3, "test", "")]
        checks.extend(((name, 0), "Malformed image ID") for name in ("../000001.jpg", "", "bad.jpg"))
        for row, error in checks:
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, error):
                self.audit([row, *self.rows[1:]])

    def test_missing_extra_and_wrong_counts(self):
        with self.assertRaisesRegex(ValueError, "missing file"):
            self.audit([("999999.jpg", 0), *self.rows[1:]])
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            self.audit(self.rows[1:])
        with self.assertRaisesRegex(ValueError, "Unexpected partition counts"):
            self.audit(counts={"train": 6, "validation": 1, "test": 1})

    def test_duplicate_path_and_layout(self):
        duplicate = self.aligned.parent / "000001.jpg"
        duplicate.write_bytes((self.aligned / "000001.jpg").read_bytes())
        with self.assertRaisesRegex(ValueError, "Duplicate image filename"):
            self.audit()
        duplicate.unlink()
        (self.aligned / "nested").mkdir()
        with self.assertRaisesRegex(ValueError, "Unexpected directory layout"):
            self.audit()

    def test_bad_validation_image(self):
        image = self.aligned / "000005.jpg"
        Image.new("RGB", (20, 20)).save(image)
        with self.assertRaisesRegex(ValueError, "Invalid validation image"):
            self.audit()
        image.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Invalid validation image"):
            self.audit()


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.g = Generator(8, 8).apply(initialize)
        self.d = Discriminator(8).apply(initialize)

    def test_shapes_initialization_and_seeding(self):
        noise = seeded_noise(2, 8, 42)
        self.assertTrue(noise.equal(seeded_noise(2, 8, 42)))
        fake = self.g(noise)
        self.assertEqual(fake.shape, (2, 3, 64, 64))
        self.assertTrue(torch.isfinite(fake).all())
        self.assertEqual(self.d(fake).shape, (2,))
        self.assertAlmostEqual(float(self.g[0].weight.detach().std()), 0.02, places=3)
        self.assertTrue(self.g[1].bias.detach().eq(0).all())

    def test_frozen_gradient_and_restoration(self):
        self.d[3].eval()
        parameters = list(self.d.parameters())
        parameters[0].requires_grad_(False)
        mode = [module.training for module in self.d.modules()]
        flags = [parameter.requires_grad for parameter in parameters]
        buffers = [value.clone() for value in self.d.buffers()]
        out = self.g(seeded_noise(2, 8, 42))
        with self.assertRaisesRegex(RuntimeError, "deliberate"):
            with frozen_discriminator(self.d) as model:
                self.assertFalse(any(layer.training for layer in model.modules()))
                self.assertFalse(any(parameter.requires_grad for parameter in parameters))
                model(out).sum().backward()
                raise RuntimeError("deliberate")
        self.assertTrue(all(value.equal(expected) for value, expected in zip(self.d.buffers(), buffers)))
        self.assertTrue(all(parameter.grad is None for parameter in parameters))
        self.assertTrue(any(parameter.grad.abs().sum() > 0 for parameter in self.g.parameters()))
        self.assertEqual([module.training for module in self.d.modules()], mode)
        self.assertEqual([parameter.requires_grad for parameter in parameters], flags)

    def test_step_determinism_and_bn_restoration(self):
        import copy
        old_g, old_d = copy.deepcopy(self.g), copy.deepcopy(self.d)
        real = torch.rand(2, 3, 64, 64, generator=torch.Generator().manual_seed(11)) * 2 - 1
        noise = seeded_noise(2, 8, 5)
        results = []
        for g, d in ((old_g, old_d), (self.g, self.d)):
            opt_g = torch.optim.Adam(g.parameters(), lr=0.0002, betas=(0.5, 0.999))
            opt_d = torch.optim.Adam(d.parameters(), lr=0.0001, betas=(0.5, 0.999))
            scaler = torch.amp.GradScaler("cuda", enabled=False, init_scale=1024)
            result = train_step(real, noise, g, d, opt_g, opt_d, scaler)
            self.assertTrue(torch.isfinite(result).all())
            self.assertEqual(scaler.state_dict(), {})
            self.assertTrue(all(v["step"] == 1 for opt in (opt_g, opt_d) for v in opt.state.values()))
            self.assertTrue(d.training)
            results.append(result)
        self.assertTrue(results[0].equal(results[1]))
        for old, new in ((old_g, self.g), (old_d, self.d)):
            self.assertTrue(all(old.state_dict()[name].equal(value) for name, value in new.state_dict().items()))
