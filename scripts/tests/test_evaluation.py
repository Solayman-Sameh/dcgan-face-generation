import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import importlib.util
import math
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from scripts.checkpointing import save_state
from scripts.evaluate import ranked, summarize
from scripts.files import read_json
from scripts.generate import seeded_noise
from scripts.models import Generator
from scripts.quantitative import (
    FAKE_SEED, GALLERY_SEEDS, PROTOCOL, REFERENCE_SHA, activate_reference, evaluate,
    load_candidates, score_model, uint8_images,
)


class MetricDouble:
    """Track the cached reference and clear only fake features."""
    def __init__(self, mode):
        self.mode = mode
        self.real = self.fake = self.resets = 0
        self.counts = []

    def update(self, features, *, real):
        if real:
            self.real += len(features)
        else:
            self.fake += len(features)
        assert not torch.is_grad_enabled()

    def compute(self):
        self.counts.append((self.real, self.fake))
        return ((torch.tensor(0.3), torch.tensor(0.01))
                if self.mode == "kid" else torch.tensor(5.0))

    def reset(self):
        self.resets += 1
        self.fake = 0


class FakeModel(nn.Module):
    def forward(self, noise):
        return noise[:, :1].expand(-1, 3, 64, 64).tanh()


class EvaluationTests(unittest.TestCase):
    def test_conversion_and_seed(self):
        self.assertEqual(uint8_images(torch.tensor([-2., -1., 0., 1., 2.])).tolist(), [0, 0, 128, 255, 255])
        self.assertTrue(seeded_noise(10, 8, FAKE_SEED).equal(seeded_noise(10, 8, FAKE_SEED)))
        self.assertFalse(seeded_noise(10, 8, FAKE_SEED).equal(seeded_noise(10, 8, FAKE_SEED + 1)))

    def test_reset_preserves_real_and_counts_exact_fake_batches(self):
        extractor = nn.Identity().eval()
        fid, kid = MetricDouble("fid"), MetricDouble("kid")
        device = torch.device("cpu")
        reference = [torch.zeros(2, 3, 64, 64), torch.ones(1, 3, 64, 64)]
        self.assertEqual(activate_reference(reference, extractor, fid, kid, device), 3)
        before = torch.get_rng_state()
        for _ in range(2):
            result = score_model(FakeModel(), 1, 5, 2, extractor, fid, kid, device)
            self.assertEqual(result["fid"], 5)
        self.assertEqual(fid.counts, [(3, 5), (3, 5)])
        self.assertEqual(kid.counts, fid.counts)
        self.assertEqual((fid.real, fid.fake, fid.resets), (3, 0, 2))
        self.assertTrue(torch.get_rng_state().equal(before))

    def test_missing_duplicate_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = Generator(4, 4)
            files = []
            for epoch in (9, 4):
                path = root / f"{epoch}.pt"
                files.append(path)
                save_state(path, {"format_version": 1, "kind": "dcgan-generator", "run_id": "test",
                                  "latent_dim": 4, "width": 4, "epoch": epoch, "global_step": epoch * 240,
                                  "stage": "baseline", "state_dict": model.state_dict()})
            self.assertEqual(list(load_candidates(files)), [4, 9])
            with self.assertRaisesRegex(ValueError, "duplicate epoch"):
                load_candidates([files[0], files[0]])
            with self.assertRaises(FileNotFoundError):
                load_candidates([root / "missing.pt"])

    def test_report_schema_and_ranking(self):
        device = torch.device("cpu")
        metrics = nn.Identity(), MetricDouble("fid"), MetricDouble("kid")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            file = root / "source.pt"
            file.write_bytes(b"weights")
            manifest = root / "manifest.json"
            manifest.write_text("{}")
            models = {4: (FakeModel(), {"latent_dim": 1, "run_id": "test", "global_step": 960}, file)}
            with (patch("scripts.quantitative.read_manifest", return_value={}),
                  patch("scripts.quantitative.select_subset", return_value=["fixture"]),
                  patch("scripts.quantitative.subset_hash", return_value=REFERENCE_SHA),
                  patch("scripts.quantitative.metric_stack", return_value=metrics),
                  patch("scripts.quantitative.activate_reference", return_value=3),
                  patch("scripts.quantitative.REAL_COUNT", 3),
                  patch("scripts.quantitative.version", return_value="stub")):
                result = evaluate(models, root, manifest, root, device=device)
            self.assertEqual(result, read_json(root / "fid_kid.json"))
            self.assertEqual(result["protocol_id"], PROTOCOL)
            self.assertEqual((result["real_count"], result["fake_count_per_model"]), (3, 3))
            self.assertEqual(result["checkpoints"]["4"]["global_step"], 960)
            self.assertEqual(metrics[1].counts, [(0, 3)])

        ranked_report = {
            "checkpoints": {
                "4": {"fid": 200.0, "kid_mean": 0.2},
                "8": {"fid": 160.0, "kid_mean": 0.15},
                "9": {"fid": 160.0, "kid_mean": 0.18},
            }
        }
        self.assertEqual(ranked(ranked_report, ["fid", "kid_mean", "epoch"])[0], 8)

    def test_non_finite_metric_rejected(self):
        fid, kid = MetricDouble("fid"), MetricDouble("kid")
        fid.compute = lambda: torch.tensor(math.nan)
        with self.assertRaisesRegex(ValueError, "finite"):
            score_model(FakeModel(), 1, 5, 2, nn.Identity(), fid, kid, torch.device("cpu"))
        self.assertEqual(fid.resets, 1)

    @unittest.skipUnless(all(importlib.util.find_spec(name) is not None for name in
                             ("torchmetrics", "torch_fidelity", "torchvision")),
                         "requires pinned TorchMetrics, torch-fidelity and torchvision")
    def test_real_metrics_cache_reset_without_inception_weights(self):
        from scripts.quantitative import check_dependencies

        frechet, _, kernel = check_dependencies()

        class IdentityFeatures(nn.Identity):
            num_features = 4

        fid = frechet(feature=IdentityFeatures(), reset_real_features=False)
        kid = kernel(feature=IdentityFeatures(), subsets=2, subset_size=4, reset_real_features=False)
        real = torch.randn(8, 4, generator=torch.Generator().manual_seed(42))
        fake = real + 1
        for metric in (fid, kid):
            metric.update(real, real=True)
            metric.update(fake, real=False)
            metric.compute()
            metric.reset()
            metric.update(fake, real=False)
        self.assertEqual(int(fid.real_features_num_samples), len(real))
        self.assertEqual(int(fid.fake_features_num_samples), len(fake))
        self.assertEqual(sum(map(len, kid.real_features)), len(real))
        self.assertEqual(sum(map(len, kid.fake_features)), len(fake))

    def test_single_model_plots_summary_and_gallery(self):
        from PIL import Image

        measured = {
            "protocol_id": PROTOCOL,
            "checkpoints": {
                "4": {"fid": 210.0, "kid_mean": 0.25},
                "8": {"fid": 140.0, "kid_mean": 0.14},
                "9": {"fid": 155.0, "kid_mean": 0.16},
            },
        }
        state = {
            "experiment": {
                "selection_policy": ["fid", "kid_mean", "epoch"],
                "training_images": 30720,
                "target_epochs": 9,
            },
            "signature": {"config": {"lr_g": 0.0002, "lr_d": 0.0001}},
            "metrics": [
                {"epoch": 1, "step": 1, "loss_g": 1.0, "loss_d": 1.0, "d_real": 0.5, "d_fake": 0.5},
                {"epoch": 1, "step": 2, "loss_g": 1.1, "loss_d": 0.9, "d_real": 0.6, "d_fake": 0.4},
            ],
        }
        tile = Image.new("RGB", (12, 12))
        candidates = {int(ep): {seed: tile for seed in GALLERY_SEEDS} for ep in measured["checkpoints"]}
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            best_epoch, _ = summarize(run, state, measured, candidates, {"4": 256, "8": 256, "9": 256})
            self.assertEqual(best_epoch, 8)
            summary = read_json(run / "evaluation/summary.json")
            self.assertEqual(summary["best_epoch"], 8)
            self.assertEqual(summary["best_measured_fid"], 140.0)
            for relative in ("evaluation/matched_galleries.png", "plots/fid_vs_epoch.png",
                             "plots/kid_vs_epoch.png", "plots/training_losses.png",
                             "plots/discriminator_scores.png"):
                with Image.open(run / relative) as image:
                    image.verify()


if __name__ == "__main__":
    unittest.main()
