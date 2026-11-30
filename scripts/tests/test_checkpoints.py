import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import argparse
import copy
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.artifacts import export_run, restore_archive
from scripts.checkpointing import load_source, load_state, save_state, validate_state
from scripts.data import audit
from scripts.files import atomic_json, read_json, sha256
from scripts.generate import load_generator
from scripts.train import next_epoch_estimate, run_directory, train
from test_data_models import fixture, write_csv


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.data = cls.root / "data"
        _, rows = fixture(cls.data)
        write_csv(cls.data, rows)
        audit(cls.data, cls.root / "audit", "fixture", expected_counts=None)
        cls.config = cls.root / "cpu.json"
        atomic_json(cls.config, dict(seed=42, latent_dim=8, width=8, global_batch=4, lr_g=0.0002,
                                     lr_d=0.0001, betas=[0.5, 0.999], workers_per_gpu=0,
                                     mixed_precision=True, fixed_count=4, sample_interval=1))
        cls.reference = cls.root / "reference"
        train(cls.args(cls.reference, 2))

    @classmethod
    def args(cls, out, epochs=2, **extras):
        base = dict(config=cls.config, manifest=cls.root / "audit/dataset_manifest.json",
                    dataset_root=cls.data, out=out, stage="baseline", limit=4, epochs=epochs,
                    max_batches=0, expect_gpus=0, seconds=None, margin=1.25, repair=False,
                    resume=None, fork_from=None, contract=None, legacy_sha256=None)
        return argparse.Namespace(**{**base, **extras})

    def setUp(self):
        import shutil
        self.run = self.root / self._testMethodName / "reference"
        shutil.copytree(self.reference, self.run)
        self.last = self.run / "checkpoint_last.pt"
        self.state = load_state(self.last)

    def test_save_restore_and_exact_cpu_continuation(self):
        branch = self.root / "two_sessions"
        train(self.args(branch, 1))
        train(self.args(branch, 2, resume=branch / "checkpoint_last.pt"))
        renewed = load_state(branch / "checkpoint_last.pt")
        self.assertEqual(renewed["global_step"], 2)
        self.assertEqual(renewed["epoch_completed"], 2)
        self.assertEqual(renewed["metrics"], self.state["metrics"])
        for key in ("generator_state_dict", "discriminator_state_dict"):
            self.assertTrue(all(value.equal(renewed[key][name]) for name, value in self.state[key].items()))
        for kind in ("g", "d"):
            key = f"optimizer_{kind}_state_dict"
            self.assertEqual(renewed[key]["param_groups"], self.state[key]["param_groups"])
            for param, slots in renewed[key]["state"].items():
                self.assertTrue(all(value.equal(self.state[key]["state"][param][name]) for name, value in slots.items()))
        for key in ("cpu", "loader"):
            self.assertTrue(renewed["rng_by_rank"][0][key].equal(self.state["rng_by_rank"][0][key]))

    def test_companion_recovery_without_training(self):
        for path in ("metrics.csv", "generator_last.pt", "checkpoint_epoch_0002.pt",
                     "generator_epoch_0001.pt", "samples/epoch_0001.png", "fixed_noise.pt", "environment.json"):
            (self.run / path).unlink()
        atomic_json(self.run / "run_manifest.json", {"status": "running", "completed_epochs": 100})
        digest = sha256(self.last)
        train(self.args(self.run, resume=self.last, repair=True))
        for path in ("metrics.csv", "generator_last.pt", "checkpoint_epoch_0002.pt",
                     "generator_epoch_0001.pt", "samples/epoch_0001.png", "fixed_noise.pt", "environment.json"):
            self.assertTrue((self.run / path).is_file(), path)
        summary = read_json(self.run / "run_manifest.json")
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(summary["completed_epochs"], 2)
        self.assertEqual(summary["global_steps"], 2)
        self.assertEqual(sha256(self.last), digest)
        self.assertEqual(load_generator(self.run / "generator_last.pt")[1]["epoch"], 2)

    def test_unrecoverable_history_and_completed_rerun(self):
        (self.run / "checkpoint_epoch_0001.pt").unlink()
        (self.run / "samples/epoch_0001.png").unlink()
        digest = sha256(self.last)
        train(self.args(self.run, resume=self.last))
        summary = read_json(self.run / "run_manifest.json")
        self.assertEqual(summary["recovery_gaps"], ["checkpoint_epoch_0001.pt"])
        self.assertFalse((self.run / "samples/epoch_0001.png").exists())
        self.assertEqual(digest, sha256(self.last))

    def test_corrupted_committed_checkpoint(self):
        self.last.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "corrupted training checkpoint"):
            train(self.args(self.run, resume=self.last))

    def test_reject_incompatible_configuration_source_and_world(self):
        for key, replacement, error in (
            ("config", {**self.state["signature"]["config"], "lr_d": 0.006}, "Incompatible"),
            ("source_hashes", {"scripts/train.py": "old"}, "Incompatible"),
            ("world_size", 2, "world size"),
        ):
            signature = {**self.state["signature"], key: replacement}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                validate_state(self.state, signature)

    def test_reject_wrong_run_or_occupied_fork(self):
        wrong = self.root / "different"
        with self.assertRaisesRegex(ValueError, "original run ID"):
            load_source(self.last, self.state["signature"], wrong, fork=False)
        with self.assertRaisesRegex(FileExistsError, "new output directory"):
            with run_directory(self.args(self.run, 3, fork_from=self.last), 0):
                self.fail("Occupied fork should be rejected before training")

    def test_explicit_legacy_fork(self):
        state = copy.deepcopy(self.state)
        state["format_version"] = 1
        for key in ("backend", "source_hashes", "training_runtime", "data_runtime"):
            del state["signature"][key]
        for stream in state["rng_by_rank"]:
            del stream["loader"]
        source = self.run / "legacy.pt"
        save_state(source, state)
        child = self.root / "legacy_fork"
        with self.assertRaisesRegex(ValueError, "expected SHA-256"):
            load_source(source, self.state["signature"], child, fork=True)
        train(self.args(child, 3, fork_from=source, legacy_sha256=sha256(source)))
        saved = load_state(child / "checkpoint_last.pt")
        self.assertEqual(saved["parent"]["format_version"], 1)
        self.assertEqual(saved["epoch_completed"], 3)
        self.assertEqual(saved["first_epoch"], 3)

    def test_export_and_restore(self):
        (self.run / "private_real_preview.png").write_bytes(b"not an output")
        output = self.run.parent / "export.zip"
        report = export_run(self.run, output)
        self.assertEqual(report["status"], "complete")
        restored = self.run.parent / "restored" / self.run.name
        restore_archive(output, restored)
        self.assertFalse((restored / "private_real_preview.png").exists())
        self.assertEqual(sha256(self.last), sha256(restored / "checkpoint_last.pt"))
        with self.assertRaises(FileExistsError):
            restore_archive(output, restored)

    def test_wall_budget_cannot_claim_completion(self):
        out = self.root / "timed"
        train(self.args(out, 2, seconds=1e-9))
        manifest = read_json(out / "run_manifest.json")
        self.assertEqual(manifest["status"], "interrupted")
        self.assertEqual(manifest["completed_epochs"], 0)
        self.assertFalse((out / "checkpoint_last.pt").exists())
        rows = [{"cold_start": cold, "training_seconds": seconds}
                for cold, seconds in [(True, 100), (False, 20), (False, 30)]]
        self.assertIsNone(next_epoch_estimate(rows[:2]))
        self.assertEqual(next_epoch_estimate(rows), 25)
