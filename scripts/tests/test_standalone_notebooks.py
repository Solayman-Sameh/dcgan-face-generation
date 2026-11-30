"""Synthetic-data verification tests executing extracted standalone notebook code, app UI helpers, and publication checks."""

from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

from PIL import Image
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate import generate, load_generator

NOTEBOOK = ROOT / "notebooks" / "Sprint04_DCGAN_Kaggle_Standalone.ipynb"

FORBIDDEN_EXTERNAL_TOKENS = (
    "Sprint04_DCGAN_E2_Kaggle_Source.zip",
    "SOURCE_SHA256SUMS.json",
    "from dcgan",
    "import dcgan",
    "git clone",
    "base64",
)
OBSOLETE_REF_PATTERN = re.compile(
    r"\b(E1|E2|E3|E3\.1|Generator128|128px|128x128|comparison_report)\b",
    re.IGNORECASE,
)


def load_notebook(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_writefile_worker(nb: dict) -> tuple[str, str]:
    workers = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if src.lstrip().startswith("%%writefile"):
            first_line, body = src.split("\n", 1)
            filename = Path(first_line.split(None, 1)[1].strip()).name
            workers.append((filename, body))
    if len(workers) != 1:
        raise AssertionError(f"Expected exactly 1 %%writefile worker cell, found {len(workers)}")
    return workers[0]


def extract_section_code(nb: dict, section_prefix: str) -> str:
    cells = nb["cells"]
    for idx, cell in enumerate(cells):
        if cell["cell_type"] == "markdown":
            text = "".join(cell["source"])
            if section_prefix in text:
                for next_idx in range(idx + 1, len(cells)):
                    if cells[next_idx]["cell_type"] == "code":
                        return "".join(cells[next_idx]["source"])
                    if cells[next_idx]["cell_type"] == "markdown":
                        break
    raise AssertionError(f"Could not find code cell under section {section_prefix!r}")


@contextmanager
def isolated_sys_path(extra_dir: Path):
    original_path = list(sys.path)
    root_resolved = ROOT.resolve()
    sys.path = [
        str(extra_dir),
        *[
            entry
            for entry in original_path
            if entry and Path(entry).resolve() != root_resolved
        ],
    ]
    try:
        yield
    finally:
        sys.path = original_path


def load_extracted_worker(nb_path: Path, temp_dir: Path, module_name: str):
    temp_dir.mkdir(parents=True, exist_ok=True)
    nb = load_notebook(nb_path)
    filename, worker_source = extract_writefile_worker(nb)
    worker_file = temp_dir / filename
    worker_file.write_text(worker_source, encoding="utf-8")
    with isolated_sys_path(temp_dir):
        spec = importlib.util.spec_from_file_location(module_name, worker_file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return module, worker_file


def make_synthetic_celeba(root: Path, *, layout: str = "nested", count: int = 8) -> Path:
    img_dir = (
        root / "img_align_celeba" / "img_align_celeba"
        if layout == "nested"
        else root / "img_align_celeba"
    )
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    train_end = max(2, count - 4)
    val_end = max(train_end + 1, count - 2)
    for idx in range(1, count + 1):
        part = 0 if idx <= train_end else 1 if idx <= val_end else 2
        name = f"{idx:06}.jpg"
        Image.new("RGB", (178, 218), (min(255, idx * 17), 90, 140)).save(img_dir / name, format="JPEG")
        rows.append((name, part))
    with (root / "list_eval_partition.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "partition"])
        writer.writerows(rows)
    return root


class StandaloneStructureAndIsolationTests(unittest.TestCase):
    def test_notebook_is_clean_valid_self_contained_and_free_of_obsolete_refs(self):
        nb = load_notebook(NOTEBOOK)
        self.assertEqual(nb["nbformat"], 4)
        codes = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertTrue(all(c["execution_count"] is None and not c["outputs"] for c in codes))
        all_text = "\n".join("".join(c["source"]) for c in nb["cells"])
        for sec_num in range(1, 21):
            self.assertIn(f"## {sec_num}.", all_text)
        for forbidden in FORBIDDEN_EXTERNAL_TOKENS:
            self.assertNotIn(forbidden, all_text)
        self.assertIsNone(OBSOLETE_REF_PATTERN.search(all_text), "Obsolete experiment/128px reference found in notebook")
        for idx, cell in enumerate(codes):
            body = "".join(line for line in cell["source"] if not line.lstrip().startswith("%%"))
            ast.parse(body, filename=f"{NOTEBOOK.name}:cell_{idx}")
        filename, worker_body = extract_writefile_worker(nb)
        self.assertEqual(filename, "dcgan_train.py")
        ast.parse(worker_body, filename=f"{NOTEBOOK.name}:worker")

    def test_extracted_worker_imports_and_executes_help_without_repo_in_pythonpath(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            nb = load_notebook(NOTEBOOK)
            filename, worker_source = extract_writefile_worker(nb)
            worker_file = tmp_path / filename
            worker_file.write_text(worker_source, encoding="utf-8")

            probe = subprocess.run(
                [sys.executable, str(worker_file), "--help"],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("--out", probe.stdout)


class EmbeddedDatasetDiscoveryTests(unittest.TestCase):
    def test_extracted_discovery_and_canonical_hashing_across_mount_layouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            nb = load_notebook(NOTEBOOK)
            section4_code = extract_section_code(nb, "## 4. CelebA Dataset Discovery and Validation")
            fn_defs = section4_code.split("CELEBA_PATH = discover_celeba_root", 1)[0]
            ns: dict[str, object] = {}
            with isolated_sys_path(tmp_path):
                exec(compile(fn_defs, f"{NOTEBOOK.name}:section4", "exec"), ns)

            nested_mount = make_synthetic_celeba(tmp_path / "mount_a" / "celeba-dataset", layout="nested", count=8)
            flat_mount = make_synthetic_celeba(tmp_path / "mount_b" / "custom_celeba", layout="flat", count=8)

            resolved_nested = ns["discover_celeba_root"](tmp_path / "mount_a")
            resolved_flat = ns["discover_celeba_root"](tmp_path / "mount_b")
            self.assertEqual(resolved_nested, nested_mount)
            self.assertEqual(resolved_flat, flat_mount)

            audit_nested = ns["audit_and_partition_celeba"](
                resolved_nested,
                expected_counts={"train": 4, "validation": 2, "test": 2},
                train_subset_size=3,
                eval_count=2,
            )
            audit_flat = ns["audit_and_partition_celeba"](
                resolved_flat,
                expected_counts={"train": 4, "validation": 2, "test": 2},
                train_subset_size=3,
                eval_count=2,
            )
            self.assertEqual(audit_nested["image_layout"], "nested")
            self.assertEqual(audit_flat["image_layout"], "flat")
            self.assertEqual(audit_nested["manifest_sha256"], audit_flat["manifest_sha256"])
            self.assertEqual(audit_nested["training_subset_sha256"], audit_flat["training_subset_sha256"])
            self.assertEqual(audit_nested["validation_reference_sha256"], audit_flat["validation_reference_sha256"])
            self.assertNotEqual(
                ns["subset_hash"](audit_nested["selected_val_canonical"], trailing_newline=False),
                audit_nested["validation_reference_sha256"],
            )
            for phys in audit_flat["selected_train_physical"] + audit_flat["selected_val_physical"]:
                with Image.open(resolved_flat / phys) as im:
                    self.assertEqual(im.size, (178, 218))

    def test_extracted_hashing_matches_official_celeba_digests(self):
        import random
        partitions = {
            "train": [f"img_align_celeba/img_align_celeba/{i:06}.jpg" for i in range(1, 162771)],
            "validation": [f"img_align_celeba/img_align_celeba/{i:06}.jpg" for i in range(162771, 182638)],
            "test": [f"img_align_celeba/img_align_celeba/{i:06}.jpg" for i in range(182638, 202600)],
        }
        manifest_bytes = json.dumps({"source": "jessicali9530/celeba-dataset", "partitions": partitions}).encode("utf-8")
        train_sel = random.Random(42).sample(partitions["train"], 30720)
        val_sel = random.Random(20261119).sample(partitions["validation"], 5000)

        nb = load_notebook(NOTEBOOK)
        sec4 = extract_section_code(nb, "## 4. CelebA Dataset Discovery and Validation").split(
            "CELEBA_PATH = discover_celeba_root", 1,
        )[0]
        ns: dict[str, object] = {}
        exec(compile(sec4, f"{NOTEBOOK.name}:hash_check", "exec"), ns)
        self.assertEqual(
            ns["sha256_bytes"](manifest_bytes),
            "6a3d9121c836e9c6d4e1a73c4208c4cb2338e1fddcafadb4b1bd157395abeeac",
        )
        self.assertEqual(
            ns["subset_hash"](train_sel, trailing_newline=False),
            "54a3e5bc05f246d6f1f5a363bce07d9dd71ce2576fd0c5ede1d00f48ddd0b279",
        )
        self.assertEqual(
            ns["subset_hash"](val_sel, trailing_newline=True),
            "b0677c9b221c620f80f2f6c516ec4531bc8066cd542b89de1bbf993dae046b83",
        )

    def test_extracted_dataset_decodes_physical_paths_on_flat_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            worker, _ = load_extracted_worker(NOTEBOOK, tmp_path / "w", "dcgan_ds_worker")
            flat_root = make_synthetic_celeba(tmp_path / "flat_data", layout="flat", count=4)
            rel_paths = [f"img_align_celeba/{i:06}.jpg" for i in range(1, 5)]

            ds = worker.FaceDataset(flat_root, rel_paths)
            tensor = ds[0]
            self.assertEqual(tensor.shape, (3, 64, 64))
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertTrue((tensor.abs() <= 1).all())


class EmbeddedTrainingStepAndModelParityTests(unittest.TestCase):
    def test_training_step_gradient_verification_and_model_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker, _ = load_extracted_worker(NOTEBOOK, Path(tmp), "dcgan_step_worker")
            torch.manual_seed(42)
            g = worker.Generator(100, 64).apply(worker.initialize)
            d = worker.Discriminator(64).apply(worker.initialize)

            ref = torch.load(ROOT / "models" / "generator_best_fid.pt", map_location="cpu", weights_only=True)
            self.assertEqual(list(g.state_dict().keys()), list(ref["state_dict"].keys()))
            for key, tensor in ref["state_dict"].items():
                self.assertEqual(tuple(g.state_dict()[key].shape), tuple(tensor.shape))

            og = torch.optim.Adam(g.parameters(), lr=0.0002, betas=(0.5, 0.999))
            od = torch.optim.Adam(d.parameters(), lr=0.0001, betas=(0.5, 0.999))
            scaler = torch.amp.GradScaler("cuda", enabled=False, init_scale=1024)
            real = torch.rand(4, 3, 64, 64) * 2 - 1
            z = worker.seeded_noise(4, 100, 42)
            stats = worker.train_step(real, z, g, d, og, od, scaler)
            self.assertEqual(stats.shape, (4,))
            self.assertTrue(torch.isfinite(stats).all())
            self.assertTrue(d.training)

            d_buffers_before = [b.clone() for b in d.buffers()]
            with self.assertRaisesRegex(RuntimeError, "probe"):
                with worker.frozen_discriminator(d) as fd:
                    self.assertFalse(any(m.training for m in fd.modules()))
                    fd(g(z)).sum().backward()
                    raise RuntimeError("probe")
            for b_after, b_before in zip(d.buffers(), d_buffers_before):
                self.assertTrue(b_after.equal(b_before))
            self.assertTrue(d.training)

            probe_lin = nn.Linear(4, 1, bias=False)
            with torch.no_grad():
                probe_lin.weight.fill_(1.0)
            probe_opt = torch.optim.SGD(probe_lin.parameters(), lr=0.1)
            big_loss = (probe_lin(torch.full((1, 4), 10.0))).sum()
            worker.step_adam(big_loss, probe_lin, probe_opt, scaler)
            self.assertAlmostEqual(float(probe_lin.weight[0, 0].item()), 0.0, places=5)

            with self.assertRaisesRegex(FloatingPointError, "Non-finite"):
                worker.step_adam(torch.tensor(float("nan")), probe_lin, probe_opt, scaler)
            probe_opt.zero_grad(set_to_none=True)
            zero_loss = (probe_lin(torch.zeros(1, 4))).sum()
            with self.assertRaisesRegex(FloatingPointError, "Zero gradient norm"):
                worker.step_adam(zero_loss, probe_lin, probe_opt, scaler)


class EmbeddedRecoverySelectionAndExportTests(unittest.TestCase):
    def _build_minimal_eval_run(self, worker, tmp_path: Path, epochs_target: int = 1):
        data_root = make_synthetic_celeba(tmp_path / "celeba", layout="flat", count=16)
        nb = load_notebook(NOTEBOOK)
        sec4 = extract_section_code(nb, "## 4. CelebA Dataset Discovery and Validation").split(
            "CELEBA_PATH = discover_celeba_root", 1
        )[0]
        ns: dict[str, object] = {}
        with isolated_sys_path(tmp_path):
            exec(compile(sec4, "sec4_reg", "exec"), ns)
        audit = ns["audit_and_partition_celeba"](
            data_root, expected_counts={"train": 12, "validation": 2, "test": 2}, train_subset_size=8, eval_count=2
        )
        pre = tmp_path / "preflight"
        pre.mkdir()
        manifest_path = pre / "dataset_manifest.json"
        phys_path = pre / "physical_paths.json"
        cfg_path = pre / "dcgan64.json"
        contract_path = pre / "experiment.json"
        manifest_path.write_text(json.dumps({"source": "synthetic", "partitions": audit["canonical_partitions"]}))
        phys_path.write_text(json.dumps(audit["physical_by_canonical"]))
        cfg_path.write_text(
            json.dumps(
                {
                    "seed": 42, "latent_dim": 100, "width": 64, "global_batch": 4,
                    "lr_g": 0.0002, "lr_d": 0.0001, "betas": [0.5, 0.999],
                    "workers_per_gpu": 0, "mixed_precision": False, "fixed_count": 4, "sample_interval": 1,
                }
            )
        )
        contract_path.write_text(
            json.dumps(
                {
                    "experiment_id": "dcgan64-celeba",
                    "evaluation_epochs": [1],
                    "selection_policy": ["fid", "kid_mean", "epoch"],
                    "training_images": 8,
                    "training_subset_sha256": audit["training_subset_sha256"],
                }
            )
        )
        run_dir = tmp_path / "src" / "dcgan64-celeba"
        args = argparse.Namespace(
            config=cfg_path, manifest=manifest_path, dataset_root=data_root, out=run_dir,
            contract=contract_path, stage="smoke", limit=8, epochs=epochs_target, max_batches=0,
            expect_gpus=0, seconds=None, margin=1.25, resume=None, physical_map=phys_path,
            repair=False, skip_contract_checks=True,
        )
        with worker.run_directory(args, 0):
            worker.run_worker(args, 0, 1, torch.device("cpu"), 0.0, [False])
        latest = worker.load_state(run_dir / "checkpoint_last.pt")
        gp = run_dir / "generator_epoch_0001.pt"
        cp = run_dir / "checkpoint_epoch_0001.pt"
        candidates = {1: (*worker.load_generator_artifact(gp), gp)}
        ckpt_hashes = {"1": hashlib.sha256(cp.read_bytes()).hexdigest()}
        measured = {
            "schema_version": 1,
            "protocol_id": worker.PROTOCOL,
            "checkpoints": {
                "1": {
                    "run_id": run_dir.name,
                    "global_step": latest["global_step"],
                    "sha256": hashlib.sha256(gp.read_bytes()).hexdigest(),
                    "fid": 120.5,
                    "kid_mean": 0.13,
                    "kid_std": 0.01,
                    "seconds": 0.1,
                }
            },
        }
        worker.finalize_evaluation(run_dir, latest, measured, candidates, ckpt_hashes)
        return run_dir, latest, candidates, ckpt_hashes, cfg_path, manifest_path, contract_path, data_root, phys_path

    def test_interrupted_resumed_recovery_summary_and_generate_compat(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            worker, worker_file = load_extracted_worker(NOTEBOOK, tmp_path / "w", "lifecycle_worker")
            data_root = make_synthetic_celeba(tmp_path / "celeba", layout="flat", count=16)

            nb = load_notebook(NOTEBOOK)
            sec4 = extract_section_code(nb, "## 4. CelebA Dataset Discovery and Validation").split(
                "CELEBA_PATH = discover_celeba_root", 1
            )[0]
            ns: dict[str, object] = {}
            with isolated_sys_path(tmp_path):
                exec(compile(sec4, "sec4", "exec"), ns)
            audit = ns["audit_and_partition_celeba"](
                data_root, expected_counts={"train": 12, "validation": 2, "test": 2}, train_subset_size=8, eval_count=2
            )

            pre = tmp_path / "preflight"
            pre.mkdir()
            manifest_path = pre / "dataset_manifest.json"
            phys_path = pre / "physical_paths.json"
            cfg_path = pre / "dcgan64.json"
            contract_path = pre / "experiment.json"
            manifest_path.write_text(json.dumps({"source": "synthetic", "partitions": audit["canonical_partitions"]}))
            phys_path.write_text(json.dumps(audit["physical_by_canonical"]))
            cfg_path.write_text(
                json.dumps(
                    {
                        "seed": 42, "latent_dim": 100, "width": 64, "global_batch": 4,
                        "lr_g": 0.0002, "lr_d": 0.0001, "betas": [0.5, 0.999],
                        "workers_per_gpu": 0, "mixed_precision": False, "fixed_count": 4, "sample_interval": 1,
                    }
                )
            )
            contract_path.write_text(
                json.dumps(
                    {
                        "experiment_id": "dcgan64-celeba",
                        "evaluation_epochs": [1, 2],
                        "selection_policy": ["fid", "kid_mean", "epoch"],
                        "training_images": 8,
                        "training_subset_sha256": audit["training_subset_sha256"],
                    }
                )
            )

            run1 = tmp_path / "run1" / "dcgan64-celeba"
            args1 = argparse.Namespace(
                config=cfg_path, manifest=manifest_path, dataset_root=data_root, out=run1,
                contract=contract_path, stage="smoke", limit=8, epochs=1, max_batches=0,
                expect_gpus=0, seconds=None, margin=1.25, resume=None, physical_map=phys_path,
                repair=False, skip_contract_checks=True,
            )
            with worker.run_directory(args1, 0):
                worker.run_worker(args1, 0, 1, torch.device("cpu"), 0.0, [False])
            self.assertEqual(json.loads((run1 / "run_manifest.json").read_text())["completed_epochs"], 1)

            run2 = tmp_path / "run2" / "dcgan64-celeba"
            staged_mid = worker.stage_resume_dir(run1, run2)
            self.assertIn("checkpoint_last.pt", staged_mid)
            self.assertIn("samples/epoch_0001.png", staged_mid)

            args2 = argparse.Namespace(
                config=cfg_path, manifest=manifest_path, dataset_root=data_root, out=run2,
                contract=contract_path, stage="smoke", limit=8, epochs=2, max_batches=0,
                expect_gpus=0, seconds=None, margin=1.25, resume=run2 / "checkpoint_last.pt",
                physical_map=phys_path, repair=False, skip_contract_checks=True,
            )
            with worker.run_directory(args2, 0):
                worker.run_worker(args2, 0, 1, torch.device("cpu"), 0.0, [False])

            latest = worker.load_state(run2 / "checkpoint_last.pt")
            self.assertEqual(latest["epoch_completed"], 2)

            candidates = {}
            ckpt_hashes = {}
            for ep in (1, 2):
                gp = run2 / f"generator_epoch_{ep:04}.pt"
                cp = run2 / f"checkpoint_epoch_{ep:04}.pt"
                candidates[ep] = (*worker.load_generator_artifact(gp), gp)
                ckpt_hashes[str(ep)] = hashlib.sha256(cp.read_bytes()).hexdigest()
            measured = {
                "schema_version": 1, "protocol_id": worker.PROTOCOL, "checkpoints": {
                    "1": {"run_id": run2.name, "global_step": 2, "sha256": hashlib.sha256(candidates[1][2].read_bytes()).hexdigest(), "fid": 111.0, "kid_mean": 0.12, "kid_std": 0.01, "seconds": 0.1},
                    "2": {"run_id": run2.name, "global_step": 4, "sha256": hashlib.sha256(candidates[2][2].read_bytes()).hexdigest(), "fid": 144.0, "kid_mean": 0.15, "kid_std": 0.01, "seconds": 0.1},
                }
            }
            selection = worker.finalize_evaluation(run2, latest, measured, candidates, ckpt_hashes)
            self.assertEqual(selection["epoch"], 1)
            self.assertTrue((run2 / "evaluation" / "summary.json").is_file())
            summary = json.loads((run2 / "evaluation" / "summary.json").read_text())
            self.assertEqual(summary["best_epoch"], 1)

            run3 = tmp_path / "run3" / "dcgan64-celeba"
            staged_eval = worker.stage_resume_dir(run2, run3)
            for req in (
                "checkpoint_last.pt", "generator_best_fid.pt", "best_checkpoint.json",
                "generator_epoch_0001.pt", "generator_epoch_0002.pt",
                "evaluation/fid_kid.json", "evaluation/summary.json",
                "samples/epoch_0001.png", "samples/epoch_0002.png",
            ):
                self.assertIn(req, staged_eval)
                self.assertTrue((run3 / req).is_file())

            zip_path = tmp_path / "dcgan64_inference.zip"
            worker.export_lightweight_zip(run3, zip_path, worker_script=worker_file)
            with ZipFile(zip_path) as z:
                names = set(z.namelist())
                self.assertIn("generator_best_fid.pt", names)
                self.assertIn("best_checkpoint.json", names)
                self.assertIn("evaluation/summary.json", names)
                self.assertIn("dcgan_train.py", names)
                self.assertIn("SHA256SUMS.json", names)
                self.assertFalse(any(n.startswith("checkpoint_") for n in names))

            gen_model, gen_meta = load_generator(run3 / "generator_best_fid.pt")
            self.assertEqual(gen_meta["format_version"], 1)
            self.assertEqual(gen_meta["epoch"], 1)
            imgs = generate(gen_model, gen_meta, 42, 4)
            self.assertEqual(len(imgs), 4)
            self.assertEqual(imgs[0].size, (64, 64))

    def test_inference_zip_exporter_distinguishes_mandatory_from_optional(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            worker, w_file = load_extracted_worker(NOTEBOOK, tmp_path / "w", "zip_worker")
            run_dir, *_ = self._build_minimal_eval_run(worker, tmp_path)

            (run_dir / "train_subset.txt").unlink()
            res_opt = worker.export_lightweight_zip(run_dir, tmp_path / "no_opt.zip", worker_script=w_file)
            self.assertEqual(res_opt["mandatory_files"], 15)
            self.assertEqual(res_opt["optional_files"], 0)

            with self.assertRaises(FileNotFoundError):
                worker.export_lightweight_zip(run_dir, tmp_path / "bad_w.zip", worker_script=tmp_path / "missing.py")

            (run_dir / "evaluation" / "summary.json").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "summary.json"):
                worker.export_lightweight_zip(run_dir, tmp_path / "incomplete.zip", worker_script=w_file)

    def test_stage_resume_dir_heals_incomplete_copy_and_preserves_newer_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            worker, _ = load_extracted_worker(NOTEBOOK, tmp_path / "w", "stage_worker")
            src_dir, latest, _, _, cfg_path, manifest_path, contract_path, data_root, phys_path = self._build_minimal_eval_run(
                worker, tmp_path
            )
            dst_dir = tmp_path / "dst" / "dcgan64-celeba"
            dst_dir.mkdir(parents=True)
            worker.atomic_copy(src_dir / "checkpoint_last.pt", dst_dir / "checkpoint_last.pt")
            healed = worker.stage_resume_dir(src_dir, dst_dir)
            self.assertIn("evaluation/summary.json", healed)
            self.assertIn("generator_best_fid.pt", healed)
            self.assertTrue((dst_dir / "evaluation" / "fid_kid.json").is_file())
            self.assertEqual(worker.stage_resume_dir(src_dir, dst_dir), [])

            args2 = argparse.Namespace(
                config=cfg_path, manifest=manifest_path, dataset_root=data_root, out=dst_dir,
                contract=contract_path, stage="smoke", limit=8, epochs=2, max_batches=0,
                expect_gpus=0, seconds=None, margin=1.25, resume=dst_dir / "checkpoint_last.pt",
                physical_map=phys_path, repair=False, skip_contract_checks=True,
            )
            with worker.run_directory(args2, 0):
                worker.run_worker(args2, 0, 1, torch.device("cpu"), 0.0, [False])
            self.assertEqual(worker.stage_resume_dir(src_dir, dst_dir), [])
            self.assertEqual(worker.load_state(dst_dir / "checkpoint_last.pt")["epoch_completed"], 2)

    def test_non_finite_metrics_rejected_before_publish_or_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            worker, w_file = load_extracted_worker(NOTEBOOK, tmp_path / "w", "nan_worker")
            run_dir, latest, candidates, ckpt_hashes, *_ = self._build_minimal_eval_run(worker, tmp_path)
            bad_measured = {
                "schema_version": 1,
                "protocol_id": worker.PROTOCOL,
                "checkpoints": {
                    "1": {"run_id": run_dir.name, "global_step": 2, "sha256": "0" * 64, "fid": float("nan"), "kid_mean": 0.1, "kid_std": 0.01}
                },
            }
            for fn in (
                lambda: worker.validate_eval_metrics(bad_measured),
                lambda: worker.ranked_best_checkpoint(bad_measured),
                lambda: worker.finalize_evaluation(tmp_path / "bad_pub", latest, bad_measured, candidates, ckpt_hashes),
            ):
                with self.assertRaisesRegex(ValueError, "Non-finite"):
                    fn()
            self.assertFalse((tmp_path / "bad_pub" / "best_checkpoint.json").exists())

            (run_dir / "best_checkpoint.json").write_text('{"epoch": 1, "fid": NaN, "kid_mean": 0.1, "kid_std": 0.01}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                worker.export_lightweight_zip(run_dir, tmp_path / "bad.zip", worker_script=w_file)
            self.assertFalse((tmp_path / "bad.zip").exists())

    def test_app_portrait_blend_and_gif_export(self):
        import app

        html = app.generate_portrait(42081)
        self.assertIn("Seed #42081", html)
        seed, rand_html = app.surprise_portrait()
        self.assertIn(f"Seed #{seed}", rand_html)
        fa, fb, viewer = app.compute_morph_trajectory(100, 2026)
        self.assertEqual(fa.size, (256, 256))
        self.assertEqual(fb.size, (256, 256))
        self.assertIn("active-morph-frame", viewer)
        gif_path = Path(app.export_looping_gif(100, 2026))
        try:
            self.assertTrue(gif_path.is_file())
            with Image.open(gif_path) as im:
                self.assertEqual(im.format, "GIF")
                self.assertTrue(getattr(im, "is_animated", False))
        finally:
            gif_path.unlink(missing_ok=True)

    def test_final_single_model_organization_cleanup_and_archive_preservation(self):
        nb_entries = sorted(p.name for p in (ROOT / "notebooks").iterdir() if p.name != ".ipynb_checkpoints")
        self.assertEqual(nb_entries, ["Sprint04_DCGAN_Kaggle_Standalone.ipynb"])

        model_entries = sorted(p.name for p in (ROOT / "models").iterdir())
        self.assertEqual(model_entries, ["generator_best_fid.pt", "manifest.json"])
        self.assertEqual(
            hashlib.sha256((ROOT / "models" / "generator_best_fid.pt").read_bytes()).hexdigest(),
            "2e847b713c47265c6ed7cdd8d729b7183ec9503f360e0e1a6bc0828214282560",
        )

        gitignore_lines = [line.strip() for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
        for expected_rule in ("archive/", "checkpoints/", "*.zip"):
            self.assertIn(expected_rule, gitignore_lines)

        def _is_gitignored(rel_posix: str) -> bool:
            return (
                rel_posix.startswith("archive/")
                or rel_posix.startswith("checkpoints/")
                or rel_posix.endswith(".zip")
                or "/.ipynb_checkpoints/" in f"/{rel_posix}"
            )

        publishable_notebooks = [
            p.relative_to(ROOT).as_posix()
            for p in sorted(ROOT.rglob("*.ipynb"))
            if not _is_gitignored(p.relative_to(ROOT).as_posix())
        ]
        self.assertEqual(publishable_notebooks, ["notebooks/Sprint04_DCGAN_Kaggle_Standalone.ipynb"])

        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)|\[[^\]]+\]\(([^)]+)\)", readme):
            url = target[0] or target[1]
            if url.startswith(("http://", "https://", "#")):
                continue
            resolved = (ROOT / url).resolve()
            rel = resolved.relative_to(ROOT.resolve()).as_posix()
            self.assertFalse(_is_gitignored(rel), f"Broken public link to ignored artifact: {url}")
            self.assertTrue(resolved.exists(), f"Missing README link target: {url}")

        # Verify archived artifacts remain preserved locally inside archive/
        arch_model = ROOT / "archive" / "models" / "generator_e3_1_best_fid.pt"
        if arch_model.is_file():
            self.assertEqual(
                hashlib.sha256(arch_model.read_bytes()).hexdigest(),
                "1b48749df980f12a4249e73142a59ccf686ccae5bedf024b77fc22b263108bc2",
            )

    def test_simulated_fresh_git_clone_publish_and_verify(self):
        import os, shutil
        with tempfile.TemporaryDirectory() as tmp:
            clone_dir = Path(tmp) / "fresh_clone"
            for dirpath, dirnames, filenames in os.walk(ROOT):
                rel_dir = Path(dirpath).relative_to(ROOT).as_posix()
                dirnames[:] = sorted(
                    d for d in dirnames
                    if d not in {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", "venv", ".venv", "env", "checkpoints", "archive"}
                )
                for fn in sorted(filenames):
                    rel = fn if rel_dir == "." else f"{rel_dir}/{fn}"
                    if fn.endswith((".pyc", ".pyo", ".pyd", ".log", ".zip")):
                        continue
                    dst = clone_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(Path(dirpath) / fn, dst)

            published_nbs = sorted(p.relative_to(clone_dir).as_posix() for p in clone_dir.rglob("*.ipynb"))
            self.assertEqual(published_nbs, ["notebooks/Sprint04_DCGAN_Kaggle_Standalone.ipynb"])
            published_pts = sorted(p.relative_to(clone_dir).as_posix() for p in clone_dir.rglob("*.pt"))
            self.assertEqual(published_pts, ["models/generator_best_fid.pt"])

            proc = subprocess.run(
                [sys.executable, "scripts/verify_release.py"],
                cwd=clone_dir,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("[PUBLIC]", proc.stdout)
            self.assertIn("[LOCAL ARCHIVE - OPTIONAL] Not present locally", proc.stdout)


if __name__ == "__main__":
    unittest.main()
