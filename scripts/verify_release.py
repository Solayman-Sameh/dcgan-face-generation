"""Verify public release integrity (64x64 model, standalone notebook, links, cleanup audit) and optional local archive."""
import argparse
import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate import load_generator

STANDALONE_NOTEBOOK = "notebooks/Sprint04_DCGAN_Kaggle_Standalone.ipynb"
SHIPPED_MODEL = "models/generator_best_fid.pt"
EXPECTED_MODEL_SHA256 = "2e847b713c47265c6ed7cdd8d729b7183ec9503f360e0e1a6bc0828214282560"
OBSOLETE_REF_PATTERN = re.compile(
    r"\b(E1|E2|E3|E3\.1|Generator128|128px|128x128|comparison_report|enhanced_toggle|stability_slider|morph_stability)\b|Bicubic Upscale|Creativity & Expression|Expression Variety",
    re.IGNORECASE,
)

HISTORICAL_NOTEBOOK_SHA256 = {
    "Sprint04_DCGAN_Kaggle_E2_Standalone.ipynb": None,
    "Sprint04_DCGAN_Kaggle_E3_128px.ipynb": "6be6516d34b8a87e7a7cca19c3294a0eb671867ff5f0fd9d0b2e158f172aa53a",
    "Sprint04_DCGAN_Kaggle_E3_1_128px.ipynb": "20ff5de348963db7dd9d48669c2f5db478c127dc89f71ba1449bc23fb99ff6e7",
    "Sprint04_DCGAN_Kaggle_E3_1_Standalone.ipynb": None,
    "Sprint04_DCGAN_Kaggle_Executed_E1.ipynb": "f976384445900e292c7fdfbf443946677b700eef481a5f87b0a74d3fe13f9229",
    "Sprint04_DCGAN_Kaggle_Executed_E2.ipynb": "07fce4dd8c13bcc3779fa9955b737bb2bce10860b432e4ae436798da50b9de2d",
    "Sprint04_DCGAN_Kaggle_Executed_E3_1.ipynb": "8f289dce076284f7eb728992628698587f6ddcf32f679514492ec66909c86755",
    "Sprint04_Face_Generation_DCGAN.ipynb": "4c5a5c058233f84310e654a226b5290228a0237fe27d33e42bcef75d8c3ba60a",
}


def is_gitignored_path(rel_posix: str) -> bool:
    return (
        rel_posix.startswith("archive/")
        or rel_posix.startswith("checkpoints/")
        or rel_posix.endswith(".zip")
        or "/.ipynb_checkpoints/" in f"/{rel_posix}"
    )


def verify_models() -> None:
    manifest = json.loads((ROOT / "models" / "manifest.json").read_text(encoding="utf-8"))
    assert list(manifest.keys()) == ["generator_best_fid.pt"], f"Unexpected manifest keys: {list(manifest)}"
    expected = manifest["generator_best_fid.pt"]
    model_path = ROOT / SHIPPED_MODEL
    raw = model_path.read_bytes()
    assert len(raw) == expected["bytes"], f"Size mismatch for {SHIPPED_MODEL}"
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == expected["sha256"] == EXPECTED_MODEL_SHA256, f"SHA-256 mismatch for {SHIPPED_MODEL}"

    publishable_pts = [
        p.relative_to(ROOT).as_posix()
        for p in sorted(ROOT.rglob("*.pt"))
        if not is_gitignored_path(p.relative_to(ROOT).as_posix())
    ]
    assert publishable_pts == [SHIPPED_MODEL], f"Expected strictly {[SHIPPED_MODEL]}, found {publishable_pts}"

    model, meta = load_generator(model_path)
    assert meta["latent_dim"] == 100 and meta["width"] == 64
    del model


def verify_publication_gitignore_and_links() -> int:
    """Ensure only one standalone notebook is publishable and README has valid public links."""
    gitignore_lines = [line.strip() for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
    for rule in ("archive/", "checkpoints/", "*.zip"):
        assert rule in gitignore_lines, f".gitignore must exclude {rule!r}"

    publishable_notebooks = [
        nb.relative_to(ROOT).as_posix()
        for nb in sorted(ROOT.rglob("*.ipynb"))
        if not is_gitignored_path(nb.relative_to(ROOT).as_posix())
    ]
    assert publishable_notebooks == [STANDALONE_NOTEBOOK], (
        f"Expected strictly {[STANDALONE_NOTEBOOK]} publishable notebook, found {publishable_notebooks}"
    )

    readme = ROOT / "README.md"
    readme_text = readme.read_text(encoding="utf-8")
    link_count = 0
    for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)|\[[^\]]+\]\(([^)]+)\)", readme_text):
        url = target[0] or target[1]
        if url.startswith(("http://", "https://", "#")):
            continue
        resolved = (readme.parent / url).resolve()
        rel = resolved.relative_to(ROOT.resolve()).as_posix()
        assert not is_gitignored_path(rel), f"Public README link targets gitignored artifact: {url}"
        assert resolved.exists(), f"Broken README link: {url} -> {resolved}"
        link_count += 1
    return link_count


def verify_standalone_notebook() -> str:
    nb_dir = ROOT / "notebooks"
    nb_entries = sorted(p.name for p in nb_dir.iterdir() if p.name != ".ipynb_checkpoints")
    assert nb_entries == ["Sprint04_DCGAN_Kaggle_Standalone.ipynb"], (
        f"notebooks/ must contain strictly Sprint04_DCGAN_Kaggle_Standalone.ipynb; found {nb_entries}"
    )

    forbidden = (
        "Sprint04_DCGAN_E2_Kaggle_Source.zip",
        "SOURCE_SHA256SUMS.json",
        "from dcgan",
        "import dcgan",
        "git clone",
        "base64",
    )
    required_snippets = (
        "frozen_discriminator",
        'float("inf")',
        "validate_eval_metrics",
        "mandatory_rel",
        "54a3e5bc05f246d6f1f5a363bce07d9dd71ce2576fd0c5ede1d00f48ddd0b279",
        "b0677c9b221c620f80f2f6c516ec4531bc8066cd542b89de1bbf993dae046b83",
    )

    nb_path = ROOT / STANDALONE_NOTEBOOK
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    codes = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert all(
        cell["execution_count"] is None and not cell["outputs"]
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ), f"Unexecuted state violated in {STANDALONE_NOTEBOOK}"
    full_text = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    for section_num in range(1, 21):
        assert f"## {section_num}." in full_text, f"Missing section {section_num} in {STANDALONE_NOTEBOOK}"
    for token in forbidden:
        assert token not in full_text, f"Forbidden external dependency token {token!r} in {STANDALONE_NOTEBOOK}"
    for snippet in required_snippets:
        assert snippet in full_text, f"Missing required contract snippet {snippet!r} in {STANDALONE_NOTEBOOK}"
    worker_bodies = []
    for index, code in enumerate(codes):
        if code.lstrip().startswith("%%writefile"):
            _, body = code.split("\n", 1)
            worker_bodies.append(body)
            ast.parse(body, filename=f"{STANDALONE_NOTEBOOK} worker cell {index}")
        else:
            py_lines = [line for line in code.splitlines(True) if not line.lstrip().startswith("%%")]
            ast.parse("".join(py_lines), filename=f"{STANDALONE_NOTEBOOK} cell {index}")
    assert len(worker_bodies) == 1, f"Expected 1 %%writefile worker in {STANDALONE_NOTEBOOK}"
    return "1 standalone notebook (20 sections, clean state, zero external deps)"


def verify_single_model_cleanup_audit() -> None:
    """Ensure public code, notebook, configs, and docs contain no obsolete cross-experiment refs."""
    # Preserve authentic recorded JSON provenance matching shipped SHA-256 (results/fid_kid.json, best_checkpoint.json)
    # and binary checkpoints while strictly enforcing clean public source/notebook/config/docs.
    skip_dirs = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", "venv", ".venv", "env", "checkpoints", "archive"}
    audit_suffixes = {".py", ".md", ".ipynb", ".json"}
    preserved_provenance = {"results/fid_kid.json", "results/best_checkpoint.json"}
    violations = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
        rel_dir = Path(dirpath).relative_to(ROOT).as_posix()
        for fn in sorted(filenames):
            rel = fn if rel_dir == "." else f"{rel_dir}/{fn}"
            if rel in preserved_provenance:
                continue
            if Path(fn).suffix.lower() not in audit_suffixes:
                continue
            # Allow test helpers / verifier itself to reference regex patterns checking absence of forbidden terms
            if rel in {"scripts/verify_release.py", "scripts/tests/test_standalone_notebooks.py"}:
                continue
            text = (ROOT / rel).read_text(encoding="utf-8", errors="ignore")
            for i, line in enumerate(text.splitlines(), 1):
                if OBSOLETE_REF_PATTERN.search(line):
                    violations.append(f"{rel}:{i}: {line.strip()[:120]}")
    assert not violations, f"Obsolete experiment/128px references found in public files:\n" + "\n".join(violations)


def verify_public_release() -> str:
    """Verify every published artifact (safe to run both locally and on a fresh Git clone)."""
    verify_models()
    link_count = verify_publication_gitignore_and_links()
    nb_status = verify_standalone_notebook()
    verify_single_model_cleanup_audit()
    return (
        f"[PUBLIC] Verified 64x64 model weights (SHA-256 + load), {link_count} public README links, "
        f"clean single-model audit, and {nb_status}."
    )


def verify_optional_local_archive(*, strict_local: bool = False) -> str:
    """Verify gitignored local archive/ artifacts when present locally (or if strict_local=True)."""
    details = []
    hist_root = ROOT / "archive" / "historical"
    catalog_path = hist_root / "extraction_hashes.json"

    if catalog_path.is_file():
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        e1_nb = hist_root / "Sprint04_DCGAN_Kaggle_Executed_E1.ipynb"
        assert e1_nb.is_file() and hashlib.sha256(e1_nb.read_bytes()).hexdigest() == catalog["original_notebook_sha256"]
        extracted = 1
        for run in ("baseline", "e1"):
            for path, expected in catalog[run].items():
                assert hashlib.sha256((hist_root / run / path).read_bytes()).hexdigest() == expected
                extracted += 1
        details.append(f"{extracted} historical extracted hashes")
    elif strict_local:
        raise AssertionError(f"Missing local historical archive under --strict-local: {catalog_path}")

    hist_nb_dir = hist_root / "notebooks"
    arch_nb_dir = ROOT / "archive" / "notebooks"
    if hist_nb_dir.exists():
        for name, expected in HISTORICAL_NOTEBOOK_SHA256.items():
            if expected is None:
                continue
            digest = hashlib.sha256((hist_nb_dir / name).read_bytes()).hexdigest()
            assert digest == expected, f"SHA-256 mismatch for archive/historical/notebooks/{name}: {digest} != {expected}"
        archived_nb_count = len([p for p in hist_nb_dir.iterdir() if p.is_file()]) + (
            len([p for p in arch_nb_dir.iterdir() if p.is_file()]) if arch_nb_dir.is_dir() else 0
        )
        details.append(f"{archived_nb_count} archived notebooks")
    elif strict_local:
        raise AssertionError(f"Missing local historical notebooks under --strict-local: {hist_nb_dir}")

    arch_model = ROOT / "archive" / "models" / "generator_e3_1_best_fid.pt"
    if arch_model.is_file():
        assert hashlib.sha256(arch_model.read_bytes()).hexdigest() == "1b48749df980f12a4249e73142a59ccf686ccae5bedf024b77fc22b263108bc2"
        details.append("archived 128px weights")
    elif strict_local:
        raise AssertionError(f"Missing archived 128px model under --strict-local: {arch_model}")

    arch_zip = ROOT / "archive" / "release" / "Sprint04_DCGAN_E2_Kaggle_Source.zip"
    if arch_zip.is_file():
        with ZipFile(arch_zip) as archive:
            files = json.loads(archive.read("SOURCE_SHA256SUMS.json"))
            assert len(archive.namelist()) == len(files) + 1
            for path, expected in files.items():
                assert hashlib.sha256(archive.read(path)).hexdigest() == expected
        details.append(f"{len(files)} archived source files")
    elif strict_local:
        raise AssertionError(f"Missing archived source ZIP under --strict-local: {arch_zip}")

    if not details:
        return "[LOCAL ARCHIVE - OPTIONAL] Not present locally (skipped; excluded from Git publication via .gitignore)."
    return "[LOCAL ARCHIVE - OPTIONAL] Verified " + ", ".join(details) + "."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict-local",
        action="store_true",
        help="Require gitignored local archive/ artifacts to exist in addition to public checks.",
    )
    args = parser.parse_args()
    print(verify_public_release())
    print(verify_optional_local_archive(strict_local=args.strict_local))


if __name__ == "__main__":
    main()
