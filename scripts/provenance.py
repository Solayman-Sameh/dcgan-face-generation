"""Hash the active implementation and capture the runtime used for training."""
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

from .files import sha256

ROOT = Path(__file__).resolve().parent.parent
DEPENDENCIES = ("numpy", "Pillow", "matplotlib", "torchmetrics", "torch-fidelity")


def environment(world, backend):
    packages = {}
    for name in DEPENDENCIES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(), "pytorch": str(torch.__version__),
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(world)] if backend == "cuda" else [],
        "packages": packages,
    }


def source_hashes(config, contract=None):
    files = {
        f"scripts/{path.name}": sha256(path)
        for path in sorted((ROOT / "scripts").glob("*.py"))
        if path.is_file()
    }
    files[f"configs/{config.name}"] = sha256(config)
    if contract:
        files[f"configs/{contract.name}"] = sha256(contract)
    return files
