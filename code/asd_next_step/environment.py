"""Read-only environment diagnostics for the PANNs next-step pipeline."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import platform
import sys
from pathlib import Path
from typing import Any

from .config import DATASETS_ROOT, PANN_CHECKPOINT_PATH


PACKAGE_IMPORTS = {
    "torch": "torch",
    "torchaudio": "torchaudio",
    "numpy": "numpy",
    "pandas": "pandas",
    "scikit-learn": "sklearn",
    "scipy": "scipy",
    "librosa": "librosa",
    "soundfile": "soundfile",
    "tqdm": "tqdm",
    "requests": "requests",
    "matplotlib": "matplotlib",
    "PyYAML": "yaml",
    "psutil": "psutil",
    "pytest": "pytest",
}

DATASET_DIRECTORIES = {
    "development": "Development dataset",
    "additional": "Additional training dataset",
    "evaluation": "Evaluation dataset",
}


def _package_status(distribution: str, import_name: str) -> dict[str, Any]:
    available = importlib.util.find_spec(import_name) is not None
    version: str | None = None
    if available:
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            try:
                version = importlib.metadata.version(import_name)
            except importlib.metadata.PackageNotFoundError:
                version = "unknown"
    return {"available": available, "version": version}


def _torch_status() -> dict[str, Any]:
    status: dict[str, Any] = {
        "available": False,
        "version": None,
        "cuda_available": False,
        "cuda_version": None,
        "cudnn_version": None,
        "gpus": [],
    }
    try:
        import torch
    except Exception as exc:
        status["import_error"] = f"{type(exc).__name__}: {exc}"
        return status

    status.update(
        {
            "available": True,
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
        }
    )
    if status["cuda_available"]:
        try:
            for index in range(torch.cuda.device_count()):
                properties = torch.cuda.get_device_properties(index)
                status["gpus"].append(
                    {
                        "index": index,
                        "name": properties.name,
                        "vram_bytes": int(properties.total_memory),
                        "vram_gib": round(properties.total_memory / 2**30, 3),
                        "compute_capability": f"{properties.major}.{properties.minor}",
                    }
                )
        except Exception as exc:
            status["gpu_query_error"] = f"{type(exc).__name__}: {exc}"
    return status


def _memory_status() -> dict[str, Any]:
    try:
        import psutil
    except ImportError:
        return {"available": False}
    memory = psutil.virtual_memory()
    return {
        "available": True,
        "total_bytes": int(memory.total),
        "available_bytes": int(memory.available),
        "total_gib": round(memory.total / 2**30, 3),
        "available_gib": round(memory.available / 2**30, 3),
    }


def _dataset_status(root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"root": str(root.resolve()), "exists": root.is_dir(), "splits": {}}
    total = 0
    for key, directory_name in DATASET_DIRECTORIES.items():
        directory = root / directory_name
        count = sum(1 for _ in directory.rglob("*.wav")) if directory.is_dir() else 0
        result["splits"][key] = {
            "path": str(directory),
            "exists": directory.is_dir(),
            "wav_count": count,
        }
        total += count
    result["total_wav_count"] = total
    return result


def _checkpoint_status(path: Path, verify: bool) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(path.resolve()),
        "exists": path.is_file(),
        "verified": False,
    }
    if not path.is_file():
        return result
    result["size"] = int(path.stat().st_size)
    metadata_path = path.with_suffix(path.suffix + ".metadata.json")
    if metadata_path.is_file():
        try:
            result["metadata"] = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            result["metadata_error"] = f"{type(exc).__name__}: {exc}"
    if verify:
        try:
            from .panns_model import CheckpointManager

            metadata = CheckpointManager(path).verify()
            result["verified"] = True
            result["metadata"] = metadata.to_dict()
        except Exception as exc:
            result["verification_error"] = f"{type(exc).__name__}: {exc}"
    return result


def collect_environment(
    dataset_root: str | Path = DATASETS_ROOT,
    checkpoint_path: str | Path = PANN_CHECKPOINT_PATH,
    verify_checkpoint: bool = False,
) -> dict[str, Any]:
    """Collect JSON-serializable diagnostics without mutating the environment."""

    packages = {
        distribution: _package_status(distribution, import_name)
        for distribution, import_name in PACKAGE_IMPORTS.items()
    }
    return {
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "torch": _torch_status(),
        "packages": packages,
        "memory": _memory_status(),
        "dataset": _dataset_status(Path(dataset_root)),
        "checkpoint": _checkpoint_status(Path(checkpoint_path), verify_checkpoint),
    }


check_environment = collect_environment


def format_environment_report(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True, default=str)

