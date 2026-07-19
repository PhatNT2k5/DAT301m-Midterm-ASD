"""Reproducible run manifest without invoking mutating Git commands."""

from __future__ import annotations

import json
import platform
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from .config import DATASET_RECORD_IDS, PROJECT_ROOT, write_json_atomic


def resolve_git_commit(project_root: Path = PROJECT_ROOT) -> str | None:
    git_dir = project_root / ".git"
    head_path = git_dir / "HEAD"
    if not head_path.is_file():
        return None
    head = head_path.read_text(encoding="utf-8").strip()
    if not head.startswith("ref: "):
        return head or None
    ref = head[5:].strip()
    loose_ref = git_dir / ref
    if loose_ref.is_file():
        return loose_ref.read_text(encoding="utf-8").strip() or None
    packed_refs = git_dir / "packed-refs"
    if packed_refs.is_file():
        for line in packed_refs.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith(("#", "^")):
                continue
            commit, candidate_ref = line.split(" ", 1)
            if candidate_ref == ref:
                return commit
    return None


def new_manifest(
    environment: Mapping[str, Any],
    checkpoint: Mapping[str, Any] | None = None,
    best_config: Mapping[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    torch_status = environment.get("torch", {})
    return {
        "schema_version": 1,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": resolve_git_commit(),
        "python_version": platform.python_version(),
        "torch_version": torch_status.get("version"),
        "cuda_version": torch_status.get("cuda_version"),
        "gpus": torch_status.get("gpus", []),
        "checkpoint": dict(checkpoint or {}),
        "best_config": dict(best_config or {}),
        "random_seed": int(seed),
        "dataset_record_ids": dict(DATASET_RECORD_IDS),
        "dataset": environment.get("dataset", {}),
        "environment": dict(environment),
        "elapsed_seconds_by_stage": {},
        "stage_status": {},
    }


def save_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    write_json_atomic(path, manifest)


@contextmanager
def timed_stage(
    manifest: dict[str, Any],
    stage: str,
    manifest_path: Path,
) -> Iterator[None]:
    started = time.perf_counter()
    manifest.setdefault("stage_status", {})[stage] = "running"
    save_manifest(manifest_path, manifest)
    try:
        yield
    except BaseException:
        manifest["stage_status"][stage] = "failed"
        manifest.setdefault("elapsed_seconds_by_stage", {})[stage] = round(
            time.perf_counter() - started, 3
        )
        save_manifest(manifest_path, manifest)
        raise
    else:
        manifest["stage_status"][stage] = "complete"
        manifest.setdefault("elapsed_seconds_by_stage", {})[stage] = round(
            time.perf_counter() - started, 3
        )
        save_manifest(manifest_path, manifest)
