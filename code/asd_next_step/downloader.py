"""Safe, resumable downloader for the DCASE 2025 Task 2 datasets.

The downloader deliberately keeps network transfer, archive verification, safe
extraction, layout normalization, and dataset validation as separate operations.
This makes the large downloads resumable while keeping every filesystem change
scoped to one machine directory at a time.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import tempfile
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Mapping, Sequence

import requests

from .config import (
    DATASET_NAMES,
    DATASET_RECORD_IDS,
    DEVELOPMENT_MACHINES,
    EVALUATION_MACHINES,
)

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - the fallback is for minimal environments
    tqdm = None


ZENODO_API_TEMPLATE = "https://zenodo.org/api/records/{record_id}"
ZENODO_RECORD_TEMPLATE = "https://zenodo.org/records/{record_id}"
LICENSE_NAME = "CC BY-NC-SA 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
DEFAULT_TIMEOUT = (15.0, 120.0)
DEFAULT_RETRIES = 4
DEFAULT_BACKOFF_SECONDS = 1.0
DEFAULT_CHUNK_SIZE = 1024 * 1024
GIB = 1024**3


class DownloaderError(RuntimeError):
    """Base error for downloader failures."""


class LicenseNotAcceptedError(DownloaderError):
    """Raised when a download is requested without explicit license consent."""


class MetadataError(DownloaderError):
    """Raised for malformed or incomplete Zenodo metadata."""


class ArchiveMappingError(DownloaderError):
    """Raised when an archive name cannot be mapped to a dataset target."""


class DownloadError(DownloaderError):
    """Raised when an archive cannot be downloaded completely."""


class ChecksumError(DownloaderError):
    """Raised when a downloaded archive fails checksum validation."""


class UnsafeArchiveError(DownloaderError):
    """Raised when a ZIP member could escape or alter the extraction root."""


class DatasetLayoutError(DownloaderError):
    """Raised when extracted or installed data has an invalid layout."""


class DiskSpaceError(DownloaderError):
    """Raised when available disk space is below the estimated hard minimum."""


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    record_id: str
    directory_name: str
    machines: tuple[str, ...]
    split_counts: Mapping[str, int]

    @property
    def wavs_per_machine(self) -> int:
        return sum(self.split_counts.values())

    @property
    def expected_wav_count(self) -> int:
        return len(self.machines) * self.wavs_per_machine

    @property
    def record_url(self) -> str:
        return ZENODO_RECORD_TEMPLATE.format(record_id=self.record_id)


DATASET_SPECS: dict[str, DatasetSpec] = {
    "development": DatasetSpec(
        key="development",
        record_id=DATASET_RECORD_IDS["development"],
        directory_name=DATASET_NAMES["development"],
        machines=tuple(DEVELOPMENT_MACHINES),
        split_counts={"train": 1000, "test": 200, "supplemental": 100},
    ),
    "additional": DatasetSpec(
        key="additional",
        record_id=DATASET_RECORD_IDS["additional"],
        directory_name=DATASET_NAMES["additional"],
        machines=tuple(EVALUATION_MACHINES),
        split_counts={"train": 1000, "supplemental": 100},
    ),
    "evaluation": DatasetSpec(
        key="evaluation",
        record_id=DATASET_RECORD_IDS["evaluation"],
        directory_name=DATASET_NAMES["evaluation"],
        machines=tuple(EVALUATION_MACHINES),
        split_counts={"test": 200},
    ),
}


@dataclass(frozen=True)
class ArchiveTarget:
    dataset_key: str
    dataset_directory: str
    machine: str
    split_counts: Mapping[str, int]

    def path_below(self, root: Path) -> Path:
        return root / self.dataset_directory / self.machine


@dataclass(frozen=True)
class RemoteArchive:
    record_id: str
    file_name: str
    size: int
    checksum: str
    url: str
    target: ArchiveTarget


@dataclass(frozen=True)
class ValidationResult:
    selected_datasets: tuple[str, ...]
    counts: Mapping[str, int]
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors

    def require_valid(self) -> None:
        if self.errors:
            raise DatasetLayoutError(
                "Dataset validation failed:\n" + "\n".join(f"- {error}" for error in self.errors)
            )


@dataclass(frozen=True)
class DownloadSummary:
    selected_datasets: tuple[str, ...]
    installed_archives: tuple[str, ...]
    skipped_archives: tuple[str, ...]
    verified_archives: tuple[str, ...]
    validation: ValidationResult | None


def _normalise_selected(
    selected: Iterable[str], specs: Mapping[str, DatasetSpec]
) -> tuple[str, ...]:
    keys = tuple(dict.fromkeys(str(key).lower() for key in selected))
    if not keys:
        raise ValueError("At least one dataset must be selected")
    unknown = sorted(set(keys).difference(specs))
    if unknown:
        raise ValueError(f"Unknown dataset selections: {', '.join(unknown)}")
    return keys


def _canonical_machine(machine: str, spec: DatasetSpec) -> str:
    canonical = {name.casefold(): name for name in spec.machines}.get(machine.casefold())
    if canonical is None:
        raise ArchiveMappingError(
            f"Archive names unknown {spec.key} machine {machine!r}; "
            f"expected one of {', '.join(spec.machines)}"
        )
    return canonical


def map_archive_name(
    file_name: str, specs: Mapping[str, DatasetSpec] | None = None
) -> ArchiveTarget:
    """Map an official Zenodo ZIP name to its normalized repository target."""

    specs = DATASET_SPECS if specs is None else specs
    if not file_name or Path(file_name).name != file_name:
        raise ArchiveMappingError(f"Unsafe archive file name: {file_name!r}")

    dev_match = re.fullmatch(r"dev_(?P<machine>.+)\.zip", file_name, re.IGNORECASE)
    eval_match = re.fullmatch(
        r"eval_data_(?P<machine>.+)_(?P<kind>train|test)\.zip",
        file_name,
        re.IGNORECASE,
    )
    if dev_match:
        dataset_key = "development"
        machine = dev_match.group("machine")
    elif eval_match:
        dataset_key = "additional" if eval_match.group("kind").lower() == "train" else "evaluation"
        machine = eval_match.group("machine")
    else:
        raise ArchiveMappingError(f"Unrecognized DCASE Task 2 archive name: {file_name}")

    if dataset_key not in specs:
        raise ArchiveMappingError(f"No dataset specification configured for {dataset_key}")
    spec = specs[dataset_key]
    canonical_machine = _canonical_machine(machine, spec)
    return ArchiveTarget(
        dataset_key=dataset_key,
        dataset_directory=spec.directory_name,
        machine=canonical_machine,
        split_counts=spec.split_counts,
    )


def parse_checksum(value: str) -> tuple[str, str]:
    raw = str(value or "").strip()
    if not raw:
        raise MetadataError("Zenodo file metadata is missing a checksum")
    if ":" in raw:
        algorithm, digest = raw.split(":", 1)
    else:
        algorithm, digest = "md5", raw
    algorithm = algorithm.lower().strip()
    digest = digest.lower().strip()
    try:
        checksum = hashlib.new(algorithm)
    except ValueError as exc:
        raise MetadataError(f"Unsupported checksum algorithm: {algorithm}") from exc
    if not digest or not re.fullmatch(r"[0-9a-f]+", digest):
        raise MetadataError(f"Malformed {algorithm} checksum: {digest!r}")
    expected_length = checksum.digest_size * 2
    if expected_length and len(digest) != expected_length:
        raise MetadataError(
            f"Malformed {algorithm} checksum length: expected {expected_length}, found {len(digest)}"
        )
    return algorithm, digest


def checksum_file(path: Path, algorithm: str = "md5", chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checksum(path: Path, expected: str) -> bool:
    algorithm, digest = parse_checksum(expected)
    return checksum_file(path, algorithm=algorithm) == digest


def parse_record_payload(
    spec: DatasetSpec,
    payload: Mapping[str, Any],
    specs: Mapping[str, DatasetSpec] | None = None,
) -> list[RemoteArchive]:
    """Validate a Zenodo record response and return only required ZIP files."""

    specs = DATASET_SPECS if specs is None else specs
    files = payload.get("files")
    if not isinstance(files, list):
        raise MetadataError(f"Zenodo record {spec.record_id} has no file list")

    archives_by_machine: dict[str, RemoteArchive] = {}
    for entry in files:
        if not isinstance(entry, Mapping):
            continue
        file_name = entry.get("key") or entry.get("filename")
        if not isinstance(file_name, str) or not file_name.lower().endswith(".zip"):
            continue
        try:
            target = map_archive_name(file_name, specs=specs)
        except ArchiveMappingError:
            continue
        if target.dataset_key != spec.key:
            raise MetadataError(
                f"Archive {file_name} maps to {target.dataset_key}, not record {spec.key}"
            )
        links = entry.get("links")
        if not isinstance(links, Mapping):
            raise MetadataError(f"Archive {file_name} has no links mapping")
        url = links.get("content") or links.get("download") or links.get("self")
        if not isinstance(url, str) or not url.startswith(("https://", "http://")):
            raise MetadataError(f"Archive {file_name} has no usable content URL")
        checksum = str(entry.get("checksum") or "")
        parse_checksum(checksum)
        try:
            size = int(entry.get("size"))
        except (TypeError, ValueError) as exc:
            raise MetadataError(f"Archive {file_name} has an invalid size") from exc
        if size < 0:
            raise MetadataError(f"Archive {file_name} has a negative size")
        if target.machine in archives_by_machine:
            raise MetadataError(f"Duplicate archive for {spec.key}/{target.machine}")
        archives_by_machine[target.machine] = RemoteArchive(
            record_id=spec.record_id,
            file_name=file_name,
            size=size,
            checksum=checksum,
            url=url,
            target=target,
        )

    missing = sorted(set(spec.machines).difference(archives_by_machine))
    if missing:
        raise MetadataError(
            f"Zenodo record {spec.record_id} is missing archives for: {', '.join(missing)}"
        )
    return [archives_by_machine[machine] for machine in spec.machines]


def fetch_record_archives(
    spec: DatasetSpec,
    session: Any,
    *,
    specs: Mapping[str, DatasetSpec] | None = None,
    retries: int = DEFAULT_RETRIES,
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
    timeout: tuple[float, float] = DEFAULT_TIMEOUT,
    sleep: Callable[[float], None] = time.sleep,
) -> list[RemoteArchive]:
    """Fetch one record with retry/backoff and validate all expected archives."""

    if retries < 1:
        raise ValueError("retries must be positive")
    url = ZENODO_API_TEMPLATE.format(record_id=spec.record_id)
    last_error: BaseException | None = None
    for attempt in range(retries):
        response = None
        try:
            response = session.get(url, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, Mapping):
                raise MetadataError(f"Zenodo record {spec.record_id} returned non-object JSON")
            return parse_record_payload(spec, payload, specs=specs)
        except MetadataError:
            raise
        except (requests.RequestException, OSError, ValueError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                sleep(backoff_seconds * (2**attempt))
        finally:
            if response is not None and hasattr(response, "close"):
                response.close()
    raise MetadataError(f"Unable to fetch Zenodo record {spec.record_id}: {last_error}") from last_error


def _progress_context(
    *, total: int, initial: int, description: str, enabled: bool
) -> Any:
    if not enabled or tqdm is None:
        return nullcontext(None)
    return tqdm(
        total=total or None,
        initial=initial,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=description,
        leave=True,
    )


def _part_path(destination: Path) -> Path:
    return destination.with_name(destination.name + ".part")


def _valid_content_range(value: str | None, offset: int) -> bool:
    if not value:
        return False
    match = re.match(r"bytes\s+(\d+)-\d+/(?:\d+|\*)$", value.strip(), re.IGNORECASE)
    return bool(match and int(match.group(1)) == offset)


def download_archive(
    archive: RemoteArchive,
    destination: Path,
    session: Any,
    *,
    resume: bool = True,
    retries: int = DEFAULT_RETRIES,
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
    timeout: tuple[float, float] = DEFAULT_TIMEOUT,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    sleep: Callable[[float], None] = time.sleep,
    show_progress: bool = True,
) -> Path:
    """Stream an archive into ``.part``, verify it, then atomically publish it."""

    if retries < 1:
        raise ValueError("retries must be positive")
    destination.parent.mkdir(parents=True, exist_ok=True)
    part_path = _part_path(destination)

    if destination.exists():
        if destination.is_file() and verify_checksum(destination, archive.checksum):
            return destination
        destination.unlink()
    if not resume and part_path.exists():
        part_path.unlink()
    if part_path.exists() and archive.size and part_path.stat().st_size > archive.size:
        part_path.unlink()

    last_error: BaseException | None = None
    for attempt in range(retries):
        response = None
        try:
            offset = part_path.stat().st_size if resume and part_path.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            response = session.get(
                archive.url,
                stream=True,
                headers=headers,
                timeout=timeout,
            )

            if offset and response.status_code == 416:
                if (not archive.size or offset == archive.size) and verify_checksum(
                    part_path, archive.checksum
                ):
                    os.replace(part_path, destination)
                    return destination
                part_path.unlink(missing_ok=True)
                raise DownloadError(
                    f"Server rejected resume offset {offset} for {archive.file_name}"
                )

            response.raise_for_status()
            append = offset > 0 and response.status_code == 206
            if append and not _valid_content_range(response.headers.get("Content-Range"), offset):
                part_path.unlink(missing_ok=True)
                raise DownloadError(
                    f"Invalid Content-Range while resuming {archive.file_name} at byte {offset}"
                )
            if offset and response.status_code == 200:
                append = False
                offset = 0

            mode = "ab" if append else "wb"
            total = archive.size
            with _progress_context(
                total=total,
                initial=offset,
                description=archive.file_name,
                enabled=show_progress,
            ) as progress:
                with part_path.open(mode) as handle:
                    for block in response.iter_content(chunk_size=chunk_size):
                        if not block:
                            continue
                        handle.write(block)
                        if progress is not None:
                            progress.update(len(block))
                    handle.flush()

            actual_size = part_path.stat().st_size
            if archive.size and actual_size != archive.size:
                if actual_size > archive.size:
                    part_path.unlink(missing_ok=True)
                raise DownloadError(
                    f"Incomplete archive {archive.file_name}: expected {archive.size} bytes, "
                    f"found {actual_size}"
                )
            if not verify_checksum(part_path, archive.checksum):
                part_path.unlink(missing_ok=True)
                raise ChecksumError(f"Checksum mismatch for {archive.file_name}; bad file removed")
            os.replace(part_path, destination)
            return destination
        except (requests.RequestException, OSError, DownloadError, ChecksumError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                sleep(backoff_seconds * (2**attempt))
        finally:
            if response is not None and hasattr(response, "close"):
                response.close()
    if isinstance(last_error, ChecksumError):
        raise last_error
    raise DownloadError(f"Unable to download {archive.file_name}: {last_error}") from last_error


def _safe_member_path(destination: Path, member_name: str) -> Path:
    normalized = member_name.replace("\\", "/")
    if not normalized or "\x00" in normalized:
        raise UnsafeArchiveError(f"Unsafe empty or NUL ZIP member: {member_name!r}")
    pure = PurePosixPath(normalized)
    if pure.is_absolute() or ".." in pure.parts:
        raise UnsafeArchiveError(f"ZIP path traversal blocked: {member_name}")
    if pure.parts and pure.parts[0].endswith(":"):
        raise UnsafeArchiveError(f"Windows absolute ZIP path blocked: {member_name}")
    target = (destination / Path(*pure.parts)).resolve()
    root = destination.resolve()
    try:
        common = os.path.commonpath((str(root), str(target)))
    except ValueError as exc:
        raise UnsafeArchiveError(f"ZIP member has an invalid path: {member_name}") from exc
    if common != str(root):
        raise UnsafeArchiveError(f"ZIP path traversal blocked: {member_name}")
    return target


def safe_extract_zip(archive_path: Path, destination: Path) -> None:
    """Extract a ZIP without trusting member paths or symbolic links."""

    destination.mkdir(parents=True, exist_ok=True)
    try:
        archive = zipfile.ZipFile(archive_path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise DatasetLayoutError(f"Invalid ZIP archive {archive_path}: {exc}") from exc
    with archive:
        for info in archive.infolist():
            target = _safe_member_path(destination, info.filename)
            unix_mode = info.external_attr >> 16
            if unix_mode and stat.S_ISLNK(unix_mode):
                raise UnsafeArchiveError(f"Symbolic link ZIP member blocked: {info.filename}")
            if info.flag_bits & 0x1:
                raise UnsafeArchiveError(f"Encrypted ZIP member is not supported: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists():
                raise UnsafeArchiveError(f"Duplicate ZIP target blocked: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info, "r") as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=DEFAULT_CHUNK_SIZE)


def _infer_split(path: Path, extraction_root: Path, allowed: Sequence[str]) -> str:
    relative = path.relative_to(extraction_root)
    lower_parts = {part.casefold() for part in relative.parts[:-1]}
    for split in allowed:
        if split.casefold() in lower_parts:
            return split

    lower_name = path.name.casefold()
    if "train" in allowed and "_train_" in lower_name:
        return "train"
    if "test" in allowed and "_test_" in lower_name:
        return "test"
    supplemental_markers = ("_machine_", "_noise_", "_background_only_")
    if "supplemental" in allowed and any(marker in lower_name for marker in supplemental_markers):
        return "supplemental"
    if len(allowed) == 1:
        return allowed[0]
    raise DatasetLayoutError(
        f"Cannot infer split for extracted WAV {relative}; expected one of {', '.join(allowed)}"
    )


def validate_machine_directory(
    machine_dir: Path, split_counts: Mapping[str, int]
) -> tuple[list[str], dict[str, int]]:
    errors: list[str] = []
    counts: dict[str, int] = {}
    if not machine_dir.is_dir():
        return [f"missing machine directory {machine_dir}"], counts
    for split, expected in split_counts.items():
        split_dir = machine_dir / split
        count = sum(1 for path in split_dir.glob("*.wav") if path.is_file()) if split_dir.is_dir() else 0
        counts[split] = count
        if count != expected:
            errors.append(
                f"{machine_dir.name}/{split}: expected {expected} WAV files, found {count}"
            )
    total = sum(1 for path in machine_dir.rglob("*.wav") if path.is_file())
    expected_total = sum(split_counts.values())
    if total != expected_total:
        errors.append(
            f"{machine_dir.name}: expected {expected_total} total WAV files, found {total}"
        )
    return errors, counts


def normalize_extracted_tree(
    extraction_root: Path,
    normalized_machine_dir: Path,
    target: ArchiveTarget,
) -> None:
    """Flatten an arbitrary official ZIP depth into machine/split/*.wav."""

    allowed_splits = tuple(target.split_counts)
    wav_paths = sorted(
        path
        for path in extraction_root.rglob("*")
        if path.is_file()
        and path.suffix.casefold() == ".wav"
        and "__macosx" not in {part.casefold() for part in path.parts}
        and not path.name.startswith("._")
    )
    if not wav_paths:
        raise DatasetLayoutError(f"No WAV files found after extracting {target.machine}")

    normalized_machine_dir.mkdir(parents=True, exist_ok=False)
    for wav_path in wav_paths:
        split = _infer_split(wav_path, extraction_root, allowed_splits)
        split_dir = normalized_machine_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        output = split_dir / wav_path.name
        if output.exists():
            raise DatasetLayoutError(
                f"Duplicate WAV filename while normalizing {target.machine}: {wav_path.name}"
            )
        shutil.copy2(wav_path, output)

    for csv_path in sorted(extraction_root.rglob("*.csv")):
        if "__macosx" in {part.casefold() for part in csv_path.parts}:
            continue
        output = normalized_machine_dir / csv_path.name
        if output.exists():
            raise DatasetLayoutError(
                f"Duplicate CSV filename while normalizing {target.machine}: {csv_path.name}"
            )
        shutil.copy2(csv_path, output)

    errors, _ = validate_machine_directory(normalized_machine_dir, target.split_counts)
    if errors:
        raise DatasetLayoutError(
            f"Archive for {target.machine} has invalid counts:\n"
            + "\n".join(f"- {error}" for error in errors)
        )


def install_archive(
    archive_path: Path,
    root: Path,
    target: ArchiveTarget,
    *,
    staging_root: Path | None = None,
) -> str:
    """Safely extract, normalize, validate, then atomically install one machine."""

    target_dir = target.path_below(root)
    if target_dir.exists():
        errors, _ = validate_machine_directory(target_dir, target.split_counts)
        if not errors:
            return "skipped"
        raise DatasetLayoutError(
            f"Refusing to overwrite invalid existing target {target_dir}:\n"
            + "\n".join(f"- {error}" for error in errors)
        )

    root.mkdir(parents=True, exist_ok=True)
    staging_root = staging_root or root / ".dcase_download_staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=f"{target.machine}-", dir=staging_root))
    try:
        extraction_root = work_dir / "extracted"
        normalized_machine = work_dir / "normalized" / target.machine
        safe_extract_zip(archive_path, extraction_root)
        normalized_machine.parent.mkdir(parents=True, exist_ok=True)
        normalize_extracted_tree(extraction_root, normalized_machine, target)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        if target_dir.exists():
            raise DatasetLayoutError(f"Target appeared during installation: {target_dir}")
        os.replace(normalized_machine, target_dir)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        try:
            staging_root.rmdir()
        except OSError:
            pass
    return "installed"


def validate_dataset_layout(
    root: Path,
    selected: Iterable[str],
    *,
    specs: Mapping[str, DatasetSpec] | None = None,
) -> ValidationResult:
    """Validate exact machine/split counts for selected datasets only.

    Selecting one dataset provides partial validation. Selecting all configured
    datasets performs the full 9,100 / 8,800 / 1,600 WAV validation.
    """

    specs = DATASET_SPECS if specs is None else specs
    selected_keys = _normalise_selected(selected, specs)
    errors: list[str] = []
    totals: dict[str, int] = {}
    for key in selected_keys:
        spec = specs[key]
        dataset_dir = root / spec.directory_name
        if not dataset_dir.is_dir():
            errors.append(f"missing dataset directory {dataset_dir}")
            totals[key] = 0
            continue
        actual_machines = {
            path.name for path in dataset_dir.iterdir() if path.is_dir() and not path.name.startswith(".")
        }
        missing = sorted(set(spec.machines).difference(actual_machines))
        unexpected = sorted(actual_machines.difference(spec.machines))
        if missing:
            errors.append(f"{spec.directory_name}: missing machines {', '.join(missing)}")
        if unexpected:
            errors.append(f"{spec.directory_name}: unexpected machines {', '.join(unexpected)}")

        dataset_total = 0
        for machine in spec.machines:
            machine_dir = dataset_dir / machine
            machine_errors, counts = validate_machine_directory(machine_dir, spec.split_counts)
            errors.extend(machine_errors)
            dataset_total += sum(counts.values())
        totals[key] = dataset_total
        if dataset_total != spec.expected_wav_count:
            errors.append(
                f"{spec.directory_name}: expected {spec.expected_wav_count} WAV files, "
                f"found {dataset_total}"
            )
    return ValidationResult(selected_keys, totals, tuple(errors))


def _closest_existing_path(path: Path) -> Path:
    candidate = path.resolve()
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate


def check_disk_space(
    path: Path,
    required_bytes: int,
    *,
    recommended_free_bytes: int = 15 * GIB,
) -> int:
    """Fail below the hard estimate and warn below the project recommendation."""

    if required_bytes < 0:
        raise ValueError("required_bytes cannot be negative")
    existing = _closest_existing_path(path)
    free = shutil.disk_usage(existing).free
    if free < required_bytes:
        raise DiskSpaceError(
            f"Insufficient free space near {path}: need at least {required_bytes / GIB:.2f} GiB, "
            f"have {free / GIB:.2f} GiB"
        )
    if free < recommended_free_bytes:
        warnings.warn(
            f"Only {free / GIB:.2f} GiB free near {path}; 15-20 GiB is recommended "
            "for archives, extracted audio, and embedding caches.",
            RuntimeWarning,
            stacklevel=2,
        )
    return free


class DCASEDownloader:
    """Orchestrate metadata lookup, downloads, installation, and validation."""

    def __init__(
        self,
        root: Path,
        download_dir: Path,
        *,
        specs: Mapping[str, DatasetSpec] | None = None,
        session: Any | None = None,
        retries: int = DEFAULT_RETRIES,
        backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
        timeout: tuple[float, float] = DEFAULT_TIMEOUT,
        sleep: Callable[[float], None] = time.sleep,
        show_progress: bool = True,
    ) -> None:
        self.root = Path(root)
        self.download_dir = Path(download_dir)
        self.specs = DATASET_SPECS if specs is None else dict(specs)
        self.session = session or requests.Session()
        self._owns_session = session is None
        self.retries = retries
        self.backoff_seconds = backoff_seconds
        self.timeout = timeout
        self.sleep = sleep
        self.show_progress = show_progress
        headers = getattr(self.session, "headers", None)
        if headers is not None:
            headers.setdefault("User-Agent", "DAT301m-DCASE2025-Task2-Downloader/1.0")

    def close(self) -> None:
        if self._owns_session and hasattr(self.session, "close"):
            self.session.close()

    def __enter__(self) -> "DCASEDownloader":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _fetch_archives(self, selected: Sequence[str]) -> list[RemoteArchive]:
        archives: list[RemoteArchive] = []
        for key in selected:
            archives.extend(
                fetch_record_archives(
                    self.specs[key],
                    self.session,
                    specs=self.specs,
                    retries=self.retries,
                    backoff_seconds=self.backoff_seconds,
                    timeout=self.timeout,
                    sleep=self.sleep,
                )
            )
        return archives

    def _check_space(self, archives: Sequence[RemoteArchive], selected: Sequence[str]) -> None:
        missing = [
            archive
            for archive in archives
            if not archive.target.path_below(self.root).is_dir()
        ]
        archive_bytes = sum(archive.size for archive in missing)
        if archive_bytes == 0:
            return
        recommended = 20 * GIB if set(selected) == set(self.specs) else 15 * GIB
        self.root.mkdir(parents=True, exist_ok=True)
        self.download_dir.mkdir(parents=True, exist_ok=True)
        try:
            same_device = self.root.stat().st_dev == self.download_dir.stat().st_dev
        except OSError:
            same_device = False
        if same_device:
            check_disk_space(
                self.root,
                required_bytes=archive_bytes * 3,
                recommended_free_bytes=recommended,
            )
        else:
            check_disk_space(
                self.download_dir,
                required_bytes=archive_bytes,
                recommended_free_bytes=min(recommended, 15 * GIB),
            )
            check_disk_space(
                self.root,
                required_bytes=archive_bytes * 2,
                recommended_free_bytes=recommended,
            )

    def _verify_only(self, archives: Sequence[RemoteArchive]) -> DownloadSummary:
        verified: list[str] = []
        missing: list[str] = []
        invalid_targets: list[str] = []
        selected = tuple(dict.fromkeys(archive.target.dataset_key for archive in archives))
        for archive in archives:
            target_dir = archive.target.path_below(self.root)
            if target_dir.exists():
                errors, _ = validate_machine_directory(target_dir, archive.target.split_counts)
                if errors:
                    invalid_targets.extend(errors)
                else:
                    verified.append(str(target_dir))
                continue
            archive_path = self.download_dir / archive.file_name
            if not archive_path.is_file():
                missing.append(f"neither installed target nor archive exists for {archive.file_name}")
            elif not verify_checksum(archive_path, archive.checksum):
                archive_path.unlink(missing_ok=True)
                raise ChecksumError(
                    f"Checksum mismatch for existing archive {archive_path}; bad file removed"
                )
            else:
                verified.append(str(archive_path))
        if invalid_targets or missing:
            raise DatasetLayoutError(
                "Verification failed:\n"
                + "\n".join(f"- {message}" for message in invalid_targets + missing)
            )

        installed_for_all = all(
            archive.target.path_below(self.root).is_dir() for archive in archives
        )
        validation = (
            validate_dataset_layout(self.root, selected, specs=self.specs)
            if installed_for_all
            else None
        )
        if validation is not None:
            validation.require_valid()
        return DownloadSummary(selected, (), (), tuple(verified), validation)

    def _process_archive(
        self,
        archive: RemoteArchive,
        *,
        resume: bool,
        keep_archives: bool,
        session: Any | None = None,
    ) -> tuple[str, str]:
        target_dir = archive.target.path_below(self.root)
        if target_dir.exists():
            errors, _ = validate_machine_directory(target_dir, archive.target.split_counts)
            if errors:
                raise DatasetLayoutError(
                    f"Existing target {target_dir} is invalid:\n"
                    + "\n".join(f"- {error}" for error in errors)
                )
            return archive.file_name, "skipped"

        archive_path = self.download_dir / archive.file_name
        download_archive(
            archive,
            archive_path,
            session or self.session,
            resume=resume,
            retries=self.retries,
            backoff_seconds=self.backoff_seconds,
            timeout=self.timeout,
            sleep=self.sleep,
            show_progress=self.show_progress,
        )
        status = install_archive(archive_path, self.root, archive.target)
        if status == "installed" and not keep_archives:
            archive_path.unlink(missing_ok=True)
        return archive.file_name, status

    def run(
        self,
        selected: Iterable[str],
        *,
        accept_license: bool = False,
        resume: bool = False,
        keep_archives: bool = False,
        verify_only: bool = False,
        workers: int = 2,
    ) -> DownloadSummary:
        selected_keys = _normalise_selected(selected, self.specs)
        if workers < 1:
            raise ValueError("workers must be positive")
        if not verify_only and not accept_license:
            raise LicenseNotAcceptedError(
                f"Downloading requires explicit acceptance of {LICENSE_NAME} ({LICENSE_URL})"
            )

        archives = self._fetch_archives(selected_keys)
        if verify_only:
            return self._verify_only(archives)

        self._check_space(archives, selected_keys)
        installed: list[str] = []
        skipped: list[str] = []
        if workers == 1:
            results = [
                self._process_archive(
                    archive,
                    resume=resume,
                    keep_archives=keep_archives,
                )
                for archive in archives
            ]
        else:
            results = []

            def process_in_worker(archive: RemoteArchive) -> tuple[str, str]:
                if not self._owns_session:
                    return self._process_archive(
                        archive,
                        resume=resume,
                        keep_archives=keep_archives,
                    )
                with requests.Session() as worker_session:
                    worker_session.headers.setdefault(
                        "User-Agent", "DAT301m-DCASE2025-Task2-Downloader/1.0"
                    )
                    return self._process_archive(
                        archive,
                        resume=resume,
                        keep_archives=keep_archives,
                        session=worker_session,
                    )

            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        process_in_worker,
                        archive,
                    ): archive.file_name
                    for archive in archives
                }
                for future in as_completed(futures):
                    results.append(future.result())

        for file_name, status in results:
            if status == "installed":
                installed.append(file_name)
            else:
                skipped.append(file_name)
        validation = validate_dataset_layout(self.root, selected_keys, specs=self.specs)
        validation.require_valid()
        return DownloadSummary(
            selected_datasets=selected_keys,
            installed_archives=tuple(sorted(installed)),
            skipped_archives=tuple(sorted(skipped)),
            verified_archives=(),
            validation=validation,
        )


__all__ = [
    "ArchiveMappingError",
    "ArchiveTarget",
    "ChecksumError",
    "DATASET_SPECS",
    "DCASEDownloader",
    "DatasetLayoutError",
    "DatasetSpec",
    "DiskSpaceError",
    "DownloadError",
    "DownloadSummary",
    "DownloaderError",
    "LICENSE_NAME",
    "LICENSE_URL",
    "LicenseNotAcceptedError",
    "MetadataError",
    "RemoteArchive",
    "UnsafeArchiveError",
    "ValidationResult",
    "check_disk_space",
    "checksum_file",
    "download_archive",
    "fetch_record_archives",
    "install_archive",
    "map_archive_name",
    "normalize_extracted_tree",
    "parse_checksum",
    "parse_record_payload",
    "safe_extract_zip",
    "validate_dataset_layout",
    "validate_machine_directory",
    "verify_checksum",
]
