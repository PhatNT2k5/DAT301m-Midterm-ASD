from __future__ import annotations

import hashlib
import io
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from asd_next_step.downloader import (  # noqa: E402
    ArchiveMappingError,
    ArchiveTarget,
    ChecksumError,
    DATASET_SPECS,
    DCASEDownloader,
    DatasetLayoutError,
    DatasetSpec,
    DiskSpaceError,
    LicenseNotAcceptedError,
    MetadataError,
    RemoteArchive,
    UnsafeArchiveError,
    check_disk_space,
    download_archive,
    fetch_record_archives,
    install_archive,
    map_archive_name,
    parse_checksum,
    parse_record_payload,
    safe_extract_zip,
    validate_dataset_layout,
)
from download_dcase2025_task2 import build_parser  # noqa: E402


class FakeResponse:
    def __init__(
        self,
        *,
        body: bytes = b"",
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        json_data: Any = None,
    ) -> None:
        self.body = body
        self.status_code = status_code
        self.headers = headers or {}
        self.json_data = json_data
        self.closed = False

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self.json_data

    def iter_content(self, chunk_size: int) -> Any:
        for start in range(0, len(self.body), max(1, chunk_size)):
            yield self.body[start : start + chunk_size]

    def close(self) -> None:
        self.closed = True


class FakeSession:
    def __init__(self, routes: dict[str, list[Any]]) -> None:
        self.routes = {url: list(values) for url, values in routes.items()}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.headers: dict[str, str] = {}

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append((url, kwargs))
        if url not in self.routes or not self.routes[url]:
            raise AssertionError(f"Unexpected network request: {url}")
        result = self.routes[url].pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


def _md5(payload: bytes) -> str:
    return hashlib.md5(payload).hexdigest()


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, payload in entries.items():
            archive.writestr(name, payload)
    return buffer.getvalue()


def _small_specs() -> dict[str, DatasetSpec]:
    return {
        "development": DatasetSpec(
            key="development",
            record_id="15097779",
            directory_name="Development dataset",
            machines=("fan",),
            split_counts={"train": 1, "test": 1, "supplemental": 1},
        ),
        "evaluation": DatasetSpec(
            key="evaluation",
            record_id="15519362",
            directory_name="Evaluation dataset",
            machines=("AutoTrash",),
            split_counts={"test": 1},
        ),
    }


def _create_machine(root: Path, spec: DatasetSpec, machine: str) -> None:
    machine_dir = root / spec.directory_name / machine
    for split, count in spec.split_counts.items():
        split_dir = machine_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            (split_dir / f"section_00_{split}_{index:04d}.wav").write_bytes(b"wav")


def test_official_records_counts_and_archive_mapping() -> None:
    assert DATASET_SPECS["development"].record_id == "15097779"
    assert DATASET_SPECS["additional"].record_id == "15392814"
    assert DATASET_SPECS["evaluation"].record_id == "15519362"
    assert DATASET_SPECS["development"].expected_wav_count == 9_100
    assert DATASET_SPECS["additional"].expected_wav_count == 8_800
    assert DATASET_SPECS["evaluation"].expected_wav_count == 1_600

    development = map_archive_name("dev_bearing.zip")
    additional = map_archive_name("eval_data_AutoTrash_train.zip")
    evaluation = map_archive_name("eval_data_AutoTrash_test.zip")
    assert (development.dataset_key, development.machine) == ("development", "bearing")
    assert (additional.dataset_key, additional.machine) == ("additional", "AutoTrash")
    assert (evaluation.dataset_key, evaluation.machine) == ("evaluation", "AutoTrash")

    with pytest.raises(ArchiveMappingError):
        map_archive_name("../dev_fan.zip")
    with pytest.raises(ArchiveMappingError):
        map_archive_name("unrelated.zip")


def test_parse_record_payload_requires_every_machine() -> None:
    spec = _small_specs()["development"]
    payload = {
        "files": [
            {
                "key": "dev_fan.zip",
                "size": 12,
                "checksum": "md5:" + "0" * 32,
                "links": {"content": "https://files.invalid/dev_fan.zip"},
            }
        ]
    }
    archives = parse_record_payload(spec, payload, specs={"development": spec})
    assert len(archives) == 1
    assert archives[0].target.machine == "fan"

    missing_spec = DatasetSpec(
        key="development",
        record_id="15097779",
        directory_name="Development dataset",
        machines=("fan", "bearing"),
        split_counts=spec.split_counts,
    )
    with pytest.raises(MetadataError, match="missing archives"):
        parse_record_payload(
            missing_spec,
            payload,
            specs={"development": missing_spec},
        )


def test_checksum_metadata_requires_a_complete_md5_digest() -> None:
    assert parse_checksum("md5:" + "a" * 32) == ("md5", "a" * 32)
    with pytest.raises(MetadataError, match="checksum length"):
        parse_checksum("md5:abc")


def test_metadata_fetch_retries_with_exponential_backoff() -> None:
    spec = _small_specs()["development"]
    api_url = "https://zenodo.org/api/records/15097779"
    payload = {
        "files": [
            {
                "key": "dev_fan.zip",
                "size": 1,
                "checksum": "md5:" + _md5(b"x"),
                "links": {"content": "https://files.invalid/dev_fan.zip"},
            }
        ]
    }
    session = FakeSession(
        {
            api_url: [
                requests.ConnectionError("temporary"),
                FakeResponse(json_data=payload),
            ]
        }
    )
    delays: list[float] = []
    result = fetch_record_archives(
        spec,
        session,
        specs={"development": spec},
        retries=2,
        backoff_seconds=0.25,
        sleep=delays.append,
    )
    assert [archive.file_name for archive in result] == ["dev_fan.zip"]
    assert delays == [0.25]


def test_download_resumes_part_file_with_http_range(tmp_path: Path) -> None:
    payload = b"abcdef"
    destination = tmp_path / "dev_fan.zip"
    part = tmp_path / "dev_fan.zip.part"
    part.write_bytes(payload[:3])
    target = ArchiveTarget(
        "development", "Development dataset", "fan", {"train": 1}
    )
    remote = RemoteArchive(
        record_id="15097779",
        file_name=destination.name,
        size=len(payload),
        checksum="md5:" + _md5(payload),
        url="https://files.invalid/dev_fan.zip",
        target=target,
    )
    session = FakeSession(
        {
            remote.url: [
                FakeResponse(
                    body=payload[3:],
                    status_code=206,
                    headers={"Content-Range": "bytes 3-5/6"},
                )
            ]
        }
    )
    result = download_archive(
        remote,
        destination,
        session,
        resume=True,
        retries=1,
        show_progress=False,
    )
    assert result.read_bytes() == payload
    assert not part.exists()
    assert session.calls[0][1]["headers"] == {"Range": "bytes=3-"}


def test_range_ignored_restarts_instead_of_appending(tmp_path: Path) -> None:
    payload = b"complete"
    destination = tmp_path / "dev_fan.zip"
    (tmp_path / "dev_fan.zip.part").write_bytes(b"stale-prefix")
    remote = RemoteArchive(
        "15097779",
        destination.name,
        len(payload),
        "md5:" + _md5(payload),
        "https://files.invalid/dev_fan.zip",
        ArchiveTarget("development", "Development dataset", "fan", {"train": 1}),
    )
    session = FakeSession({remote.url: [FakeResponse(body=payload, status_code=200)]})
    download_archive(
        remote,
        destination,
        session,
        resume=True,
        retries=1,
        show_progress=False,
    )
    assert destination.read_bytes() == payload


def test_bad_checksum_removes_part_file(tmp_path: Path) -> None:
    payload = b"corrupt"
    destination = tmp_path / "dev_fan.zip"
    remote = RemoteArchive(
        "15097779",
        destination.name,
        len(payload),
        "md5:" + _md5(b"expected"),
        "https://files.invalid/dev_fan.zip",
        ArchiveTarget("development", "Development dataset", "fan", {"train": 1}),
    )
    session = FakeSession({remote.url: [FakeResponse(body=payload)]})
    with pytest.raises(ChecksumError):
        download_archive(
            remote,
            destination,
            session,
            retries=1,
            show_progress=False,
        )
    assert not destination.exists()
    assert not (tmp_path / "dev_fan.zip.part").exists()


def test_safe_zip_blocks_path_traversal(tmp_path: Path) -> None:
    archive_path = tmp_path / "unsafe.zip"
    archive_path.write_bytes(_zip_bytes({"../escape.wav": b"bad"}))
    destination = tmp_path / "extract"
    with pytest.raises(UnsafeArchiveError, match="traversal"):
        safe_extract_zip(archive_path, destination)
    assert not (tmp_path / "escape.wav").exists()


def test_install_normalizes_nested_layout_and_is_idempotent(tmp_path: Path) -> None:
    archive_path = tmp_path / "dev_fan.zip"
    archive_path.write_bytes(
        _zip_bytes(
            {
                "deep/dev_data/raw/fan/train/section_00_source_train_normal_0001.wav": b"a",
                "deep/dev_data/raw/fan/test/section_00_source_test_normal_0001.wav": b"b",
                "deep/dev_data/raw/fan/supplemental/section_00_noise_source_0001.wav": b"c",
                "deep/dev_data/raw/fan/attributes_00.csv": b"filename,attribute\n",
            }
        )
    )
    target = ArchiveTarget(
        "development",
        "Development dataset",
        "fan",
        {"train": 1, "test": 1, "supplemental": 1},
    )
    root = tmp_path / "Datasets"
    assert install_archive(archive_path, root, target) == "installed"
    machine_dir = root / "Development dataset" / "fan"
    assert len(list((machine_dir / "train").glob("*.wav"))) == 1
    assert len(list((machine_dir / "test").glob("*.wav"))) == 1
    assert len(list((machine_dir / "supplemental").glob("*.wav"))) == 1
    assert (machine_dir / "attributes_00.csv").is_file()
    assert not (root / ".dcase_download_staging").exists()
    assert install_archive(archive_path, root, target) == "skipped"


def test_install_refuses_to_overwrite_invalid_existing_target(tmp_path: Path) -> None:
    archive_path = tmp_path / "dev_fan.zip"
    archive_path.write_bytes(_zip_bytes({"fan/train/a.wav": b"a"}))
    target = ArchiveTarget(
        "development", "Development dataset", "fan", {"train": 1}
    )
    target_dir = target.path_below(tmp_path / "Datasets")
    target_dir.mkdir(parents=True)
    with pytest.raises(DatasetLayoutError, match="Refusing to overwrite"):
        install_archive(archive_path, tmp_path / "Datasets", target)


def test_partial_and_full_layout_validation(tmp_path: Path) -> None:
    specs = _small_specs()
    root = tmp_path / "Datasets"
    _create_machine(root, specs["development"], "fan")

    partial = validate_dataset_layout(root, ["development"], specs=specs)
    assert partial.ok
    assert partial.counts == {"development": 3}

    full = validate_dataset_layout(root, ["development", "evaluation"], specs=specs)
    assert not full.ok
    assert full.counts["evaluation"] == 0
    assert any("Evaluation dataset" in error for error in full.errors)


def test_license_guard_runs_before_any_network_request(tmp_path: Path) -> None:
    spec = _small_specs()["development"]
    session = FakeSession({})
    downloader = DCASEDownloader(
        tmp_path / "Datasets",
        tmp_path / "downloads",
        specs={"development": spec},
        session=session,
        show_progress=False,
    )
    with pytest.raises(LicenseNotAcceptedError):
        downloader.run(["development"], accept_license=False, workers=1)
    assert session.calls == []


def test_mocked_end_to_end_download_extract_validate_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _small_specs()["development"]
    specs = {"development": spec}
    zip_payload = _zip_bytes(
        {
            "arbitrary/depth/fan/train/section_00_source_train_normal_0001.wav": b"a",
            "arbitrary/depth/fan/test/section_00_source_test_normal_0001.wav": b"b",
            "arbitrary/depth/fan/supplemental/section_00_noise_source_0001.wav": b"c",
        }
    )
    api_url = "https://zenodo.org/api/records/15097779"
    content_url = "https://files.invalid/dev_fan.zip"
    metadata = {
        "files": [
            {
                "key": "dev_fan.zip",
                "size": len(zip_payload),
                "checksum": "md5:" + _md5(zip_payload),
                "links": {"content": content_url},
            }
        ]
    }
    session = FakeSession(
        {
            api_url: [FakeResponse(json_data=metadata)],
            content_url: [FakeResponse(body=zip_payload)],
        }
    )
    downloader = DCASEDownloader(
        tmp_path / "Datasets",
        tmp_path / "downloads",
        specs=specs,
        session=session,
        sleep=lambda _delay: None,
        show_progress=False,
    )
    monkeypatch.setattr(downloader, "_check_space", lambda _archives, _selected: None)
    summary = downloader.run(
        ["development"],
        accept_license=True,
        resume=True,
        keep_archives=False,
        workers=1,
    )
    assert summary.installed_archives == ("dev_fan.zip",)
    assert summary.validation is not None and summary.validation.ok
    assert summary.validation.counts == {"development": 3}
    assert not (tmp_path / "downloads" / "dev_fan.zip").exists()
    assert len(session.calls) == 2


def test_verify_only_accepts_valid_archive_without_extracting(tmp_path: Path) -> None:
    spec = _small_specs()["development"]
    specs = {"development": spec}
    payload = b"verified archive bytes"
    api_url = "https://zenodo.org/api/records/15097779"
    content_url = "https://files.invalid/dev_fan.zip"
    metadata = {
        "files": [
            {
                "key": "dev_fan.zip",
                "size": len(payload),
                "checksum": "md5:" + _md5(payload),
                "links": {"content": content_url},
            }
        ]
    }
    download_dir = tmp_path / "downloads"
    download_dir.mkdir()
    (download_dir / "dev_fan.zip").write_bytes(payload)
    session = FakeSession({api_url: [FakeResponse(json_data=metadata)]})
    downloader = DCASEDownloader(
        tmp_path / "Datasets",
        download_dir,
        specs=specs,
        session=session,
        show_progress=False,
    )
    summary = downloader.run(
        ["development"],
        verify_only=True,
        accept_license=False,
        workers=1,
    )
    assert summary.validation is None
    assert summary.verified_archives == (str(download_dir / "dev_fan.zip"),)
    assert not (tmp_path / "Datasets").exists()


def test_verify_only_removes_an_existing_archive_with_bad_checksum(tmp_path: Path) -> None:
    spec = _small_specs()["development"]
    specs = {"development": spec}
    api_url = "https://zenodo.org/api/records/15097779"
    content_url = "https://files.invalid/dev_fan.zip"
    metadata = {
        "files": [
            {
                "key": "dev_fan.zip",
                "size": 4,
                "checksum": "md5:" + _md5(b"good"),
                "links": {"content": content_url},
            }
        ]
    }
    download_dir = tmp_path / "downloads"
    download_dir.mkdir()
    archive_path = download_dir / "dev_fan.zip"
    archive_path.write_bytes(b"bad!")
    session = FakeSession({api_url: [FakeResponse(json_data=metadata)]})
    downloader = DCASEDownloader(
        tmp_path / "Datasets",
        download_dir,
        specs=specs,
        session=session,
        show_progress=False,
    )
    with pytest.raises(ChecksumError, match="bad file removed"):
        downloader.run(["development"], verify_only=True, workers=1)
    assert not archive_path.exists()


def test_disk_check_fails_below_hard_minimum_and_warns_below_recommendation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "asd_next_step.downloader.shutil.disk_usage",
        lambda _path: SimpleNamespace(total=100, used=60, free=40),
    )
    with pytest.raises(DiskSpaceError):
        check_disk_space(tmp_path, required_bytes=41, recommended_free_bytes=80)
    with pytest.warns(RuntimeWarning, match="recommended"):
        assert check_disk_space(tmp_path, required_bytes=20, recommended_free_bytes=80) == 40


def test_cli_exposes_all_required_flags() -> None:
    help_text = build_parser().format_help()
    for flag in (
        "--development",
        "--additional",
        "--evaluation",
        "--all",
        "--root",
        "--download-dir",
        "--accept-license",
        "--resume",
        "--keep-archives",
        "--verify-only",
        "--workers",
    ):
        assert flag in help_text
