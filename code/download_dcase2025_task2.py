#!/usr/bin/env python3
"""Command-line downloader for the DCASE 2025 Task 2 datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from asd_next_step.downloader import (
    DATASET_SPECS,
    DCASEDownloader,
    DownloaderError,
    LICENSE_NAME,
    LICENSE_URL,
)


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download, verify, safely extract, and validate the official DCASE 2025 "
            "Task 2 datasets from Zenodo."
        )
    )
    selection = parser.add_argument_group("dataset selection")
    selection.add_argument("--development", action="store_true", help="Development dataset")
    selection.add_argument(
        "--additional", action="store_true", help="Additional Training dataset"
    )
    selection.add_argument("--evaluation", action="store_true", help="Evaluation dataset")
    selection.add_argument(
        "--all",
        dest="all_datasets",
        action="store_true",
        help="select Development, Additional Training, and Evaluation",
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("Datasets"),
        help="normalized dataset root (default: Datasets)",
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=Path("downloads"),
        help="archive download directory (default: downloads)",
    )
    parser.add_argument(
        "--accept-license",
        action="store_true",
        help=f"explicitly accept {LICENSE_NAME} before downloading",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume existing .part files with an HTTP Range request",
    )
    parser.add_argument(
        "--keep-archives",
        action="store_true",
        help="keep verified ZIP archives after successful extraction",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify installed machine folders or downloaded ZIPs without downloading/extracting",
    )
    parser.add_argument(
        "--workers",
        type=_positive_integer,
        default=2,
        metavar="N",
        help="number of concurrent archive workers (default: 2)",
    )
    return parser


def _selected_datasets(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> tuple[str, ...]:
    individually_selected = tuple(
        key
        for key in ("development", "additional", "evaluation")
        if getattr(args, key)
    )
    if args.all_datasets and individually_selected:
        parser.error("--all cannot be combined with individual dataset flags")
    if args.all_datasets:
        return tuple(DATASET_SPECS)
    if not individually_selected:
        parser.error(
            "select at least one of --development, --additional, --evaluation, or --all"
        )
    return individually_selected


def _print_sources(selected: Sequence[str]) -> None:
    print(f"Dataset license: {LICENSE_NAME}")
    print(f"License terms: {LICENSE_URL}")
    print("Official Zenodo records:")
    for key in selected:
        spec = DATASET_SPECS[key]
        print(f"  {key}: {spec.record_url}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    selected = _selected_datasets(args, parser)
    _print_sources(selected)

    try:
        with DCASEDownloader(
            root=args.root,
            download_dir=args.download_dir,
        ) as downloader:
            summary = downloader.run(
                selected,
                accept_license=args.accept_license,
                resume=args.resume,
                keep_archives=args.keep_archives,
                verify_only=args.verify_only,
                workers=args.workers,
            )
    except (DownloaderError, ValueError) as exc:
        print(f"Dataset operation failed: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Dataset operation interrupted; completed archives and .part files were preserved.")
        return 130

    if summary.installed_archives:
        print(f"Installed archives: {len(summary.installed_archives)}")
    if summary.skipped_archives:
        print(f"Already valid, skipped: {len(summary.skipped_archives)}")
    if summary.verified_archives:
        print(f"Verified artifacts: {len(summary.verified_archives)}")
    if summary.validation is not None:
        for key in summary.selected_datasets:
            expected = DATASET_SPECS[key].expected_wav_count
            actual = summary.validation.counts.get(key, 0)
            print(f"{key}: {actual}/{expected} WAV files")
        print("Dataset validation passed.")
    else:
        print("Archive verification passed; extraction layout was not modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
