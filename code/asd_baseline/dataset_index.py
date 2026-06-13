from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import DATASETS_ROOT


SECTION_RE = re.compile(r"section_(\d+)")


@dataclass(frozen=True)
class DatasetRecord:
    dataset: str
    machine_type: str
    section: str
    split: str
    domain: str
    label: str
    attribute_string: str
    file_path: str


def _section_from_name(name: str) -> str:
    match = SECTION_RE.search(name)
    return match.group(1) if match else "unknown"


def _domain_from_name(name: str, dataset: str) -> str:
    if dataset == "Evaluation dataset":
        return "unknown"
    if "_source_" in name:
        return "source"
    if "_target_" in name:
        return "target"
    return "unknown"


def _label_from_name(name: str, split: str, dataset: str) -> str:
    if dataset == "Evaluation dataset":
        return "unknown"
    if split == "train":
        return "normal"
    if split == "test":
        if "_normal_" in name:
            return "normal"
        if "_anomaly_" in name:
            return "anomaly"
    if split == "supplemental":
        if "_noise_" in name or "_background_only_" in name:
            return "noise"
        if "_machine" in name:
            return "machine"
        return "supplemental"
    return "unknown"


def _attribute_string(name: str) -> str:
    stem = Path(name).stem
    markers = (
        "_normal_",
        "_anomaly_",
        "_machine_source_",
        "_machine_target_",
        "_machine_",
        "_noise_",
        "_background_only_",
    )
    for marker in markers:
        if marker in stem:
            tail = stem.split(marker, 1)[1]
            parts = tail.split("_", 1)
            return parts[1] if len(parts) == 2 else "noAttribute"
    return "unknown"


def build_index(datasets_root: Path = DATASETS_ROOT) -> pd.DataFrame:
    """Scan the local DCASE folder into a dataframe.

    Expected root structure:
        Datasets/Development dataset/<machine>/{train,test,supplemental}/*.wav
        Datasets/Additional training dataset/<machine>/{train,supplemental}/*.wav
        Datasets/Evaluation dataset/<machine>/test/*.wav
    """

    if not datasets_root.exists():
        raise FileNotFoundError(f"Datasets root not found: {datasets_root}")

    records: list[DatasetRecord] = []
    for dataset_dir in sorted(p for p in datasets_root.iterdir() if p.is_dir()):
        dataset = dataset_dir.name
        for machine_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            for split in ("train", "test", "supplemental"):
                split_dir = machine_dir / split
                if not split_dir.exists():
                    continue
                for wav_path in sorted(split_dir.glob("*.wav")):
                    records.append(
                        DatasetRecord(
                            dataset=dataset,
                            machine_type=machine_dir.name,
                            section=_section_from_name(wav_path.name),
                            split=split,
                            domain=_domain_from_name(wav_path.name, dataset),
                            label=_label_from_name(wav_path.name, split, dataset),
                            attribute_string=_attribute_string(wav_path.name),
                            file_path=str(wav_path.resolve()),
                        )
                    )
    if not records:
        raise FileNotFoundError(f"No .wav files found below {datasets_root}")
    return pd.DataFrame([r.__dict__ for r in records])


def summarize_index(index: pd.DataFrame) -> pd.DataFrame:
    return (
        index.groupby(["dataset", "machine_type", "split", "domain", "label"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["dataset", "machine_type", "split", "domain", "label"])
    )


def validate_dcase_layout(index: pd.DataFrame) -> list[str]:
    errors: list[str] = []

    dev = index[index["dataset"] == "Development dataset"]
    for machine, machine_df in dev.groupby("machine_type"):
        train = machine_df[machine_df["split"] == "train"]
        test = machine_df[machine_df["split"] == "test"]
        supplemental = machine_df[machine_df["split"] == "supplemental"]
        if len(train) != 1000:
            errors.append(f"{machine}: expected 1000 development train files, found {len(train)}")
        if set(train["label"]) != {"normal"}:
            errors.append(f"{machine}: development train must contain only normal labels")
        if len(test) != 200:
            errors.append(f"{machine}: expected 200 development test files, found {len(test)}")
        if test["label"].value_counts().to_dict() != {"normal": 100, "anomaly": 100}:
            errors.append(f"{machine}: development test should be 100 normal + 100 anomaly")
        if len(supplemental) != 100:
            errors.append(f"{machine}: expected 100 development supplemental files, found {len(supplemental)}")

    additional = index[index["dataset"] == "Additional training dataset"]
    for machine, machine_df in additional.groupby("machine_type"):
        train = machine_df[machine_df["split"] == "train"]
        supplemental = machine_df[machine_df["split"] == "supplemental"]
        if len(train) != 1000:
            errors.append(f"{machine}: expected 1000 additional train files, found {len(train)}")
        if set(train["label"]) != {"normal"}:
            errors.append(f"{machine}: additional train must contain only normal labels")
        if len(supplemental) != 100:
            errors.append(f"{machine}: expected 100 additional supplemental files, found {len(supplemental)}")

    evaluation = index[index["dataset"] == "Evaluation dataset"]
    for machine, machine_df in evaluation.groupby("machine_type"):
        test = machine_df[machine_df["split"] == "test"]
        if len(test) != 200:
            errors.append(f"{machine}: expected 200 evaluation test files, found {len(test)}")
        if set(test["label"]) != {"unknown"}:
            errors.append(f"{machine}: evaluation labels must remain unknown")
        if set(test["domain"]) != {"unknown"}:
            errors.append(f"{machine}: evaluation domains must remain unknown")
    return errors
