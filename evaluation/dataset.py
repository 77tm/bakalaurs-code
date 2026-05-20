"""Dataset discovery for generated CAPTCHA experiments."""

from __future__ import annotations

import csv
import string
from dataclasses import dataclass
from pathlib import Path


EXPECTED_LABEL_LENGTH = 7
VALID_CHARS = set(string.ascii_letters.replace("l", ""))


@dataclass(frozen=True)
class CaptchaSample:
    sample_id: str
    label: str
    image_path: Path
    relative_path: str
    degradation: str
    intensity: str


def read_label_map(dataset_dir: Path) -> dict[str, str]:
    strings_path = dataset_dir / "strings.csv"
    if not strings_path.exists():
        raise FileNotFoundError(f"Missing label file: {strings_path}")

    label_to_id: dict[str, str] = {}
    with strings_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["id", "label"]:
            raise ValueError(f"{strings_path} must have CSV columns: id,label")
        for row in reader:
            label = row["label"]
            validate_label(label)
            if label in label_to_id:
                raise ValueError(f"Duplicate label in {strings_path}: {label}")
            label_to_id[label] = row["id"]
    return label_to_id


def validate_label(label: str) -> None:
    if len(label) != EXPECTED_LABEL_LENGTH:
        raise ValueError(f"Expected {EXPECTED_LABEL_LENGTH}-character label, got {label!r}")
    if any(ch not in VALID_CHARS for ch in label):
        raise ValueError(f"Label must contain allowed ASCII letters only, got {label!r}")


def discover_dataset(
    dataset_dir: Path,
    degradations: set[str] | None = None,
    intensities: set[str] | None = None,
    limit: int | None = None,
) -> list[CaptchaSample]:
    label_to_id = read_label_map(dataset_dir)
    samples: list[CaptchaSample] = []

    clean_dir = dataset_dir / "clean"
    if clean_dir.exists() and (degradations is None or "clean" in degradations):
        samples.extend(
            discover_images(
                dataset_dir=dataset_dir,
                image_dir=clean_dir,
                label_to_id=label_to_id,
                degradation="clean",
                intensity="0",
                intensities=intensities,
            )
        )

    degraded_dir = dataset_dir / "degraded"
    if degraded_dir.exists():
        for degradation_dir in sorted(path for path in degraded_dir.iterdir() if path.is_dir()):
            degradation = degradation_dir.name
            if degradations is not None and degradation not in degradations:
                continue
            for intensity_dir in sorted(path for path in degradation_dir.iterdir() if path.is_dir()):
                intensity = intensity_dir.name
                if intensities is not None and intensity not in intensities:
                    continue
                samples.extend(
                    discover_images(
                        dataset_dir=dataset_dir,
                        image_dir=intensity_dir,
                        label_to_id=label_to_id,
                        degradation=degradation,
                        intensity=intensity,
                        intensities=intensities,
                    )
                )

    samples.sort(
        key=lambda sample: (
            degradation_sort_key(sample.degradation),
            numeric_sort_key(sample.intensity),
            sample.sample_id,
        )
    )
    if limit is not None:
        samples = samples[:limit]
    return samples


def discover_images(
    dataset_dir: Path,
    image_dir: Path,
    label_to_id: dict[str, str],
    degradation: str,
    intensity: str,
    intensities: set[str] | None,
) -> list[CaptchaSample]:
    if intensities is not None and intensity not in intensities:
        return []

    samples: list[CaptchaSample] = []
    for image_path in sorted(image_dir.glob("*.png")):
        label = image_path.stem
        if label not in label_to_id:
            raise ValueError(
                f"Image filename {image_path.name!r} does not match any label in strings.csv"
            )
        samples.append(
            CaptchaSample(
                sample_id=label_to_id[label],
                label=label,
                image_path=image_path,
                relative_path=image_path.relative_to(dataset_dir).as_posix(),
                degradation=degradation,
                intensity=intensity,
            )
        )
    return samples


def numeric_sort_key(value: str) -> tuple[int, float | str]:
    try:
        return (0, float(value))
    except ValueError:
        return (1, value)


def degradation_sort_key(value: str) -> tuple[int, str]:
    return (0, value) if value == "clean" else (1, value)
