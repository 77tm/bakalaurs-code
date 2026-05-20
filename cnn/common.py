"""Shared CNN helpers for label encoding and clean training data"""

from __future__ import annotations

import csv
import string
from pathlib import Path


CHARSET = string.ascii_letters.replace("l", "")
CHAR_TO_INDEX = {char: index for index, char in enumerate(CHARSET)}
INDEX_TO_CHAR = {index: char for char, index in CHAR_TO_INDEX.items()}
LABEL_LENGTH = 7
IMAGE_SIZE = (280, 80)


def encode_label(label: str) -> list[int]:
    validate_label(label)
    return [CHAR_TO_INDEX[char] for char in label]


def decode_indices(indices: list[int]) -> str:
    return "".join(INDEX_TO_CHAR[index] for index in indices)


def validate_label(label: str) -> None:
    if len(label) != LABEL_LENGTH:
        raise ValueError(f"Expected {LABEL_LENGTH}-character label, got {label!r}")
    if any(char not in CHAR_TO_INDEX for char in label):
        raise ValueError(f"Label must contain allowed ASCII letters only, got {label!r}")


def read_strings(path: Path) -> list[tuple[str, str]]:
    with path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["id", "label"]:
            raise ValueError(f"{path} must have columns: id,label")
        rows = [(row["id"], row["label"]) for row in reader]
    for _, label in rows:
        validate_label(label)
    return rows


def write_strings(path: Path, labels: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "label"])
        for index, label in enumerate(labels):
            writer.writerow([f"{index:06d}", label])
