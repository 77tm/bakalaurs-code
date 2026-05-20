"""Text normalization helpers shared by OCR and CNN evaluation."""

from __future__ import annotations

import string


VALID_OUTPUT_CHARS = set(string.ascii_letters.replace("l", ""))


def normalize_prediction(raw_prediction: str) -> tuple[str, int]:
    """Keep only ASCII letters and report how many non-whitespace chars were removed."""
    kept: list[str] = []
    removed = 0
    for char in raw_prediction:
        if char in VALID_OUTPUT_CHARS:
            kept.append(char)
        elif char.isspace():
            continue
        else:
            removed += 1
    return "".join(kept), removed
