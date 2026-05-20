"""Generate separate clean CAPTCHA train/validation data for CNN training."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from captcha_generation.generate_captchas import (
    DEFAULT_FONT_PATH,
    DEFAULT_FONT_SIZE,
    DEFAULT_IMAGE_SIZE,
    load_font,
    render_clean_captcha,
)
from cnn.common import CHARSET, LABEL_LENGTH, read_strings, validate_label, write_strings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate clean CNN train/validation CAPTCHAs.")
    parser.add_argument("--out", default="data/cnn_clean", help="Output directory.")
    parser.add_argument("--train-count", type=int, default=20000)
    parser.add_argument("--val-count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=54321)
    parser.add_argument(
        "--eval-strings",
        default="dataset/strings.csv",
        help="Existing evaluation strings to exclude from train/validation.",
    )
    parser.add_argument("--width", type=int, default=DEFAULT_IMAGE_SIZE[0])
    parser.add_argument("--height", type=int, default=DEFAULT_IMAGE_SIZE[1])
    parser.add_argument("--font-path", default=DEFAULT_FONT_PATH)
    parser.add_argument("--font-size", type=int, default=DEFAULT_FONT_SIZE)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing split strings.csv files and rerender all images.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    eval_labels = load_forbidden_labels(Path(args.eval_strings))
    forbidden_filename_keys = {label.casefold() for label in eval_labels}
    rng = random.Random(args.seed)

    train_labels = load_or_generate_split(
        split_dir=out_dir / "train",
        count=args.train_count,
        rng=rng,
        forbidden_labels=eval_labels,
        forbidden_filename_keys=forbidden_filename_keys,
        force=args.force,
    )
    val_labels = load_or_generate_split(
        split_dir=out_dir / "val",
        count=args.val_count,
        rng=rng,
        forbidden_labels=eval_labels | set(train_labels),
        forbidden_filename_keys=forbidden_filename_keys | {label.casefold() for label in train_labels},
        force=args.force,
    )

    font = load_font(args.font_path, args.font_size)
    if args.force:
        clear_rendered_images(out_dir / "train")
        clear_rendered_images(out_dir / "val")
    render_split(out_dir / "train", train_labels, args.width, args.height, font)
    render_split(out_dir / "val", val_labels, args.width, args.height, font)
    write_character_distribution(out_dir / "character_distribution.csv", train_labels, val_labels)

    manifest = {
        "train_count": len(train_labels),
        "val_count": len(val_labels),
        "seed": args.seed,
        "excluded_eval_strings": str(args.eval_strings),
        "image_size": [args.width, args.height],
        "font_path": args.font_path,
        "font_size": args.font_size,
        "label_length": LABEL_LENGTH,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote CNN clean training data to {out_dir}")


def clear_rendered_images(split_dir: Path) -> None:
    clean_dir = split_dir / "clean"
    if clean_dir.exists():
        shutil.rmtree(clean_dir)


def load_forbidden_labels(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {label for _, label in read_strings(path)}


def load_or_generate_split(
    split_dir: Path,
    count: int,
    rng: random.Random,
    forbidden_labels: set[str],
    forbidden_filename_keys: set[str],
    force: bool,
) -> list[str]:
    strings_path = split_dir / "strings.csv"
    if strings_path.exists() and not force:
        labels = [label for _, label in read_strings(strings_path)]
        if len(labels) != count:
            raise ValueError(
                f"{strings_path} has {len(labels)} labels, expected {count}. "
                "Use --force to regenerate."
            )
        validate_no_overlap(labels, forbidden_labels, forbidden_filename_keys)
        return labels

    labels = generate_unique_labels(count, rng, forbidden_labels, forbidden_filename_keys)
    write_strings(strings_path, labels)
    return labels


def generate_unique_labels(
    count: int,
    rng: random.Random,
    forbidden_labels: set[str],
    forbidden_filename_keys: set[str],
) -> list[str]:
    labels: list[str] = []
    used_labels = set(forbidden_labels)
    used_filename_keys = set(forbidden_filename_keys)
    while len(labels) < count:
        label = "".join(rng.choice(CHARSET) for _ in range(LABEL_LENGTH))
        filename_key = label.casefold()
        if label in used_labels or filename_key in used_filename_keys:
            continue
        validate_label(label)
        labels.append(label)
        used_labels.add(label)
        used_filename_keys.add(filename_key)
    return labels


def validate_no_overlap(
    labels: list[str],
    forbidden_labels: set[str],
    forbidden_filename_keys: set[str],
) -> None:
    seen = set()
    seen_filename_keys = set()
    for label in labels:
        validate_label(label)
        filename_key = label.casefold()
        if label in seen or filename_key in seen_filename_keys:
            raise ValueError(f"Duplicate or filename-colliding training label: {label}")
        if label in forbidden_labels or filename_key in forbidden_filename_keys:
            raise ValueError(f"Training label overlaps with forbidden/evaluation label: {label}")
        seen.add(label)
        seen_filename_keys.add(filename_key)


def render_split(split_dir: Path, labels: list[str], width: int, height: int, font) -> None:
    clean_dir = split_dir / "clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    for index, label in enumerate(labels):
        image_path = clean_dir / f"{label}.png"
        if not image_path.exists():
            rendered = render_clean_captcha(label, width, height, font)
            rendered.image.save(image_path)
        if (index + 1) % 1000 == 0 or index + 1 == len(labels):
            print(f"Rendered {split_dir.name}: {index + 1}/{len(labels)}")


def write_character_distribution(path: Path, train_labels: list[str], val_labels: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "character", "count", "rate"])
        for split, labels in [("train", train_labels), ("val", val_labels)]:
            total = max(1, sum(len(label) for label in labels))
            for character in CHARSET:
                count = sum(label.count(character) for label in labels)
                writer.writerow([split, character, count, f"{count / total:.6f}"])


if __name__ == "__main__":
    main()
