"""Generate controlled CAPTCHA datasets with isolated degradations.

The script creates one shared set of seven-letter labels, renders clean
baseline CAPTCHA images, and then applies one degradation type at one
intensity level per output dataset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import shutil
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


DEFAULT_CHARSET = string.ascii_letters.replace("l", "")
DEFAULT_LABEL_LENGTH = 7
DEFAULT_IMAGE_SIZE = (280, 80)
DEFAULT_FONT_SIZE = 36
DEFAULT_FONT_PATH = "/System/Library/Fonts/Supplemental/Arial.ttf"
DEFAULT_SEED = 12345

DEGRADATION_LEVELS: dict[str, list[float | int]] = {
    "pixel_loss": [0, 5, 10, 15, 20, 30, 40],
    "noise_background": [0, 1, 2, 5, 10, 15, 20],
    "noise_full": [0, 1, 2, 5, 10, 15, 20],
    "occlusion_white": [0, 5, 10, 15, 20, 30],
    "occlusion_black": [0, 5, 10, 15, 20, 30],
    "blur": [0, 0.5, 1, 1.5, 2, 3],
    "resize_degradation": [100, 75, 50, 35, 25],
    "threshold_error": [-40, -30, -20, -10, 0, 10, 20, 30, 40],
    "erosion": [0, 1, 2, 3],
    "dilation": [0, 1, 2, 3],
}

FONT_FALLBACKS = (
    DEFAULT_FONT_PATH,
    "/System/Library/Fonts/Supplemental/Helvetica.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
)


@dataclass(frozen=True)
class RenderedCaptcha:
    image: Image.Image
    char_masks: tuple[np.ndarray, ...]
    foreground_mask: np.ndarray
    text_bbox: tuple[int, int, int, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate controlled seven-letter CAPTCHA datasets."
    )
    parser.add_argument("--out", default="dataset", help="Output dataset directory.")
    parser.add_argument("--count", type=int, default=1000, help="Number of labels/images.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Global RNG seed.")
    parser.add_argument("--width", type=int, default=DEFAULT_IMAGE_SIZE[0])
    parser.add_argument("--height", type=int, default=DEFAULT_IMAGE_SIZE[1])
    parser.add_argument("--font-path", default=DEFAULT_FONT_PATH)
    parser.add_argument("--font-size", type=int, default=DEFAULT_FONT_SIZE)
    parser.add_argument(
        "--regenerate-labels",
        action="store_true",
        help="Overwrite an existing strings.csv with new labels.",
    )
    parser.add_argument(
        "--degradations",
        nargs="*",
        choices=tuple(DEGRADATION_LEVELS),
        default=list(DEGRADATION_LEVELS),
        help="Subset of degradation families to generate. Defaults to all.",
    )
    return parser.parse_args()


def level_to_dir(level: float | int) -> str:
    if isinstance(level, float) and level.is_integer():
        return str(int(level))
    return str(level)


def label_id(index: int) -> str:
    return f"{index:06d}"


def image_name(label: str) -> str:
    return f"{label}.png"


def validate_labels(labels: Iterable[str]) -> list[str]:
    validated = list(labels)
    seen: set[str] = set()
    seen_filenames: set[str] = set()
    for label in validated:
        if len(label) != DEFAULT_LABEL_LENGTH:
            raise ValueError(f"Invalid label length for {label!r}.")
        if any(ch not in DEFAULT_CHARSET for ch in label):
            raise ValueError(f"Label contains non-letter characters: {label!r}.")
        if label in seen:
            raise ValueError(f"Duplicate label found: {label!r}.")
        filename_key = image_name(label).casefold()
        if filename_key in seen_filenames:
            raise ValueError(
                f"Labels would collide as filenames on a case-insensitive filesystem: "
                f"{label!r}. Use --regenerate-labels to create a new label file."
            )
        seen.add(label)
        seen_filenames.add(filename_key)
    return validated


def generate_unique_labels(count: int, seed: int) -> list[str]:
    if count < 1:
        raise ValueError("--count must be at least 1.")

    rng = random.Random(seed)
    labels: list[str] = []
    seen: set[str] = set()
    seen_filenames: set[str] = set()
    while len(labels) < count:
        label = "".join(rng.choice(DEFAULT_CHARSET) for _ in range(DEFAULT_LABEL_LENGTH))
        filename_key = image_name(label).casefold()
        if label in seen or filename_key in seen_filenames:
            continue
        seen.add(label)
        seen_filenames.add(filename_key)
        labels.append(label)
    return labels


def load_or_create_labels(
    out_dir: Path, count: int, seed: int, regenerate: bool
) -> list[str]:
    labels_path = out_dir / "strings.csv"
    if labels_path.exists() and not regenerate:
        labels = read_labels(labels_path)
        if len(labels) < count:
            raise ValueError(
                f"{labels_path} contains {len(labels)} labels, but --count requests "
                f"{count}. Use --regenerate-labels to create a new label file."
            )
        return labels[:count]

    labels = generate_unique_labels(count, seed)
    write_labels(labels_path, labels)
    return labels


def read_labels(path: Path) -> list[str]:
    with path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["id", "label"]:
            raise ValueError(f"{path} must have CSV columns: id,label")
        labels = [row["label"] for row in reader]
    return validate_labels(labels)


def write_labels(path: Path, labels: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "label"])
        for index, label in enumerate(labels):
            writer.writerow([label_id(index), label])


def load_font(font_path: str, font_size: int) -> ImageFont.FreeTypeFont:
    requested_path = Path(font_path)
    if requested_path.exists():
        return ImageFont.truetype(str(requested_path), font_size)

    for fallback in FONT_FALLBACKS:
        fallback_path = Path(fallback)
        if fallback_path.exists():
            return ImageFont.truetype(str(fallback_path), font_size)

    raise FileNotFoundError(
        f"Could not find font {font_path!r}. Pass --font-path with a valid TTF/TTC file."
    )


def render_clean_captcha(
    label: str, width: int, height: int, font: ImageFont.FreeTypeFont
) -> RenderedCaptcha:
    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)

    tracking = 4
    advances = [float(draw.textlength(ch, font=font)) for ch in label]
    raw_positions = []
    cursor = 0.0
    for advance in advances:
        raw_positions.append(cursor)
        cursor += advance + tracking
    total_advance = cursor - tracking

    raw_boxes = [
        draw.textbbox((x, 0), ch, font=font, anchor="ls")
        for x, ch in zip(raw_positions, label, strict=True)
    ]
    left = min(box[0] for box in raw_boxes)
    top = min(box[1] for box in raw_boxes)
    right = max(box[2] for box in raw_boxes)
    bottom = max(box[3] for box in raw_boxes)

    text_width = right - left
    text_height = bottom - top
    max_width = width - 16
    if text_width > max_width:
        raise ValueError(
            f"Rendered text width {text_width}px exceeds usable width {max_width}px. "
            "Reduce --font-size or increase --width."
        )

    x_offset = (width - total_advance) / 2
    baseline_y = (height - text_height) / 2 - top

    char_masks: list[np.ndarray] = []
    for x, ch in zip(raw_positions, label, strict=True):
        position = (x_offset + x, baseline_y)
        draw.text(position, ch, font=font, fill=0, anchor="ls")

        mask = Image.new("L", (width, height), 0)
        mask_draw = ImageDraw.Draw(mask)
        mask_draw.text(position, ch, font=font, fill=255, anchor="ls")
        char_masks.append(np.array(mask) > 0)

    foreground_mask = np.array(image) < 250
    text_bbox = mask_bbox(foreground_mask)
    return RenderedCaptcha(
        image=image,
        char_masks=tuple(char_masks),
        foreground_mask=foreground_mask,
        text_bbox=text_bbox,
    )


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return (0, 0, mask.shape[1], mask.shape[0])
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def derived_seed(global_seed: int, image_id_value: str, degradation: str, level: float | int) -> int:
    payload = f"{global_seed}|{image_id_value}|{degradation}|{level_to_dir(level)}"
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % (2**32)


def apply_degradation(
    rendered: RenderedCaptcha, degradation: str, level: float | int, seed: int
) -> Image.Image:
    if degradation == "pixel_loss":
        return apply_pixel_loss(rendered, float(level), seed)
    if degradation == "noise_background":
        return apply_background_noise(rendered, float(level), seed)
    if degradation == "noise_full":
        return apply_full_noise(rendered.image, float(level), seed)
    if degradation == "occlusion_white":
        return apply_occlusion(rendered, float(level), seed, color=255)
    if degradation == "occlusion_black":
        return apply_occlusion(rendered, float(level), seed, color=0)
    if degradation == "blur":
        return rendered.image.filter(ImageFilter.GaussianBlur(radius=float(level)))
    if degradation == "resize_degradation":
        return apply_resize_degradation(rendered.image, float(level))
    if degradation == "threshold_error":
        return apply_threshold_error(rendered.image, int(level), seed)
    if degradation == "erosion":
        return apply_morphology(rendered.image, int(level), mode="erosion", seed=seed)
    if degradation == "dilation":
        return apply_morphology(rendered.image, int(level), mode="dilation", seed=seed)
    raise ValueError(f"Unsupported degradation: {degradation}")


def apply_pixel_loss(rendered: RenderedCaptcha, percent: float, seed: int) -> Image.Image:
    if percent <= 0:
        return rendered.image.copy()

    rng = np.random.default_rng(seed)
    arr = np.array(rendered.image).copy()
    for char_mask in rendered.char_masks:
        pixels = np.argwhere(char_mask & (arr < 250))
        remove_count = int(round(len(pixels) * percent / 100.0))
        if remove_count <= 0:
            continue
        chosen = rng.choice(len(pixels), size=remove_count, replace=False)
        ys = pixels[chosen, 0]
        xs = pixels[chosen, 1]
        arr[ys, xs] = 255
    return Image.fromarray(arr, mode="L")


def apply_background_noise(rendered: RenderedCaptcha, percent: float, seed: int) -> Image.Image:
    if percent <= 0:
        return rendered.image.copy()

    rng = np.random.default_rng(seed)
    arr = np.array(rendered.image).copy()
    background_pixels = np.argwhere(~rendered.foreground_mask)
    noise_count = int(round(len(background_pixels) * percent / 100.0))
    if noise_count > 0:
        chosen = rng.choice(len(background_pixels), size=noise_count, replace=False)
        ys = background_pixels[chosen, 0]
        xs = background_pixels[chosen, 1]
        arr[ys, xs] = 0
    return Image.fromarray(arr, mode="L")


def apply_full_noise(image: Image.Image, percent: float, seed: int) -> Image.Image:
    if percent <= 0:
        return image.copy()

    rng = np.random.default_rng(seed)
    arr = np.array(image).copy()
    height, width = arr.shape
    total = height * width
    noise_count = int(round(total * percent / 100.0))
    if noise_count <= 0:
        return Image.fromarray(arr, mode="L")

    flat_indices = rng.choice(total, size=noise_count, replace=False)
    salt_or_pepper = rng.integers(0, 2, size=noise_count, dtype=np.uint8) * 255
    arr.reshape(-1)[flat_indices] = salt_or_pepper
    return Image.fromarray(arr, mode="L")


def apply_occlusion(
    rendered: RenderedCaptcha, percent: float, seed: int, color: int
) -> Image.Image:
    if percent <= 0:
        return rendered.image.copy()

    rng = np.random.default_rng(seed)
    image = rendered.image.copy()
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = rendered.text_bbox
    box_width = max(1, x1 - x0)

    target_columns = max(1, int(round(box_width * percent / 100.0)))
    line_thickness = 1 if percent <= 10 else 2
    line_count = max(1, int(np.ceil(target_columns / line_thickness)))
    line_count = min(line_count, max(1, box_width // (line_thickness + 2)))

    max_start = max(x0, x1 - line_thickness)
    if line_count == 1:
        starts = np.array([rng.integers(x0, max_start + 1)])
    else:
        anchors = np.linspace(x0, max_start, line_count)
        spacing = anchors[1] - anchors[0]
        jitter_limit = max(0.0, (spacing - line_thickness - 1) / 2)
        jitter = rng.uniform(-jitter_limit, jitter_limit, size=line_count)
        starts = np.rint(anchors + jitter).astype(int)
        starts = np.clip(starts, x0, max_start)

    for start_x in starts:
        end_x = min(int(start_x) + line_thickness - 1, x1 - 1)
        draw.rectangle([int(start_x), y0, end_x, y1 - 1], fill=color)
    return image


def apply_resize_degradation(image: Image.Image, percent: float) -> Image.Image:
    if percent >= 100:
        return image.copy()
    if percent <= 0:
        raise ValueError("resize_degradation level must be greater than 0.")

    width, height = image.size
    down_width = max(1, int(round(width * percent / 100.0)))
    down_height = max(1, int(round(height * percent / 100.0)))
    small = image.resize((down_width, down_height), resample=resampling_filter())
    return small.resize((width, height), resample=resampling_filter())


def apply_threshold_error(image: Image.Image, delta: int, seed: int) -> Image.Image:
    threshold = int(np.clip(128 + delta, 0, 255))
    arr = threshold_stress_source(image, seed)
    binary = np.where(arr <= threshold, 0, 255).astype(np.uint8)
    return Image.fromarray(binary, mode="L")


def threshold_stress_source(image: Image.Image, seed: int) -> np.ndarray:
    """Create a grayscale pre-threshold image with structured ambiguity.

    Low thresholds remove lighter character strokes. High thresholds accept
    the darker parts of thin wavy background lines as foreground.
    """
    rng = np.random.default_rng(seed)
    clean = np.array(image).astype(np.float32)
    height, width = clean.shape
    yy, xx = np.mgrid[0:height, 0:width]

    background = np.full((height, width), 238.0, dtype=np.float32)
    for index in range(5):
        base_y = (index + 0.5) * height / 5 + rng.uniform(-3.5, 3.5)
        amplitude = rng.uniform(3.0, 8.0)
        period = rng.uniform(70.0, 130.0)
        phase = rng.uniform(0, 2 * np.pi)
        secondary_phase = rng.uniform(0, 2 * np.pi)
        curve_y = (
            base_y
            + amplitude * np.sin((2 * np.pi * xx / period) + phase)
            + 2.0 * np.sin((2 * np.pi * xx / (period * 0.45)) + secondary_phase)
        )
        sigma = rng.uniform(0.55, 0.95)
        profile = np.exp(-((yy - curve_y) ** 2) / (2 * sigma**2))
        line_value = 136 + 24 * (0.5 + 0.5 * np.sin((2 * np.pi * xx / width) + phase))
        line_value += rng.uniform(-2.5, 2.5)
        layer = 238 - (238 - line_value) * profile
        background = np.minimum(background, layer)

    coverage = np.clip((255 - clean) / 255, 0, 1)
    gradient = 0.62 * (xx / max(1, width - 1)) + 0.38 * (yy / max(1, height - 1))
    text_phase = rng.uniform(0, 2 * np.pi)
    text_value = 60 + 52 * gradient
    text_value += 8 * np.sin((2 * np.pi * (xx + yy) / max(width, height)) + text_phase)
    text_value = np.clip(text_value, 48, 126)

    stressed = background * (1 - coverage) + text_value * coverage
    return np.clip(stressed, 0, 255).astype(np.uint8)


def apply_morphology(image: Image.Image, level: int, mode: str, seed: int) -> Image.Image:
    if level <= 0:
        return image.copy()

    mask = np.array(image) < 128
    if mode == "erosion":
        mask = fractional_erode_3x3(mask, level, seed)
    elif mode == "dilation":
        for _ in range(level):
            mask = dilate_3x3(mask)
    else:
        raise ValueError(f"Unsupported morphology mode: {mode}")

    arr = np.where(mask, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def fractional_erode_3x3(mask: np.ndarray, level: int, seed: int) -> np.ndarray:
    fully_eroded = erode_3x3(mask)
    removable_edge = mask & ~fully_eroded
    edge_pixels = np.argwhere(removable_edge)
    if len(edge_pixels) == 0:
        return mask.copy()

    fraction = min(max(level, 0), 3) / 3.0
    remove_count = int(round(len(edge_pixels) * fraction))
    if remove_count <= 0:
        return mask.copy()

    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(edge_pixels), size=remove_count, replace=False)
    eroded = mask.copy()
    ys = edge_pixels[chosen, 0]
    xs = edge_pixels[chosen, 1]
    eroded[ys, xs] = False
    return eroded


def erode_3x3(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    result = np.ones_like(mask, dtype=bool)
    height, width = mask.shape
    for dy in range(3):
        for dx in range(3):
            result &= padded[dy : dy + height, dx : dx + width]
    return result


def dilate_3x3(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    result = np.zeros_like(mask, dtype=bool)
    height, width = mask.shape
    for dy in range(3):
        for dx in range(3):
            result |= padded[dy : dy + height, dx : dx + width]
    return result


def resampling_filter() -> int:
    if hasattr(Image, "Resampling"):
        return Image.Resampling.BILINEAR
    return Image.BILINEAR


def save_image(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def write_metadata(out_dir: Path, rows: list[dict[str, str]]) -> None:
    metadata_path = out_dir / "metadata.csv"
    with metadata_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "label", "degradation", "intensity", "image_path", "seed"],
        )
        writer.writeheader()
        writer.writerows(rows)


def clear_generated_outputs(out_dir: Path) -> None:
    for path in [out_dir / "clean", out_dir / "degraded"]:
        if path.exists():
            shutil.rmtree(path)
    metadata_path = out_dir / "metadata.csv"
    if metadata_path.exists():
        metadata_path.unlink()


def generate_dataset(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    labels = load_or_create_labels(
        out_dir=out_dir,
        count=args.count,
        seed=args.seed,
        regenerate=args.regenerate_labels,
    )
    labels = validate_labels(labels)
    font = load_font(args.font_path, args.font_size)
    clear_generated_outputs(out_dir)

    degraded_root = out_dir / "degraded"
    metadata_rows: list[dict[str, str]] = []

    for index, label in enumerate(labels):
        current_id = label_id(index)
        rendered = render_clean_captcha(label, args.width, args.height, font)

        clean_rel = Path("clean") / image_name(label)
        clean_path = out_dir / clean_rel
        save_image(rendered.image, clean_path)
        metadata_rows.append(
            {
                "id": current_id,
                "label": label,
                "degradation": "clean",
                "intensity": "0",
                "image_path": clean_rel.as_posix(),
                "seed": str(args.seed),
            }
        )

        for degradation in args.degradations:
            for level in DEGRADATION_LEVELS[degradation]:
                seed = derived_seed(args.seed, current_id, degradation, level)
                degraded = apply_degradation(rendered, degradation, level, seed)
                level_dir = level_to_dir(level)
                rel_path = Path("degraded") / degradation / level_dir / image_name(label)
                save_image(degraded, degraded_root / degradation / level_dir / image_name(label))
                metadata_rows.append(
                    {
                        "id": current_id,
                        "label": label,
                        "degradation": degradation,
                        "intensity": level_dir,
                        "image_path": rel_path.as_posix(),
                        "seed": str(seed),
                    }
                )

        if (index + 1) % 100 == 0 or index + 1 == len(labels):
            print(f"Generated {index + 1}/{len(labels)} CAPTCHA labels")

    write_metadata(out_dir, metadata_rows)
    print(f"Done. Wrote {len(labels)} labels and {len(metadata_rows)} image records to {out_dir}")


def main() -> None:
    args = parse_args()
    generate_dataset(args)


if __name__ == "__main__":
    main()
