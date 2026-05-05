"""Random training augmentations for robust CAPTCHA CNN training."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


@dataclass(frozen=True)
class AugmentationConfig:
    clean_probability: float = 0.20
    blur_probability: float = 0.14
    pixel_loss_probability: float = 0.16
    background_noise_probability: float = 0.14
    full_noise_probability: float = 0.08
    white_occlusion_probability: float = 0.10
    black_occlusion_probability: float = 0.08
    resize_probability: float = 0.08
    threshold_probability: float = 0.08
    morphology_probability: float = 0.04


class RandomCaptchaAugmenter:
    """Apply one random mild degradation to a clean CAPTCHA image."""

    def __init__(self, config: AugmentationConfig | None = None) -> None:
        self.config = config or AugmentationConfig()
        weighted_ops = [
            ("clean", self.config.clean_probability),
            ("blur", self.config.blur_probability),
            ("pixel_loss", self.config.pixel_loss_probability),
            ("background_noise", self.config.background_noise_probability),
            ("full_noise", self.config.full_noise_probability),
            ("white_occlusion", self.config.white_occlusion_probability),
            ("black_occlusion", self.config.black_occlusion_probability),
            ("resize", self.config.resize_probability),
            ("threshold", self.config.threshold_probability),
            ("morphology", self.config.morphology_probability),
        ]
        self.operations = [name for name, weight in weighted_ops if weight > 0]
        self.weights = [weight for _, weight in weighted_ops if weight > 0]

    def __call__(self, image: Image.Image) -> Image.Image:
        operation = random.choices(self.operations, weights=self.weights, k=1)[0]
        if operation == "clean":
            return image.copy()
        if operation == "blur":
            return image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 1.2)))
        if operation == "pixel_loss":
            return pixel_loss(image, random.uniform(1, 15))
        if operation == "background_noise":
            return background_noise(image, random.uniform(0.2, 5.0))
        if operation == "full_noise":
            return full_noise(image, random.uniform(0.1, 2.0))
        if operation == "white_occlusion":
            return vertical_lines(image, random.uniform(2, 10), color=255)
        if operation == "black_occlusion":
            return vertical_lines(image, random.uniform(1, 5), color=0)
        if operation == "resize":
            return resize_degrade(image, random.uniform(60, 100))
        if operation == "threshold":
            return threshold_variation(image, random.randint(-25, 25))
        if operation == "morphology":
            return morphology(image, mode=random.choice(["erosion", "dilation"]))
        raise ValueError(f"Unknown augmentation operation: {operation}")


def foreground_mask(image: Image.Image, threshold: int = 245) -> np.ndarray:
    return np.asarray(image, dtype=np.uint8) < threshold


def pixel_loss(image: Image.Image, percent: float) -> Image.Image:
    arr = np.asarray(image, dtype=np.uint8).copy()
    mask = arr < 245
    pixels = np.argwhere(mask)
    remove_count = int(round(len(pixels) * percent / 100.0))
    if remove_count > 0:
        chosen = np.random.choice(len(pixels), size=remove_count, replace=False)
        ys = pixels[chosen, 0]
        xs = pixels[chosen, 1]
        arr[ys, xs] = 255
    return Image.fromarray(arr, mode="L")


def background_noise(image: Image.Image, percent: float) -> Image.Image:
    arr = np.asarray(image, dtype=np.uint8).copy()
    pixels = np.argwhere(arr >= 245)
    noise_count = int(round(len(pixels) * percent / 100.0))
    if noise_count > 0:
        chosen = np.random.choice(len(pixels), size=noise_count, replace=False)
        ys = pixels[chosen, 0]
        xs = pixels[chosen, 1]
        arr[ys, xs] = 0
    return Image.fromarray(arr, mode="L")


def full_noise(image: Image.Image, percent: float) -> Image.Image:
    arr = np.asarray(image, dtype=np.uint8).copy()
    total = arr.size
    noise_count = int(round(total * percent / 100.0))
    if noise_count > 0:
        flat = arr.reshape(-1)
        chosen = np.random.choice(total, size=noise_count, replace=False)
        flat[chosen] = np.random.randint(0, 2, size=noise_count, dtype=np.uint8) * 255
    return Image.fromarray(arr, mode="L")


def vertical_lines(image: Image.Image, percent: float, color: int) -> Image.Image:
    mask = foreground_mask(image)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return image.copy()
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    width = max(1, x1 - x0)
    target_columns = max(1, int(round(width * percent / 100.0)))
    line_thickness = 1 if percent <= 5 else 2
    line_count = max(1, int(np.ceil(target_columns / line_thickness)))
    max_start = max(x0, x1 - line_thickness)
    image = image.copy()
    draw = ImageDraw.Draw(image)
    if line_count == 1:
        starts = [random.randint(x0, max_start)]
    else:
        anchors = np.linspace(x0, max_start, line_count)
        spacing = anchors[1] - anchors[0]
        jitter_limit = max(0.0, (spacing - line_thickness - 1) / 2)
        starts = np.rint(anchors + np.random.uniform(-jitter_limit, jitter_limit, size=line_count))
        starts = np.clip(starts.astype(int), x0, max_start)
    for start_x in starts:
        draw.rectangle(
            [int(start_x), y0, min(int(start_x) + line_thickness - 1, x1 - 1), y1 - 1],
            fill=color,
        )
    return image


def resize_degrade(image: Image.Image, percent: float) -> Image.Image:
    if percent >= 99.5:
        return image.copy()
    width, height = image.size
    small_size = (
        max(1, int(round(width * percent / 100.0))),
        max(1, int(round(height * percent / 100.0))),
    )
    small = image.resize(small_size, Image.Resampling.BILINEAR)
    return small.resize((width, height), Image.Resampling.BILINEAR)


def threshold_variation(image: Image.Image, delta: int) -> Image.Image:
    arr = np.asarray(image, dtype=np.uint8)
    threshold = int(np.clip(128 + delta, 0, 255))
    binary = np.where(arr <= threshold, 0, 255).astype(np.uint8)
    return Image.fromarray(binary, mode="L")


def morphology(image: Image.Image, mode: str) -> Image.Image:
    mask = np.asarray(image, dtype=np.uint8) < 128
    if mode == "erosion":
        changed = erode_3x3(mask)
    elif mode == "dilation":
        changed = dilate_3x3(mask)
    else:
        raise ValueError(mode)
    return Image.fromarray(np.where(changed, 0, 255).astype(np.uint8), mode="L")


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
