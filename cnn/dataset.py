"""PyTorch datasets for full-image CAPTCHA recognition."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from cnn.common import IMAGE_SIZE, encode_label, read_strings


class CaptchaImageDataset(Dataset):
    def __init__(
        self,
        split_dir: Path,
        image_size: tuple[int, int] = IMAGE_SIZE,
        augmenter=None,
    ) -> None:
        self.split_dir = split_dir
        self.image_size = image_size
        self.augmenter = augmenter
        self.rows = read_strings(split_dir / "strings.csv")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        _, label = self.rows[index]
        image_path = self.split_dir / "clean" / f"{label}.png"
        image = load_pil_image(image_path, self.image_size)
        if self.augmenter is not None:
            image = self.augmenter(image)
        image = image_to_tensor(image)
        target = torch.tensor(encode_label(label), dtype=torch.long)
        return image, target, label


def load_pil_image(image_path: Path, image_size: tuple[int, int] = IMAGE_SIZE) -> Image.Image:
    image = Image.open(image_path).convert("L")
    if image.size != image_size:
        image = image.resize(image_size, Image.Resampling.BILINEAR)
    return image


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = 1.0 - array
    return torch.from_numpy(array).unsqueeze(0)


def load_image_tensor(image_path: Path, image_size: tuple[int, int] = IMAGE_SIZE) -> torch.Tensor:
    return image_to_tensor(load_pil_image(image_path, image_size))
