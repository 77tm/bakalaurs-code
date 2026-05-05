"""Full-image CNN for fixed-length CAPTCHA recognition."""

from __future__ import annotations

import torch
from torch import nn

from cnn.common import CHARSET, LABEL_LENGTH


class CaptchaCNN(nn.Module):
    """Predict seven character positions from one full CAPTCHA image."""

    def __init__(self, num_classes: int = len(CHARSET), label_length: int = LABEL_LENGTH) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.label_length = label_length
        self.features = nn.Sequential(
            conv_block(1, 32),
            nn.MaxPool2d(2),
            conv_block(32, 64),
            nn.MaxPool2d(2),
            conv_block(64, 128),
            nn.MaxPool2d(2),
            conv_block(128, 192),
            nn.MaxPool2d((2, 1)),
            conv_block(192, 256),
        )
        self.position_pool = nn.AdaptiveAvgPool2d((1, label_length))
        self.dropout = nn.Dropout(0.15)
        self.heads = nn.ModuleList(
            [nn.Linear(256, num_classes) for _ in range(label_length)]
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images)
        pooled = self.position_pool(features).squeeze(2)
        logits = []
        for position, head in enumerate(self.heads):
            position_features = self.dropout(pooled[:, :, position])
            logits.append(head(position_features))
        return torch.stack(logits, dim=1)


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )
