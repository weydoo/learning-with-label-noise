"""Compact image classifier shared by the noisy-label experiments."""

from __future__ import annotations

import torch
from torch import nn


def image_spec(dataset: str) -> tuple[int, int]:
    """Return (channels, side length) for an archive name."""
    name = dataset.lower()
    if name.startswith("cifar"):
        return 3, 32
    if name.startswith("fashion"):
        return 1, 28
    raise ValueError(f"Unknown image dataset: {dataset}")


class SmallCNN(nn.Module):
    """A deliberately modest CNN for repeated runs on a laptop."""

    def __init__(self, in_channels: int, side: int, n_classes: int = 3) -> None:
        super().__init__()
        if side not in (28, 32):
            raise ValueError("Expected 28x28 or 32x32 images")
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        flat = 64 * (side // 4) ** 2
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model(dataset: str) -> SmallCNN:
    channels, side = image_spec(dataset)
    return SmallCNN(channels, side)
