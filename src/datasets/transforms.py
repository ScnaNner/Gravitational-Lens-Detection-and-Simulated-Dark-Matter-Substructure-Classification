"""Dihedral D4 transforms (90-deg rotations and flips only)."""

from __future__ import annotations

import random
from typing import Callable, Sequence

import torch


class Random90Rotation:
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        k = random.randint(0, 3)
        if k == 0:
            return tensor
        return torch.rot90(tensor, k=k, dims=(-2, -1))


class RandomHorizontalFlip:
    def __init__(self, p: float = 0.5) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.p = float(p)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() < self.p:
            return torch.flip(tensor, dims=(-1,))
        return tensor


class RandomVerticalFlip:
    def __init__(self, p: float = 0.5) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.p = float(p)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() < self.p:
            return torch.flip(tensor, dims=(-2,))
        return tensor


class ComposeTransforms:
    def __init__(self, transforms: Sequence[Callable[[torch.Tensor], torch.Tensor]]) -> None:
        self.transforms = list(transforms)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        for fn in self.transforms:
            tensor = fn(tensor)
        return tensor


def get_d4_transforms(train: bool = True) -> Callable[[torch.Tensor], torch.Tensor] | None:
    if not train:
        return None
    return ComposeTransforms(
        [
            Random90Rotation(),
            RandomHorizontalFlip(p=0.5),
            RandomVerticalFlip(p=0.5),
        ]
    )
