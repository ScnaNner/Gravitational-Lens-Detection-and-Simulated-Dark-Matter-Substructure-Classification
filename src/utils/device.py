from __future__ import annotations

from typing import Any

import torch


def get_device(prefer_device: str | None = None) -> torch.device:
    """Pick CUDA, then MPS, then CPU."""
    if prefer_device:
        requested = prefer_device.lower().strip()
        if requested == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if requested == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if requested == "cpu":
            return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_dataloader_kwargs(device: torch.device, num_workers: int = 0) -> dict[str, Any]:
    # pin_memory only helps on CUDA
    return {
        "num_workers": max(0, int(num_workers)),
        "pin_memory": device.type == "cuda",
    }
