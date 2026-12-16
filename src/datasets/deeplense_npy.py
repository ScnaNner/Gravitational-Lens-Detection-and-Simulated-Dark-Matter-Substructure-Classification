from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

DEEPLENSE_CLASSES: tuple[str, str, str] = ("no_sub", "subhalo", "vortex")
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(DEEPLENSE_CLASSES)}
IDX_TO_CLASS: dict[int, str] = {i: name for i, name in enumerate(DEEPLENSE_CLASSES)}


def load_npy_image(path: Path) -> np.ndarray:
    try:
        raw = np.load(path, allow_pickle=False)
    except ValueError:
        raw = np.load(path, allow_pickle=True)

    # some DeepLense files store (image, metadata) as object arrays
    if isinstance(raw, np.ndarray) and raw.dtype == object:
        if raw.ndim == 0:
            raw = raw.item()
        elif len(raw) > 0:
            raw = raw[0]

    if isinstance(raw, (tuple, list)):
        raw = raw[0]
    elif isinstance(raw, dict):
        for key in ("image", "img", "data", "arr_0"):
            if key in raw:
                raw = raw[key]
                break
        else:
            raw = next(iter(raw.values()))

    arr = np.asarray(raw, dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D image array in {path}, got shape {arr.shape}")
    return arr


def preprocess_deeplense_array(
    raw_array: np.ndarray,
    target_size: int = 64,
    for_gan: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Clean NaNs, resize to target_size, and scale to [0, 1] or [-1, 1]."""
    arr = np.asarray(raw_array, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    if tensor.shape[-2:] != (target_size, target_size):
        tensor = F.interpolate(
            tensor,
            size=(target_size, target_size),
            mode="bilinear",
            align_corners=False,
        )
    tensor = tensor.squeeze(0)  # (1, target_size, target_size)

    vmin = float(tensor.min().item())
    vmax = float(tensor.max().item())
    if vmax - vmin > eps:
        tensor = (tensor - vmin) / (vmax - vmin)
    else:
        tensor = torch.zeros_like(tensor)

    tensor = torch.clamp(tensor, 0.0, 1.0)
    if for_gan:
        tensor = tensor * 2.0 - 1.0
        tensor = torch.clamp(tensor, -1.0, 1.0)

    return tensor.to(dtype=torch.float32)


def discover_deeplense_records(root_dir: str | Path) -> list[dict[str, Any]]:
    # supports flat {class}/*.npy or nested {train,val}/{class}/*.npy
    root = Path(root_dir)
    records: list[dict[str, Any]] = []

    search_roots: list[Path] = []
    if any((root / cls).is_dir() for cls in DEEPLENSE_CLASSES):
        search_roots.append(root)
    else:
        for sub in sorted(root.iterdir()) if root.exists() else []:
            if sub.is_dir() and any((sub / cls).is_dir() for cls in DEEPLENSE_CLASSES):
                search_roots.append(sub)

    for base in search_roots:
        for cls_name in DEEPLENSE_CLASSES:
            cls_dir = base / cls_name
            if not cls_dir.is_dir():
                continue
            for npy_path in sorted(cls_dir.glob("*.npy")):
                rel_path = npy_path.relative_to(root).as_posix()
                records.append(
                    {
                        "id": rel_path,
                        "rel_path": rel_path,
                        "class_name": cls_name,
                        "label": CLASS_TO_IDX[cls_name],
                    }
                )

    if not records:
        raise FileNotFoundError(
            f"No DeepLense .npy files found under {root} for classes {DEEPLENSE_CLASSES}"
        )
    return records


class DeepLenseNPYDataset(Dataset):
    """Single-band (1, 64, 64) DeepLense .npy dataset."""

    def __init__(
        self,
        root_dir: str | Path,
        records: Sequence[dict[str, Any]] | None = None,
        target_size: int = 64,
        for_gan: bool = False,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.target_size = int(target_size)
        self.for_gan = bool(for_gan)
        self.transform = transform

        if records is not None:
            self.records = [
                {
                    "id": str(r.get("id", r["rel_path"])),
                    "rel_path": str(r["rel_path"]),
                    "label": int(r["label"]),
                    "class_name": str(r.get("class_name", IDX_TO_CLASS[int(r["label"])])),
                }
                for r in records
            ]
        else:
            self.records = discover_deeplense_records(self.root_dir)

    def __len__(self) -> int:
        return len(self.records)

    @property
    def sample_ids(self) -> list[str]:
        return [r["id"] for r in self.records]

    @property
    def file_paths(self) -> list[Path]:
        return [self.root_dir / r["rel_path"] for r in self.records]

    @property
    def labels(self) -> list[int]:
        return [r["label"] for r in self.records]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        npy_path = self.root_dir / rec["rel_path"]
        raw = load_npy_image(npy_path)
        tensor = preprocess_deeplense_array(
            raw, target_size=self.target_size, for_gan=self.for_gan
        )

        if self.transform is not None:
            tensor = self.transform(tensor)

        return tensor, rec["label"]
