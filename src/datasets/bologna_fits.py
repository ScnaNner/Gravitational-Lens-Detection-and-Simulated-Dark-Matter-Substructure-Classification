from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import torch
from astropy.io import fits
from torch.utils.data import Dataset

BANDS: tuple[str, str, str] = ("g", "r", "i")


def estimate_sky_sigma(image: np.ndarray, corner_size: int = 15) -> float:
    # estimate sky noise from outer corners
    h, w = image.shape[-2], image.shape[-1]
    c = max(1, min(int(corner_size), h // 2, w // 2))
    corners = np.concatenate(
        [
            image[:c, :c].ravel(),
            image[:c, -c:].ravel(),
            image[-c:, :c].ravel(),
            image[-c:, -c:].ravel(),
        ]
    )
    sigma = float(np.std(corners))
    if not np.isfinite(sigma):
        return 0.0
    return sigma


def preprocess_fits_band(raw_band: np.ndarray, corner_size: int = 15, eps: float = 1e-8) -> np.ndarray:
    """Clean NaNs, arcsinh stretch by sky noise, and scale to [0, 1]."""
    arr = np.asarray(raw_band, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    sigma_sky = estimate_sky_sigma(arr, corner_size=corner_size)
    scaled = np.arcsinh(arr / (3.0 * sigma_sky + eps)).astype(np.float32)

    vmin = float(scaled.min())
    vmax = float(scaled.max())
    if vmax - vmin > eps:
        normed = (scaled - vmin) / (vmax - vmin)
    else:
        normed = np.zeros_like(scaled, dtype=np.float32)

    return np.clip(normed, 0.0, 1.0).astype(np.float32)


def _resolve_fits_path(root_dir: Path, band: str, obj_id: str) -> Path:
    band_dir = root_dir / f"{band}_band"
    candidates = [
        band_dir / f"{obj_id}.fits",
        band_dir / f"{obj_id}.fits.gz",
        band_dir / f"{obj_id}_{band}.fits",
        band_dir / f"{obj_id}_{band}.fits.gz",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not locate {band}-band FITS file for object '{obj_id}' in {band_dir}"
    )


def _read_fits_array(path: Path) -> np.ndarray:
    with fits.open(path, memmap=False) as hdul:
        data = None
        for hdu in hdul:
            if hdu.data is not None:
                data = hdu.data
                break
        if data is None:
            raise ValueError(f"FITS file contains no image data: {path}")
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim > 2:
            arr = np.squeeze(arr)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D FITS cutout in {path}, got shape {arr.shape}")
        return arr


class BolognaFITSDataset(Dataset):
    """3-band (g, r, i) FITS dataset returning (3, 101, 101) tensors in [0, 1]."""

    def __init__(
        self,
        root_dir: str | Path,
        records: Sequence[dict[str, Any]] | None = None,
        catalog_filename: str = "catalog.csv",
        corner_size: int = 15,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.corner_size = int(corner_size)
        self.transform = transform

        if records is not None:
            self.records = [
                {"id": str(r["id"]), "label": int(r["label"])} for r in records
            ]
        else:
            catalog_path = self.root_dir / catalog_filename
            if not catalog_path.exists():
                raise FileNotFoundError(f"Bologna catalog not found: {catalog_path}")
            df = pd.read_csv(catalog_path)
            if "ID" not in df.columns or "is_lens" not in df.columns:
                raise ValueError(
                    f"Catalog {catalog_path} must contain 'ID' and 'is_lens' columns; "
                    f"found {list(df.columns)}"
                )
            self.records = [
                {"id": str(row["ID"]), "label": int(row["is_lens"])}
                for _, row in df.iterrows()
            ]

    def __len__(self) -> int:
        return len(self.records)

    @property
    def sample_ids(self) -> list[str]:
        return [r["id"] for r in self.records]

    @property
    def labels(self) -> list[int]:
        return [r["label"] for r in self.records]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        obj_id = rec["id"]
        label = rec["label"]

        channels: list[np.ndarray] = []
        for band in BANDS:
            fits_path = _resolve_fits_path(self.root_dir, band, obj_id)
            raw = _read_fits_array(fits_path)
            channels.append(preprocess_fits_band(raw, corner_size=self.corner_size))

        stacked = np.stack(channels, axis=0)  # (3, H, W)
        tensor = torch.from_numpy(stacked).to(dtype=torch.float32)

        if self.transform is not None:
            tensor = self.transform(tensor)

        return tensor, label
