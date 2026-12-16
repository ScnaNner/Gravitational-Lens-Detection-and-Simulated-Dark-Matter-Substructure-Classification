from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


def _radial_intensity_stats(image_2d: np.ndarray, n_bins: int = 10) -> np.ndarray:
    h, w = image_2d.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.ogrid[:h, :w]
    radii = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    max_r = np.sqrt(cx**2 + cy**2) + 1e-8
    bin_edges = np.linspace(0.0, max_r, n_bins + 1)

    means = np.zeros(n_bins, dtype=np.float32)
    stds = np.zeros(n_bins, dtype=np.float32)
    for b in range(n_bins):
        mask = (radii >= bin_edges[b]) & (radii < bin_edges[b + 1])
        if np.any(mask):
            vals = image_2d[mask]
            means[b] = float(np.mean(vals))
            stds[b] = float(np.std(vals))

    # ring-to-core contrast ratios
    core_mean = float(means[0]) + 1e-6
    mid_ring_mean = float(np.max(means[2 : max(3, n_bins // 2 + 1)]))
    mid_ring_std = float(np.max(stds[2 : max(3, n_bins // 2 + 1)]))
    global_stats = np.array(
        [
            float(np.mean(image_2d)),
            float(np.std(image_2d)),
            float(np.percentile(image_2d, 95)),
            mid_ring_mean / core_mean,
            mid_ring_std / core_mean,
        ],
        dtype=np.float32,
    )
    return np.concatenate([means, stds, global_stats], axis=0)


def _color_index_stats(tensor_chw: np.ndarray) -> np.ndarray:
    g, r, i = tensor_chw[0], tensor_chw[1], tensor_chw[2]
    gr = g - r
    ri = r - i

    h, w = g.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    max_r = min(cy, cx)
    inner_mask = dist <= 0.22 * max_r
    annulus_mask = (dist > 0.25 * max_r) & (dist <= 0.60 * max_r)

    def _band_diff_features(diff: np.ndarray) -> list[float]:
        return [
            float(np.mean(diff)),
            float(np.std(diff)),
            float(np.mean(diff[inner_mask])) if np.any(inner_mask) else 0.0,
            float(np.mean(diff[annulus_mask])) if np.any(annulus_mask) else 0.0,
            float(np.std(diff[annulus_mask])) if np.any(annulus_mask) else 0.0,
        ]

    return np.array(_band_diff_features(gr) + _band_diff_features(ri), dtype=np.float32)


def extract_single_image_features(
    image: torch.Tensor | np.ndarray,
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (16, 16),
    cells_per_block: tuple[int, int] = (2, 2),
    radial_bins: int = 10,
) -> np.ndarray:
    arr = image.detach().cpu().numpy() if isinstance(image, torch.Tensor) else np.asarray(image)
    arr = arr.astype(np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]

    c, _, _ = arr.shape
    feature_parts: list[np.ndarray] = []

    for ch in range(c):
        plane = arr[ch]
        hog_vec = hog(
            plane,
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            block_norm="L2-Hys",
            feature_vector=True,
        ).astype(np.float32)
        rad_vec = _radial_intensity_stats(plane, n_bins=radial_bins)
        feature_parts.append(hog_vec)
        feature_parts.append(rad_vec)

    if c == 3:
        feature_parts.append(_color_index_stats(arr))

    return np.concatenate(feature_parts, axis=0)


def extract_dataset_raw_features(
    dataset: Dataset,
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (16, 16),
    cells_per_block: tuple[int, int] = (2, 2),
    radial_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    feats: list[np.ndarray] = []
    labels: list[int] = []
    for idx in range(len(dataset)):
        img, lbl = dataset[idx]
        feats.append(
            extract_single_image_features(
                img,
                orientations=orientations,
                pixels_per_cell=pixels_per_cell,
                cells_per_block=cells_per_block,
                radial_bins=radial_bins,
            )
        )
        labels.append(int(lbl))

    X = np.vstack(feats).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)
    return X, y


class TabularFeaturePipeline:
    """StandardScaler + PCA fit on training data only."""

    def __init__(self, n_components: int = 50, random_state: int = 42) -> None:
        self.n_components = int(n_components)
        self.random_state = int(random_state)
        self.scaler_: StandardScaler | None = None
        self.pca_: PCA | None = None
        self.is_fitted_: bool = False

    def fit(self, X_train: np.ndarray) -> "TabularFeaturePipeline":
        X_train = np.asarray(X_train, dtype=np.float64)
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_train)

        effective_components = min(self.n_components, X_scaled.shape[0], X_scaled.shape[1])
        self.pca_ = PCA(n_components=effective_components, random_state=self.random_state)
        self.pca_.fit(X_scaled)
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted_ or self.scaler_ is None or self.pca_ is None:
            raise RuntimeError("TabularFeaturePipeline must be fitted on training data before transform().")
        X_scaled = self.scaler_.transform(np.asarray(X, dtype=np.float64))
        return self.pca_.transform(X_scaled).astype(np.float32)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        self.fit(X_train)
        return self.transform(X_train)
