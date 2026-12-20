"""Tabular astronomical feature extraction (HOG + radial + azimuthal Fourier + color) + Train-Only PCA.

Zero-Leakage Guarantee:
``StandardScaler`` and ``PCA`` are fit strictly inside ``fit`` / ``fit_transform``
on the 70% training split; validation and test splits are projected exclusively
via ``transform``. Physical morphological features (annular radial profiles,
azimuthal Fourier harmonics m=1..4, concentration, and multi-band color gradients)
are scaled separately from high-dimensional HOG-PCA so astrophysical signals are
never diluted by HOG bin variance.
"""

from __future__ import annotations

import numpy as np
import torch
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


def _radial_and_azimuthal_stats(image_2d: np.ndarray, n_bins: int = 12) -> np.ndarray:
    """Compute annular radial profiles + azimuthal Fourier harmonics (m=1..4) around center."""
    h, w = image_2d.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.mgrid[:h, :w]
    dy = yy - cy
    dx = xx - cx
    radii = np.sqrt(dx**2 + dy**2)
    angles = np.arctan2(dy, dx)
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

    # Azimuthal Fourier mode power (m = 1, 2, 3, 4) across inner, mid-ring, and outer annuli
    fourier_feats: list[float] = []
    min_half = min(cy, cx)
    for r_lo, r_hi in ((0.15, 0.35), (0.30, 0.55), (0.50, 0.80)):
        ann = (radii >= r_lo * min_half) & (radii < r_hi * min_half)
        if np.any(ann):
            vals = image_2d[ann]
            ang = angles[ann]
            denom = float(np.mean(np.abs(vals))) + 1e-6
            for m in (1, 2, 3, 4):
                c_m = float(np.mean(vals * np.cos(m * ang)))
                s_m = float(np.mean(vals * np.sin(m * ang)))
                fourier_feats.append(float(np.hypot(c_m, s_m)) / denom)
            fourier_feats.append(float(np.percentile(vals, 95) - np.percentile(vals, 50)))
        else:
            fourier_feats.extend([0.0] * 5)

    # Concentration & higher-order intensity statistics
    core_mean = float(means[0]) + 1e-6
    mid_ring_mean = float(np.max(means[2 : max(3, n_bins // 2 + 2)]))
    mid_ring_std = float(np.max(stds[2 : max(3, n_bins // 2 + 2)]))
    flat = image_2d.ravel()
    std_all = float(np.std(flat)) + 1e-6
    centered = (flat - float(np.mean(flat))) / std_all
    skewness = float(np.mean(centered**3))
    kurtosis = float(np.mean(centered**4))

    global_stats = np.array(
        [
            float(np.mean(flat)),
            std_all,
            float(np.percentile(flat, 90)),
            float(np.percentile(flat, 99)),
            mid_ring_mean / core_mean,
            mid_ring_std / core_mean,
            skewness,
            kurtosis,
        ],
        dtype=np.float32,
    )
    return np.concatenate([means, stds, np.asarray(fourier_feats, dtype=np.float32), global_stats], axis=0)


def _color_index_stats(tensor_chw: np.ndarray) -> np.ndarray:
    """Extract multi-band g-r and r-i astronomical color statistics for 3-band Stage 1 cutouts."""
    g, r, i = tensor_chw[0], tensor_chw[1], tensor_chw[2]
    gr = g - r
    ri = r - i

    h, w = g.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    max_r = min(cy, cx)
    inner_mask = dist <= 0.22 * max_r
    annulus_mask = (dist > 0.22 * max_r) & (dist <= 0.62 * max_r)

    def _band_diff_features(diff: np.ndarray) -> list[float]:
        in_mean = float(np.mean(diff[inner_mask])) if np.any(inner_mask) else 0.0
        ann_mean = float(np.mean(diff[annulus_mask])) if np.any(annulus_mask) else 0.0
        return [
            float(np.mean(diff)),
            float(np.std(diff)),
            in_mean,
            ann_mean,
            ann_mean - in_mean,  # Radial color gradient (blue arcs around red deflector)
            float(np.std(diff[annulus_mask])) if np.any(annulus_mask) else 0.0,
            float(np.percentile(diff[annulus_mask], 95)) if np.any(annulus_mask) else 0.0,
        ]

    return np.array(_band_diff_features(gr) + _band_diff_features(ri), dtype=np.float32)


def extract_single_image_split_features(
    image: torch.Tensor | np.ndarray,
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (16, 16),
    cells_per_block: tuple[int, int] = (2, 2),
    radial_bins: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(hog_features, physical_features)`` separately for one image."""
    arr = image.detach().cpu().numpy() if isinstance(image, torch.Tensor) else np.asarray(image)
    arr = arr.astype(np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]

    c, _, _ = arr.shape
    hog_parts: list[np.ndarray] = []
    phys_parts: list[np.ndarray] = []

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
        phys_vec = _radial_and_azimuthal_stats(plane, n_bins=radial_bins)
        hog_parts.append(hog_vec)
        phys_parts.append(phys_vec)

    if c == 3:
        phys_parts.append(_color_index_stats(arr))

    return np.concatenate(hog_parts, axis=0), np.concatenate(phys_parts, axis=0)


def extract_single_image_features(
    image: torch.Tensor | np.ndarray,
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (16, 16),
    cells_per_block: tuple[int, int] = (2, 2),
    radial_bins: int = 12,
) -> np.ndarray:
    """Extract concatenated HOG + radial/azimuthal + color features for one image."""
    hog_vec, phys_vec = extract_single_image_split_features(
        image,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        radial_bins=radial_bins,
    )
    return np.concatenate([hog_vec, phys_vec], axis=0)


def extract_dataset_raw_features(
    dataset: Dataset,
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (16, 16),
    cells_per_block: tuple[int, int] = (2, 2),
    radial_bins: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterate deterministically over a Dataset and build concatenated raw (X, y) matrices."""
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


def extract_dataset_structured_features(
    dataset: Dataset,
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (16, 16),
    cells_per_block: tuple[int, int] = (2, 2),
    radial_bins: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(X_hog, X_phys, y)`` so PCA compresses HOG without diluting physical features."""
    hog_rows: list[np.ndarray] = []
    phys_rows: list[np.ndarray] = []
    labels: list[int] = []
    for idx in range(len(dataset)):
        img, lbl = dataset[idx]
        h_vec, p_vec = extract_single_image_split_features(
            img,
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            radial_bins=radial_bins,
        )
        hog_rows.append(h_vec)
        phys_rows.append(p_vec)
        labels.append(int(lbl))

    return (
        np.vstack(hog_rows).astype(np.float32),
        np.vstack(phys_rows).astype(np.float32),
        np.asarray(labels, dtype=np.int64),
    )


class TabularFeaturePipeline:
    """Train-only StandardScaler + PCA pipeline (supports both plain matrix and HOG+Physical split)."""

    def __init__(self, n_components: int = 40, random_state: int = 42) -> None:
        self.n_components = int(n_components)
        self.random_state = int(random_state)
        self.scaler_: StandardScaler | None = None
        self.pca_: PCA | None = None
        self.phys_scaler_: StandardScaler | None = None
        self.is_fitted_: bool = False

    def fit(self, X_train: np.ndarray, X_phys_train: np.ndarray | None = None) -> "TabularFeaturePipeline":
        """Fit StandardScaler and PCA strictly on the training partition."""
        X_train = np.asarray(X_train, dtype=np.float64)
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_train)

        effective_components = min(self.n_components, X_scaled.shape[0], X_scaled.shape[1])
        self.pca_ = PCA(n_components=effective_components, random_state=self.random_state)
        self.pca_.fit(X_scaled)

        if X_phys_train is not None:
            self.phys_scaler_ = StandardScaler()
            self.phys_scaler_.fit(np.asarray(X_phys_train, dtype=np.float64))
        else:
            self.phys_scaler_ = None

        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray, X_phys: np.ndarray | None = None) -> np.ndarray:
        """Transform features using the frozen training StandardScaler and PCA."""
        if not self.is_fitted_ or self.scaler_ is None or self.pca_ is None:
            raise RuntimeError("TabularFeaturePipeline must be fitted on training data before transform().")
        X_scaled = self.scaler_.transform(np.asarray(X, dtype=np.float64))
        Z = self.pca_.transform(X_scaled).astype(np.float32)

        if self.phys_scaler_ is not None:
            if X_phys is None:
                raise ValueError("X_phys must be provided because pipeline was fitted with X_phys_train.")
            Z_phys = self.phys_scaler_.transform(np.asarray(X_phys, dtype=np.float64)).astype(np.float32)
            return np.concatenate([Z, Z_phys], axis=1)
        return Z

    def fit_transform(self, X_train: np.ndarray, X_phys_train: np.ndarray | None = None) -> np.ndarray:
        self.fit(X_train, X_phys_train=X_phys_train)
        return self.transform(X_train, X_phys=X_phys_train)
