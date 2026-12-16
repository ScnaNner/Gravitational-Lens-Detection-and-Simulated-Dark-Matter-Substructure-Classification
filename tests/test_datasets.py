from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from astropy.io import fits

from src.datasets.bologna_fits import BolognaFITSDataset, preprocess_fits_band
from src.datasets.deeplense_npy import (
    DeepLenseNPYDataset,
    load_npy_image,
    preprocess_deeplense_array,
)
from src.datasets.transforms import (
    Random90Rotation,
    RandomHorizontalFlip,
    RandomVerticalFlip,
    get_d4_transforms,
)
from src.utils.config import load_config, resolve_path


def test_bologna_dataset_shapes_and_bounds() -> None:
    cfg = load_config()
    mock_dir = resolve_path(cfg["paths"]["bologna_mock"])
    ds = BolognaFITSDataset(mock_dir, transform=get_d4_transforms(train=False))

    assert len(ds) == 120
    for idx in (0, 10, 55, 119):
        tensor, label = ds[idx]
        assert tensor.shape == (3, 101, 101)
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()
        assert float(tensor.min()) >= 0.0
        assert float(tensor.max()) <= 1.0
        assert label in (0, 1)


def test_bologna_nan_inf_sanitization() -> None:
    raw = np.random.default_rng(0).normal(size=(101, 101)).astype(np.float32)
    raw[0, 0] = np.nan
    raw[50, 50] = np.inf
    raw[100, 100] = -np.inf

    out = preprocess_fits_band(raw, corner_size=15)
    assert out.shape == (101, 101)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0


def test_deeplense_dataset_cnn_and_gan_bounds() -> None:
    cfg = load_config()
    mock_dir = resolve_path(cfg["paths"]["deeplense_mock"])

    ds_cnn = DeepLenseNPYDataset(mock_dir, target_size=64, for_gan=False)
    ds_gan = DeepLenseNPYDataset(mock_dir, target_size=64, for_gan=True)

    assert len(ds_cnn) == 180
    assert len(ds_gan) == 180

    for idx in (0, 60, 120, 179):
        t_cnn, label_cnn = ds_cnn[idx]
        t_gan, label_gan = ds_gan[idx]
        assert label_cnn == label_gan and label_cnn in (0, 1, 2)

        assert t_cnn.shape == (1, 64, 64)
        assert t_cnn.dtype == torch.float32
        assert torch.isfinite(t_cnn).all()
        assert float(t_cnn.min()) >= 0.0
        assert float(t_cnn.max()) <= 1.0

        assert t_gan.shape == (1, 64, 64)
        assert t_gan.dtype == torch.float32
        assert torch.isfinite(t_gan).all()
        assert float(t_gan.min()) >= -1.0
        assert float(t_gan.max()) <= 1.0
        assert torch.allclose(t_gan, t_cnn * 2.0 - 1.0, atol=1e-5)


def test_deeplense_150x150_resize_and_pickle_array(tmp_path: Path) -> None:
    raw_150 = np.linspace(0.0, 10.0, 150 * 150, dtype=np.float32).reshape(150, 150)
    raw_150[10, 10] = np.nan
    raw_150[20, 20] = np.inf
    out = preprocess_deeplense_array(raw_150, target_size=64, for_gan=False)
    assert out.shape == (1, 64, 64)
    assert torch.isfinite(out).all()
    assert 0.0 <= float(out.min()) <= float(out.max()) <= 1.0

    # pickled object array format
    obj_arr = np.empty(2, dtype=object)
    obj_arr[0] = raw_150
    obj_arr[1] = {"mass": 1e9}
    npy_path = tmp_path / "pickled_sample.npy"
    np.save(npy_path, obj_arr, allow_pickle=True)

    loaded = load_npy_image(npy_path)
    assert loaded.shape == (150, 150)


def test_d4_transforms_preserve_exact_pixel_multiset() -> None:
    x = torch.arange(3 * 16 * 16, dtype=torch.float32).reshape(3, 16, 16)
    expected_sorted = torch.sort(x.flatten()).values

    for transform in (
        Random90Rotation(),
        RandomHorizontalFlip(p=1.0),
        RandomVerticalFlip(p=1.0),
        get_d4_transforms(train=True),
    ):
        assert transform is not None
        y = transform(x)
        assert y.shape == x.shape
        assert torch.equal(torch.sort(y.flatten()).values, expected_sorted)

    assert get_d4_transforms(train=False) is None
