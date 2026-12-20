from __future__ import annotations

from collections import Counter
from pathlib import Path

from src.datasets.splits import (
    load_or_create_bologna_splits,
    load_or_create_deeplense_splits,
)
from src.utils.config import load_config, resolve_path


def test_bologna_splits_disjoint_stratified_and_persistent(tmp_path: Path) -> None:
    cfg = load_config()
    mock_dir = resolve_path(cfg["paths"]["bologna_mock"])

    payload = load_or_create_bologna_splits(
        data_dir=mock_dir,
        splits_dir=tmp_path,
        mode="mock",
        seed=42,
        force=True,
    )
    splits = payload["splits"]

    train_ids = {r["id"] for r in splits["train"]}
    val_ids = {r["id"] for r in splits["val"]}
    test_ids = {r["id"] for r in splits["test"]}

    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0

    assert len(train_ids) == 84
    assert len(val_ids) == 18
    assert len(test_ids) == 18

    for part in ("train", "val", "test"):
        counts = Counter(r["label"] for r in splits[part])
        assert counts[0] == counts[1], f"Imbalanced Bologna {part} split: {counts}"

    reloaded = load_or_create_bologna_splits(
        data_dir=mock_dir, splits_dir=tmp_path, mode="mock", seed=42, force=False
    )
    assert reloaded["splits"] == splits


def test_deeplense_splits_disjoint_stratified_and_persistent(tmp_path: Path) -> None:
    cfg = load_config()
    mock_dir = resolve_path(cfg["paths"]["deeplense_mock"])

    payload = load_or_create_deeplense_splits(
        data_dir=mock_dir,
        splits_dir=tmp_path,
        mode="mock",
        seed=42,
        force=True,
    )
    splits = payload["splits"]

    train_paths = {r["rel_path"] for r in splits["train"]}
    val_paths = {r["rel_path"] for r in splits["val"]}
    test_paths = {r["rel_path"] for r in splits["test"]}

    assert len(train_paths & val_paths) == 0
    assert len(train_paths & test_paths) == 0
    assert len(val_paths & test_paths) == 0

    assert len(train_paths) == 126
    assert len(val_paths) == 27
    assert len(test_paths) == 27

    for part in ("train", "val", "test"):
        counts = Counter(r["label"] for r in splits[part])
        assert counts[0] == counts[1] == counts[2], f"Imbalanced DeepLense {part} split: {counts}"

    real_splits_dir = resolve_path(cfg["paths"]["splits_dir"])
    persisted = load_or_create_deeplense_splits(
        data_dir=mock_dir, splits_dir=real_splits_dir, mode="mock", seed=42, force=False
    )
    assert persisted["splits"] == splits


def test_tabular_pipeline_fits_only_on_train() -> None:
    import numpy as np
    from src.features.tabular_extractor import TabularFeaturePipeline

    rng = np.random.default_rng(42)
    X_train = rng.normal(loc=0.0, scale=1.0, size=(80, 120)).astype(np.float32)
    X_test_extreme = rng.normal(loc=500.0, scale=50.0, size=(20, 120)).astype(np.float32)

    pipe = TabularFeaturePipeline(n_components=50, random_state=42)
    Z_train = pipe.fit_transform(X_train)
    assert Z_train.shape == (80, 50)

    mean_before = pipe.scaler_.mean_.copy()
    components_before = pipe.pca_.components_.copy()

    Z_test = pipe.transform(X_test_extreme)
    assert Z_test.shape == (20, 50)
    assert np.array_equal(pipe.scaler_.mean_, mean_before)
    assert np.array_equal(pipe.pca_.components_, components_before)

    # Also verify structured (HOG + Physical) mode fits strictly on train
    P_train = rng.normal(loc=0.0, scale=1.0, size=(80, 30)).astype(np.float32)
    P_test_extreme = rng.normal(loc=999.0, scale=20.0, size=(20, 30)).astype(np.float32)
    pipe_s = TabularFeaturePipeline(n_components=40, random_state=42)
    Zs_train = pipe_s.fit_transform(X_train, X_phys_train=P_train)
    assert Zs_train.shape == (80, 70)
    p_mean_before = pipe_s.phys_scaler_.mean_.copy()
    Zs_test = pipe_s.transform(X_test_extreme, X_phys=P_test_extreme)
    assert Zs_test.shape == (20, 70)
    assert np.array_equal(pipe_s.phys_scaler_.mean_, p_mean_before)


def test_cgan_augmentation_touches_only_train_split(tmp_path: Path) -> None:
    import numpy as np
    from train_stage2_cnn import build_stage2_datasets

    cfg = load_config()
    mock_dir = resolve_path(cfg["paths"]["deeplense_mock"])
    split_payload = load_or_create_deeplense_splits(
        data_dir=mock_dir, splits_dir=tmp_path, mode="mock", seed=42, force=True
    )

    syn_dir = tmp_path / "synthetic_train"
    for cls in ("no_sub", "subhalo", "vortex"):
        cdir = syn_dir / cls
        cdir.mkdir(parents=True, exist_ok=True)
        for i in range(5):
            np.save(cdir / f"syn_{i}.npy", np.random.rand(64, 64).astype(np.float32))

    base_train, base_val, base_test, base_syn = build_stage2_datasets(mock_dir, split_payload, gan_aug_dir=None)
    aug_train, aug_val, aug_test, aug_syn = build_stage2_datasets(mock_dir, split_payload, gan_aug_dir=syn_dir)

    assert base_syn == 0
    assert aug_syn == 15
    assert len(aug_train) == len(base_train) + 15
    assert len(aug_val) == len(base_val)
    assert len(aug_test) == len(base_test)
    assert aug_val.sample_ids == base_val.sample_ids
    assert aug_test.sample_ids == base_test.sample_ids


