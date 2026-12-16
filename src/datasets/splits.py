from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.datasets.deeplense_npy import discover_deeplense_records


def _validate_disjoint_splits(split_dict: dict[str, list[dict[str, Any]]]) -> None:
    train_ids = {r["id"] for r in split_dict["train"]}
    val_ids = {r["id"] for r in split_dict["val"]}
    test_ids = {r["id"] for r in split_dict["test"]}

    tv = train_ids & val_ids
    tt = train_ids & test_ids
    vt = val_ids & test_ids
    if tv or tt or vt:
        raise ValueError(
            f"Data leakage detected between splits! "
            f"train∩val={len(tv)}, train∩test={len(tt)}, val∩test={len(vt)}"
        )


def stratified_70_15_15_split(
    records: Sequence[dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    indices = np.arange(len(records))
    labels = np.array([int(r["label"]) for r in records], dtype=np.int64)

    holdout_ratio = val_ratio + test_ratio
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=holdout_ratio,
        stratify=labels,
        random_state=int(seed),
    )

    relative_test = test_ratio / holdout_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test,
        stratify=labels[temp_idx],
        random_state=int(seed),
    )

    def _select(idxs: np.ndarray) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        for i in sorted(int(x) for x in idxs):
            entry = dict(records[i])
            entry["index"] = i
            selected.append(entry)
        return selected

    splits = {
        "train": _select(train_idx),
        "val": _select(val_idx),
        "test": _select(test_idx),
    }
    _validate_disjoint_splits(splits)
    return splits


def load_or_create_bologna_splits(
    data_dir: str | Path,
    splits_dir: str | Path,
    mode: str = "real",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    splits_path = Path(splits_dir) / f"bologna_{mode}_splits.json"
    if splits_path.exists() and not force:
        with splits_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        _validate_disjoint_splits(payload["splits"])
        return payload

    catalog_path = Path(data_dir) / "catalog.csv"
    if not catalog_path.exists():
        raise FileNotFoundError(f"Bologna catalog not found at {catalog_path}")
    df = pd.read_csv(catalog_path)
    records = [
        {"id": str(row["ID"]), "label": int(row["is_lens"])}
        for _, row in df.iterrows()
    ]

    splits = stratified_70_15_15_split(
        records=records,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    payload = {
        "dataset": "bologna_kids",
        "data_mode": mode,
        "seed": int(seed),
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": splits,
    }
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    with splits_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


def load_or_create_deeplense_splits(
    data_dir: str | Path,
    splits_dir: str | Path,
    mode: str = "real",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    splits_path = Path(splits_dir) / f"deeplense_{mode}_splits.json"
    if splits_path.exists() and not force:
        with splits_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        _validate_disjoint_splits(payload["splits"])
        return payload

    records = discover_deeplense_records(data_dir)
    splits = stratified_70_15_15_split(
        records=records,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    payload = {
        "dataset": "deeplense",
        "data_mode": mode,
        "seed": int(seed),
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": splits,
    }
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    with splits_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload
