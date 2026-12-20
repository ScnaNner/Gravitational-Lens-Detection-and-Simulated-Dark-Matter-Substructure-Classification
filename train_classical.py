#!/usr/bin/env python3
"""CLI entry point for Classical ML baselines (RBF SVM & Random Forest) on Stage 1 or Stage 2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[0]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.bologna_fits import BolognaFITSDataset
from src.datasets.deeplense_npy import DeepLenseNPYDataset
from src.datasets.splits import load_or_create_bologna_splits, load_or_create_deeplense_splits
from src.features.tabular_extractor import TabularFeaturePipeline, extract_dataset_structured_features
from src.models.classical_ml import train_random_forest, train_rbf_svm
from src.utils.config import load_config, resolve_path
from src.utils.metrics import compute_classification_metrics
from src.utils.plotting import plot_confusion_matrix, plot_pr_curves, plot_roc_curves
from src.utils.seed import seed_everything


def _build_stage_datasets(stage: int, cfg: dict[str, Any], mock_data: bool):
    data_mode = "mock" if mock_data else "real"
    splits_dir = resolve_path(cfg["paths"]["splits_dir"])
    ratios = cfg["splits"]
    seed = int(cfg["project"]["seed"])

    if stage == 1:
        data_dir = resolve_path(cfg["paths"]["bologna_mock" if mock_data else "bologna_real"])
        split_payload = load_or_create_bologna_splits(
            data_dir=data_dir,
            splits_dir=splits_dir,
            mode=data_mode,
            train_ratio=float(ratios["train_ratio"]),
            val_ratio=float(ratios["val_ratio"]),
            test_ratio=float(ratios["test_ratio"]),
            seed=seed,
        )
        corner_size = int(cfg["stage1"]["sky_corner_size"])
        train_ds = BolognaFITSDataset(data_dir, records=split_payload["splits"]["train"], corner_size=corner_size)
        val_ds = BolognaFITSDataset(data_dir, records=split_payload["splits"]["val"], corner_size=corner_size)
        test_ds = BolognaFITSDataset(data_dir, records=split_payload["splits"]["test"], corner_size=corner_size)
        stage_meta = cfg["stage1"]
        ppc = tuple(cfg["classical_ml"]["hog"]["pixels_per_cell_stage1"])
    elif stage == 2:
        data_dir = resolve_path(cfg["paths"]["deeplense_mock" if mock_data else "deeplense_real"])
        split_payload = load_or_create_deeplense_splits(
            data_dir=data_dir,
            splits_dir=splits_dir,
            mode=data_mode,
            train_ratio=float(ratios["train_ratio"]),
            val_ratio=float(ratios["val_ratio"]),
            test_ratio=float(ratios["test_ratio"]),
            seed=seed,
        )
        img_size = int(cfg["stage2"]["mock_image_size"] if mock_data else cfg["stage2"]["image_size"])
        train_ds = DeepLenseNPYDataset(data_dir, records=split_payload["splits"]["train"], target_size=img_size, for_gan=False)
        val_ds = DeepLenseNPYDataset(data_dir, records=split_payload["splits"]["val"], target_size=img_size, for_gan=False)
        test_ds = DeepLenseNPYDataset(data_dir, records=split_payload["splits"]["test"], target_size=img_size, for_gan=False)
        stage_meta = cfg["stage2"]
        ppc = (8, 8) if mock_data else tuple(cfg["classical_ml"]["hog"]["pixels_per_cell_stage2"])
    else:
        raise ValueError(f"Unsupported stage: {stage}. Expected 1 or 2.")

    return train_ds, val_ds, test_ds, stage_meta, ppc, data_mode


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Classical ML baselines (SVM & Random Forest).")
    parser.add_argument("--stage", type=int, required=True, choices=[1, 2], help="Pipeline stage: 1 or 2.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--mock-data", action="store_true", help="Run on synthetic mock datasets.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)

    train_ds, val_ds, test_ds, stage_meta, ppc, data_mode = _build_stage_datasets(
        stage=args.stage, cfg=cfg, mock_data=args.mock_data
    )
    num_classes = int(stage_meta["num_classes"])
    class_names = list(stage_meta["class_names"])

    hog_cfg = cfg["classical_ml"]["hog"]
    extract_kwargs = {
        "orientations": int(hog_cfg["orientations"]),
        "pixels_per_cell": (int(ppc[0]), int(ppc[1])),
        "cells_per_block": tuple(int(v) for v in hog_cfg["cells_per_block"]),
        "radial_bins": int(cfg["classical_ml"]["radial_bins"]),
    }

    print(f"[Stage {args.stage} | {data_mode}] Extracting HOG + azimuthal Fourier + radial + color features...")
    X_hog_tr, X_phys_tr, y_train = extract_dataset_structured_features(train_ds, **extract_kwargs)
    X_hog_va, X_phys_va, y_val = extract_dataset_structured_features(val_ds, **extract_kwargs)
    X_hog_te, X_phys_te, y_test = extract_dataset_structured_features(test_ds, **extract_kwargs)

    # Zero-Leakage: Fit StandardScaler + PCA(40) on HOG + StandardScaler on physical stats strictly on train
    pipeline = TabularFeaturePipeline(
        n_components=int(cfg["classical_ml"]["pca_components"]),
        random_state=seed,
    )
    X_train = pipeline.fit_transform(X_hog_tr, X_phys_train=X_phys_tr)
    X_val = pipeline.transform(X_hog_va, X_phys=X_phys_va)
    X_test = pipeline.transform(X_hog_te, X_phys=X_phys_te)
    print(
        f"[Stage {args.stage} | {data_mode}] Feature matrix shapes: "
        f"HOG={X_hog_tr.shape[1]}->PCA({pipeline.pca_.n_components_}) + Phys={X_phys_tr.shape[1]} "
        f"=> Total={X_train.shape[1]} (train={len(y_train)}, val={len(y_val)}, test={len(y_test)})"
    )

    out_dir = resolve_path(cfg["paths"]["outputs_dir"]) / "classical"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_mock" if args.mock_data else ""

    svm_cfg = cfg["classical_ml"]["svm_grid"]
    svm_model, svm_cv = train_rbf_svm(
        X_train,
        y_train,
        num_classes=num_classes,
        c_grid=svm_cfg["C"],
        gamma_grid=svm_cfg["gamma"],
        cv_folds=int(cfg["classical_ml"]["cv_folds"]),
        seed=seed,
    )

    rf_cfg = cfg["classical_ml"]["rf"]
    rf_model, rf_cv = train_random_forest(
        X_train,
        y_train,
        num_classes=num_classes,
        n_estimators=int(rf_cfg["n_estimators"]),
        max_depth_grid=rf_cfg["grid"]["max_depth"],
        min_samples_split_grid=rf_cfg["grid"]["min_samples_split"],
        cv_folds=int(cfg["classical_ml"]["cv_folds"]),
        seed=seed,
    )

    models = [
        ("rbf_svm", "RBF SVM", svm_model, svm_cv),
        ("random_forest", "Random Forest", rf_model, rf_cv),
    ]

    roc_payload: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for slug, display_name, estimator, cv_info in models:
        val_prob = estimator.predict_proba(X_val)
        test_prob = estimator.predict_proba(X_test)

        val_metrics = compute_classification_metrics(y_val, val_prob, num_classes, class_names)
        test_metrics = compute_classification_metrics(y_test, test_prob, num_classes, class_names)
        roc_payload[display_name] = (y_test, test_prob)

        result = {
            "stage": args.stage,
            "dataset": stage_meta["name"],
            "model": slug,
            "display_name": display_name,
            "model_family": "classical_ml",
            "augmented": False,
            "data_mode": data_mode,
            "pca_components": int(pipeline.pca_.n_components_),
            "physical_features": int(X_phys_tr.shape[1]),
            "total_features": int(X_train.shape[1]),
            "cv": cv_info,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "predictions": {
                "y_true": y_test.tolist(),
                "y_prob": test_prob.tolist(),
            },
        }
        json_path = out_dir / f"stage{args.stage}_{slug}{suffix}.json"
        with json_path.open("w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)

        cm_path = out_dir / f"stage{args.stage}_{slug}{suffix}_cm.png"
        plot_confusion_matrix(
            cm=test_metrics["confusion_matrix"],
            class_names=class_names,
            title=f"Stage {args.stage} ({data_mode}) — {display_name} Confusion Matrix",
            save_path=cm_path,
        )

        print(
            f"[Stage {args.stage} | {display_name}] Test ROC-AUC={test_metrics['roc_auc']:.4f} | "
            f"PR-AUC={test_metrics['pr_auc']:.4f} | Macro-F1={test_metrics['macro_f1']:.4f} | "
            f"Acc={test_metrics['accuracy']:.4f}"
            + (
                f" | TPR@1%FPR={test_metrics['tpr_at_1pct_fpr']:.4f}"
                if test_metrics["tpr_at_1pct_fpr"] is not None
                else ""
            )
        )

    plot_roc_curves(
        roc_payload,
        num_classes=num_classes,
        title=f"Stage {args.stage} ({data_mode}) — Classical ML ROC Curves",
        save_path=out_dir / f"stage{args.stage}_classical{suffix}_roc.png",
    )
    plot_pr_curves(
        roc_payload,
        num_classes=num_classes,
        title=f"Stage {args.stage} ({data_mode}) — Classical ML PR Curves",
        save_path=out_dir / f"stage{args.stage}_classical{suffix}_pr.png",
    )
    print(f"[Stage {args.stage} | {data_mode}] Saved metrics JSON and plots to {out_dir}")


if __name__ == "__main__":
    main()
