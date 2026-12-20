#!/usr/bin/env python3
"""CLI entry point for Stage 2 (DeepLense) CNN training: Real vs. Real + cGAN augmentation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[0]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.deeplense_npy import DeepLenseNPYDataset
from src.datasets.splits import load_or_create_deeplense_splits
from src.datasets.transforms import get_d4_transforms
from src.engine.trainer import CNNTrainer, build_lr_scheduler
from src.models.cnn_models import build_cnn
from src.models.losses import build_loss
from src.utils.config import load_config, resolve_path
from src.utils.device import get_dataloader_kwargs, get_device
from src.utils.plotting import plot_confusion_matrix, plot_roc_curves
from src.utils.seed import seed_everything


def build_stage2_datasets(
    data_dir: Path,
    split_payload: dict[str, Any],
    image_size: int = 128,
    gan_aug_dir: Path | None = None,
) -> tuple[Dataset, DeepLenseNPYDataset, DeepLenseNPYDataset, int]:
    """Build Stage 2 datasets, concatenating cGAN samples STRICTLY into training only."""
    train_transform = get_d4_transforms(train=True)
    real_train_ds = DeepLenseNPYDataset(
        data_dir,
        records=split_payload["splits"]["train"],
        target_size=image_size,
        for_gan=False,
        transform=train_transform,
    )
    val_ds = DeepLenseNPYDataset(
        data_dir,
        records=split_payload["splits"]["val"],
        target_size=image_size,
        for_gan=False,
        transform=get_d4_transforms(train=False),
    )
    test_ds = DeepLenseNPYDataset(
        data_dir,
        records=split_payload["splits"]["test"],
        target_size=image_size,
        for_gan=False,
        transform=get_d4_transforms(train=False),
    )

    synthetic_count = 0
    if gan_aug_dir is not None:
        syn_ds = DeepLenseNPYDataset(
            gan_aug_dir,
            records=None,
            target_size=image_size,
            for_gan=False,
            transform=train_transform,
        )
        synthetic_count = len(syn_ds)
        train_ds: Dataset = ConcatDataset([real_train_ds, syn_ds])
    else:
        train_ds = real_train_ds

    return train_ds, val_ds, test_ds, synthetic_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 DeepLense Dark Matter CNN.")
    parser.add_argument("--model", type=str, required=True, choices=["resnet18", "densenet121"])
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet pretrained weights.")
    parser.add_argument("--resume", action="store_true", help="Resume weights from existing best checkpoint if present.")
    parser.add_argument("--no-tta", action="store_true", help="Disable D4 test-time augmentation.")
    parser.add_argument(
        "--gan-aug-dir",
        type=str,
        default=None,
        help="Optional directory of cGAN-generated synthetic .npy images concatenated ONLY into training.",
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--mock-data", action="store_true", help="Run on synthetic mock DeepLense dataset.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)
    device = get_device()

    data_mode = "mock" if args.mock_data else "real"
    data_dir = resolve_path(cfg["paths"]["deeplense_mock" if args.mock_data else "deeplense_real"])
    splits_dir = resolve_path(cfg["paths"]["splits_dir"])
    ratios = cfg["splits"]

    split_payload = load_or_create_deeplense_splits(
        data_dir=data_dir,
        splits_dir=splits_dir,
        mode=data_mode,
        train_ratio=float(ratios["train_ratio"]),
        val_ratio=float(ratios["val_ratio"]),
        test_ratio=float(ratios["test_ratio"]),
        seed=seed,
    )

    stage_cfg = cfg["stage2"]
    image_size = int(stage_cfg["mock_image_size"] if args.mock_data else stage_cfg["image_size"])
    num_classes = int(stage_cfg["num_classes"])
    class_names = list(stage_cfg["class_names"])
    gan_aug_path = resolve_path(args.gan_aug_dir) if args.gan_aug_dir else None

    train_ds, val_ds, test_ds, synthetic_count = build_stage2_datasets(
        data_dir=data_dir,
        split_payload=split_payload,
        image_size=image_size,
        gan_aug_dir=gan_aug_path,
    )

    cnn_cfg = cfg["cnn"]
    model_cfg = cnn_cfg["configs"][args.model]
    epochs = int(args.epochs if args.epochs is not None else cnn_cfg["epochs"])
    batch_size = int(args.batch_size if args.batch_size is not None else cnn_cfg["batch_size"])
    lr = float(args.lr if args.lr is not None else model_cfg["lr"])
    weight_decay = float(model_cfg["weight_decay"])
    pretrained = bool(args.pretrained or cnn_cfg.get("pretrained", False))
    preserve_stem = bool(cnn_cfg.get("preserve_spatial_stem", True))
    use_tta = bool(cnn_cfg.get("use_tta", True) and not args.no_tta)

    dl_kwargs = get_dataloader_kwargs(device, num_workers=int(cfg["hardware"]["num_workers"]))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **dl_kwargs)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, **dl_kwargs)

    model = build_cnn(
        model_name=args.model,
        in_channels=int(stage_cfg["in_channels"]),
        num_classes=num_classes,
        dropout=float(model_cfg["dropout"]),
        pretrained=pretrained,
        preserve_spatial_stem=preserve_stem,
    )
    criterion = build_loss(
        loss_name=str(model_cfg["loss"]),
        focal_gamma=float(model_cfg.get("focal_gamma", 2.0)),
        label_smoothing=float(model_cfg.get("label_smoothing", 0.0)),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup_epochs = 0 if args.resume else int(cnn_cfg.get("warmup_epochs", 2))
    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        scheduler_name=str(model_cfg.get("scheduler", "none")),
        epochs=epochs,
        warmup_epochs=warmup_epochs,
    )

    out_dir = resolve_path(cfg["paths"]["outputs_dir"]) / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    augmented = gan_aug_path is not None
    aug_tag = "_cgan_aug" if augmented else ""
    suffix = "_mock" if args.mock_data else ""
    ckpt_path = out_dir / f"stage2_{args.model}{aug_tag}{suffix}_best.pt"

    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(
            f"[Stage 2 | Resume] Loaded weights from {ckpt_path} "
            f"(prior epoch={ckpt.get('epoch')}, val_roc_auc={ckpt.get('val_metrics', {}).get('roc_auc', float('nan')):.4f})"
        )

    base_name = "ResNet-18" if args.model == "resnet18" else "DenseNet-121"
    display_name = f"{base_name} + cGAN" if augmented else base_name

    print(
        f"[Stage 2 | {display_name} | {data_mode} | {image_size}x{image_size} | device={device} | "
        f"stem={'fine' if preserve_stem else 'std'} | TTA={use_tta}] "
        f"train={len(train_ds)} (synthetic={synthetic_count}), val={len(val_ds)}, test={len(test_ds)}, epochs={epochs}"
    )
    trainer = CNNTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        num_classes=num_classes,
        class_names=class_names,
        scheduler=scheduler,
        patience=int(cnn_cfg["early_stopping_patience"]),
        checkpoint_path=ckpt_path,
    )
    fit_summary = trainer.fit(train_loader, val_loader, epochs=epochs)
    _, val_tta_metrics, _, _ = trainer.evaluate(val_loader, use_tta=use_tta)
    test_loss, test_metrics, y_true, y_prob = trainer.evaluate(test_loader, use_tta=use_tta)

    augmentation_delta: dict[str, float] | None = None
    if augmented:
        baseline_path = out_dir / f"stage2_{args.model}{suffix}_metrics.json"
        if baseline_path.exists():
            with baseline_path.open("r", encoding="utf-8") as fh:
                baseline_data = json.load(fh)
            base_test = baseline_data["test_metrics"]
            augmentation_delta = {
                "baseline_macro_f1": float(base_test["macro_f1"]),
                "augmented_macro_f1": float(test_metrics["macro_f1"]),
                "delta_macro_f1": float(test_metrics["macro_f1"] - base_test["macro_f1"]),
                "baseline_roc_auc": float(base_test["roc_auc"]),
                "augmented_roc_auc": float(test_metrics["roc_auc"]),
                "delta_roc_auc": float(test_metrics["roc_auc"] - base_test["roc_auc"]),
            }

    result = {
        "stage": 2,
        "dataset": stage_cfg["name"],
        "model": f"{args.model}_cgan_aug" if augmented else args.model,
        "base_model": args.model,
        "display_name": display_name,
        "model_family": "cnn",
        "augmented": augmented,
        "synthetic_train_samples": synthetic_count,
        "gan_aug_dir": str(args.gan_aug_dir) if args.gan_aug_dir else None,
        "augmentation_delta": augmentation_delta,
        "data_mode": data_mode,
        "device": str(device),
        "hyperparams": {
            "image_size": image_size,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "loss": model_cfg["loss"],
            "label_smoothing": float(model_cfg.get("label_smoothing", 0.0)),
            "scheduler": model_cfg.get("scheduler", "none"),
            "warmup_epochs": int(cnn_cfg.get("warmup_epochs", 2)),
            "preserve_spatial_stem": preserve_stem,
            "use_tta": use_tta,
            "pretrained": pretrained,
        },
        "best_epoch": fit_summary["best_epoch"],
        "val_metrics": val_tta_metrics,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "history": fit_summary["history"],
        "checkpoint": str(ckpt_path.relative_to(REPO_ROOT)),
        "predictions": {
            "y_true": y_true.tolist(),
            "y_prob": y_prob.tolist(),
        },
    }

    metrics_path = out_dir / f"stage2_{args.model}{aug_tag}{suffix}_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        class_names=class_names,
        title=f"Stage 2 ({data_mode}) — {display_name} Confusion Matrix",
        save_path=out_dir / f"stage2_{args.model}{aug_tag}{suffix}_cm.png",
    )
    plot_roc_curves(
        {display_name: (y_true, y_prob)},
        num_classes=num_classes,
        title=f"Stage 2 ({data_mode}) — {display_name} ROC Curve",
        save_path=out_dir / f"stage2_{args.model}{aug_tag}{suffix}_roc.png",
    )

    msg = (
        f"[Stage 2 | {display_name}] (TTA={use_tta}) Test ROC-AUC={test_metrics['roc_auc']:.4f} | "
        f"PR-AUC={test_metrics['pr_auc']:.4f} | Macro-F1={test_metrics['macro_f1']:.4f} | "
        f"Acc={test_metrics['accuracy']:.4f}"
    )
    if augmentation_delta is not None:
        msg += (
            f" | ΔMacro-F1={augmentation_delta['delta_macro_f1']:+.4f} | "
            f"ΔROC-AUC={augmentation_delta['delta_roc_auc']:+.4f}"
        )
    print(msg)
    print(f"[Stage 2 | {display_name}] Saved checkpoint -> {ckpt_path} and metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
