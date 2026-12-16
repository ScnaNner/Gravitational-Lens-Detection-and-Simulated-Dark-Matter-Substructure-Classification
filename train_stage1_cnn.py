#!/usr/bin/env python3
"""Train Stage 1 CNNs (ResNet-18 / DenseNet-121) on Bologna/KiDS FITS cutouts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[0]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.bologna_fits import BolognaFITSDataset
from src.datasets.splits import load_or_create_bologna_splits
from src.datasets.transforms import get_d4_transforms
from src.engine.trainer import CNNTrainer
from src.models.cnn_models import build_cnn
from src.models.losses import build_loss
from src.utils.config import load_config, resolve_path
from src.utils.device import get_dataloader_kwargs, get_device
from src.utils.plotting import plot_confusion_matrix, plot_roc_curves
from src.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 Bologna/KiDS Lens Detection CNN.")
    parser.add_argument("--model", type=str, required=True, choices=["resnet18", "densenet121"])
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet pretrained weights.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--mock-data", action="store_true", help="Run on synthetic mock Bologna FITS dataset.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)
    device = get_device()

    data_mode = "mock" if args.mock_data else "real"
    data_dir = resolve_path(cfg["paths"]["bologna_mock" if args.mock_data else "bologna_real"])
    splits_dir = resolve_path(cfg["paths"]["splits_dir"])
    ratios = cfg["splits"]

    split_payload = load_or_create_bologna_splits(
        data_dir=data_dir,
        splits_dir=splits_dir,
        mode=data_mode,
        train_ratio=float(ratios["train_ratio"]),
        val_ratio=float(ratios["val_ratio"]),
        test_ratio=float(ratios["test_ratio"]),
        seed=seed,
    )

    stage_cfg = cfg["stage1"]
    corner_size = int(stage_cfg["sky_corner_size"])
    num_classes = int(stage_cfg["num_classes"])
    class_names = list(stage_cfg["class_names"])

    train_ds = BolognaFITSDataset(
        data_dir,
        records=split_payload["splits"]["train"],
        corner_size=corner_size,
        transform=get_d4_transforms(train=True),
    )
    val_ds = BolognaFITSDataset(
        data_dir,
        records=split_payload["splits"]["val"],
        corner_size=corner_size,
        transform=get_d4_transforms(train=False),
    )
    test_ds = BolognaFITSDataset(
        data_dir,
        records=split_payload["splits"]["test"],
        corner_size=corner_size,
        transform=get_d4_transforms(train=False),
    )

    cnn_cfg = cfg["cnn"]
    model_cfg = cnn_cfg["configs"][args.model]
    epochs = int(args.epochs if args.epochs is not None else cnn_cfg["epochs"])
    batch_size = int(args.batch_size if args.batch_size is not None else cnn_cfg["batch_size"])
    lr = float(args.lr if args.lr is not None else model_cfg["lr"])
    weight_decay = float(model_cfg["weight_decay"])
    pretrained = bool(args.pretrained or cnn_cfg.get("pretrained", False))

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
    )
    criterion = build_loss(
        loss_name=str(model_cfg["loss"]),
        focal_gamma=float(model_cfg.get("focal_gamma", 2.0)),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        if str(model_cfg.get("scheduler", "none")).lower() == "cosine"
        else None
    )

    out_dir = resolve_path(cfg["paths"]["outputs_dir"]) / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_mock" if args.mock_data else ""
    ckpt_path = out_dir / f"stage1_{args.model}{suffix}_best.pt"

    print(
        f"[Stage 1 | {args.model} | {data_mode} | device={device}] "
        f"train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}, epochs={epochs}"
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
    test_loss, test_metrics, y_true, y_prob = trainer.evaluate(test_loader)

    display_name = "ResNet-18" if args.model == "resnet18" else "DenseNet-121"
    result = {
        "stage": 1,
        "dataset": stage_cfg["name"],
        "model": args.model,
        "display_name": display_name,
        "model_family": "cnn",
        "augmented": False,
        "data_mode": data_mode,
        "device": str(device),
        "hyperparams": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "loss": model_cfg["loss"],
            "scheduler": model_cfg.get("scheduler", "none"),
            "pretrained": pretrained,
        },
        "best_epoch": fit_summary["best_epoch"],
        "val_metrics": fit_summary["best_val_metrics"],
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "history": fit_summary["history"],
        "checkpoint": str(ckpt_path.relative_to(REPO_ROOT)),
        "predictions": {
            "y_true": y_true.tolist(),
            "y_prob": y_prob.tolist(),
        },
    }

    metrics_path = out_dir / f"stage1_{args.model}{suffix}_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        class_names=class_names,
        title=f"Stage 1 ({data_mode}) — {display_name} Confusion Matrix",
        save_path=out_dir / f"stage1_{args.model}{suffix}_cm.png",
    )
    plot_roc_curves(
        {display_name: (y_true, y_prob)},
        num_classes=num_classes,
        title=f"Stage 1 ({data_mode}) — {display_name} ROC Curve",
        save_path=out_dir / f"stage1_{args.model}{suffix}_roc.png",
    )

    print(
        f"[Stage 1 | {display_name}] Test ROC-AUC={test_metrics['roc_auc']:.4f} | "
        f"PR-AUC={test_metrics['pr_auc']:.4f} | Macro-F1={test_metrics['macro_f1']:.4f} | "
        f"TPR@1%FPR={test_metrics['tpr_at_1pct_fpr']:.4f}"
    )
    print(f"[Stage 1 | {display_name}] Saved checkpoint -> {ckpt_path} and metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
