#!/usr/bin/env python3
"""CLI entry point for Stage 2 Conditional DCGAN training on the DeepLense 70% train split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[0]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.deeplense_npy import DeepLenseNPYDataset
from src.datasets.splits import load_or_create_deeplense_splits
from src.datasets.transforms import get_d4_transforms
from src.engine.gan_trainer import CGANTrainer
from src.models.cgan import ConditionalDiscriminator, ConditionalGenerator
from src.utils.config import load_config, resolve_path
from src.utils.device import get_dataloader_kwargs, get_device
from src.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 Conditional DCGAN strictly on 70% train split.")
    parser.add_argument("--epochs", type=int, default=None, help="Override cGAN training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--pretrained-fid", action="store_true", help="Use ImageNet weights for FID backbone.")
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
    gan_cfg = cfg["cgan"]
    image_size = int(gan_cfg["mock_image_size"] if args.mock_data else gan_cfg["image_size"])
    epochs = int(args.epochs if args.epochs is not None else gan_cfg["epochs"])
    batch_size = int(args.batch_size if args.batch_size is not None else gan_cfg["batch_size"])

    # STRICT ZERO-LEAKAGE: Only load the 70% training split (for_gan=True -> [-1, 1])
    train_ds = DeepLenseNPYDataset(
        data_dir,
        records=split_payload["splits"]["train"],
        target_size=image_size,
        for_gan=True,
        transform=get_d4_transforms(train=True),
    )
    dl_kwargs = get_dataloader_kwargs(device, num_workers=int(cfg["hardware"]["num_workers"]))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, **dl_kwargs)

    generator = ConditionalGenerator(
        z_dim=int(gan_cfg["z_dim"]),
        num_classes=int(stage_cfg["num_classes"]),
        embed_dim=int(gan_cfg["embed_dim"]),
        base_channels=int(gan_cfg["base_channels"]),
        out_channels=int(stage_cfg["in_channels"]),
        image_size=image_size,
    )
    discriminator = ConditionalDiscriminator(
        num_classes=int(stage_cfg["num_classes"]),
        image_size=image_size,
        in_channels=int(stage_cfg["in_channels"]),
        base_channels=int(gan_cfg["base_channels"]),
        embed_dim=int(gan_cfg["embed_dim"]),
    )

    out_dir = resolve_path(cfg["paths"]["outputs_dir"]) / "cgan"
    suffix = "_mock" if args.mock_data else ""
    ckpt_name = f"generator{suffix}_best.pt"

    print(
        f"[Stage 2 cGAN | {data_mode} | {image_size}x{image_size} EMA | device={device}] "
        f"Training strictly on {len(train_ds)} train-split cutouts for {epochs} epochs..."
    )
    trainer = CGANTrainer(
        generator=generator,
        discriminator=discriminator,
        device=device,
        output_dir=out_dir,
        lr_g=float(gan_cfg["lr_g"]),
        lr_d=float(gan_cfg["lr_d"]),
        betas=(float(gan_cfg["betas"][0]), float(gan_cfg["betas"][1])),
        ema_decay=float(gan_cfg.get("ema_decay", 0.995)),
        samples_per_class_grid=int(gan_cfg["samples_per_class_grid"]),
        fid_sample_count=int(gan_cfg["fid_sample_count"]),
        pretrained_fid=bool(args.pretrained_fid),
        checkpoint_name=ckpt_name,
    )
    summary = trainer.fit(train_loader, epochs=epochs)

    fid_log = {
        "stage": 2,
        "model": "conditional_dcgan",
        "image_size": image_size,
        "ema_decay": float(gan_cfg.get("ema_decay", 0.995)),
        "data_mode": data_mode,
        "train_samples_used": len(train_ds),
        "val_or_test_samples_used": 0,
        "epochs": epochs,
        "best_epoch": summary["best_epoch"],
        "best_fid": summary["best_fid"],
        "fid_extractor_weights": summary["fid_extractor_weights"],
        "checkpoint": str((out_dir / ckpt_name).relative_to(REPO_ROOT)),
        "history": summary["history"],
    }
    fid_path = out_dir / f"fid_log{suffix}.json"
    with fid_path.open("w", encoding="utf-8") as fh:
        json.dump(fid_log, fh, indent=2)

    print(
        f"[Stage 2 cGAN | {data_mode}] Best FID={summary['best_fid']:.4f} "
        f"(epoch {summary['best_epoch']}). Saved checkpoint -> {out_dir / ckpt_name} and FID log -> {fid_path}"
    )


if __name__ == "__main__":
    main()
