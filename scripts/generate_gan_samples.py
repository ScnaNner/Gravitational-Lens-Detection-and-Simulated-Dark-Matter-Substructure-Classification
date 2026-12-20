#!/usr/bin/env python3
"""Export class-conditioned synthetic DeepLense .npy cutouts from a trained Conditional DCGAN."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.deeplense_npy import DEEPLENSE_CLASSES
from src.models.cgan import ConditionalGenerator
from src.utils.config import load_config, resolve_path
from src.utils.device import get_device
from src.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate class-conditioned synthetic DeepLense .npy images.")
    parser.add_argument("--samples-per-class", type=int, default=None, help="Synthetic samples per class.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to generator checkpoint.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for synthetic .npy files.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--mock-data", action="store_true", help="Use mock cGAN generator checkpoint by default.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg["project"]["seed"])
    seed_everything(seed)
    device = get_device()

    gan_cfg = cfg["cgan"]
    samples_per_class = int(
        args.samples_per_class
        if args.samples_per_class is not None
        else gan_cfg["synthetic_samples_per_class"]
    )

    cgan_dir = resolve_path(cfg["paths"]["outputs_dir"]) / "cgan"
    suffix = "_mock" if args.mock_data else ""
    ckpt_path = resolve_path(args.checkpoint) if args.checkpoint else (cgan_dir / f"generator{suffix}_best.pt")
    out_dir = resolve_path(args.out_dir) if args.out_dir else (cgan_dir / "synthetic_train")

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Generator checkpoint not found at {ckpt_path}. Run train_stage2_gan.py first."
        )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    image_size = int(ckpt.get("image_size", 64))
    generator = ConditionalGenerator(
        z_dim=int(ckpt["z_dim"]),
        num_classes=int(ckpt["num_classes"]),
        embed_dim=int(ckpt["embed_dim"]),
        base_channels=int(ckpt["base_channels"]),
        out_channels=1,
        image_size=image_size,
    ).to(device)
    generator.load_state_dict(ckpt["generator_state_dict"])
    generator.eval()

    total_written = 0
    batch_size = 64
    with torch.no_grad():
        for cls_idx, cls_name in enumerate(DEEPLENSE_CLASSES[: generator.num_classes]):
            cls_dir = out_dir / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            for stale in cls_dir.glob("*.npy"):
                stale.unlink()

            written_cls = 0
            while written_cls < samples_per_class:
                cur_b = min(batch_size, samples_per_class - written_cls)
                z = torch.randn(cur_b, generator.z_dim, device=device)
                labels = torch.full((cur_b,), cls_idx, device=device, dtype=torch.long)
                fake_tanh = generator(z, labels)
                fake_01 = ((fake_tanh + 1.0) * 0.5).clamp(0.0, 1.0).detach().cpu().numpy()

                for i in range(cur_b):
                    arr = fake_01[i, 0].astype(np.float32)
                    np.save(cls_dir / f"syn_{cls_name}_{written_cls:05d}.npy", arr)
                    written_cls += 1
                    total_written += 1

    print(
        f"[cGAN Export] Generated {total_written} synthetic {image_size}x{image_size} .npy cutouts "
        f"({samples_per_class}/class across {DEEPLENSE_CLASSES}) -> {out_dir}"
    )


if __name__ == "__main__":
    main()
