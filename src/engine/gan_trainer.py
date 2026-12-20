"""Conditional DCGAN training loop with EMA generator, per-epoch sample grids, and FID tracking."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.datasets.deeplense_npy import DEEPLENSE_CLASSES
from src.models.cgan import ConditionalDiscriminator, ConditionalGenerator
from src.utils.metrics import ResNetFeatureExtractor, compute_fid_score
from src.utils.plotting import plot_cgan_sample_grid


class CGANTrainer:
    """Trains a Conditional DCGAN strictly on the Stage 2 70% training split with EMA G."""

    def __init__(
        self,
        generator: ConditionalGenerator,
        discriminator: ConditionalDiscriminator,
        device: torch.device,
        output_dir: str | Path,
        lr_g: float = 2e-4,
        lr_d: float = 2e-4,
        betas: tuple[float, float] = (0.5, 0.999),
        ema_decay: float = 0.995,
        samples_per_class_grid: int = 6,
        fid_sample_count: int = 150,
        pretrained_fid: bool = False,
        checkpoint_name: str = "generator_best.pt",
    ) -> None:
        self.G = generator.to(device)
        self.G_ema = copy.deepcopy(self.G).to(device)
        self.G_ema.eval()
        for p in self.G_ema.parameters():
            p.requires_grad_(False)

        self.D = discriminator.to(device)
        self.device = device
        self.ema_decay = float(ema_decay)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.output_dir / checkpoint_name

        self.criterion = nn.BCEWithLogitsLoss()
        self.opt_G = torch.optim.Adam(self.G.parameters(), lr=float(lr_g), betas=betas)
        self.opt_D = torch.optim.Adam(self.D.parameters(), lr=float(lr_d), betas=betas)

        self.samples_per_class_grid = int(samples_per_class_grid)
        self.fid_sample_count = int(fid_sample_count)
        self.fid_extractor = ResNetFeatureExtractor(pretrained=pretrained_fid).to(device)

        self.fixed_z = torch.randn(
            self.G.num_classes * self.samples_per_class_grid,
            self.G.z_dim,
            device=self.device,
        )
        self.fixed_labels = torch.repeat_interleave(
            torch.arange(self.G.num_classes, device=self.device, dtype=torch.long),
            repeats=self.samples_per_class_grid,
        )

    @torch.no_grad()
    def _update_ema(self) -> None:
        d = self.ema_decay
        for p_ema, p in zip(self.G_ema.parameters(), self.G.parameters()):
            p_ema.data.mul_(d).add_(p.data, alpha=1.0 - d)
        for b_ema, b in zip(self.G_ema.buffers(), self.G.buffers()):
            b_ema.data.copy_(b.data)

    @torch.no_grad()
    def _save_epoch_grid(self, epoch: int) -> Path:
        self.G_ema.eval()
        fake = self.G_ema(self.fixed_z, self.fixed_labels)
        fake_01 = ((fake + 1.0) * 0.5).clamp(0.0, 1.0).detach().cpu().numpy()

        images_by_class: dict[str, np.ndarray] = {}
        k = self.samples_per_class_grid
        for cls_idx, cls_name in enumerate(DEEPLENSE_CLASSES[: self.G.num_classes]):
            images_by_class[cls_name] = fake_01[cls_idx * k : (cls_idx + 1) * k, 0]

        grid_path = self.output_dir / f"samples_epoch_{epoch}.png"
        plot_cgan_sample_grid(
            images_by_class=images_by_class,
            title=f"Stage 2 Conditional DCGAN ({self.G.image_size}x{self.G.image_size} EMA) — Epoch {epoch}",
            save_path=grid_path,
        )
        return grid_path

    @torch.no_grad()
    def _evaluate_fid(self, real_pool: torch.Tensor) -> tuple[float, str]:
        self.G_ema.eval()
        n = min(self.fid_sample_count, len(real_pool))
        real_subset = real_pool[:n]

        z = torch.randn(n, self.G.z_dim, device=self.device)
        labels = torch.arange(n, device=self.device, dtype=torch.long) % self.G.num_classes
        fake_subset = self.G_ema(z, labels).detach().cpu()

        return compute_fid_score(
            real_images=real_subset,
            fake_images=fake_subset,
            device=self.device,
            extractor=self.fid_extractor,
        )

    def fit(self, train_loader: DataLoader, epochs: int) -> dict[str, Any]:
        """Run adversarial training loop strictly on ``train_loader``."""
        real_chunks: list[torch.Tensor] = []
        for imgs, _ in train_loader:
            real_chunks.append(imgs.detach().cpu())
            if sum(len(c) for c in real_chunks) >= self.fid_sample_count:
                break
        real_pool = torch.cat(real_chunks, dim=0)

        best_fid = float("inf")
        best_epoch = 0
        best_g_state = copy.deepcopy(self.G_ema.state_dict())
        history: list[dict[str, Any]] = []
        weights_source = self.fid_extractor.weights_source

        for epoch in range(1, int(epochs) + 1):
            self.G.train()
            self.D.train()
            d_loss_sum = 0.0
            g_loss_sum = 0.0
            n_batches = 0

            for real_imgs, labels in train_loader:
                b = int(real_imgs.size(0))
                real_imgs = real_imgs.to(self.device)
                labels = labels.to(self.device, dtype=torch.long)

                # --- 1. Update Discriminator ---
                self.opt_D.zero_grad(set_to_none=True)
                real_targets = torch.full((b,), 0.9, device=self.device)
                fake_targets = torch.zeros(b, device=self.device)

                real_logits = self.D(real_imgs, labels)
                loss_d_real = self.criterion(real_logits, real_targets)

                z = torch.randn(b, self.G.z_dim, device=self.device)
                fake_imgs = self.G(z, labels)
                fake_logits = self.D(fake_imgs.detach(), labels)
                loss_d_fake = self.criterion(fake_logits, fake_targets)

                loss_d = 0.5 * (loss_d_real + loss_d_fake)
                loss_d.backward()
                self.opt_D.step()

                # --- 2. Update Generator + EMA ---
                self.opt_G.zero_grad(set_to_none=True)
                gen_targets = torch.ones(b, device=self.device)
                gen_logits = self.D(fake_imgs, labels)
                loss_g = self.criterion(gen_logits, gen_targets)
                loss_g.backward()
                self.opt_G.step()
                self._update_ema()

                d_loss_sum += float(loss_d.item())
                g_loss_sum += float(loss_g.item())
                n_batches += 1

            avg_d = d_loss_sum / max(n_batches, 1)
            avg_g = g_loss_sum / max(n_batches, 1)
            grid_path = self._save_epoch_grid(epoch)
            fid_score, weights_source = self._evaluate_fid(real_pool)

            history.append(
                {
                    "epoch": epoch,
                    "d_loss": avg_d,
                    "g_loss": avg_g,
                    "fid": fid_score,
                    "sample_grid": grid_path.name,
                }
            )
            print(
                f"  Epoch {epoch:03d}/{epochs:03d} | D_loss={avg_d:.4f} | "
                f"G_loss={avg_g:.4f} | FID={fid_score:.4f} | grid={grid_path.name}"
            )

            if fid_score < best_fid:
                best_fid = fid_score
                best_epoch = epoch
                best_g_state = copy.deepcopy(self.G_ema.state_dict())
                torch.save(
                    {
                        "epoch": best_epoch,
                        "fid": best_fid,
                        "image_size": self.G.image_size,
                        "z_dim": self.G.z_dim,
                        "num_classes": self.G.num_classes,
                        "embed_dim": self.G.embed_dim,
                        "base_channels": self.G.base_channels,
                        "generator_state_dict": best_g_state,
                    },
                    self.checkpoint_path,
                )

        self.G_ema.load_state_dict(best_g_state)
        return {
            "best_epoch": best_epoch,
            "best_fid": best_fid,
            "fid_extractor_weights": weights_source,
            "checkpoint": str(self.checkpoint_path),
            "history": history,
        }
