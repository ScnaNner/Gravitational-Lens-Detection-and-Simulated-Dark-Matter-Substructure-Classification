"""Conditional DCGAN (cGAN) supporting (1, 64, 64) and (1, 128, 128) DeepLense synthesis."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


def init_dcgan_weights(module: nn.Module) -> None:
    """Apply standard DCGAN weight initialization."""
    classname = module.__class__.__name__
    if classname.find("Conv") != -1 and hasattr(module, "weight") and module.weight is not None:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
        if getattr(module, "bias", None) is not None:
            nn.init.constant_(module.bias.data, 0.0)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0.0)


class ConditionalGenerator(nn.Module):
    """Class-conditioned DCGAN Generator outputting (B, 1, S, S) in [-1, 1] for S in {64, 128}."""

    def __init__(
        self,
        z_dim: int = 100,
        num_classes: int = 3,
        embed_dim: int = 32,
        base_channels: int = 32,
        out_channels: int = 1,
        image_size: int = 64,
    ) -> None:
        super().__init__()
        if image_size not in (64, 128):
            raise ValueError(f"ConditionalGenerator supports image_size 64 or 128, got {image_size}")

        self.z_dim = int(z_dim)
        self.num_classes = int(num_classes)
        self.embed_dim = int(embed_dim)
        self.base_channels = int(base_channels)
        self.image_size = int(image_size)

        self.label_emb = nn.Embedding(self.num_classes, self.embed_dim)
        in_dim = self.z_dim + self.embed_dim
        ch = self.base_channels

        if self.image_size == 64:
            # 1 -> 4 -> 8 -> 16 -> 32 -> 64
            layers: list[nn.Module] = [
                nn.ConvTranspose2d(in_dim, ch * 8, kernel_size=4, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(ch * 8),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(ch * 8, ch * 4, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ch * 4),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(ch * 4, ch * 2, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ch * 2),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(ch * 2, ch, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(ch, out_channels, kernel_size=4, stride=2, padding=1, bias=True),
                nn.Tanh(),
            ]
        else:
            # 1 -> 4 -> 8 -> 16 -> 32 -> 64 -> 128
            layers = [
                nn.ConvTranspose2d(in_dim, ch * 16, kernel_size=4, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(ch * 16),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(ch * 16, ch * 8, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ch * 8),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(ch * 8, ch * 4, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ch * 4),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(ch * 4, ch * 2, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ch * 2),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(ch * 2, ch, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(ch, out_channels, kernel_size=4, stride=2, padding=1, bias=True),
                nn.Tanh(),
            ]

        self.net = nn.Sequential(*layers)
        self.apply(init_dcgan_weights)

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = self.label_emb(labels.long())
        x = torch.cat([z, emb], dim=1).unsqueeze(-1).unsqueeze(-1)
        return self.net(x)


class ConditionalDiscriminator(nn.Module):
    """Class-conditioned SpectralNorm Discriminator outputting validity logits for 64x64 or 128x128."""

    def __init__(
        self,
        num_classes: int = 3,
        image_size: int = 64,
        in_channels: int = 1,
        base_channels: int = 32,
        embed_dim: int = 32,
    ) -> None:
        super().__init__()
        if image_size not in (64, 128):
            raise ValueError(f"ConditionalDiscriminator supports image_size 64 or 128, got {image_size}")

        self.num_classes = int(num_classes)
        self.image_size = int(image_size)
        ch = int(base_channels)

        self.label_emb = nn.Embedding(self.num_classes, embed_dim)
        self.label_proj = nn.Linear(embed_dim, self.image_size * self.image_size)

        if self.image_size == 64:
            # 64 -> 32 -> 16 -> 8 -> 4 -> 1
            layers: list[nn.Module] = [
                spectral_norm(nn.Conv2d(in_channels + 1, ch, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
                spectral_norm(nn.Conv2d(ch, ch * 2, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
                spectral_norm(nn.Conv2d(ch * 2, ch * 4, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
                spectral_norm(nn.Conv2d(ch * 4, ch * 8, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
                spectral_norm(nn.Conv2d(ch * 8, 1, kernel_size=4, stride=1, padding=0)),
            ]
        else:
            # 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 1
            layers = [
                spectral_norm(nn.Conv2d(in_channels + 1, ch, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
                spectral_norm(nn.Conv2d(ch, ch * 2, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
                spectral_norm(nn.Conv2d(ch * 2, ch * 4, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
                spectral_norm(nn.Conv2d(ch * 4, ch * 8, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
                spectral_norm(nn.Conv2d(ch * 8, ch * 16, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
                spectral_norm(nn.Conv2d(ch * 16, 1, kernel_size=4, stride=1, padding=0)),
            ]

        self.net = nn.Sequential(*layers)
        self.apply(init_dcgan_weights)

    def forward(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        b, _, h, w = images.shape
        cond_map = self.label_proj(self.label_emb(labels.long())).view(b, 1, h, w)
        x = torch.cat([images, cond_map], dim=1)
        logits = self.net(x)
        return logits.view(b)
