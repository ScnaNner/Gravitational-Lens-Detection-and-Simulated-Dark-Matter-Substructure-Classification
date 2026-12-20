"""Deep CNN architectures: ResNet-18 (Config 1) and DenseNet-121 (Config 2).

Supports ``preserve_spatial_stem=True`` which replaces the aggressive early
stride-2 MaxPool layer with ``nn.Identity()``, preserving 100% of pretrained
ImageNet weights while keeping 4x higher internal spatial feature-map area for
fine-scale Einstein-ring arcs and dark matter subhalo perturbations.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
from torchvision import models


def _adapt_first_conv(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    """Adapt an RGB first convolution layer to an arbitrary ``in_channels`` count."""
    if conv.in_channels == in_channels:
        return conv

    new_conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
    )

    with torch.no_grad():
        if in_channels == 1:
            new_conv.weight.copy_(conv.weight.mean(dim=1, keepdim=True))
        elif in_channels < conv.in_channels:
            new_conv.weight.copy_(conv.weight[:, :in_channels, :, :])
        else:
            repeat_factor = (in_channels + conv.in_channels - 1) // conv.in_channels
            expanded = conv.weight.repeat(1, repeat_factor, 1, 1)[:, :in_channels, :, :]
            new_conv.weight.copy_(expanded * (conv.in_channels / float(in_channels)))
        if conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(conv.bias)

    return new_conv


def build_resnet18(
    in_channels: int,
    num_classes: int,
    dropout: float = 0.3,
    pretrained: bool = False,
    preserve_spatial_stem: bool = True,
) -> nn.Module:
    """Build ANN Config 1: ResNet-18 with custom ``in_channels``, fine-scale stem, and Dropout head."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    try:
        model = models.resnet18(weights=weights)
    except Exception as exc:
        warnings.warn(
            f"Could not load pretrained ResNet-18 weights ({exc}); falling back to random init.",
            RuntimeWarning,
            stacklevel=2,
        )
        model = models.resnet18(weights=None)

    model.conv1 = _adapt_first_conv(model.conv1, in_channels)
    if preserve_spatial_stem:
        model.maxpool = nn.Identity()

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=float(dropout)),
        nn.Linear(in_features, int(num_classes)),
    )
    return model


def build_densenet121(
    in_channels: int,
    num_classes: int,
    dropout: float = 0.0,
    pretrained: bool = False,
    preserve_spatial_stem: bool = True,
) -> nn.Module:
    """Build ANN Config 2: DenseNet-121 with custom ``in_channels`` and fine-scale stem."""
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    try:
        model = models.densenet121(weights=weights)
    except Exception as exc:
        warnings.warn(
            f"Could not load pretrained DenseNet-121 weights ({exc}); falling back to random init.",
            RuntimeWarning,
            stacklevel=2,
        )
        model = models.densenet121(weights=None)

    model.features.conv0 = _adapt_first_conv(model.features.conv0, in_channels)
    if preserve_spatial_stem:
        model.features.pool0 = nn.Identity()

    in_features = model.classifier.in_features
    if dropout > 0.0:
        model.classifier = nn.Sequential(
            nn.Dropout(p=float(dropout)),
            nn.Linear(in_features, int(num_classes)),
        )
    else:
        model.classifier = nn.Linear(in_features, int(num_classes))
    return model


def build_cnn(
    model_name: str,
    in_channels: int,
    num_classes: int,
    dropout: float | None = None,
    pretrained: bool = False,
    preserve_spatial_stem: bool = True,
) -> nn.Module:
    """Factory creating either ``resnet18`` (Config 1) or ``densenet121`` (Config 2)."""
    key = model_name.lower().strip()
    if key == "resnet18":
        return build_resnet18(
            in_channels=in_channels,
            num_classes=num_classes,
            dropout=0.3 if dropout is None else dropout,
            pretrained=pretrained,
            preserve_spatial_stem=preserve_spatial_stem,
        )
    if key == "densenet121":
        return build_densenet121(
            in_channels=in_channels,
            num_classes=num_classes,
            dropout=0.0 if dropout is None else dropout,
            pretrained=pretrained,
            preserve_spatial_stem=preserve_spatial_stem,
        )
    raise ValueError(f"Unsupported CNN model: '{model_name}'. Expected 'resnet18' or 'densenet121'.")
