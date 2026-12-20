"""Loss functions: Cross-Entropy (with optional label smoothing) and Multi-Class/Binary Focal Loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class (and 2-logit binary) Focal Loss: ``FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)``."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: torch.Tensor | list[float] | float | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.reduction = reduction
        if isinstance(alpha, (list, tuple)):
            self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
        elif isinstance(alpha, torch.Tensor):
            self.register_buffer("alpha", alpha.to(dtype=torch.float32))
        elif isinstance(alpha, (int, float)):
            self.register_buffer("alpha", torch.tensor(float(alpha), dtype=torch.float32))
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.long()
        log_probs = F.log_softmax(logits, dim=-1)
        log_pt = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        pt = log_pt.exp().clamp(min=1e-7, max=1.0)

        focal_weight = (1.0 - pt) ** self.gamma
        loss = -focal_weight * log_pt

        if self.alpha is not None:
            if self.alpha.ndim == 0:
                loss = loss * self.alpha
            else:
                alpha_t = self.alpha.to(device=logits.device).gather(0, targets)
                loss = loss * alpha_t

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss(
    loss_name: str = "cross_entropy",
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.0,
    class_weights: torch.Tensor | None = None,
) -> nn.Module:
    """Factory for standard Cross-Entropy or Focal Loss."""
    key = loss_name.lower().strip()
    if key in ("cross_entropy", "ce"):
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=float(label_smoothing))
    if key in ("focal", "focal_loss"):
        return FocalLoss(gamma=focal_gamma, alpha=class_weights)
    raise ValueError(f"Unsupported loss function: '{loss_name}'")
