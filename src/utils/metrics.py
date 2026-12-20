from __future__ import annotations

from typing import Any
import warnings

import numpy as np
from scipy import linalg
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
import torch
import torch.nn as nn
from torchvision import models


def compute_tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    if len(fpr) == 0:
        return 0.0
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) > 0:
        return float(np.max(tpr[valid]))
    return float(np.interp(target_fpr, fpr, tpr))


def find_optimal_binary_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid_size: int = 81,
) -> float:
    """Select the binary decision threshold maximizing Macro F1 strictly on validation data."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    pos_scores = y_prob[:, 1] if y_prob.ndim == 2 else y_prob

    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.15, 0.85, grid_size):
        preds = (pos_scores >= thr).astype(np.int64)
        score = float(f1_score(y_true, preds, average="macro", zero_division=0))
        if score > best_f1 or (np.isclose(score, best_f1) and abs(thr - 0.5) < abs(best_thr - 0.5)):
            best_f1 = score
            best_thr = float(thr)
    return best_thr


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int,
    class_names: list[str] | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    if num_classes == 2 and y_prob.ndim == 1:
        pos_prob = np.clip(y_prob, 0.0, 1.0)
        y_prob = np.stack([1.0 - pos_prob, pos_prob], axis=1)

    if num_classes == 2 and threshold is not None:
        y_pred = (y_prob[:, 1] >= float(threshold)).astype(np.int64)
    else:
        y_pred = np.argmax(y_prob, axis=1)
    labels_range = list(range(num_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels_range)

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))

    if num_classes == 2:
        pos_scores = y_prob[:, 1]
        if len(np.unique(y_true)) < 2:
            roc_auc = float("nan")
            pr_auc = float("nan")
            tpr_1pct = float("nan")
        else:
            roc_auc = float(roc_auc_score(y_true, pos_scores))
            pr_auc = float(average_precision_score(y_true, pos_scores))
            tpr_1pct = compute_tpr_at_fpr(y_true, pos_scores, target_fpr=0.01)
    else:
        y_bin = label_binarize(y_true, classes=labels_range)
        if len(np.unique(y_true)) < num_classes:
            roc_auc = float("nan")
            pr_auc = float("nan")
        else:
            roc_auc = float(
                roc_auc_score(y_bin, y_prob, average="macro", multi_class="ovr")
            )
            pr_auc = float(average_precision_score(y_bin, y_prob, average="macro"))
        tpr_1pct = None

    metrics: dict[str, Any] = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "macro_f1": macro_f1,
        "accuracy": acc,
        "tpr_at_1pct_fpr": tpr_1pct,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names or [str(i) for i in labels_range],
        "num_samples": int(len(y_true)),
    }
    return metrics


class ResNetFeatureExtractor(nn.Module):
    """Frozen ResNet-18 penultimate embeddings for FID."""

    def __init__(self, pretrained: bool = True, fallback_seed: int = 42) -> None:
        super().__init__()
        self.weights_source = "random_deterministic"
        if pretrained:
            try:
                backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
                self.weights_source = "imagenet"
            except Exception as exc:
                warnings.warn(
                    f"Pretrained ResNet-18 FID weights unavailable ({exc}); "
                    f"using deterministic seed={fallback_seed} frozen ResNet-18 features.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                gen = torch.Generator().manual_seed(fallback_seed)
                backbone = models.resnet18(weights=None)
                with torch.no_grad():
                    for p in backbone.parameters():
                        if p.ndim >= 2:
                            p.normal_(0.0, 0.05, generator=gen)
        else:
            gen = torch.Generator().manual_seed(fallback_seed)
            backbone = models.resnet18(weights=None)
            with torch.no_grad():
                for p in backbone.parameters():
                    if p.ndim >= 2:
                        p.normal_(0.0, 0.05, generator=gen)

        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        # rescale [-1, 1] inputs to [0, 1] before ImageNet normalization
        if float(x.min().item()) < -0.05:
            x = (x + 1.0) * 0.5
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        x = (x - mean) / std
        feats = self.features(x)
        return torch.flatten(feats, 1)


def compute_frechet_distance(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    mu1 = np.atleast_1d(np.asarray(mu1, dtype=np.float64))
    mu2 = np.atleast_1d(np.asarray(mu2, dtype=np.float64))
    sigma1 = np.atleast_2d(np.asarray(sigma1, dtype=np.float64))
    sigma2 = np.atleast_2d(np.asarray(sigma2, dtype=np.float64))

    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))
    return max(0.0, fid)


@torch.no_grad()
def compute_fid_score(
    real_images: torch.Tensor,
    fake_images: torch.Tensor,
    device: torch.device,
    extractor: ResNetFeatureExtractor | None = None,
    pretrained: bool = False,
    batch_size: int = 32,
) -> tuple[float, str]:
    if extractor is None:
        extractor = ResNetFeatureExtractor(pretrained=pretrained).to(device)
    else:
        extractor = extractor.to(device)
    extractor.eval()

    def _extract(imgs: torch.Tensor) -> np.ndarray:
        chunks: list[np.ndarray] = []
        for start in range(0, len(imgs), batch_size):
            batch = imgs[start : start + batch_size].to(device, dtype=torch.float32)
            chunks.append(extractor(batch).detach().cpu().numpy())
        return np.concatenate(chunks, axis=0)

    real_feats = _extract(real_images)
    fake_feats = _extract(fake_images)

    mu_r = np.mean(real_feats, axis=0)
    mu_f = np.mean(fake_feats, axis=0)
    # regularize covariance for small sample counts
    cov_r = np.cov(real_feats, rowvar=False) + np.eye(real_feats.shape[1]) * 1e-6
    cov_f = np.cov(fake_feats, rowvar=False) + np.eye(fake_feats.shape[1]) * 1e-6

    fid = compute_frechet_distance(mu_r, cov_r, mu_f, cov_f)
    return fid, extractor.weights_source

