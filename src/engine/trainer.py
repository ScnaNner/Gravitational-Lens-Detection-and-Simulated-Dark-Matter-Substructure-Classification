from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.metrics import compute_classification_metrics


class CNNTrainer:
    """Train/val/test loop with early stopping on val ROC-AUC."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        num_classes: int,
        class_names: list[str],
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        patience: int = 7,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        self.model = model.to(device)
        self.criterion = criterion.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.num_classes = int(num_classes)
        self.class_names = list(class_names)
        self.patience = int(patience)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None

    def _train_one_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        total_samples = 0

        for images, targets in loader:
            images = images.to(self.device, non_blocking=(self.device.type == "cuda"))
            targets = targets.to(self.device, dtype=torch.long, non_blocking=(self.device.type == "cuda"))

            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(images)
            loss = self.criterion(logits, targets)
            loss.backward()
            self.optimizer.step()

            batch_size = int(targets.size(0))
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

        return total_loss / max(total_samples, 1)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> tuple[float, dict[str, Any], np.ndarray, np.ndarray]:
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        all_targets: list[np.ndarray] = []
        all_probs: list[np.ndarray] = []

        for images, targets in loader:
            images = images.to(self.device, non_blocking=(self.device.type == "cuda"))
            targets = targets.to(self.device, dtype=torch.long, non_blocking=(self.device.type == "cuda"))

            logits = self.model(images)
            loss = self.criterion(logits, targets)
            probs = torch.softmax(logits, dim=-1)

            batch_size = int(targets.size(0))
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            all_targets.append(targets.detach().cpu().numpy())
            all_probs.append(probs.detach().cpu().numpy())

        avg_loss = total_loss / max(total_samples, 1)
        y_true = np.concatenate(all_targets, axis=0)
        y_prob = np.concatenate(all_probs, axis=0)
        metrics = compute_classification_metrics(
            y_true=y_true,
            y_prob=y_prob,
            num_classes=self.num_classes,
            class_names=self.class_names,
        )
        return avg_loss, metrics, y_true, y_prob

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
    ) -> dict[str, Any]:
        best_score = -float("inf")
        best_epoch = 0
        best_state = copy.deepcopy(self.model.state_dict())
        best_val_metrics: dict[str, Any] = {}
        epochs_no_improve = 0
        history: list[dict[str, Any]] = []

        for epoch in range(1, int(epochs) + 1):
            train_loss = self._train_one_epoch(train_loader)
            val_loss, val_metrics, _, _ = self.evaluate(val_loader)

            if self.scheduler is not None:
                self.scheduler.step()

            val_auc = val_metrics["roc_auc"]
            monitor_score = float(val_auc) if np.isfinite(val_auc) else -val_loss

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_roc_auc": val_metrics["roc_auc"],
                    "val_pr_auc": val_metrics["pr_auc"],
                    "val_macro_f1": val_metrics["macro_f1"],
                    "lr": float(self.optimizer.param_groups[0]["lr"]),
                }
            )

            print(
                f"  Epoch {epoch:03d}/{epochs:03d} | train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | val_roc_auc={val_metrics['roc_auc']:.4f} | "
                f"val_f1={val_metrics['macro_f1']:.4f}"
            )

            if monitor_score > best_score:
                best_score = monitor_score
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                best_val_metrics = val_metrics
                epochs_no_improve = 0

                if self.checkpoint_path is not None:
                    self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "epoch": best_epoch,
                            "model_state_dict": best_state,
                            "val_metrics": best_val_metrics,
                        },
                        self.checkpoint_path,
                    )
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    print(f"  Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
                    break

        self.model.load_state_dict(best_state)
        return {
            "best_epoch": best_epoch,
            "best_val_metrics": best_val_metrics,
            "history": history,
        }
