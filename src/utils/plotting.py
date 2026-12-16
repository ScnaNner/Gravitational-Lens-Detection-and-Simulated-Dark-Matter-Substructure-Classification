from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)


def _compute_macro_roc(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int) -> tuple[np.ndarray, np.ndarray, float]:
    if num_classes == 2:
        pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
        fpr, tpr, _ = roc_curve(y_true, pos)
        auc = float(roc_auc_score(y_true, pos))
        return fpr, tpr, auc

    y_bin = label_binarize(y_true, classes=list(range(num_classes)))
    grid = np.linspace(0.0, 1.0, 200)
    mean_tpr = np.zeros_like(grid)
    for c in range(num_classes):
        fpr_c, tpr_c, _ = roc_curve(y_bin[:, c], y_prob[:, c])
        mean_tpr += np.interp(grid, fpr_c, tpr_c)
    mean_tpr /= float(num_classes)
    mean_tpr[0] = 0.0
    mean_tpr[-1] = 1.0
    auc = float(roc_auc_score(y_bin, y_prob, average="macro", multi_class="ovr"))
    return grid, mean_tpr, auc


def _compute_macro_pr(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int) -> tuple[np.ndarray, np.ndarray, float]:
    if num_classes == 2:
        pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
        precision, recall, _ = precision_recall_curve(y_true, pos)
        ap = float(average_precision_score(y_true, pos))
        return recall, precision, ap

    y_bin = label_binarize(y_true, classes=list(range(num_classes)))
    recall_grid = np.linspace(0.0, 1.0, 200)
    mean_prec = np.zeros_like(recall_grid)
    for c in range(num_classes):
        prec_c, rec_c, _ = precision_recall_curve(y_bin[:, c], y_prob[:, c])
        order = np.argsort(rec_c)
        mean_prec += np.interp(recall_grid, rec_c[order], prec_c[order])
    mean_prec /= float(num_classes)
    ap = float(average_precision_score(y_bin, y_prob, average="macro"))
    return recall_grid, mean_prec, ap


def plot_roc_curves(
    model_predictions: Mapping[str, tuple[np.ndarray, np.ndarray]],
    num_classes: int,
    title: str,
    save_path: str | Path,
) -> Path:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=200)
    palette = sns.color_palette("colorblind", n_colors=max(len(model_predictions), 1))

    for (label, (y_true, y_prob)), color in zip(model_predictions.items(), palette):
        fpr, tpr, auc = _compute_macro_roc(
            np.asarray(y_true, dtype=np.int64),
            np.asarray(y_prob, dtype=np.float64),
            num_classes=num_classes,
        )
        ax.plot(fpr, tpr, lw=2.0, color=color, label=f"{label} (AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Random Chance")
    if num_classes == 2:
        ax.axvline(0.01, linestyle=":", color="crimson", lw=1.1, alpha=0.8, label="1% FPR")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def plot_pr_curves(
    model_predictions: Mapping[str, tuple[np.ndarray, np.ndarray]],
    num_classes: int,
    title: str,
    save_path: str | Path,
) -> Path:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=200)
    palette = sns.color_palette("colorblind", n_colors=max(len(model_predictions), 1))

    for (label, (y_true, y_prob)), color in zip(model_predictions.items(), palette):
        recall, precision, ap = _compute_macro_pr(
            np.asarray(y_true, dtype=np.int64),
            np.asarray(y_prob, dtype=np.float64),
            num_classes=num_classes,
        )
        ax.plot(recall, precision, lw=2.0, color=color, label=f"{label} (AP = {ap:.4f})")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def plot_confusion_matrix(
    cm: np.ndarray | Sequence[Sequence[int]],
    class_names: Sequence[str],
    title: str,
    save_path: str | Path,
) -> Path:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    cm_arr = np.asarray(cm, dtype=np.int64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, np.maximum(row_sums, 1), dtype=np.float64)

    annot = np.empty_like(cm_arr, dtype=object)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            annot[i, j] = f"{cm_arr[i, j]}\n({cm_norm[i, j] * 100:.1f}%)"

    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=200)
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Row-Normalized Rate"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def plot_cgan_sample_grid(
    images_by_class: Mapping[str, np.ndarray],
    title: str,
    save_path: str | Path,
) -> Path:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    class_names = list(images_by_class.keys())
    n_rows = len(class_names)
    n_cols = max(len(v) for v in images_by_class.values())

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.9 * n_cols, 2.0 * n_rows), dpi=180)
    axes = np.atleast_2d(axes)

    for r, cls_name in enumerate(class_names):
        imgs = images_by_class[cls_name]
        for c in range(n_cols):
            ax = axes[r, c]
            if c < len(imgs):
                img = np.squeeze(imgs[c])
                ax.imshow(img, cmap="inferno", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(cls_name, fontsize=11, fontweight="bold")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(save_path, dpi=180)
    plt.close(fig)
    return save_path


def plot_stage2_augmentation_comparison(
    rows: Sequence[dict[str, Any]],
    save_path: str | Path,
    title: str = "Stage 2: Baseline vs. cGAN-Augmented Macro F1",
) -> Path:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    labels = [r["label"] for r in rows]
    f1_scores = [float(r["macro_f1"]) for r in rows]
    colors = ["#4C72B0" if not r.get("augmented", False) else "#DD8452" for r in rows]

    bars = ax.bar(range(len(labels)), f1_scores, color=colors, width=0.58, edgecolor="black", linewidth=0.6)
    for bar, val in zip(bars, f1_scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(val + 0.02, 1.03),
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Test Macro F1-Score")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def plot_confusion_matrix_grid(
    entries: Sequence[dict[str, Any]],
    class_names: Sequence[str],
    title: str,
    save_path: str | Path,
) -> Path:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(entries)
    ncols = min(3, max(1, n))
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.1 * nrows), dpi=200)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, entry in zip(axes_flat, entries):
        cm_arr = np.asarray(entry["confusion_matrix"], dtype=np.int64)
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm_arr, np.maximum(row_sums, 1), dtype=np.float64)
        annot = np.empty_like(cm_arr, dtype=object)
        for i in range(cm_arr.shape[0]):
            for j in range(cm_arr.shape[1]):
                annot[i, j] = f"{cm_arr[i, j]}\n({cm_norm[i, j] * 100:.0f}%)"
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_title(entry["display_name"], fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    for ax in axes_flat[len(entries) :]:
        ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def plot_cgan_fid_curve(
    history: Sequence[dict[str, Any]],
    save_path: str | Path,
    title: str = "Stage 2 Conditional DCGAN — FID vs. Epoch",
) -> Path:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = [int(h["epoch"]) for h in history]
    fids = [float(h["fid"]) for h in history]

    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=200)
    ax.plot(epochs, fids, marker="o", lw=2.0, color="#2E86AB")
    ax.set_xticks(epochs)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Fréchet Distance (lower is better)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path

