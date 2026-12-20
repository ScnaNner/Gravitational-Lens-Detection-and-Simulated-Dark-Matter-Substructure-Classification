#!/usr/bin/env python3
"""Export quantitative error breakdowns and visual failure-case grids for Stage 1 & Stage 2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.bologna_fits import BolognaFITSDataset
from src.datasets.deeplense_npy import DeepLenseNPYDataset
from src.datasets.splits import load_or_create_bologna_splits, load_or_create_deeplense_splits
from src.utils.config import load_config, resolve_path


def _pick_best_cnn_json(stage_dir: Path, data_mode: str) -> Path | None:
    suffix = "_mock_metrics.json" if data_mode == "mock" else "_metrics.json"
    candidates = [
        p
        for p in sorted(stage_dir.glob(f"*{suffix}"))
        if (data_mode == "mock") == ("_mock_" in p.name)
    ]
    if not candidates:
        return None
    best_path = None
    best_auc = -1.0
    for p in candidates:
        data = json.loads(p.read_text(encoding="utf-8"))
        auc = float(data["test_metrics"].get("roc_auc", -1.0))
        if auc > best_auc:
            best_auc = auc
            best_path = p
    return best_path


def _analyze_stage(
    stage: int,
    metrics_path: Path,
    dataset,
    class_names: list[str],
    out_plot: Path,
    max_examples: int = 8,
) -> dict[str, Any]:
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    y_true = np.asarray(payload["predictions"]["y_true"], dtype=np.int64)
    y_prob = np.asarray(payload["predictions"]["y_prob"], dtype=np.float64)
    y_pred = np.argmax(y_prob, axis=1)
    conf = np.max(y_prob, axis=1)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    mis_idx = np.where(y_pred != y_true)[0]
    # Sort misclassifications by descending predicted confidence (hardest failure cases first)
    mis_idx = mis_idx[np.argsort(-conf[mis_idx])]

    failure_records: list[dict[str, Any]] = []
    for idx in mis_idx[: max_examples]:
        sample_id = dataset.sample_ids[int(idx)]
        failure_records.append(
            {
                "test_index": int(idx),
                "sample_id": sample_id,
                "true_label": class_names[int(y_true[idx])],
                "pred_label": class_names[int(y_pred[idx])],
                "pred_confidence": float(conf[idx]),
                "true_class_prob": float(y_prob[idx, int(y_true[idx])]),
            }
        )

    # Render visual grid of top failure cases (or highest-uncertainty samples if 0 errors)
    display_indices = list(mis_idx[:max_examples])
    subtitle_mode = "Highest-Confidence Misclassifications"
    if not display_indices:
        # Show lowest-confidence correct predictions when error rate is 0%
        display_indices = list(np.argsort(conf)[: min(max_examples, len(conf))])
        subtitle_mode = "0 Test Errors — Lowest-Confidence Borderline Samples"

    n_show = len(display_indices)
    ncols = min(4, max(1, n_show))
    nrows = int(np.ceil(n_show / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.6 * nrows), dpi=180)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, idx in zip(axes_flat, display_indices):
        tensor, _ = dataset[int(idx)]
        arr = tensor.numpy()
        if arr.shape[0] == 3:
            # Astronomical RGB composite: R=i-band, G=r-band, B=g-band
            rgb = np.stack([arr[2], arr[1], arr[0]], axis=-1)
            ax.imshow(np.clip(rgb, 0.0, 1.0))
        else:
            ax.imshow(arr[0], cmap="inferno", vmin=0.0, vmax=1.0)

        t_name = class_names[int(y_true[idx])]
        p_name = class_names[int(y_pred[idx])]
        ax.set_title(
            f"True: {t_name} | Pred: {p_name}\nConf: {conf[idx]:.2f}",
            fontsize=9.5,
            color=("crimson" if y_pred[idx] != y_true[idx] else "#1F4E79"),
        )
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes_flat[n_show:]:
        ax.axis("off")

    fig.suptitle(
        f"Stage {stage} ({payload['display_name']}, {payload['data_mode']}) — {subtitle_mode}",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot, dpi=180)
    plt.close(fig)

    return {
        "stage": stage,
        "model": payload["display_name"],
        "source_metrics": str(metrics_path.relative_to(REPO_ROOT)),
        "data_mode": payload["data_mode"],
        "num_test_samples": int(len(y_true)),
        "num_errors": int(len(mis_idx)),
        "error_rate": float(len(mis_idx) / max(len(y_true), 1)),
        "per_class_report": report,
        "top_failures": failure_records,
        "figure": str(out_plot.relative_to(REPO_ROOT)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export error analysis and visual failure-case grids.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--data-mode", type=str, default="real", choices=["real", "mock"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"])
    splits_dir = resolve_path(cfg["paths"]["splits_dir"])
    plots_dir = outputs_dir / "plots"
    seed = int(cfg["project"]["seed"])
    ratios = cfg["splits"]

    summary: dict[str, Any] = {"data_mode": args.data_mode, "stages": {}}

    # Stage 1
    s1_metrics = _pick_best_cnn_json(outputs_dir / "stage1", args.data_mode)
    if s1_metrics is not None:
        s1_dir = resolve_path(cfg["paths"]["bologna_mock" if args.data_mode == "mock" else "bologna_real"])
        s1_splits = load_or_create_bologna_splits(
            s1_dir,
            splits_dir,
            mode=args.data_mode,
            train_ratio=float(ratios["train_ratio"]),
            val_ratio=float(ratios["val_ratio"]),
            test_ratio=float(ratios["test_ratio"]),
            seed=seed,
        )
        s1_test_ds = BolognaFITSDataset(
            s1_dir,
            records=s1_splits["splits"]["test"],
            corner_size=int(cfg["stage1"]["sky_corner_size"]),
        )
        summary["stages"]["stage1"] = _analyze_stage(
            stage=1,
            metrics_path=s1_metrics,
            dataset=s1_test_ds,
            class_names=list(cfg["stage1"]["class_names"]),
            out_plot=plots_dir / f"stage1_failure_cases_{args.data_mode}.png",
        )

    # Stage 2
    s2_metrics = _pick_best_cnn_json(outputs_dir / "stage2", args.data_mode)
    if s2_metrics is not None:
        s2_dir = resolve_path(cfg["paths"]["deeplense_mock" if args.data_mode == "mock" else "deeplense_real"])
        s2_splits = load_or_create_deeplense_splits(
            s2_dir,
            splits_dir,
            mode=args.data_mode,
            train_ratio=float(ratios["train_ratio"]),
            val_ratio=float(ratios["val_ratio"]),
            test_ratio=float(ratios["test_ratio"]),
            seed=seed,
        )
        s2_test_ds = DeepLenseNPYDataset(
            s2_dir,
            records=s2_splits["splits"]["test"],
            target_size=int(cfg["stage2"]["mock_image_size"] if args.data_mode == "mock" else cfg["stage2"]["image_size"]),
            for_gan=False,
        )
        summary["stages"]["stage2"] = _analyze_stage(
            stage=2,
            metrics_path=s2_metrics,
            dataset=s2_test_ds,
            class_names=list(cfg["stage2"]["class_names"]),
            out_plot=plots_dir / f"stage2_failure_cases_{args.data_mode}.png",
        )

    out_json = outputs_dir / f"error_analysis_{args.data_mode}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Error Analysis] Saved {out_json}")
    for k, v in summary["stages"].items():
        print(
            f"  {k} ({v['model']}): {v['num_errors']}/{v['num_test_samples']} errors "
            f"(error_rate={v['error_rate']*100:.2f}%) -> {v['figure']}"
        )


if __name__ == "__main__":
    main()
