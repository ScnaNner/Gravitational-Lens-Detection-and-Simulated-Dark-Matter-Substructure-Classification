#!/usr/bin/env python3
"""Aggregate model metrics into CSV/Markdown tables and comparison plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[0]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_config, resolve_path
from src.utils.plotting import (
    plot_cgan_fid_curve,
    plot_confusion_matrix_grid,
    plot_pr_curves,
    plot_roc_curves,
    plot_stage2_augmentation_comparison,
)

MODEL_SORT_ORDER = {
    "rbf_svm": 1,
    "random_forest": 2,
    "resnet18": 3,
    "densenet121": 4,
    "resnet18_cgan_aug": 5,
    "densenet121_cgan_aug": 6,
}


def _discover_model_results(outputs_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for subdir in ("classical", "stage1", "stage2"):
        folder = outputs_dir / subdir
        if not folder.exists():
            continue
        for json_path in sorted(folder.glob("*.json")):
            with json_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            if "test_metrics" in payload and "stage" in payload:
                payload["_source_file"] = str(json_path.relative_to(REPO_ROOT))
                records.append(payload)
    return records


def _select_data_mode(records: list[dict[str, Any]], requested_mode: str) -> tuple[list[dict[str, Any]], str]:
    if requested_mode == "all":
        modes = sorted({r.get("data_mode", "unknown") for r in records})
        return records, "+".join(modes) if modes else "none"

    if requested_mode == "auto":
        real_recs = [r for r in records if r.get("data_mode") == "real"]
        if real_recs:
            return real_recs, "real"
        mock_recs = [r for r in records if r.get("data_mode") == "mock"]
        return mock_recs, "mock"

    filtered = [r for r in records if r.get("data_mode") == requested_mode]
    return filtered, requested_mode


def _fmt_metric(value: float | None) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    return f"{value:.4f}"


def _build_markdown_report(
    df: pd.DataFrame,
    cgan_log: dict[str, Any] | None,
    mode_label: str,
    generated_plots: list[Path],
) -> str:
    lines: list[str] = [
        "# Master Model Comparison Summary",
        "",
        f"- **Data Mode:** `{mode_label}`"
        + (" *(synthetic smoke-test data — not real astrophysics benchmarks)*" if mode_label == "mock" else ""),
        f"- **Total Evaluated Models:** {len(df)}",
        "",
    ]

    for stage, stage_title in (
        (1, "Stage 1 — Gravitational Lens Detection (Bologna / KiDS, Binary)"),
        (2, "Stage 2 — Dark Matter Substructure Classification (DeepLense, 3-Class)"),
    ):
        sub = df[df["stage"] == stage]
        if sub.empty:
            continue
        lines.append(f"## {stage_title}")
        lines.append("")
        if stage == 1:
            lines.append("| Model | Family | Data Mode | ROC-AUC | PR-AUC | Macro F1 | Accuracy | TPR@1%FPR |")
            lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
            for _, row in sub.iterrows():
                lines.append(
                    f"| {row['display_name']} | {row['model_family']} | `{row['data_mode']}` | "
                    f"{_fmt_metric(row['roc_auc'])} | {_fmt_metric(row['pr_auc'])} | "
                    f"{_fmt_metric(row['macro_f1'])} | {_fmt_metric(row['accuracy'])} | "
                    f"{_fmt_metric(row['tpr_at_1pct_fpr'])} |"
                )
        else:
            lines.append("| Model | Family | cGAN Aug | Data Mode | ROC-AUC (OvR) | PR-AUC | Macro F1 | Accuracy | ΔMacro F1 | ΔROC-AUC |")
            lines.append("| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for _, row in sub.iterrows():
                d_f1 = "—" if pd.isna(row["delta_macro_f1"]) else f"{row['delta_macro_f1']:+.4f}"
                d_auc = "—" if pd.isna(row["delta_roc_auc"]) else f"{row['delta_roc_auc']:+.4f}"
                lines.append(
                    f"| {row['display_name']} | {row['model_family']} | "
                    f"{'Yes' if row['augmented'] else 'No'} | `{row['data_mode']}` | "
                    f"{_fmt_metric(row['roc_auc'])} | {_fmt_metric(row['pr_auc'])} | "
                    f"{_fmt_metric(row['macro_f1'])} | {_fmt_metric(row['accuracy'])} | "
                    f"{d_f1} | {d_auc} |"
                )
        lines.append("")

    if cgan_log is not None:
        lines.extend(
            [
                "## Stage 2 — Conditional DCGAN Summary",
                "",
                f"- **Data Mode:** `{cgan_log.get('data_mode', 'unknown')}`",
                f"- **Training Samples Used:** {cgan_log.get('train_samples_used')} (Val/Test leaked: `{cgan_log.get('val_or_test_samples_used', 0)}`)",
                f"- **Best FID:** `{cgan_log.get('best_fid', float('nan')):.4f}` at epoch {cgan_log.get('best_epoch')}",
                f"- **FID Feature Extractor Weights:** `{cgan_log.get('fid_extractor_weights', 'unknown')}`",
                "",
            ]
        )

    if generated_plots:
        lines.append("## Generated Comparison Figures")
        lines.append("")
        for p in generated_plots:
            rel = p.relative_to(REPO_ROOT).as_posix()
            lines.append(f"- `{rel}`")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate all model results and generate master comparison plots.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--data-mode",
        type=str,
        default="auto",
        choices=["auto", "mock", "real", "all"],
        help="Filter results by data mode (default: auto prefers real if present, else mock).",
    )
    parser.add_argument("--mock-data", action="store_true", help="Shortcut for --data-mode mock.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"])
    plots_dir = outputs_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    requested_mode = "mock" if args.mock_data else args.data_mode
    all_records = _discover_model_results(outputs_dir)
    if not all_records:
        raise FileNotFoundError(
            f"No evaluation JSON files found under {outputs_dir}. Run training scripts first."
        )

    records, mode_label = _select_data_mode(all_records, requested_mode)
    if not records:
        raise ValueError(f"No evaluation JSON records matched data_mode='{requested_mode}'.")

    records.sort(key=lambda r: (int(r["stage"]), MODEL_SORT_ORDER.get(r["model"], 99), r["model"]))

    rows: list[dict[str, Any]] = []
    for r in records:
        tm = r["test_metrics"]
        delta = r.get("augmentation_delta") or {}
        rows.append(
            {
                "stage": int(r["stage"]),
                "dataset": r.get("dataset", ""),
                "model": r["model"],
                "display_name": r.get("display_name", r["model"]),
                "model_family": r.get("model_family", ""),
                "augmented": bool(r.get("augmented", False)),
                "synthetic_train_samples": int(r.get("synthetic_train_samples", 0)),
                "data_mode": r.get("data_mode", "unknown"),
                "roc_auc": tm.get("roc_auc"),
                "pr_auc": tm.get("pr_auc"),
                "macro_f1": tm.get("macro_f1"),
                "accuracy": tm.get("accuracy"),
                "tpr_at_1pct_fpr": tm.get("tpr_at_1pct_fpr"),
                "delta_macro_f1": delta.get("delta_macro_f1"),
                "delta_roc_auc": delta.get("delta_roc_auc"),
                "num_test_samples": tm.get("num_samples"),
                "source_file": r.get("_source_file", ""),
            }
        )

    df = pd.DataFrame(rows)
    csv_path = outputs_dir / "summary_comparison.csv"
    df.to_csv(csv_path, index=False)

    generated_plots: list[Path] = []

    for stage in (1, 2):
        stage_recs = [r for r in records if int(r["stage"]) == stage]
        if not stage_recs:
            continue

        num_classes = int(cfg[f"stage{stage}"]["num_classes"])
        class_names = list(cfg[f"stage{stage}"]["class_names"])

        pred_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        cm_entries: list[dict[str, Any]] = []
        for r in stage_recs:
            name = r.get("display_name", r["model"])
            if mode_label == "all" or "+" in mode_label:
                name = f"{name} [{r.get('data_mode')}]"
            preds = r.get("predictions")
            if preds and "y_true" in preds and "y_prob" in preds:
                pred_map[name] = (
                    np.asarray(preds["y_true"], dtype=np.int64),
                    np.asarray(preds["y_prob"], dtype=np.float64),
                )
            cm_entries.append(
                {
                    "display_name": name,
                    "confusion_matrix": r["test_metrics"]["confusion_matrix"],
                }
            )

        if pred_map:
            generated_plots.append(
                plot_roc_curves(
                    pred_map,
                    num_classes=num_classes,
                    title=f"Stage {stage} ({mode_label}) — Multi-Model ROC Comparison",
                    save_path=plots_dir / f"stage{stage}_roc_comparison.png",
                )
            )
            generated_plots.append(
                plot_pr_curves(
                    pred_map,
                    num_classes=num_classes,
                    title=f"Stage {stage} ({mode_label}) — Multi-Model PR Comparison",
                    save_path=plots_dir / f"stage{stage}_pr_comparison.png",
                )
            )

        if cm_entries:
            generated_plots.append(
                plot_confusion_matrix_grid(
                    cm_entries,
                    class_names=class_names,
                    title=f"Stage {stage} ({mode_label}) — Confusion Matrices",
                    save_path=plots_dir / f"stage{stage}_confusion_matrices.png",
                )
            )

        if stage == 2:
            bar_rows = [
                {
                    "label": r.get("display_name", r["model"]),
                    "macro_f1": float(r["test_metrics"]["macro_f1"]),
                    "augmented": bool(r.get("augmented", False)),
                }
                for r in stage_recs
            ]
            generated_plots.append(
                plot_stage2_augmentation_comparison(
                    bar_rows,
                    save_path=plots_dir / "stage2_cgan_f1_comparison.png",
                    title=f"Stage 2 ({mode_label}) — Baseline vs. cGAN-Augmented Macro F1",
                )
            )

    cgan_log: dict[str, Any] | None = None
    cgan_candidates = (
        [outputs_dir / "cgan" / "fid_log_mock.json", outputs_dir / "cgan" / "fid_log.json"]
        if mode_label == "mock"
        else [outputs_dir / "cgan" / "fid_log.json", outputs_dir / "cgan" / "fid_log_mock.json"]
    )
    for cand in cgan_candidates:
        if cand.exists():
            with cand.open("r", encoding="utf-8") as fh:
                cgan_log = json.load(fh)
            if cgan_log.get("history"):
                generated_plots.append(
                    plot_cgan_fid_curve(
                        cgan_log["history"],
                        save_path=plots_dir / "stage2_cgan_fid_curve.png",
                        title=f"Stage 2 cGAN ({cgan_log.get('data_mode', mode_label)}) — FID Curve",
                    )
                )
            break

    md_text = _build_markdown_report(df, cgan_log, mode_label, generated_plots)
    md_path = outputs_dir / "summary_comparison.md"
    md_path.write_text(md_text, encoding="utf-8")

    print(f"[evaluate_all] Aggregated {len(df)} model results (data_mode={mode_label}).")
    print(f"[evaluate_all] CSV  -> {csv_path}")
    print(f"[evaluate_all] MD   -> {md_path}")
    print(f"[evaluate_all] Plots ({len(generated_plots)}) -> {plots_dir}")


if __name__ == "__main__":
    main()
