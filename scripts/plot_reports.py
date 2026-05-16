from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

MPLCONFIGDIR = PROJECT_ROOT / ".tmp" / "matplotlib"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(MPLCONFIGDIR)

import pandas as pd
import seaborn as sns

import matplotlib.pyplot as plt

from action_recognition.variants import SUPPORTED_VARIANTS

VARIANTS = SUPPORTED_VARIANTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate comparison plots and confusion matrices.")
    parser.add_argument("--benchmark-csv", required=True)
    parser.add_argument("--reports-dir", default="artifacts/reports")
    parser.add_argument("--plots-dir", default="artifacts/plots")
    parser.add_argument("--split", default="test")
    return parser.parse_args()


def load_metrics(reports_dir: Path, split: str) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for variant in VARIANTS:
        metrics_path = reports_dir / f"{variant}_{split}_metrics.json"
        if not metrics_path.exists():
            continue
        with metrics_path.open("r", encoding="utf-8") as handle:
            metrics = json.load(handle)
        rows.append(
            {
                "variant": variant,
                "top1_accuracy": float(metrics["top1_accuracy"]),
                "macro_f1": float(metrics["macro_f1"]),
                "loss": float(metrics["loss"]),
            }
        )
    return pd.DataFrame(rows)


def load_histories(reports_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for variant in VARIANTS:
        history_path = reports_dir / f"{variant}_train_history.json"
        if not history_path.exists():
            continue
        with history_path.open("r", encoding="utf-8") as handle:
            history = json.load(handle)
        if not history:
            continue
        frame = pd.DataFrame(history)
        frame["variant"] = variant
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_summaries(reports_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for variant in VARIANTS:
        summary_path = reports_dir / f"{variant}_train_summary.json"
        if not summary_path.exists():
            continue
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        rows.append(
            {
                "variant": variant,
                "epochs_completed": int(summary["epochs_completed"]),
                "best_epoch": int(summary["best_epoch"]),
                "best_val_macro_f1": float(summary["best_val_macro_f1"]),
            }
        )
    return pd.DataFrame(rows)


def plot_bar(frame: pd.DataFrame, metric: str, output_path: Path) -> None:
    plt.figure(figsize=(9, 5))
    sns.barplot(data=frame, x="variant", y=metric, order=[variant for variant in VARIANTS if variant in frame["variant"].tolist()])
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_training_dashboard(history: pd.DataFrame, variant: str, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    epochs = history["epoch"]

    axes[0, 0].plot(epochs, history["train_loss"], marker="o", label="train")
    axes[0, 0].plot(epochs, history["val_loss"], marker="o", label="val")
    axes[0, 0].set_title(f"{variant} loss")
    axes[0, 0].set_xlabel("epoch")
    axes[0, 0].set_ylabel("loss")
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, history["train_top1_accuracy"], marker="o", label="train")
    axes[0, 1].plot(epochs, history["val_top1_accuracy"], marker="o", label="val")
    axes[0, 1].set_title(f"{variant} top-1 accuracy")
    axes[0, 1].set_xlabel("epoch")
    axes[0, 1].set_ylabel("accuracy")
    axes[0, 1].set_ylim(0.0, 1.0)
    axes[0, 1].legend()

    axes[1, 0].plot(epochs, history["train_macro_f1"], marker="o", label="train")
    axes[1, 0].plot(epochs, history["val_macro_f1"], marker="o", label="val")
    axes[1, 0].set_title(f"{variant} macro F1")
    axes[1, 0].set_xlabel("epoch")
    axes[1, 0].set_ylabel("macro F1")
    axes[1, 0].set_ylim(0.0, 1.0)
    axes[1, 0].legend()

    axes[1, 1].plot(epochs, history["learning_rate"], marker="o", color="black")
    axes[1, 1].set_title(f"{variant} learning rate")
    axes[1, 1].set_xlabel("epoch")
    axes[1, 1].set_ylabel("lr")

    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_cross_variant_curves(history_frame: pd.DataFrame, metric: str, output_path: Path, title: str, ylabel: str, ylim: tuple[float, float] | None = None) -> None:
    plt.figure(figsize=(10, 6))
    available_variants = [variant for variant in VARIANTS if variant in history_frame["variant"].tolist()]
    for variant in available_variants:
        variant_history = history_frame[history_frame["variant"] == variant].sort_values("epoch")
        plt.plot(variant_history["epoch"], variant_history[metric], marker="o", label=variant)
    plt.title(title)
    plt.xlabel("epoch")
    plt.ylabel(ylabel)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def plot_best_epoch_summary(summary_frame: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(9, 5))
    sns.barplot(
        data=summary_frame,
        x="variant",
        y="best_val_macro_f1",
        order=[variant for variant in VARIANTS if variant in summary_frame["variant"].tolist()],
    )
    plt.xticks(rotation=15, ha="right")
    plt.ylabel("best val macro F1")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def plot_confusion_matrices(reports_dir: Path, plots_dir: Path, split: str) -> None:
    for variant in VARIANTS:
        metrics_path = reports_dir / f"{variant}_{split}_metrics.json"
        if not metrics_path.exists():
            continue
        with metrics_path.open("r", encoding="utf-8") as handle:
            metrics = json.load(handle)
        matrix = pd.DataFrame(metrics["confusion_matrix"])
        plt.figure(figsize=(6, 5))
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues")
        plt.xlabel("Predicted")
        plt.ylabel("Target")
        plt.tight_layout()
        plt.savefig(plots_dir / f"{variant}_{split}_confusion_matrix.png", dpi=200)
        plt.close()

        normalized = matrix.div(matrix.sum(axis=1).replace(0, 1), axis=0)
        plt.figure(figsize=(6, 5))
        sns.heatmap(normalized, annot=True, fmt=".2f", cmap="Blues", vmin=0.0, vmax=1.0)
        plt.xlabel("Predicted")
        plt.ylabel("Target")
        plt.tight_layout()
        plt.savefig(plots_dir / f"{variant}_{split}_confusion_matrix_normalized.png", dpi=200)
        plt.close()


def main() -> None:
    args = parse_args()
    reports_dir = Path(args.reports_dir)
    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    benchmark = pd.read_csv(args.benchmark_csv)
    metrics = load_metrics(reports_dir, split=args.split)
    histories = load_histories(reports_dir)
    summaries = load_summaries(reports_dir)
    merged = benchmark.merge(metrics, on="variant", how="left")
    merged.to_csv(reports_dir / f"merged_{args.split}_report.csv", index=False)
    if not histories.empty:
        histories.to_csv(reports_dir / "merged_train_history.csv", index=False)

    for metric in ("total_params", "flops", "latency_ms", "peak_memory_mb"):
        plot_bar(benchmark, metric, plots_dir / f"{metric}.png")

    if not metrics.empty:
        for metric in ("top1_accuracy", "macro_f1", "loss"):
            plot_bar(metrics, metric, plots_dir / f"{metric}_{args.split}.png")
        plot_confusion_matrices(reports_dir, plots_dir, split=args.split)

    if not histories.empty:
        for variant in [variant for variant in VARIANTS if variant in histories["variant"].tolist()]:
            variant_history = histories[histories["variant"] == variant].sort_values("epoch")
            plot_training_dashboard(variant_history, variant, plots_dir / f"{variant}_training_dashboard.png")

        plot_cross_variant_curves(
            histories,
            metric="train_loss",
            output_path=plots_dir / "train_loss_by_epoch.png",
            title="Train loss by epoch",
            ylabel="loss",
        )
        plot_cross_variant_curves(
            histories,
            metric="val_loss",
            output_path=plots_dir / "val_loss_by_epoch.png",
            title="Validation loss by epoch",
            ylabel="loss",
        )
        plot_cross_variant_curves(
            histories,
            metric="train_top1_accuracy",
            output_path=plots_dir / "train_top1_accuracy_by_epoch.png",
            title="Train top-1 accuracy by epoch",
            ylabel="accuracy",
            ylim=(0.0, 1.0),
        )
        plot_cross_variant_curves(
            histories,
            metric="val_top1_accuracy",
            output_path=plots_dir / "val_top1_accuracy_by_epoch.png",
            title="Validation top-1 accuracy by epoch",
            ylabel="accuracy",
            ylim=(0.0, 1.0),
        )
        plot_cross_variant_curves(
            histories,
            metric="train_macro_f1",
            output_path=plots_dir / "train_macro_f1_by_epoch.png",
            title="Train macro F1 by epoch",
            ylabel="macro F1",
            ylim=(0.0, 1.0),
        )
        plot_cross_variant_curves(
            histories,
            metric="val_macro_f1",
            output_path=plots_dir / "val_macro_f1_by_epoch.png",
            title="Validation macro F1 by epoch",
            ylabel="macro F1",
            ylim=(0.0, 1.0),
        )

    if not summaries.empty:
        plot_best_epoch_summary(summaries, plots_dir / "best_val_macro_f1.png")


if __name__ == "__main__":
    main()
