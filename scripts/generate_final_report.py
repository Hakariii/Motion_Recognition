from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import pandas as pd

from action_recognition.variants import SUPPORTED_VARIANTS

VARIANTS = SUPPORTED_VARIANTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the final Markdown report.")
    parser.add_argument("--benchmark-csv", required=True)
    parser.add_argument("--reports-dir", default="artifacts/reports")
    parser.add_argument("--output", default="artifacts/reports/final_report.md")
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


def render_table(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "No rows available.\n"

    def format_value(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    subset = frame.loc[:, columns].copy()
    headers = list(subset.columns)
    rows = [headers]
    for _, row in subset.iterrows():
        rows.append([format_value(row[column]) for column in headers])

    widths = [max(len(row[index]) for row in rows) for index in range(len(headers))]
    lines = []
    lines.append("| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(rows[0])) + " |")
    lines.append("| " + " | ".join("-" * widths[index] for index in range(len(widths))) + " |")
    for row in rows[1:]:
        lines.append("| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) + " |")
    return "\n".join(lines) + "\n"


def relative_change(current: float, baseline: float) -> float:
    if baseline == 0:
        return 0.0
    return ((current - baseline) / baseline) * 100.0


def evaluated_rows(frame: pd.DataFrame) -> pd.DataFrame:
    if not {"top1_accuracy", "macro_f1", "loss"}.issubset(frame.columns):
        return pd.DataFrame()
    return frame.dropna(subset=["top1_accuracy", "macro_f1", "loss"]).copy()


def choose_baseline(frame: pd.DataFrame) -> pd.Series | None:
    for variant in ("rgb", "rgb_skeleton_fusion", "skeleton"):
        rows = frame.loc[frame["variant"] == variant]
        if not rows.empty:
            return rows.iloc[0]
    if frame.empty:
        return None
    return frame.iloc[0]


def main() -> None:
    args = parse_args()
    reports_dir = Path(args.reports_dir)
    benchmark = pd.read_csv(args.benchmark_csv)
    metrics = load_metrics(reports_dir, split=args.split)
    merged = benchmark.merge(metrics, on="variant", how="left")
    evaluated = evaluated_rows(merged)

    baseline = choose_baseline(evaluated)
    if baseline is not None:
        baseline_variant = str(baseline["variant"])
        evaluated["params_vs_baseline_pct"] = evaluated["total_params"].apply(
            lambda value: relative_change(float(value), float(baseline["total_params"]))
        )
        evaluated["flops_vs_baseline_pct"] = evaluated["flops"].apply(lambda value: relative_change(float(value), float(baseline["flops"])))
        evaluated["accuracy_vs_baseline_pct"] = evaluated["top1_accuracy"].apply(
            lambda value: relative_change(float(value), float(baseline["top1_accuracy"]))
        )
        evaluated["macro_f1_vs_baseline_pct"] = evaluated["macro_f1"].apply(lambda value: relative_change(float(value), float(baseline["macro_f1"])))
    else:
        baseline_variant = None

    lines: list[str] = []
    lines.append("# Final Report")
    lines.append("")
    lines.append("## Goal")
    lines.append("")
    lines.append("Compare a custom action recognition model under RGB and RGBD inputs, and show how depth changes parameter count, compute cost, latency, memory, and recognition quality.")
    lines.append("")
    lines.append("## Benchmark Summary")
    lines.append("")
    lines.append(render_table(merged, ["variant", "total_params", "flops", "latency_ms", "peak_memory_mb"]))

    if not evaluated.empty:
        lines.append("## Evaluation Summary")
        lines.append("")
        lines.append(render_table(evaluated, ["variant", "top1_accuracy", "macro_f1", "loss"]))

    if baseline_variant is not None and not evaluated.empty:
        lines.append(f"## Relative Change Against {baseline_variant}")
        lines.append("")
        relative_columns = [
            "variant",
            "params_vs_baseline_pct",
            "flops_vs_baseline_pct",
            "accuracy_vs_baseline_pct",
            "macro_f1_vs_baseline_pct",
        ]
        lines.append(render_table(evaluated, relative_columns))

    lines.append("## Interpretation")
    lines.append("")
    if "rgbd_early_fusion" in merged["variant"].tolist():
        early_row = merged.loc[merged["variant"] == "rgbd_early_fusion"].iloc[0]
        lines.append(
            f"RGBD early fusion uses {int(early_row['total_params'])} parameters and keeps the model close to the RGB baseline because only the first input layer changes materially."
        )
        lines.append("")
    if "rgbd_two_branch" in merged["variant"].tolist():
        two_branch_row = merged.loc[merged["variant"] == "rgbd_two_branch"].iloc[0]
        lines.append(
            f"RGBD two-branch fusion uses {int(two_branch_row['total_params'])} parameters and raises FLOPs to {int(two_branch_row['flops'])}, which makes the architecture a clearer example of the compute cost of multimodal fusion."
        )
        lines.append("")
    if not evaluated.empty:
        best_row = evaluated.sort_values(["top1_accuracy", "macro_f1"], ascending=False).iloc[0]
        lines.append(
            f"The best evaluated model is {best_row['variant']} with top-1 accuracy {float(best_row['top1_accuracy']):.3f} and macro F1 {float(best_row['macro_f1']):.3f}."
        )
        lines.append("")
    if {"rgb_skeleton_fusion", "rgbd_skeleton_fusion"}.issubset(set(evaluated["variant"].tolist())):
        rgb_pose = evaluated.loc[evaluated["variant"] == "rgb_skeleton_fusion"].iloc[0]
        rgbd_pose = evaluated.loc[evaluated["variant"] == "rgbd_skeleton_fusion"].iloc[0]
        delta = float(rgbd_pose["top1_accuracy"]) - float(rgb_pose["top1_accuracy"])
        direction = "improves" if delta >= 0.0 else "reduces"
        lines.append(f"Adding depth to the RGB + skeleton model {direction} test accuracy by {abs(delta):.3f} absolute points in this run.")
        lines.append("")

    lines.append("## Why This Is Valid Without a Depth Camera")
    lines.append("")
    lines.append("The project remains valid because the comparison target is the model behavior under RGB and RGBD inputs, not the physical camera itself. A public RGB-D benchmark dataset provides synchronized RGB and depth signals captured by real depth sensors, which is sufficient for training and evaluation.")
    lines.append("")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
