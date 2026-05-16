from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from action_recognition.config import load_config
from action_recognition.models import build_model
from action_recognition.utils.benchmark import benchmark_model
from action_recognition.variants import SUPPORTED_VARIANTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark RGB/RGBD model variants.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default="artifacts/reports/benchmark_variants.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dataset_config = config["dataset"]
    model_config = config["model"]

    requested_device = args.device or config["training"]["device"]
    device = torch.device(requested_device if torch.cuda.is_available() or requested_device == "cpu" else "cpu")

    results: list[dict[str, int | float | str | None]] = []
    for variant in SUPPORTED_VARIANTS:
        model = build_model(
            variant=variant,
            num_classes=args.num_classes,
            base_channels=int(model_config["base_channels"]),
            temporal_hidden_dim=int(model_config["temporal_hidden_dim"]),
            dropout=float(model_config["dropout"]),
        )
        stats = benchmark_model(
            model=model,
            device=device,
            batch_size=args.batch_size,
            clip_length=int(dataset_config["clip_length"]),
            image_size=int(dataset_config["image_size"]),
        )
        stats["variant"] = variant
        results.append(stats)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "variant",
        "total_params",
        "trainable_params",
        "flops",
        "latency_ms",
        "peak_memory_mb",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    for row in results:
        print(row)


if __name__ == "__main__":
    main()
