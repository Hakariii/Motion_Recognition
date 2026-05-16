from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from action_recognition.config import load_config
from action_recognition.data import ActionClipDataset, required_modalities_for_variant
from action_recognition.models import build_model
from action_recognition.utils.benchmark import benchmark_model
from action_recognition.variants import SUPPORTED_VARIANTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run benchmark, training, and evaluation for all configured model variants.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    return parser.parse_args()


def run_command(command: list[str]) -> None:
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dataset_config = config["dataset"]
    model_config = config["model"]
    training_config = config["training"]
    path_config = config["paths"]

    requested_device = args.device or training_config["device"]
    device = torch.device(requested_device if torch.cuda.is_available() or requested_device == "cpu" else "cpu")
    python_executable = sys.executable
    manifest_path = str((PROJECT_ROOT / args.manifest).resolve()) if not Path(args.manifest).is_absolute() else args.manifest
    reports_dir = Path(path_config["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    rgb_dataset = ActionClipDataset(
        manifest_path=manifest_path,
        split="train",
        clip_length=int(dataset_config["clip_length"]),
        frame_stride=int(dataset_config["frame_stride"]),
        image_size=int(dataset_config["image_size"]),
        required_modalities=required_modalities_for_variant("rgb"),
    )
    num_classes = rgb_dataset.num_classes

    benchmark_rows: list[dict[str, int | float | str | None]] = []
    if not args.skip_benchmark:
        for variant in SUPPORTED_VARIANTS:
            model = build_model(
                variant=variant,
                num_classes=num_classes,
                base_channels=int(model_config["base_channels"]),
                temporal_hidden_dim=int(model_config["temporal_hidden_dim"]),
                dropout=float(model_config["dropout"]),
            )
            stats = benchmark_model(
                model=model,
                device=device,
                batch_size=args.batch_size or int(training_config["batch_size"]),
                clip_length=int(dataset_config["clip_length"]),
                image_size=int(dataset_config["image_size"]),
            )
            stats["variant"] = variant
            benchmark_rows.append(stats)

        benchmark_path = reports_dir / f"benchmark_variants_{device.type}.csv"
        with benchmark_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["variant", "total_params", "trainable_params", "flops", "latency_ms", "peak_memory_mb"],
            )
            writer.writeheader()
            writer.writerows(benchmark_rows)

    for variant in SUPPORTED_VARIANTS:
        if not args.skip_train:
            train_command = [
                python_executable,
                str(PROJECT_ROOT / "scripts" / "train.py"),
                "--config",
                str(PROJECT_ROOT / args.config),
                "--manifest",
                manifest_path,
                "--variant",
                variant,
            ]
            if args.epochs is not None:
                train_command.extend(["--epochs", str(args.epochs)])
            if args.batch_size is not None:
                train_command.extend(["--batch-size", str(args.batch_size)])
            if args.device is not None:
                train_command.extend(["--device", args.device])
            run_command(train_command)

        if not args.skip_eval:
            checkpoint_path = PROJECT_ROOT / path_config["checkpoints_dir"] / f"{variant}_best.pt"
            eval_command = [
                python_executable,
                str(PROJECT_ROOT / "scripts" / "evaluate.py"),
                "--config",
                str(PROJECT_ROOT / args.config),
                "--manifest",
                manifest_path,
                "--checkpoint",
                str(checkpoint_path),
                "--split",
                "test",
            ]
            if args.device is not None:
                eval_command.extend(["--device", args.device])
            run_command(eval_command)

    experiment_index = {
        "manifest": manifest_path,
        "config": str((PROJECT_ROOT / args.config).resolve()),
        "device": device.type,
        "variants": list(SUPPORTED_VARIANTS),
        "benchmark_path": str((reports_dir / f"benchmark_variants_{device.type}.csv").resolve()) if not args.skip_benchmark else None,
    }
    with (reports_dir / "experiment_index.json").open("w", encoding="utf-8") as handle:
        json.dump(experiment_index, handle, indent=2)


if __name__ == "__main__":
    main()
