from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from action_recognition.config import load_config
from action_recognition.data import build_dataset_from_config, required_modalities_for_variant
from action_recognition.models import build_model
from action_recognition.utils.metrics import compute_classification_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RGB/RGBD action recognition model.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    variant = checkpoint["variant"]

    dataset_config = config["dataset"]
    model_config = config["model"]
    path_config = config["paths"]

    required_modalities = required_modalities_for_variant(variant)
    dataset = build_dataset_from_config(
        config,
        manifest_path=args.manifest,
        split=args.split,
        required_modalities=required_modalities,
        temporal_jitter=False,
    )

    device_name = args.device or config["training"]["device"]
    device = torch.device(device_name if torch.cuda.is_available() or device_name == "cpu" else "cpu")

    model = build_model(
        variant=variant,
        num_classes=dataset.num_classes,
        base_channels=int(model_config["base_channels"]),
        temporal_hidden_dim=int(model_config["temporal_hidden_dim"]),
        dropout=float(model_config["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(dataset_config["num_workers"]),
        pin_memory=device.type == "cuda",
    )

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []
    prediction_rows: list[dict[str, str | int]] = []

    with torch.no_grad():
        for batch in loader:
            rgb = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            skeleton = batch["skeleton"].to(device)
            labels = batch["label"].to(device)
            sample_ids = batch["sample_id"]

            logits = model(rgb, depth, skeleton)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * labels.size(0)

            label_indices = labels.cpu().tolist()
            prediction_indices = logits.argmax(dim=1).cpu().tolist()
            y_true.extend(label_indices)
            y_pred.extend(prediction_indices)
            for sample_id, target_index, prediction_index in zip(sample_ids, label_indices, prediction_indices):
                prediction_rows.append(
                    {
                        "sample_id": str(sample_id),
                        "target_index": int(target_index),
                        "target_label": dataset.label_names[int(target_index)],
                        "prediction_index": int(prediction_index),
                        "prediction_label": dataset.label_names[int(prediction_index)],
                    }
                )

    metrics = compute_classification_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / len(dataset)

    reports_dir = Path(path_config["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    output_path = reports_dir / f"{variant}_{args.split}_metrics.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    predictions_path = reports_dir / f"{variant}_{args.split}_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "target_index", "target_label", "prediction_index", "prediction_label"],
        )
        writer.writeheader()
        writer.writerows(prediction_rows)


if __name__ == "__main__":
    main()
