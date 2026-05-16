from __future__ import annotations

import argparse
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
from action_recognition.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RGB/RGBD action recognition model.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--manifest", required=True, help="CSV manifest with sample paths and split column.")
    parser.add_argument("--variant", default=None, help="Model variant. Defaults to the config value.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--min-delta", type=float, default=0.0)
    return parser.parse_args()


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict[str, float | list[list[int]]]:
    model.eval()
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.no_grad():
        for batch in loader:
            rgb = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            skeleton = batch["skeleton"].to(device)
            labels = batch["label"].to(device)

            logits = model(rgb, depth, skeleton)
            loss = criterion(logits, labels)

            total_loss += float(loss.item()) * labels.size(0)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    metrics = compute_classification_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics


def build_grad_scaler(device: torch.device, enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler(device.type, enabled=enabled)
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled and device.type == "cuda")


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed_everything(int(config["project"]["seed"]))

    dataset_config = config["dataset"]
    model_config = config["model"]
    train_config = config["training"]
    path_config = config["paths"]

    variant = args.variant or model_config["variant"]
    batch_size = args.batch_size or int(train_config["batch_size"])
    epochs = args.epochs or int(train_config["epochs"])
    device_name = args.device or train_config["device"]
    patience = args.patience if args.patience is not None else int(train_config.get("early_stopping_patience", 8))
    device = torch.device(device_name if torch.cuda.is_available() or device_name == "cpu" else "cpu")

    manifest_path = Path(args.manifest)
    required_modalities = required_modalities_for_variant(variant)

    train_dataset = build_dataset_from_config(config, manifest_path=manifest_path, split="train", required_modalities=required_modalities)
    val_dataset = build_dataset_from_config(config, manifest_path=manifest_path, split="val", required_modalities=required_modalities)

    model = build_model(
        variant=variant,
        num_classes=train_dataset.num_classes,
        base_channels=int(model_config["base_channels"]),
        temporal_hidden_dim=int(model_config["temporal_hidden_dim"]),
        dropout=float(model_config["dropout"]),
    ).to(device)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(dataset_config["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(dataset_config["num_workers"]),
        pin_memory=device.type == "cuda",
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=float(train_config.get("label_smoothing", 0.0)))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(train_config.get("scheduler_factor", 0.5)),
        patience=int(train_config.get("scheduler_patience", 3)),
    )
    scaler = build_grad_scaler(device, enabled=bool(train_config["mixed_precision"]) and device.type == "cuda")
    gradient_clip_norm = float(train_config.get("gradient_clip_norm", 0.0))

    checkpoints_dir = Path(path_config["checkpoints_dir"])
    reports_dir = Path(path_config["reports_dir"])
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    best_metric = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []
    best_checkpoint_path = checkpoints_dir / f"{variant}_best.pt"
    history_path = reports_dir / f"{variant}_train_history.json"
    summary_path = reports_dir / f"{variant}_train_summary.json"

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        y_true: list[int] = []
        y_pred: list[int] = []

        for batch in train_loader:
            rgb = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            skeleton = batch["skeleton"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=bool(train_config["mixed_precision"]) and device.type == "cuda"):
                logits = model(rgb, depth, skeleton)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            if gradient_clip_norm > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += float(loss.item()) * labels.size(0)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())

        train_metrics = compute_classification_metrics(y_true, y_pred)
        train_metrics["loss"] = epoch_loss / len(train_loader.dataset)

        val_metrics = evaluate(model, val_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "train_loss": float(train_metrics["loss"]),
                "train_top1_accuracy": float(train_metrics["top1_accuracy"]),
                "train_macro_f1": float(train_metrics["macro_f1"]),
                "val_loss": float(val_metrics["loss"]),
                "val_top1_accuracy": float(val_metrics["top1_accuracy"]),
                "val_macro_f1": float(val_metrics["macro_f1"]),
            }
        )
        write_json(history_path, history)
        scheduler.step(float(val_metrics["macro_f1"]))

        if float(val_metrics["macro_f1"]) > best_metric + float(args.min_delta):
            best_metric = float(val_metrics["macro_f1"])
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "variant": variant,
                    "label_names": train_dataset.label_names,
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                best_checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if patience > 0 and epochs_without_improvement >= patience:
            break

    summary = {
        "variant": variant,
        "manifest": str(manifest_path.resolve()),
        "device": device.type,
        "epochs_requested": epochs,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_metric,
        "checkpoint_path": str(best_checkpoint_path.resolve()) if best_checkpoint_path.exists() else None,
    }
    write_json(summary_path, summary)


if __name__ == "__main__":
    main()
