from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from action_recognition.config import load_config
from action_recognition.data import ActionClipDataset, required_modalities_for_variant
from action_recognition.models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run demo inference on one sample and save preview outputs.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--sample-id", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-json", default="artifacts/reports/demo_prediction.json")
    parser.add_argument("--output-image", default="artifacts/plots/demo_preview.png")
    return parser.parse_args()


def make_preview_image(rgb_frame: np.ndarray, depth_frame: np.ndarray) -> np.ndarray:
    rgb_image = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2RGB) if rgb_frame.ndim == 3 else cv2.cvtColor(rgb_frame, cv2.COLOR_GRAY2RGB)
    if depth_frame.ndim == 3:
        depth_gray = cv2.cvtColor(depth_frame, cv2.COLOR_BGR2GRAY)
    else:
        depth_gray = depth_frame
    depth_normalized = cv2.normalize(depth_gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_TURBO)
    if depth_colored.shape[:2] != rgb_image.shape[:2]:
        depth_colored = cv2.resize(depth_colored, (rgb_image.shape[1], rgb_image.shape[0]), interpolation=cv2.INTER_NEAREST)
    preview = np.concatenate([rgb_image, cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)], axis=1)
    return preview


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    variant = checkpoint["variant"]
    dataset_config = config["dataset"]
    model_config = config["model"]

    required_modalities = required_modalities_for_variant(variant)
    dataset = ActionClipDataset(
        manifest_path=args.manifest,
        split=args.split,
        clip_length=int(dataset_config["clip_length"]),
        frame_stride=int(dataset_config["frame_stride"]),
        image_size=int(dataset_config["image_size"]),
        required_modalities=required_modalities,
    )

    sample_index = args.sample_index
    if args.sample_id is not None:
        matches = dataset.records.index[dataset.records["sample_id"].astype(str) == str(args.sample_id)].tolist()
        if not matches:
            raise ValueError(f"Sample id not found: {args.sample_id}")
        sample_index = int(matches[0])

    sample = dataset[sample_index]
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

    rgb = sample["rgb"].unsqueeze(0).to(device)
    depth = sample["depth"].unsqueeze(0).to(device)
    skeleton = sample["skeleton"].unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(rgb, depth, skeleton)
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]
    prediction_index = int(probabilities.argmax())
    confidence = float(probabilities[prediction_index])

    result = {
        "sample_id": str(sample["sample_id"]),
        "target_index": int(sample["label"]),
        "target_label": dataset.label_names[int(sample["label"])],
        "prediction_index": prediction_index,
        "prediction_label": dataset.label_names[prediction_index],
        "confidence": confidence,
        "variant": variant,
    }

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    row = dataset.records.iloc[sample_index]
    rgb_path = dataset._resolve_path(Path(str(row["rgb_path"])))
    depth_path = dataset._resolve_path(Path(str(row["depth_path"])))
    rgb_frame = dataset._read_visual_frames(rgb_path, grayscale=False, modality="rgb")[0]
    depth_frame = dataset._read_visual_frames(depth_path, grayscale=True, modality="depth")[0]
    preview = make_preview_image(rgb_frame, depth_frame)
    output_image = Path(args.output_image)
    output_image.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_image), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
