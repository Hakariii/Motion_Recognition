from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLO_CONFIG_DIR = PROJECT_ROOT / ".tmp" / "ultralytics"
YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(YOLO_CONFIG_DIR)

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract external YOLO pose skeletons and build a new manifest.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="yolo11n-pose.pt")
    parser.add_argument("--clip-length", type=int, required=True)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def infer_data_root(manifest_path: Path) -> Path:
    metadata_path = manifest_path.with_suffix(".meta.json")
    if metadata_path.exists():
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        dataset_root = payload.get("dataset_root")
        if dataset_root:
            return Path(str(dataset_root)).resolve()
    return manifest_path.parent.resolve()


def resolve_path(data_root: Path, value: object) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path
    return (data_root / path).resolve()


def list_rgb_frames(path: Path) -> list[Path]:
    if not path.is_dir():
        raise FileNotFoundError(f"RGB path is not a directory: {path}")
    frames = sorted(candidate for candidate in path.iterdir() if candidate.suffix.lower() in {".jpg", ".jpeg", ".png"} and "_rgb" in candidate.name.lower())
    if not frames:
        frames = sorted(candidate for candidate in path.iterdir() if candidate.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not frames:
        raise FileNotFoundError(f"No RGB frames found in {path}")
    return frames


def sample_indices(frame_count: int, clip_length: int, frame_stride: int) -> list[int]:
    if frame_count <= 0:
        raise ValueError("Frame count must be positive.")
    if frame_count == 1:
        return [0 for _ in range(clip_length)]
    span = min(frame_count, max(clip_length, clip_length * max(1, frame_stride)))
    start = max(0, (frame_count - span) // 2)
    stop = start + span - 1
    indices = np.linspace(start, stop, num=clip_length)
    return np.clip(indices.round().astype(np.int64), 0, frame_count - 1).tolist()


def coco17_to_project20(xy: np.ndarray, conf: np.ndarray, width: int, height: int) -> np.ndarray:
    output = np.zeros((20, 4), dtype=np.float32)

    def normalize_point(index: int) -> tuple[float, float]:
        x = (float(xy[index, 0]) / max(1, width)) * 2.0 - 1.0
        y = (float(xy[index, 1]) / max(1, height)) * 2.0 - 1.0
        return x, y

    def set_joint(target: int, x: float, y: float, confidence: float) -> None:
        output[target, 0] = x
        output[target, 1] = y
        output[target, 2] = 0.0
        output[target, 3] = float(np.clip(confidence, 0.0, 1.0) * 2.0)

    left_hip_xy = normalize_point(11)
    right_hip_xy = normalize_point(12)
    left_shoulder_xy = normalize_point(5)
    right_shoulder_xy = normalize_point(6)

    pelvis_conf = min(float(conf[11]), float(conf[12]))
    neck_conf = min(float(conf[5]), float(conf[6]))
    pelvis = ((left_hip_xy[0] + right_hip_xy[0]) * 0.5, (left_hip_xy[1] + right_hip_xy[1]) * 0.5)
    neck = ((left_shoulder_xy[0] + right_shoulder_xy[0]) * 0.5, (left_shoulder_xy[1] + right_shoulder_xy[1]) * 0.5)

    set_joint(0, pelvis[0], pelvis[1], pelvis_conf)
    set_joint(1, (pelvis[0] + neck[0]) * 0.5, (pelvis[1] + neck[1]) * 0.5, min(pelvis_conf, neck_conf))
    set_joint(2, neck[0], neck[1], neck_conf)

    nose = normalize_point(0)
    set_joint(3, nose[0], nose[1], float(conf[0]))

    mapping = {
        4: 5,
        5: 7,
        6: 9,
        8: 6,
        9: 8,
        10: 10,
        12: 11,
        13: 13,
        14: 15,
        16: 12,
        17: 14,
        18: 16,
    }
    for target, source in mapping.items():
        x, y = normalize_point(source)
        set_joint(target, x, y, float(conf[source]))

    set_joint(7, *normalize_point(9), float(conf[9]))
    set_joint(11, *normalize_point(10), float(conf[10]))
    set_joint(15, *normalize_point(15), float(conf[15]))
    set_joint(19, *normalize_point(16), float(conf[16]))

    return output


def select_primary_pose(result) -> np.ndarray | None:
    if result.keypoints is None or result.keypoints.xy is None or len(result.keypoints.xy) == 0:
        return None

    xy = result.keypoints.xy.detach().cpu().numpy()
    conf = result.keypoints.conf.detach().cpu().numpy() if result.keypoints.conf is not None else np.ones(xy.shape[:2], dtype=np.float32)
    if result.boxes is not None and result.boxes.conf is not None:
        box_scores = result.boxes.conf.detach().cpu().numpy()
    else:
        box_scores = conf.mean(axis=1)

    best_index = int(np.argmax(box_scores))
    height, width = result.orig_shape
    return coco17_to_project20(xy[best_index], conf[best_index], width=width, height=height)


def extract_sequence(model: YOLO, frame_paths: list[Path], device: str, imgsz: int, conf: float) -> np.ndarray:
    frames: list[np.ndarray] = []
    for path in frame_paths:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Failed to load frame: {path}")
        frames.append(frame)
    results = model.predict(source=frames, verbose=False, device=device, imgsz=imgsz, conf=conf)
    sequence: list[np.ndarray] = []
    for result in results:
        pose = select_primary_pose(result)
        if pose is None:
            pose = np.zeros((20, 4), dtype=np.float32)
        sequence.append(pose)
    return np.stack(sequence, axis=0).astype(np.float32)


def build_output_manifest(frame: pd.DataFrame, output_path: Path, metadata: dict[str, object]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    output_path.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    output_manifest = Path(args.output_manifest).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    data_root = infer_data_root(manifest_path)
    frame = pd.read_csv(manifest_path)
    if args.limit > 0:
        frame = frame.head(args.limit).copy()

    model = YOLO(args.model)
    output_rows: list[dict[str, object]] = []

    for row in frame.to_dict(orient="records"):
        rgb_dir = resolve_path(data_root, row["rgb_path"])
        frame_paths = list_rgb_frames(rgb_dir)
        indices = sample_indices(len(frame_paths), clip_length=args.clip_length, frame_stride=args.frame_stride)
        selected_paths = [frame_paths[index] for index in indices]
        sequence = extract_sequence(model, selected_paths, device=args.device, imgsz=args.imgsz, conf=args.conf)

        sample_key = str(row.get("sample_key") or row.get("sample_id") or len(output_rows)).replace("/", "__").replace("\\", "__")
        output_path = output_dir / f"{sample_key}.npy"
        np.save(output_path, sequence)

        new_row = dict(row)
        new_row["rgb_path"] = str(resolve_path(data_root, row["rgb_path"]))
        if "depth_path" in row and isinstance(row["depth_path"], str) and row["depth_path"].strip():
            new_row["depth_path"] = str(resolve_path(data_root, row["depth_path"]))
        new_row["skeleton_path"] = str(output_path)
        new_row["external_pose_model"] = args.model
        output_rows.append(new_row)

    output_frame = pd.DataFrame(output_rows)
    metadata = {
        "source_manifest": str(manifest_path),
        "dataset_root": str(PROJECT_ROOT.resolve()),
        "pose_model": args.model,
        "clip_length": int(args.clip_length),
        "frame_stride": int(args.frame_stride),
        "num_samples": int(len(output_frame)),
        "labels": sorted(output_frame["label"].dropna().unique().tolist()) if "label" in output_frame.columns else [],
        "split_counts": output_frame["split"].value_counts().sort_index().to_dict() if "split" in output_frame.columns else {},
    }
    build_output_manifest(output_frame, output_manifest, metadata)


if __name__ == "__main__":
    main()
