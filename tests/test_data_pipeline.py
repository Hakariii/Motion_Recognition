from __future__ import annotations

import csv
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch

from action_recognition.data import ActionClipDataset, build_manifest_frame
from action_recognition.models import build_model
from action_recognition.utils.benchmark import benchmark_model

RUNTIME_ROOT = Path("tests/.runtime")


def create_rgbd_sample(root: Path, sample_name: str, label_prefix: str, view_id: int) -> None:
    sample_root = root / f"{label_prefix}_{sample_name}_view{view_id}"
    rgb_dir = sample_root / "rgb"
    depth_dir = sample_root / "depth"
    skeleton_dir = sample_root / "skeleton"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    skeleton_dir.mkdir(parents=True, exist_ok=True)

    for frame_index in range(12):
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        rgb[:, :, 0] = 30 + frame_index
        rgb[:, :, 1] = 120 if label_prefix == "a01" else 220
        rgb[:, :, 2] = 50 + view_id
        cv2.imwrite(str(rgb_dir / f"{frame_index:03d}.png"), rgb)

        depth = np.zeros((64, 64), dtype=np.uint16)
        depth[:, :] = 1000 + frame_index * 10 + view_id
        cv2.imwrite(str(depth_dir / f"{frame_index:03d}.png"), depth)

        joints = ["1"]
        for joint_index in range(20):
            joints.append(f"{0.1 * joint_index:.4f},{0.05 * frame_index:.4f},{1.0 + 0.01 * joint_index:.4f},2")
        (skeleton_dir / f"{frame_index:03d}_skeletons.txt").write_text("\n".join(joints), encoding="utf-8")


def create_manifest_from_samples(root: Path) -> Path:
    manifest_path = root / "manifest.csv"
    rows = [
        {
            "sample_id": "sample_train_a",
            "label": "class_a",
            "split": "train",
            "rgb_path": "sample_train_a/rgb",
            "depth_path": "sample_train_a/depth",
            "skeleton_path": "sample_train_a/skeleton",
        },
        {
            "sample_id": "sample_val_a",
            "label": "class_a",
            "split": "val",
            "rgb_path": "sample_val_a/rgb",
            "depth_path": "sample_val_a/depth",
            "skeleton_path": "sample_val_a/skeleton",
        },
    ]

    for row in rows:
        sample_root = root / row["sample_id"]
        rgb_dir = sample_root / "rgb"
        depth_dir = sample_root / "depth"
        skeleton_dir = sample_root / "skeleton"
        rgb_dir.mkdir(parents=True, exist_ok=True)
        depth_dir.mkdir(parents=True, exist_ok=True)
        skeleton_dir.mkdir(parents=True, exist_ok=True)
        for frame_index in range(8):
            rgb = np.full((64, 64, 3), 30 + frame_index, dtype=np.uint8)
            depth = np.full((64, 64), 800 + frame_index, dtype=np.uint16)
            cv2.imwrite(str(rgb_dir / f"{frame_index:03d}.png"), rgb)
            cv2.imwrite(str(depth_dir / f"{frame_index:03d}.png"), depth)
            joints = ["1"]
            for joint_index in range(20):
                joints.append(f"{0.02 * joint_index:.4f},{0.03 * frame_index:.4f},{1.0 + 0.01 * joint_index:.4f},2")
            (skeleton_dir / f"{frame_index:03d}_skeletons.txt").write_text("\n".join(joints), encoding="utf-8")

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "label", "split", "rgb_path", "depth_path", "skeleton_path"])
        writer.writeheader()
        writer.writerows(rows)
    return manifest_path


def make_test_root(name: str) -> Path:
    root = RUNTIME_ROOT / name
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    return root


def test_build_manifest_frame_pairs_rgb_and_depth() -> None:
    root = make_test_root("manifest_pairs")
    create_rgbd_sample(root, "s01_e01", "a01", 1)
    create_rgbd_sample(root, "s02_e01", "a01", 2)
    create_rgbd_sample(root, "s03_e01", "a01", 3)

    frame = build_manifest_frame(root, protocol="123", val_ratio=0.5)

    assert len(frame) == 3
    assert frame["valid"].all()
    assert set(frame["split"]) == {"train", "val", "test"}
    assert set(frame["label"]) == {"pick_up_with_one_hand"}


def test_dataset_returns_expected_tensor_shapes() -> None:
    root = make_test_root("dataset_shapes")
    manifest_path = create_manifest_from_samples(root)
    dataset = ActionClipDataset(
        manifest_path=manifest_path,
        split="train",
        clip_length=8,
        frame_stride=1,
        image_size=64,
        required_modalities=("rgb", "depth"),
    )

    sample = dataset[0]
    assert sample["rgb"].shape == (8, 3, 64, 64)
    assert sample["depth"].shape == (8, 1, 64, 64)
    assert sample["skeleton"].shape == (8, 20, 4)
    assert isinstance(sample["label"], int)


def test_dataset_keeps_label_indices_stable_between_splits() -> None:
    root = make_test_root("dataset_label_indices")
    manifest_path = create_manifest_from_samples(root)

    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["label"] = "class_b"
    rows[1]["label"] = "class_a"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "label", "split", "rgb_path", "depth_path", "skeleton_path"])
        writer.writeheader()
        writer.writerows(rows)

    train_dataset = ActionClipDataset(
        manifest_path=manifest_path,
        split="train",
        clip_length=4,
        frame_stride=1,
        image_size=32,
        required_modalities=("rgb",),
    )
    val_dataset = ActionClipDataset(
        manifest_path=manifest_path,
        split="val",
        clip_length=4,
        frame_stride=1,
        image_size=32,
        required_modalities=("rgb",),
    )

    assert train_dataset.label_names == ["class_a", "class_b"]
    assert val_dataset.label_names == ["class_a", "class_b"]
    assert train_dataset[0]["label"] == 1
    assert val_dataset[0]["label"] == 0


def test_dataset_samples_across_clip_extent() -> None:
    root = make_test_root("dataset_temporal_extent")
    manifest_path = root / "manifest.csv"

    sample_root = root / "sample_train_a"
    rgb_dir = sample_root / "rgb"
    depth_dir = sample_root / "depth"
    skeleton_dir = sample_root / "skeleton"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    skeleton_dir.mkdir(parents=True, exist_ok=True)

    for frame_index in range(20):
        rgb = np.full((64, 96, 3), frame_index * 10, dtype=np.uint8)
        depth = np.full((64, 96), frame_index * 100, dtype=np.uint16)
        cv2.imwrite(str(rgb_dir / f"{frame_index:03d}.png"), rgb)
        cv2.imwrite(str(depth_dir / f"{frame_index:03d}.png"), depth)
        joints = ["1"]
        for joint_index in range(20):
            joints.append(f"{0.01 * joint_index:.4f},{0.02 * frame_index:.4f},{1.0 + 0.1 * frame_index:.4f},2")
        (skeleton_dir / f"{frame_index:03d}_skeletons.txt").write_text("\n".join(joints), encoding="utf-8")

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "label", "split", "rgb_path", "depth_path", "skeleton_path"])
        writer.writeheader()
        writer.writerow(
            {
                "sample_id": "sample_train_a",
                "label": "class_a",
                "split": "train",
                "rgb_path": "sample_train_a/rgb",
                "depth_path": "sample_train_a/depth",
                "skeleton_path": "sample_train_a/skeleton",
            }
        )

    dataset = ActionClipDataset(
        manifest_path=manifest_path,
        split="train",
        clip_length=4,
        frame_stride=4,
        image_size=32,
        required_modalities=("rgb", "depth"),
    )
    sample = dataset[0]
    depth_means = sample["depth"].mean(dim=(1, 2, 3)).tolist()

    assert len(depth_means) == 4
    assert depth_means[0] < depth_means[-1]
    assert depth_means[-1] > 0.4


def test_benchmark_model_runs_on_cpu() -> None:
    model = build_model(
        variant="rgbd_early_fusion",
        num_classes=2,
        base_channels=8,
        temporal_hidden_dim=16,
        dropout=0.1,
    )
    stats = benchmark_model(
        model=model,
        device=torch.device("cpu"),
        batch_size=1,
        clip_length=4,
        image_size=32,
        warmup_steps=1,
        benchmark_steps=1,
    )

    assert stats["total_params"] > 0
    assert stats["flops"] > 0
    assert stats["latency_ms"] >= 0.0
