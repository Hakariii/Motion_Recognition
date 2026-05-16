from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SKELETON_SUFFIX = "_skeletons.txt"
SKELETON_JOINTS = 20


class ActionClipDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        split: str | None,
        clip_length: int,
        frame_stride: int,
        image_size: int,
        required_modalities: Iterable[str],
        resize_scale: float = 1.0,
        random_horizontal_flip_prob: float = 0.0,
        color_jitter_strength: float = 0.0,
        depth_max_value: float = 4000.0,
        temporal_jitter: bool = False,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.manifest_parent = self.manifest_path.parent
        self.data_root = self._infer_data_root()
        self.split = split
        self.is_training = split == "train"
        self.clip_length = int(clip_length)
        self.frame_stride = int(frame_stride)
        self.image_size = int(image_size)
        self.required_modalities = set(required_modalities)
        self.resize_scale = max(1.0, float(resize_scale))
        self.random_horizontal_flip_prob = float(random_horizontal_flip_prob) if self.is_training else 0.0
        self.color_jitter_strength = float(color_jitter_strength) if self.is_training else 0.0
        self.depth_max_value = float(depth_max_value)
        self.temporal_jitter = bool(temporal_jitter and self.is_training)

        full_frame = pd.read_csv(self.manifest_path)
        self.label_names = sorted(str(value) for value in full_frame["label"].dropna().unique().tolist())

        frame = full_frame
        if split is not None and "split" in frame.columns:
            frame = frame.loc[frame["split"] == split].copy()
        frame = self._filter_required_rows(frame)

        if frame.empty:
            raise ValueError(f"No samples found in manifest={self.manifest_path} split={split}")

        labels = pd.Categorical(frame["label"].astype(str), categories=self.label_names)
        frame["label_index"] = labels.codes

        self.records = frame.reset_index(drop=True)

    def _filter_required_rows(self, frame: pd.DataFrame) -> pd.DataFrame:
        output = frame.copy()
        for modality in sorted(self.required_modalities):
            column = f"{modality}_path"
            if column not in output.columns:
                return output.iloc[0:0].copy()
            output = output.loc[output[column].notna()].copy()
            output = output.loc[output[column].astype(str).str.strip() != ""].copy()
        return output

    def _infer_data_root(self) -> Path:
        metadata_path = self.manifest_path.with_suffix(".meta.json")
        if metadata_path.exists():
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            dataset_root = payload.get("dataset_root")
            if dataset_root:
                return Path(str(dataset_root)).resolve()
        return self.manifest_parent.resolve()

    @property
    def num_classes(self) -> int:
        return len(self.label_names)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int | str]:
        row = self.records.iloc[index]

        rgb_frames = self._load_visual_frames(row.get("rgb_path"), modality="rgb", grayscale=False, required="rgb" in self.required_modalities)
        depth_frames = self._load_visual_frames(row.get("depth_path"), modality="depth", grayscale=True, required="depth" in self.required_modalities)
        skeleton_frames = self._load_skeleton_frames(row.get("skeleton_path"), required="skeleton" in self.required_modalities)

        frame_count = self._shared_frame_count(rgb_frames, depth_frames, skeleton_frames)
        indices = self._sample_indices(frame_count)
        transform = self._sample_transform(rgb_frames, depth_frames, indices)

        rgb = self._visual_frames_to_tensor(rgb_frames, indices, grayscale=False, transform=transform) if rgb_frames is not None else self._empty_image_tensor(grayscale=False)
        depth = self._visual_frames_to_tensor(depth_frames, indices, grayscale=True, transform=transform) if depth_frames is not None else self._empty_image_tensor(grayscale=True)
        skeleton = self._skeleton_frames_to_tensor(skeleton_frames, indices, transform=transform) if skeleton_frames is not None else self._empty_skeleton_tensor()

        return {
            "sample_id": str(row.get("sample_id", index)),
            "rgb": rgb,
            "depth": depth,
            "skeleton": skeleton,
            "label": int(row["label_index"]),
        }

    def _empty_image_tensor(self, grayscale: bool) -> torch.Tensor:
        channels = 1 if grayscale else 3
        return torch.zeros(self.clip_length, channels, self.image_size, self.image_size, dtype=torch.float32)

    def _empty_skeleton_tensor(self) -> torch.Tensor:
        return torch.zeros(self.clip_length, SKELETON_JOINTS, 4, dtype=torch.float32)

    def _shared_frame_count(self, *modalities: list[np.ndarray] | None) -> int:
        available = [len(frames) for frames in modalities if frames is not None]
        if not available:
            raise ValueError("No modalities available for sample.")
        return min(available)

    def _load_visual_frames(self, path_value: object, modality: str, grayscale: bool, required: bool) -> list[np.ndarray] | None:
        if pd.isna(path_value) or path_value is None or str(path_value).strip() == "":
            if required:
                raise FileNotFoundError(f"Required modality path is missing: {modality}")
            return None
        resolved = self._resolve_path(Path(str(path_value)))
        return self._read_visual_frames(resolved, grayscale=grayscale, modality=modality)

    def _load_skeleton_frames(self, path_value: object, required: bool) -> list[np.ndarray] | None:
        if pd.isna(path_value) or path_value is None or str(path_value).strip() == "":
            if required:
                raise FileNotFoundError("Required skeleton path is missing from manifest.")
            return None
        resolved = self._resolve_path(Path(str(path_value)))
        return self._read_skeleton_sequence(resolved)

    def _resolve_path(self, path: Path) -> Path:
        if path.is_absolute():
            return path
        return (self.data_root / path).resolve()

    def _read_visual_frames(self, path: Path, grayscale: bool, modality: str) -> list[np.ndarray]:
        if path.is_dir():
            return self._read_directory_frames(path, grayscale=grayscale, modality=modality)
        return self._read_video_frames(path, grayscale=grayscale)

    def _matches_visual_modality(self, filename: str, modality: str) -> bool:
        lowered = filename.lower()
        if modality == "rgb":
            return "_rgb" in lowered
        if modality == "depth":
            return "_depth." in lowered and "_depth_vis" not in lowered and "_maprgbd" not in lowered
        return False

    def _read_directory_frames(self, path: Path, grayscale: bool, modality: str) -> list[np.ndarray]:
        all_image_paths = sorted(candidate for candidate in path.iterdir() if candidate.suffix.lower() in IMAGE_SUFFIXES)
        frame_paths = [candidate for candidate in all_image_paths if self._matches_visual_modality(candidate.name, modality)]
        if not frame_paths:
            frame_paths = all_image_paths
        if not frame_paths:
            raise FileNotFoundError(f"No frame images found in directory: {path}")

        flags = cv2.IMREAD_UNCHANGED if grayscale else cv2.IMREAD_COLOR
        frames: list[np.ndarray] = []
        for frame_path in frame_paths:
            frame = cv2.imread(str(frame_path), flags)
            if frame is None:
                continue
            frames.append(frame)

        if not frames:
            raise ValueError(f"Failed to decode frames from directory: {path}")
        return frames

    def _read_video_frames(self, path: Path, grayscale: bool) -> list[np.ndarray]:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Unable to open media file: {path}")

        frames: list[np.ndarray] = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if grayscale:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(frame)

        capture.release()
        if not frames:
            raise ValueError(f"Failed to decode frames from media file: {path}")
        return frames

    def _read_skeleton_sequence(self, path: Path) -> list[np.ndarray]:
        if path.suffix.lower() == ".npy":
            array = np.load(path)
            if array.ndim != 3 or array.shape[-1] != 4:
                raise ValueError(f"Unexpected skeleton numpy shape: {array.shape} for {path}")
            return [array[index].astype(np.float32) for index in range(array.shape[0])]
        if path.is_dir():
            skeleton_paths = sorted(candidate for candidate in path.iterdir() if candidate.name.lower().endswith(SKELETON_SUFFIX))
        else:
            skeleton_paths = [path]
        if not skeleton_paths:
            raise FileNotFoundError(f"No skeleton files found in: {path}")
        frames = [self._parse_skeleton_file(candidate) for candidate in skeleton_paths]
        return frames

    def _parse_skeleton_file(self, path: Path) -> np.ndarray:
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        people: list[np.ndarray] = []
        index = 0
        while index + 1 < len(lines):
            index += 1
            if index + SKELETON_JOINTS > len(lines):
                break
            joints: list[list[float]] = []
            for _ in range(SKELETON_JOINTS):
                parts = [part.strip() for part in lines[index].split(",")]
                index += 1
                if len(parts) < 4:
                    joints = []
                    break
                joints.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])])
            if len(joints) == SKELETON_JOINTS:
                people.append(np.asarray(joints, dtype=np.float32))
        if not people:
            return np.zeros((SKELETON_JOINTS, 4), dtype=np.float32)
        return self._select_primary_person(people)

    def _select_primary_person(self, people: list[np.ndarray]) -> np.ndarray:
        def score(person: np.ndarray) -> tuple[float, float]:
            tracking = np.clip(person[:, 3], 0.0, None)
            confidence = float(tracking.sum())
            valid = tracking > 0
            mean_depth = float(person[valid, 2].mean()) if np.any(valid) else float("inf")
            return confidence, -mean_depth

        best_index = max(range(len(people)), key=lambda idx: score(people[idx]))
        return people[best_index]

    def _sample_indices(self, frame_count: int) -> list[int]:
        if frame_count <= 0:
            raise ValueError("Frame list is empty.")
        if frame_count == 1:
            return [0 for _ in range(self.clip_length)]

        span = min(frame_count, max(self.clip_length, self.clip_length * max(1, self.frame_stride)))
        if frame_count > span and self.temporal_jitter:
            start = int(np.random.randint(0, frame_count - span + 1))
        else:
            start = max(0, (frame_count - span) // 2)
        stop = start + span - 1
        indices = np.linspace(start, stop, num=self.clip_length)
        clipped = np.clip(indices.round().astype(np.int64), 0, frame_count - 1)
        return clipped.tolist()

    def _sample_transform(
        self,
        rgb_frames: list[np.ndarray] | None,
        depth_frames: list[np.ndarray] | None,
        indices: list[int],
    ) -> dict[str, int | float | bool]:
        reference = rgb_frames if rgb_frames is not None else depth_frames
        if reference is None:
            flip = bool(self.is_training and np.random.random() < self.random_horizontal_flip_prob)
            return {
                "flip": flip,
                "brightness": 1.0,
                "contrast": 1.0,
            }

        reference_frame = reference[int(indices[0])]
        height, width = reference_frame.shape[:2]
        target_short_side = max(self.image_size, int(round(self.image_size * self.resize_scale)))
        scale = target_short_side / float(min(height, width))
        resized_height = max(self.image_size, int(round(height * scale)))
        resized_width = max(self.image_size, int(round(width * scale)))

        max_top = max(0, resized_height - self.image_size)
        max_left = max(0, resized_width - self.image_size)

        if self.is_training:
            top = int(np.random.randint(0, max_top + 1)) if max_top > 0 else 0
            left = int(np.random.randint(0, max_left + 1)) if max_left > 0 else 0
            flip = bool(np.random.random() < self.random_horizontal_flip_prob)
            brightness = 1.0 + float(np.random.uniform(-self.color_jitter_strength, self.color_jitter_strength))
            contrast = 1.0 + float(np.random.uniform(-self.color_jitter_strength, self.color_jitter_strength))
        else:
            top = max_top // 2
            left = max_left // 2
            flip = False
            brightness = 1.0
            contrast = 1.0

        return {
            "resized_height": resized_height,
            "resized_width": resized_width,
            "top": top,
            "left": left,
            "flip": flip,
            "brightness": brightness,
            "contrast": contrast,
        }

    def _resize_frame(self, frame: np.ndarray, width: int, height: int, grayscale: bool) -> np.ndarray:
        if frame.shape[0] == height and frame.shape[1] == width:
            return frame
        shrinking = height < frame.shape[0] or width < frame.shape[1]
        if grayscale:
            interpolation = cv2.INTER_NEAREST if shrinking else cv2.INTER_LINEAR
        else:
            interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
        return cv2.resize(frame, (width, height), interpolation=interpolation)

    def _apply_crop(self, frame: np.ndarray, top: int, left: int) -> np.ndarray:
        return frame[top : top + self.image_size, left : left + self.image_size]

    def _process_rgb_frame(self, frame: np.ndarray, transform: dict[str, int | float | bool]) -> np.ndarray:
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        resized = self._resize_frame(
            frame,
            width=int(transform["resized_width"]),
            height=int(transform["resized_height"]),
            grayscale=False,
        )
        cropped = self._apply_crop(resized, top=int(transform["top"]), left=int(transform["left"]))
        if bool(transform["flip"]):
            cropped = np.ascontiguousarray(cropped[:, ::-1, :])

        array = cropped.astype(np.float32) / 255.0
        if self.color_jitter_strength > 0.0:
            array = np.clip(array * float(transform["brightness"]), 0.0, 1.0)
            array = np.clip((array - 0.5) * float(transform["contrast"]) + 0.5, 0.0, 1.0)

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        array = (array - mean) / std
        return np.transpose(array, (2, 0, 1))

    def _process_depth_frame(self, frame: np.ndarray, transform: dict[str, int | float | bool]) -> np.ndarray:
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        resized = self._resize_frame(
            frame,
            width=int(transform["resized_width"]),
            height=int(transform["resized_height"]),
            grayscale=True,
        )
        cropped = self._apply_crop(resized, top=int(transform["top"]), left=int(transform["left"]))
        if bool(transform["flip"]):
            cropped = np.ascontiguousarray(cropped[:, ::-1])

        array = cropped.astype(np.float32)
        if self.depth_max_value > 0.0:
            array = array / self.depth_max_value
        else:
            max_value = float(array.max())
            if max_value > 0.0:
                array = array / max_value
        array = np.clip(array, 0.0, 1.0)
        return array[None, :, :]

    def _visual_frames_to_tensor(
        self,
        frames: list[np.ndarray],
        indices: list[int],
        grayscale: bool,
        transform: dict[str, int | float | bool],
    ) -> torch.Tensor:
        processed: list[np.ndarray] = []
        for index in indices:
            frame = frames[int(index)]
            if grayscale:
                processed.append(self._process_depth_frame(frame, transform))
            else:
                processed.append(self._process_rgb_frame(frame, transform))
        stacked = np.stack(processed, axis=0)
        return torch.from_numpy(stacked)

    def _skeleton_frames_to_tensor(
        self,
        frames: list[np.ndarray],
        indices: list[int],
        transform: dict[str, int | float | bool],
    ) -> torch.Tensor:
        sampled = np.stack([frames[int(index)] for index in indices], axis=0).astype(np.float32)
        coords = sampled[..., :3]
        states = np.clip(sampled[..., 3:4] / 2.0, 0.0, 1.0)
        valid = states[..., 0] > 0.0

        roots = coords[:, 0:1, :].copy()
        for frame_index in range(coords.shape[0]):
            if not valid[frame_index].any():
                roots[frame_index, 0, :] = 0.0
                continue
            if not valid[frame_index, 0]:
                roots[frame_index, 0, :] = coords[frame_index, valid[frame_index]].mean(axis=0)

        coords = coords - roots
        valid_norms = np.linalg.norm(coords, axis=-1)[valid]
        scale = float(np.percentile(valid_norms, 90)) if valid_norms.size else 1.0
        if scale <= 1e-6:
            scale = 1.0
        coords = coords / scale

        if bool(transform.get("flip", False)):
            coords[..., 0] = -coords[..., 0]

        normalized = np.concatenate([coords, states], axis=-1)
        return torch.from_numpy(normalized.astype(np.float32))


def build_dataset_from_config(
    config: dict[str, Any],
    manifest_path: str | Path,
    split: str,
    required_modalities: Iterable[str],
    temporal_jitter: bool | None = None,
) -> ActionClipDataset:
    dataset_config = config["dataset"]
    if temporal_jitter is None:
        temporal_jitter = bool(dataset_config.get("temporal_jitter", False))

    return ActionClipDataset(
        manifest_path=manifest_path,
        split=split,
        clip_length=int(dataset_config["clip_length"]),
        frame_stride=int(dataset_config["frame_stride"]),
        image_size=int(dataset_config["image_size"]),
        required_modalities=required_modalities,
        resize_scale=float(dataset_config.get("resize_scale", 1.0)),
        random_horizontal_flip_prob=float(dataset_config.get("random_horizontal_flip_prob", 0.0)),
        color_jitter_strength=float(dataset_config.get("color_jitter_strength", 0.0)),
        depth_max_value=float(dataset_config.get("depth_max_value", 4000.0)),
        temporal_jitter=temporal_jitter,
    )
