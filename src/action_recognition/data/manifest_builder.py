from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import pandas as pd

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
VIDEO_SUFFIXES = {".avi", ".mp4", ".mov", ".mkv", ".mpg", ".mpeg"}
SKELETON_SUFFIX = "_skeletons.txt"

N_UCLA_ACTION_MAP = {
    "a01": "pick_up_with_one_hand",
    "a02": "pick_up_with_two_hands",
    "a03": "drop_trash",
    "a04": "walk_around",
    "a05": "sit_down",
    "a06": "stand_up",
    "a08": "donning",
    "a09": "doffing",
    "a11": "throw",
    "a12": "carry",
}

MODALITY_TOKENS = {
    "rgb": ("rgb", "color", "colour"),
    "depth": ("depth", "depths", "depthmap", "depthmaps", "dep"),
    "skeleton": ("skeleton", "skeletons", "joint", "joints"),
}

IGNORE_TOKENS = {
    "",
    "data",
    "raw",
    "processed",
    "nwucla",
    "multiview",
    "action",
    "dataset",
}


@dataclass
class MediaCandidate:
    modality: str
    path: Path
    kind: str
    sample_key: str
    sample_id: str
    label: str
    subject: str | None
    camera: str | None
    repetition: str | None
    num_frames: int
    fps: float | None


def normalize_token(value: str) -> str:
    lowered = value.lower().strip()
    return re.sub(r"[^a-z0-9]+", "_", lowered).strip("_")


def detect_modality(path: Path) -> str | None:
    text = normalize_token(str(path))
    for modality, tokens in MODALITY_TOKENS.items():
        if any(token in text for token in tokens):
            return modality
    return None


def strip_modality_tokens(value: str) -> str:
    output = normalize_token(value)
    for tokens in MODALITY_TOKENS.values():
        for token in tokens:
            output = re.sub(rf"(^|_){re.escape(token)}($|_)", "_", output)
    output = re.sub(r"_+", "_", output).strip("_")
    return output


def infer_label(sample_id: str, candidate_path: Path) -> str:
    lowered = sample_id.lower()
    for prefix, label in N_UCLA_ACTION_MAP.items():
        if prefix in lowered:
            return label

    for part in reversed(candidate_path.parts):
        token = normalize_token(part)
        if token and token not in IGNORE_TOKENS and token not in N_UCLA_ACTION_MAP:
            return token
    return "unknown"


def infer_subject(sample_id: str) -> str | None:
    match = re.search(r"(?:^|[_-])(s|sub|subject|person)(\d+)(?:$|[_-])", f"_{sample_id.lower()}_")
    if match:
        return match.group(2)
    return None


def infer_camera(sample_id: str, candidate_path: Path) -> str | None:
    match = re.search(r"(?:^|[_-])(v|view|cam|camera)(\d+)(?:$|[_-])", f"_{sample_id.lower()}_")
    if match:
        return match.group(2)

    for part in candidate_path.parts:
        part_match = re.fullmatch(r"view[_-]?(\d+)", normalize_token(part))
        if part_match:
            return part_match.group(1)
    return None


def infer_repetition(sample_id: str) -> str | None:
    match = re.search(r"(?:^|[_-])(e|rep|repeat)(\d+)(?:$|[_-])", f"_{sample_id.lower()}_")
    if match:
        return match.group(2)
    return None


def build_sample_identity(root_dir: Path, candidate_path: Path) -> tuple[str, str]:
    relative = candidate_path.relative_to(root_dir)
    parts = list(relative.parts)
    if candidate_path.is_dir():
        if parts and detect_modality(Path(parts[-1])) is not None:
            parts = parts[:-1]
    else:
        stem = strip_modality_tokens(Path(parts[-1]).stem)
        if stem:
            parts[-1] = stem
        else:
            parts = parts[:-1]

    normalized_parts = [normalize_token(part) for part in parts if normalize_token(part) not in IGNORE_TOKENS]
    sample_key = "/".join(normalized_parts)
    sample_id = normalized_parts[-1] if normalized_parts else strip_modality_tokens(candidate_path.stem)
    return sample_key, sample_id


def count_image_frames(path: Path) -> int:
    return sum(1 for child in path.iterdir() if child.suffix.lower() in IMAGE_SUFFIXES)


def count_skeleton_frames(path: Path) -> int:
    return sum(1 for child in path.iterdir() if child.name.lower().endswith(SKELETON_SUFFIX))


def count_mixed_sample_frames(path: Path) -> dict[str, int]:
    counts = {"rgb": 0, "depth": 0, "skeleton": 0}
    for child in path.iterdir():
        lowered = child.name.lower()
        if child.suffix.lower() in IMAGE_SUFFIXES and "_rgb" in lowered:
            counts["rgb"] += 1
        elif child.suffix.lower() in IMAGE_SUFFIXES and "_depth." in lowered and "_depth_vis" not in lowered and "_maprgbd" not in lowered:
            counts["depth"] += 1
        elif lowered.endswith(SKELETON_SUFFIX):
            counts["skeleton"] += 1
    return counts


def inspect_video(path: Path) -> tuple[int, float | None]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return 0, None
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    capture.release()
    return frame_count, fps if fps > 0 else None


def collect_media_candidates(root_dir: Path) -> list[MediaCandidate]:
    results: list[MediaCandidate] = []
    for path in root_dir.rglob("*"):
        if path.is_dir():
            mixed_counts = count_mixed_sample_frames(path)
            if any(value > 0 for value in mixed_counts.values()):
                sample_key, sample_id = build_sample_identity(root_dir, path)
                label = infer_label(sample_id, path)
                subject = infer_subject(sample_id)
                camera = infer_camera(sample_id, path)
                repetition = infer_repetition(sample_id)
                for modality in ("rgb", "depth", "skeleton"):
                    if mixed_counts[modality] <= 0:
                        continue
                    results.append(
                        MediaCandidate(
                            modality=modality,
                            path=path,
                            kind="mixed_frames",
                            sample_key=sample_key,
                            sample_id=sample_id,
                            label=label,
                            subject=subject,
                            camera=camera,
                            repetition=repetition,
                            num_frames=mixed_counts[modality],
                            fps=None,
                        )
                    )
                continue

            modality = detect_modality(path)
            if modality is None:
                continue
            if modality == "skeleton":
                num_frames = count_skeleton_frames(path)
            else:
                num_frames = count_image_frames(path)
            if num_frames == 0:
                continue
            sample_key, sample_id = build_sample_identity(root_dir, path)
            results.append(
                MediaCandidate(
                    modality=modality,
                    path=path,
                    kind="frames",
                    sample_key=sample_key,
                    sample_id=sample_id,
                    label=infer_label(sample_id, path),
                    subject=infer_subject(sample_id),
                    camera=infer_camera(sample_id, path),
                    repetition=infer_repetition(sample_id),
                    num_frames=num_frames,
                    fps=None,
                )
            )
        elif path.suffix.lower() in VIDEO_SUFFIXES:
            modality = detect_modality(path)
            if modality is None:
                continue
            frame_count, fps = inspect_video(path)
            sample_key, sample_id = build_sample_identity(root_dir, path)
            results.append(
                MediaCandidate(
                    modality=modality,
                    path=path,
                    kind="video",
                    sample_key=sample_key,
                    sample_id=sample_id,
                    label=infer_label(sample_id, path),
                    subject=infer_subject(sample_id),
                    camera=infer_camera(sample_id, path),
                    repetition=infer_repetition(sample_id),
                    num_frames=frame_count,
                    fps=fps,
                )
            )
    return results


def assign_cross_view_split(camera: str | None, protocol: str) -> str:
    if camera is None:
        return "unassigned"
    train_views = set(protocol[:2])
    test_view = protocol[2]
    if camera == test_view:
        return "test"
    if camera in train_views:
        return "train"
    return "unassigned"


def apply_validation_split(frame: pd.DataFrame, val_ratio: float) -> pd.DataFrame:
    if val_ratio <= 0:
        return frame

    output = frame.copy()
    for label, label_rows in output.loc[output["split"] == "train"].groupby("label", sort=True):
        del label
        indices = label_rows.sort_values("sample_id").index.tolist()
        if len(indices) < 2:
            continue
        count = max(1, int(round(len(indices) * val_ratio)))
        val_indices = indices[-count:]
        output.loc[val_indices, "split"] = "val"
    return output


def build_manifest_frame(
    dataset_root: str | Path,
    protocol: str = "123",
    val_ratio: float = 0.2,
) -> pd.DataFrame:
    root_dir = Path(dataset_root).resolve()
    candidates = collect_media_candidates(root_dir)
    grouped: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        if candidate.sample_key not in grouped:
            grouped[candidate.sample_key] = {
                "sample_id": candidate.sample_id,
                "label": candidate.label,
                "subject": candidate.subject,
                "camera": candidate.camera,
                "repetition": candidate.repetition,
                "rgb_path": None,
                "depth_path": None,
                "skeleton_path": None,
                "num_frames": candidate.num_frames,
                "fps": candidate.fps,
                "valid": True,
            }
        row = grouped[candidate.sample_key]
        row[f"{candidate.modality}_path"] = str(candidate.path.relative_to(root_dir))
        row["num_frames"] = min(
            int(row["num_frames"] or candidate.num_frames or 0),
            int(candidate.num_frames or row["num_frames"] or 0),
        )
        if row["fps"] is None and candidate.fps is not None:
            row["fps"] = candidate.fps
        if row["label"] == "unknown" and candidate.label != "unknown":
            row["label"] = candidate.label
        if row["subject"] is None and candidate.subject is not None:
            row["subject"] = candidate.subject
        if row["camera"] is None and candidate.camera is not None:
            row["camera"] = candidate.camera
        if row["repetition"] is None and candidate.repetition is not None:
            row["repetition"] = candidate.repetition

    records: list[dict[str, Any]] = []
    for sample_key, row in grouped.items():
        row["sample_key"] = sample_key
        row["split"] = assign_cross_view_split(row["camera"], protocol=protocol)
        row["valid"] = bool(row["rgb_path"] and row["depth_path"] and row["skeleton_path"])
        records.append(row)

    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        raise ValueError(f"No RGB/Depth samples discovered under {root_dir}")

    frame = frame.sort_values(["label", "sample_id"]).reset_index(drop=True)
    frame = apply_validation_split(frame, val_ratio=val_ratio)
    return frame


def build_subset_frame(frame: pd.DataFrame, samples_per_class: int) -> pd.DataFrame:
    if samples_per_class <= 0:
        return frame.copy()
    subset_parts: list[pd.DataFrame] = []
    for _, group in frame.groupby(["split", "label"], sort=True):
        subset_parts.append(group.sort_values("sample_id").head(samples_per_class))
    return pd.concat(subset_parts, axis=0).sort_values(["split", "label", "sample_id"]).reset_index(drop=True)


def build_manifest_metadata(
    dataset_root: str | Path,
    manifest_path: str | Path,
    protocol: str,
    frame: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "dataset_root": str(Path(dataset_root).resolve()),
        "manifest_path": str(Path(manifest_path).resolve()),
        "protocol": protocol,
        "num_samples": int(len(frame)),
        "num_valid_samples": int(frame["valid"].sum()),
        "labels": sorted(frame["label"].dropna().unique().tolist()),
        "split_counts": frame["split"].value_counts().sort_index().to_dict(),
    }


def write_manifest(frame: pd.DataFrame, manifest_path: str | Path, metadata: dict[str, Any]) -> None:
    output_path = Path(manifest_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    metadata_path = output_path.with_suffix(".meta.json")
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
