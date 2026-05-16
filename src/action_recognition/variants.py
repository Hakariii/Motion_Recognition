from __future__ import annotations

SUPPORTED_VARIANTS = (
    "rgb",
    "depth",
    "rgbd_early_fusion",
    "rgbd_two_branch",
    "skeleton",
    "rgb_skeleton_fusion",
    "rgbd_skeleton_fusion",
)

_REQUIRED_MODALITIES = {
    "rgb": ("rgb",),
    "depth": ("depth",),
    "rgbd_early_fusion": ("rgb", "depth"),
    "rgbd_two_branch": ("rgb", "depth"),
    "skeleton": ("skeleton",),
    "rgb_skeleton_fusion": ("rgb", "skeleton"),
    "rgbd_skeleton_fusion": ("rgb", "depth", "skeleton"),
}


def required_modalities_for_variant(variant: str) -> tuple[str, ...]:
    if variant not in _REQUIRED_MODALITIES:
        raise ValueError(f"Unsupported variant for modality lookup: {variant}")
    return _REQUIRED_MODALITIES[variant]
