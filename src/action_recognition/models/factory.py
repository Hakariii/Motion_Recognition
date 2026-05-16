from __future__ import annotations

from action_recognition.models.classifiers import (
    DepthClassifier,
    RGBClassifier,
    RGBDEarlyFusionClassifier,
    RGBDSkeletonFusionClassifier,
    RGBDTwoBranchFusionClassifier,
    RGBSkeletonFusionClassifier,
    SkeletonClassifier,
)
from action_recognition.variants import SUPPORTED_VARIANTS


MODEL_BUILDERS = {
    "rgb": RGBClassifier,
    "depth": DepthClassifier,
    "rgbd_early_fusion": RGBDEarlyFusionClassifier,
    "rgbd_two_branch": RGBDTwoBranchFusionClassifier,
    "skeleton": SkeletonClassifier,
    "rgb_skeleton_fusion": RGBSkeletonFusionClassifier,
    "rgbd_skeleton_fusion": RGBDSkeletonFusionClassifier,
}


def build_model(
    variant: str,
    num_classes: int,
    base_channels: int,
    temporal_hidden_dim: int,
    dropout: float,
):
    if variant not in MODEL_BUILDERS:
        raise ValueError(f"Unsupported model variant: {variant}")

    return MODEL_BUILDERS[variant](
        num_classes=num_classes,
        base_channels=base_channels,
        temporal_hidden_dim=temporal_hidden_dim,
        dropout=dropout,
    )


missing_builders = set(SUPPORTED_VARIANTS) - set(MODEL_BUILDERS)
if missing_builders:
    raise RuntimeError(f"Missing model builders: {sorted(missing_builders)}")
