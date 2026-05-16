from __future__ import annotations

import torch

from action_recognition.models import SUPPORTED_VARIANTS, build_model
from action_recognition.utils.benchmark import count_parameters


def _dummy_inputs(batch_size: int = 2, clip_length: int = 8, image_size: int = 64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rgb = torch.randn(batch_size, clip_length, 3, image_size, image_size)
    depth = torch.randn(batch_size, clip_length, 1, image_size, image_size)
    skeleton = torch.randn(batch_size, clip_length, 20, 4)
    skeleton[..., 3] = 1.0
    return rgb, depth, skeleton


def test_variants_produce_expected_shape() -> None:
    rgb, depth, skeleton = _dummy_inputs()
    for variant in SUPPORTED_VARIANTS:
        model = build_model(
            variant=variant,
            num_classes=10,
            base_channels=16,
            temporal_hidden_dim=64,
            dropout=0.1,
        )
        logits = model(rgb, depth, skeleton)
        assert logits.shape == (2, 10)


def test_rgbd_variants_have_more_parameters_than_single_branch_rgb() -> None:
    rgb_model = build_model(
        variant="rgb",
        num_classes=10,
        base_channels=16,
        temporal_hidden_dim=64,
        dropout=0.1,
    )
    early_fusion_model = build_model(
        variant="rgbd_early_fusion",
        num_classes=10,
        base_channels=16,
        temporal_hidden_dim=64,
        dropout=0.1,
    )
    two_branch_model = build_model(
        variant="rgbd_two_branch",
        num_classes=10,
        base_channels=16,
        temporal_hidden_dim=64,
        dropout=0.1,
    )

    rgb_params = count_parameters(rgb_model)["total_params"]
    early_params = count_parameters(early_fusion_model)["total_params"]
    two_branch_params = count_parameters(two_branch_model)["total_params"]

    assert early_params > rgb_params
    assert two_branch_params > early_params
