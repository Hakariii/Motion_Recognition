from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class FrameEncoder(nn.Module):
    def __init__(self, input_channels: int, base_channels: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(input_channels, base_channels),
            ConvBlock(base_channels, base_channels * 2),
            ConvBlock(base_channels * 2, base_channels * 4),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.output_dim = base_channels * 4

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size, clip_length, channels, height, width = inputs.shape
        flattened = inputs.reshape(batch_size * clip_length, channels, height, width)
        encoded = self.features(flattened)
        pooled = self.pool(encoded).flatten(1)
        return pooled.reshape(batch_size, clip_length, self.output_dim)


class TemporalResidualBlock(nn.Module):
    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.activation = nn.GELU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(inputs + self.net(inputs))


class TemporalEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            TemporalResidualBlock(hidden_dim, dropout=dropout),
            TemporalResidualBlock(hidden_dim, dropout=dropout),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, frame_features: torch.Tensor) -> torch.Tensor:
        features = frame_features.transpose(1, 2)
        features = self.projection(features)
        features = self.blocks(features)
        return self.pool(features).squeeze(-1)


class ClassificationHead(nn.Module):
    def __init__(self, hidden_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class SkeletonFrameEncoder(nn.Module):
    def __init__(self, base_channels: int, dropout: float, num_joints: int = 20) -> None:
        super().__init__()
        self.num_joints = num_joints
        self.parents = torch.tensor([0, 0, 1, 2, 2, 4, 5, 6, 2, 8, 9, 10, 0, 12, 13, 14, 0, 16, 17, 18], dtype=torch.long)
        self.output_dim = base_channels * 8
        input_dim = num_joints * 10
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, self.output_dim, bias=False),
            nn.BatchNorm1d(self.output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.output_dim, self.output_dim, bias=False),
            nn.BatchNorm1d(self.output_dim),
            nn.GELU(),
        )

    def forward(self, skeleton: torch.Tensor) -> torch.Tensor:
        coords = skeleton[..., :3]
        states = skeleton[..., 3:4]

        velocity = torch.zeros_like(coords)
        velocity[:, 1:] = coords[:, 1:] - coords[:, :-1]

        parents = self.parents.to(skeleton.device)
        parent_coords = coords.index_select(dim=2, index=parents)
        bones = coords - parent_coords
        bones[:, :, 0] = 0.0

        features = torch.cat([coords, bones, velocity, states], dim=-1)
        batch_size, clip_length, joints, channels = features.shape
        flattened = features.reshape(batch_size * clip_length, joints * channels)
        encoded = self.encoder(flattened)
        return encoded.view(batch_size, clip_length, self.output_dim)


class RGBClassifier(nn.Module):
    def __init__(self, num_classes: int, base_channels: int, temporal_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.encoder = FrameEncoder(input_channels=3, base_channels=base_channels)
        self.temporal = TemporalEncoder(
            input_dim=self.encoder.output_dim,
            hidden_dim=temporal_hidden_dim,
            dropout=dropout,
        )
        self.head = ClassificationHead(temporal_hidden_dim, num_classes, dropout)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, skeleton: torch.Tensor) -> torch.Tensor:
        del depth, skeleton
        features = self.encoder(rgb)
        pooled = self.temporal(features)
        return self.head(pooled)


class DepthClassifier(nn.Module):
    def __init__(self, num_classes: int, base_channels: int, temporal_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.encoder = FrameEncoder(input_channels=1, base_channels=base_channels)
        self.temporal = TemporalEncoder(
            input_dim=self.encoder.output_dim,
            hidden_dim=temporal_hidden_dim,
            dropout=dropout,
        )
        self.head = ClassificationHead(temporal_hidden_dim, num_classes, dropout)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, skeleton: torch.Tensor) -> torch.Tensor:
        del rgb, skeleton
        features = self.encoder(depth)
        pooled = self.temporal(features)
        return self.head(pooled)


class RGBDEarlyFusionClassifier(nn.Module):
    def __init__(self, num_classes: int, base_channels: int, temporal_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.encoder = FrameEncoder(input_channels=4, base_channels=base_channels)
        self.temporal = TemporalEncoder(
            input_dim=self.encoder.output_dim,
            hidden_dim=temporal_hidden_dim,
            dropout=dropout,
        )
        self.head = ClassificationHead(temporal_hidden_dim, num_classes, dropout)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, skeleton: torch.Tensor) -> torch.Tensor:
        del skeleton
        fused = torch.cat([rgb, depth], dim=2)
        features = self.encoder(fused)
        pooled = self.temporal(features)
        return self.head(pooled)


class RGBDTwoBranchFusionClassifier(nn.Module):
    def __init__(self, num_classes: int, base_channels: int, temporal_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.rgb_encoder = FrameEncoder(input_channels=3, base_channels=base_channels)
        self.depth_encoder = FrameEncoder(input_channels=1, base_channels=base_channels)
        self.temporal = TemporalEncoder(
            input_dim=self.rgb_encoder.output_dim + self.depth_encoder.output_dim,
            hidden_dim=temporal_hidden_dim,
            dropout=dropout,
        )
        self.head = ClassificationHead(temporal_hidden_dim, num_classes, dropout)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, skeleton: torch.Tensor) -> torch.Tensor:
        del skeleton
        rgb_features = self.rgb_encoder(rgb)
        depth_features = self.depth_encoder(depth)
        fused = torch.cat([rgb_features, depth_features], dim=-1)
        pooled = self.temporal(fused)
        return self.head(pooled)


class RGBSkeletonFusionClassifier(nn.Module):
    def __init__(self, num_classes: int, base_channels: int, temporal_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.rgb_encoder = FrameEncoder(input_channels=3, base_channels=base_channels)
        self.skeleton_encoder = SkeletonFrameEncoder(base_channels=base_channels, dropout=dropout)
        self.temporal = TemporalEncoder(
            input_dim=self.rgb_encoder.output_dim + self.skeleton_encoder.output_dim,
            hidden_dim=temporal_hidden_dim,
            dropout=dropout,
        )
        self.head = ClassificationHead(temporal_hidden_dim, num_classes, dropout)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, skeleton: torch.Tensor) -> torch.Tensor:
        del depth
        rgb_features = self.rgb_encoder(rgb)
        skeleton_features = self.skeleton_encoder(skeleton)
        fused = torch.cat([rgb_features, skeleton_features], dim=-1)
        pooled = self.temporal(fused)
        return self.head(pooled)


class RGBDSkeletonFusionClassifier(nn.Module):
    def __init__(self, num_classes: int, base_channels: int, temporal_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.rgb_encoder = FrameEncoder(input_channels=3, base_channels=base_channels)
        self.depth_encoder = FrameEncoder(input_channels=1, base_channels=base_channels)
        self.skeleton_encoder = SkeletonFrameEncoder(base_channels=base_channels, dropout=dropout)
        self.temporal = TemporalEncoder(
            input_dim=self.rgb_encoder.output_dim + self.depth_encoder.output_dim + self.skeleton_encoder.output_dim,
            hidden_dim=temporal_hidden_dim,
            dropout=dropout,
        )
        self.head = ClassificationHead(temporal_hidden_dim, num_classes, dropout)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, skeleton: torch.Tensor) -> torch.Tensor:
        rgb_features = self.rgb_encoder(rgb)
        depth_features = self.depth_encoder(depth)
        skeleton_features = self.skeleton_encoder(skeleton)
        fused = torch.cat([rgb_features, depth_features, skeleton_features], dim=-1)
        pooled = self.temporal(fused)
        return self.head(pooled)


class SkeletonClassifier(nn.Module):
    def __init__(self, num_classes: int, base_channels: int, temporal_hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.encoder = SkeletonFrameEncoder(base_channels=base_channels, dropout=dropout)
        self.temporal = TemporalEncoder(
            input_dim=self.encoder.output_dim,
            hidden_dim=temporal_hidden_dim,
            dropout=dropout,
        )
        self.head = ClassificationHead(temporal_hidden_dim, num_classes, dropout)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, skeleton: torch.Tensor) -> torch.Tensor:
        del rgb, depth
        features = self.encoder(skeleton)
        pooled = self.temporal(features)
        return self.head(pooled)
