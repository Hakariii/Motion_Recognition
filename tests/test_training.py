from __future__ import annotations

import torch

from action_recognition.models import build_model


def test_single_train_step_runs() -> None:
    model = build_model(
        variant="rgbd_early_fusion",
        num_classes=4,
        base_channels=8,
        temporal_hidden_dim=16,
        dropout=0.1,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()

    rgb = torch.randn(2, 4, 3, 32, 32)
    depth = torch.randn(2, 4, 1, 32, 32)
    skeleton = torch.randn(2, 4, 20, 4)
    skeleton[..., 3] = 1.0
    labels = torch.tensor([0, 1], dtype=torch.long)

    optimizer.zero_grad(set_to_none=True)
    logits = model(rgb, depth, skeleton)
    loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()

    assert float(loss.item()) > 0.0
