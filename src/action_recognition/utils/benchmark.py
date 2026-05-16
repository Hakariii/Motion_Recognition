from __future__ import annotations

import time
from typing import Any

import torch
from thop import profile


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
    }


def build_dummy_inputs(
    batch_size: int,
    clip_length: int,
    image_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rgb = torch.randn(batch_size, clip_length, 3, image_size, image_size, device=device)
    depth = torch.randn(batch_size, clip_length, 1, image_size, image_size, device=device)
    skeleton = torch.randn(batch_size, clip_length, 20, 4, device=device)
    skeleton[..., 3] = torch.ones(batch_size, clip_length, 20, device=device)
    return rgb, depth, skeleton


def benchmark_model(
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    clip_length: int,
    image_size: int,
    warmup_steps: int = 10,
    benchmark_steps: int = 30,
) -> dict[str, Any]:
    model = model.to(device)
    model.eval()

    rgb, depth, skeleton = build_dummy_inputs(
        batch_size=batch_size,
        clip_length=clip_length,
        image_size=image_size,
        device=device,
    )

    with torch.no_grad():
        for _ in range(warmup_steps):
            _ = model(rgb, depth, skeleton)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            for _ in range(benchmark_steps):
                _ = model(rgb, depth, skeleton)
            end_event.record()
            torch.cuda.synchronize(device)
            latency_ms = start_event.elapsed_time(end_event) / benchmark_steps
            peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        else:
            start = time.perf_counter()
            for _ in range(benchmark_steps):
                _ = model(rgb, depth, skeleton)
            end = time.perf_counter()
            latency_ms = ((end - start) / benchmark_steps) * 1000.0
            peak_memory_mb = None

        flops, _ = profile(model, inputs=(rgb, depth, skeleton), verbose=False)

    stats = count_parameters(model)
    stats.update(
        {
            "flops": int(flops),
            "latency_ms": float(latency_ms),
            "peak_memory_mb": None if peak_memory_mb is None else float(peak_memory_mb),
        }
    )
    return stats
