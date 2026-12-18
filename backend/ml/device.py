"""
Device & Accelerator Detection Utility (Kaggle TPU v5e-8 / CUDA GPU / CPU).

Gracefully handles environments where torch or torch_xla are not installed
(e.g., local Windows CPU inference) while enabling full 8-core XLA TPU
execution inside Kaggle Notebooks.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AcceleratorInfo:
    """Resolved compute backend metadata."""

    backend: str  # "tpu_xla" | "cuda" | "cpu" | "numpy_only"
    world_size: int
    device_name: str
    torch_available: bool
    xla_available: bool


def detect_accelerator() -> AcceleratorInfo:
    """Detect Kaggle TPU (torch_xla), CUDA GPU, CPU PyTorch, or NumPy-only runtime."""
    torch_avail = importlib.util.find_spec("torch") is not None
    xla_avail = importlib.util.find_spec("torch_xla") is not None

    if not torch_avail:
        return AcceleratorInfo(
            backend="numpy_only",
            world_size=1,
            device_name="cpu-numpy",
            torch_available=False,
            xla_available=False,
        )

    if xla_avail:
        try:
            import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]
            import torch_xla.runtime as xr  # type: ignore[import-not-found]

            dev = xm.xla_device()
            ws = int(xr.world_size())
            return AcceleratorInfo(
                backend="tpu_xla",
                world_size=ws,
                device_name=str(dev),
                torch_available=True,
                xla_available=True,
            )
        except Exception:
            pass

    import torch  # type: ignore[import-not-found]

    if torch.cuda.is_available():
        return AcceleratorInfo(
            backend="cuda",
            world_size=int(torch.cuda.device_count()),
            device_name=torch.cuda.get_device_name(0),
            torch_available=True,
            xla_available=xla_avail,
        )

    return AcceleratorInfo(
        backend="cpu",
        world_size=1,
        device_name="cpu",
        torch_available=True,
        xla_available=xla_avail,
    )


def get_torch_device() -> Any:
    """Return the active torch.device / XLA device when torch is installed."""
    info = detect_accelerator()
    if info.backend == "tpu_xla":
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        return xm.xla_device()
    import torch  # type: ignore[import-not-found]

    if info.backend == "cuda":
        return torch.device("cuda")
    return torch.device("cpu")
