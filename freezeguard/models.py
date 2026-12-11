"""Models: a classic freeze-index baseline and a tiny CNN sized with the chip in mind."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import TARGET_HZ


def freeze_index(windows: np.ndarray) -> np.ndarray:
    """Classic Moore et al. (2008) freeze index on the vertical axis: power in the
    "freeze" band (3-8 Hz) over power in the "locomotion" band (0.5-3 Hz).

    windows: (n, 3, win). Returns log freeze index per window (higher = more freeze-like).
    It was designed to DETECT freezes, so it's a deliberately simple baseline for prediction."""
    v = windows[:, 0, :] - windows[:, 0, :].mean(axis=1, keepdims=True)
    spec = np.abs(np.fft.rfft(v * np.hanning(v.shape[1]), axis=1)) ** 2
    f = np.fft.rfftfreq(v.shape[1], 1 / TARGET_HZ)
    freeze = spec[:, (f >= 3) & (f < 8)].sum(axis=1)
    loco = spec[:, (f >= 0.5) & (f < 3)].sum(axis=1)
    return np.log((freeze + 1e-9) / (loco + 1e-9))


class TinyFoGNet(nn.Module):
    """About 25k parameters (~25 KB as int8), well inside the 256 KB flash budget."""

    def __init__(self, in_ch: int = 3, width: int = 24, dropout: float = 0.2):
        super().__init__()
        w = width

        def block(i, o, k, s):
            return nn.Sequential(nn.Conv1d(i, o, k, stride=s, padding=k // 2, bias=False), nn.BatchNorm1d(o), nn.ReLU())

        self.features = nn.Sequential(
            block(in_ch, w, 7, 2),
            block(w, w, 5, 2),
            block(w, 2 * w, 5, 2),
            block(2 * w, 2 * w, 3, 2),
            block(2 * w, 3 * w, 3, 2),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(3 * w, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Remove each window's mean (gravity and posture) so the model focuses on movement
        # and doesn't depend on exactly how the belt sits.
        x = x - x.mean(dim=2, keepdim=True)
        h = self.features(x).mean(dim=2)
        return self.head(h).squeeze(1)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------------------
# Model registry: training picks a model by name (--model, or MODEL in the notebook).
# --------------------------------------------------------------------------------------

MODEL_NAMES = ("tinyfognet", "my_cnn", "large_cnn")


def build_model(name: str, dropout: float | None = None) -> nn.Module:
    """Return a fresh, untrained model by name. dropout=None keeps the model's default."""
    kw = {} if dropout is None else {"dropout": dropout}
    if name == "tinyfognet":
        return TinyFoGNet(**kw)
    if name == "my_cnn":
        from .my_cnn import MyCNN  # your own design, in freezeguard/my_cnn.py

        return MyCNN(**kw)
    if name == "large_cnn":
        from .large_cnn import LargeCNN  # much larger residual CNN, freezeguard/large_cnn.py

        return LargeCNN(**kw)
    raise ValueError(f"unknown model {name!r}; choose one of {MODEL_NAMES}")
