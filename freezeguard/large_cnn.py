"""FreezeGuard CNN-L: a much larger, deeper residual 1D-CNN ("large_cnn").

Train it with  --model large_cnn.  Same contract as every model here:
input [batch, 3, time] lower-back acceleration in g, output [batch] raw scores.

WHY THIS DESIGN (the hypothesis being tested)
---------------------------------------------
CNN v1 (40k parameters) and TinyFoGNet (27k) tied in every experiment. One explanation is
that both are too small to learn the subtle signs of a freeze. CNN-L tests that: it has about
4.7x the parameters of v1 (191,893 vs 40,449) and 17 convolution layers on the main path
instead of 5. If it still ties, model size was not the bottleneck and the limit is the
information in the signal.

  * Residual blocks (He et al., 2016): each block adds its input back to its output. This is
    what lets deep networks train reliably; plain stacks of 18 conv layers often train worse
    than shallow ones.
  * Four stages, widening 24 -> 40 -> 56 -> 80 features while time shrinks 8x: early stages
    see short patterns (one tremble), later stages combine them over the whole window.
  * Dilated convolutions in the last stage widen the receptive field to cover the full
    window several times over, so step rhythm and its changes are visible to the model.
  * Squeeze-and-excitation (Hu et al., 2018) in every block: the block learns which feature
    channels matter for this window (for example tremble bands) and turns the others down.
    It adds few parameters and helps explainability: the weights can be inspected.
  * Same front end as v1 (mean removal, |a| channel, wide 15-sample first filters), so any
    difference comes from depth and width, not from the input.
  * Still deployable: 191,893 parameters (~187 KB as int8), just inside the ~200 KB budget.
  * Overfitting risk with ~90 training people is handled by the same regularisation and
    early stopping as v1 (dropout, weight decay, augmentation).
"""

from __future__ import annotations

import torch
from torch import nn


class _SE(nn.Module):
    """Squeeze-and-excitation: reweight channels using a summary of the whole window."""

    def __init__(self, c: int, r: int = 8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, max(4, c // r)), nn.ReLU(), nn.Linear(max(4, c // r), c), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x.mean(dim=2)).unsqueeze(2)


class _ResBlock(nn.Module):
    """Two convolutions with batch norm, squeeze-and-excitation, and a skip connection."""

    def __init__(self, c_in: int, c_out: int, k: int, stride: int = 1, dilation: int = 1):
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.conv1 = nn.Conv1d(c_in, c_out, k, stride=stride, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, k, padding=pad, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.se = _SE(c_out)
        self.skip = (nn.Identity() if c_in == c_out and stride == 1 else
                     nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out)))
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        return self.act(h + self.skip(x))


class LargeCNN(nn.Module):
    def __init__(self, dropout: float = 0.3, widths: tuple[int, int, int, int] = (24, 40, 56, 80)):
        super().__init__()
        w1, w2, w3, w4 = widths
        self.stem = nn.Sequential(nn.Conv1d(4, w1, 15, padding=7, bias=False), nn.BatchNorm1d(w1), nn.ReLU())
        self.stages = nn.Sequential(
            _ResBlock(w1, w1, 7), _ResBlock(w1, w1, 7),                       # full time resolution
            _ResBlock(w1, w2, 5, stride=2), _ResBlock(w2, w2, 5),             # 1/2
            _ResBlock(w2, w3, 5, stride=2), _ResBlock(w3, w3, 5),             # 1/4
            _ResBlock(w3, w4, 3, stride=2), _ResBlock(w4, w4, 3, dilation=2),  # 1/8, dilated
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * w4, 1))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """[batch, 3, time] -> last feature map [batch, 80, time/8] (used for Grad-CAM)."""
        x = x - x.mean(dim=2, keepdim=True)
        mag = torch.sqrt((x * x).sum(dim=1, keepdim=True) + 1e-8)
        return self.stages(self.stem(torch.cat([x, mag], dim=1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        return self.head(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)).squeeze(1)
