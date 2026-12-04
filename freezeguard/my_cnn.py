"""FreezeGuard CNN v1 ("my_cnn").

Train it with  --model my_cnn  (or MODEL = "my_cnn" in the training notebook).
Check it with:  python scripts/check_model.py my_cnn

THE CONTRACT (everything else in the project relies on this):

  input  x: torch.Tensor of shape [batch, 3, 256]
            3 channels = lower-back acceleration in g:
              x[:, 0] vertical (about -1 g when standing still)
              x[:, 1] side to side (medio-lateral)
              x[:, 2] forward-back (antero-posterior)
            256 samples = 4 seconds at 64 samples per second
  output    torch.Tensor of shape [batch]: one raw score ("logit") per window.
            Higher = "a freeze will start in 2 to 5 seconds".
            No sigmoid at the end: the loss function applies it.

Budget for the belt's chip: at most ~200,000 parameters (~200 KB as int8).

v1 DESIGN, and why each choice was made
---------------------------------------
1. Remove each window's mean (gravity and how the belt sits), like TinyFoGNet.
2. Add a 4th channel: the size of the movement, |a| = sqrt(v^2 + ml^2 + ap^2), after
   removing the mean. It doesn't depend on which way the belt is turned, so it should
   transfer better to other datasets and devices (FoG-STAR, Daphnet).
3. A wide first layer: 16 filters with kernels of 15 samples (0.23 s), stride 1. That's long
   enough to hold a full cycle of 4-8 Hz trembling, so each filter can act as a learned
   frequency band. Keeping stride 1 here also makes the filters easy to plot and explain.
4. Four more conv blocks shrink time 256 -> 16 steps (each step = 0.25 s) while widening
   to 64 features. The last block is residual with dilation 2, so the network sees
   patterns spread over several seconds (e.g. steps getting shorter and faster) without
   many extra parameters.
5. The last conv layer keeps a time axis (16 steps), so Grad-CAM can show WHEN in the
   4 s window the evidence for a warning appeared.
6. Both average and max pooling over time: the average captures steady changes
   (cadence creeping up), the max captures short bursts (a few seconds of trembling).
7. Batch norm after each conv for stable training; dropout 0.3 before the last layer,
   because ~90 training people is not many.

Size: 40,449 parameters (~40 KB as int8), well inside the budget.
"""

from __future__ import annotations

import torch
from torch import nn


def _block(c_in: int, c_out: int, k: int, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    pad = dilation * (k - 1) // 2
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, k, stride=stride, padding=pad, dilation=dilation, bias=False),
        nn.BatchNorm1d(c_out),
        nn.ReLU(),
    )


class MyCNN(nn.Module):
    def __init__(self, dropout: float = 0.3):
        super().__init__()
        # Front end: learned frequency bands, full time resolution (256 steps).
        self.front = _block(4, 16, k=15)
        # Body: shrink time 256 -> 128 -> 64 -> 32 -> 16, widen features 16 -> 64.
        self.pool = nn.MaxPool1d(2)
        self.body = nn.Sequential(
            _block(16, 32, k=7, stride=2),
            _block(32, 48, k=5, stride=2),
            _block(48, 64, k=5, stride=2),
        )
        # Residual block with dilation: longer reach over time for few parameters.
        self.context = _block(64, 64, k=3, dilation=2)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * 64, 1))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """[batch, 3, 256] -> last conv feature map [batch, 64, 16] (used for Grad-CAM)."""
        x = x - x.mean(dim=2, keepdim=True)
        mag = torch.sqrt((x * x).sum(dim=1, keepdim=True) + 1e-8)
        h = self.front(torch.cat([x, mag], dim=1))
        h = self.body(self.pool(h))
        return h + self.context(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.head(pooled).squeeze(1)
