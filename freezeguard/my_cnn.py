"""YOUR 1D-CNN. Design it here.

Train it with  --model my_cnn  (or MODEL = "my_cnn" in the training notebook).
Check it first with:  python scripts/check_model.py my_cnn

THE CONTRACT (everything else in the project relies on this):

  input  x: torch.Tensor of shape [batch, 3, 256]
            3 channels = lower-back acceleration in g:
              x[:, 0] vertical (about -1 g when standing still)
              x[:, 1] side to side (medio-lateral)
              x[:, 2] forward-back (antero-posterior)
            256 samples = 4 seconds at 64 samples per second
  output    torch.Tensor of shape [batch]: one raw score ("logit") per window.
            Higher = "a freeze will start in 2 to 5 seconds".
            Do NOT put a sigmoid at the end: the loss function applies it.

Budget for the belt's chip: at most ~200,000 parameters (~200 KB as int8).

Things to decide (write down WHY for each; judges will ask):
  * Do you remove gravity / posture first? (TinyFoGNet subtracts each window's mean.)
  * How many conv layers, how many filters each, and which kernel sizes?
    Hint: at 64 Hz, one cycle of 3-8 Hz trembling lasts 8 to 21 samples.
  * How do you shrink the 256 time steps: stride, pooling, or both?
  * Batch norm? Dropout? Which activation?
  * How do you turn the last feature map into one number (global average pool,
    max pool, flatten + linear ...)?
  * If you want it explainable by design: what should the first layer's filters mean?

See freezeguard/models.py (TinyFoGNet) for a working example, and docs/cnn_guide.md.
"""

from __future__ import annotations

import torch
from torch import nn


class MyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: define your layers here, for example with nn.Conv1d, nn.BatchNorm1d,
        # nn.ReLU, nn.MaxPool1d, nn.Dropout, nn.Linear.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, 3, 256]  ->  return: [batch]
        # TODO: pass x through your layers and return one score per window.
        raise NotImplementedError("MyCNN has no layers yet: design them in freezeguard/my_cnn.py")
