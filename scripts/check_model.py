"""Quick checks for a model before you spend GPU time on it (runs in seconds on a laptop CPU).

    python scripts/check_model.py my_cnn
    python scripts/check_model.py tinyfognet

1. Shape:   does [batch, 3, 256] in give [batch] out?
2. Size:    parameter count, and whether it fits the belt's chip as int8.
3. Speed:   time for one window on this computer's CPU (the chip is far slower; this is only a rough guide).
4. Learning: can it learn a simple made-up task? Half the windows get a short 3-8 Hz "trembling"
   burst on the vertical axis (label 1), half don't (label 0). A working CNN should reach
   well above 90% accuracy in a few hundred steps. If it can't, there's a bug in the design.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezeguard import TARGET_HZ  # noqa: E402
from freezeguard.models import MODEL_NAMES, build_model, n_params  # noqa: E402

WIN = 4 * TARGET_HZ  # 256 samples
FLASH_BUDGET_KB = 200


def fake_windows(n: int, rng: np.random.Generator):
    """Walking-like signal; label-1 windows also get a 3-8 Hz burst somewhere in the window."""
    t = np.arange(WIN) / TARGET_HZ
    x = np.zeros((n, 3, WIN), np.float32)
    y = rng.integers(0, 2, n).astype(np.float32)
    for i in range(n):
        step_hz = rng.uniform(1.6, 2.2)
        ph = rng.uniform(0, 2 * np.pi, 3)
        x[i, 0] = -1 + 0.15 * np.sin(2 * np.pi * step_hz * t + ph[0])
        x[i, 1] = 0.08 * np.sin(np.pi * step_hz * t + ph[1])
        x[i, 2] = 0.15 * np.sin(2 * np.pi * step_hz * t + ph[2])
        x[i] += rng.normal(0, 0.03, (3, WIN))
        if y[i]:
            f, start, length = rng.uniform(3, 8), rng.integers(0, WIN - 64), rng.integers(48, 96)
            seg = slice(start, min(WIN, start + length))
            x[i, 0, seg] += 0.12 * np.sin(2 * np.pi * f * t[seg])
    return torch.from_numpy(x), torch.from_numpy(y)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=MODEL_NAMES)
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args(argv)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    try:
        model = build_model(args.model)
        out = model(torch.randn(8, 3, WIN))
    except NotImplementedError as e:
        print(f"Not ready yet: {e}")
        return 1

    ok = True
    print(f"1. Shape: input [8, 3, {WIN}] -> output {list(out.shape)}", end="  ")
    if tuple(out.shape) == (8,):
        print("OK")
    else:
        print("PROBLEM: should be [8]. Squeeze the last dimension, e.g. .squeeze(1)")
        ok = False

    p = n_params(model)
    kb = p / 1024
    print(f"2. Size: {p:,} parameters, about {kb:.0f} KB as int8 (budget {FLASH_BUDGET_KB} KB)", end="  ")
    print("OK" if kb <= FLASH_BUDGET_KB else "TOO BIG for the chip")
    ok &= kb <= FLASH_BUDGET_KB

    model.eval()
    with torch.no_grad():
        one = torch.randn(1, 3, WIN)
        for _ in range(5):
            model(one)
        t0 = time.perf_counter()
        for _ in range(50):
            model(one)
    print(f"3. Speed: {(time.perf_counter() - t0) / 50 * 1000:.2f} ms per window on this CPU")

    if not ok:
        print("Fix the problems above before the learning test.")
        return 1

    x_tr, y_tr = fake_windows(2048, rng)
    x_te, y_te = fake_windows(512, rng)
    model = build_model(args.model)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    lossf = torch.nn.BCEWithLogitsLoss()
    model.train()
    for step in range(args.steps):
        idx = torch.from_numpy(rng.integers(0, len(y_tr), 64))
        loss = lossf(model(x_tr[idx]), y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        acc = ((model(x_te) > 0).float() == y_te).float().mean().item()
    verdict = "OK" if acc >= 0.9 else "LOW: check the design (or try more --steps)"
    print(f"4. Learning test: {acc:.1%} accuracy on made-up trembling windows after {args.steps} steps  {verdict}")
    return 0 if acc >= 0.9 else 1


if __name__ == "__main__":
    sys.exit(main())
