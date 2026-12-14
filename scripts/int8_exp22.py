"""Experiment 22: does the freeze detector still work after shrinking it to int8 for the belt?

The belt's chip (nRF52840: Arm Cortex-M4F, 64 MHz, 1 MB flash, 256 KB RAM; our budget is
256 KB flash / 64 KB RAM / 100 ms per window) runs neural networks fastest with 8-bit integer
("int8") arithmetic, e.g. with TensorFlow Lite Micro or CMSIS-NN. This script simulates exactly
that arithmetic on the experiment-18 detector (CNN v1, 2 s windows, 5 seeds), without retraining
("post-training quantization", Jacob et al., 2018):

  * batch norm is folded into the conv weights (as the chip would run it);
  * weights: int8, one scale per output channel (symmetric);
  * activations: int8, one scale per tensor, set from min/max on 4,000 windows of the
    contest TRAINING people (calibration data the detector already saw, no test data);
  * the first steps (remove the mean, add |a|) stay in float: the M4F has a float unit and
    they are a few hundred operations.

It then scores every 0.5 s hop of every test recording, like the belt would, and compares the
int8 detector with the original float detector at the same false-alarm budget (thresholds
picked on contest-validation people, separately for each version). It also counts the model's
size, memory and multiply-adds, and estimates the time per window on the chip.

    python scripts/int8_exp22.py --data data/processed \
        --runs outputs/kaggle/e18/outputs/e18_detect_2s_domain_s{0..4} --out outputs/exp22
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezeguard.datasets import load  # noqa: E402
from freezeguard.metrics import detection_event_metrics, pick_detection_threshold  # noqa: E402
from freezeguard.models import build_model  # noqa: E402
from freezeguard.train import score_windows  # noqa: E402
from freezeguard.windows import WindowSpec, recordings_from, stream_windows  # noqa: E402

BUDGETS = (40, 80, 160)
CHIP_HZ = 64e6
CYCLES_PER_MAC = (1.0, 4.0)  # CMSIS-NN int8 conv on Cortex-M4: roughly 1-4 cycles per multiply-add


def fold_bn(block: nn.Sequential):
    conv, bn = block[0], block[1]
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight * s[:, None, None]
    b = bn.bias - bn.running_mean * s
    return w.detach(), b.detach(), dict(stride=conv.stride, padding=conv.padding, dilation=conv.dilation)


def quant_weight(w):
    """Symmetric int8, one scale per output channel. Returns (int8 tensor, scales)."""
    flat = w.reshape(w.shape[0], -1)
    scale = flat.abs().amax(dim=1).clamp_min(1e-12) / 127
    q = torch.clamp(torch.round(flat / scale[:, None]), -127, 127)
    return q.reshape(w.shape).to(torch.int8), scale


class Int8CNN(nn.Module):
    """CNN v1 with int8 weights and int8 activations (simulated exactly, computed in float)."""

    def __init__(self, model):
        super().__init__()
        self.layers = {}
        for name, block in [("front", model.front), ("b1", model.body[0]), ("b2", model.body[1]),
                            ("b3", model.body[2]), ("ctx", model.context)]:
            w, b, kw = fold_bn(block)
            q, s = quant_weight(w)
            self.layers[name] = dict(q=q, s=s, w=q.float() * s[:, None, None], b=b, kw=kw)
        lin = model.head[1]
        q, s = quant_weight(lin.weight.detach())
        self.layers["head"] = dict(q=q, s=s, w=q.float() * s[:, None], b=lin.bias.detach())
        self.ranges = None  # activation name -> (lo, hi); None while calibrating
        self.seen = {}

    def _act(self, name, x):
        if self.ranges is None:  # calibration pass: record min/max
            lo, hi = float(x.min()), float(x.max())
            plo, phi = self.seen.get(name, (lo, hi))
            self.seen[name] = (min(lo, plo), max(hi, phi))
            return x
        lo, hi = self.ranges[name]
        lo, hi = min(lo, 0.0), max(hi, 0.0)
        scale = max(hi - lo, 1e-12) / 255
        zero = np.round(-128 - lo / scale)
        q = torch.clamp(torch.round(x / scale) + zero, -128, 127)
        return (q - zero) * scale

    def _conv(self, name, x):
        L = self.layers[name]
        return F.relu(F.conv1d(x, L["w"], L["b"], **L["kw"]))

    def forward(self, x):
        x = x - x.mean(dim=2, keepdim=True)
        mag = torch.sqrt((x * x).sum(dim=1, keepdim=True) + 1e-8)
        h = self._act("in", torch.cat([x, mag], dim=1))
        h = self._act("front", self._conv("front", h))
        h = F.max_pool1d(h, 2)  # max of int8 values stays int8 on the same scale
        h = self._act("b1", self._conv("b1", h))
        h = self._act("b2", self._conv("b2", h))
        h = self._act("b3", self._conv("b3", h))
        c = self._act("ctx", self._conv("ctx", h))
        h = self._act("add", h + c)
        p = self._act("pool", torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1))
        L = self.layers["head"]
        return F.linear(p, L["w"], L["b"]).squeeze(1)

    def calibrate(self, X):
        self.ranges, self.seen = None, {}
        with torch.no_grad():
            for i in range(0, len(X), 1024):
                self(torch.from_numpy(X[i: i + 1024]))
        self.ranges = dict(self.seen)
        return self

    def footprint(self, win: int):
        """Flash bytes (int8 weights + int32 biases + scales) and multiply-adds per window."""
        flash, macs, t = 0, 0, win
        acts = {"raw input (float)": 3 * win * 4, "in": 4 * win}
        for name in ("front", "b1", "b2", "b3", "ctx"):
            L = self.layers[name]
            c_out, c_in, k = L["q"].shape
            flash += L["q"].numel() + 4 * c_out + 4 * c_out  # weights + int32 bias + per-channel scale
            stride = L["kw"]["stride"][0]
            if name == "b1":
                t //= 2  # max pool before body
            t //= stride
            macs += c_out * c_in * k * t
            acts[name] = c_out * t
        L = self.layers["head"]
        flash += L["q"].numel() + 4 + 4
        macs += L["q"].numel()
        # peak RAM with two ping-pong buffers: largest pair of consecutive activations
        sizes = list(acts.values())
        ram = max(a + b for a, b in zip(sizes, sizes[1:])) + acts["raw input (float)"]
        return dict(flash_bytes=flash, macs=macs, peak_ram_bytes=ram)


def calibration_windows(recs, spec, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = []
    for r in recs:
        ends, valid = stream_windows(r, spec)
        X += [r.x[:, e - spec.win: e] for e in ends[valid]]
    X = np.stack(X).astype(np.float32)
    return X[rng.permutation(len(X))[:n]]


def window_auroc(streams):
    y = np.concatenate([np.asarray(s["fog_now"])[s["valid"]] for s in streams])
    p = np.concatenate([np.asarray(s["scores"])[s["valid"]] for s in streams])
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/exp22"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    samples, recs = load("contest", args.data)
    recs = recs[recs["dataset"] != "contest_notype"]
    samples = samples[samples["recording_id"].isin(set(recs["recording_id"]))]
    contest = recordings_from(samples, recs)
    del samples
    external = {"FoG-STAR": recordings_from(*load("fogstar", args.data)),
                "Daphnet": recordings_from(*load("daphnet", args.data))}

    rows, agree, foot = [], [], []
    for run in args.runs:
        res = json.loads((run / "results.json").read_text())
        spec = WindowSpec(win_s=res["config"]["win_s"])
        base = build_model("my_cnn")
        base.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
        base.eval()
        split = {k: set(v) for k, v in res["split"].items()}
        q = Int8CNN(copy.deepcopy(base)).calibrate(
            calibration_windows([r for r in contest if r.subject_id in split["train"]], spec))
        foot.append({"run": run.name, **q.footprint(spec.win),
                     "float_params": sum(p.numel() for p in base.parameters())})
        sets = {"val": [r for r in contest if r.subject_id in split["val"]],
                "Contest (unseen people)": [r for r in contest if r.subject_id in split["test"]], **external}
        streams = {"float": {k: score_windows(base, v, spec, "cpu") for k, v in sets.items()},
                   "int8": {k: score_windows(q, v, spec, "cpu") for k, v in sets.items()}}
        for name in sets:
            a = np.concatenate([s["scores"][s["valid"]] for s in streams["float"][name]])
            b = np.concatenate([s["scores"][s["valid"]] for s in streams["int8"][name]])
            agree.append({"run": run.name, "set": name, "max_abs_prob_diff": float(np.abs(a - b).max()),
                          "mean_abs_prob_diff": float(np.abs(a - b).mean()),
                          "corr": float(np.corrcoef(a, b)[0, 1])})
        for ver, st in streams.items():
            aucs = {k: window_auroc(v) for k, v in st.items()}
            for bud in BUDGETS:
                thr = pick_detection_threshold(st["val"], bud)["threshold"]
                for name, s in st.items():
                    if name == "val":
                        continue
                    m = detection_event_metrics(s, thr)
                    rows.append({"run": run.name, "version": ver, "budget_per_h": bud, "set": name,
                                 "window_auroc": aucs[name], "within_2s": m["within_2s"],
                                 "precision": m["precision"], "fa_per_h": m["false_alarms_per_hour"],
                                 "median_delay_s": m["median_delay_s"]})
        print("done", run.name, flush=True)
        pd.DataFrame(rows).to_csv(args.out / "exp22.csv", index=False)
        pd.DataFrame(agree).to_csv(args.out / "agreement.csv", index=False)
        pd.DataFrame(foot).to_csv(args.out / "footprint.csv", index=False)

    df = pd.DataFrame(rows)
    print(df[df.budget_per_h == 80].groupby(["set", "version"])[
        ["window_auroc", "within_2s", "precision", "fa_per_h", "median_delay_s"]].mean().round(3).to_string())
    print(pd.DataFrame(agree).groupby("set").mean(numeric_only=True).round(4).to_string())
    f = pd.DataFrame(foot).iloc[0]
    lo, hi = (f.macs * c / CHIP_HZ * 1000 for c in CYCLES_PER_MAC)
    print(f"flash {f.flash_bytes / 1024:.1f} KB, peak RAM {f.peak_ram_bytes / 1024:.1f} KB, "
          f"{f.macs:,} multiply-adds/window -> about {lo:.0f}-{hi:.0f} ms at 64 MHz")


if __name__ == "__main__":
    main()
