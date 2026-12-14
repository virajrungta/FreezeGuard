"""Experiment 21: what does the freeze detector look at?

Explains the experiment-18 detector (CNN v1, 2 s windows, 5 seeds) on people it never
trained on (contest test, FoG-STAR, Daphnet). Window label = "freezing now" (the last
second of the window is mostly freezing), as in detection.

1. Frequency bands. Each band is removed from the signal (all three axes) and the drop in
   window AUROC is measured. Bands follow the freeze index (Moore et al., 2008):
   locomotion 0.5-3 Hz, freeze/trembling 3-8 Hz, and 8-16 and 16-32 Hz for comparison.
2. Axes. Each axis is replaced by a flat line (its mean), as if the belt lacked it.
3. Grad-CAM (Selvaraju et al., 2017) over time. The last conv layer keeps 8 time steps of
   0.25 s, so Grad-CAM says which part of the 2 s window drove the score. For every freeze,
   the windows ending 0.5-2 s after it starts are explained and lined up on the freeze
   start: where, relative to the start, does the evidence sit?
4. Overlap with the freeze index: Spearman correlation between detector and freeze index
   scores, to see whether the network just re-learned the published formula.

    python scripts/explain_exp21.py --data data/processed \
        --runs outputs/kaggle/e18/outputs/e18_detect_2s_domain_s{0..4} --out outputs/exp21
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezeguard import TARGET_HZ  # noqa: E402
from freezeguard.datasets import load  # noqa: E402
from freezeguard.models import build_model, freeze_index  # noqa: E402
from freezeguard.windows import WindowSpec, fog_onsets, recordings_from, stream_windows  # noqa: E402

SPEC = WindowSpec(win_s=2.0)
BANDS = {"0.5-3 Hz (walking rhythm)": (0.5, 3), "3-8 Hz (freeze band)": (3, 8),
         "8-16 Hz": (8, 16), "16-32 Hz": (16, 33)}
AXES = {"vertical": 0, "side-to-side": 1, "forward-back": 2}
CAM_STEP_S = 0.25
REL_GRID = np.round(np.arange(-2.0, 2.0, CAM_STEP_S), 2)  # left edge of each 0.25 s bin vs onset


def windows_for(recs, rng, neg_per_pos=3):
    """Freezing windows (all) + a random sample of non-freezing ones, valid only."""
    X, y = [], []
    for r in recs:
        ends, valid = stream_windows(r, SPEC)
        cf = np.concatenate([[0], np.cumsum(r.fog)])
        fog_now = (cf[ends] - cf[ends - TARGET_HZ]) >= TARGET_HZ / 2
        pos = ends[valid & fog_now]
        neg = ends[valid & ~fog_now]
        k = min(len(neg), max(neg_per_pos * len(pos), 20))
        neg = rng.choice(neg, size=k, replace=False) if k else neg[:0]
        for e in np.concatenate([pos, neg]):
            X.append(r.x[:, e - SPEC.win: e])
        y += [1] * len(pos) + [0] * len(neg)
    return np.stack(X).astype(np.float32), np.asarray(y)


@torch.no_grad()
def score(model, X):
    return np.concatenate([model(torch.from_numpy(X[i: i + 4096])).numpy() for i in range(0, len(X), 4096)])


def remove_band(X, lo, hi):
    m = X.mean(axis=2, keepdims=True)
    F = np.fft.rfft(X - m, axis=2)
    f = np.fft.rfftfreq(X.shape[2], 1 / TARGET_HZ)
    F[:, :, (f >= lo) & (f < hi)] = 0
    return (np.fft.irfft(F, n=X.shape[2], axis=2) + m).astype(np.float32)


def flatten_axis(X, a):
    Y = X.copy()
    Y[:, a, :] = X[:, a, :].mean(axis=1, keepdims=True)
    return Y


def gradcam(model, X):
    """Grad-CAM over the last conv layer's time axis -> [n, steps], each row sums to 1."""
    out = []
    for i in range(0, len(X), 1024):
        x = torch.from_numpy(X[i: i + 1024])
        h = model.features(x)
        h.retain_grad()
        logit = model.head(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)).squeeze(1)
        logit.sum().backward()
        w = h.grad.mean(dim=2, keepdim=True)
        cam = torch.relu((w * h).sum(dim=1)).detach().numpy()
        cam = cam / np.maximum(cam.sum(axis=1, keepdims=True), 1e-9)
        out.append(cam)
        model.zero_grad()
    return np.concatenate(out)


def onset_aligned_cam(model, recs, thr_logit=0.0):
    """Average Grad-CAM evidence by time relative to freeze start (windows ending 0.5-2 s
    after each start that the detector scores as freezing)."""
    X, rel_start = [], []
    for r in recs:
        for o in fog_onsets(r):
            for k in (0.5, 1.0, 1.5, 2.0):
                e = int(o + k * TARGET_HZ)
                e = int(np.ceil(e / SPEC.hop) * SPEC.hop)  # next window end on the 0.5 s grid
                if e - SPEC.win < 0 or e > r.x.shape[1] or not r.valid[e - SPEC.win: e].all():
                    continue
                X.append(r.x[:, e - SPEC.win: e])
                rel_start.append((e - SPEC.win - o) / TARGET_HZ)  # window start vs onset (s)
    if not X:
        return np.full(len(REL_GRID), np.nan), 0
    X = np.stack(X).astype(np.float32)
    keep = score(model, X) > thr_logit
    if not keep.any():
        return np.full(len(REL_GRID), np.nan), 0
    cam = gradcam(model, X[keep])
    rel = np.asarray(rel_start)[keep]
    acc, cnt = np.zeros(len(REL_GRID)), np.zeros(len(REL_GRID))
    for c, s0 in zip(cam, rel):
        for j, v in enumerate(c):
            t = s0 + j * CAM_STEP_S
            b = int(np.round((t - REL_GRID[0]) / CAM_STEP_S))
            if 0 <= b < len(REL_GRID):
                acc[b] += v
                cnt[b] += 1
    # evidence per window that covers the bin, so bins seen by fewer windows aren't penalised
    return acc / np.maximum(cnt, 1), int(keep.sum())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/exp21"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    samples, recs = load("contest", args.data)
    recs = recs[recs["dataset"] != "contest_notype"]
    samples = samples[samples["recording_id"].isin(set(recs["recording_id"]))]
    contest = recordings_from(samples, recs)
    del samples
    external = {"FoG-STAR": recordings_from(*load("fogstar", args.data)),
                "Daphnet": recordings_from(*load("daphnet", args.data))}

    occl, cams, corr = [], [], []
    for seed, run in enumerate(args.runs):
        split = json.loads((run / "results.json").read_text())["split"]
        model = build_model("my_cnn")
        model.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
        model.eval()
        sets = {"Contest (unseen people)": [r for r in contest if r.subject_id in set(split["test"])], **external}
        for name, rs in sets.items():
            X, y = windows_for(rs, np.random.default_rng(seed))
            base = roc_auc_score(y, score(model, X))
            occl.append({"run": run.name, "set": name, "removed": "nothing", "auroc": base, "drop": 0.0})
            for b, (lo, hi) in BANDS.items():
                a = roc_auc_score(y, score(model, remove_band(X, lo, hi)))
                occl.append({"run": run.name, "set": name, "removed": b, "auroc": a, "drop": base - a})
            for ax, i in AXES.items():
                a = roc_auc_score(y, score(model, flatten_axis(X, i)))
                occl.append({"run": run.name, "set": name, "removed": f"{ax} axis", "auroc": a, "drop": base - a})
            fi = freeze_index(X)
            corr.append({"run": run.name, "set": name, "spearman_vs_freeze_index": spearmanr(score(model, X), fi)[0],
                         "auroc_detector": base, "auroc_freeze_index": roc_auc_score(y, fi)})
            prof, n = onset_aligned_cam(model, rs)
            for t, v in zip(REL_GRID, prof):
                cams.append({"run": run.name, "set": name, "seconds_vs_start": float(t + CAM_STEP_S / 2),
                             "evidence": float(v), "windows": n})
            print(run.name, name, "AUROC %.3f" % base, flush=True)
        pd.DataFrame(occl).to_csv(args.out / "occlusion.csv", index=False)
        pd.DataFrame(cams).to_csv(args.out / "gradcam_onset.csv", index=False)
        pd.DataFrame(corr).to_csv(args.out / "freeze_index_overlap.csv", index=False)

    o = pd.DataFrame(occl)
    print(o.groupby(["removed", "set"]).drop.mean().unstack().round(3).to_string())
    print(pd.DataFrame(corr).groupby("set")[["spearman_vs_freeze_index", "auroc_detector", "auroc_freeze_index"]].mean().round(3))
    c = pd.DataFrame(cams)
    print(c.groupby(["seconds_vs_start", "set"]).evidence.mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
