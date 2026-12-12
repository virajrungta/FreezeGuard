"""Experiment 20: teach the re-freeze warning the usual gap between freezes.

The experiment-17 warning buzzes soon after a freeze ends, whatever the gap to the next one,
so most warnings miss the 2-5 s target. Here the warning model also gets gap features,
all worked out live from the detector's own output (no labels, nothing from the future):
  since_end      seconds since the detector last saw a freeze end, as bins (0-1, 1-2, 2-3,
                 3-5, 5-8, 8-12, 12-20, 20+ s), so the model can learn WHEN after a freeze the
                 next one tends to start, not just "soon"
  recent_gap     this person's median gap between their last 3 detected freezes
  expected_in    recent_gap - since_end: roughly how long until the next freeze if this
                 person keeps their rhythm, as bins
  burst_60s      detected freezes in the last 60 s
Three warning models, all fitted on contest-validation people only:
  history      experiment 17 (detector's last 5/10/30 s) - the baseline
  gap          history + gap features, logistic regression
  gap_boost    the same features, small gradient-boosted trees (can learn curved patterns)
Detector: experiment 18. Scored as before (buzz 2-5 s before a freeze, ~40 and 80 false
alarms an hour); also reports the share of freezes with ANY warning in the 10 s before.

    python scripts/refreeze_gap_exp20.py --data data/processed \
        --predict-runs outputs/kaggle/e16/outputs/e16_v1_predict_s{0..4} \
        --detect-runs outputs/kaggle/e18/outputs/e18_detect_2s_domain_s{0..4} --out outputs/exp20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezeguard.datasets import load  # noqa: E402
from freezeguard.metrics import alarms_from_scores, event_metrics, pick_threshold  # noqa: E402
from freezeguard.models import build_model  # noqa: E402
from freezeguard.windows import recordings_from  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refreeze_exp17 import FEATS_HISTORY, LEAD_MAX, LEAD_MIN, add_labels, apply, fit, scores_for  # noqa: E402

BUDGETS = (40, 80)
HOP_S = 0.5
SINCE_BINS = (1, 2, 3, 5, 8, 12, 20)
EXPECT_BINS = (-5, -2, 0, 2, 5, 8, 12)


def bins(x: np.ndarray, edges, name: str) -> dict:
    k = np.digitize(x, edges)
    return {f"{name}_{i}": (k == i).astype(float) for i in range(len(edges) + 1)}


def gap_features(det: np.ndarray, on: float = 0.5, merge_s: float = 1.0) -> dict:
    """Causal gap features from the detector score at each 0.5 s step."""
    n = len(det)
    above = det > on
    # detected freeze episodes, merging dips shorter than merge_s
    d = np.diff(np.r_[0, above.astype(np.int8), 0])
    st, en = list(np.flatnonzero(d == 1)), list(np.flatnonzero(d == -1))  # en = first step after
    starts, ends = [], []
    for s_, e_ in zip(st, en):
        if ends and s_ - ends[-1] < merge_s / HOP_S:
            ends[-1] = e_
        else:
            starts.append(s_)
            ends.append(e_)
    above = np.zeros(n, bool)
    for s_, e_ in zip(starts, ends):
        above[s_:e_] = True
    since = np.full(n, 60.0)
    recent = np.full(n, 10.0)  # prior guess before any gap is seen
    burst = np.zeros(n)
    gaps: list[float] = []
    k = 0  # episodes finished so far
    for t in range(n):
        while k < len(ends) and ends[k] <= t:
            if k > 0:
                gaps.append((starts[k] - ends[k - 1]) * HOP_S)
            k += 1
        if k:
            since[t] = min((t - ends[k - 1]) * HOP_S, 60.0)
            if gaps:
                recent[t] = float(np.median(gaps[-3:]))
            lo = t - int(60 / HOP_S)
            burst[t] = sum(1 for e in ends[:k] if e > lo)
    if above.any():  # while a freeze is being detected, "since" is 0
        since[above] = 0.0
    expect = np.clip(recent - since, -30, 30)
    f = {"since_end": since, "recent_gap": np.minimum(recent, 60.0), "expected_in": expect, "burst_60s": burst}
    f.update(bins(since, SINCE_BINS, "since"))
    f.update(bins(expect, EXPECT_BINS, "expect"))
    return f


FEATS_GAP = (FEATS_HISTORY + ["recent_gap", "burst_60s"]
             + [f"since_{i}" for i in range(len(SINCE_BINS) + 1)]
             + [f"expect_{i}" for i in range(len(EXPECT_BINS) + 1)])
FEATS_BOOST = FEATS_HISTORY + ["since_end", "recent_gap", "expected_in", "burst_60s"]


def fit_boost(streams, cols):
    X = np.concatenate([np.column_stack([s[c][s["usable"]] for c in cols]) for s in streams])
    y = np.concatenate([s["y"][s["usable"]] for s in streams])
    return HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05,
                                          min_samples_leaf=200, class_weight="balanced", random_state=0).fit(X, y)


def any_warning_share(streams, thr):
    hit = n = 0
    for s in streams:
        al = alarms_from_scores(s["times_s"], s["scores"], s["usable"], thr, 5.0)
        for o in s["onsets_s"]:
            n += 1
            hit += bool(np.any((al < o) & (al >= o - 10.0)))
    return hit / n if n else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--predict-runs", type=Path, nargs="+", required=True)
    ap.add_argument("--detect-runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/exp20"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    samples, recs = load("contest", args.data)
    recs = recs[recs["dataset"] != "contest_notype"]
    samples = samples[samples["recording_id"].isin(set(recs["recording_id"]))]
    contest = recordings_from(samples, recs)
    del samples
    external = {n: recordings_from(*load(n, args.data)) for n in ("fogstar", "daphnet")}

    rows = []
    for prun, drun in zip(args.predict_runs, args.detect_runs):
        split = json.loads((prun / "results.json").read_text())["split"]
        pm, dm = build_model("my_cnn"), build_model("my_cnn")
        pm.load_state_dict(torch.load(prun / "model.pt", map_location="cpu"))
        dm.load_state_dict(torch.load(drun / "model.pt", map_location="cpu"))
        pm.eval(), dm.eval()
        sets = {k: [r for r in contest if r.subject_id in set(v)] for k, v in split.items() if k != "train"}
        sets.update(external)
        streams = {}
        for k, rs in sets.items():
            streams[k] = []
            for r in rs:
                s = add_labels(r, scores_for(r, pm, dm))
                s.update(gap_features(s["det_now"]))
                streams[k].append(s)
        models = {"history": (fit(streams["val"], FEATS_HISTORY), FEATS_HISTORY),
                  "gap": (fit(streams["val"], FEATS_GAP), FEATS_GAP),
                  "gap_boost": (fit_boost(streams["val"], FEATS_BOOST), FEATS_BOOST)}
        for name, (m, cols) in models.items():
            for v in streams.values():
                for s, p in zip(v, apply(m, v, cols)):
                    s[name] = p
        for scorer in models:
            for v in streams.values():
                for s in v:
                    s["scores"] = s[scorer]
            for b in BUDGETS:
                thr = pick_threshold(streams["val"], LEAD_MIN, LEAD_MAX, b)["threshold"]
                for set_name, st in streams.items():
                    m = event_metrics(st, thr, LEAD_MIN, LEAD_MAX)
                    rows.append({"run": prun.name, "scorer": scorer, "budget_per_h": b, "set": set_name,
                                 "sensitivity": m["sensitivity"], "precision": m["precision"],
                                 "fa_per_h": m["false_alarms_per_hour"], "median_lead_s": m["median_lead_s"],
                                 "any_in_10s": any_warning_share(st, thr), "freezes": m["freezes"],
                                 "random_sensitivity": 1 - np.exp(-m["false_alarms_per_hour"] * (LEAD_MAX - LEAD_MIN) / 3600)})
        coef = dict(zip(FEATS_GAP, models["gap"][0][-1].coef_[0].round(2)))
        print(prun.name, "gap-model weights:", {k: v for k, v in coef.items() if abs(v) >= 0.1}, flush=True)
        pd.DataFrame(rows).to_csv(args.out / "exp20.csv", index=False)
        print("done", prun.name, flush=True)

    df = pd.DataFrame(rows)
    print(df[df.budget_per_h == 80].groupby(["set", "scorer"])[
        ["sensitivity", "random_sensitivity", "precision", "fa_per_h", "any_in_10s"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
