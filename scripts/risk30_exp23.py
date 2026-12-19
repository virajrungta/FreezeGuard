"""Experiment 23: can 2 minutes of history predict a freeze in the next 30 seconds?

Exact 2-5 s prediction failed (experiments 1-16). Here the question is easier: at each moment
the person is not freezing, will a freeze start 2-30 s from now? The models may use the last
2 minutes, to pick up slow signs (getting tired, gait getting worse) as well as bursts.

Only long recordings can give 2 minutes of history: contest DeFOG (home/lab sessions, median
24 min) and Daphnet (median 29 min). tDCS and FoG-STAR trials last about a minute, so they're left out.

Every 0.5 s, from the 4 s window just before (all causal, nothing from the future):
  act     movement size (RMS of |a| after removing gravity)
  sway    log power of the side-to-side signal at 0.5-3 Hz (the walking rhythm, exp 21)
  loco    log power of the vertical signal at 0.5-3 Hz
  fi      log freeze index (3-8 Hz over 0.5-3 Hz, Moore et al., 2008)
  cad     step rhythm: peak frequency of the vertical signal in 0.5-3 Hz
  reg     step regularity: share of 0.5-3 Hz power in that peak
Each summarised over the last 10, 30 and 120 s (mean), its 30 s spread, and its trend
(last 30 s minus the 90 s before).

Four risk models (small boosted trees, as experiment 20), fitted on contest-validation
DeFOG people only, because the detector has seen the training people:
  activity  movement size over the last 10/30/120 s only - the "is the person walking?" baseline
  history   detector history + gap features (experiment 20)     - what we already have
  gait      2-minute gait summaries only (no detector)
  combined  both
Scored on DeFOG test people and Daphnet with window AUROC, lift (positive rate in the riskiest
10% of moments / overall rate), and "flagged": with the riskiest 20% of moments flagged (cut
set on validation people), the share of freezes flagged 5 s before they start (chance = the
share of time flagged). Also on "calm" freezes only: no freeze in the 60 s before, so they
can't be predicted from a burst. Freezes only happen while walking, so AUROC is also given
for moments when the person is moving (mean |a| over 10 s >= 0.05 g): a model that only knows
"walking vs sitting" gets no credit there.

    python scripts/risk30_exp23.py --data data/processed \
        --runs outputs/kaggle/e18/outputs/e18_detect_2s_domain_s{0..4} --out outputs/exp23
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
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezeguard import TARGET_HZ  # noqa: E402
from freezeguard.datasets import load  # noqa: E402
from freezeguard.models import build_model  # noqa: E402
from freezeguard.windows import WindowSpec, fog_onsets, recordings_from, stream_windows  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refreeze_exp17 import HISTORY_S, rolling_max  # noqa: E402
from refreeze_gap_exp20 import FEATS_BOOST, gap_features  # noqa: E402

HOP_S = 0.5
LEAD_MIN, LEAD_MAX = 2.0, 30.0
CONTEXT_S = 120.0
CALM_S = 60.0
BASE = ["act", "sway", "loco", "fi", "cad", "reg"]
FEATS_GAIT = ([f"{b}_m{w}" for b in BASE for w in (10, 30, 120)]
              + [f"{b}_sd30" for b in BASE] + [f"{b}_trend" for b in BASE])
FLAG_SHARE = 0.2
MOVING_G = 0.05  # mean movement over the last 10 s; below this the person is sitting or standing still
FEATS_ACT = ["act_m10", "act_m30", "act_m120"]


@torch.no_grad()
def detector_scores(model, X):
    return np.concatenate([torch.sigmoid(model(torch.from_numpy(X[i: i + 4096]))).numpy()
                           for i in range(0, len(X), 4096)]) if len(X) else np.zeros(0)


def window_feats(X4):
    """Hand-made gait features for 4 s windows [n, 3, 256]."""
    Z = X4 - X4.mean(axis=2, keepdims=True)
    mag = np.sqrt((Z ** 2).sum(axis=1))
    f = np.fft.rfftfreq(Z.shape[2], 1 / TARGET_HZ)
    P = np.abs(np.fft.rfft(Z * np.hanning(Z.shape[2]), axis=2)) ** 2
    lo, hi = (f >= 0.5) & (f < 3), (f >= 3) & (f < 8)
    pv_lo = P[:, 0, lo].sum(1) + 1e-9
    peak = P[:, 0, lo].argmax(1)
    return {"act": np.sqrt((mag ** 2).mean(1)),
            "sway": np.log(P[:, 1, lo].sum(1) + 1e-9),
            "loco": np.log(pv_lo),
            "fi": np.log((P[:, 0, hi].sum(1) + 1e-9) / pv_lo),
            "cad": f[lo][peak],
            "reg": P[:, 0, lo].max(1) / pv_lo}


def context(x, valid):
    """Causal summaries over the last 10/30/120 s (invalid steps ignored)."""
    s = pd.Series(np.where(valid, x, np.nan))
    k = lambda sec: int(sec / HOP_S)  # noqa: E731
    out = {f"m{w}": s.rolling(k(w), min_periods=max(1, k(w) // 4)).mean().to_numpy() for w in (10, 30, 120)}
    out["sd30"] = s.rolling(k(30), min_periods=k(30) // 4).std().to_numpy()
    before = s.shift(k(30)).rolling(k(90), min_periods=k(90) // 4).mean().to_numpy()
    out["trend"] = out["m30"] - before
    return out


def stream(rec, det_model):
    spec2, spec4 = WindowSpec(win_s=2.0), WindowSpec(win_s=4.0)
    ends, valid = stream_windows(rec, spec4)  # 4 s windows, 0.5 s hop
    if len(ends) == 0:
        return None
    X4 = np.stack([rec.x[:, e - spec4.win: e] for e in ends]).astype(np.float32)
    det = detector_scores(det_model, np.ascontiguousarray(X4[:, :, -spec2.win:]))
    s = {"det_now": det}
    for h in HISTORY_S:
        s[f"det_max_{h}s"] = rolling_max(det, int(h / HOP_S))
    above = np.where(det > 0.5, np.arange(len(det)), -10**9)
    s["det_since_s"] = np.minimum((np.arange(len(det)) - np.maximum.accumulate(above)) * HOP_S, 60.0)
    s.update(gap_features(det))
    for b, v in window_feats(X4).items():
        for k, c in context(v, valid).items():
            s[f"{b}_{k}"] = c
    # labels (only used for scoring and fitting)
    t = ends / TARGET_HZ
    onsets = fog_onsets(rec) / TARGET_HZ
    padded = np.r_[onsets, np.inf]
    j = np.searchsorted(onsets, t + LEAD_MIN)
    y = padded[j] <= t + LEAD_MAX
    cf = np.concatenate([[0], np.cumsum(rec.fog)])
    freezing_now = (cf[ends] - cf[ends - TARGET_HZ // 2]) > 0
    f = np.r_[0, rec.fog.astype(np.int8), 0]
    fe = np.flatnonzero(np.diff(f) == -1)
    marks = np.full(len(rec.fog) + 1, -10**9)
    marks[fe] = fe
    last_end = np.maximum.accumulate(marks)
    since_end_s = (np.arange(len(marks)) - last_end) / TARGET_HZ
    # no freeze in the 60 s before the upcoming onset -> "calm" onset
    calm_on = np.array([since_end_s[int(o * TARGET_HZ)] >= CALM_S for o in onsets], bool)
    next_on_calm = np.r_[calm_on, False][j]
    usable = (valid & ~freezing_now & (t >= CONTEXT_S) & (t + LEAD_MAX <= rec.x.shape[1] / TARGET_HZ))
    s.update({"recording_id": rec.recording_id, "t": t, "y": y, "usable": usable,
              "calm_target": ~y | next_on_calm, "onsets_s": onsets, "calm_on": calm_on})
    return s


def matrix(streams, cols):
    X = np.concatenate([np.column_stack([s[c][s["usable"]] for c in cols]) for s in streams])
    y = np.concatenate([s["y"][s["usable"]] for s in streams])
    return X, y


def fit(streams, cols):
    X, y = matrix(streams, cols)
    return HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=200,
                                          class_weight="balanced", random_state=0).fit(X, y)


def score_set(streams, key, cut):
    m = np.concatenate([s["usable"] for s in streams])
    y = np.concatenate([s["y"] for s in streams])[m]
    p = np.concatenate([s[key] for s in streams])[m]
    calm = np.concatenate([s["calm_target"] for s in streams])[m]
    mov = np.nan_to_num(np.concatenate([s["act_m10"] for s in streams])[m]) >= MOVING_G
    top = p >= np.quantile(p, 0.9)
    res = {"auroc": roc_auc_score(y, p), "base_rate": y.mean(), "lift_top10": y[top].mean() / y.mean(),
           "auroc_calm": roc_auc_score(y[calm], p[calm]), "flag_time": (p >= cut).mean(),
           "auroc_moving": roc_auc_score(y[mov], p[mov]), "auroc_calm_moving": roc_auc_score(y[calm & mov], p[calm & mov]),
           "moving_time": mov.mean(), "pos_while_moving": y[mov].sum() / max(y.sum(), 1)}
    hit = {True: [], False: []}
    for s in streams:
        for o, c in zip(s["onsets_s"], s["calm_on"]):
            i = np.searchsorted(s["t"], o - 5.0) - 1
            if 0 <= i and s["usable"][i]:
                hit[bool(c)].append(s[key][i] >= cut)
    res["flagged"] = np.mean(hit[True] + hit[False]) if hit[True] + hit[False] else np.nan
    res["flagged_calm"] = np.mean(hit[True]) if hit[True] else np.nan
    res["freezes"], res["calm_freezes"] = len(hit[True]) + len(hit[False]), len(hit[True])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/exp23"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    samples, recs = load("contest", args.data)
    recs = recs[recs["dataset"] == "contest_defog"]
    samples = samples[samples["recording_id"].isin(set(recs["recording_id"]))]
    defog = recordings_from(samples, recs)
    del samples
    daphnet = recordings_from(*load("daphnet", args.data))

    rows, imp = [], []
    for run in args.runs:
        split = json.loads((run / "results.json").read_text())["split"]
        det = build_model("my_cnn")
        det.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
        det.eval()
        sets = {"val": [r for r in defog if r.subject_id in set(split["val"])],
                "DeFOG (unseen people)": [r for r in defog if r.subject_id in set(split["test"])],
                "Daphnet": daphnet}
        streams = {k: [s for s in (stream(r, det) for r in v) if s is not None] for k, v in sets.items()}
        models = {"activity": FEATS_ACT, "history": FEATS_BOOST, "gait": FEATS_GAIT, "combined": FEATS_BOOST + FEATS_GAIT}
        for name, cols in models.items():
            m = fit(streams["val"], cols)
            for v in streams.values():
                for s in v:
                    s[name] = m.predict_proba(np.column_stack([s[c] for c in cols]))[:, 1]
            vm = np.concatenate([s["usable"] for s in streams["val"]])
            cut = np.quantile(np.concatenate([s[name] for s in streams["val"]])[vm], 1 - FLAG_SHARE)
            for set_name, st in streams.items():
                if set_name == "val":
                    continue
                rows.append({"run": run.name, "model": name, "set": set_name, **score_set(st, name, cut)})
        print("done", run.name, {k: len(v) for k, v in streams.items()},
              "val positives", int(matrix(streams["val"], ["act_m10"])[1].sum()), flush=True)
        pd.DataFrame(rows).to_csv(args.out / "exp23.csv", index=False)

    df = pd.DataFrame(rows)
    print(df.groupby(["set", "model"])[["auroc", "auroc_moving", "auroc_calm_moving", "auroc_calm", "lift_top10", "flag_time", "flagged", "flagged_calm",
                                        "base_rate", "freezes", "calm_freezes"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
