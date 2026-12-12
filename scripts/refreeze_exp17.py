"""Experiment 17: can a re-freeze warning beat random?

Freezes come in bursts: in the contest data half of all freezes start within 5 s of the
previous one ending. So the belt's own freeze DETECTOR (which works) may be able to warn
that another freeze is coming. Prediction target, metrics and false-alarm budgets are the
same as before: a buzz 2-5 s before a freeze starts, threshold set on validation people.

No new network is trained. Four scorers are compared on the same 0.5 s grid:
  cnn        CNN v1 prediction model (experiment 16 baseline), looking at the last 4 s
  history    logistic regression on the detector's recent output (last 5/10/30 s)
  combined   the same plus the CNN v1 prediction score
  oracle     time since the last LABELLED freeze ended. Uses the answers, so it can't run on
             a belt; it shows the best a perfect detector could do with this idea.
The logistic models are fitted on contest-validation people only, then frozen.

Alarms are allowed whenever the person is not freezing right now (no freeze in the last
0.5 s), for every scorer, so a warning right after a freeze ends is possible.

    python scripts/refreeze_exp17.py --data data/processed \
        --predict-runs outputs/kaggle/e16/outputs/e16_v1_predict_s{0..4} \
        --detect-runs outputs/kaggle/e15/outputs/e15_exp11_2s_my_cnn_s{0..4} \
        --out outputs/exp17
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezeguard.datasets import load  # noqa: E402
from freezeguard import TARGET_HZ  # noqa: E402
from freezeguard.metrics import event_metrics, pick_threshold, quiet_hours  # noqa: E402
from freezeguard.models import build_model  # noqa: E402
from freezeguard.windows import Recording, WindowSpec, fog_onsets, recordings_from, stream_windows  # noqa: E402

BUDGETS = (20, 40, 80, 160)
LEAD_MIN, LEAD_MAX = 2.0, 5.0
HISTORY_S = (5, 10, 30)
BURST_GAP_S = 10.0  # a "first freeze" has no freezing in the 10 s before it


def merge_short_gaps(rec: Recording, gap_s: float) -> Recording:
    """Treat two freezes split by less than gap_s of non-freezing as one freeze."""
    if gap_s <= 0:
        return rec
    f = np.r_[0, rec.fog.astype(np.int8), 0]
    d = np.diff(f)
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    fog = rec.fog.copy()
    for e, s in zip(en[:-1], st[1:]):
        if (s - e) < gap_s * TARGET_HZ and rec.valid[e:s].all():
            fog[e:s] = True
    return Recording(rec.recording_id, rec.subject_id, rec.dataset, rec.x, fog, rec.valid)


@torch.no_grad()
def run_model(model, rec: Recording, spec: WindowSpec) -> tuple[np.ndarray, np.ndarray]:
    ends, valid = stream_windows(rec, spec)
    X = np.stack([rec.x[:, e - spec.win: e] for e in ends]) if len(ends) else np.zeros((0, 3, spec.win), np.float32)
    out = [torch.sigmoid(model(torch.from_numpy(X[i: i + 4096]))).numpy() for i in range(0, len(X), 4096)]
    return ends, (np.concatenate(out) if out else np.zeros(0)), valid


def rolling_max(x: np.ndarray, k: int) -> np.ndarray:
    return pd.Series(x).rolling(k, min_periods=1).max().to_numpy()


def scores_for(rec: Recording, pred_model, det_model) -> dict:
    """Model outputs on the prediction model's 0.5 s grid (labels added later)."""
    pspec, dspec = WindowSpec(win_s=4.0), WindowSpec(win_s=2.0)
    pe, p, pvalid = run_model(pred_model, rec, pspec)
    de, d, _ = run_model(det_model, rec, dspec)
    hop = pspec.hop
    feats = {"det_now": d}
    for h in HISTORY_S:
        feats[f"det_max_{h}s"] = rolling_max(d, int(h / pspec.hop_s))
    # seconds since the detector was last above 0.5 (capped at 60 s)
    above = np.where(d > 0.5, np.arange(len(d)), -10**9)
    feats["det_since_s"] = np.minimum((np.arange(len(d)) - np.maximum.accumulate(above)) * pspec.hop_s, 60.0)
    idx = (pe - de[0]) // hop  # detector grid starts earlier; both step by one hop
    return {"ends": pe, "pred": p, "pvalid": pvalid, **{k: v[idx] for k, v in feats.items()}}


def add_labels(rec: Recording, sc: dict) -> dict:
    ends = sc["ends"]
    n = len(rec.fog)
    f = np.r_[0, rec.fog.astype(np.int8), 0]
    ends_idx = np.flatnonzero(np.diff(f) == -1)
    marks = np.full(n, -10**9)
    marks[ends_idx[ends_idx < n]] = ends_idx[ends_idx < n]
    since_end = np.minimum((np.arange(n) - np.maximum.accumulate(marks)) / TARGET_HZ, 60.0)
    cf = np.concatenate([[0], np.cumsum(rec.fog)])
    freezing_now = (cf[ends] - cf[ends - TARGET_HZ // 2]) > 0
    onsets = fog_onsets(rec) / TARGET_HZ
    t = ends / TARGET_HZ
    j = np.searchsorted(onsets, t + LEAD_MIN)
    padded = np.r_[onsets, np.inf]
    y = padded[j] <= t + LEAD_MAX
    return {
        "recording_id": rec.recording_id, "times_s": t,
        "usable": sc["pvalid"] & ~freezing_now, "valid": sc["pvalid"], "y": y,
        "oracle": 1.0 / (1.0 + since_end[ends - 1]),
        "onsets_s": onsets, "all_onsets_s": onsets,
        "first_onsets_s": fog_onsets(rec, BURST_GAP_S) / TARGET_HZ,
        "quiet_h": quiet_hours(rec.fog, rec.valid),
        **{k: v for k, v in sc.items() if k not in ("ends", "pvalid")},
    }


FEATS_HISTORY = ["det_now", *[f"det_max_{h}s" for h in HISTORY_S], "det_since_s"]
FEATS_COMBINED = FEATS_HISTORY + ["pred"]


def fit(streams: list[dict], cols: list[str]):
    X = np.concatenate([np.column_stack([s[c][s["usable"]] for c in cols]) for s in streams])
    y = np.concatenate([s["y"][s["usable"]] for s in streams])
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")).fit(X, y)


def apply(model, streams, cols):
    for s in streams:
        X = np.column_stack([s[c] for c in cols])
        yield model.predict_proba(X)[:, 1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--predict-runs", type=Path, nargs="+", required=True)
    ap.add_argument("--detect-runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/exp17"))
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
        pres = json.loads((prun / "results.json").read_text())
        dres = json.loads((drun / "results.json").read_text())
        assert pres["split"] == dres["split"], "prediction and detection runs must share the person split"
        pm, dm = build_model("my_cnn"), build_model("my_cnn")
        pm.load_state_dict(torch.load(prun / "model.pt", map_location="cpu"))
        dm.load_state_dict(torch.load(drun / "model.pt", map_location="cpu"))
        pm.eval(), dm.eval()
        sets = {k: [r for r in contest if r.subject_id in set(v)] for k, v in pres["split"].items() if k != "train"}
        sets.update(external)
        raw = {k: [(r, scores_for(r, pm, dm)) for r in v] for k, v in sets.items()}
        for merge in (0.0, 1.0):
            streams = {k: [add_labels(merge_short_gaps(r, merge), sc) for r, sc in v] for k, v in raw.items()}
            hist = fit(streams["val"], FEATS_HISTORY)
            comb = fit(streams["val"], FEATS_COMBINED)
            for v in streams.values():
                for s, a, b in zip(v, apply(hist, v, FEATS_HISTORY), apply(comb, v, FEATS_COMBINED)):
                    s["history"], s["combined"] = a, b
            for scorer in ("cnn", "history", "combined", "oracle"):
                key = "pred" if scorer == "cnn" else scorer
                for v in streams.values():
                    for s in v:
                        s["scores"] = s[key]
                for b in BUDGETS:
                    thr = pick_threshold(streams["val"], LEAD_MIN, LEAD_MAX, b)["threshold"]
                    for name, st in streams.items():
                        m = event_metrics(st, thr, LEAD_MIN, LEAD_MAX)
                        mf = event_metrics([{**s, "onsets_s": s["first_onsets_s"]} for s in st], thr, LEAD_MIN, LEAD_MAX)
                        rows.append({"run": prun.name, "merge_gap_s": merge, "scorer": scorer, "budget_per_h": b,
                                     "set": name, "sensitivity": m["sensitivity"], "first_freeze_sensitivity": mf["sensitivity"],
                                     "fa_per_h": m["false_alarms_per_hour"], "precision": m["precision"],
                                     "freezes": m["freezes"], "first_freezes": mf["freezes"],
                                     "random_sensitivity": 1 - np.exp(-m["false_alarms_per_hour"] * (LEAD_MAX - LEAD_MIN) / 3600)})
            if merge == 0.0:
                coef = dict(zip(FEATS_COMBINED, comb[-1].coef_[0].round(3)))
                print(prun.name, "combined-model weights (standardised):", coef, flush=True)
        print("done", prun.name, flush=True)
        pd.DataFrame(rows).to_csv(args.out / "exp17.csv", index=False)

    df = pd.DataFrame(rows)
    s = df[df.budget_per_h == 80].groupby(["merge_gap_s", "set", "scorer"])[
        ["sensitivity", "first_freeze_sensitivity", "random_sensitivity", "precision", "fa_per_h"]].mean()
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
