"""Experiment 30: should the belt combine "you are freezing" with "another freeze is coming"?

The detector buzzes once a freeze is under way, often about 2 s late. The re-freeze warning (experiment 17)
buzzes 2-5 s before some freezes in a burst. One belt would share one quiet period and one false-alarm
budget between them, so a warning only pays if it's worth the detector alarms it costs.

A freeze is HELPED if there is a buzz from 5 s before it starts to 2 s after. A buzz is FALSE if the person
isn't freezing and no freeze starts within 5 s. Compared at the same total false-alarm budget:
  detector only, warning only, and both with 25 / 50 / 75% of the budget reserved for the warning
plus what random buzzing at the same rate would help. The mix is chosen on contest-validation people.

Two leaks in the earlier set-up are closed: the warning may buzz at any moment (experiment 17 used the
freeze labels to keep it quiet during freezes), and its alarm level is set on people it wasn't fitted on
(5 groups of validation people, each scored by a model fitted on the other 4).

    python scripts/combined_alarm_exp30.py --data data/processed --predict-runs outputs/predict_v1_s{0..2} \\
        --detect-runs outputs/detect_v1_s{0..2} --out outputs/exp30
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from freezeguard import TARGET_HZ  # noqa: E402
from freezeguard.datasets import load  # noqa: E402
from freezeguard.metrics import alarms_from_scores  # noqa: E402
from freezeguard.models import build_model  # noqa: E402
from freezeguard.windows import recordings_from  # noqa: E402
from refreeze_exp17 import FEATS_HISTORY, add_labels, apply, fit, scores_for  # noqa: E402

BUDGETS = (40, 80)
EARLY, LATE, QUIET = 5.0, 2.0, 5.0
SHARES = {"detector only": 0.0, "both, 25% warning": 0.25, "both, 50% warning": 0.5, "both, 75% warning": 0.75, "warning only": 1.0}
QS = 1 - np.logspace(-5, np.log10(0.5), 150)


def stream(rec, sc) -> dict:
    s = add_labels(rec, sc)
    ends = sc["ends"]
    cf = np.r_[0, np.cumsum(rec.fog)]
    s["freezing"] = ((cf[ends] - cf[np.maximum(ends - TARGET_HZ, 0)]) >= TARGET_HZ / 2) | np.asarray(rec.fog)[ends - 1]
    s["subject"] = rec.subject_id
    return s


def buzzes(s, t_det: float, t_warn: float) -> np.ndarray:
    on = (s["det_now"] >= t_det) | (s["warn"] >= t_warn)
    return alarms_from_scores(s["times_s"], on.astype(float), s["valid"], 0.5, QUIET)


def count(s, t_det, t_warn) -> np.ndarray:
    """[freezes, helped, warned before, false alarms, alarms, quiet hours]"""
    al, on = buzzes(s, t_det, t_warn), np.asarray(s["all_onsets_s"])
    before = sum(bool(np.any((al >= o - EARLY) & (al < o))) for o in on)
    helped = sum(bool(np.any((al >= o - EARLY) & (al <= o + LATE))) for o in on)
    frz = np.asarray(s["freezing"])[np.searchsorted(s["times_s"], al)] if len(al) else np.zeros(0, bool)
    soon = np.array([bool(np.any((on > a) & (on <= a + EARLY))) for a in al], bool)
    return np.array([len(on), helped, before, int((~frz & ~soon).sum()), len(al), s["quiet_h"]], float)


def total(streams, t_det, t_warn) -> dict:
    c = np.sum([count(s, t_det, t_warn) for s in streams], 0)
    fa = c[3] / c[5] if c[5] else float("nan")
    return {"helped": c[1] / c[0] if c[0] else float("nan"), "warned_before": c[2] / c[0] if c[0] else float("nan"), "fa_per_h": fa,
            "precision": 1 - c[3] / c[4] if c[4] else float("nan"), "freezes": int(c[0]),
            "random_helped": 1 - np.exp(-fa * (EARLY + LATE) / 3600)}


def levels(streams, key) -> np.ndarray:
    return np.unique(np.quantile(np.concatenate([s[key][s["valid"]] for s in streams]), QS))[::-1]


def pick_levels(streams, share: float, budget: float) -> tuple[float, float]:
    """Detector level first (most helped within (1-share) of the budget), then the warning level that helps
    most with both running inside the whole budget."""
    off = np.inf
    t_det = off
    if share < 1:
        best = -1.0
        for t in levels(streams, "det_now"):
            m = total(streams, t, off)
            if m["fa_per_h"] <= budget * (1 - share) and m["helped"] > best:
                best, t_det = m["helped"], t
    t_warn = off
    if share > 0:
        best = total(streams, t_det, off)["helped"] if share < 1 else -1.0
        for t in levels(streams, "warn"):
            m = total(streams, t_det, t)
            if m["fa_per_h"] <= budget and m["helped"] > best:
                best, t_warn = m["helped"], t
    return t_det, t_warn


def crossfit_warning(val: list[dict], folds=5):
    """Adds s["warn"] to validation streams from models that never saw that person; returns the final model."""
    people = np.random.default_rng(0).permutation(sorted({s["subject"] for s in val}))
    folds = min(folds, len(people))
    for k in range(folds):
        held = set(people[k::folds])
        m = fit([s for s in val if s["subject"] not in held], FEATS_HISTORY)
        group = [s for s in val if s["subject"] in held]
        for s, p in zip(group, apply(m, group, FEATS_HISTORY)):
            s["warn"] = p
    return fit(val, FEATS_HISTORY)


def choose(val: pd.DataFrame, tie=0.01) -> str:
    mean = val.groupby("belt")["helped"].mean()
    return next(b for b in SHARES if mean[b] >= mean.max() - tie)  # first = simplest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--predict-runs", type=Path, nargs="+", required=True)
    ap.add_argument("--detect-runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/exp30"))
    ap.add_argument("--max-recs", type=int, default=0, help="smoke test: limit recordings per set")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    samples, recs = load("contest", args.data)
    recs = recs[recs["dataset"] != "contest_notype"]
    samples = samples[samples["recording_id"].isin(set(recs["recording_id"]))]
    split = json.loads((args.detect_runs[0] / "results.json").read_text())["split"]
    contest = recordings_from(samples, recs)
    del samples
    sets = {"validation": [r for r in contest if r.subject_id in set(split["val"])],
            "Contest (unseen people)": [r for r in contest if r.subject_id in set(split["test"])],
            "FoG-STAR": recordings_from(*load("fogstar", args.data)), "Daphnet": recordings_from(*load("daphnet", args.data))}
    if args.max_recs:
        sets = {k: v[:: max(1, len(v) // args.max_recs)] for k, v in sets.items()}

    rows, per = [], {}
    for prun, drun in zip(args.predict_runs, args.detect_runs):
        nets = []
        for run in (prun, drun):
            assert json.loads((run / "results.json").read_text())["split"] == split, "runs must share the person split"
            m = build_model("my_cnn")
            m.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
            nets.append(m.eval())
        st = {k: [stream(r, scores_for(r, *nets)) for r in v if r.x.shape[1] >= 4 * TARGET_HZ] for k, v in sets.items()}
        final = crossfit_warning(st["validation"])
        for k, v in st.items():
            if k != "validation":
                for s, p in zip(v, apply(final, v, FEATS_HISTORY)):
                    s["warn"] = p
        for b in BUDGETS:
            for belt, share in SHARES.items():
                td, tw = pick_levels(st["validation"], share, b)
                for k, v in st.items():
                    rows.append({"run": drun.name, "budget": b, "belt": belt, "set": k, "t_det": td, "t_warn": tw, **total(v, td, tw)})
                    by: dict[str, list] = {}
                    for s in v:
                        by.setdefault(s["subject"], []).append(count(s, td, tw))
                    per.setdefault((b, belt, k), []).append(np.array([np.sum(c, 0) for c in by.values()]))
        print("done", drun.name, flush=True)
        pd.DataFrame(rows).to_csv(args.out / "exp30.csv", index=False)

    df = pd.DataFrame(rows)
    cols = ["helped", "random_helped", "warned_before", "fa_per_h", "precision"]
    print(df.groupby(["budget", "set", "belt"], sort=False)[cols].mean().round(3).to_string())
    out = []
    for b in BUDGETS:
        win = choose(df[(df.budget == b) & (df.set == "validation")])
        for k in list(sets)[1:]:
            a, w = np.mean(per[b, "detector only", k], 0), np.mean(per[b, win, k], 0)
            i = np.random.default_rng(0).integers(0, len(a), (5000, len(a)))
            d = w[i][:, :, 1].sum(1) / w[i][:, :, 0].sum(1) - a[i][:, :, 1].sum(1) / a[i][:, :, 0].sum(1)
            out.append({"budget": b, "chosen_on_validation": win, "set": k, "gain_over_detector_only": w[:, 1].sum() / w[:, 0].sum() - a[:, 1].sum() / a[:, 0].sum(),
                        "lo95": np.nanquantile(d, 0.025), "hi95": np.nanquantile(d, 0.975)})
    out = pd.DataFrame(out)
    out.to_csv(args.out / "gain.csv", index=False)
    print("\nChosen belt vs detector only\n" + out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
