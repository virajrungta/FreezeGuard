"""When do the belt's buzzes happen, relative to the freezes?

Uses the experiment-18 detector (2 s windows) and the experiment-17 re-freeze warning built on
it, thresholds set on contest-validation people at about 80 false alarms an hour, 5 seeds.
Writes three small CSVs for the notes' charts:
  timing_detect.csv  for each test set: share of freezes buzzed by t seconds after the freeze
                     starts (t from -2 to +5 s; negative = buzzed before the freeze began)
  timing_warn.csv    contest test: when the first re-freeze warning came, in seconds before
                     the freeze started (0.5 s bins, up to 10 s)
  timeline.csv / timeline_events.csv   3 minutes of one contest test person (seed 0):
                     movement, freezing, detector buzzes and re-freeze warnings

    python scripts/detection_timing.py --data data/processed \
        --predict-runs outputs/kaggle/e16/outputs/e16_v1_predict_s{0..4} \
        --detect-runs outputs/kaggle/e18/outputs/e18_detect_2s_domain_s{0..4} --out outputs/figures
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
from freezeguard import TARGET_HZ  # noqa: E402
from freezeguard.datasets import load  # noqa: E402
from freezeguard.metrics import alarms_from_scores, pick_detection_threshold, pick_threshold  # noqa: E402
from freezeguard.models import build_model  # noqa: E402
from freezeguard.train import score_windows  # noqa: E402
from freezeguard.windows import WindowSpec, recordings_from  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refreeze_exp17 import FEATS_HISTORY, LEAD_MAX, LEAD_MIN, add_labels, apply, fit, scores_for  # noqa: E402

BUDGET = 80
GRID = np.round(np.arange(-2.0, 5.01, 0.5), 2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--predict-runs", type=Path, nargs="+", required=True)
    ap.add_argument("--detect-runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/figures"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    samples, recs = load("contest", args.data)
    recs = recs[recs["dataset"] != "contest_notype"]
    samples = samples[samples["recording_id"].isin(set(recs["recording_id"]))]
    contest = recordings_from(samples, recs)
    del samples
    external = {n: recordings_from(*load(n, args.data)) for n in ("fogstar", "daphnet")}
    dspec = WindowSpec(win_s=2.0)

    delays = {k: [] for k in ("test", "fogstar", "daphnet")}  # first buzz minus freeze start (nan = none)
    leads = []  # contest test: first warning before each freeze, seconds before it started
    timeline_done = False
    for seed, (prun, drun) in enumerate(zip(args.predict_runs, args.detect_runs)):
        split = json.loads((prun / "results.json").read_text())["split"]
        pm, dm = build_model("my_cnn"), build_model("my_cnn")
        pm.load_state_dict(torch.load(prun / "model.pt", map_location="cpu"))
        dm.load_state_dict(torch.load(drun / "model.pt", map_location="cpu"))
        pm.eval(), dm.eval()
        val = [r for r in contest if r.subject_id in set(split["val"])]
        thr_d = pick_detection_threshold(score_windows(dm, val, dspec, "cpu"), BUDGET)["threshold"]
        pval = [add_labels(r, scores_for(r, pm, dm)) for r in val]
        hist = fit(pval, FEATS_HISTORY)
        for s, h in zip(pval, apply(hist, pval, FEATS_HISTORY)):
            s["scores"] = h
        thr_w = pick_threshold(pval, LEAD_MIN, LEAD_MAX, BUDGET)["threshold"]

        sets = {"test": [r for r in contest if r.subject_id in set(split["test"])], **external}
        for name, rs in sets.items():
            for st in score_windows(dm, rs, dspec, "cpu"):
                alarms = alarms_from_scores(st["times_s"], st["scores"], st["valid"], thr_d, 5.0)
                for o in st["all_onsets_s"]:
                    near = alarms[(alarms >= o - 2.0) & (alarms <= o + 5.0)]
                    delays[name].append(near.min() - o if len(near) else np.nan)
        test = sets["test"]
        ptest = [add_labels(r, scores_for(r, pm, dm)) for r in test]
        for s, h in zip(ptest, apply(hist, ptest, FEATS_HISTORY)):
            s["scores"] = h
        for s in ptest:
            warns = alarms_from_scores(s["times_s"], s["scores"], s["usable"], thr_w, 5.0)
            for o in s["onsets_s"]:
                before = warns[(warns < o) & (warns >= o - 10.0)]
                leads.append(o - before.min() if len(before) else np.nan)

        if not timeline_done:  # the 3 minutes of a test recording with the most freezes
            best = None
            for r, s in zip(test, ptest):
                n = len(r.fog)
                for a in range(0, max(n - 180 * TARGET_HZ, 1), 30 * TARGET_HZ):
                    on = s["onsets_s"]
                    k = int(((on >= a / TARGET_HZ) & (on < a / TARGET_HZ + 180)).sum())
                    if r.valid[a: a + 180 * TARGET_HZ].mean() > 0.95 and (best is None or k > best[0]):
                        best = (k, r, s, a)
            k, r, s, a = best
            b = a + 180 * TARGET_HZ
            step = TARGET_HZ // 4
            x = r.x[:, a:b]
            mag = np.sqrt(((x - x.mean(axis=1, keepdims=True)) ** 2).sum(0))
            rows = [{"t": round(i / TARGET_HZ, 2),
                     "movement_g": round(float(np.sqrt((mag[i: i + step] ** 2).mean())), 4),
                     "freezing": int(r.fog[a + i: a + i + step].mean() > 0.5)}
                    for i in range(0, b - a - step + 1, step)]
            pd.DataFrame(rows).to_csv(args.out / "timeline.csv", index=False)
            st = score_windows(dm, [r], dspec, "cpu")[0]
            buzz = alarms_from_scores(st["times_s"], st["scores"], st["valid"], thr_d, 5.0)
            warn = alarms_from_scores(s["times_s"], s["scores"], s["usable"], thr_w, 5.0)
            ev = [{"t": round(t - a / TARGET_HZ, 2), "event": "detector buzz"} for t in buzz
                  if a / TARGET_HZ <= t < b / TARGET_HZ]
            ev += [{"t": round(t - a / TARGET_HZ, 2), "event": "re-freeze warning"} for t in warn
                   if a / TARGET_HZ <= t < b / TARGET_HZ]
            pd.DataFrame(ev).sort_values("t").to_csv(args.out / "timeline_events.csv", index=False)
            print("timeline:", r.recording_id, "from", a / TARGET_HZ, "s,", k, "freezes", flush=True)
            timeline_done = True
        print("done", prun.name, flush=True)

    label = {"test": "Contest (unseen people)", "fogstar": "FoG-STAR", "daphnet": "Daphnet"}
    rows = []
    for k, d in delays.items():
        d = np.asarray(d)
        for g in GRID:
            rows.append({"dataset": label[k], "seconds_after_start": float(g),
                         "share_buzzed": round(float(np.mean(d <= g)), 4), "freezes": len(d)})
    pd.DataFrame(rows).to_csv(args.out / "timing_detect.csv", index=False)
    L = np.asarray(leads)
    bins = np.arange(0, 10.01, 0.5)
    hist_counts = [{"seconds_before_start": float(lo), "share_of_freezes": round(float(np.mean((L > lo) & (L <= lo + 0.5))), 4),
                    "in_target": int(LEAD_MIN <= lo + 0.25 <= LEAD_MAX)} for lo in bins[:-1]]
    pd.DataFrame(hist_counts).to_csv(args.out / "timing_warn.csv", index=False)
    for k, d in delays.items():
        d = np.asarray(d)
        print(k, "buzzed before start %.1f%%, within 1 s %.1f%%, within 2 s %.1f%%, never (5 s) %.1f%%, median delay %.2f s" % (
            100 * np.mean(d < 0), 100 * np.mean(d <= 1), 100 * np.mean(d <= 2), 100 * np.mean(np.isnan(d)), np.nanmedian(d)))
    print("warnings: any in 10 s before %.1f%%, in 2-5 s %.1f%%, median lead %.2f s" % (
        100 * np.mean(~np.isnan(L)), 100 * np.mean((L >= 2) & (L <= 5)), np.nanmedian(L)))


if __name__ == "__main__":
    main()
