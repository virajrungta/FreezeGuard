"""Experiment 18: why does the freeze detector work less well on new datasets, and can we fix
it without retraining?

Uses the experiment-15 detector (CNN v1, 2 s windows, 5 seeds). For each test set:
  base     the detector as trained
  adabn    "adaptive batch norm": re-estimate the network's normalisation statistics on the
           new dataset's own recordings. Needs no labels, only unlabelled walking data, so a
           belt could do it during a set-up walk (Li et al., 2018).
  rank     diagnostic, not a fix: each recording's scores replaced by their rank within that
           recording. Uses the whole recording, so it can't run live; if it helps a lot, the
           problem is that scores sit at a different level per person, not that freezes are
           ranked wrongly.
Also reports window AUROC (ranking, threshold-free) so ranking and threshold problems can be
told apart. Thresholds are chosen on contest-validation people, as in every experiment.

    python scripts/detector_transfer_exp18.py --data data/processed \
        --runs outputs/kaggle/e15/outputs/e15_exp11_2s_my_cnn_s{0..4} --out outputs/exp18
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
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezeguard.datasets import load  # noqa: E402
from freezeguard.metrics import detection_event_metrics, pick_detection_threshold  # noqa: E402
from freezeguard.models import build_model  # noqa: E402
from freezeguard.train import score_windows  # noqa: E402
from freezeguard.windows import WindowSpec, recordings_from, stream_windows  # noqa: E402

BUDGETS = (40, 80, 160)


@torch.no_grad()
def adapt_bn(model, recs, spec: WindowSpec, max_windows: int = 60000, seed: int = 0):
    """Copy of the model whose BatchNorm statistics are re-estimated on recs (no labels used)."""
    m = copy.deepcopy(model)
    X = []
    for r in recs:
        ends, valid = stream_windows(r, spec)
        X += [r.x[:, e - spec.win: e] for e in ends[valid]]
    X = np.stack(X)
    rng = np.random.default_rng(seed)
    X = X[rng.permutation(len(X))[:max_windows]]
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.reset_running_stats()
            mod.momentum = None  # plain average over all batches
            mod.train()
    for i in range(0, len(X), 1024):
        m(torch.from_numpy(X[i: i + 1024]))
    m.eval()
    return m


def window_auroc(streams):
    y = np.concatenate([np.asarray(s["fog_now"])[s["valid"]] for s in streams])
    p = np.concatenate([np.asarray(s["scores"])[s["valid"]] for s in streams])
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def ranked(streams):
    out = []
    for s in streams:
        sc = np.asarray(s["scores"], float).copy()
        v = s["valid"]
        if v.sum():
            sc[v] = rankdata(sc[v]) / v.sum()
        out.append({**s, "scores": sc})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/exp18"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    samples, recs = load("contest", args.data)
    recs = recs[recs["dataset"] != "contest_notype"]
    samples = samples[samples["recording_id"].isin(set(recs["recording_id"]))]
    contest = recordings_from(samples, recs)
    del samples
    external = {n: recordings_from(*load(n, args.data)) for n in ("fogstar", "daphnet")}

    rows = []
    for run in args.runs:
        res = json.loads((run / "results.json").read_text())
        spec = WindowSpec(win_s=res["config"]["win_s"])
        base = build_model("my_cnn")
        base.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
        base.eval()
        sets = {k: [r for r in contest if r.subject_id in set(v)] for k, v in res["split"].items() if k != "train"}
        sets.update(external)
        variants = {"base": {k: score_windows(base, v, spec, "cpu") for k, v in sets.items()}}
        # adapt on each dataset's own unlabelled recordings (contest val/test: contest train-like data)
        variants["adabn"] = {k: score_windows(adapt_bn(base, v, spec), v, spec, "cpu") for k, v in sets.items()}
        variants["rank"] = {k: ranked(v) for k, v in variants["base"].items()}
        for var, streams in variants.items():
            aucs = {k: window_auroc(v) for k, v in streams.items()}
            for b in BUDGETS:
                thr = pick_detection_threshold(streams["val"], b)["threshold"]
                for name, st in streams.items():
                    m = detection_event_metrics(st, thr)
                    rows.append({"run": run.name, "variant": var, "budget_per_h": b, "set": name,
                                 "window_auroc": aucs[name], "within_2s": m["within_2s"], "within_1s": m["within_1s"],
                                 "precision": m["precision"], "fa_per_h": m["false_alarms_per_hour"],
                                 "median_delay_s": m["median_delay_s"],
                                 "random_within_2s": 1 - np.exp(-m["false_alarms_per_hour"] * 2.0 / 3600)})
        print("done", run.name, flush=True)
        pd.DataFrame(rows).to_csv(args.out / "exp18.csv", index=False)

    df = pd.DataFrame(rows)
    print(df[df.budget_per_h == 80].groupby(["set", "variant"])[
        ["window_auroc", "within_2s", "random_within_2s", "precision", "fa_per_h"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
