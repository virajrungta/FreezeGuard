"""How many freezes get a warning if we allow more false alarms?

For each false-alarm budget (alarms per hour), the threshold is chosen on contest-validation
people and then used unchanged on the test sets, exactly as in training. Also prints what a
belt buzzing at random at the same rate would score, so the numbers have a floor to beat.

    python scripts/alarm_tradeoff.py --data data/processed --model my_cnn \
        --runs outputs/regularised_my_cnn_s0 outputs/regularised_my_cnn_s1 outputs/regularised_my_cnn_s2 \
        --out alarm_tradeoff.csv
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
from freezeguard.datasets import load  # noqa: E402
from freezeguard.metrics import (detection_event_metrics, event_metrics, pick_detection_threshold,  # noqa: E402
                                 pick_threshold)
from freezeguard.models import MODEL_NAMES, build_model  # noqa: E402
from freezeguard.train import score_windows  # noqa: E402
from freezeguard.windows import WindowSpec, recordings_from  # noqa: E402

BUDGETS = (2, 5, 10, 20, 40, 80, 160, 320)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", choices=MODEL_NAMES, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("alarm_tradeoff.csv"))
    ap.add_argument("--freeze-index", action="store_true", help="score the freeze index instead of the model")
    args = ap.parse_args(argv)

    samples, recs = load("contest", args.data)
    recs = recs[recs["dataset"] != "contest_notype"]
    samples = samples[samples["recording_id"].isin(set(recs["recording_id"]))]
    contest = recordings_from(samples, recs)
    del samples
    external = {n: recordings_from(*load(n, args.data)) for n in ("fogstar", "daphnet")}

    rows = []
    for run in args.runs:
        res = json.loads((run / "results.json").read_text())
        cfg = res["config"]
        spec = WindowSpec(win_s=cfg["win_s"], lead_min_s=cfg["lead_min_s"], lead_max_s=cfg["lead_max_s"],
                       min_gap_s=cfg.get("min_gap_s", 0.0), onset_only_s=cfg.get("onset_only_s", 0.0))
        model = build_model(args.model)
        model.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
        sets = {k: [r for r in contest if r.subject_id in set(v)] for k, v in res["split"].items() if k != "train"}
        sets.update(external)
        streams = {k: score_windows(model, v, spec, "cpu") for k, v in sets.items()}
        if args.freeze_index:
            streams = {k: [{**s, "scores": s["fi"]} for s in v] for k, v in streams.items()}
        if cfg.get("task") == "detect":
            for b in BUDGETS:
                thr = pick_detection_threshold(streams["val"], b)["threshold"]
                for name, st in streams.items():
                    m = detection_event_metrics(st, thr)
                    rows.append({"run": run.name, "budget_per_h": b, "set": name, "threshold": thr,
                                 "sensitivity": m["within_2s"], "within_1s": m["within_1s"],
                                 "median_delay_s": m["median_delay_s"], "fa_per_h": m["false_alarms_per_hour"],
                                 "long_within_2s": m["long_within_2s"], "long_freezes": m["long_freezes"],
                                 "precision": m["precision"],
                                 "freezes": m["freezes"],
                                 # random buzzing at the same rate lands in the 2 s after an onset this often
                                 "random_sensitivity": 1 - np.exp(-m["false_alarms_per_hour"] * 2.0 / 3600)})
            print("done", run.name, flush=True)
            continue
        for b in BUDGETS:
            thr = pick_threshold(streams["val"], spec.lead_min_s, spec.lead_max_s, b)["threshold"]
            for name, st in streams.items():
                m = event_metrics(st, thr, spec.lead_min_s, spec.lead_max_s)
                rows.append({"run": run.name, "budget_per_h": b, "set": name, "threshold": thr,
                             "sensitivity": m["sensitivity"], "any_warning": m["any_warning"],
                             "fa_per_h": m["false_alarms_per_hour"], "freezes": m["freezes"], "precision": m["precision"],
                             # random buzzing at the same rate lands in a 3 s window this often
                             "random_sensitivity": 1 - np.exp(-m["false_alarms_per_hour"] * (spec.lead_max_s - spec.lead_min_s) / 3600)})
        print("done", run.name, flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    summary = df.groupby(["budget_per_h", "set"])[["sensitivity", "random_sensitivity", "fa_per_h"]].mean().unstack("set")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
