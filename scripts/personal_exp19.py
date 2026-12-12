"""Experiment 19: does per-person calibration help?

Idea from the literature: models tuned to one person predict that person's freezes better
(Elbatanouny et al., 2026). On a belt this would be a set-up session: the person walks with
the belt in clinic, freezes are labelled from video, and the belt is calibrated.

For every held-out person (contest test people, FoG-STAR, Daphnet), the first half of their
recorded time is the SET-UP data and the second half is the TEST data. Three versions,
all scored on the test half only:
  general    the models as trained, threshold set on contest-validation people
  threshold  same models, but the alarm threshold set on this person's set-up data
  finetuned  the models fine-tuned on the first half of the set-up data, threshold set on
             its second half (data the fine-tuning never saw)
Models: the experiment-18 detector (2 s) and the experiment-16 prediction CNN (4 s).
Tasks, scored as before at about 80 false alarms an hour:
  detect     buzz within 2 s of a freeze starting
  predict    buzz 2-5 s before a freeze starts, with CNN v1 alone ("cnn") and with the
             re-freeze warning of experiment 17 ("history")
People need at least one freeze in each half to be included.
Versions can end up with different false-alarm rates, so each is also scored at exactly the
same rate ("matched_*": threshold set on the pooled test data itself, equally for all
versions). That compares how well each version ranks freezes, apart from its threshold.

    python scripts/personal_exp19.py --data data/processed \
        --predict-runs outputs/kaggle/e16/outputs/e16_v1_predict_s{0..4} \
        --detect-runs outputs/kaggle/e18/outputs/e18_detect_2s_domain_s{0..4} --out outputs/exp19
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezeguard.datasets import load  # noqa: E402
from freezeguard.metrics import (detection_event_metrics, event_metrics, pick_detection_threshold,  # noqa: E402
                                 pick_threshold)
from freezeguard.models import build_model  # noqa: E402
from freezeguard.train import Windows, balanced_sampler, score_windows  # noqa: E402
from freezeguard.windows import Recording, WindowSpec, fog_onsets, recordings_from  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refreeze_exp17 import FEATS_HISTORY, LEAD_MAX, LEAD_MIN, add_labels, apply, fit, scores_for  # noqa: E402

BUDGET = 80
DSPEC, PSPEC = WindowSpec(win_s=2.0), WindowSpec(win_s=4.0)


def _slice(r: Recording, a: int, b: int, tag: str) -> Recording:
    return Recording(f"{r.recording_id}#{tag}", r.subject_id, r.dataset, r.x[:, a:b], r.fog[a:b], r.valid[a:b])


def split_person(recs: list[Recording]) -> tuple[list[Recording], list[Recording]]:
    """First half of the person's valid recorded time -> set-up; second half -> test."""
    total = sum(int(r.valid.sum()) for r in recs)
    half, seen, setup, test = total / 2, 0, [], []
    for r in recs:
        n = int(r.valid.sum())
        if seen + n <= half:
            setup.append(r)
        elif seen >= half:
            test.append(r)
        else:  # this recording straddles the midpoint: cut it
            cut = int(np.searchsorted(np.cumsum(r.valid), half - seen))
            setup.append(_slice(r, 0, cut, "a"))
            test.append(_slice(r, cut, r.x.shape[1], "b"))
        seen += n
    min_len = PSPEC.win + int(LEAD_MAX * 64)
    keep = lambda rs: [r for r in rs if r.x.shape[1] > min_len]  # noqa: E731
    return keep(setup), keep(test)


def finetune(model, recs, spec, task, augment, steps=300, batch=128, lr=3e-4, seed=0, device="cpu"):
    """A few hundred small steps on one person's set-up data. BatchNorm statistics stay fixed
    (too little data to re-estimate them), dropout stays on."""
    torch.manual_seed(seed)
    ds = Windows(recs, spec, augment=augment, task=task)
    if ds.y.sum() == 0:
        return None
    m = copy.deepcopy(model).to(device)
    m.train()
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.eval()
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, sampler=balanced_sampler(ds.y, steps * batch, seed=seed))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    lossf = torch.nn.BCEWithLogitsLoss()
    for x, y in loader:
        opt.zero_grad()
        lossf(m(x.to(device)), y.to(device)).backward()
        opt.step()
    return m.cpu().eval()


def shift(streams, thr):
    """Move a person's threshold to 0, so people with different thresholds can be pooled."""
    return [{**s, "scores": np.asarray(s["scores"], float) - thr} for s in streams]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--predict-runs", type=Path, nargs="+", required=True)
    ap.add_argument("--detect-runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/exp19"))
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=300)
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
        assert pres["split"] == json.loads((drun / "results.json").read_text())["split"]
        pm, dm = build_model("my_cnn"), build_model("my_cnn")
        pm.load_state_dict(torch.load(prun / "model.pt", map_location="cpu"))
        dm.load_state_dict(torch.load(drun / "model.pt", map_location="cpu"))
        pm.eval(), dm.eval()

        # General thresholds and re-freeze model, from contest-validation people (as in exp 17).
        val = [r for r in contest if r.subject_id in set(pres["split"]["val"])]
        dval = score_windows(dm, val, DSPEC, "cpu")
        thr_det = pick_detection_threshold(dval, BUDGET)["threshold"]
        pval = [add_labels(r, scores_for(r, pm, dm)) for r in val]
        hist = fit(pval, FEATS_HISTORY)
        for s, h in zip(pval, apply(hist, pval, FEATS_HISTORY)):
            s["history"] = h
        thr_pred = {k: pick_threshold([{**s, "scores": s[key]} for s in pval], LEAD_MIN, LEAD_MAX, BUDGET)["threshold"]
                    for k, key in (("cnn", "pred"), ("history", "history"))}

        people = {"test": [r for r in contest if r.subject_id in set(pres["split"]["test"])], **external}
        pooled = {}  # (set, version, task) -> list of test streams with threshold shifted to 0
        n_people = {}
        for set_name, rs in people.items():
            by_person: dict[str, list[Recording]] = {}
            for r in rs:
                by_person.setdefault(r.subject_id, []).append(r)
            n_people[set_name] = 0
            for pid, prs in by_person.items():
                setup, test = split_person(prs)
                if not setup or not test or sum(len(fog_onsets(r)) for r in setup) == 0 \
                        or sum(len(fog_onsets(r)) for r in test) == 0:
                    continue
                n_people[set_name] += 1
                ft_part, thr_part = split_person(setup)
                if not ft_part or not thr_part:
                    ft_part, thr_part = setup, []
                dm_ft = finetune(dm, ft_part, DSPEC, "detect", "domain", args.steps, device=args.device)
                pm_ft = finetune(pm, ft_part, PSPEC, "predict", "strong", args.steps, device=args.device)
                versions = {"general": (dm, pm), "threshold": (dm, pm),
                            "finetuned": (dm_ft or dm, pm_ft or pm)}
                for ver, (d_, p_) in versions.items():
                    # detection
                    dtest = score_windows(d_, test, DSPEC, "cpu")
                    cal = setup if ver == "threshold" else thr_part if ver == "finetuned" else []
                    t = thr_det
                    if cal:
                        t = pick_detection_threshold(score_windows(d_, cal, DSPEC, "cpu"), BUDGET)["threshold"]
                    pooled.setdefault((set_name, ver, "detect"), []).extend(shift(dtest, t))
                    # prediction (CNN alone, and re-freeze history model)
                    ptest = [add_labels(r, scores_for(r, p_, d_)) for r in test]
                    for s, h in zip(ptest, apply(hist, ptest, FEATS_HISTORY)):
                        s["history"] = h
                    if cal:
                        psetup = [add_labels(r, scores_for(r, p_, d_)) for r in cal]
                        for s, h in zip(psetup, apply(hist, psetup, FEATS_HISTORY)):
                            s["history"] = h
                    for scorer, key in (("cnn", "pred"), ("history", "history")):
                        t = thr_pred[scorer]
                        if cal:
                            t = pick_threshold([{**s, "scores": s[key]} for s in psetup], LEAD_MIN, LEAD_MAX,
                                               BUDGET)["threshold"]
                        pooled.setdefault((set_name, ver, scorer), []).extend(
                            shift([{**s, "scores": s[key]} for s in ptest], t))
            print(prun.name, set_name, "people:", n_people[set_name], flush=True)

        for (set_name, ver, task), st in pooled.items():
            if task == "detect":
                m = detection_event_metrics(st, 0.0)
                sens, fa = m["within_2s"], m["false_alarms_per_hour"]
                rand = 1 - np.exp(-fa * 2.0 / 3600)
                mm = pick_detection_threshold(st, BUDGET)
                msens = mm["within_2s"]
            else:
                m = event_metrics(st, 0.0, LEAD_MIN, LEAD_MAX)
                sens, fa = m["sensitivity"], m["false_alarms_per_hour"]
                rand = 1 - np.exp(-fa * (LEAD_MAX - LEAD_MIN) / 3600)
                mm = pick_threshold(st, LEAD_MIN, LEAD_MAX, BUDGET)
                msens = mm["sensitivity"]
            rows.append({"run": prun.name, "set": set_name, "people": n_people[set_name], "version": ver,
                         "task": task, "sensitivity": sens, "precision": m["precision"], "fa_per_h": fa,
                         "freezes": m["freezes"], "random_sensitivity": rand,
                         "matched_sensitivity": msens, "matched_precision": mm["precision"],
                         "matched_fa_per_h": mm["false_alarms_per_hour"]})
        pd.DataFrame(rows).to_csv(args.out / "exp19.csv", index=False)
        print("done", prun.name, flush=True)

    df = pd.DataFrame(rows)
    print(df.groupby(["task", "set", "version"])[["sensitivity", "random_sensitivity", "precision", "fa_per_h",
                                                       "matched_sensitivity", "matched_fa_per_h"]]
          .mean().round(3).to_string())


if __name__ == "__main__":
    main()
