"""Experiment 31: does training on a second dataset help on a third one?

Changes to the training recipe kept helping on one dataset and not the others, which suggests the model
has seen too few kinds of belts, labs and people. So: add one outside dataset to training and test on the
other, which stays completely unseen.

  contest only       the fair-sampling detector (already trained), the baseline
  contest + Daphnet  tested on FoG-STAR
  contest + FoG-STAR tested on Daphnet
Both are also tested on unseen contest people, to see whether the extra data costs anything there.
Everything else is identical: same network, settings, seeds, person split, number of windows per epoch, and
best epoch and alarm level chosen on contest-validation people. Extra data is 25% of what the model sees.

Two scores per test: as a real belt would run (alarm level from validation people), and at the same false-alarm
rate for both models (about 80 an hour), which compares the models without their alarm levels.

    python scripts/more_datasets_exp31.py --data data/processed --baseline outputs/detect_ep_s{0..2} --out outputs/exp31
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from freezeguard import train  # noqa: E402
from freezeguard.datasets import load  # noqa: E402
from freezeguard.metrics import pick_detection_threshold  # noqa: E402
from freezeguard.models import build_model  # noqa: E402
from freezeguard.windows import WindowSpec, recordings_from  # noqa: E402
from personal_gentle_exp29 import BUDGET, boot_diff, counts  # noqa: E402

SPEC = WindowSpec(win_s=2.0)
ARMS = {"contest + Daphnet": ("daphnet", "FoG-STAR"), "contest + FoG-STAR": ("fogstar", "Daphnet")}
KEEP = ("sampling", "win_s", "epochs", "patience", "weight_decay", "augment", "lr", "batch", "windows_per_epoch", "tail_s",
        "hard_negatives", "onset_only_s", "max_fa_per_hour", "model", "task")  # copied from the baseline run


def train_args(cfg: dict, extra: str, out: Path, data: Path) -> list[str]:
    a = ["--data", str(data), "--out", str(out), "--seed", str(cfg["seed"]), "--split-seed",
         str(cfg["seed"] if cfg["split_seed"] is None else cfg["split_seed"]), "--workers", "0", "--extra-data", extra]
    for k in KEEP:
        if k in cfg:
            a += ["--" + k.replace("_", "-"), str(cfg[k])]
    return a


def per_person(streams, subject_of, thr) -> np.ndarray:
    by: dict[str, list] = {}
    for s in streams:
        by.setdefault(subject_of[s["recording_id"]], []).append(s)
    return np.array([counts(v, thr) for v in by.values()])


def auroc(streams) -> float:
    y, p = (np.concatenate([s[k][s["valid"]] for s in streams]) for k in ("fog_now", "scores"))
    return float(roc_auc_score(y, p))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/exp31"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    runs: dict[str, list[Path]] = {"contest only": args.baseline}
    for arm, (extra, _) in ARMS.items():
        for b in args.baseline:
            cfg = json.loads((b / "results.json").read_text())["config"]
            out = args.out / f"plus_{extra}_s{cfg['seed']}"
            if not (out / "results.json").exists():
                train.main(train_args(cfg, extra, out, args.data))
            runs.setdefault(arm, []).append(out)

    samples, recs = load("contest", args.data)
    recs = recs[recs["dataset"] != "contest_notype"]
    samples = samples[samples["recording_id"].isin(set(recs["recording_id"]))]
    split = json.loads((args.baseline[0] / "results.json").read_text())["split"]
    contest = [r for r in recordings_from(samples, recs) if r.subject_id not in set(split["train"])]
    del samples
    sets = {"validation": [r for r in contest if r.subject_id in set(split["val"])],
            "Contest (unseen people)": [r for r in contest if r.subject_id in set(split["test"])],
            "FoG-STAR": recordings_from(*load("fogstar", args.data)), "Daphnet": recordings_from(*load("daphnet", args.data))}
    subject_of = {r.recording_id: r.subject_id for v in sets.values() for r in v}

    rows, per = [], {}
    for arm, paths in runs.items():
        tests = list(sets)[1:] if arm == "contest only" else ["Contest (unseen people)", ARMS[arm][1]]
        for run in paths:
            assert json.loads((run / "results.json").read_text())["split"] == split, f"{run}: different person split"
            m = build_model("my_cnn")
            m.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
            level = pick_detection_threshold(train.score_windows(m, sets["validation"], SPEC, "cpu"), BUDGET)["threshold"]
            for name in tests:
                st = train.score_windows(m, sets[name], SPEC, "cpu")
                for how, thr in (("as worn", level), ("same false alarms", pick_detection_threshold(st, BUDGET)["threshold"])):
                    c = per_person(st, subject_of, thr)
                    t = c.sum(0)
                    per.setdefault((arm, name, how), []).append(c)
                    rows.append({"training": arm, "set": name, "scoring": how, "run": run.name, "auroc": auroc(st), "caught_2s": t[1] / t[0],
                                 "long_caught_2s": t[3] / t[2], "fa_per_h": t[4] / t[5], "freezes": int(t[0])})
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "exp31.csv", index=False)
    print("\n" + df.groupby(["set", "scoring", "training"]).mean(numeric_only=True).round(3).to_string())
    out = []
    for (arm, name, how), v in per.items():
        if arm != "contest only":
            a, b = np.mean(per["contest only", name, how], 0), np.mean(v, 0)
            lo, hi = boot_diff(a, b)
            out.append({"training": arm, "tested_on": name, "scoring": how, "gain_caught_2s": b[:, 1].sum() / b[:, 0].sum() - a[:, 1].sum() / a[:, 0].sum(),
                        "lo95": lo, "hi95": hi})
    out = pd.DataFrame(out)
    out.to_csv(args.out / "gain.csv", index=False)
    print("\nGain over contest only (95% range over people)\n" + out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
