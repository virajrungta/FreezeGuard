"""Checks on experiment 29's result, on the same unseen people and the same test halves.

1. own vs other: retrain on this person's set-up data, or on the NEXT person's from the same dataset. If
   "other" helps as much, the gain comes from adapting to the dataset, not to the person.
2. general vs own alarm level: experiment 19 set each person's level on a quarter of their data. Is that why
   its retraining looked worse than experiment 29's?
3. as worn vs same false alarms: "as worn" uses levels fixed before seeing any test data.

    python scripts/personal_checks_exp29.py --data data/processed --run outputs/detect_v1_s0 --out outputs/exp29/checks
    python scripts/personal_checks_exp29.py --summarise --out outputs/exp29/checks
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import personal_gentle_exp29 as P  # noqa: E402
from freezeguard.datasets import load  # noqa: E402
from freezeguard.metrics import pick_detection_threshold  # noqa: E402
from freezeguard.models import build_model  # noqa: E402
from freezeguard.train import score_windows  # noqa: E402
from freezeguard.windows import recordings_from  # noqa: E402


def run(args):
    split = json.loads((args.run / "results.json").read_text())["split"]
    s, r = load("contest", args.data)
    r = r[(r["dataset"] != "contest_notype") & r["subject_id"].isin(set(split["val"]) | set(split["test"]))]
    contest = recordings_from(s[s["recording_id"].isin(set(r["recording_id"]))], r)
    del s
    m = build_model("my_cnn")
    m.load_state_dict(torch.load(args.run / "model.pt", map_location="cpu"))
    m.eval()
    val = score_windows(m, [x for x in contest if x.subject_id in set(split["val"])], P.SPEC, "cpu")
    thr = pick_detection_threshold(val, P.BUDGET)["threshold"]
    rows = []
    for name, recs in (("Contest (unseen people)", [x for x in contest if x.subject_id in set(split["test"])]),
                       ("FoG-STAR", recordings_from(*load("fogstar", args.data))), ("Daphnet", recordings_from(*load("daphnet", args.data)))):
        by, people = {}, {}
        for x in recs:
            by.setdefault(x.subject_id, []).append(x)
        for p, rs in by.items():
            a, b = P.split_person(rs)
            if a and b and P.n_freezes(a) and P.n_freezes(b):
                fit, check = P.split_person(a)
                people[p] = (fit, check, b) if fit and check else (a, [], b)
        ids = list(people)
        nets = {p: {h: P.tune(m, people[p][0], h) or m for h in ("full", "head")} for p in ids}
        out = {}
        for i, p in enumerate(ids):
            _, check, test = people[p]
            other = ids[(i + 1) % len(ids)]
            for ver, net in {("general", "-"): m, ("full", "own"): nets[p]["full"], ("head", "own"): nets[p]["head"],
                             ("full", "other"): nets[other]["full"], ("head", "other"): nets[other]["head"]}.items():
                st = score_windows(net, test, P.SPEC, "cpu")
                out.setdefault((*ver, "general"), {})[p] = P.with_scores(st, [x["scores"] - thr for x in st])
                if ver[1] == "own":  # exactly experiment 19's way of setting the level
                    t = pick_detection_threshold(score_windows(net, check, P.SPEC, "cpu"), P.BUDGET)["threshold"] if check else thr
                    out.setdefault((*ver, "own"), {})[p] = P.with_scores(st, [x["scores"] - t for x in st])
        for ver, st in out.items():
            cut = pick_detection_threshold([x for v in st.values() for x in v], P.BUDGET)["threshold"]
            for how, c in (("as worn", 0.0), ("same false alarms", cut)):
                for p, v in st.items():
                    rows.append([args.run.name, name, p, *ver, how, *P.counts(v, c)])
        print(args.run.name, name, len(ids), "people", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns="run set person retrained on_data level scoring freezes caught long long_caught false_alarms quiet_h".split()
                 ).to_csv(args.out / f"{args.run.name}.csv", index=False)


def summarise(args):
    d = pd.concat([pd.read_csv(f) for f in sorted(args.out.glob("detect_*.csv"))])
    num = ["freezes", "caught", "long", "long_caught", "false_alarms", "quiet_h"]
    g = d.groupby(["set", "scoring", "retrained", "on_data", "level", "person"])[num].mean()
    rows = []
    for k, t in g.groupby(level=[0, 1, 2, 3, 4]):
        base = g.loc[(k[0], k[1], "general", "-", "general")].to_numpy()
        a, s = t.to_numpy(), t.sum()
        lo, hi = P.boot_diff(base, a) if k[2] != "general" else (np.nan, np.nan)
        gain = a[:, 1] / a[:, 0] - base[:, 1] / base[:, 0]
        rows.append([*k, s.caught / s.freezes, s.long_caught / s.long, s.false_alarms / s.quiet_h, lo, hi, int((gain > 0).sum()), int((gain < 0).sum()), len(a)])
    o = pd.DataFrame(rows, columns="set scoring retrained on_data level caught_2s long_caught_2s fa_per_h gain_lo95 gain_hi95 better worse people".split())
    o.to_csv(args.out / "summary.csv", index=False)
    print("runs:", d.run.nunique())
    print(o.round(3).to_string(index=False))


ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path)
ap.add_argument("--run", type=Path)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--summarise", action="store_true")
if __name__ == "__main__":
    a = ap.parse_args()
    (summarise if a.summarise else run)(a)
