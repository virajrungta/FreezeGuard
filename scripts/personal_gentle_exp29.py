"""Experiment 29: can a belt learn one person without getting worse for others?

Experiment 19 retrained the whole detector on a person's set-up data: much better on Daphnet, worse on
contest people and FoG-STAR. Too little data for that much freedom is one explanation, so here are
gentler versions. Each held-out person's first half of recorded time is SET-UP, the second half TEST.

How the model is changed:
  general   not at all
  full      experiment 19: every weight may move (300 steps)
  head      only the last layer may move
  anchored  every weight may move, but is pulled back towards the general model
  mix       average of the general and the fully retrained model's scores
  gated     the fully retrained model only if it catches more freezes than the general one on set-up
            data it wasn't trained on, otherwise the general model
How the alarm level is set:
  general   the level chosen on contest-validation people
  half      half way (in log-odds) between that and the level that suits this person's set-up data

Choosing between these looks ONLY at contest-validation people, each treated as a new person. The choice
and experiment 19's version are then scored on unseen people. All comparisons are at the same false-alarm
rate (about 80 an hour), so no version can look better just by buzzing more.

    python scripts/personal_gentle_exp29.py --data data/processed --runs outputs/detect_v1_s{0..2} --out outputs/exp29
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from freezeguard.datasets import load  # noqa: E402
from freezeguard.metrics import detection_event_metrics, pick_detection_threshold  # noqa: E402
from freezeguard.models import build_model  # noqa: E402
from freezeguard.train import Windows, balanced_sampler, score_windows  # noqa: E402
from freezeguard.windows import WindowSpec, fog_onsets, recordings_from  # noqa: E402
from personal_exp19 import split_person  # noqa: E402

BUDGET = 80
SPEC = WindowSpec(win_s=2.0)
CHANGES = ("general", "head", "anchored", "mix", "gated", "full")  # simplest / safest first
LEVELS = ("general", "half")


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def n_freezes(recs) -> int:
    return sum(len(fog_onsets(r)) for r in recs)


def tune(model, recs, how: str, steps=300, batch=128, lr=3e-4, anchor=1.0, seed=0, device="cpu"):
    """Retrain on one person. BatchNorm statistics stay fixed. Returns None without any freezing."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = Windows(recs, SPEC, augment="domain", task="detect")
    if not 0 < ds.y.sum() < len(ds.y):
        return None
    m = copy.deepcopy(model).to(device).train()
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.eval()
    if how == "head":
        for name, p in m.named_parameters():
            p.requires_grad = name.startswith("head")
    free = [p for p in m.parameters() if p.requires_grad]
    start = [p.detach().clone() for p in free]
    # plain Adam for "anchored": weight decay would pull towards zero instead of the general model
    opt = torch.optim.AdamW(free, lr=lr, weight_decay=0.0 if how == "anchored" else 0.01)
    lossf = torch.nn.BCEWithLogitsLoss()
    for x, y in torch.utils.data.DataLoader(ds, batch_size=batch, sampler=balanced_sampler(ds.y, steps * batch, seed=seed)):
        loss = lossf(m(x.to(device)), y.to(device))
        if how == "anchored":
            loss = loss + anchor * sum(((p - q) ** 2).sum() for p, q in zip(free, start))
        opt.zero_grad()
        loss.backward()
        opt.step()
    for p in m.parameters():
        p.requires_grad = True
    return m.cpu().eval()


def own_level(streams, general: float) -> float:
    """Alarm level (log-odds) that suits these streams; the general one if they hold no freezes."""
    if sum(len(s["all_onsets_s"]) for s in streams) == 0:
        return general
    return float(logit(pick_detection_threshold(streams, BUDGET)["threshold"]))


def with_scores(streams, scores):
    return [{**s, "scores": p} for s, p in zip(streams, scores)]


def person_versions(model, recs, general: float, steps: int, device: str) -> dict | None:
    """{(change, level): test streams, scores = log-odds above the alarm level}, or None if unusable."""
    setup, test = split_person(recs)
    if not setup or not test or n_freezes(setup) == 0 or n_freezes(test) == 0:
        return None
    fit_part, check = split_person(setup)
    if not fit_part or not check:
        fit_part, check = setup, []
    nets = {"general": model}
    for how in ("full", "head", "anchored"):
        nets[how] = tune(model, fit_part, how, steps, device=device) or model
    sc = {part: {k: score_windows(n, rs, SPEC, "cpu") for k, n in nets.items()} for part, rs in (("test", test), ("check", check))}
    for part in sc.values():
        part["mix"] = with_scores(part["general"], [(a["scores"] + b["scores"]) / 2 for a, b in zip(part["general"], part["full"])])
    use_full = False
    if check and n_freezes(check):
        caught = {k: pick_detection_threshold(sc["check"][k], BUDGET)["within_2s"] for k in ("general", "full")}
        use_full = caught["full"] > caught["general"]
    for part in sc.values():
        part["gated"] = part["full" if use_full else "general"]
    out = {}
    for how in CHANGES:
        own = own_level(sc["check"][how], general) if check else general
        for level in LEVELS:
            cut = general if level == "general" else (general + own) / 2
            out[how, level] = with_scores(sc["test"][how], [logit(s["scores"]) - cut for s in sc["test"][how]])
    return out


def counts(streams, thr) -> list[float]:
    m, h = detection_event_metrics(streams, thr), sum(s["quiet_h"] for s in streams)
    n, long = m["freezes"], m["long_freezes"]
    return [n, m["within_2s"] * n if n else 0.0, long, m["long_within_2s"] * long if long else 0.0, m["false_alarms_per_hour"] * h if h else 0.0, h]


def score_version(people: dict, version) -> dict:
    """Pool everyone, pick the one shift that gives about BUDGET false alarms an hour, count per person."""
    streams = {p: v[version] for p, v in people.items()}
    m = pick_detection_threshold([s for v in streams.values() for s in v], BUDGET)
    per = np.array([counts(v, m["threshold"]) for v in streams.values()])
    t = per.sum(0)
    return {"caught_2s": t[1] / t[0], "long_caught_2s": t[3] / max(t[2], 1), "fa_per_h": t[4] / t[5], "freezes": int(t[0]),
            "people": len(per), "per_person": per}


def boot_diff(a, b, n=5000):
    """95% range of caught_2s(b) - caught_2s(a), resampling people; a, b: per-person tables averaged over runs."""
    i = np.random.default_rng(0).integers(0, len(a), (n, len(a)))
    d = b[i][:, :, 1].sum(1) / b[i][:, :, 0].sum(1) - a[i][:, :, 1].sum(1) / a[i][:, :, 0].sum(1)
    return np.quantile(d, [0.025, 0.975])


def choose(table: pd.DataFrame, tie=0.01) -> tuple[str, str]:
    """Best mean caught_2s on validation people; anything within `tie` counts as equal, and the first
    (simplest) in CHANGES x LEVELS order wins."""
    mean = table.groupby(["change", "level"])["caught_2s"].mean()
    ok = [v for v in ((c, l) for c in CHANGES for l in LEVELS) if mean[v] >= mean.max() - tie]
    return ok[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="detector training runs (same person split)")
    ap.add_argument("--out", type=Path, default=Path("outputs/exp29"))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-people", type=int, default=0, help="smoke test: limit people per set")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    samples, recs = load("contest", args.data)
    recs = recs[recs["dataset"] != "contest_notype"]
    samples = samples[samples["recording_id"].isin(set(recs["recording_id"]))]
    split = json.loads((args.runs[0] / "results.json").read_text())["split"]
    contest = [r for r in recordings_from(samples, recs) if r.subject_id not in set(split["train"])]
    del samples
    sets = {"validation": [r for r in contest if r.subject_id in set(split["val"])],
            "Contest (unseen people)": [r for r in contest if r.subject_id in set(split["test"])],
            "FoG-STAR": recordings_from(*load("fogstar", args.data)), "Daphnet": recordings_from(*load("daphnet", args.data))}
    models = []
    for run in args.runs:
        res = json.loads((run / "results.json").read_text())
        assert res["split"] == split, "runs must share the person split"
        m = build_model("my_cnn")
        m.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
        m.eval()
        level = float(logit(pick_detection_threshold(score_windows(m, sets["validation"], SPEC, "cpu"), BUDGET)["threshold"]))
        models.append((run.name, m, level))

    def versions_for(name):
        by: dict[str, list] = {}
        for r in sets[name]:
            by.setdefault(r.subject_id, []).append(r)
        ids = [p for p, rs in by.items() if n_freezes(rs)][: args.max_people or None]
        out = []
        for run, m, level in models:
            got = {p: person_versions(m, by[p], level, args.steps, args.device) for p in ids}
            out.append((run, {p: v for p, v in got.items() if v}))
            print(f"{run} {name}: {len(out[-1][1])} people", flush=True)
        return out

    rows = []
    for run, people in versions_for("validation"):
        for c in CHANGES:
            for lv in LEVELS:
                rows.append({"run": run, "change": c, "level": lv, **{k: v for k, v in score_version(people, (c, lv)).items() if k != "per_person"}})
    val = pd.DataFrame(rows)
    val.to_csv(args.out / "validation.csv", index=False)
    win = choose(val)
    print("\nVALIDATION PEOPLE (used to choose)\n" + val.groupby(["change", "level"])[["caught_2s", "long_caught_2s", "fa_per_h"]].mean().round(3).to_string())
    print("\nchosen on validation only:", win)

    rows = []
    report = list(dict.fromkeys([("general", "general"), win, ("full", "general")]))
    for name in list(sets)[1:]:
        per = {v: [] for v in report}
        for run, people in versions_for(name):
            for v in report:
                s = score_version(people, v)
                per[v].append(s.pop("per_person"))
                rows.append({"set": name, "run": run, "change": v[0], "level": v[1], "chosen": v == win, **s})
        for v in report[1:]:
            lo, hi = boot_diff(np.mean(per[report[0]], 0), np.mean(per[v], 0))
            for r in rows:
                if r["set"] == name and (r["change"], r["level"]) == v:
                    r["gain_lo95"], r["gain_hi95"] = lo, hi
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "exp29.csv", index=False)
    print("\nUNSEEN PEOPLE\n" + df.groupby(["set", "change", "level"]).mean(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    main()
