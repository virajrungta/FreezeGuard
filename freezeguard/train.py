"""Train and evaluate the baseline FoG predictor.

    python -m freezeguard.train                 # defaults below
    python -m freezeguard.train --epochs 3 --out outputs/quick

Splits:
  * contest data (tDCS FoG + DeFOG): split BY SUBJECT into train / val / test
  * FoG-STAR and Daphnet: never trained on. They're the "unseen dataset" tests.
The alarm threshold is chosen on contest-val (at <= 2 false alarms/hour) and then
applied unchanged to every test set.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

from . import TARGET_HZ
from .datasets import load
from .metrics import (detection_event_metrics, event_metrics, pick_detection_threshold, pick_threshold, quiet_hours,
                      window_metrics)
from .models import MODEL_NAMES, build_model, freeze_index, n_params
from .paths import processed_dir
from .windows import (Recording, WindowSpec, fog_onsets, label_detect_windows, label_windows, recordings_from,
                      split_subjects, stream_windows)


def _random_rotation(max_deg: float) -> np.ndarray:
    """Rotation by a random angle up to max_deg about a random axis (Rodrigues' formula)."""
    k = np.random.normal(size=3)
    k /= np.linalg.norm(k)
    a = np.deg2rad(np.random.uniform(0, max_deg))
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class Windows(Dataset):
    def __init__(self, recs: list[Recording], spec: WindowSpec, augment: str = "none", task: str = "predict"):
        """augment: "none", "basic" (axis sign flips, +-10% scaling), "strong" (basic plus a
        random shift of up to 0.25 s, per-axis scaling and a little sensor noise) or "domain"
        (strong, but with signal strength varied 0.6-1.6x, per-axis 0.8-1.25x and the sensor
        tilted up to 15 degrees, so the model sees belts and people unlike the contest data)."""
        self.recs, self.spec, self.augment = recs, spec, augment
        labeller = label_detect_windows if task == "detect" else label_windows
        idx, ys = [], []
        for i, r in enumerate(recs):
            ends, y = labeller(r, spec)
            idx.append(np.column_stack([np.full(len(ends), i), ends]))
            ys.append(y)
        self.index = np.concatenate(idx) if idx else np.zeros((0, 2), np.int64)
        self.y = np.concatenate(ys) if ys else np.zeros(0, np.int8)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, k: int):
        i, e = self.index[k]
        r = self.recs[i]
        if self.augment in ("strong", "domain"):
            # Shift the window by up to 0.25 s (16 samples), staying inside the recording.
            e = int(np.clip(e + np.random.randint(-16, 17), self.spec.win, r.x.shape[1]))
        x = r.x[:, e - self.spec.win : e].copy()
        if self.augment in ("basic", "strong", "domain"):
            # Horizontal axis signs differ between datasets/belt positions: randomise them.
            x[1:] *= np.random.choice([-1.0, 1.0], size=(2, 1)).astype(np.float32)
            x *= np.float32(np.random.uniform(0.9, 1.1))
        if self.augment == "domain":
            x = (_random_rotation(15.0) @ x).astype(np.float32)
            x *= np.float32(np.exp(np.random.uniform(np.log(0.6), np.log(1.6))))
            x *= np.exp(np.random.uniform(np.log(0.8), np.log(1.25), size=(3, 1))).astype(np.float32)
            x += np.random.normal(0, 0.01, size=x.shape).astype(np.float32)
        if self.augment == "strong":
            x *= np.random.uniform(0.9, 1.1, size=(3, 1)).astype(np.float32)
            x += np.random.normal(0, 0.01, size=x.shape).astype(np.float32)
        return torch.from_numpy(x), torch.tensor(float(self.y[k]))


def episode_weights(ds: "Windows") -> np.ndarray:
    """Weight windows by 1/sqrt(group size): positives grouped by freeze, negatives by person. One
    freeze of many minutes otherwise fills training, though it counts once when scoring."""
    ons = [fog_onsets(r) for r in ds.recs]
    subj = {s: k for k, s in enumerate(sorted({r.subject_id for r in ds.recs}))}
    g = np.array([(1, i, np.searchsorted(ons[i], e)) if y else (0, subj[ds.recs[i].subject_id], 0)
                  for (i, e), y in zip(ds.index, ds.y)])
    _, inv, n = np.unique(g, axis=0, return_inverse=True, return_counts=True)
    return 1 / np.sqrt(n[inv.ravel()])


def hard_negative_boost(ds: "Windows", factor: float, chunk: int = 20000) -> np.ndarray:
    """factor for non-freezing windows that tremble most (top quarter of the freeze index among moving
    ones), 1 for the rest: these caused the most false alarms on validation people."""
    fi, rms = np.empty(len(ds.y)), np.empty(len(ds.y))
    for a in range(0, len(ds.y), chunk):
        X = np.stack([ds.recs[i].x[:, e - ds.spec.win : e] for i, e in ds.index[a : a + chunk]])
        fi[a : a + chunk] = freeze_index(X)
        rms[a : a + chunk] = np.sqrt(((X - X.mean(2, keepdims=True)) ** 2).sum(1).mean(1))
    moving = (ds.y == 0) & (rms >= 0.05)
    return np.where(moving & (fi > np.quantile(fi[moving], 0.75)), factor, 1.0)


def dataset_share(base: np.ndarray, y: np.ndarray, extra: np.ndarray, share: float) -> np.ndarray:
    """Rescale weights so windows from extra datasets are `share` of what the model sees, separately
    for freezing and non-freezing windows (so freezing itself can't give the dataset away)."""
    w = np.asarray(base, float).copy()
    for c in (0, 1):
        a, b = (y == c) & extra, (y == c) & ~extra
        if a.any() and b.any():
            w[a] *= share / w[a].sum()
            w[b] *= (1 - share) / w[b].sum()
    return w


def balanced_sampler(y: np.ndarray, n_per_epoch: int, pos_frac: float = 0.25, seed: int = 0, base=None):
    """Each epoch: a fresh random subset with about pos_frac positives."""
    base = np.ones(len(y)) if base is None else np.asarray(base, float)
    pos = np.asarray(y) == 1
    w = np.where(pos, pos_frac * base / max(base[pos].sum(), 1e-12), (1 - pos_frac) * base / max(base[~pos].sum(), 1e-12))
    return torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), n_per_epoch,
                                                  replacement=True, generator=torch.Generator().manual_seed(seed))


def _freeze_lengths(fog: np.ndarray, onsets: np.ndarray) -> np.ndarray:
    """Length in samples of the freeze that starts at each onset."""
    f = np.asarray(fog, bool)
    ends = np.flatnonzero(np.diff(np.concatenate([f.astype(np.int8), [0]])) == -1) + 1
    return np.array([ends[ends > o].min() - o for o in onsets], dtype=float) if len(onsets) else np.zeros(0)


@torch.no_grad()
def score_windows(model, recs: list[Recording], spec: WindowSpec, device, batch: int = 2048) -> list[dict]:
    """Run the model on every hop of every recording, like the belt would."""
    model.eval()
    streams = []
    for r in recs:
        ends, valid = stream_windows(r, spec)
        if len(ends) == 0:
            continue
        cf = np.concatenate([[0], np.cumsum(r.fog)])
        in_fog = (cf[ends] - cf[ends - spec.win]) > 0
        fog_now = (cf[ends] - cf[ends - TARGET_HZ]) >= TARGET_HZ / 2  # last second mostly freezing
        X = np.stack([r.x[:, e - spec.win : e] for e in ends])
        scores = np.concatenate([
            torch.sigmoid(model(torch.from_numpy(X[i : i + batch]).to(device))).cpu().numpy()
            for i in range(0, len(X), batch)
        ])
        streams.append({
            "recording_id": r.recording_id,
            "times_s": ends / TARGET_HZ,
            "scores": scores,
            "fi": freeze_index(X),
            "usable": valid & ~in_fog,
            "valid": valid,
            "fog_now": fog_now,
            "fog_end": np.asarray(r.fog)[ends - 1],  # freezing at the instant the window ends
            "onsets_s": fog_onsets(r, spec.min_gap_s) / TARGET_HZ,  # freezes we try to warn about
            "all_onsets_s": fog_onsets(r) / TARGET_HZ,  # any freeze: an alarm before one isn't false
            "onset_durations_s": _freeze_lengths(r.fog, fog_onsets(r)) / TARGET_HZ,
            "quiet_h": quiet_hours(r.fog, r.valid),
        })
    return streams


def evaluate(name, model, recs, spec, device, threshold=None, fi_threshold=None, task="predict") -> tuple[dict, list[dict]]:
    ds = Windows(recs, spec, task=task)
    streams = score_windows(model, recs, spec, device)
    # window-level: look up the score for each labelled window
    lookup = {s["recording_id"]: s for s in streams}
    p, pfi = [], []
    for (i, e) in ds.index:
        s = lookup[recs[i].recording_id]
        k = (e - spec.win) // spec.hop
        p.append(s["scores"][k])
        pfi.append(s["fi"][k])
    res = {"set": name, "subjects": len({r.subject_id for r in recs}), "recordings": len(recs),
           "model_window": window_metrics(ds.y, np.array(p)),
           "freeze_index_window": window_metrics(ds.y, np.array(pfi))}
    if 0 < ds.y.sum() < len(ds.y):  # every freeze and person counts more equally than in plain AUPRC
        res["model_window"]["auprc_episode"] = float(average_precision_score(ds.y, p, sample_weight=episode_weights(ds)))
    if threshold is not None:
        fi_streams = [{**s, "scores": s["fi"]} for s in streams]
        if task == "detect":
            res["model_events"] = detection_event_metrics(streams, threshold)
            res["freeze_index_events"] = detection_event_metrics(fi_streams, fi_threshold)
        else:
            res["model_events"] = event_metrics(streams, threshold, spec.lead_min_s, spec.lead_max_s)
            res["freeze_index_events"] = event_metrics(fi_streams, fi_threshold, spec.lead_min_s, spec.lead_max_s)
    return res, streams


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=None, help="processed data folder")
    ap.add_argument("--out", type=Path, default=Path("outputs/baseline"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--windows-per-epoch", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=None,
                    help="seed for the person split only (default: same as --seed); fix it to vary only training")
    ap.add_argument("--win-s", type=float, default=4.0)
    ap.add_argument("--lead-min-s", type=float, default=2.0)
    ap.add_argument("--lead-max-s", type=float, default=5.0)
    ap.add_argument("--max-fa-per-hour", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--model", default="tinyfognet", choices=MODEL_NAMES, help="which network to train")
    ap.add_argument("--patience", type=int, default=0,
                    help="stop after this many epochs without a better val AUPRC (0 = never stop early)")
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=None, help="override the model's dropout")
    ap.add_argument("--augment", default="basic", choices=("none", "basic", "strong", "domain"))
    ap.add_argument("--tail-s", type=float, default=1.0, help="detection: see WindowSpec.tail_s (0.5 = react sooner)")
    ap.add_argument("--hard-negatives", type=float, default=1.0, help="show trembling-like non-freezing this many times more")
    ap.add_argument("--extra-data", nargs="*", default=[], choices=("fogstar", "daphnet"),
                    help="also train on ALL people of these datasets; they are then no longer unseen and aren't scored")
    ap.add_argument("--extra-share", type=float, default=0.25, help="share of training windows from --extra-data")
    ap.add_argument("--sampling", default="window", choices=("window", "episode"),
                    help="episode: long freezes and long recordings get less weight, in training and when "
                         "choosing the best epoch (see episode_weights)")
    ap.add_argument("--min-gap-s", type=float, default=0.0,
                    help="only predict freezes after this many freeze-free seconds (0 = all freezes)")
    ap.add_argument("--onset-only-s", type=float, default=0.0,
                    help="detection: only freezes that started within this many seconds count as positive")
    ap.add_argument("--task", default="predict", choices=("predict", "detect"),
                    help="detect = sanity check: is a freeze happening now? (window metrics only)")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(__import__("os").environ.get("FG_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    spec = WindowSpec(win_s=args.win_s, lead_min_s=args.lead_min_s, lead_max_s=args.lead_max_s, min_gap_s=args.min_gap_s,
                       onset_only_s=args.onset_only_s, tail_s=args.tail_s)
    data = args.data or processed_dir()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"device={device} data={data} out={args.out} spec={spec}")

    samples, recs = load("contest", data)
    # contest "notype" files only mark a sample or two per freeze (not its full extent), so
    # the rest of each freeze would be labelled "no freeze". Leave them out of labelled data.
    recs = recs[recs["dataset"] != "contest_notype"]
    samples = samples[samples["recording_id"].isin(set(recs["recording_id"]))]
    split = split_subjects(recs, seed=args.seed if args.split_seed is None else args.split_seed)
    contest = recordings_from(samples, recs)
    del samples
    by = {k: [r for r in contest if r.subject_id in set(v)] for k, v in split.items()}
    external = {}
    for name in ("fogstar", "daphnet"):
        try:
            s, r = load(name, data)
            external[name] = recordings_from(s, r)
        except FileNotFoundError:
            print(f"  ({name} not found in {data}; skipping)")

    extra = [r for name in args.extra_data for r in external.pop(name)]  # KeyError if missing: never skip silently
    train_ds = Windows(by["train"] + extra, spec, augment=args.augment, task=args.task)
    print(f"train: {len(train_ds):,} windows, {int(train_ds.y.sum()):,} positive, "
          f"{len(split['train'])} contest subjects + {len({r.subject_id for r in extra})} extra {args.extra_data}")
    base = episode_weights(train_ds) if args.sampling == "episode" else np.ones(len(train_ds))
    if args.hard_negatives != 1:
        boost = hard_negative_boost(train_ds, args.hard_negatives)
        print(f"hard negatives: {(boost > 1).sum():,} windows shown {args.hard_negatives:g}x as often")
        base = base * boost
    if extra:
        base = dataset_share(base, train_ds.y, train_ds.index[:, 0] >= len(by["train"]), args.extra_share)
    loader = DataLoader(train_ds, batch_size=args.batch, num_workers=args.workers,
                        sampler=balanced_sampler(train_ds.y, min(args.windows_per_epoch, len(train_ds) * 2), seed=args.seed,
                                                 base=base))

    model = build_model(args.model, dropout=args.dropout).to(device)
    print(f"model: {args.model}, {n_params(model):,} parameters (~{n_params(model) / 1024:.0f} KB as int8)")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(loader))
    lossf = torch.nn.BCEWithLogitsLoss()

    best, best_epoch, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = lossf(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(y)
        val, _ = evaluate("contest_val", model, by["val"], spec, device, task=args.task)
        auprc = val["model_window"].get("auprc_episode" if args.sampling == "episode" else "auprc", float("nan"))
        history.append({"epoch": epoch, "train_loss": total / len(loader.sampler), "val_auprc": auprc})
        print(f"epoch {epoch:2d}  loss {history[-1]['train_loss']:.4f}  val AUPRC {auprc:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if auprc > best:
            best, best_epoch = auprc, epoch
            torch.save(model.state_dict(), args.out / "model.pt")
        elif args.patience and epoch - best_epoch >= args.patience:
            print(f"early stop: no better val AUPRC since epoch {best_epoch}")
            break

    model.load_state_dict(torch.load(args.out / "model.pt", map_location=device))
    thr = fi_thr = None
    if args.task == "detect":
        _, val_streams = evaluate("contest_val", model, by["val"], spec, device, task="detect")
        thr = pick_detection_threshold(val_streams, args.max_fa_per_hour)["threshold"]
        fi_thr = pick_detection_threshold([{**s, "scores": s["fi"]} for s in val_streams], args.max_fa_per_hour)["threshold"]
    if args.task == "predict":
        _, val_streams = evaluate("contest_val", model, by["val"], spec, device)
        thr = pick_threshold(val_streams, spec.lead_min_s, spec.lead_max_s, args.max_fa_per_hour)["threshold"]
        fi_thr = pick_threshold([{**s, "scores": s["fi"]} for s in val_streams],
                                spec.lead_min_s, spec.lead_max_s, args.max_fa_per_hour)["threshold"]

    results = []
    for name, rs in [("contest_val", by["val"]), ("contest_test", by["test"]), *external.items()]:
        res, _ = evaluate(name, model, rs, spec, device, thr, fi_thr, task=args.task)
        results.append(res)

    rows = []
    for r in results:
        for who in ("model", "freeze_index"):
            w, e = r[f"{who}_window"], r.get(f"{who}_events", {})
            rows.append({"set": r["set"], "method": args.model if who == "model" else who, "subjects": r["subjects"],
                         "AUPRC": w.get("auprc"), "AUROC": w.get("auroc"), "prevalence": w.get("prevalence"),
                         "freezes": e.get("freezes"), "sensitivity": e.get("sensitivity"),
                         "any_warning": e.get("any_warning"), "median_lead_s": e.get("median_lead_s"),
                         "FA_per_hour": e.get("false_alarms_per_hour"),
                         "buzz_within_1s": e.get("within_1s"), "buzz_within_2s": e.get("within_2s"),
                         "median_delay_s": e.get("median_delay_s")})
    table = pd.DataFrame(rows)
    print("\n" + table.round(3).to_string(index=False))
    table.to_csv(args.out / "results.csv", index=False)
    (args.out / "results.json").write_text(json.dumps(
        {"config": {**vars(args), "data": str(data), "out": str(args.out), "spec": asdict(spec)},
         "split": split, "history": history, "best_epoch": best_epoch, "threshold": thr, "fi_threshold": fi_thr, "results": results},
        indent=2, default=str))
    print(f"\nsaved model and results to {args.out}")
    return table


if __name__ == "__main__":
    main()
