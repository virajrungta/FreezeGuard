"""Experiment 27: does a different kind of model predict freezes better?

Same data (contest lower-back accelerometer, split-seed 0), same labels and same scoring for
every model, so only the model changes. Models, from the research (see Model Notes):

  cnn4        CNN v1 on the last 4 s (our model so far, the baseline)
  cnngru16    CNN front end + GRU over 16 s of history ("CNN-LSTM with stacked past windows")
  tf16        small Transformer on 16 s, cut into 0.5 s patches (PatchTST-style)
  tf16_ssl    the same Transformer, first pretrained self-supervised: hide 40% of the patches
              and learn to fill them in, on unlabelled training-people data (masked modelling,
              as in FM-FoG / PatchTST). Then fine-tuned.
  *_mt        multi-task: instead of one yes/no, predict four things at once - freezing now,
              a freeze starts in 0-2 s, in 2-5 s, in 5-10 s. Shared learning across horizons
              ("a different dynamic"). The 2-5 s head is the prediction score.

Prediction target (scored for every model): a freeze starts 2-5 s from now, at moments the
person is not freezing (nothing in the last second) and no freeze starts in the next 2 s.
Earlier freezes may be inside the 16 s context (the model can use bursts, like experiment 20).
All models use the experiment-18 "domain" augmentation (strength, per-axis gain, tilt, noise).

Scoring on unseen contest people, FoG-STAR and Daphnet: window AUROC (all moments, while
moving, and "calm" = no freeze in the 60 s before), and event sensitivity / precision at
~80 false alarms an hour (threshold picked on contest-validation people) vs random buzzing.

    python scripts/models_exp27.py --data data/processed --models cnn4 tf16 --seeds 0 1 2 --out outputs/exp27
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezeguard import TARGET_HZ  # noqa: E402
from freezeguard.datasets import load  # noqa: E402
from freezeguard.metrics import event_metrics, pick_threshold, quiet_hours  # noqa: E402
from freezeguard.my_cnn import MyCNN  # noqa: E402
from freezeguard.windows import fog_onsets, recordings_from, split_subjects  # noqa: E402

FS = TARGET_HZ
CTX = 16 * FS
HOP = FS // 2
HEADS = ["now", "in_0_2", "in_2_5", "in_5_10"]
PRED = HEADS.index("in_2_5")
BUDGET = 80.0


# ------------------------------------------------------------------ labels
def rec_targets(r):
    """Per 0.5 s step (window end e): targets [4], masks [4], plus scoring flags."""
    n = r.x.shape[1]
    ends = np.arange(CTX, n + 1, HOP)
    cf = np.r_[0, np.cumsum(r.fog, dtype=np.int64)]
    ci = np.r_[0, np.cumsum(~r.valid, dtype=np.int64)]
    S = lambda c, a, b: c[np.clip(b, 0, n)] - c[np.clip(a, 0, n)]  # noqa: E731
    ctx_ok = S(ci, ends - CTX, ends) == 0
    now = S(cf, ends - FS, ends) >= FS / 2
    recent = S(cf, ends - FS, ends) > 0           # any freezing in the last second
    recent_half = S(cf, ends - FS // 2, ends) > 0
    on = fog_onsets(r)
    nxt = np.r_[on, np.iinfo(np.int64).max][np.searchsorted(on, ends, side="left")]
    d = (nxt - ends) / FS                          # seconds to next onset (inf if none)
    ahead_ok = lambda s: (ends + int(s * FS) <= n) & (S(ci, ends, ends + int(s * FS)) == 0)  # noqa: E731
    T = np.stack([now, (d >= 0) & (d < 2), (d >= 2) & (d < 5), (d >= 5) & (d < 10)], 1).astype(np.float32)
    free = ~recent
    M = np.stack([ctx_ok,
                  ctx_ok & free & ahead_ok(2),
                  ctx_ok & free & ahead_ok(5) & ~((d >= 0) & (d < 2)),
                  ctx_ok & free & ahead_ok(10) & ~((d >= 0) & (d < 5))], 1).astype(np.float32)
    calm = S(cf, ends - 60 * FS, ends) == 0
    # moving: summed per-axis spread over the last 10 s (cumulative sums, fast)
    c1 = np.c_[np.zeros((3, 1)), np.cumsum(r.x, 1, dtype=np.float64)]
    c2 = np.c_[np.zeros((3, 1)), np.cumsum(r.x.astype(np.float64) ** 2, 1)]
    a = np.maximum(ends - 10 * FS, 0)
    cnt = (ends - a)[None]
    mu = (c1[:, ends] - c1[:, a]) / cnt
    sd = np.sqrt(np.maximum((c2[:, ends] - c2[:, a]) / cnt - mu ** 2, 0)).sum(0)
    return ends, T, M, {"usable": ctx_ok & ~recent_half, "calm": calm, "moving": sd >= 0.08,
                        "times_s": ends / FS, "onsets_s": on / FS, "all_onsets_s": on / FS,
                        "quiet_h": quiet_hours(r.fog, r.valid)}


# ------------------------------------------------------------------ models
def prep(x):
    """[B,3,T] -> [B,4,T]: remove the mean, add |a|."""
    x = x - x.mean(dim=2, keepdim=True)
    return torch.cat([x, torch.sqrt((x * x).sum(1, keepdim=True) + 1e-8)], 1)


class CNN4(nn.Module):
    def __init__(self, n_out):
        super().__init__()
        self.net = MyCNN()
        self.net.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_out))

    def forward(self, x):  # uses only the last 4 s
        h = self.net.features(x[:, :, -4 * FS:])
        return self.net.head(torch.cat([h.mean(2), h.amax(2)], 1))


def conv(ci, co, k, s=1):
    return nn.Sequential(nn.Conv1d(ci, co, k, s, k // 2, bias=False), nn.BatchNorm1d(co), nn.ReLU())


class CNNGRU(nn.Module):
    def __init__(self, n_out):
        super().__init__()
        self.front = nn.Sequential(conv(4, 32, 15), nn.MaxPool1d(2), conv(32, 48, 7, 2), conv(48, 64, 5, 2),
                                   conv(64, 64, 5, 2))  # 1024 samples -> 64 steps of 0.25 s
        self.gru = nn.GRU(64, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, n_out))

    def forward(self, x):
        h = self.front(prep(x)).transpose(1, 2)
        out, _ = self.gru(h)
        return self.head(out[:, -1])


class TF(nn.Module):
    """Patch Transformer: 0.5 s patches (32 samples x 4 channels), CLS token."""
    P = 32

    def __init__(self, n_out, d=96, layers=4, heads=4):
        super().__init__()
        n = CTX // self.P
        self.embed = nn.Linear(4 * self.P, d)
        self.pos = nn.Parameter(torch.randn(1, n + 1, d) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, n_out))
        self.recon = nn.Linear(d, 4 * self.P)  # for self-supervised pretraining

    def patches(self, x):
        z = prep(x)  # [B,4,T]
        B = z.shape[0]
        return z.reshape(B, 4, -1, self.P).permute(0, 2, 1, 3).reshape(B, -1, 4 * self.P)  # [B,n,4P]

    def encode(self, p, mask=None):
        h = self.embed(p)
        if mask is not None:
            h = torch.where(mask[..., None], self.mask_tok.expand_as(h), h)
        h = torch.cat([self.cls.expand(h.shape[0], -1, -1), h], 1) + self.pos
        return self.norm(self.enc(h))

    def forward(self, x):
        return self.head(self.encode(self.patches(x))[:, 0])

    def ssl_loss(self, x, ratio=0.4):
        p = self.patches(x)
        p = (p - p.mean((1, 2), keepdim=True)) / (p.std((1, 2), keepdim=True) + 1e-6)
        mask = torch.rand(p.shape[:2], device=p.device) < ratio
        h = self.encode(p, mask)[:, 1:]
        return ((self.recon(h) - p) ** 2).mean(-1)[mask].mean()


def build(name, n_out):
    base = name.replace("_mt", "").replace("_ssl", "")
    return {"cnn4": CNN4, "cnngru16": CNNGRU, "tf16": TF}[base](n_out)


# ------------------------------------------------------------------ data
class Bank:
    """All recordings of one set, with targets on the 0.5 s grid."""

    def __init__(self, recs):
        self.recs, self.items = [], []
        for r in recs:
            if r.x.shape[1] < CTX:
                continue
            ends, T, M, info = rec_targets(r)
            k = len(self.recs)
            self.recs.append((r, ends, T, M, info))
            self.items += [(k, i) for i in range(len(ends))]
        self.items = np.asarray(self.items)

    def batch(self, idx):
        X = np.stack([self.recs[k][0].x[:, e - CTX: e] for k, i in self.items[idx]
                      for e in [self.recs[k][1][i]]])
        T = np.stack([self.recs[k][2][i] for k, i in self.items[idx]])
        M = np.stack([self.recs[k][3][i] for k, i in self.items[idx]])
        return torch.from_numpy(X.astype(np.float32)), torch.from_numpy(T), torch.from_numpy(M)


def augment(x):
    """Experiment-18 'domain' augmentation, on the GPU."""
    B, dev = x.shape[0], x.device
    g = torch.exp(torch.empty(B, 1, 1, device=dev).uniform_(math.log(0.6), math.log(1.6)))
    ax = torch.empty(B, 3, 1, device=dev).uniform_(0.8, 1.25)
    ang = torch.empty(B, device=dev).uniform_(0, math.radians(15))
    k = torch.nn.functional.normalize(torch.randn(B, 3, device=dev), dim=1)
    K = torch.zeros(B, 3, 3, device=dev)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K = K - K.transpose(1, 2)
    R = torch.eye(3, device=dev) + torch.sin(ang)[:, None, None] * K + (1 - torch.cos(ang))[:, None, None] * K @ K
    m = x.mean(2, keepdim=True)
    y = R @ ((x - m) * g * ax) + R @ m
    return y + 0.01 * torch.randn_like(y)


@torch.no_grad()
def score_bank(model, bank, dev, bs=1024):
    model.eval()
    out = []
    for k, (r, ends, T, M, info) in enumerate(bank.recs):
        P = []
        for i in range(0, len(ends), bs):
            X = np.stack([r.x[:, e - CTX: e] for e in ends[i: i + bs]]).astype(np.float32)
            P.append(torch.sigmoid(model(torch.from_numpy(X).to(dev))).cpu().numpy())
        P = np.concatenate(P)
        out.append({**info, "P": P, "T": T, "M": M})
    return out


def summarize(streams, thr=None):
    m = np.concatenate([s["M"][:, PRED] > 0 for s in streams])
    y = np.concatenate([s["T"][:, PRED] for s in streams])[m] > 0
    p = np.concatenate([s["P"][:, PRED] for s in streams])[m]
    mov = np.concatenate([s["moving"] for s in streams])[m]
    calm = np.concatenate([s["calm"] for s in streams])[m]
    auc = lambda yy, pp: roc_auc_score(yy, pp) if 0 < yy.sum() < len(yy) else float("nan")  # noqa: E731
    res = {"auroc": auc(y, p), "auroc_moving": auc(y[mov], p[mov]), "auroc_calm": auc(y[calm], p[calm]),
           "pos": int(y.sum()), "n": int(m.sum())}
    if thr is not None:
        st = [{**s, "scores": s["P"][:, PRED]} for s in streams]
        e = event_metrics(st, thr, 2.0, 5.0)
        res.update({"sensitivity": e["sensitivity"], "precision": e["precision"], "fa_per_h": e["false_alarms_per_hour"],
                    "random_sensitivity": 1 - math.exp(-e["false_alarms_per_hour"] * 3 / 3600)})
    return res


# ------------------------------------------------------------------ training
def train(name, seed, banks, dev, args, pre_state=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mt = name.endswith("_mt")
    model = build(name, 4 if mt else 1).to(dev)
    if pre_state is not None:
        model.load_state_dict({k: v for k, v in pre_state.items() if not k.startswith("head")}, strict=False)
    tr = banks["train"]
    T_all = np.stack([tr.recs[k][2][i] for k, i in tr.items])
    M_all = np.stack([tr.recs[k][3][i] for k, i in tr.items])
    pos = np.flatnonzero((T_all[:, PRED] > 0) & (M_all[:, PRED] > 0))
    print(f"  train: {len(pos)} pre-freeze windows of {len(T_all)}", flush=True)
    neg = np.flatnonzero(~((T_all[:, PRED] > 0) & (M_all[:, PRED] > 0)) & (M_all.max(1) > 0))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * args.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    best, best_state, hist, bad = -1, None, [], 0
    for ep in range(args.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for _ in range(args.steps_per_epoch):
            idx = np.r_[rng.choice(pos, args.batch // 4), rng.choice(neg, args.batch - args.batch // 4)]
            X, T, M = (t.to(dev, non_blocking=True) for t in tr.batch(idx))
            out = model(augment(X))
            if mt:
                loss = (bce(out, T) * M).sum() / M.sum().clamp_min(1)
            else:
                loss = (bce(out[:, 0], T[:, PRED]) * M[:, PRED]).sum() / M[:, PRED].sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        v = summarize(score_bank(Wrap(model, mt), banks["val"], dev))["auroc"]
        hist.append({"epoch": ep + 1, "loss": tot / args.steps_per_epoch, "val_auroc": v})
        print(f"  {name} s{seed} ep{ep + 1} loss {hist[-1]['loss']:.4f} val AUROC {v:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if v > best:
            best, best_state, bad = v, {k: t.detach().clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    return Wrap(model, mt), hist


class Wrap(nn.Module):
    """Makes every model return 4 columns (single-output models fill the 2-5 s slot)."""

    def __init__(self, m, mt):
        super().__init__()
        self.m, self.mt = m, mt

    def forward(self, x):
        o = self.m(x)
        if self.mt:
            return o
        z = torch.full((o.shape[0], 4), -20.0, device=o.device)
        z[:, PRED] = o[:, 0]
        return z


def pretrain(banks, dev, args):
    """Masked-patch pretraining of the Transformer on training-people data (labels unused)."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = TF(1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    tr = banks["train"]
    steps = args.ssl_steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps)
    for s in range(steps):
        X, _, _ = tr.batch(rng.integers(0, len(tr.items), args.batch))
        loss = model.ssl_loss(augment(X.to(dev)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if s % 500 == 0:
            print(f"  pretrain step {s} loss {loss.item():.4f}", flush=True)
    return model.state_dict()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=["cnn4", "cnngru16", "tf16", "tf16_ssl", "tf16_mt", "tf16_ssl_mt"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps-per-epoch", type=int, default=300)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--ssl-steps", type=int, default=6000)
    ap.add_argument("--max-recs", type=int, default=0, help="smoke test: limit recordings per set")
    ap.add_argument("--out", type=Path, default=Path("outputs/exp27"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(__import__("os").environ.get("FG_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))

    samples, recs = load("contest", args.data)
    recs = recs[recs["dataset"] != "contest_notype"]
    samples = samples[samples["recording_id"].isin(set(recs["recording_id"]))]
    split = split_subjects(recs, seed=0)
    contest = recordings_from(samples, recs)
    del samples
    sets = {k: [r for r in contest if r.subject_id in set(v)] for k, v in split.items()}
    sets["FoG-STAR"] = recordings_from(*load("fogstar", args.data))
    sets["Daphnet"] = recordings_from(*load("daphnet", args.data))
    if args.max_recs:
        sets = {k: v[: args.max_recs] for k, v in sets.items()}
    banks = {k: Bank(v) for k, v in sets.items()}
    print({k: (len(b.recs), len(b.items)) for k, b in banks.items()}, dev, flush=True)

    pre = pretrain(banks, dev, args) if any("_ssl" in m for m in args.models) else None
    rows, hists = [], {}
    for name in args.models:
        for seed in args.seeds:
            model, hist = train(name, seed, banks, dev, args, pre if "_ssl" in name else None)
            hists[f"{name}_s{seed}"] = hist
            st = {k: score_bank(model, b, dev) for k, b in banks.items() if k != "train"}
            thr = pick_threshold([{**s, "scores": s["P"][:, PRED]} for s in st["val"]], 2.0, 5.0, BUDGET)["threshold"]
            for k, s in st.items():
                rows.append({"model": name, "seed": seed, "set": {"test": "Contest (unseen people)"}.get(k, k),
                             "params": sum(p.numel() for p in model.parameters()), **summarize(s, thr)})
            pd.DataFrame(rows).to_csv(args.out / "exp27.csv", index=False)
            (args.out / "history.json").write_text(json.dumps(hists))
            print(pd.DataFrame(rows).tail(4).round(3).to_string(), flush=True)
    df = pd.DataFrame(rows)
    print(df.groupby(["set", "model"])[["auroc", "auroc_moving", "auroc_calm", "sensitivity", "random_sensitivity",
                                        "precision", "fa_per_h"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
