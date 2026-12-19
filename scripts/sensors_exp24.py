"""Experiments 24-25: does a different sensor give warning before a freeze?

The belt (lower-back accelerometer) can't predict freezes (experiments 1-16, 23). This script
asks whether other sensors worn at the same time can, on two public datasets (CC BY 4.0):

  fogstar      FoG-STAR (Zenodo 17838806): 22 people, IMUs on both ankles, lower back, wrist
               (accelerometer + gyroscope, 60 Hz -> resampled to 64 Hz)
  multimodal   Zhang et al. 2022, Scientific Data (Mendeley r8gmbtv7w2 v3): 12 people, OFF
               medication; IMUs on both shins, lower back, arm; skin conductance; 25-channel
               EEG; leg EMG. Shrunk on Kaggle by outputs/kaggle/nb_e24_convert.

Every 0.5 s, from the 4 s window just before (causal), hand-made features per channel:
log variance, log power at 0.5-3 / 3-8 / 8-16 Hz, freeze index, main step frequency, and
trends inside the window (last 2 s minus first 2 s). EEG: log band power (theta, alpha, beta,
gamma) per channel. Skin conductance and EMG: level, spread and trend.

Targets (only at moments the person is not freezing):
  predict   a freeze starts 2-5 s from now (the original FreezeGuard goal)
  detect    the last second is mostly freezing (sanity check that the features work)

Models: small boosted trees, leave-one-person-out (each person is scored by a model that never
saw them). Window AUROC pooled over people, with a 95% interval from resampling people.
Baselines: "movement only" (lower-back movement size) and the lower-back accelerometer.

    python scripts/sensors_exp24.py --dataset fogstar --data data/raw/fogstar_all_sensors.parquet
    python scripts/sensors_exp24.py --dataset multimodal --data data/raw/multimodal
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

FS = 64
WIN, HOP = 4 * FS, FS // 2
LEAD_MIN, LEAD_MAX = 2.0, 5.0
BANDS = {"lo": (0.5, 3), "mid": (3, 8), "hi": (8, 16)}
EEG_BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}


# ---------------------------------------------------------------- features
def motion_feats(W: np.ndarray, name: str) -> dict:
    """W: [n, ch, WIN] motion channels at 64 Hz."""
    Z = W - W.mean(axis=2, keepdims=True)
    f = np.fft.rfftfreq(WIN, 1 / FS)
    P = np.abs(np.fft.rfft(Z * np.hanning(WIN), axis=2)) ** 2
    half = WIN // 2
    Pa = np.abs(np.fft.rfft(Z[:, :, :half] * np.hanning(half), axis=2)) ** 2
    Pb = np.abs(np.fft.rfft(Z[:, :, half:] * np.hanning(half), axis=2)) ** 2
    fh = np.fft.rfftfreq(half, 1 / FS)
    lo, loh = (f >= 0.5) & (f < 3), (fh >= 0.5) & (fh < 3)
    out = {}
    for c in range(W.shape[1]):
        k = f"{name}{c}"
        out[f"{k}_logvar"] = np.log(Z[:, c].var(axis=1) + 1e-9)
        bp = {b: P[:, c, (f >= a) & (f < z)].sum(1) + 1e-9 for b, (a, z) in BANDS.items()}
        for b, v in bp.items():
            out[f"{k}_{b}"] = np.log(v)
        out[f"{k}_fi"] = np.log(bp["mid"] / bp["lo"])
        out[f"{k}_stepf"] = f[lo][P[:, c, lo].argmax(1)]
        out[f"{k}_trend_var"] = np.log(Z[:, c, half:].var(1) + 1e-9) - np.log(Z[:, c, :half].var(1) + 1e-9)
        out[f"{k}_trend_stepf"] = fh[loh][Pb[:, c, loh].argmax(1)] - fh[loh][Pa[:, c, loh].argmax(1)]
        mid_h = (fh >= 3) & (fh < 8)
        out[f"{k}_trend_fi"] = (np.log(Pb[:, c, mid_h].sum(1) + 1e-9) - np.log(Pb[:, c, loh].sum(1) + 1e-9)
                                - np.log(Pa[:, c, mid_h].sum(1) + 1e-9) + np.log(Pa[:, c, loh].sum(1) + 1e-9))
    return out


def slow_feats(W: np.ndarray, name: str) -> dict:
    """Slow signals (skin conductance, EMG envelope): level, spread, trend."""
    half = W.shape[2] // 2
    out = {}
    for c in range(W.shape[1]):
        x = W[:, c]
        out[f"{name}{c}_mean"] = x.mean(1)
        out[f"{name}{c}_sd"] = x.std(1)
        out[f"{name}{c}_trend"] = x[:, half:].mean(1) - x[:, :half].mean(1)
    return out


def eeg_feats(W: np.ndarray, fs: int, name: str = "eeg") -> dict:
    Z = W.astype(np.float32) - W.astype(np.float32).mean(axis=2, keepdims=True)
    f = np.fft.rfftfreq(Z.shape[2], 1 / fs)
    P = np.abs(np.fft.rfft(Z * np.hanning(Z.shape[2]), axis=2)) ** 2
    tot = P[:, :, (f >= 1) & (f < 45)].sum(2) + 1e-9
    out = {}
    for b, (a, z) in EEG_BANDS.items():
        rel = P[:, :, (f >= a) & (f < z)].sum(2) / tot  # relative band power per channel
        for c in range(Z.shape[1]):
            out[f"{name}{c}_{b}"] = np.log(rel[:, c] + 1e-9)
        out[f"{name}avg_{b}"] = np.log(rel.mean(1) + 1e-9)
    return out


# ---------------------------------------------------------------- labels
def onsets(fog: np.ndarray) -> np.ndarray:
    d = np.diff(np.r_[0, fog.astype(np.int8)])
    return np.flatnonzero(d == 1)


def labels(fog: np.ndarray, ends: np.ndarray) -> dict:
    on = onsets(fog) / FS
    t = ends / FS
    padded = np.r_[on, np.inf]
    j = np.searchsorted(on, t + LEAD_MIN)
    cf = np.r_[0, np.cumsum(fog)]
    freezing_now = (cf[ends] - cf[ends - FS // 2]) > 0
    return {"predict": padded[j] <= t + LEAD_MAX, "detect": (cf[ends] - cf[ends - FS]) >= FS / 2,
            "freezing_now": freezing_now}


# ---------------------------------------------------------------- datasets
def resample_to_64(t_s: np.ndarray, X: np.ndarray) -> np.ndarray:
    grid = np.arange(t_s[0], t_s[-1], 1 / FS)
    return grid, np.stack([np.interp(grid, t_s, X[:, i]) for i in range(X.shape[1])], 1)


def fogstar_windows(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    groups = {"back": "back_acc", "ankles": "ankle._acc", "ankles_gyro": "ankle._gyro", "wrist": "wrist_(acc|gyro)"}
    rows = []
    for (subj, sess, task), g in df.groupby(["subjectID", "sessionID", "taskID"]):
        g = g.sort_values("timestamp")
        t = g["timestamp"].to_numpy(np.float64)
        if t[-1] > 1e4:  # milliseconds
            t = t / 1000
        cols = [c for c in g.columns if c.endswith(("_x", "_y", "_z"))]
        grid, X = resample_to_64(t, g[cols].to_numpy(np.float64))
        fog = np.interp(grid, t, g["fog"].to_numpy(float)) >= 0.5
        act = np.interp(grid, t, g["activity"].to_numpy(float)).round()
        ends = np.arange(WIN, len(grid) + 1, HOP)
        if len(ends) == 0:
            continue
        lab = labels(fog, ends)
        feats = {}
        for gname, pat in groups.items():
            idx = [i for i, c in enumerate(cols) if pd.Series([c]).str.match(pat).iloc[0]]
            Wn = np.stack([X[e - WIN: e, idx].T for e in ends])
            feats.update(motion_feats(Wn, gname))
        rows.append(pd.DataFrame({"subject": subj, "rec": f"{subj}_{sess}_{task}", "t": ends / FS,
                                  "activity": act[ends - 1], **lab, **feats}))
    return pd.concat(rows, ignore_index=True)


def multimodal_windows(folder: Path) -> pd.DataFrame:
    idx = pd.read_csv(folder / "index.csv")
    rows = []
    for r in idx.itertuples():
        z = np.load(folder / r.file)
        imu, fog = z["imu"].astype(np.float64), z["fog"].astype(bool)
        exg, eeg = z["exg_env"].astype(np.float64), z["eeg"]
        n = min(len(imu), len(fog), len(exg))
        ends = np.arange(WIN, n + 1, HOP)
        if len(ends) == 0:
            continue
        lab = labels(fog[:n], ends)
        feats = {}
        # IMU k: columns 7k..7k+2 acc, 7k+3..7k+5 gyro, 7k+6 NC (or skin conductance on the arm IMU)
        # one shin per person: the left if worn, else the right
        shin_k = 0 if r.imu1_present else (1 if r.imu2_present else None)
        for k, nm in [(shin_k, "shin"), (2, "waist"), (3, "arm")]:
            if k is None or not getattr(r, f"imu{k + 1}_present"):
                continue
            acc = np.stack([imu[e - WIN: e, 7 * k: 7 * k + 3].T for e in ends])
            gyr = np.stack([imu[e - WIN: e, 7 * k + 3: 7 * k + 6].T for e in ends])
            feats.update(motion_feats(acc, f"{nm}_acc"))
            feats.update(motion_feats(gyr, f"{nm}_gyro"))
            if nm == "arm":
                feats.update(slow_feats(np.stack([imu[e - WIN: e, 7 * k + 6][None] for e in ends]), "sc"))
        # channel order differs per person (EMG1, EMG2, eye channel, EMG3, EMG4); use the mean muscle envelope
        emg = exg[:, [0, 1, 3, 4]].mean(1)
        feats.update(slow_feats(np.stack([emg[e - WIN: e][None] for e in ends]), "emg"))
        e128 = ends * 2
        ok = e128 <= len(eeg)
        E = np.stack([eeg[e - 2 * WIN: e].T if e <= len(eeg) else np.zeros((eeg.shape[1], 2 * WIN), eeg.dtype)
                      for e in e128])
        ef = eeg_feats(E, 128)
        for k in ef:
            ef[k] = np.where(ok, ef[k], np.nan)
        feats.update(ef)
        rows.append(pd.DataFrame({"subject": r.subject, "rec": r.file, "t": ends / FS, **lab, **feats}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- evaluation
def loso_scores(df: pd.DataFrame, cols: list[str], target: str) -> np.ndarray:
    p = np.full(len(df), np.nan)
    X, y = df[cols].to_numpy(np.float32), df[target].to_numpy(bool)
    for s in df.subject.unique():
        te = (df.subject == s).to_numpy()
        tr = ~te
        if y[tr].sum() < 20:
            continue
        m = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=100,
                                           class_weight="balanced", random_state=0).fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def boot_auc(df, y, scores: dict, n=1000, seed=0):
    """Pooled AUROC with 95% intervals, resampling people; also paired differences vs 'back'."""
    rng = np.random.default_rng(seed)
    subj = df.subject.to_numpy()
    people = np.unique(subj)
    rows_of = {s: np.flatnonzero(subj == s) for s in people}
    res = {k: [] for k in scores}
    for _ in range(n):
        take = np.concatenate([rows_of[s] for s in rng.choice(people, len(people))])
        yy = y[take]
        if yy.all() or not yy.any():
            continue
        for k, p in scores.items():
            ok = ~np.isnan(p[take])
            if not (0 < yy[ok].sum() < ok.sum()):
                continue
            res[k].append(roc_auc_score(yy[ok], p[take][ok]))
    return {k: np.asarray(v) for k, v in res.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["fogstar", "multimodal"], required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only-wearers", choices=["waist", "arm"], default=None,
                    help="multimodal: keep only people who wore this IMU (arm = also skin conductance), so every "
                         "sensor is compared on the same people")
    args = ap.parse_args(argv)
    out = args.out or Path(f"outputs/exp24_{args.dataset}")
    out.mkdir(parents=True, exist_ok=True)

    df = fogstar_windows(args.data) if args.dataset == "fogstar" else multimodal_windows(args.data)
    if args.only_wearers:
        keep = df.groupby("subject")[f"{args.only_wearers}_acc0_logvar"].apply(lambda v: v.notna().mean() > 0.9)
        df = df[df.subject.isin(keep[keep].index)]
    all_df = df.reset_index(drop=True)
    df = df[~df.freezing_now].reset_index(drop=True)  # prediction: only moments the person isn't freezing
    print(len(df), "windows,", df.subject.nunique(), "people,", int(df.predict.sum()), "pre-freeze windows", flush=True)
    pick = lambda *pre: [c for c in df.columns if c.startswith(pre)]  # noqa: E731
    if args.dataset == "fogstar":
        sets = {"movement only (back)": ["back0_logvar", "back1_logvar", "back2_logvar"],
                "back": pick("back"), "ankles": pick("ankles"), "ankles + gyro": pick("ankles", "ankles_gyro"),
                "wrist": pick("wrist"), "all sensors": pick("back", "ankles", "wrist")}
        sets["ankles"] = [c for c in sets["ankles"] if not c.startswith("ankles_gyro")]
    else:
        # people without a lower-back IMU can't be compared on it; keep people who wore it
        have_waist = df.groupby("subject")["waist_acc0_logvar"].apply(lambda v: v.notna().mean() > 0.9) \
            if "waist_acc0_logvar" in df else pd.Series(dtype=bool)
        print("people with a lower-back IMU:", list(have_waist[have_waist].index))
        sets = {"movement only (back)": pick("waist_acc0_logvar", "waist_acc1_logvar", "waist_acc2_logvar"),
                "back": pick("waist_acc"), "shin": pick("shin"), "skin conductance": pick("sc"),
                "EMG": pick("emg"), "arm": pick("arm"), "EEG": pick("eeg"), "all sensors": [c for c in df.columns if "_" in c and c not in
                ("freezing_now",)]}
        sets["all sensors"] = [c for c in sets["all sensors"] if df[c].dtype != bool and c not in ("subject", "rec", "t")]
    # a sensor set is only scored if (nearly) everyone kept has that sensor
    sets = {k: v for k, v in sets.items() if v and df[v[0]].notna().mean() > 0.95}
    if "back" not in sets:
        sets["back"] = sets.get("shin", next(iter(sets.values())))  # reference for the paired differences
        print("no lower-back IMU for everyone: differences are vs the shin instead")
    print("sensor sets scored:", list(sets))
    rows = []
    for target in ("detect", "predict"):
        d_ = all_df if target == "detect" else df
        scores = {k: loso_scores(d_, v, target) for k, v in sets.items() if v}
        y = d_[target].to_numpy(bool)
        boots = boot_auc(d_, y, scores)
        walk = (d_["activity"] == 1).to_numpy() if "activity" in d_ else None
        if walk is not None:  # only moments the person is walking (video label, used for scoring only)
            bw = boot_auc(d_[walk].reset_index(drop=True), y[walk], {k: p[walk] for k, p in scores.items()})
        for k, p in scores.items():
            ok = ~np.isnan(p)
            extra = {}
            if walk is not None:
                w = ok & walk
                dw = bw[k] - bw["back"]
                extra = {"auroc_walking": roc_auc_score(y[w], p[w]), "walk_lo95": np.quantile(bw[k], 0.025),
                         "walk_hi95": np.quantile(bw[k], 0.975), "walk_diff_vs_back": dw.mean(),
                         "walk_p_not_better": float((dw <= 0).mean())}
            d = boots[k] - boots["back"] if "back" in boots else np.full(1, np.nan)
            rows.append({"target": target, "sensors": k, "features": len(sets[k]),
                         "auroc": roc_auc_score(y[ok], p[ok]), "lo95": np.quantile(boots[k], 0.025),
                         "hi95": np.quantile(boots[k], 0.975), "diff_vs_back": d.mean(),
                         "p_not_better_than_back": float((d <= 0).mean()), "positives": int(y[ok].sum()), "n": int(ok.sum()), **extra})
            if target == "predict":
                df[f"score_{target}_{k}"] = p
        print(pd.DataFrame(rows)[lambda r: r.target == target].round(3).to_string(), flush=True)
    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    if "activity" in df:
        on = df[df.predict]
        print("activity in the 2-5 s before freezes (1 walk, 3 stand, 6/7 turn):",
              on.activity.value_counts(normalize=True).round(2).to_dict())
        print("activity at other moments:", df[~df.predict].activity.value_counts(normalize=True).round(2).to_dict())
    df[[c for c in df.columns if c.startswith("score_")] + ["subject", "rec", "t", "predict", "detect"]].to_parquet(
        out / "scores.parquet", index=False)


if __name__ == "__main__":
    main()
