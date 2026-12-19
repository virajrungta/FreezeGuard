"""Experiment 26: do the textbook warning signs of a freeze show up on new people?

Studies report that gait gets worse in the seconds before a freeze (e.g. Palmerini et al., 2017):
steps get shorter and faster, step timing gets irregular, and the two legs fall out of rhythm.
FoG-STAR has a sensor on each ankle, so these can be measured step by step.

Steps: the ankle gyroscope swings once per stride; its biggest peak (mid-swing) marks each step
of that leg. From the steps already finished at each 0.5 s moment (causal: a step counts only
0.5 s after its peak), per leg and averaged over legs:
  stride_s        time per stride (mean of the last 3)
  stride_rel      stride time vs this person's median over the last 30 s (faster -> below 1)
  stride_trend    last 3 strides vs the 3 before (log ratio; negative = speeding up)
  stride_cv       irregularity: spread / mean of the last 5 stride times
  swing           swing size (gyroscope peak height, a stand-in for step length), last 3
  swing_rel       swing size vs this person's median over the last 30 s
  swing_trend     last 3 swings vs the 3 before (negative = steps shrinking)
  since_step      seconds since the last step (stopping)
  cadence         steps per second over the last 4 s (both legs)
  asym            left-right difference in stride time (|log ratio|)
  pci             phase coordination index (Plotnik et al., 2007): how far each right step is from
                  half-way through the left stride, and how variable that is (0 = perfect rhythm)
  turning         turning speed from the lower-back gyroscope over the last 2 s
Two analyses, both only at moments the person is walking (video label) and not freezing:
  1. Each sign: is it different in the 2-5 s before a freeze than at other walking moments?
     Per-person averages, paired test across people (Wilcoxon). Plus each sign's average over
     the 10 s before freezes, for the chart.
  2. Prediction (freeze starts 2-5 s later), leave-one-person-out boosted trees as in
     experiment 24: gait signs vs the generic ankle features vs the belt.

    python scripts/gait_signs_exp26.py --data data/raw/fogstar_all_sensors.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sensors_exp24 import FS, HOP, WIN, boot_auc, labels, loso_scores, motion_feats, resample_to_64  # noqa: E402

LAG = FS // 2  # a step is known 0.5 s after its peak
SIGNS = ["stride_s", "stride_rel", "stride_trend", "stride_cv", "swing", "swing_rel", "swing_trend",
         "since_step", "cadence", "asym", "pci", "turning"]
PROFILE_S = np.arange(-10, 0.01, 0.5)


def steps(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mid-swing peaks of one ankle's sagittal gyroscope -> (sample index, peak height)."""
    b, a = butter(4, 3 / (FS / 2))
    x = filtfilt(b, a, g)
    if np.quantile(x, 0.995) < -np.quantile(x, 0.005):  # make the swing peak positive
        x = -x
    h = 0.35 * np.quantile(x, 0.99)
    pk, prop = find_peaks(x, height=h, distance=int(0.5 * FS), prominence=0.5 * h)
    return pk, prop["peak_heights"]


def sagittal(G: np.ndarray) -> np.ndarray:
    """The gyro axis with most 0.5-2 Hz power (the leg swinging forward and back)."""
    b, a = butter(2, [0.5 / (FS / 2), 2 / (FS / 2)], btype="band")
    return G[:, np.argmax([filtfilt(b, a, G[:, i]).var() for i in range(3)])]


def leg_feats(pk, amp, e):
    done = pk <= e - LAG
    p, a = pk[done], amp[done]
    out = dict.fromkeys(["stride_s", "stride_rel", "stride_trend", "stride_cv", "swing", "swing_rel",
                         "swing_trend", "since_step"], np.nan)
    if len(p):
        out["since_step"] = min((e - p[-1]) / FS, 5.0)
    st = np.diff(p) / FS
    keep = st < 2.5  # a gap longer than 2.5 s is a stop, not a stride
    if len(st) >= 3:
        s3 = st[-3:][keep[-3:]]
        if len(s3):
            out["stride_s"] = s3.mean()
            recent = st[(p[1:] >= e - 30 * FS) & keep]
            out["stride_rel"] = s3.mean() / np.median(recent) if len(recent) >= 3 else np.nan
        out["swing"] = a[-3:].mean()
        ra = a[p >= e - 30 * FS]
        out["swing_rel"] = a[-3:].mean() / np.median(ra) if len(ra) >= 3 else np.nan
    if len(st) >= 6 and keep[-6:].all():
        out["stride_trend"] = np.log(st[-3:].mean() / st[-6:-3].mean())
        out["swing_trend"] = np.log(a[-3:].mean() / a[-6:-3].mean())
    if len(st) >= 5 and keep[-5:].all():
        out["stride_cv"] = st[-5:].std() / st[-5:].mean()
    return out


def pci(pl, pr, e):
    """Phase coordination index over the last 5 left strides (Plotnik et al., 2007)."""
    L, R = pl[pl <= e - LAG], pr[pr <= e - LAG]
    if len(L) < 6:
        return np.nan
    ph = []
    for a, b in zip(L[-6:-1], L[-5:]):
        if (b - a) / FS > 2.5:
            continue
        r = R[(R > a) & (R < b)]
        if len(r) == 1:
            ph.append(360 * (r[0] - a) / (b - a))
    if len(ph) < 3:
        return np.nan
    ph = np.asarray(ph)
    return 100 * ph.std() / ph.mean() + 100 * abs(ph.mean() - 180) / 180


def recording_rows(g: pd.DataFrame) -> pd.DataFrame | None:
    g = g.sort_values("timestamp")
    t = g["timestamp"].to_numpy(np.float64)
    if t[-1] > 1e4:
        t = t / 1000
    cols = [c for c in g.columns if c.endswith(("_x", "_y", "_z"))]
    grid, X = resample_to_64(t, g[cols].to_numpy(np.float64))
    if len(grid) < WIN + FS:
        return None
    ix = {c: i for i, c in enumerate(cols)}
    fog = np.interp(grid, t, g["fog"].to_numpy(float)) >= 0.5
    act = np.interp(grid, t, g["activity"].to_numpy(float)).round()
    legs = {}
    for side in ("L", "R"):
        G = X[:, [ix[f"ankle{side}_gyro_{a}"] for a in "xyz"]]
        legs[side] = steps(sagittal(G))
    yaw = np.abs(X[:, ix["back_gyro_x"]])  # back_acc_x is vertical, so gyro x is turning
    ends = np.arange(WIN, len(grid) + 1, HOP)
    rows = []
    for e in ends:
        fl, fr = leg_feats(*legs["L"], e), leg_feats(*legs["R"], e)
        r = {k: np.nanmean([fl[k], fr[k]]) if not (np.isnan(fl[k]) and np.isnan(fr[k])) else np.nan for k in fl}
        r["since_step"] = np.nanmin([fl["since_step"], fr["since_step"]]) if not (
            np.isnan(fl["since_step"]) and np.isnan(fr["since_step"])) else 5.0
        n4 = sum(((p > e - LAG - 4 * FS) & (p <= e - LAG)).sum() for p, _ in legs.values())
        r["cadence"] = n4 / 4
        r["asym"] = abs(np.log(fl["stride_s"] / fr["stride_s"])) if fl["stride_s"] and fr["stride_s"] else np.nan
        r["pci"] = pci(legs["L"][0], legs["R"][0], e)
        r["turning"] = yaw[e - 2 * FS: e].mean()
        rows.append(r)
    lab = labels(fog, ends)
    gen = motion_feats(np.stack([X[e - WIN: e, [ix[f"ankle{s}_acc_{a}"] for s in "LR" for a in "xyz"]].T
                                 for e in ends]), "ankles")
    back = motion_feats(np.stack([X[e - WIN: e, [ix[f"back_acc_{a}"] for a in "xyz"]].T for e in ends]), "back")
    out = pd.DataFrame(rows)
    out = pd.concat([out, pd.DataFrame(gen), pd.DataFrame(back)], axis=1)
    out["t"], out["activity"] = ends / FS, act[ends - 1]
    for k, v in lab.items():
        out[k] = v
    # seconds until the next freeze starts (for the profile chart)
    on = np.flatnonzero(np.diff(np.r_[0, fog.astype(np.int8)]) == 1) / FS
    nxt = np.searchsorted(on, out["t"].to_numpy())
    out["to_onset"] = np.r_[on, np.inf][nxt] - out["t"].to_numpy()
    out["n_steps_L"], out["n_steps_R"] = len(legs["L"][0]), len(legs["R"][0])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/exp26"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.data)
    parts = []
    for (subj, sess, task), g in df.groupby(["subjectID", "sessionID", "taskID"]):
        r = recording_rows(g)
        if r is not None:
            r["subject"], r["rec"] = subj, f"{subj}_{sess}_{task}"
            parts.append(r)
    d = pd.concat(parts, ignore_index=True)
    d.to_parquet(args.out / "windows.parquet", index=False)

    walk = d[(d.activity == 1) & ~d.freezing_now].reset_index(drop=True)
    w_dur = walk.groupby("rec").t.count() * 0.5
    print(f"walking, not freezing: {len(walk)} moments, {walk.predict.sum()} in the 2-5 s before a freeze, "
          f"{walk.subject.nunique()} people")
    print("cadence while walking (steps/s): median %.2f; stride time median %.2f s" %
          (walk.cadence.median(), walk.stride_s.median()))

    # 1. each sign: before a freeze vs other walking, per person
    sign_rows = []
    for s in SIGNS:
        per = walk.groupby(["subject", "predict"])[s].mean().unstack()
        per = per.dropna()
        if len(per) >= 5:
            stat = wilcoxon(per[True], per[False])
            sign_rows.append({"sign": s, "people": len(per), "before_freeze": per[True].median(),
                              "other_walking": per[False].median(), "people_higher_before": int((per[True] > per[False]).sum()),
                              "p": stat.pvalue})
    signs = pd.DataFrame(sign_rows)
    signs.to_csv(args.out / "signs.csv", index=False)
    print(signs.round(3).to_string())

    # profile over the 10 s before freezes (walking moments only), relative to each person's walking average
    base = walk[walk.to_onset > 15].groupby("subject")[SIGNS].mean()
    near = walk[walk.to_onset <= 10.25].copy()
    near["bin"] = -(np.round(near.to_onset / 0.5) * 0.5)
    prof = []
    for s in SIGNS:
        rel = near[s] - near.subject.map(base[s])
        g = rel.groupby(near["bin"])
        prof.append(pd.DataFrame({"sign": s, "seconds": g.mean().index, "diff_from_usual": g.mean().values,
                                  "se": (g.std() / np.sqrt(g.count())).values, "n": g.count().values}))
    pd.concat(prof).to_csv(args.out / "profile.csv", index=False)

    # 2. prediction
    gen = [c for c in walk.columns if c.startswith("ankles")]
    backc = [c for c in walk.columns if c.startswith("back")]
    sets = {"belt (generic features)": backc, "ankles (generic features, exp 24)": gen, "gait signs": SIGNS,
            "gait signs + generic ankles": SIGNS + gen}
    y = walk.predict.to_numpy(bool)
    scores = {k: loso_scores(walk, v, "predict") for k, v in sets.items()}
    scores["back"] = scores["belt (generic features)"]
    boots = boot_auc(walk, y, scores)
    rows = []
    for k in sets:
        p = scores[k]
        ok = ~np.isnan(p)
        dlt = boots[k] - boots["ankles (generic features, exp 24)"]
        rows.append({"features": k, "auroc": roc_auc_score(y[ok], p[ok]), "lo95": np.quantile(boots[k], 0.025),
                     "hi95": np.quantile(boots[k], 0.975), "diff_vs_generic_ankles": dlt.mean(),
                     "p_not_better": float((dlt <= 0).mean())})
    res = pd.DataFrame(rows)
    res.to_csv(args.out / "prediction.csv", index=False)
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
