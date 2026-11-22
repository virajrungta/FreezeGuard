"""Quality checks on converted data: per-dataset summary, subject overlap, axis sanity."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import welch

from . import TARGET_HZ


def summary(recs: pd.DataFrame) -> pd.DataFrame:
    g = recs.groupby("dataset")
    out = pd.DataFrame(
        {
            "subjects": g["subject_id"].nunique(),
            "recordings": g.size(),
            "hours": (g["duration_s"].sum() / 3600).round(1),
            "labelled_hours": (g["valid_s"].sum() / 3600).round(1),
            "fog_minutes": (g["fog_s"].sum() / 60).round(1),
            "fog_onsets": g["n_fog_onsets"].sum(),
            "subjects_with_fog": recs[recs["n_fog_onsets"] > 0].groupby("dataset")["subject_id"].nunique(),
        }
    )
    out["subjects_with_fog"] = out["subjects_with_fog"].fillna(0).astype(int)
    return out


def subject_overlap(recs: pd.DataFrame) -> pd.DataFrame:
    """Subjects appearing in more than one dataset (e.g. tDCS FoG and DeFOG)."""
    per = recs.groupby("subject_id")["dataset"].unique()
    multi = per[per.map(len) > 1]
    return pd.DataFrame({"subject_id": multi.index, "datasets": multi.map(lambda d: ", ".join(sorted(d)))})


def axis_check(samples: pd.DataFrame, max_windows: int = 2000, seed: int = 0) -> pd.Series:
    """Is acc_ml really side-to-side?

    While walking, the trunk bounces vertically and surges forward once per STEP, but sways
    side to side once per STRIDE (two steps). So the dominant gait frequency of acc_ml should
    be about half that of acc_v, and acc_ap's should match acc_v. Returns the median ratios
    over 8-second windows that look like walking (an expected V/V ratio of 1 is included as
    a reference). Healthy result: ml/v ~ 0.5, ap/v ~ 1.0. If they're swapped, fix the
    dataset's axis mapping.
    """
    rng = np.random.default_rng(seed)
    w = 8 * TARGET_HZ
    ratios = {"ml/v": [], "ap/v": []}
    for _, g in samples.groupby("recording_id", observed=True):
        x = g[["acc_v", "acc_ml", "acc_ap"]].to_numpy(np.float64)
        ok = g["valid"].to_numpy() & (g["fog"].to_numpy() == 0)
        starts = np.arange(0, len(x) - w, w)
        for s in starts:
            if not ok[s : s + w].all():
                continue
            seg = x[s : s + w] - x[s : s + w].mean(axis=0)
            if seg[:, 0].std() < 0.08:  # too still to be walking
                continue
            f, p = welch(seg, fs=TARGET_HZ, nperseg=w, axis=0)
            band = (f >= 0.6) & (f <= 3.0)
            peak = f[band][np.argmax(p[band], axis=0)]
            if 1.3 <= peak[0] <= 2.6:  # vertical peak at a plausible step rate
                ratios["ml/v"].append(peak[1] / peak[0])
                ratios["ap/v"].append(peak[2] / peak[0])
    if not ratios["ml/v"]:
        return pd.Series({"windows": 0, "ml/v": np.nan, "ap/v": np.nan})
    n = len(ratios["ml/v"])
    pick = rng.permutation(n)[:max_windows]
    return pd.Series(
        {
            "windows": n,
            "ml/v": float(np.median(np.array(ratios["ml/v"])[pick])),
            "ap/v": float(np.median(np.array(ratios["ap/v"])[pick])),
        }
    )
