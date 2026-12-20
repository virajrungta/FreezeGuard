"""Experiment 28: does knowing the situation (turns, doorways) help predict a freeze?

Experiment 26 found that freezes follow brisk, straight walking just before a turn or doorway.
So instead of looking harder at the gait, give the model context. FoG-STAR (22 people) has a belt
gyroscope and video labels for activity (walk, stand, turn left/right, ...) and task (Timed Up-and-Go,
walk back and forth, walk through a doorway, dual task, 360 degree turn ...).

Two kinds of context:
  A. From the belt gyroscope (a real device could do this; uses only the past):
       yaw_now      turning speed over the last 1 s (deg/s)
       head2, head5 heading change over the last 2 s / 5 s (deg)
       in_turn      currently turning (|yaw| > 25 deg/s for 0.5 s)
       since_turn   seconds since the last turn ended (capped at 60)
       last_bout    length of the previous straight stretch between turns (people walk the same
                    corridor again and again, so this hints when the next turn will come)
       eta_turn     last_bout - since_turn (expected seconds to the next turn)
       turns30      turns started in the last 30 s
       bout_dur     how long the current walking stretch has lasted
  B. From the video labels (an upper bound: what if the device knew, e.g. from a map or a beacon
     on the doorway):
       task         which task is being done (one-hot)
       activity     what the person is doing now (one-hot)
       turn_ahead   a turn starts within the next 5 s, and seconds to it (future knowledge!)

Prediction target as before: a freeze starts 2-5 s from now, at moments the person isn't freezing.
Leave-one-person-out boosted trees; AUROC with 95% intervals by resampling people, and the paired
gain over the same model without context.

    python scripts/context_exp28.py --raw data/raw/fogstar_all_sensors.parquet --windows outputs/exp26/windows.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gait_signs_exp26 import SIGNS  # noqa: E402
from sensors_exp24 import FS, boot_auc, loso_scores, resample_to_64  # noqa: E402

TURN_DPS = 25.0
GYRO = ["yaw_now", "head2", "head5", "in_turn", "since_turn", "last_bout", "eta_turn", "turns30", "bout_dur"]


def turn_segments(yaw: np.ndarray) -> list[tuple[int, int]]:
    on = np.abs(yaw) > TURN_DPS
    d = np.diff(np.r_[0, on.astype(np.int8), 0])
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    keep = (en - st) >= FS // 2
    st, en = st[keep], en[keep]
    # merge turns less than 1 s apart
    seg = []
    for a, b in zip(st, en):
        if seg and a - seg[-1][1] < FS:
            seg[-1] = (seg[-1][0], b)
        else:
            seg.append((a, b))
    return seg


def recording_context(g: pd.DataFrame, t_end: np.ndarray) -> pd.DataFrame:
    g = g.sort_values("timestamp")
    t = g["timestamp"].to_numpy(np.float64)
    if t[-1] > 1e4:
        t = t / 1000
    grid, X = resample_to_64(t, g[["back_gyro_x"]].to_numpy(np.float64))
    b, a = butter(2, 1.5 / (FS / 2))
    yaw_f = filtfilt(b, a, X[:, 0])
    # causal pieces use a causal filter (no peeking): a 0.5 s moving average
    k = FS // 2
    yaw_c = np.convolve(X[:, 0], np.ones(k) / k)[: len(X)]
    head = np.r_[0, np.cumsum(yaw_c) / FS]
    act = np.interp(grid, t, g["activity"].to_numpy(float)).round()
    # turns as the device would see them (causal yaw); a turn is known once it has lasted 0.5 s
    seg = turn_segments(yaw_c)
    st = np.array([s for s, _ in seg])
    en = np.array([e for _, e in seg])
    # video-labelled turn starts (oracle)
    vt = np.isin(act, (6, 7))
    vstart = np.flatnonzero(np.diff(np.r_[0, vt.astype(np.int8)]) == 1)
    ends = np.clip(np.round(t_end * FS).astype(int), 1, len(grid))
    rows = []
    for e in ends:
        r = {"yaw_now": np.abs(yaw_c[max(e - FS, 0): e]).mean(),
             "head2": head[e] - head[max(e - 2 * FS, 0)], "head5": head[e] - head[max(e - 5 * FS, 0)]}
        known = st + FS // 2 <= e
        s_k, e_k = st[known], np.minimum(en[known], e)
        r["in_turn"] = float(len(s_k) > 0 and en[known][-1] >= e)
        done = e_k[e_k < e]
        r["since_turn"] = min((e - done[-1]) / FS, 60.0) if len(done) else 60.0
        # straight stretch between the two most recent known turns
        r["last_bout"] = (s_k[-1] - e_k[-2]) / FS if len(s_k) >= 2 else np.nan
        r["eta_turn"] = r["last_bout"] - r["since_turn"] if not np.isnan(r["last_bout"]) else np.nan
        r["turns30"] = float((s_k > e - 30 * FS).sum())
        r["bout_dur"] = r["since_turn"] if not r["in_turn"] else 0.0
        nxt = vstart[vstart >= e]
        r["o_turn_eta"] = min((nxt[0] - e) / FS, 30.0) if len(nxt) else 30.0
        r["o_turn_ahead"] = float(r["o_turn_eta"] <= 5)
        rows.append(r)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--windows", type=Path, default=Path("outputs/exp26/windows.parquet"))
    ap.add_argument("--out", type=Path, default=Path("outputs/exp28"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    w = pd.read_parquet(args.windows)
    raw = pd.read_parquet(args.raw)
    parts = []
    for (subj, sess, task), g in raw.groupby(["subjectID", "sessionID", "taskID"]):
        rec = f"{subj}_{sess}_{task}"
        sub = w[w.rec == rec]
        if len(sub) == 0:
            continue
        c = recording_context(g, sub.t.to_numpy())
        c.index = sub.index
        c["task"] = task
        parts.append(c)
    d = w.join(pd.concat(parts))
    for k in range(1, 8):
        d[f"o_task{k}"] = (d.task == k).astype(float)
        d[f"o_act{k}"] = (d.activity == k).astype(float)
    d.to_parquet(args.out / "windows.parquet", index=False)

    TASK = [f"o_task{k}" for k in range(1, 8)]
    ACT = [f"o_act{k}" for k in range(1, 8)]
    AHEAD = ["o_turn_ahead", "o_turn_eta"]
    belt = [c for c in d.columns if c.startswith("back")]
    ank = [c for c in d.columns if c.startswith("ankles")] + SIGNS
    sets = {
        "belt": belt,
        "belt + gyro context": belt + GYRO,
        "belt + task & activity (video)": belt + TASK + ACT,
        "belt + gyro + task & activity": belt + GYRO + TASK + ACT,
        "belt + all + turn ahead (oracle)": belt + GYRO + TASK + ACT + AHEAD,
        "ankles": ank,
        "ankles + gyro context": ank + GYRO,
        "ankles + gyro + task & activity": ank + GYRO + TASK + ACT,
        "context only (gyro + task & activity)": GYRO + TASK + ACT,
        "turn ahead only (oracle)": AHEAD,
    }
    base_of = {k: ("ankles" if k.startswith("ankles") else "belt") for k in sets}

    # pre-freeze activity, for the write-up
    nf = d[~d.freezing_now]
    print("task share: before freezes", nf[nf.predict].task.value_counts(normalize=True).round(2).sort_index().to_dict())
    print("task share: other moments", nf[~nf.predict].task.value_counts(normalize=True).round(2).sort_index().to_dict())
    print("turn starts within 5 s (video): before freezes %.2f, other %.2f" %
          (nf[nf.predict].o_turn_ahead.mean(), nf[~nf.predict].o_turn_ahead.mean()))

    rows = []
    for scope, sub in [("all moments", nf), ("walking only", nf[nf.activity == 1])]:
        sub = sub.reset_index(drop=True)
        y = sub.predict.to_numpy(bool)
        scores = {k: loso_scores(sub, v, "predict") for k, v in sets.items()}
        scores["back"] = scores["belt"]
        boots = boot_auc(sub, y, scores)
        for k in sets:
            p = scores[k]
            ok = ~np.isnan(p)
            dlt = boots[k] - boots[base_of[k]]
            rows.append({"scope": scope, "features": k, "auroc": roc_auc_score(y[ok], p[ok]),
                         "lo95": np.quantile(boots[k], 0.025), "hi95": np.quantile(boots[k], 0.975),
                         "auprc": average_precision_score(y[ok], p[ok]), "prevalence": y[ok].mean(),
                         "gain_vs_no_context": dlt.mean(), "p_no_gain": float((dlt <= 0).mean()),
                         "people": sub.subject.nunique(), "pos": int(y.sum())})
        pd.DataFrame(rows).to_csv(args.out / "exp28.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())




def turn_cue(raw_path: Path, out: Path):
    """Simplest device rule: buzz when the belt gyroscope sees a turn begin (known 0.5 s in).
    How many freezes get a buzz before they start, and how many buzzes an hour?"""
    raw = pd.read_parquet(raw_path)
    rows = []
    for (subj, sess, task), g in raw.groupby(["subjectID", "sessionID", "taskID"]):
        g = g.sort_values("timestamp")
        t = g["timestamp"].to_numpy(np.float64)
        if t[-1] > 1e4:
            t = t / 1000
        grid, X = resample_to_64(t, g[["back_gyro_x"]].to_numpy(np.float64))
        k = FS // 2
        yaw_c = np.convolve(X[:, 0], np.ones(k) / k)[: len(X)]
        fog = np.interp(grid, t, g["fog"].to_numpy(float)) >= 0.5
        on = np.flatnonzero(np.diff(np.r_[0, fog.astype(np.int8)]) == 1) / FS
        for dps in (15, 25, 40):
            global TURN_DPS
            TURN_DPS = dps
            buzz = np.array([s + FS // 2 for s, _ in turn_segments(yaw_c)]) / FS
            buzz = buzz[~fog[np.minimum((buzz * FS).astype(int), len(fog) - 1)]]  # not while already frozen
            for o in on:
                b = buzz[(buzz < o) & (buzz >= o - 5)]
                rows.append({"subject": subj, "dps": dps, "kind": "freeze", "any_0_5": len(b) > 0,
                             "lead_2_5": bool(((o - b) >= 2).any()), "minutes": 0})
            rows.append({"subject": subj, "dps": dps, "kind": "rec", "buzzes": len(buzz),
                         "useful": int(sum(((on > x) & (on <= x + 5)).any() for x in buzz)),
                         "minutes": (~fog).sum() / FS / 60})
    d = pd.DataFrame(rows)
    res = []
    for dps, s in d.groupby("dps"):
        f, r = s[s.kind == "freeze"], s[s.kind == "rec"]
        res.append({"turn_threshold_dps": dps, "freezes": len(f), "buzz_0_5s_before": f.any_0_5.mean(),
                    "buzz_2_5s_before": f.lead_2_5.mean(), "buzzes_per_hour": r.buzzes.sum() / r.minutes.sum() * 60,
                    "buzz_precision": r.useful.sum() / r.buzzes.sum()})
    res = pd.DataFrame(res)
    res.to_csv(out / "turn_cue.csv", index=False)
    print(res.round(3).to_string())


if __name__ == "__main__":
    if "--turn-cue" in sys.argv:
        turn_cue(Path("data/raw/fogstar_all_sensors.parquet"), Path("outputs/exp28"))
    else:
        main()
