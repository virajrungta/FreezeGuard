"""Small made-up cases with known answers.  python tests/test_scoring.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezeguard import metrics as M
from freezeguard.train import Windows, episode_weights, hard_negative_boost
from freezeguard.windows import Recording, WindowSpec

def rec(n_s, freezes, rid="r", subj="s"):
    f = np.zeros(n_s * 64, bool)
    for a, b in freezes: f[int(a * 64):int(b * 64)] = True
    return Recording(rid, subj, "d", np.zeros((3, len(f)), np.float32), f, np.ones(len(f), bool))

def det(t, sc, fog_now, fog_end, onset, dur):
    return dict(times_s=np.array(t), scores=np.array(sc), valid=np.ones(len(t), bool), fog_now=np.array(fog_now), fog_end=np.array(fog_end),
                all_onsets_s=np.array(onset), onset_durations_s=np.array(dur), quiet_h=1.0)

def early_buzz():  # freeze 10.2-14 s, buzz at 10.5: caught, so it must not also be a false alarm
    m = M.detection_event_metrics([det([10., 10.5, 11.], [0, 1, 0], [False, False, True], [False, True, True], [10.2], [3.8])], .5)
    assert m["within_2s"] == 1 and m["false_alarms_per_hour"] == 0, m

def true_false_alarm():  # nobody freezing: still counted as false
    m = M.detection_event_metrics([det([5., 10.], [1, 0], [False, False], [False, False], [10.2], [3.8])], .5)
    assert m["false_alarms_per_hour"] == 1, m

def after_short_freeze():  # 0.4 s freeze, buzz 1 s after it began: not "still freezing"
    m = M.detection_event_metrics([det([11.], [1], [False], [False], [10.], [.4])], .5)
    assert m["within_2s"] == 1 and m["within_2s_still_freezing"] == 0, m

def unreachable():  # second freeze starts 1 s after the first ends: no allowed moment 2-5 s before it
    t = np.arange(4, 40, .5); ok = (t < 20) | (t > 34)
    m = M.event_metrics([dict(times_s=t, scores=(t == 16.5).astype(float), usable=ok, onsets_s=np.array([20., 25.]), quiet_h=1.)], .5, 2, 5)
    assert m["freezes"] == 2 and m["reachable_freezes"] == 1 and m["sensitivity"] == .5 and m["sensitivity_reachable"] == 1, m

def threshold_search():
    # Freezes at 94 and 103 s. High threshold: one buzz at 97.5 s, false. Lower threshold: 93 s (before the
    # first freeze, right), which silences 97.5, then 98 s (5 s before the second, right): no false alarms.
    t = np.r_[np.arange(1., 60.), 93., 97.5, 98.]; sc = np.r_[np.zeros(59), .8, .9, .8]
    s = [dict(times_s=t, scores=sc, usable=np.ones(len(t), bool), onsets_s=np.array([94., 103.]), quiet_h=1.)]
    m = M.pick_threshold(s, 2, 5, .5)
    assert m["sensitivity"] == .5 and m["false_alarms_per_hour"] == 0, m

def faster_label():  # freeze starts at 20 s; a window ending 0.3 s in counts only with the shorter tail
    r = rec(60, [(20, 30)]); r.fog[:] = False; r.fog[int(20.2 * 64):30 * 64] = True
    from freezeguard.windows import label_detect_windows as lab
    get = lambda tail: dict(zip(*lab(r, WindowSpec(win_s=2., tail_s=tail)))).get(int(20.5 * 64))
    assert get(.5) == 1 and get(1.) is None, (get(.5), get(1.))

def quiet_period():  # buzz at 8 s hides a freeze at 10 s for 5 s, but not for 2 s
    s = [det([8., 10.5], [1, 1], [False, False], [False, True], [10.2], [3.8])]
    assert M.detection_event_metrics(s, .5, 5.)["within_2s"] == 0 and M.detection_event_metrics(s, .5, 2.)["within_2s"] == 1

def hard_negatives():  # walking sway 1-100 s, trembling 100-120 s, freeze 130-140 s: only the trembling is boosted
    r = rec(160, [(130, 140)]); t = np.arange(r.x.shape[1]) / 64
    r.x[0] = np.where((t > 100) & (t < 120), np.sin(2 * np.pi * 5 * t), np.sin(2 * np.pi * 1.5 * t))
    ds = Windows([r], WindowSpec(win_s=2.), task="detect"); b = hard_negative_boost(ds, 3.); e = ds.index[:, 1] / 64
    assert (b[ds.y == 1] == 1).all() and (b[(e > 103) & (e < 119)] == 3).mean() > .9 and (b[e < 95] == 3).mean() < .15, b.mean()

def sampling():  # a 100 s freeze must not outweigh a 2 s one by its full length
    ds = Windows([rec(200, [(20, 22), (60, 160)])], WindowSpec(win_s=2.), task="detect"); w = episode_weights(ds); e = ds.index[:, 1] / 64
    short, long_ = w[(ds.y == 1) & (e < 40)], w[(ds.y == 1) & (e > 40)]
    r = long_.sum() / short.sum(); assert np.isclose(r, np.sqrt(len(long_) / len(short))) and r < len(long_) / len(short) / 2, r

if __name__ == "__main__":
    bad = 0
    for f in (early_buzz, true_false_alarm, after_short_freeze, unreachable, threshold_search, faster_label, quiet_period, hard_negatives, sampling):
        try: f(); print("ok    ", f.__name__)
        except Exception as x: bad += 1; print("FAILED", f.__name__, type(x).__name__, str(x)[:200])
    sys.exit(bad > 0)
