"""Made-up cases for experiments 29-31.  python tests/test_exp29_31.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import combined_alarm_exp30 as C
import more_datasets_exp31 as D
import personal_gentle_exp29 as P
from freezeguard.models import build_model
from freezeguard.train import dataset_share
from freezeguard.windows import Recording

def person(seed=0, minutes=6):
    g = np.random.default_rng(seed); n = minutes * 60 * 64; f = np.zeros(n, bool)
    for a in range(20, minutes * 60 - 10, 30): f[a * 64:(a + 5) * 64] = True
    x = g.normal(0, .1, (3, n)).astype(np.float32); x[0, f] += np.sin(2 * np.pi * 5 * np.arange(n) / 64)[f]
    return Recording("r", "p", "d", x, f, np.ones(n, bool))

def head_only_moves_head():
    torch.manual_seed(0); m = build_model("my_cnn").eval(); before = {k: v.clone() for k, v in m.state_dict().items()}
    t = P.tune(m, [person()], "head", steps=5).state_dict()
    assert all(torch.equal(before[k], t[k]) for k in before if not k.startswith("head")) and not torch.equal(before["head.1.weight"], t["head.1.weight"])
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items()), "general model was changed"

def anchor_stays_closer():
    torch.manual_seed(0); m = build_model("my_cnn").eval(); r = [person()]
    far = lambda q: sum(((a - b) ** 2).sum().item() for a, b in zip(m.parameters(), q.parameters()))
    assert far(P.tune(m, r, "anchored", steps=30)) < far(P.tune(m, r, "full", steps=30))

def tuning_never_sees_test_half():
    torch.manual_seed(0); m = build_model("my_cnn").eval(); a, b = person(), person()
    half = a.x.shape[1] // 2; b.x[:, half + 64:] = 0  # change only the test half
    s = P.split_person([a])[0], P.split_person([b])[0]
    assert all(np.array_equal(p.x, q.x) for p, q in zip(*s))

def simplest_tie_wins():
    d = pd.DataFrame([dict(change=c, level=l, caught_2s=.305 if (c, l) == ("full", "half") else .30) for c in P.CHANGES for l in P.LEVELS])
    assert P.choose(d) == ("general", "general")
    d.loc[(d.change == "mix") & (d.level == "general"), "caught_2s"] = .4; assert P.choose(d) == ("mix", "general")

def s(t, det, warn, freezing, on, h=1.): return dict(times_s=np.array(t, float), det_now=np.array(det, float), warn=np.array(warn, float), valid=np.ones(len(t), bool),
                                                     freezing=np.array(freezing), all_onsets_s=np.array(on, float), quiet_h=h, subject="p")

def combined_counts():  # 10 s: false; 47 s: 3 s before the freeze, right; 52.5 s silenced; 80 s false
    x = s([10, 47, 51.5, 80], [0, 0, 1, 1], [1, 1, 0, 0], [False, False, True, False], [50])
    c = C.count(x, .5, .5); assert list(c[:5]) == [1, 1, 1, 2, 3], c
    c = C.count(x, .5, np.inf); assert list(c[:5]) == [1, 1, 0, 1, 2], c  # detector only: helped, not warned

def budget_respected():
    g = np.random.default_rng(0); t = np.arange(4, 3600, .5); on = np.arange(60, 3500, 60.); f = ((t[:, None] >= on) & (t[:, None] < on + 4)).any(1)
    x = [s(t, g.random(len(t)) + .5 * f, g.random(len(t)), f, on)]
    for share in C.SHARES.values():
        td, tw = C.pick_levels(x, share, 40); assert C.total(x, td, tw)["fa_per_h"] <= 40, (share, C.total(x, td, tw))
    assert C.pick_levels(x, 0, 40)[1] == np.inf and C.pick_levels(x, 1, 40)[0] == np.inf

def shares():
    y = np.array([0] * 90 + [1] * 10); e = np.zeros(100, bool); e[80:92] = True
    w = dataset_share(np.random.default_rng(0).random(100), y, e, .25)
    for c in (0, 1): assert np.isclose(w[(y == c) & e].sum() / w[y == c].sum(), .25)

def no_freeze_person_counts_zero():  # a person without freezes must not turn the pooled total into NaN
    n = 200; x = dict(recording_id="r", times_s=np.arange(n) / 2, scores=np.linspace(0, 1, n), valid=np.ones(n, bool), fog_now=np.zeros(n, bool), fog_end=np.zeros(n, bool),
                      all_onsets_s=np.zeros(0), onsets_s=np.zeros(0), durations_s=np.zeros(0), quiet_h=.03)
    c = P.counts([x], .9); assert np.isfinite(c).all() and c[0] == c[1] == 0 and c[4] > 0, c

def same_recipe():
    cfg = dict(seed=2, split_seed=0, sampling="episode", win_s=2.0, epochs=15); a = D.train_args(cfg, "daphnet", Path("o"), Path("d"))
    get = lambda k: a[a.index(k) + 1]; assert (get("--seed"), get("--split-seed"), get("--sampling"), get("--extra-data")) == ("2", "0", "episode", "daphnet")
    assert all(x[0] != y for x, y in ((D.ARMS["contest + Daphnet"], "fogstar"), (D.ARMS["contest + FoG-STAR"], "daphnet")))

if __name__ == "__main__":
    bad = 0
    for f in (head_only_moves_head, anchor_stays_closer, tuning_never_sees_test_half, simplest_tie_wins, combined_counts, budget_respected, shares, no_freeze_person_counts_zero, same_recipe):
        try: f(); print("ok    ", f.__name__)
        except Exception as x: bad += 1; print("FAILED", f.__name__, type(x).__name__, str(x)[:250])
    sys.exit(bad > 0)
