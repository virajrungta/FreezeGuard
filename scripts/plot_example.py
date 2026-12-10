"""Plot one recording the way the belt would see it: the signal, the model's warning score
every 0.5 s, the real freezes, and the 2-5 s window in which a warning would have been useful.

    python scripts/plot_example.py --run outputs/regularised_my_cnn_s0 --model my_cnn \
        --data data/processed --set test --out example.png

--run is a training output folder (it needs model.pt and results.json, which holds the split
and the alarm threshold). The recording shown is the 3-minute stretch of a held-out person's
recording with the most freezes, unless --recording and --start-s are given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezeguard import TARGET_HZ  # noqa: E402
from freezeguard.datasets import load  # noqa: E402
from freezeguard.models import MODEL_NAMES, build_model  # noqa: E402
from freezeguard.train import score_windows  # noqa: E402
from freezeguard.windows import WindowSpec, recordings_from  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--model", choices=MODEL_NAMES, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--set", default="test", choices=("val", "test"))
    ap.add_argument("--recording", default=None)
    ap.add_argument("--start-s", type=float, default=None)
    ap.add_argument("--span-s", type=float, default=180.0)
    ap.add_argument("--out", type=Path, default=Path("example.png"))
    args = ap.parse_args(argv)

    res = json.loads((args.run / "results.json").read_text())
    cfg = res["config"]
    spec = WindowSpec(win_s=cfg["win_s"], lead_min_s=cfg["lead_min_s"], lead_max_s=cfg["lead_max_s"],
                       min_gap_s=cfg.get("min_gap_s", 0.0), onset_only_s=cfg.get("onset_only_s", 0.0))
    model = build_model(args.model)
    model.load_state_dict(torch.load(args.run / "model.pt", map_location="cpu"))

    samples, recs = load("contest", args.data)
    people = set(res["split"][args.set])
    recs = recs[recs["subject_id"].isin(people) & (recs["dataset"] != "contest_notype")]
    samples = samples[samples["recording_id"].isin(set(recs["recording_id"]))]
    rlist = recordings_from(samples, recs)

    span = int(args.span_s * TARGET_HZ)
    if args.recording:
        rec = next(r for r in rlist if r.recording_id == args.recording)
        start = int((args.start_s or 0) * TARGET_HZ)
    else:  # the span with the most freeze onsets
        best = (-1, None, 0)
        for r in rlist:
            on = np.flatnonzero(np.diff(np.concatenate([[0], r.fog.astype(np.int8)])) == 1)
            for s in range(0, max(1, r.x.shape[1] - span), 10 * TARGET_HZ):
                n = int(((on >= s + spec.lead_max) & (on < s + span)).sum())
                if n > best[0]:
                    best = (n, r, s)
        _, rec, start = best
    stop = min(rec.x.shape[1], start + span)

    stream = score_windows(model, [rec], spec, "cpu")[0]
    t = np.arange(rec.x.shape[1]) / TARGET_HZ
    thr = res.get("threshold")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
    sl = slice(start, stop)
    a1.plot(t[sl], rec.x[0, sl], lw=0.6, color="#4a5563")
    a1.set_ylabel("vertical accel. (g)")

    fog = rec.fog.astype(np.int8)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], fog, [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        if b < start or a > stop:
            continue
        for ax in (a1, a2):
            ax.axvspan(a / TARGET_HZ, b / TARGET_HZ, color="#d9534f", alpha=0.18, lw=0)
        a2.axvspan((a - spec.lead_max) / TARGET_HZ, (a - spec.lead_min) / TARGET_HZ, color="#2b6cd6", alpha=0.12, lw=0)

    m = (stream["times_s"] >= t[start]) & (stream["times_s"] <= t[stop - 1])
    a2.plot(stream["times_s"][m], stream["scores"][m], lw=1.2, color="#1f2a37")
    if thr is not None:
        a2.axhline(thr, color="#b4600b", lw=1, ls="--")
        a2.text(t[start], thr, f" alarm threshold ({thr:.2f})", va="bottom", fontsize=8, color="#b4600b")
    a2.set_ylim(0, 1)
    a2.set_ylabel("warning score")
    a2.set_xlabel("time in recording (s)")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#d9534f", alpha=0.3),
               plt.Rectangle((0, 0), 1, 1, color="#2b6cd6", alpha=0.2)]
    a2.legend(handles, ["freezing (expert label)", "useful warning window (2-5 s before)"], loc="upper right", fontsize=8)
    fig.suptitle(f"{args.model}, held-out person, {rec.recording_id.split('/')[0]}: {t[start]:.0f}-{t[stop - 1]:.0f} s",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print("wrote", args.out, "recording", rec.recording_id, "start_s", start / TARGET_HZ)


if __name__ == "__main__":
    main()
