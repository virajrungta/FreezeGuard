"""Turn continuous recordings into labelled windows for the prediction task.

The model sees the last `win_s` seconds of acceleration and answers: "will a freeze
START between `lead_min_s` and `lead_max_s` seconds from now?"

For a window ending at time e:
  * positive  if freezing begins in [e + lead_min, e + lead_max)
  * negative  if there's no freezing anywhere in [e, e + lead_max)
  * excluded  if the window itself contains freezing (that's detection, not prediction),
              if a freeze starts in [e, e + lead_min) (too late to warn usefully),
              or if anything in [e - win, e + lead_max) is unlabelled/invalid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import TARGET_HZ


@dataclass(frozen=True)
class WindowSpec:
    win_s: float = 4.0
    hop_s: float = 0.5
    lead_min_s: float = 2.0
    lead_max_s: float = 5.0
    # >0: only predict freezes that follow at least this many seconds without freezing
    # ("first freeze after normal walking"); freezes in a quick burst are left out.
    min_gap_s: float = 0.0
    # detection only, >0: a freezing window counts as positive only if the freeze started
    # within this many seconds; windows deeper into a freeze are left out. Teaches the model
    # to recognise the START of a freeze rather than the middle of a long one.
    onset_only_s: float = 0.0
    # detection only: positive if at least half of the last tail_s seconds is freezing. Shorter = the
    # model is taught to react sooner after a freeze starts.
    tail_s: float = 1.0

    @property
    def win(self) -> int:
        return int(round(self.win_s * TARGET_HZ))

    @property
    def hop(self) -> int:
        return int(round(self.hop_s * TARGET_HZ))

    @property
    def lead_min(self) -> int:
        return int(round(self.lead_min_s * TARGET_HZ))

    @property
    def lead_max(self) -> int:
        return int(round(self.lead_max_s * TARGET_HZ))


@dataclass
class Recording:
    recording_id: str
    subject_id: str
    dataset: str
    x: np.ndarray      # (3, n) float32: acc_v, acc_ml, acc_ap
    fog: np.ndarray    # (n,) bool, already AND-ed with valid
    valid: np.ndarray  # (n,) bool


def recordings_from(samples: pd.DataFrame, recs: pd.DataFrame) -> list[Recording]:
    info = recs.set_index("recording_id")
    out = []
    for rid, g in samples.groupby("recording_id", observed=True, sort=False):
        valid = g["valid"].to_numpy(bool)
        x = g[["acc_v", "acc_ml", "acc_ap"]].to_numpy(np.float32).T.copy()
        # Safety net for data built before harmonize.to_common handled sensor dropouts:
        # missing samples become unlabelled zeros, so they can't turn scores into NaN.
        bad = ~np.isfinite(x).all(axis=0)
        if bad.any():
            valid = valid & ~bad
            x[:, bad] = 0.0
        out.append(
            Recording(
                recording_id=str(rid),
                subject_id=str(info.at[rid, "subject_id"]),
                dataset=str(info.at[rid, "dataset"]),
                x=x,
                fog=(g["fog"].to_numpy() == 1) & valid,
                valid=valid,
            )
        )
    return out


def _window_sum(c: np.ndarray, start: np.ndarray, stop: np.ndarray) -> np.ndarray:
    """Sum over [start, stop) using a cumulative sum c with c[0] = 0. Indices are clipped."""
    n = len(c) - 1
    return c[np.clip(stop, 0, n)] - c[np.clip(start, 0, n)]


def label_windows(rec: Recording, spec: WindowSpec) -> tuple[np.ndarray, np.ndarray]:
    """Return (end_index, label) for every usable window. label is 1 or 0."""
    n = rec.x.shape[1]
    ends = np.arange(spec.win, n - spec.lead_max + 1, spec.hop)
    if len(ends) == 0:
        return ends, ends.astype(np.int8)
    cf = np.concatenate([[0], np.cumsum(rec.fog, dtype=np.int64)])
    ci = np.concatenate([[0], np.cumsum(~rec.valid, dtype=np.int64)])
    fog_in_window = _window_sum(cf, ends - spec.win, ends) > 0
    fog_too_soon = _window_sum(cf, ends, ends + spec.lead_min) > 0
    invalid = _window_sum(ci, ends - spec.win, ends + spec.lead_max) > 0
    fog_ahead = _window_sum(cf, ends + spec.lead_min, ends + spec.lead_max) > 0
    keep = ~(fog_in_window | fog_too_soon | invalid)
    if spec.min_gap_s > 0:
        # Positive only if the freeze ahead starts after a long enough freeze-free stretch;
        # windows before a burst freeze are left out rather than called negative.
        first = np.zeros(n + 1, np.int64)
        first[fog_onsets(rec, spec.min_gap_s)] = 1
        cfirst = np.concatenate([[0], np.cumsum(first[:n])])
        first_ahead = _window_sum(cfirst, ends + spec.lead_min, ends + spec.lead_max) > 0
        keep &= ~(fog_ahead & ~first_ahead)
    return ends[keep], fog_ahead[keep].astype(np.int8)


def label_detect_windows(rec: Recording, spec: WindowSpec) -> tuple[np.ndarray, np.ndarray]:
    """DETECTION sanity check (not the project's task): is the person freezing right now?

    For a window ending at time e:
      * positive  if at least half of the last `tail_s` seconds is freezing
      * negative  if there's no freezing anywhere in the window
      * excluded  otherwise (a freeze earlier in the window), or if anything is invalid.
    Uses the same window grid as stream_windows, so scores can be looked up the same way."""
    n = rec.x.shape[1]
    ends = np.arange(spec.win, n + 1, spec.hop)
    if len(ends) == 0:
        return ends, ends.astype(np.int8)
    tail = int(round(spec.tail_s * TARGET_HZ))
    cf = np.concatenate([[0], np.cumsum(rec.fog, dtype=np.int64)])
    ci = np.concatenate([[0], np.cumsum(~rec.valid, dtype=np.int64)])
    invalid = _window_sum(ci, ends - spec.win, ends) > 0
    fog_tail = _window_sum(cf, ends - tail, ends) >= tail / 2
    fog_any = _window_sum(cf, ends - spec.win, ends) > 0
    keep = ~invalid & (fog_tail | ~fog_any)
    if spec.onset_only_s > 0:
        start = np.zeros(n + 1, np.int64)
        start[fog_onsets(rec)] = 1
        cs = np.concatenate([[0], np.cumsum(start[:n])])
        recent = _window_sum(cs, ends - int(round(spec.onset_only_s * TARGET_HZ)), ends) > 0
        keep &= ~(fog_tail & ~recent)
    return ends[keep], fog_tail[keep].astype(np.int8)


def stream_windows(rec: Recording, spec: WindowSpec) -> tuple[np.ndarray, np.ndarray]:
    """Every window position (for running the model like the device would), with a flag
    saying whether the window is fully valid. Used for event-level evaluation."""
    n = rec.x.shape[1]
    ends = np.arange(spec.win, n + 1, spec.hop)
    ci = np.concatenate([[0], np.cumsum(~rec.valid, dtype=np.int64)])
    return ends, _window_sum(ci, ends - spec.win, ends) == 0


def fog_onsets(rec: Recording, min_gap_s: float = 0.0) -> np.ndarray:
    """Sample indices where a labelled freeze begins after labelled non-freezing.
    min_gap_s > 0 keeps only onsets with no freezing in the min_gap_s seconds before."""
    f = rec.fog
    prev_ok = np.concatenate([[False], rec.valid[:-1] & ~f[:-1]])
    on = np.flatnonzero(f & prev_ok)
    if min_gap_s > 0 and len(on):
        gap = int(round(min_gap_s * TARGET_HZ))
        cf = np.concatenate([[0], np.cumsum(f, dtype=np.int64)])
        on = on[(cf[on] - cf[np.maximum(on - gap, 0)]) == 0]
    return on


def split_subjects(
    recs: pd.DataFrame, fractions=(0.7, 0.15, 0.15), seed: int = 0
) -> dict[str, list[str]]:
    """Split subjects (never windows or recordings) into train/val/test.

    Subjects who froze and subjects who didn't are shuffled separately, so every split
    gets a fair share of freezers."""
    rng = np.random.default_rng(seed)
    froze = recs.groupby("subject_id")["n_fog_onsets"].sum() > 0
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for group in (froze[froze].index.to_numpy(), froze[~froze].index.to_numpy()):
        group = rng.permutation(group)
        a = int(round(fractions[0] * len(group)))
        b = a + int(round(fractions[1] * len(group)))
        splits["train"] += list(group[:a])
        splits["val"] += list(group[a:b])
        splits["test"] += list(group[b:])
    return splits
