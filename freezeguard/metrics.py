"""Window-level and event-level (device-like) evaluation.

Event-level is what matters for FreezeGuard: run the model every hop like the belt
would, raise an alarm when the score crosses a threshold (then stay quiet for a
refractory period), and ask:
  * sensitivity:   what share of freezes got an alarm in the [lead_max, lead_min]
                   seconds before they started? (a useful, in-time warning)
  * any_warning:   ... an alarm any time in the lead_max seconds before onset?
  * lead time:     median seconds between the first alarm and the freeze
  * false alarms per hour: alarms with no freeze starting within lead_max seconds,
                   per hour of valid, non-freezing time
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from . import TARGET_HZ


def window_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y)
    out = {"windows": int(len(y)), "positives": int(y.sum())}
    if 0 < y.sum() < len(y):
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
        out["prevalence"] = float(y.mean())
    return out


def alarms_from_scores(times_s: np.ndarray, scores: np.ndarray, usable: np.ndarray,
                       threshold: float, refractory_s: float) -> np.ndarray:
    alarms, quiet_until = [], -np.inf
    for t, s, ok in zip(times_s, scores, usable):
        if ok and s >= threshold and t >= quiet_until:
            alarms.append(t)
            quiet_until = t + refractory_s
    return np.asarray(alarms)


def event_metrics(streams: list[dict], threshold: float, lead_min_s: float, lead_max_s: float,
                  refractory_s: float = 5.0) -> dict:
    """streams: one dict per recording with keys
        times_s   end time of each window (s)
        scores    model score per window
        usable    window fully valid and not inside a freeze
        onsets_s  freeze start times (s)
        quiet_h   hours of valid non-freezing time in the recording
    """
    warned = warned_any = n_onsets = false_alarms = 0
    leads, hours = [], 0.0
    for s in streams:
        alarms = alarms_from_scores(s["times_s"], s["scores"], s["usable"], threshold, refractory_s)
        onsets = np.asarray(s["onsets_s"])
        hours += s["quiet_h"]
        n_onsets += len(onsets)
        for o in onsets:
            before = alarms[(alarms >= o - lead_max_s) & (alarms < o)]
            if len(before):
                warned_any += 1
                leads.append(o - before.min())
                if np.any(before <= o - lead_min_s):
                    warned += 1
        any_onsets = np.asarray(s.get("all_onsets_s", onsets))
        for a in alarms:
            if not np.any((any_onsets > a) & (any_onsets <= a + lead_max_s)):
                false_alarms += 1
    return {
        "threshold": float(threshold),
        "freezes": int(n_onsets),
        "sensitivity": warned / n_onsets if n_onsets else float("nan"),
        "any_warning": warned_any / n_onsets if n_onsets else float("nan"),
        "median_lead_s": float(np.median(leads)) if leads else float("nan"),
        "false_alarms_per_hour": false_alarms / hours if hours else float("nan"),
        "hours": hours,
    }


def pick_threshold(streams: list[dict], lead_min_s: float, lead_max_s: float,
                   max_false_alarms_per_hour: float = 2.0, refractory_s: float = 5.0) -> dict:
    """Highest-sensitivity threshold that keeps false alarms at or under the limit.
    Pick it on validation data, then apply it unchanged to the test sets."""
    all_scores = np.concatenate([s["scores"][s["usable"]] for s in streams])
    # Dense near the top: a few alarms an hour is only ~0.1% of windows, so evenly spaced
    # quantiles would skip straight past budgets of 1-10 alarms an hour.
    qs = 1 - np.logspace(-5, np.log10(0.5), 300)
    candidates = np.unique(np.quantile(all_scores, qs))
    best = None
    for thr in candidates[::-1]:  # high threshold (few alarms) -> low
        m = event_metrics(streams, thr, lead_min_s, lead_max_s, refractory_s)
        if m["false_alarms_per_hour"] <= max_false_alarms_per_hour:
            if best is None or m["sensitivity"] >= best["sensitivity"]:
                best = m
        else:
            break
    return best or event_metrics(streams, float(candidates[-1]), lead_min_s, lead_max_s, refractory_s)


def quiet_hours(fog: np.ndarray, valid: np.ndarray) -> float:
    return float(np.sum(valid & ~fog)) / TARGET_HZ / 3600
