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
    for t in np.asarray(times_s)[np.asarray(usable, bool) & (np.asarray(scores) >= threshold)]:
        if t >= quiet_until:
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
    warned = warned_any = n_onsets = false_alarms = n_alarms = n_reach = 0
    leads, hours = [], 0.0
    for s in streams:
        alarms = alarms_from_scores(s["times_s"], s["scores"], s["usable"], threshold, refractory_s)
        n_alarms += len(alarms)
        onsets = np.asarray(s["onsets_s"])
        hours += s["quiet_h"]
        n_onsets += len(onsets)
        ut = np.asarray(s["times_s"])[np.asarray(s["usable"], bool)]
        for o in onsets:
            # could ANY allowed alarm have been in time? (no window may contain freezing, so a freeze
            # soon after another one can never be warned about)
            n_reach += bool(np.any((ut >= o - lead_max_s) & (ut <= o - lead_min_s)))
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
        "reachable_freezes": int(n_reach),
        "sensitivity_reachable": warned / n_reach if n_reach else float("nan"),
        "median_lead_s": float(np.median(leads)) if leads else float("nan"),
        "false_alarms_per_hour": false_alarms / hours if hours else float("nan"),
        "precision": 1 - false_alarms / n_alarms if n_alarms else float("nan"),
        "hours": hours,
    }


def detection_event_metrics(streams: list[dict], threshold: float, refractory_s: float = 5.0) -> dict:
    """Device-style scores for DETECTION: buzz as soon as a freeze is under way.

    streams also need: valid (window fully valid), fog_now (the window's last second is
    mostly freezing) and all_onsets_s. An alarm is correct if the person is freezing when it
    fires; any other alarm is false. For each freeze: how soon after it starts is the first
    alarm (counting only alarms within 5 s of the start)?"""
    n_onsets = within_1 = within_2 = false_alarms = n_long = long_within_2 = n_alarms = during_2 = 0
    delays, hours = [], 0.0
    for s in streams:
        t = np.asarray(s["times_s"])
        alarms = alarms_from_scores(t, s["scores"], s["valid"], threshold, refractory_s)
        idx = np.searchsorted(t, alarms)
        n_alarms += len(alarms)
        # Right if freezing at the moment it fires, or for most of the last second. fog_now alone called a
        # buzz in the first half second of a freeze false, while also counting that freeze as caught.
        right = np.asarray(s["fog_now"]) | np.asarray(s.get("fog_end", s["fog_now"]))
        false_alarms += int((~right[idx]).sum()) if len(idx) else 0
        hours += s["quiet_h"]
        lengths = s.get("onset_durations_s", np.zeros(len(s["all_onsets_s"])))
        for o, length in zip(np.asarray(s["all_onsets_s"]), lengths):
            n_onsets += 1
            n_long += length >= 3.0
            hit = alarms[(alarms >= o) & (alarms <= o + 5.0)]
            if len(hit):
                d = float(hit.min() - o)
                delays.append(d)
                within_1 += d <= 1.0
                within_2 += d <= 2.0
                long_within_2 += (length >= 3.0) and d <= 2.0
                during_2 += d <= 2.0 and d <= length  # still freezing when it buzzed
    return {
        "threshold": float(threshold),
        "freezes": n_onsets,
        "within_1s": within_1 / n_onsets if n_onsets else float("nan"),
        "within_2s": within_2 / n_onsets if n_onsets else float("nan"),
        "within_2s_still_freezing": during_2 / n_onsets if n_onsets else float("nan"),
        "median_delay_s": float(np.median(delays)) if delays else float("nan"),
        # freezes of 3 s or more: the ones a cue could still help with
        "precision": 1 - false_alarms / n_alarms if n_alarms else float("nan"),
        "long_freezes": int(n_long),
        "long_within_2s": long_within_2 / n_long if n_long else float("nan"),
        "false_alarms_per_hour": false_alarms / hours if hours else float("nan"),
    }


def pick_detection_threshold(streams: list[dict], max_false_alarms_per_hour: float = 2.0,
                             refractory_s: float = 5.0) -> dict:
    """Threshold that buzzes within 2 s for the most freezes, within the false-alarm budget.
    Pick it on validation data, then apply it unchanged to the test sets."""
    all_scores = np.concatenate([s["scores"][s["valid"]] for s in streams])
    qs = 1 - np.logspace(-5, np.log10(0.5), 200)
    best = None
    for thr in np.unique(np.quantile(all_scores, qs)):
        m = detection_event_metrics(streams, thr, refractory_s)
        if m["false_alarms_per_hour"] <= max_false_alarms_per_hour and (best is None or m["within_2s"] > best["within_2s"]):
            best = m
    return best or detection_event_metrics(streams, float(all_scores.max()), refractory_s)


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
        # no early stop: merging alarms (refractory period) means a lower threshold can give FEWER false alarms
    return best or event_metrics(streams, float(candidates[-1]), lead_min_s, lead_max_s, refractory_s)


def quiet_hours(fog: np.ndarray, valid: np.ndarray) -> float:
    return float(np.sum(valid & ~fog)) / TARGET_HZ / 3600
