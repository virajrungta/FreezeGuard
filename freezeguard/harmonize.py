"""The common format every dataset is converted into.

One row per sample at 64 Hz, lower-back accelerometer only:

    recording_id  str    unique across all datasets, e.g. "contest_tdcsfog/003f117e14"
    t             float  seconds since the start of the recording
    acc_v         float  vertical, in g. Points DOWN: about -1 g when standing still
    acc_ml        float  medio-lateral (side to side), g
    acc_ap        float  antero-posterior (forward-back), g
    fog           int8   1 = freezing, 0 = not freezing
    valid         bool   False where the sample wasn't annotated or was excluded by
                         the dataset's authors. Treat fog as unknown there.
    fog_type      int8   0 none, 1 start hesitation, 2 turn, 3 walking, 4 unspecified

Plus one metadata row per recording (see RecordingMeta).

Horizontal-axis signs (which way is "left" or "forward") are not guaranteed to
agree between datasets. Models should be trained with random sign flips of
acc_ml / acc_ap, or use features that don't depend on them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from . import TARGET_HZ

G = 9.80665
FOG_TYPES = {0: "none", 1: "start_hesitation", 2: "turn", 3: "walking", 4: "unspecified"}


@dataclass
class RecordingMeta:
    recording_id: str
    dataset: str          # contest_tdcsfog | contest_defog | contest_notype | fogstar | daphnet
    subject_id: str       # prefixed with the source, so IDs never collide across datasets
    setting: str          # lab | home
    medication: str       # on | off | unknown
    source_hz: float
    source_split: str     # the original authors' split, for reference only (we re-split by subject)
    n_samples: int = 0
    duration_s: float = 0.0
    valid_s: float = 0.0
    fog_s: float = 0.0
    n_fog_onsets: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def to_common(
    acc: np.ndarray,
    fog: np.ndarray,
    valid: np.ndarray,
    fog_type: np.ndarray,
    source_hz: float,
    meta: RecordingMeta,
) -> tuple[pd.DataFrame, RecordingMeta]:
    """Resample one recording to TARGET_HZ and return (samples, meta).

    acc: (n, 3) array in g, columns (v, ml, ap) already in the common orientation.
    Labels are resampled by nearest neighbour, so they stay 0/1.
    """
    acc = np.asarray(acc, dtype=np.float64).copy()
    n = len(acc)
    valid = np.asarray(valid, dtype=bool).copy()
    # Sensor dropouts (NaN/inf, e.g. in FoG-STAR) would spread through the resampling filter.
    # Fill them by linear interpolation so filtering works, and mark them (plus 0.25 s either
    # side, to cover the filter's reach) as unlabelled so they're never trained or scored on.
    finite = np.isfinite(acc).all(axis=1)
    if not finite.all():
        idx = np.arange(n)
        for c in range(acc.shape[1]):
            ok = np.isfinite(acc[:, c])
            acc[:, c] = np.interp(idx, idx[ok], acc[ok, c]) if ok.any() else 0.0
        pad = max(1, int(round(0.25 * source_hz)))
        bad = np.convolve(~finite, np.ones(2 * pad + 1), mode="same") > 0
        valid &= ~bad
    ratio = Fraction(TARGET_HZ / source_hz).limit_denominator(1000)
    if ratio == 1:
        out = acc
    else:
        # Remove the mean before filtering so the edges don't ring, then add it back.
        mean = acc.mean(axis=0, keepdims=True)
        out = resample_poly(acc - mean, ratio.numerator, ratio.denominator, axis=0) + mean
    m = len(out)
    src_idx = np.minimum(np.round(np.arange(m) * source_hz / TARGET_HZ).astype(np.int64), n - 1)

    df = pd.DataFrame(
        {
            "recording_id": meta.recording_id,
            "t": np.arange(m, dtype=np.float64) / TARGET_HZ,
            "acc_v": out[:, 0].astype(np.float32),
            "acc_ml": out[:, 1].astype(np.float32),
            "acc_ap": out[:, 2].astype(np.float32),
            "fog": np.asarray(fog, dtype=np.int8)[src_idx],
            "valid": np.asarray(valid, dtype=bool)[src_idx],
            "fog_type": np.asarray(fog_type, dtype=np.int8)[src_idx],
        }
    )
    df.loc[df["fog"] == 0, "fog_type"] = 0

    f = (df["fog"].to_numpy() == 1) & df["valid"].to_numpy()
    meta.n_samples = m
    meta.duration_s = m / TARGET_HZ
    meta.valid_s = float(df["valid"].sum()) / TARGET_HZ
    meta.fog_s = float(f.sum()) / TARGET_HZ
    meta.n_fog_onsets = int(np.sum(np.diff(np.concatenate([[False], f]).astype(np.int8)) == 1))
    return df, meta
