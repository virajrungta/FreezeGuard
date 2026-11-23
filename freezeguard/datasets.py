"""Converters from each source dataset to the common lower-back format (see harmonize.py).

    from freezeguard.datasets import build
    build("fogstar")            # reads raw files, writes processed/fogstar.parquet

Every converter reads the raw files exactly as downloaded by scripts/download_data.py
(zips stay zipped).
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from .harmonize import G, RecordingMeta, to_common
from .paths import processed_dir, raw_dir

Converted = Iterator[tuple[pd.DataFrame, RecordingMeta]]


def _bool(s: pd.Series) -> np.ndarray:
    return s.astype(str).str.strip().str.lower().isin(["true", "1"]).to_numpy()


def _fog_type(sh: np.ndarray, turn: np.ndarray, walk: np.ndarray) -> np.ndarray:
    return np.select([sh == 1, turn == 1, walk == 1], [1, 2, 3], 0).astype(np.int8)


# --------------------------------------------------------------------------------------
# MJFF / TLVMC contest data (tDCS FoG = lab, DeFOG = home). Zenodo 10.5281/zenodo.12565292
# --------------------------------------------------------------------------------------

CONTEST_ZIP = "contest/Competition Dataset.zip"
_CONTEST_FILE = re.compile(r"^Competition Dataset/(train|public|private)/(tdcsfog|defog|notype)/([0-9a-f]+)\.csv$")


def _load_solution(z: zipfile.ZipFile) -> dict[str, pd.DataFrame]:
    """Test-set labels, keyed by file id. Rows marked Usage == 'Ignored' weren't scored."""
    sol = pd.read_csv(
        z.open("Competition Dataset/official solution.csv"),
        dtype={"Id": str, "StartHesitation": np.int8, "Turn": np.int8, "Walking": np.int8, "Usage": "category"},
    )
    parts = sol["Id"].str.rsplit("_", n=1, expand=True)
    sol["file"] = parts[0]
    sol["Time"] = parts[1].astype(np.int64)
    sol.drop(columns="Id", inplace=True)
    return {k: g.sort_values("Time") for k, g in sol.groupby("file", sort=False)}


def convert_contest(zip_path: Path | None = None) -> Converted:
    zip_path = zip_path or raw_dir() / CONTEST_ZIP
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        meta_rows = []
        for kind in ("tdcsfog", "defog"):
            m = pd.read_csv(z.open(f"Competition Dataset/{kind}_metadata.csv"), dtype=str)
            m["kind"] = kind
            meta_rows.append(m)
        meta = pd.concat(meta_rows).drop_duplicates("Id").set_index("Id")

        files = [(m.group(1), m.group(2), m.group(3), n) for n in names if (m := _CONTEST_FILE.match(n))]
        solution = _load_solution(z) if any(split != "train" for split, *_ in files) else {}

        for split, kind, fid, member in sorted(files):
            df = pd.read_csv(z.open(member))
            acc = df[["AccV", "AccML", "AccAP"]].to_numpy(np.float64)
            if kind == "tdcsfog":
                acc = acc / G  # tDCS FoG is in m/s^2; DeFOG is already in g
            n = len(df)

            if split == "train" and kind == "notype":
                # Event marks only 1-2 samples per freeze, not its duration (checked on the
                # Zenodo files), so these can't be used as per-sample labels: keep the signal
                # (e.g. for pretraining) but mark it all unlabelled.
                fog = df["Event"].to_numpy(np.int8)
                valid = np.zeros(n, bool)
                ftype = np.where(fog == 1, 4, 0).astype(np.int8)
            elif split == "train":
                sh, tu, wa = (df[c].to_numpy(np.int8) for c in ("StartHesitation", "Turn", "Walking"))
                fog = ((sh + tu + wa) > 0).astype(np.int8)
                ftype = _fog_type(sh, tu, wa)
                valid = _bool(df["Valid"]) & _bool(df["Task"]) if "Valid" in df else np.ones(n, bool)
            else:
                lab = solution.get(fid)
                if lab is None or len(lab) != n:
                    print(f"  warning: no usable test labels for {kind}/{fid}; marking all samples invalid")
                    fog, ftype, valid = np.zeros(n, np.int8), np.zeros(n, np.int8), np.zeros(n, bool)
                else:
                    sh, tu, wa = (lab[c].to_numpy(np.int8) for c in ("StartHesitation", "Turn", "Walking"))
                    fog = ((sh + tu + wa) > 0).astype(np.int8)
                    ftype = _fog_type(sh, tu, wa)
                    valid = (lab["Usage"].astype(str) != "Ignored").to_numpy()

            row = meta.loc[fid] if fid in meta.index else None
            hz = 128.0 if kind == "tdcsfog" else 100.0
            rm = RecordingMeta(
                recording_id=f"contest_{kind}/{fid}",
                dataset=f"contest_{kind}",
                subject_id=f"contest/{row['Subject']}" if row is not None else f"contest/unknown_{fid}",
                setting="lab" if kind == "tdcsfog" else "home",
                medication=str(row["Medication"]).lower() if row is not None else "unknown",
                source_hz=hz,
                source_split=split,
            )
            yield to_common(acc, fog, valid, ftype, hz, rm)


# --------------------------------------------------------------------------------------
# FoG-STAR (Sci. Data 2026). Zenodo 10.5281/zenodo.17838806
# --------------------------------------------------------------------------------------

# Provisional axis mapping for the back sensor. back_acc_x sits at about -1 g at rest, so
# it's vertical and already points the same way as the contest data. Which of y/z is
# medio-lateral vs antero-posterior is NOT yet confirmed: scripts/check_axes.py tests it
# from the gait rhythm (ML sways at stride frequency, AP and V bounce at step frequency).
FOGSTAR_AXES = {"acc_v": ("back_acc_x", 1.0), "acc_ml": ("back_acc_y", 1.0), "acc_ap": ("back_acc_z", 1.0)}


def convert_fogstar(csv_path: Path | None = None) -> Converted:
    csv_path = csv_path or raw_dir() / "fogstar" / "sensor_data.csv"
    cols = ["timestamp", "back_acc_x", "back_acc_y", "back_acc_z", "fog", "subjectID", "sessionID", "taskID"]
    df = pd.read_csv(csv_path, usecols=cols)

    # The README says timestamps are in ms, but the file is in seconds. Detect it.
    dt = float(np.median(np.diff(df["timestamp"].to_numpy()[:1000])))
    t = df["timestamp"].to_numpy(np.float64) / (1000.0 if dt > 1 else 1.0)
    hz = 60.0

    # A new recording starts whenever subject/session/task changes or the clock jumps.
    key = df[["subjectID", "sessionID", "taskID"]].to_numpy()
    new = np.ones(len(df), bool)
    new[1:] = (key[1:] != key[:-1]).any(axis=1) | (np.abs(np.diff(t) - 1 / hz) > 1.5 / hz)
    seg = np.cumsum(new)

    counts: dict[tuple, int] = {}
    for _, g in df.groupby(seg, sort=True):
        subj, sess, task = (int(g[c].iloc[0]) for c in ("subjectID", "sessionID", "taskID"))
        k = (subj, sess, task)
        counts[k] = counts.get(k, 0) + 1
        acc = np.column_stack([g[src].to_numpy(np.float64) * sign for src, sign in FOGSTAR_AXES.values()])
        fog = g["fog"].fillna(0).to_numpy(np.int8)
        rm = RecordingMeta(
            recording_id=f"fogstar/s{subj:02d}_sess{sess}_task{task}_part{counts[k]}",
            dataset="fogstar",
            subject_id=f"fogstar/{subj:02d}",
            setting="lab",
            medication="off",
            source_hz=hz,
            source_split="all",
        )
        yield to_common(acc, fog, np.ones(len(g), bool), np.where(fog == 1, 4, 0), hz, rm)


# --------------------------------------------------------------------------------------
# Daphnet (UCI #245). The "trunk" sensor is worn on the hip.
# --------------------------------------------------------------------------------------

_DAPHNET_FILE = re.compile(r"dataset/S(\d\d)R(\d\d)\.txt$")


def convert_daphnet(zip_path: Path | None = None) -> Converted:
    zip_path = zip_path or raw_dir() / "daphnet" / "daphnet.zip"
    hz = 64.0
    with zipfile.ZipFile(zip_path) as z:
        for member in sorted(n for n in z.namelist() if _DAPHNET_FILE.search(n)):
            subj, run = _DAPHNET_FILE.search(member).groups()
            a = np.loadtxt(io.TextIOWrapper(z.open(member)))
            # Columns: time(ms), ankle fwd/vert/lat, thigh fwd/vert/lat, hip fwd/vert/lat, label. Units: mg.
            # Their vertical is +1 g at rest; ours points down, so flip it.
            acc = np.column_stack([-a[:, 8], a[:, 9], a[:, 7]]) / 1000.0
            ann = a[:, 10].astype(np.int8)  # 0 outside experiment, 1 no freeze, 2 freeze
            gaps = np.flatnonzero(np.diff(a[:, 0]) > 3 * 1000 / hz) + 1
            for part, idx in enumerate(np.split(np.arange(len(a)), gaps), start=1):
                rm = RecordingMeta(
                    recording_id=f"daphnet/S{subj}R{run}" + (f"_part{part}" if len(gaps) else ""),
                    dataset="daphnet",
                    subject_id=f"daphnet/S{subj}",
                    setting="lab",
                    medication="unknown",
                    source_hz=hz,
                    source_split="all",
                )
                fog = (ann[idx] == 2).astype(np.int8)
                yield to_common(acc[idx], fog, ann[idx] > 0, np.where(fog == 1, 4, 0), hz, rm)


# --------------------------------------------------------------------------------------

CONVERTERS = {"contest": convert_contest, "fogstar": convert_fogstar, "daphnet": convert_daphnet}


def build(name: str, out_dir: Path | None = None, **kwargs) -> pd.DataFrame:
    """Convert one dataset. Writes <out>/<name>.parquet and <out>/<name>_recordings.csv,
    and returns the per-recording metadata table."""
    out_dir = out_dir or processed_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, metas = [], []
    for i, (df, meta) in enumerate(CONVERTERS[name](**kwargs), start=1):
        frames.append(df)
        metas.append(meta.as_dict())
        if i % 100 == 0:
            print(f"  {name}: {i} recordings converted", flush=True)
    samples = pd.concat(frames, ignore_index=True)
    samples["recording_id"] = samples["recording_id"].astype("category")
    samples.to_parquet(out_dir / f"{name}.parquet", index=False)
    recs = pd.DataFrame(metas)
    recs.to_csv(out_dir / f"{name}_recordings.csv", index=False)
    print(f"  {name}: {len(recs)} recordings, {len(samples):,} samples -> {out_dir / (name + '.parquet')}")
    return recs


def load(name: str, in_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load a converted dataset: (samples, recordings)."""
    in_dir = in_dir or processed_dir()
    return pd.read_parquet(in_dir / f"{name}.parquet"), pd.read_csv(in_dir / f"{name}_recordings.csv")
