"""Download (if needed) and convert every labelled dataset to the common format.

    python scripts/prepare_data.py                 # contest + fogstar + daphnet
    python scripts/prepare_data.py fogstar daphnet # a subset
    python scripts/prepare_data.py --no-download   # raw files are already in place

Writes to $FREEZEGUARD_PROCESSED_DIR (default data/processed/):
    <name>.parquet, <name>_recordings.csv, recordings.csv (all), DATA_CARD.md
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from freezeguard import qc  # noqa: E402
from freezeguard.datasets import build, load  # noqa: E402
from freezeguard.paths import processed_dir  # noqa: E402

import download_data  # noqa: E402  (same folder)

DEFAULT = ["contest", "fogstar", "daphnet"]


def main(names: list[str], download: bool = True) -> None:
    if download:
        download_data.main(names)
    out = processed_dir()
    for name in names:
        print(f"[convert {name}]", flush=True)
        build(name, out)

    recs = pd.concat(
        [pd.read_csv(p) for p in sorted(out.glob("*_recordings.csv"))], ignore_index=True
    )
    recs.to_csv(out / "recordings.csv", index=False)

    lines = ["# FreezeGuard processed data", "", "Lower-back accelerometer, 64 Hz, g. See freezeguard/harmonize.py.", ""]
    lines += ["## Summary", "", qc.summary(recs).to_markdown(), ""]
    ov = qc.subject_overlap(recs)
    lines += ["## Subjects in more than one dataset", ""]
    lines += [ov.to_markdown(index=False) if len(ov) else "None.", ""]
    lines += ["## Axis check (walking: expect ml/v ~ 0.5, ap/v ~ 1.0)", ""]
    checks = {}
    for name in names:
        samples, _ = load(name, out)
        dataset = samples["recording_id"].astype(str).str.split("/", n=1).str[0]  # ids are "<dataset>/<...>"
        for ds, g in samples.groupby(dataset):
            checks[ds] = qc.axis_check(g)
    lines += [pd.DataFrame(checks).T.round(2).to_markdown(), ""]
    (out / "DATA_CARD.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args or DEFAULT, download="--no-download" not in sys.argv)
