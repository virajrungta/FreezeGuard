"""Download the labelled lower-back FoG datasets.

Usage:
    python scripts/download_data.py            # all labelled datasets (~1.2 GB)
    python scripts/download_data.py fogstar    # just one

Files go to data/raw/<dataset>/, or to $FREEZEGUARD_RAW_DIR/<dataset>/ if that's
set (on Kaggle: /kaggle/temp/raw). Each file is checked against the md5 its host
publishes, when one is published, and skipped if it's already there. Zips are
left zipped: the converters read straight from them.

The contest daily-living recordings (~62 GB, unlabelled, for pretraining) are
deliberately not included by default. Use `daily_living` to fetch them later.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freezeguard.paths import raw_dir  # noqa: E402

# dataset -> list of (url, filename, md5 or None)
SOURCES: dict[str, list[tuple[str, str, str | None]]] = {
    # MJFF / TLVMC contest data (tDCS FoG + DeFOG). Zenodo 10.5281/zenodo.12565292, CC BY 4.0.
    "contest": [
        (
            "https://zenodo.org/api/records/12565292/files/Competition%20Dataset.zip/content",
            "Competition Dataset.zip",
            "35512a51d7169706109bd490e4fab9af",
        ),
    ],
    # FoG-STAR. Zenodo 10.5281/zenodo.17838806, CC BY 4.0.
    "fogstar": [
        ("https://zenodo.org/api/records/17838806/files/sensor_data.csv/content", "sensor_data.csv", None),
        ("https://zenodo.org/api/records/17838806/files/clinical_data.csv/content", "clinical_data.csv", None),
        ("https://zenodo.org/api/records/17838806/files/README.txt/content", "README.txt", None),
    ],
    # Daphnet. UCI ML Repository #245, CC BY 4.0.
    "daphnet": [
        (
            "https://archive.ics.uci.edu/static/public/245/daphnet+freezing+of+gait.zip",
            "daphnet.zip",
            None,
        ),
    ],
    # Contest daily-living recordings: unlabelled, ~62 GB. Opt-in only.
    "daily_living": [
        (
            "https://zenodo.org/api/records/12565292/files/Daily%20Living%20Data%20Part%201.zip/content",
            "Daily Living Data Part 1.zip",
            "f54cc13b47858dbb3348071d650069fa",
        ),
        (
            "https://zenodo.org/api/records/12565292/files/Daily%20Living%20Data%20Part%202.zip/content",
            "Daily Living Data Part 2.zip",
            "8786b3d02a75ccb57e6efc1ea194b6cb",
        ),
    ],
}
DEFAULT = ["contest", "fogstar", "daphnet"]


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, md5: str | None) -> None:
    if dest.exists() and (md5 is None or md5sum(dest) == md5):
        print(f"  ok (cached) {dest.name}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {dest.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "freezeguard-data-downloader"})
    with urllib.request.urlopen(req) as r, tmp.open("wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        for chunk in iter(lambda: r.read(1 << 20), b""):
            f.write(chunk)
            done += len(chunk)
            if total and done % (100 << 20) < (1 << 20):
                print(f"    {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", flush=True)
    if md5 is not None:
        got = md5sum(tmp)
        if got != md5:
            tmp.unlink()
            raise SystemExit(f"md5 mismatch for {dest.name}: expected {md5}, got {got}")
    tmp.rename(dest)
    print(f"  ok {dest.name} ({dest.stat().st_size / 1e6:,.1f} MB)")


def main(names: list[str]) -> None:
    for name in names:
        if name not in SOURCES:
            raise SystemExit(f"unknown dataset {name!r}; choose from {sorted(SOURCES)}")
        d = raw_dir() / name
        print(f"[{name}] -> {d}")
        d.mkdir(parents=True, exist_ok=True)
        for url, filename, md5 in SOURCES[name]:
            fetch(url, d / filename, md5)


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT)
