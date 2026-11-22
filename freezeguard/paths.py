"""Where data lives. Override with environment variables, e.g. on Kaggle:

    FREEZEGUARD_RAW_DIR=/kaggle/temp/raw          (downloads; not kept)
    FREEZEGUARD_PROCESSED_DIR=/kaggle/working/processed   (saved as notebook output)
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def raw_dir() -> Path:
    return Path(os.environ.get("FREEZEGUARD_RAW_DIR", REPO_ROOT / "data" / "raw"))


def processed_dir() -> Path:
    return Path(os.environ.get("FREEZEGUARD_PROCESSED_DIR", REPO_ROOT / "data" / "processed"))
