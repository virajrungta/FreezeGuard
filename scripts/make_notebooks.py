"""Regenerate the Kaggle notebooks in notebooks/ from the cell text below.

    python scripts/make_notebooks.py

Edit the cells here (not the .ipynb files) so the notebooks stay small and diff-able.
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/virajrungta/FreezeGuard.git"

SETUP = f"""\
# Get the latest FreezeGuard code from GitHub (re-run this cell to pull updates)
import os, subprocess, sys
CODE = "/tmp/FreezeGuard"
if os.path.exists(CODE):
    subprocess.run(["git", "-C", CODE, "pull", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", "{REPO}", CODE], check=True)
sys.path.insert(0, CODE)
print(subprocess.run(["git", "-C", CODE, "log", "-1", "--format=%h %s (%cr)"], capture_output=True, text=True).stdout)"""

PREPARE = [
    ("md", """\
# FreezeGuard 1: prepare the data (run once per data version)

Downloads the three labelled lower-back datasets from their official sources and converts
them to one common format (64 Hz, lower-back accelerometer in g, freeze labels).

**Before running:**
1. Settings (right panel) → **Internet: on**. This needs a phone-verified Kaggle account.
2. Accelerator: **None**. This notebook doesn't need a GPU, so don't spend GPU quota on it.

**After it finishes** (about 15–25 minutes):
1. Click **Save Version → Save & Run All (Commit)** and wait for it to complete.
2. Open the saved version → **Output** tab → **New Dataset**. Name it `freezeguard-processed`
   and keep it **Private**.
3. On the new dataset's page: **⋯ → Settings → Sharing**, and add your partner as a collaborator.

| Dataset | Source | Licence |
|---|---|---|
| MJFF contest (tDCS FoG + DeFOG) | Zenodo 10.5281/zenodo.12565292 | CC BY 4.0 / Apache 2.0 |
| FoG-STAR | Zenodo 10.5281/zenodo.17838806 | CC BY 4.0 |
| Daphnet | UCI ML Repository #245 | CC BY 4.0 |"""),
    ("code", SETUP),
    ("code", """\
# Downloads go to /tmp (not saved). Converted data goes to /kaggle/working (saved as output).
os.environ["FREEZEGUARD_RAW_DIR"] = "/tmp/raw"
os.environ["FREEZEGUARD_PROCESSED_DIR"] = "/kaggle/working/processed"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabulate"], check=False)"""),
    ("code", """\
# Download (~1.2 GB) and convert. Progress prints as it goes.
!cd /tmp/FreezeGuard && python scripts/prepare_data.py"""),
    ("md", """\
## Check the data card

Things to look at:
* **Summary**: subjects, hours and freeze counts per dataset.
* **Subjects in more than one dataset**: if tDCS FoG and DeFOG share people, the subject-level
  split already keeps each person in one split, but note it in your write-up.
* **Axis check**: walking should give `ml/v ≈ 0.5` and `ap/v ≈ 1.0`. Daphnet's sensor is on the
  hip rather than the spine, so its horizontal axes can't be checked this way."""),
    ("code", """\
from IPython.display import Markdown
Markdown(open("/kaggle/working/processed/DATA_CARD.md").read())"""),
    ("code", """\
# Quick look at one recording with freezes
import pandas as pd, matplotlib.pyplot as plt
samples = pd.read_parquet("/kaggle/working/processed/fogstar.parquet")
rid = samples.loc[samples.fog == 1, "recording_id"].iloc[0]
g = samples[samples.recording_id == rid]
fig, ax = plt.subplots(figsize=(14, 4))
for c in ["acc_v", "acc_ml", "acc_ap"]:
    ax.plot(g.t, g[c], lw=0.6, label=c)
ax.fill_between(g.t, -2, 1, where=g.fog == 1, color="red", alpha=0.15, label="freezing")
ax.set(xlabel="seconds", ylabel="g", title=str(rid), ylim=(-2, 1)); ax.legend(loc="lower right")
plt.show()"""),
]

TRAIN = [
    ("md", """\
# FreezeGuard 2: train and evaluate

Trains the baseline freeze **predictor** (warns 2–5 s before a freeze starts) and compares it
with the classic freeze-index method.

**Before running:**
1. **+ Add Input** → *Your Datasets* → `freezeguard-processed` (or *Shared With You*).
2. Settings → **Accelerator: GPU** (T4 or P100) and **Internet: on**.

**Splits:** the contest data is split **by person** into train/val/test. FoG-STAR and Daphnet
are **never trained on**: they're the "unseen dataset" tests.

**Saving results:** everything is written to `/kaggle/working/outputs/<RUN_NAME>/`. Use
**Save Version → Save & Run All** so training keeps going after you close the tab, and so
your partner can see the outputs.

> To change the model or the training code, edit it on GitHub (or locally and push), then
> re-run the first code cell to pull the update. Each person works in their own copy of
> this notebook; shared code lives in the repo."""),
    ("code", SETUP),
    ("code", """\
# Find the processed data, wherever Kaggle mounted it
import glob
hits = glob.glob("/kaggle/input/**/contest.parquet", recursive=True)
assert hits, "Attach the freezeguard-processed dataset first (+ Add Input)."
DATA = os.path.dirname(hits[0])
print("data:", DATA, os.listdir(DATA))

import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (turn on the GPU accelerator)")"""),
    ("md", """\
## Settings for this run

Change these, give the run a new `RUN_NAME`, and run. Each run gets its own output folder, so
you and your partner can compare runs without overwriting each other. Putting your initials in
the name helps."""),
    ("code", """\
RUN_NAME = "baseline_v1"     # e.g. "vr_lead3s" (your initials + what you changed)
MODEL = "tinyfognet"         # "tinyfognet" (reference) or "my_cnn" (your design in freezeguard/my_cnn.py)
EPOCHS = 15
WINDOWS_PER_EPOCH = 200_000
WIN_S = 4.0                  # seconds of signal the model sees
LEAD_MIN_S, LEAD_MAX_S = 2.0, 5.0   # predict a freeze starting this far ahead
MAX_FA_PER_HOUR = 2.0        # threshold is tuned on contest-val to stay under this
SEED = 0"""),
    ("code", """\
from freezeguard import train
OUT = f"/kaggle/working/outputs/{RUN_NAME}"
table = train.main([
    "--data", DATA, "--out", OUT, "--epochs", str(EPOCHS), "--windows-per-epoch", str(WINDOWS_PER_EPOCH),
    "--win-s", str(WIN_S), "--lead-min-s", str(LEAD_MIN_S), "--lead-max-s", str(LEAD_MAX_S),
    "--max-fa-per-hour", str(MAX_FA_PER_HOUR), "--seed", str(SEED), "--workers", "2",
    "--model", MODEL,
])"""),
    ("md", """\
## How to read the results

* **AUPRC**: window-level quality, from 0 to 1. Compare it with `prevalence`, which is what
  random guessing scores.
* **sensitivity**: the share of freezes that got an alarm 2–5 s before they started (in time to help).
* **any_warning**: the share with an alarm any time in the 5 s before.
* **FA_per_hour**: false alarms per hour of non-freezing time. The threshold was tuned on
  contest-val to keep this ≤ 2.
* The **fogstar** and **daphnet** rows are the headline results: people and equipment the
  model never saw."""),
    ("code", """\
cols = ["set", "method", "subjects", "AUPRC", "prevalence", "freezes", "sensitivity", "any_warning", "median_lead_s", "FA_per_hour"]
table[cols].round(3)"""),
    ("code", """\
import json, matplotlib.pyplot as plt
hist = json.load(open(f"{OUT}/results.json"))["history"]
plt.plot([h["epoch"] for h in hist], [h["val_auprc"] for h in hist], marker="o")
plt.xlabel("epoch"); plt.ylabel("contest-val AUPRC"); plt.title(RUN_NAME); plt.show()"""),
]


def build(cells, path: Path):
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src) for kind, src in cells]
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)
    print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    build(PREPARE, ROOT / "notebooks" / "01_prepare_data.ipynb")
    build(TRAIN, ROOT / "notebooks" / "02_train_baseline.ipynb")
