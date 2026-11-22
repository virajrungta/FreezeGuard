# Working on FreezeGuard with Kaggle (for both partners)

**The idea:** the data is prepared **once** and saved as a private Kaggle dataset you both
attach. Code lives on **GitHub**. Training runs on Kaggle's free GPUs, and each of you has
your own weekly quota.

```
GitHub repo (code) ──git clone──▶ Kaggle notebook ◀──attach── Kaggle dataset "freezeguard-processed"
                                       │
                                       └──▶ outputs/<run name>/ (model.pt, results.csv)
```

## One-time setup

### Both of you (about 10 min)
1. Make a Kaggle account and **verify your phone number** (Settings → Phone verification).
   Without this you can't turn on GPUs or internet in notebooks.
2. Make sure you can push to `github.com/virajrungta/FreezeGuard` (the owner adds the other
   person under Settings → Collaborators).

### One of you: prepare the data (about 30 min, mostly waiting)
1. Kaggle → **Code → New Notebook → File → Import Notebook** → choose
   `notebooks/01_prepare_data.ipynb` from this repo (upload it, or paste its GitHub URL).
2. Right panel: **Internet on**, **Accelerator None**.
3. **Save Version → Save & Run All (Commit)**. It downloads ~1.2 GB and converts everything.
4. When the version finishes: open it → **Output** → **New Dataset** → name it
   `freezeguard-processed`, **Private**.
5. Dataset page → **⋯ → Settings → Sharing** → add your partner as a collaborator.

### Each of you: a training notebook
1. Import `notebooks/02_train_baseline.ipynb` the same way.
2. **+ Add Input** → `freezeguard-processed`.
3. Right panel: **Accelerator GPU**, **Internet on**.
4. Set `RUN_NAME` (use your initials) and **Save Version → Save & Run All**.

## Day to day

| You want to... | Do this |
|---|---|
| Try a different setting (warning window, window length, epochs) | Change the settings cell, give it a new `RUN_NAME`, save a version. |
| Change the model or training code | Edit in the repo (VS Code locally, or GitHub's web editor), commit and push, then re-run the notebook's first cell. |
| Compare runs | Each run's `results.csv` is in that notebook version's Output tab. Paste the rows you care about into a shared results sheet. |
| Add a dataset or fix a converter | Edit `freezeguard/datasets.py`, push, re-run notebook 1, then **update** the existing dataset (Dataset → New Version) rather than making a new one. |

## Tips
- **Turn the GPU off when you aren't training.** The quota (about 30 h/week each) counts while a
  GPU session is open, even if it's idle. Notebook 1 never needs one.
- **Save Version, don't just Run.** An interactive session dies when you close the tab or
  after a period of inactivity. A saved version runs to the end (up to 12 h) in the background.
- **Files outside `/kaggle/working` disappear** when a session ends. The notebooks already
  write everything that matters there.
- **Don't both edit the same notebook.** Each of you keeps your own; shared code goes in GitHub.

## Running locally instead (optional)
```bash
pip install -r requirements.txt
python scripts/prepare_data.py          # downloads to data/raw, writes data/processed
python -m freezeguard.train --epochs 3  # quick CPU test
```
