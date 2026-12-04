# FreezeGuard

Predicting Parkinson's **freezing of gait** 2–5 seconds before it starts, from a single
**lower-back accelerometer** worn on a belt, with a model small enough to run on the belt's
microcontroller. Built entirely from public datasets; no human testing.

## Repo layout

| Path | What |
|---|---|
| `docs/datasets.md` | Dataset survey and why these datasets were chosen |
| `docs/kaggle_setup.md` | **Start here:** how both partners work on Kaggle |
| `docs/cnn_guide.md` | How to design, check and train your own CNN |
| `notebooks/01_prepare_data.ipynb` | Kaggle: download and convert all data (run once) |
| `notebooks/02_train_baseline.ipynb` | Kaggle: train and evaluate |
| `freezeguard/datasets.py` | Converters for each dataset to the common format |
| `freezeguard/harmonize.py` | The common format (64 Hz, g, lower back, labels) |
| `freezeguard/windows.py` | Windowing, prediction labels, subject-level splits |
| `freezeguard/metrics.py` | Window and device-style event metrics (sensitivity, false alarms/hour) |
| `freezeguard/models.py` | Freeze-index baseline and a ~27k-parameter CNN |
| `freezeguard/my_cnn.py` | **Your own 1D-CNN** (see `docs/cnn_guide.md`) |
| `freezeguard/train.py` | Training and evaluation entry point |
| `scripts/` | Download, prepare, and notebook-generation scripts |

## Data (not committed)

| Dataset | Role | People with PD |
|---|---|---|
| MJFF contest data, tDCS FoG (lab) + DeFOG (home) | train / val / test, split by person | 128 |
| FoG-STAR | unseen-dataset test | 22 |
| Daphnet (hip sensor) | unseen-dataset test, literature benchmark | 10 |

Data is downloaded from the original sources by `scripts/download_data.py`. Please cite them;
see `docs/datasets.md`.
