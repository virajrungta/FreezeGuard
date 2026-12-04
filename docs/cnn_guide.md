# Building your own 1D-CNN

Your network goes in **`freezeguard/my_cnn.py`**. Everything else (data, labels, splits,
scoring, the freeze-index baseline) is already done, so you only design the network.

## The contract

| | Shape | Meaning |
|---|---|---|
| Input | `[batch, 3, 256]` | 4 s of lower-back acceleration in g at 64 Hz: vertical, side-to-side, forward-back |
| Output | `[batch]` | One raw score per window. Higher = "a freeze will start in 2 to 5 s". No sigmoid at the end. |
| Size | ≤ ~200,000 parameters | So it fits the belt's chip as int8 (~200 KB) |

## The loop

1. **Edit** `freezeguard/my_cnn.py`.
2. **Check** it on your laptop (seconds, no data needed):
   ```bash
   python scripts/check_model.py my_cnn
   ```
   It checks the output shape, the size against the chip budget, the speed, and whether the
   network can learn a simple made-up "trembling" task. All four should say OK.
3. **Commit and push** to GitHub.
4. **Train** on Kaggle: in your copy of the training notebook set `MODEL = "my_cnn"` and a new
   `RUN_NAME` (your initials + what changed), then **Save Version → Save & Run All**.
5. **Record** the run in your results sheet: who, date, `RUN_NAME`, what changed, and the
   `fogstar` / `daphnet` rows (sensitivity, FA_per_hour, AUPRC).

To compare, train `MODEL = "tinyfognet"` once with the same settings. Every run also reports
the freeze index, so each results table already has the baseline in it.

## Design decisions to make (and write down why)

Keep a short design log in your lab notebook: what you tried, what happened, what you kept.

- **Gravity and posture.** The vertical axis sits near −1 g. Do you remove each window's mean
  first, or let the network learn to ignore it?
- **First layer.** How wide should its kernels be? At 64 Hz one cycle of 3–8 Hz trembling lasts
  8–21 samples, and one step lasts about 30 samples.
- **Depth and width.** How many conv layers and filters? More isn't always better on ~130 people.
- **Shrinking time.** Stride, pooling, or both, and how fast?
- **Normalisation and regularisation.** Batch norm? Dropout? Where?
- **Ending.** Global average pool, max pool, or flatten + linear? Which one helps
  explainability (Grad-CAM needs the last conv layer to keep a time axis)?
- **Explainable by design (optional).** Could the first layer be a set of band-pass filters
  whose frequencies you can read off?

## Fair rules of thumb

- **Change one thing at a time**, so you know what caused a difference.
- **Pick the final design using contest-val only.** FoG-STAR and Daphnet are the final exam:
  looking at them while choosing the design makes the result look better than it is.
- **Run the final versions with 3 seeds** (`SEED = 0, 1, 2`) and report the average and spread.
