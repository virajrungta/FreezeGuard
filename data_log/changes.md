| Date | Change | Why |
|---|---|---|
| 2026-12-19 | Trainer and experiment 27 can use the Apple GPU (`FG_DEVICE` setting) | The code only supported NVIDIA GPUs. Doesn't change the method. |
| 2026-12-19 | FoG-STAR: filled gaps up to 0.25 s, split recordings at longer ones, dropped pieces under 6 s | Avoids inventing walking data. Keeps 278,834 of 329,027 samples and 78 of 101 freezes. |
| 2026-12-19 | Repeated experiments 24, 26 and 28 with nothing removed | Checks whether the gap handling changed the findings. |
| 2026-12-19 | Training settings chosen: up to 15 epochs, stop after 5 without improvement, weight decay 0.01, 3 seeds, 80 false alarms/hour budget | The original run settings aren't recorded in the repo. |
| 2026-12-19 | Added a test that smooths detector scores before buzzing (`code/smooth.py`) | To see if it cuts false alarms. Queued, no result yet. |
| 2026-12-19 | Experiment 25 left out | Needs a separate dataset that hasn't been approved for download. |
| 2026-12-19 | Warning: ignore the `back` rows in `results/sens_exp24/results.csv` | With nothing removed, the script had no complete belt data and scored the ankle features under that label. Left out of `trials.csv`. |

