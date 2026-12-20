| Date | Change | Why |
|---|---|---|
| 2026-12-19 | Trainer and experiment 27 can use the Apple GPU (`FG_DEVICE` setting) | The code only supported NVIDIA GPUs. Doesn't change the method. |
| 2026-12-19 | FoG-STAR: filled gaps up to 0.25 s, split recordings at longer ones, dropped pieces under 6 s | Avoids inventing walking data. Keeps 278,834 of 329,027 samples and 78 of 101 freezes. |
| 2026-12-19 | Repeated experiments 24, 26 and 28 with nothing removed | Checks whether the gap handling changed the findings. |
| 2026-12-19 | Training settings chosen: up to 15 epochs, stop after 5 without improvement, weight decay 0.01, 3 seeds, 80 false alarms/hour budget | The original run settings aren't recorded in the repo. |
| 2026-12-19 | Added a test that smooths detector scores before buzzing (`code/smooth.py`) | To see if it cuts false alarms. Queued, no result yet. |
| 2026-12-19 | Experiment 25 left out | Needs a separate dataset that hasn't been approved for download. |
| 2026-12-19 | Warning: ignore the `back` rows in `results/sens_exp24/results.csv` | With nothing removed, the script had no complete belt data and scored the ankle features under that label. Left out of `trials.csv`. |
| 2026-12-19 | Fixed four bugs: early buzzes double-counted as false, threshold search stopping early, unreachable freezes hidden in the prediction score, ankle results labelled "back" | Scoring and labelling only; they don't change the trained models. The three-run tables below use the ORIGINAL scoring. |
| 2026-12-19 | Analysed false alarms of the original detector on validation people (`results/false_alarms/`) | To decide what to improve. FoG-STAR activity table is descriptive only. |
| 2026-12-19 | Training fairer sampling and faster labels; testing shorter quiet periods | Winner to be chosen on validation people, then scored once on unseen people. |
| 2026-12-19 | Improved detector chosen on validation: fairer sampling, 3 models blended, 3 s quiet period | Mixed on unseen people: contest catches 26.6% -> 31.5% but false alarms 86 -> 97/hour; FoG-STAR worse (23.8% -> 17.9%); Daphnet inconclusive. NOT adopted as a clear improvement. |
| 2026-12-19 | Tried showing trembling-like non-freezing 3x as often in training | Validation, 3 blended models: worse at 80 false alarms/hour (33.8% vs 38.5% caught within 2 s), slightly better at 20 and 40. Not adopted, so not scored on unseen people. |
| 2026-12-19 | Smoothing scores before buzzing | No gain on validation people. Not adopted. |
| 2026-12-19 | Per-person tuning (experiment 19) at equal false alarms | Threshold tuning: contest 24.9% -> 28.4%, no gain on Daphnet, worse on FoG-STAR. Retraining: Daphnet 14.2% -> 31.4%, worse on contest and FoG-STAR. |
| 2026-12-19 | Wrote experiments 29, 30 and 31 | My own designs, since the repo had none with these numbers: 29 gentler per-person retraining, 30 detector plus next-freeze warning, 31 training on a second dataset. Eighteen small tests pass in total. |
| 2026-12-19 | Experiment 30: detector plus next-freeze warning in one belt | Worse than the detector alone on every dataset at the same false-alarm budget (80/hour: contest 66.9% -> 59.0% helped, FoG-STAR 36.1% -> 27.8%, Daphnet 22.5% -> 14.5% with 25% of the budget for the warning). Not adopted. "Helped" = a buzz from 5 s before to 2 s after the start; in bursts, a buzz during one freeze can also count for the next, so these are not comparable with "caught within 2 s". |

