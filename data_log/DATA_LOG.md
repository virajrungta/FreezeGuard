# FreezeGuard data log

Last updated 2026-12-21 11:49. Based on commit 3478e77 of virajrungta/FreezeGuard.
Every number is in `trials.csv`; original output files are in `results/`; my scripts and code edits are in `code/`.

## Changes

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
| 2026-12-20 | Experiment 29: gentler per-person retraining | Retraining only the last layer on a person's first half (chosen on validation people), caught within 2 s at equal false alarms: contest 26.7% -> 29.5% (could be chance), FoG-STAR 17.9% -> 38.5%, Daphnet 14.2% -> 29.9% (95% ranges above zero). Promising, not proven: 12 and 8 people, and FoG-STAR has 39 test freezes. |
| 2026-12-20 | Experiment 29 checks | (1) Resetting each person's alarm level on a little data is what hurt experiment 19: adding it back drops full retraining to 19.3% on contest and 19.7% on FoG-STAR. (2) Retraining the last layer on another person's data gives 25.5% / 23.1% / 18.2%, so most of the gain looks personal, but own minus other is only clear for full retraining. (3) With alarm levels fixed in advance, last layer: FoG-STAR 22.2% at 93 false alarms/hour -> 28.2% at 63 (could be chance), Daphnet 7.2% at 28 -> 19.8% at 41, contest 33.1% at 114 -> 35.2% at 122 (could be chance). |
| 2026-12-21 | Experiment 27: six model types for predicting a freeze 2-5 s ahead (3 runs each, 80 false alarms/hour on validation) | Best on validation: Transformer, 16 s context, also trained on the other time ranges (tf16_mt). Unseen contest people: 14.6% warned (random 4.5%) vs 9.1% for the 4 s CNN; per run 13-16%. FoG-STAR: 8.7% (random 5.8%) and AUROC 0.51, chance level; the 4 s CNN was better there (13.9%, AUROC 0.59). Daphnet: 14.5% (random 8.0%). Self-supervised pretraining did not help. Better on contest only; not usable as a warning. |
| 2026-12-21 | Experiment 31: add one outside dataset to training (25% of windows), test on the other | No gain at equal false alarms: FoG-STAR 35.3% -> 32.9% (adding Daphnet), Daphnet 31.2% -> 30.5% (adding FoG-STAR), contest 26.6% -> 25.0% / 24.2%. As worn, the outside set caught a little more (FoG-STAR 21.0% -> 23.8%, Daphnet 15.6% -> 19.8%), but only by buzzing more often (Daphnet 31 -> 43 false alarms/hour). Not adopted. FoG-STAR (22 people) and Daphnet (10) may be too small to teach anything new. |


## Trials finished

| trial | finished | data | rows |
|---|---|---|---|
| Exp 24 sensors (gaps removed) | 2026-12-19 20:23 | FoG-STAR: 22 people, 78 of 101 freezes | 12 |
| Exp 26 gait signs (gaps removed) | 2026-12-19 20:18 | FoG-STAR: 22 people, 78 of 101 freezes | 12 |
| Exp 26 prediction while walking (gaps removed) | 2026-12-19 20:19 | FoG-STAR: 22 people, 78 of 101 freezes | 4 |
| Exp 28 turn context (gaps removed) | 2026-12-19 20:24 | FoG-STAR: 22 people, 78 of 101 freezes | 20 |
| Exp 24 sensors (nothing removed) | 2026-12-19 20:26 | FoG-STAR: 22 people, all recordings | 6 |
| Exp 26 gait signs (nothing removed) | 2026-12-19 20:24 | FoG-STAR: 22 people, all recordings | 12 |
| Exp 26 prediction while walking (nothing removed) | 2026-12-19 20:25 | FoG-STAR: 22 people, all recordings | 4 |
| Exp 28 turn context (nothing removed) | 2026-12-19 20:28 | FoG-STAR: 22 people, all recordings | 20 |
| Exp 28 buzz on every turn | 2026-12-19 20:24 | FoG-STAR: 78 freezes | 9 |
| Train detect_v1_s0 | 2026-12-19 20:56 | contest_val | 112 |
| Train detect_v1_s1 | 2026-12-19 21:14 | contest_val | 112 |
| Train detect_v1_s2 | 2026-12-19 21:34 | contest_val | 112 |
| Train predict_tiny_s0 | 2026-12-19 21:03 | contest_val | 104 |
| Train predict_tiny_s1 | 2026-12-19 21:18 | contest_val | 104 |
| Train predict_tiny_s2 | 2026-12-19 21:39 | contest_val | 104 |
| Train predict_v1_s0 | 2026-12-19 20:49 | contest_val | 104 |
| Train predict_v1_s1 | 2026-12-19 21:09 | contest_val | 104 |
| Train predict_v1_s2 | 2026-12-19 21:21 | contest_val | 104 |
| Exp 17 re-freeze warning | 2026-12-19 21:47 | daphnet | 384 |
| Exp 18 adapting to new datasets | 2026-12-19 21:51 | daphnet | 108 |
| Exp 19 per-person tuning | 2026-12-19 22:15 | daphnet | 108 |
| Exp 20 gap-aware re-freeze warning | 2026-12-19 21:52 | daphnet | 72 |
| Exp 22 int8 version | 2026-12-19 21:52 | Contest (unseen people) | 54 |
| Smoothing before buzzing | 2026-12-19 21:48 | daphnet | 180 |
| Hard negatives (validation only) | 2026-12-19 22:16 | contest validation, 19 people | 60 |
| Final comparison: improved vs original detector | 2026-12-19 21:51 | Contest (unseen people) | 54 |
| Exp 27 model comparison (prediction) | 2026-12-21 11:19 | Contest (unseen people) | 168 |
| Exp 29 gentler per-person retraining | 2026-12-20 00:05 | Contest (unseen people) | 81 |
| Exp 30 detector + next-freeze warning | 2026-12-19 22:50 | Contest (unseen people) | 200 |
| Exp 31 training on a second dataset | 2026-12-21 11:49 | Contest (unseen people) | 56 |
| Exp 29 checks | 2026-12-20 00:23 | Contest (unseen people) | 210 |

## Main sensor results (AUROC: 0.5 = chance, 1.0 = perfect)

| trial | item | value | low95 | high95 |
|---|---|---|---|---|
| Exp 24 sensors (gaps removed) | detect: movement only (back) | 0.7206 | 0.6549 | 0.8077 |
| Exp 24 sensors (gaps removed) | detect: back | 0.8239 | 0.7707 | 0.8934 |
| Exp 24 sensors (gaps removed) | detect: ankles | 0.8292 | 0.777 | 0.8933 |
| Exp 24 sensors (gaps removed) | detect: ankles + gyro | 0.8724 | 0.828 | 0.9251 |
| Exp 24 sensors (gaps removed) | detect: wrist | 0.8159 | 0.7225 | 0.8758 |
| Exp 24 sensors (gaps removed) | detect: all sensors | 0.8939 | 0.8536 | 0.9437 |
| Exp 24 sensors (gaps removed) | predict: movement only (back) | 0.5738 | 0.497 | 0.6623 |
| Exp 24 sensors (gaps removed) | predict: back | 0.6195 | 0.5439 | 0.7181 |
| Exp 24 sensors (gaps removed) | predict: ankles | 0.7205 | 0.6124 | 0.8074 |
| Exp 24 sensors (gaps removed) | predict: ankles + gyro | 0.7341 | 0.6188 | 0.8114 |
| Exp 24 sensors (gaps removed) | predict: wrist | 0.677 | 0.5639 | 0.7635 |
| Exp 24 sensors (gaps removed) | predict: all sensors | 0.7182 | 0.5812 | 0.8028 |
| Exp 28 turn context (gaps removed) | all moments: belt | 0.6195 | 0.5439 | 0.7181 |
| Exp 28 turn context (gaps removed) | all moments: belt + gyro context | 0.7004 | 0.5983 | 0.796 |
| Exp 28 turn context (gaps removed) | all moments: belt + task & activity (video) | 0.6262 | 0.5483 | 0.7283 |
| Exp 28 turn context (gaps removed) | all moments: belt + gyro + task & activity | 0.7104 | 0.6095 | 0.8075 |
| Exp 28 turn context (gaps removed) | all moments: belt + all + turn ahead (oracle) | 0.7931 | 0.6948 | 0.8722 |
| Exp 28 turn context (gaps removed) | all moments: ankles | 0.7545 | 0.6512 | 0.8487 |
| Exp 28 turn context (gaps removed) | all moments: ankles + gyro context | 0.757 | 0.6427 | 0.8527 |
| Exp 28 turn context (gaps removed) | all moments: ankles + gyro + task & activity | 0.7613 | 0.6372 | 0.86 |
| Exp 28 turn context (gaps removed) | all moments: context only (gyro + task & activity) | 0.7127 | 0.5996 | 0.7922 |
| Exp 28 turn context (gaps removed) | all moments: turn ahead only (oracle) | 0.7666 | 0.7108 | 0.8306 |
| Exp 24 sensors (nothing removed) | detect: ankles | 0.8428 | 0.7978 | 0.8972 |
| Exp 24 sensors (nothing removed) | detect: ankles + gyro | 0.8726 | 0.8304 | 0.9177 |
| Exp 24 sensors (nothing removed) | detect: wrist | 0.8155 | 0.7505 | 0.8642 |
| Exp 24 sensors (nothing removed) | predict: ankles | 0.719 | 0.6183 | 0.8063 |
| Exp 24 sensors (nothing removed) | predict: ankles + gyro | 0.7168 | 0.6217 | 0.802 |
| Exp 24 sensors (nothing removed) | predict: wrist | 0.6345 | 0.548 | 0.6993 |
| Exp 28 turn context (nothing removed) | all moments: belt | 0.672 | 0.6033 | 0.7572 |
| Exp 28 turn context (nothing removed) | all moments: belt + gyro context | 0.7375 | 0.6588 | 0.8185 |
| Exp 28 turn context (nothing removed) | all moments: belt + task & activity (video) | 0.6992 | 0.6301 | 0.7785 |
| Exp 28 turn context (nothing removed) | all moments: belt + gyro + task & activity | 0.7387 | 0.6572 | 0.8215 |
| Exp 28 turn context (nothing removed) | all moments: belt + all + turn ahead (oracle) | 0.8253 | 0.7459 | 0.8901 |
| Exp 28 turn context (nothing removed) | all moments: ankles | 0.7312 | 0.6322 | 0.8245 |
| Exp 28 turn context (nothing removed) | all moments: ankles + gyro context | 0.7445 | 0.6396 | 0.8409 |
| Exp 28 turn context (nothing removed) | all moments: ankles + gyro + task & activity | 0.7476 | 0.6365 | 0.8472 |
| Exp 28 turn context (nothing removed) | all moments: context only (gyro + task & activity) | 0.719 | 0.6325 | 0.7909 |
| Exp 28 turn context (nothing removed) | all moments: turn ahead only (oracle) | 0.7743 | 0.7247 | 0.83 |
