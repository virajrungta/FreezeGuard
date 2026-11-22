# FreezeGuard: dataset survey

_Last updated 2026-11-21. Each fact is marked **verified** (read on the dataset's own page or paper) or **check** (secondary source, or not yet confirmed)._

## Final shortlist

| Rank | Dataset | Role in FreezeGuard | Why |
|---|---|---|---|
| **1** | **MJFF / TLVMC contest data** (tDCS FoG + DeFOG), Zenodo copy | **Main training data** | By far the largest: 128 people with PD, **~4,800 labelled freezes (~665 min)**, lower back, lab + home. **CC BY 4.0, open, includes test labels.** |
| **2** | **FoG-STAR** (2026) | **Main held-out test set** | Independent group and device; lower-back sensor; 101 freezes with onset/offset and severity; CC BY 4.0. |
| **3** | **Daphnet** (2010) | **Literature benchmark / second held-out set** | The dataset most published FoG papers report on, so judges can compare. Trunk sensor; CC BY 4.0. |
| **4** | **Contest daily-living** + **PhysioNet LTMM** | **Pretraining (unlabelled)** | ~7 days × 65 PD (contest) + 3 days × 71 older adults (LTMM), both lower back. Open licences. |
| 5 | **WearGait-PD** (2026) | Optional extra held-out set | 145 freezes / 12 PD; free Synapse account needed. |
| 6 | **Turning-in-place** (figshare, 2022) | Optional "ankle sensor" experiment | Shank only, so not part of the main lower-back result. CC0. |
| — | Multimodal FoG (Zhang/Li), PPMI, CuPiD, UK Biobank | Skip | See below. |

**Common format:** **lower-back 3-axis accelerometer only** (the contest data has no gyroscope), resampled to **64 Hz**, in units of g. Every dataset in ranks 1–5 has a lower-back/trunk sensor.

**Held-out test plan:** train on the contest data and test on FoG-STAR and Daphnet, which the model never sees. Optionally also hold out DeFOG (home) versus tDCS (lab) to test lab-to-home transfer. Report the small sets (Daphnet, WearGait) next to the main result, not as the only evidence.

## Dataset details

### 1. MJFF / TLVMC contest data: tDCS FoG and DeFOG (verified, Salomon et al., *Nat. Commun.* 2024)

| | tDCS FoG | DeFOG |
|---|---|---|
| People with PD | **71** | **57** |
| Setting | Lab, videotaped FoG-provoking tests, ON and (if agreed) OFF meds; multi-site RCT | **Home**, FoG-provoking protocol, ON and OFF meds; multi-centre trial |
| Sensor | APDM Opal, 3-axis accelerometer, lower back | Axivity AX3/AX6, 3-axis accelerometer, lower back |
| Rate | 128 Hz | 100 Hz |

- **Labels:** per-sample Start Hesitation / Turn / Walking FoG (plus "notype"), annotated from video by trained experts. Across all contest data: **4,818 freezes, 665 min** (Turn 2,887; Walk 723; Start hesitation 176; notype 1,032). Kinetic/akinetic labels also exist.
- **Access and licence:** Zenodo record **10.5281/zenodo.10959560**, "Competition Dataset.zip" (1.1 GB), **Open, CC BY 4.0**, and it **includes the test data**. This avoids the Kaggle competition rules. (A newer version of the record exists; use the latest.)
- **Watch out:**
  - In the Kaggle splits, a few tDCS FoG subjects appear in both train and test, so **re-split by subject ID ourselves**.
  - The daily-living recordings come from DeFOG patients, so don't pretrain on someone's daily data and then claim they're "unseen" in a DeFOG test.
  - Whether any tDCS FoG and DeFOG participants overlap is not stated (**check** the subject metadata).

### 2. FoG-STAR (verified, *Sci. Data* 2026)

- 22 people with PD, all OFF medication; **101 freezes** with video onset/offset, severity 1–3 (shuffling / trembling / akinesia), 7 activity classes.
- 4 Nordic Thingy:52 IMUs (accelerometer and gyroscope): both ankles, **lower back L3–L5**, wrist. **60 Hz.**
- Structured tasks (TUG, doorway, 360° turns). CSV files (~120 MB).
- **CC BY 4.0**, open Zenodo download: 10.5281/zenodo.17838806.

### 3. Daphnet (verified, UCI)

- 10 people with PD (2–3 never freeze; **check** per subject). Lab, Tel Aviv, 2008.
- 3 accelerometers: ankle, thigh, **trunk**; 64 Hz (original paper, **check**). Per-sample label 0/1/2 (2 = freeze).
- **CC BY 4.0**, direct 20 MB zip.

### 4. Pretraining data

- **Contest daily-living** (verified): 65 lower-back recordings (45 DeFOG patients + 20 PD without FoG), up to 7 days each, 100 Hz, unlabelled. Assumed to be in the same Zenodo zip (**check** when downloading).
- **PhysioNet LTMM** (verified): 71 community-dwelling older adults without PD, 3 days, lower-back 3D accelerometer, faller/non-faller labels, 20.8 GB, **ODC-BY 1.0**.

### 5. WearGait-PD (*Sci. Data* 2026)

- 13 Xsens IMUs on the body plus pressure insoles; export at 100 Hz. **145 freezes across 12 PD participants** in the published version (the preprint said 41 across 5).
- Free Synapse account (syn52540892); licence reported as CC BY 4.0 (**check** on Synapse). FoG is a small part of a broader gait dataset.

### 6. Turning-in-place FoG (verified, *Front. Neurosci.* 2022)

- 35 people with PD (~22 froze during the task); **1,611 s of FoG**; per-sample labels from 2 specialists; video included.
- 1 Physilog 5 IMU on the **shank**, 128 Hz. Lab, ON medication, 2-min 360° turns.
- **CC0**, figshare 10.6084/m9.figshare.14984667.

## Skipped

- **Multimodal FoG (Zhang/Li 2022, Mendeley):** 12 PD participants, CC BY 4.0, but accelerometer placement and rate are unconfirmed, and it's mainly an EEG/EMG dataset. Add only if it turns out to have a lower-back accelerometer.
- **PPMI** (suggested by Prof. Neil Oxtoby, UCL): its sensor data is a **wrist-worn** Verily watch (100 Hz, worn at home for up to 2.5 years) with **no FoG labels**. Raw data is Tier 3: a separate request form plus committee review (~30 days), and about 19 TB. A gait substudy exists, but its sensors and labels are unconfirmed. Mention in the proposal as considered and rejected; could be a future "works from a watch?" extension.
- **CuPiD:** not openly downloadable.
- **PhysioNet Gait in PD:** force insoles only, no FoG labels.
- **UK Biobank:** needs an application, too slow for the fair.
- **Lead not followed up:** "Delgado 2025", 21 participants, ankle IMU, semi-structured daily activities with FoG labels. Cited in a review; availability unknown.

## Things the literature warns about

- **Cross-dataset results drop sharply.** Models that score near-perfectly in the lab fall a lot on new datasets or daily life. That's why the held-out test is the headline result.
- **There's no agreed pre-FoG window.** Report performance across several warning horizons (for example 1, 2, 3 and 5 s) rather than just one.
- **The labelling definition matters** (event-based versus period-based FoG). State which one you use.

## Findings from reading the actual files (2026-11-21)

- **Device decision: lower-back belt.** Everything below is converted to lower-back acceleration only.
- **Contest zip licence:** the zip's own `LICENSE.txt` says **Apache 2.0** (copyright CMCM, Tel Aviv
  Sourasky Medical Center), while the Zenodo record says CC BY 4.0. Both are permissive. Cite the
  paper and keep the licence notice.
- **Contest units:** tDCS FoG is in **m/s²**, DeFOG and notype are in **g**. The vertical axis is
  about −1 g at rest, and that's the convention we use for every dataset.
- **Contest test labels** come from `official solution.csv`. Rows marked `Ignored` weren't scored and
  are treated as unlabelled. DeFOG training files are only labelled where `Valid` and `Task` are both true.
- **Contest daily-living data** is two zips of ~31 GB each in the latest Zenodo version
  (10.5281/zenodo.12565292). It isn't downloaded by default.
- **FoG-STAR:** timestamps are in **seconds**, though the README says ms. The back sensor has
  `x` = vertical (−1 g at rest), and the gait-rhythm check confirms `y` = side to side (ml/v ratio 0.50).
- **Daphnet:** 64 Hz confirmed, **237 freezes, 8 of 10 people** (subjects 4 and 10 never freeze).
  Its "trunk" sensor is actually on the **hip**. Vertical is +1 g at rest, so it's flipped. Its two
  horizontal axes can't be told apart from gait rhythm, so the documented labels are kept.

## Open questions

1. ~~Confirm the Zenodo zip has raw series, labels and subject IDs~~: yes (train, public and private test sets, plus metadata).
2. Any tDCS FoG ↔ DeFOG participant overlap? The data card from notebook 1 reports it.
3. ~~Per-subject FoG counts for Daphnet~~: done (above).
4. Does the fair's review committee need anything for de-identified public data? (Ask the professor.)

## Sources

- Contest paper (Salomon et al., Nat. Commun. 2024): https://pmc.ncbi.nlm.nih.gov/articles/PMC11156937/
- Contest data (Zenodo): https://zenodo.org/records/10959560 · Kaggle: https://www.kaggle.com/competitions/tlvmc-parkinsons-freezing-gait-prediction
- MJFF FoG data dictionary: https://zenodo.org/records/12548174
- FoG-STAR: https://pmc.ncbi.nlm.nih.gov/articles/PMC12946194/ · https://zenodo.org/records/17838806
- Daphnet: https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait
- Turning-in-place: https://pmc.ncbi.nlm.nih.gov/articles/PMC8904564/
- WearGait-PD: https://pmc.ncbi.nlm.nih.gov/articles/PMC13009270/ · https://cdrh-rst.fda.gov/weargait-pd-wearables-dataset-gait-parkinsons-disease-and-age-matched-controls
- Multimodal FoG: https://data.mendeley.com/datasets/r8gmbtv7w2/3
- PhysioNet LTMM: https://physionet.org/content/ltmm/
- PPMI: https://pmc.ncbi.nlm.nih.gov/articles/PMC12174331/ · https://www.ppmi-info.org/sites/default/files/docs/PPMI%20Data%20Access%20Guidelines.pdf · https://www.ppmi-info.org/sites/default/files/docs/PPMI%20Data%20User%20Guide.pdf · https://casrai.org/guides/ppmi
- Cross-dataset and pre-FoG caveats: https://www.mdpi.com/1424-8220/26/4/1352 · https://www.medrxiv.org/node/1142384 · https://uwspace.uwaterloo.ca/bitstream/10012/17634/3/Pardoel_Scott.pdf
- Review of FoG datasets: https://pmc.ncbi.nlm.nih.gov/articles/PMC12389820/
