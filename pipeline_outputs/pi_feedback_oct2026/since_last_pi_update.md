# Since the last PI update (deck of Oct 26): what was done and where everything is

The last deck (`pi_update_corrected.pptx`, 12 slides) went up to the arousal-matching check (E24) and the
signal ablation (E22). New since then: **E25, E26, the move to SciNet, E27 and E28**, plus a visit-1 (SHHS1) data
fix, the E22 re-run it caused and the visit-1 retraining.

> **Visit-1 airflow fixed, numbers below are final.** On about two-thirds of visit-1 nights the first E27 run took a
> dead airflow channel (section 6). E27 and E28 were re-run with the right channel into `pipeline_outputs/vetter2`
> and `stride2`; the first run stays in `vetter` and `stride`. Visit 2 came out identical, and on visit 1 only the
> airflow-alone model changed much. **The same mix-up was in the E22 signal comparison shown in the last deck.**
> It is re-run (section 6): visit-1 breathing and full-set scores were 0.02–0.04 too high. The deck
> (`pi_update_corrected.pptx`), `NOTE_TO_PI_corrected.md`, `horizon_test_explained.md` and the experiment log now
> carry the corrected numbers.

### What changed since the earlier version of this file

If an earlier copy of this file was already used for slides, these are the updates:
1. **E27 and E28 visit-1 numbers are final** (the hold warning is gone). E27 visit 1: plain 0.722 → 0.725, within stage
   0.713 → 0.718, strictest 0.657 → 0.660, fair 10-s windows 5 s before 0.596 → 0.597. E28 visit 1, events caught at
   10 false alarms/h: 0.470 / 0.471 / 0.445 → 0.484 / 0.484 / 0.452 (0.1 / 1 / 10 s); chance 0.337 → 0.345;
   isolated 0.197 → 0.206 against chance 0.261 → 0.267. Visit 2 is unchanged everywhere.
2. **E25 now has visit 1** (section 1): no gain from training for the warning on visit 1.
3. **Chin EfficientNet run time** added to E28 (section 5).
4. **The visit-1 airflow problem is explained and fixed** (section 6), and **E22 was re-run** because of it.
5. **Slide 10 of the last deck** ("Adding other signals") had wrong visit-1 numbers: breathing 5 s before 0.59 → 0.55,
   at onset 0.68 → 0.65; all signals 5 s before 0.68 → 0.65. Nothing else in the last deck changed.
6. Suggested slides 2, 10 and 11 below are updated.
7. **New: section 7**, the checks for the paper (E29 whole-night alarms for every model, E30 apneas vs hypopneas, E31
   the airflow channel closed out) and six paper figures.

All paths below are relative to `/Volumes/MAK Drive/kite`. Scores are AUC: 0.50 is chance, 1.00 is perfect.
"Strictest test" means sleep only, same sleep stage, quiet (consolidated) sleep, and no event in the previous
2 minutes. It is the number to put on slides. Full rows with confidence intervals are in
`pipeline_outputs/experiment_log/experiment_table.md` (also `.xlsx` and `.csv`).

---

## 1. E25: does "train the chin network for the warning" hold up? (both visits)

**Question.** E23 re-trained one chin network (EfficientNet) on windows ending 5 s before the event. Does that hold
for every network, for other gaps, and across repeated training runs?

**Result (strictest test, 5 s before the event, original → re-trained):**

| Model | Visit 1, original | Visit 1, re-trained | Visit 2, original | Visit 2, re-trained |
|---|---|---|---|---|
| EfficientNet | 0.551 | 0.549 | 0.530 | 0.551 |
| MobileNet | 0.554 | 0.546 | 0.540 | 0.550 |
| ResNet-50 | 0.558 | 0.554 | 0.533 | 0.550 |
| VGG-16 | 0.537 | 0.530 | 0.527 | 0.545 |
| DCNN | 0.543 | 0.543 | 0.533 | 0.550 |
| Random forest | 0.536 | 0.541 | 0.539 | 0.541 |

- **Visit 2:** every CNN moves up by about +0.01 to +0.03, all in the same direction, but **none survives
  multiple-comparison correction**. All end up at about 0.55.
- **Visit 1:** nothing moves (−0.008 to +0.006); none significant. Visit 1 starts at about 0.55 already.
- Three training seeds, EfficientNet, seed-averaged difference: visit 2 +0.012 [−0.003 to +0.027], visit 1 +0.003
  [−0.003 to +0.009].
- **Take-home:** at most a small learnable pre-onset signal in the chin, not a warning. The chin sits at about 0.55
  5 s before the event on both visits, however it is trained.

**Files:** `analysis/retrain_cnn.py`, and in `pipeline_outputs/v3_retrain/` the files `retrain_paired.csv`,
`retrain_seeds.csv` and `retrain_metrics.csv`.

## 2. E26: where do the EEG and oxygen signals come from? (both visits)

**Question.** EEG and SpO2 kept a quiet-sleep signal 5 s before onset (E22) while the chin did not. What is it,
and are hidden (unscored) arousals behind it?

**Result:**
- **Unscored arousals do not explain it.** A sub-threshold EEG arousal index separates almost nothing (0.512 on
  visit 1, 0.519 on visit 2). Holding it fixed leaves 98–100% of the EEG and chin margin.
- **Part of the EEG signal is lighter sleep within the scored stage:** more beta (0.576, 0.562) and less delta.
- **Part of the oxygen signal is SpO2 oscillation in the minute before:** SpO2 variability (0.561, 0.581), i.e.
  unscored desaturation cycles.
- Most of each signal is still not captured by these simple measurements. All of them together reach 0.590 and
  0.609.

**Files:** `analysis/signal_source.py`, and in `pipeline_outputs/signal_source/` the files `feature_auc.csv`,
`conditioned_auc.csv` and `interpretable_auc.csv`.

## 3. Moved to SciNet (Trillium)

- Account `sarapr06`, allocation `def-azauft`. Code in `/project/def-azauft/sarapr06/kite`; job outputs on
  `/scratch/sarapr06/kite_outputs` (scratch is not backed up, and results are copied back to the drive).
- **All of SHHS downloaded from NSRR to Trillium:** 5,793 visit-1 nights and 2,651 visit-2 nights, 350 GB,
  private folders. The PI OK'd SciNet storage.
- One node has 192 cores. E27 (102 models, then evaluation and whole-night scoring) finished in 1 h 09 min.
- Setup notes: `scinet/README.md`. Scripts: `scinet/*.sh`.

## 4. E27: the Vetter et al. (2023) model, rebuilt on SHHS

**Question.** Vetter et al. predicted neonatal apnea from bedside signals with AUC 0.80. If we rebuild their
method and preprocessing exactly, how does it do on SHHS, and does it survive our fair tests?

**What we did.**
- Followed their published code, not just the paper: one small CNN per signal, scores added together (a "neural
  additive model"), their preprocessing (5 Hz, per-window normalisation, value ranges), their training settings and
  their windowing.
- SHHS has 4 of their 6 signals: airflow, chest+abdomen effort, heart rate, SpO2.
- Both visits, 3 training seeds, plus one-signal versions and our own fair windows.
- Airflow taken from the working channel on visit 1 (section 6).

**Result:**

| AUC | Visit 1 | Visit 2 |
|---|---|---|
| Their setup, 15 s before, plain | 0.725 | **0.802** (matches their 0.80) |
| Same, within sleep stage | 0.718 | 0.732 |
| Same, strictest test | 0.660 | 0.693 |
| Our fair 10-s windows, 5 s before, strictest | 0.597 | 0.600 |
| Chin EMG, same test (E22) | 0.535 | 0.536 |

- **Their headline reproduces on visit 2, but part of it is wake.** 44% of their "normal" windows are wake versus
  15% of pre-event windows.
- **Breathing effort (chest/abdomen) does most of the work.** It alone nearly matches all four signals (0.645 and
  0.688 against 0.660 and 0.693). Airflow alone is weak on both visits (0.583, 0.577).
- **It beats the chin, but much of its margin is the event already starting.** It drops 0.09–0.13 when the window
  ends 5 s before the event instead of at it.
- **Far from the event it still separates a little:** about 0.61–0.65 even 60–150 s before. It recognises
  event-prone stretches of the night rather than the next event.

**Files:** `analysis/vetter_nam.py`; results `pipeline_outputs/vetter2/vetter_metrics.csv` (all AUCs with CIs) and
`vetter_windows.csv` (wake share, signal contributions); one folder per model under `pipeline_outputs/vetter2/<run>/`.
The paper is `~/Downloads/2023.03.14.23287021v1.full (1).pdf`.

## 5. E28: how often should the sliding window move? (runtime vs performance)

**Question.** In a real monitor the 10-s window slides along the night. Does sliding it every 0.1 s catch more
events than every 1 s or 10 s, and what does it cost?

**What we did.**
- Scored every test night (869 visit-1, 397 visit-2) every 0.1 s with the E27 model, then read off strides of 0.1
  to 10 s.
- An alarm fires when the score crosses a threshold. An event counts as caught if an alarm came in the minute
  before it.
- The threshold was set on separate nights for 2, 5 or 10 false alarms per hour.
- **Chance level:** each night's score track shifted in time against its events. Same number of alarms, but blind
  timing.

**Result (10 false alarms per hour):**

| Stride | Caught, visit 1 | Visit 2 | Compute per hour of sleep (1 CPU core) |
|---|---|---|---|
| 0.1 s | 0.484 | 0.400 | 6.0 s |
| 1 s | 0.484 | 0.398 | 0.6 s |
| 10 s | 0.452 | 0.385 | 0.06 s |

| 1-s stride | Visit 1 model | Visit 1 chance | Visit 2 model | Visit 2 chance |
|---|---|---|---|---|
| All events caught | 0.484 | 0.345 | 0.398 | 0.239 |
| Isolated events caught | 0.206 | 0.267 | 0.154 | 0.179 |

- **Sliding faster than every 1–2 s gains nothing** and costs 10× per step finer. A 1-s stride is the sweet spot.
  At 10 s it loses 1.5–3 points.
- **Runtime is not a constraint.** For the breathing model even 0.1 s is about 6 s of compute per hour of sleep,
  2.7 ms per window. The chin EfficientNet costs about six times that (table below) and is still far inside real time.
- **Events are so frequent that blind alarms catch a quarter to a third of them.** The model adds 0.14–0.16 over
  chance overall.
- **But on isolated events (after a quiet stretch) it is *below* chance.** It knows when events cluster, not when
  the next one is coming. This is the same conclusion as for the chin, now for breathing signals too.

**Chin EfficientNet run time** (same nights, timed on Trillium; compute per hour of sleep):

| Stride | Chin, 1 core | Chin, 4 cores | Breathing model, 1 core |
|---|---|---|---|
| 0.1 s | 38.5 s | 12.7 s | 6.0 s |
| 1 s | 3.6 s | 1.2 s | 0.6 s |
| 10 s | 0.36 s | 0.12 s | 0.06 s |

One chin window takes 3.4 ms, against a 100-ms budget at a 0.1-s stride. A 1-s stride is enough for both models.

**Files:** `analysis/stride_sweep.py`; in `pipeline_outputs/stride2/`, `stride_events_v3w10.csv` (sensitivity per
stride and false-alarm rate), `stride_chance_v3w10.csv` (model vs chance), `stride_timing_v3w10_shhs2.csv` and
`stride_timing_chin_shhs2.csv` (run time). Whole-night score tracks are in `pipeline_outputs/stride2/v3w10/<visit>/scores/`.

## 6. Visit-1 airflow channel: a data problem, found and fixed

**Question.** Airflow alone scored 0.53 on visit 1 against 0.58 on visit 2. Why?

**Result.**
- Most visit-1 nights carry two airflow channels: one labelled "AIRFLOW" and a second labelled "NEW AIR", "AUX" or a
  variant. On those nights **the "AIRFLOW" channel is not airflow**: breathing-band power 0.12 against 0.86–0.96 for
  the other channel, and correlation with chest effort 0.11 against 0.4–0.8. It looks like an unconnected input: no
  unit, a near-zero trace with a few dozen distinct values, power near 1–2 Hz and 2–5 Hz.
- Visit 2 has only "AIRFLOW", and it works.
- With the second channel preferred, airflow alone on visit 1 goes from 0.533 to **0.583** (visit 2: 0.577). The
  four-signal model moves by under 0.01, because effort carries it. 179 visit-1 nights have only "AIRFLOW" and still
  use it.
- **Knock-on, E22 re-run.** The E22 signal comparison read the channels in the same wrong order. Re-run on visit 1
  with the right channel (all 30 small models, 3 seeds; 10 minutes on Trillium). Strictest test, visit 1:

  | Signals | First run, at onset | Re-run, at onset | First run, 5 s before | Re-run, 5 s before | Visit 2, 5 s before |
  |---|---|---|---|---|---|
  | Breathing | 0.677 | 0.648 | 0.590 | **0.551** | 0.551 |
  | Chin + breathing | 0.680 | 0.651 | 0.595 | 0.558 | 0.556 |
  | All signals | 0.740 | 0.721 | 0.680 | **0.653** | 0.622 |
  | Chin, EEG, oxygen, ECG | unchanged | | | | |

  Corrected E22, strictest test, both visits (this replaces the table behind slide 10 of the last deck):

  | Signals | Visit 1, at onset | Visit 1, 5 s before | Visit 2, at onset | Visit 2, 5 s before |
  |---|---|---|---|---|
  | Chin only | 0.539 | 0.535 | 0.541 | 0.536 |
  | Breathing (airflow, chest, abdomen) | 0.648 | 0.551 | 0.594 | 0.551 |
  | Chin + breathing | 0.651 | 0.558 | 0.597 | 0.556 |
  | Oxygen | 0.632 | 0.627 | 0.589 | 0.582 |
  | EEG | 0.635 | 0.631 | 0.603 | 0.610 |
  | ECG | 0.524 | 0.522 | 0.494 | 0.492 |
  | All of these | 0.721 | 0.653 | 0.655 | 0.622 |

  Surprise: **the wrong channel made breathing look better, not worse.** The whole drop is on the 562 test nights whose
  channel changed (breathing 5 s before, plain AUC: 0.631 → 0.580; the other nights stay at 0.585). So the unconnected input
  picks up some non-breathing interference (heart or movement, not identified) that carries pre-event information.
  With the right channel, breathing 5 s before onset is identical on both visits (0.551).
- **What the conclusions keep:** breathing still loses most of its edge 5 s early; EEG and oxygen still carry the
  early signal; the chin is unchanged. Training for the warning (E23) still helps breathing on visit 1, but less
  (+0.023 instead of +0.037). ECG now adds a tiny but significant +0.005 to the full set on visit 1.

**Files:** `analysis/airflow_check.py`, `pipeline_outputs/vetter/airflow_check.csv` (per night and channel). E22 re-run:
`analysis/modality_cohort.py`, `scinet/e22_shhs1_job.sh`, results in `pipeline_outputs/modality_ablation/cohorts2/`
(`cohort_metrics.csv`, `cohort_paired.csv`, `early_paired.csv`); the first run stays in `cohorts/`.

## 7. Checks for the paper (E29–E31)

### E29: does any model warn of isolated events over a whole night?

E28's whole-night alarm test (blind alarms at the same rate as the chance level), now for every model: the chin
EfficientNet, the small chin, breathing, oxygen, EEG and all-signal models, and the respiratory model. Model minus
blind alarms with a 95% night bootstrap, at 10 false alarms per hour:

| Model | All events, visit 1 | Visit 2 | Isolated events, visit 1 | Visit 2 |
|---|---|---|---|---|
| Respiratory model (E27) | +0.139 | +0.160 | **−0.062** | **−0.025** |
| Chin EfficientNet | +0.023 | +0.033 | +0.003 (ns) | +0.012 |
| Chin, small model | +0.025 | +0.050 | +0.016 | +0.029 |
| Breathing | +0.038 | +0.039 | **−0.022** | +0.001 (ns) |
| Oxygen | +0.118 | +0.086 | **−0.074** | **−0.028** |
| EEG | **−0.056** | **−0.045** | **−0.061** | **−0.041** |
| All signals | −0.003 (ns) | +0.020 | **−0.042** | **−0.011** |

- **No model gives a useful warning of an isolated event.** The best is the small chin model, 3 points above blind
  alarms (16% caught vs 13%), most likely its arousal signal: an alarm on an arousal sometimes precedes the next event.
- **Oxygen and breathing beat chance overall only by firing in event-dense stretches**, and are below chance on isolated
  events, like the respiratory model in E28.
- **EEG, the best single signal in the window test (0.61–0.63), is below chance even overall.** Its quiet-sleep signal
  does not turn into well-timed alarms over a whole night.

**Files:** `analysis/event_chance.py`, `scinet/e29_job.sh`; `pipeline_outputs/event_chance/event_chance.csv` (and
`event_chance_nights.csv`, score tracks per model).

### E30: apneas against hypopneas

- Hypopneas are 97–98% of the strictest-test positives (visit 1: 4,851 vs 118 apneas; visit 2: 2,226 vs 51), so every
  strictest result is in effect a hypopnea result.
- Apneas are too few for a firm comparison, and no difference repeats on both visits (e.g. chin EfficientNet 5 s before:
  apneas 0.594 vs hypopneas 0.550 on visit 1, 0.537 vs 0.529 on visit 2; intervals overlap).
- Oxygen keeps its 5-s signal for apneas on visit 1 (0.646 vs 0.627), which are scored without an oxygen criterion, so
  that signal is not only SHHS's 4% desaturation rule for hypopneas.

**Files:** `analysis/event_type.py`; `pipeline_outputs/event_type/event_type_auc.csv`.

### E31: the visit-1 "AIRFLOW" channel, closed out

- **3,673 visit-1 nights** carry "AIRFLOW" next to a working second airflow channel; **179** have only "AIRFLOW", and
  **92** of those have only the unconnected input (header range +1 to −1, no unit). Visit 2's "AIRFLOW" works.
- Leaving the 92 nights out (11 test nights) moves no E22 or E27 result by more than **0.001**.
- **What is it?** Against the working channel on 35 nights: 68 distinct values vs 251; no breathing (coherence with
  airflow 0.002), no heart (ECG coherence 0.002), no chin muscle, sound or body position. It looks like an unconnected
  input.
- **But it carries some pre-event information.** Shuffling it across windows lowers the first-run breathing model on
  its nights (strictest at onset 0.697 → 0.639; 5 s before 0.607 → 0.577) and not on the other nights. The source is
  not identified. Every reported number now reads the working channel.

**Files:** `analysis/airflow_check.py` (phases `picks`, `only`, `identify`, `permute`); in `pipeline_outputs/vetter2/`:
`airflow_picks.csv`, `airflow_only_nights.csv`, `airflow_only_sensitivity.csv`, `airflow_identify.csv`,
`airflow_permute.csv`.

### Paper figures (new)

In `pipeline_outputs/paper_analysis/figures/paper/` (PDF and PNG; `python -m analysis.fig_paper`):

| Figure | Shows |
|---|---|
| `fig_signals_onset_vs_5s` | E22: each signal at onset and 5 s before, both visits |
| `fig_retrain_networks` | E25: each chin network, original vs trained 5 s early, both visits |
| `fig_vetter_lag` | E27: strictest AUC against how far before the event (0–150 s) |
| `fig_stride` | E28: events caught and run time against stride |
| `fig_event_chance` | E29: model minus blind alarms, all and isolated events |
| `fig_event_type` | E30: apneas vs hypopneas, 5 s before |

Earlier figures (horizon sweep, stage control, per-patient heterogeneity) are in
`pipeline_outputs/paper_analysis/figures/results/` and `cross_patient/`.

## 8. Next

- Nothing outstanding for this paper's analyses. Open but not needed: what the unconnected visit-1 input picks up.

---

## Suggested slides (picking up after slide 12 of the last deck)

1. **What's new:** E25, E26, SciNet, Vetter replication, stride. One line each.
2. **E25:** the network table above, both visits. Message: "visit 2 +0.01–0.03, visit 1 nothing; none significant;
   chin stays at 0.55."
3. **E26:** three bullets (no hidden arousals; EEG = lighter sleep; SpO2 = oscillation before).
4. **SciNet:** full SHHS on the cluster; 102 models trained and evaluated in about an hour.
5. **E27 setup:** their model in one picture (four signals → four small CNNs → added up), and what we kept from the
   paper.
6. **E27 result:** the 5-row table. Message: "0.80 reproduces, but strictest is 0.66–0.69; 5 s before it is 0.60,
   still above chin (0.54)."
7. **E27 lag:** strictest AUC against how far before the event (0 → 150 s), levelling off at about 0.62.
   Message: "it finds event-prone stretches, not the next event."
8. **E28 stride:** sensitivity against stride (flat to 2 s) next to compute against stride (10× per step), for the
   breathing and chin models. Message: "1-s stride; run time is not the limit."
9. **E28 chance:** model vs chance bars, all events vs isolated. Message: "beats chance overall, below chance on
   isolated events."
10. **Whole-night alarms (E29):** `fig_event_chance`. Message: "no model warns of an isolated event; EEG is below
    chance even overall."
11. **Data check:** the visit-1 airflow channel (0.12 vs 0.9 breathing power), what it changed in E27 (airflow alone
    0.53 → 0.58) and in E22 (breathing 5 s before 0.59 → 0.55, now equal to visit 2). Message: "a mislabelled channel;
    fixed; conclusions hold."
12. **Next steps:** writing the paper; beyond it, a model built for the warning, tested with E29's whole-night test.

Charts for slides 2, 6–10 are in `pipeline_outputs/paper_analysis/figures/paper/` (section 7).
