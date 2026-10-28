# The onset-timing test, explained from the beginning

*Who this is for:* anyone opening this project for the first time. It explains what the project asks, what was
already known, what this piece of work did and why, every check that was run, what came out, and what it does and
does not mean. Every number below is computed from the result files by `scripts/write_horizon_explainer.py`; none
was typed by hand.

---

## 1. The project in one paragraph

People with obstructive sleep apnea repeatedly stop breathing (an **apnea**) or breathe much less (a **hypopnea**)
during sleep, usually because the upper airway collapses. In a sleep study (**polysomnography**, PSG) many signals are
recorded overnight, and a technician marks where each event starts and ends. One of those signals is the **chin
EMG**: a small electrode pair under the chin that measures the electrical activity of the muscles that help keep the
airway open. The project asks: **does the chin EMG change in the seconds *before* an event starts, enough for a
computer to warn that one is coming?** The data are the Sleep Heart Health Study (SHHS): visit 1 (SHHS1, about 5,800
nights) and visit 2 (SHHS2, 2,651 nights), downloaded from the National Sleep Research Resource.

## 2. Words used below

| Term | Meaning here |
|---|---|
| Window | A short piece of the chin-EMG signal, here 10 seconds long. |
| Positive window | A window just before a scored obstructive or mixed apnea or hypopnea (central apneas are not targets). |
| Negative window | A window from event-free sleep in the same person, at the same sleep stage as a positive. |
| Model | A trained classifier that gives each window a score between 0 and 1 ("how likely is an event coming"). Six were tested: five image networks that read a picture of the signal's frequency content (EfficientNet-B0, MobileNetV2, ResNet-50, VGG-16 on spectrograms; a smaller CNN, "DCNN", on wavelet scalograms) and a random forest on 13 hand-made muscle features. |
| ROC-AUC (AUC) | The chance that a randomly chosen positive window gets a higher score than a randomly chosen negative one. 0.50 is a coin toss, 1.00 is perfect. |
| Within-stage AUC | The same, but positives are only compared with negatives from the same sleep stage, so sleep stage cannot help. |
| Strictest test | Positives in quiet ("consolidated") sleep with no arousal or wake in the 90 s before and no breathing event in the 120 s before the window, compared with negatives that are also in quiet sleep. This is the hardest and fairest version of the question. |
| 95% CI | The range the true AUC is likely to be in, from a **bootstrap**: the people in the test set are resampled with replacement 1,000 times and the AUC recomputed each time. |
| Horizon | How many seconds before the scored event start the window ends. The original analysis used 0 s (window ends exactly at the start). |
| v3 | The corrected way of choosing windows used for the current results (section 3). |

## 3. What was already known before this work

The first version of the analysis ("v2") reported AUCs of about 0.65-0.74. Six problems inflated those numbers (most
importantly: the "normal" windows were often from wake while the "pre-event" windows were often from REM sleep, so a
model could score well just by recognising sleep stage). A corrected design, **v3**, fixed them: windows only from
sleep, each positive paired with a negative of the same stage from the same person, at least 15 s free of any
previous event before each positive, at most 40 pairs per person. Under v3 the CNNs score
0.593 to 0.618 and the random forest 0.570 to 0.581 on all
windows, and about 0.55 to 0.58 on the strictest test (experiment log E14, E15). In other words:
slightly better than chance, and mostly because some event windows follow a brief awakening.

## 4. The question this work answers

Technicians mark event starts by eye and to within a few seconds. A 10-s window that ends *exactly* at the marked
start may therefore already contain the first second or two of the event itself. If the models were partly
detecting the event (not predicting it), the v3 numbers would overstate the "warning" signal. The test: **move each
window earlier, so it ends some seconds before the marked start, and see whether the score holds up.** The primary
question was a 5-s gap; to understand the shape of any change, gaps of 1, 2, 3 and 10 s were added.

## 5. What was done, step by step

### 5.1 A new option in the window code
`pipeline/windows_v3.py` gained a setting, `horizon_sec`. With a horizon of h seconds, a positive window covers
[start − h − 10 s, start − h]. The v3 rule "at least 15 s free of any previous event" is applied before the
*window's* start, so a 5-s horizon needs 30 s without events before the marked start. With h = 0 the code does
exactly what it did before; the random seed only changes when h > 0, so the original windows are reproduced
bit for bit (checked below).

### 5.2 Building the shifted windows without changing anything else
* **Same people:** the same test patients as the v3 results (the same `split.json` files), with the
  195 studies scored only as sleep/wake excluded as before. That is 2187 recordings in total.
* **Same negative windows:** the normal windows were reused exactly, including their saved scores. Nothing about
  them was resampled.
* **Same events:** each original positive was moved earlier. If the moved window broke a v3 rule (an earlier event
  now too close, or part of the window in wake) it was dropped, not replaced, so each horizon tests a subset of the
  same events. How many were dropped:

| Horizon | Positives at 0 s | Positives kept | Dropped | Earlier event too close | Touches wake | Other |
|---|---|---|---|---|---|---|
| 1 s | 82134 | 79303 | 3.4% | 2608 | 223 | 0 |
| 2 s | 82134 | 76758 | 6.5% | 4934 | 442 | 0 |
| 3 s | 82134 | 74298 | 9.5% | 7164 | 671 | 1 |
| 5 s | 82134 | 69938 | 14.8% | 11130 | 1065 | 1 |
| 10 s | 82134 | 61370 | 25.3% | 18853 | 1909 | 2 |

* **Same signal processing:** the EMG was loaded, filtered and converted to spectrograms, wavelet scalograms and
  muscle features with the same code the models were trained on.

### 5.3 Checking the original pipeline was reproduced exactly
For every one of the 2187 recordings, the original (0-s) windows were rebuilt from the raw EDF file and compared
with the stored ones:
* window positions, labels and sleep stages: identical in all 2187 recordings at every horizon;
* muscle features: identical (largest difference 0);
* spectrograms: largest difference 7.6e-05 on a 0-1 scale (rounding in a newer SciPy), which moves
  model scores by less than 1e-5;
* wavelet scalograms: at first **they did not match** (differences up to about 0.9). The cause was a change in the
  PyWavelets library: the stored scalograms were made with an internal setting `precision=10`, and the installed
  version now defaults to 12. Using 10 reproduced the stored scalograms (largest difference
  1.7e-06), and `pipeline/representations/scalogram.py` now sets it explicitly so that any new
  scalograms match the trained DCNN. Without this fix the DCNN would have been scored on the wrong input.

### 5.4 Scoring
The saved v3 models were used as they are; nothing was retrained. Positives at 5 s were scored on the CPU exactly
as `analysis/v3_scores.py` does; the other horizons were scored on the Mac GPU, which gives the same scores to about
1e-5. As a check, 300 of the reused negative windows per model and horizon were scored again and compared with their
saved scores: the largest difference over all 90 checks was 4.5e-06.

### 5.5 Evaluation
Exactly as for the v3 results: AUC on all windows, within-patient AUC, and the context groups (all windows,
quiet vs quiet, strictest, after-an-arousal vs quiet) with within-stage AUC. Window context is judged at the window's
end. Software: Python 3.12.6, NumPy 2.5.1, SciPy 1.18.0, PyWavelets 1.8.0, PyTorch 2.13.0, scikit-learn 1.9.0, pandas 3.0.5. Bootstrap seed 42.

### 5.6 Extra checks added so the result can stand up in a paper
1. **Paired test of the change.** Rather than comparing two separate confidence intervals by eye, the change itself
   (AUC 5 s before minus AUC at the start) gets a confidence interval and p-value from one bootstrap applied to both
   at once. This is valid because both use the same people and the same negative windows.
2. **Same events at both horizons.** Some positives drop out when the window moves, and the ones that drop out are
   different (they have an earlier event nearby). To separate "the window moved" from "the set of events changed",
   the change was also measured on only the events present at both horizons.
3. **Sweep over 1, 2, 3, 5 and 10 s on one common set of events**, to see the shape of any change.
4. **Hypopneas and apneas separately.** 94.2% of the combined test positives are hypopneas, whose start is a gradual fall
   in airflow and the hardest to time.
5. **Multiple testing.** 108 paired tests were run at 5 s; p-values are also given after Holm correction.
6. **People, not recordings, as the unit.** The combined test set holds both visits of some people
   (1209 recordings from 843 people). Those two recordings are not independent, so the
   bootstrap now resamples people. For SHHS1 or SHHS2 alone this changes nothing; for the combined set the CIs got
   slightly wider. The point estimates did not change.

### 5.7 Corrections to earlier results found along the way
* **Strictest test:** it had silently excluded positives that were the first event of the night (no earlier event to
  measure a gap from), although those are the most isolated events. They are now included. This moved the strictest
  AUCs by at most a few thousandths; all other results were unchanged.
* **Bootstrap:** person-level resampling (5.6.6) and 1,000 replicates everywhere (the context table used 500).
* **Scalogram precision:** fixed in the pipeline (5.3).
* **Other signals (E19):** the multi-signal comparison had used a different "quiet sleep" definition (compared with all
  negatives rather than quiet ones, plain AUC, first-of-night events left out). It was re-scored with the same
  definition as here, using the same saved models (`analysis/modality_reeval.py`); its windows were first rebuilt and
  matched the stored ones row for row (395 recordings), and the saved models reproduce the published E19 numbers to
  7e-08. Results in 6.3.

## 6. Results

### 6.1 At 5 s before the start

| Dataset | Model | Strictest, at onset | Strictest, 5 s before | Change [95% CI] | All windows, at onset | All windows, 5 s before |
|---|---|---|---|---|---|---|
| SHHS1 | EfficientNet-B0 | 0.565 [0.554-0.577] | 0.551 [0.540-0.563] | -0.014 [-0.024 to -0.005] | 0.610 [0.604-0.617] | 0.601 [0.595-0.607] |
| SHHS1 | MobileNetV2 | 0.568 [0.557-0.579] | 0.554 [0.543-0.565] | -0.014 [-0.023 to -0.006] | 0.614 [0.607-0.620] | 0.605 [0.598-0.611] |
| SHHS1 | ResNet-50 | 0.570 [0.559-0.580] | 0.558 [0.547-0.569] | -0.012 [-0.020 to -0.003] | 0.614 [0.607-0.620] | 0.602 [0.596-0.608] |
| SHHS1 | VGG-16 | 0.548 [0.536-0.560] | 0.537 [0.525-0.549] | -0.011 [-0.020 to -0.002] | 0.596 [0.590-0.602] | 0.590 [0.584-0.596] |
| SHHS1 | DCNN (scalogram) | 0.555 [0.544-0.568] | 0.543 [0.531-0.555] | -0.012 [-0.021 to -0.003] | 0.593 [0.587-0.599] | 0.588 [0.581-0.594] |
| SHHS1 | Random forest (sEMG features) | 0.542 [0.531-0.553] | 0.536 [0.524-0.547] | -0.006 [-0.015 to +0.003] | 0.581 [0.575-0.588] | 0.583 [0.576-0.589] |
| SHHS2 | EfficientNet-B0 | 0.558 [0.541-0.575] | 0.530 [0.514-0.546] | -0.028 [-0.047 to -0.011] | 0.605 [0.596-0.614] | 0.577 [0.567-0.587] |
| SHHS2 | MobileNetV2 | 0.560 [0.544-0.578] | 0.540 [0.524-0.557] | -0.020 [-0.037 to -0.005] | 0.611 [0.602-0.621] | 0.593 [0.584-0.602] |
| SHHS2 | ResNet-50 | 0.566 [0.550-0.582] | 0.533 [0.517-0.550] | -0.033 [-0.050 to -0.016] | 0.608 [0.598-0.617] | 0.585 [0.576-0.594] |
| SHHS2 | VGG-16 | 0.553 [0.538-0.570] | 0.527 [0.512-0.543] | -0.027 [-0.042 to -0.010] | 0.601 [0.592-0.611] | 0.576 [0.566-0.585] |
| SHHS2 | DCNN (scalogram) | 0.563 [0.548-0.580] | 0.533 [0.517-0.550] | -0.030 [-0.049 to -0.013] | 0.606 [0.597-0.615] | 0.574 [0.565-0.583] |
| SHHS2 | Random forest (sEMG features) | 0.544 [0.527-0.560] | 0.539 [0.523-0.555] | -0.005 [-0.019 to +0.009] | 0.570 [0.562-0.579] | 0.581 [0.572-0.591] |
| Combined | EfficientNet-B0 | 0.575 [0.564-0.584] | 0.552 [0.542-0.562] | -0.022 [-0.031 to -0.013] | 0.616 [0.611-0.622] | 0.597 [0.591-0.603] |
| Combined | MobileNetV2 | 0.580 [0.570-0.589] | 0.556 [0.547-0.566] | -0.024 [-0.032 to -0.015] | 0.610 [0.605-0.616] | 0.599 [0.593-0.604] |
| Combined | ResNet-50 | 0.575 [0.566-0.585] | 0.557 [0.548-0.567] | -0.018 [-0.026 to -0.009] | 0.618 [0.612-0.624] | 0.599 [0.593-0.604] |
| Combined | VGG-16 | 0.563 [0.553-0.573] | 0.542 [0.532-0.552] | -0.021 [-0.030 to -0.013] | 0.602 [0.597-0.608] | 0.586 [0.580-0.591] |
| Combined | DCNN (scalogram) | 0.562 [0.553-0.571] | 0.547 [0.537-0.556] | -0.016 [-0.023 to -0.008] | 0.599 [0.593-0.604] | 0.584 [0.579-0.590] |
| Combined | Random forest (sEMG features) | 0.548 [0.538-0.558] | 0.540 [0.530-0.551] | -0.008 [-0.015 to +0.000] | 0.580 [0.575-0.586] | 0.581 [0.576-0.587] |

*Change* is horizon 5 minus horizon 0 on each horizon's own test set; the CI comes from the paired bootstrap.

* Every CNN scored lower in every dataset, on all windows (-0.033 to -0.005) and on the strictest test
  (-0.033 to -0.011).
* On the **same events**, the strictest-test drop stays (-0.030 to -0.007); its paired CI excludes zero for
  14 of 15 CNNs. After Holm correction over all 108 tests, the drop stays
  significant (adjusted p < 0.05) for 5 of 5 CNNs in the combined cohort and 1 of 10 in the single cohorts
  (with 1,000 replicates the smallest possible unadjusted p is about 0.002, which makes Holm over 108 tests very strict).
* On SHHS1 **all windows**, the drop mostly disappears on the same events
  (-0.004 to +0.002): there it came from which events survived the shift, not from the shift.
* Hypopneas alone behave like the whole set (same events, all windows: -0.026 to +0.002). Apneas are too few in
  each cohort to say much on their own; in the combined set they also drop (-0.020 to -0.014).
* The random forest does not drop on all windows (+0.001 to +0.011); on the same events it even rises slightly
  (+0.007 to +0.015).

### 6.2 The sweep: how the strictest-test AUC changes with the gap

![Horizon sweep](../paper_analysis/figures/results/fig_horizon_sweep.png)

Strictest-test within-stage AUC on one common set of events (the same events at every gap):

| Dataset | Model | 0 s | 1 s | 2 s | 3 s | 5 s | 10 s |
|---|---|---|---|---|---|---|---|
| SHHS1 | EfficientNet-B0 | 0.565 | 0.560 | 0.559 | 0.558 | 0.553 | 0.544 |
| SHHS1 | MobileNetV2 | 0.568 | 0.559 | 0.559 | 0.561 | 0.556 | 0.550 |
| SHHS1 | ResNet-50 | 0.570 | 0.557 | 0.556 | 0.559 | 0.559 | 0.544 |
| SHHS1 | VGG-16 | 0.548 | 0.543 | 0.542 | 0.540 | 0.541 | 0.532 |
| SHHS1 | DCNN (scalogram) | 0.555 | 0.547 | 0.545 | 0.543 | 0.545 | 0.533 |
| SHHS1 | Random forest (sEMG features) | 0.542 | 0.542 | 0.542 | 0.540 | 0.536 | 0.534 |
| SHHS2 | EfficientNet-B0 | 0.558 | 0.539 | 0.544 | 0.549 | 0.532 | 0.527 |
| SHHS2 | MobileNetV2 | 0.560 | 0.552 | 0.554 | 0.554 | 0.542 | 0.539 |
| SHHS2 | ResNet-50 | 0.566 | 0.544 | 0.546 | 0.561 | 0.536 | 0.536 |
| SHHS2 | VGG-16 | 0.553 | 0.540 | 0.544 | 0.546 | 0.530 | 0.531 |
| SHHS2 | DCNN (scalogram) | 0.563 | 0.546 | 0.542 | 0.546 | 0.537 | 0.525 |
| SHHS2 | Random forest (sEMG features) | 0.544 | 0.539 | 0.537 | 0.541 | 0.542 | 0.534 |
| Combined | EfficientNet-B0 | 0.575 | 0.559 | 0.558 | 0.561 | 0.554 | 0.544 |
| Combined | MobileNetV2 | 0.580 | 0.559 | 0.559 | 0.562 | 0.557 | 0.547 |
| Combined | ResNet-50 | 0.575 | 0.559 | 0.559 | 0.564 | 0.559 | 0.550 |
| Combined | VGG-16 | 0.563 | 0.548 | 0.548 | 0.552 | 0.545 | 0.538 |
| Combined | DCNN (scalogram) | 0.562 | 0.549 | 0.552 | 0.548 | 0.547 | 0.540 |
| Combined | Random forest (sEMG features) | 0.548 | 0.545 | 0.541 | 0.541 | 0.539 | 0.539 |

* At 1 s the CNNs have already lost -0.022 to -0.005; at 10 s, -0.038 to -0.016. About half of
  the 10-s loss (median 52%, range 26-75%) is already there
  one second before the start.
* At 10 s the CNNs still score 0.525 to 0.550 on the strictest test.
* A small bump at 3 s (the score is higher at 3 s than at both 2 and 5 s) appears in 15 of 15 CNN results on all
  windows and 11 of 15 on the strictest test. It was not tested further; one possibility is the breathing cycle
  (about 3-4 s per breath), if event starts tend to be marked at the same point in a breath.

### 6.3 Other signals with the same definitions (E19, visit 2 only)

Small one-network-per-signal models (not the image networks above), strictest test, within-stage AUC [95% CI]:

| Signals | At the event start | 5 s before | Change, same events [95% CI] |
|---|---|---|---|
| Chin only | 0.539 [0.521-0.554] | 0.534 [0.516-0.551] | -0.003 [-0.012 to +0.006] |
| Breathing (airflow, chest, abdomen) | 0.590 [0.572-0.609] | 0.554 [0.534-0.572] | -0.036 [-0.052 to -0.019] |
| Chin + breathing | 0.596 [0.577-0.615] | 0.554 [0.535-0.573] | -0.041 [-0.056 to -0.025] |
| All: + oxygen, ECG, EEG | 0.646 [0.629-0.663] | 0.616 [0.599-0.632] | -0.029 [-0.041 to -0.016] |

Breathing's quiet-sleep advantage at the event start is mostly the start of the event itself (a hypopnea is defined
by the fall in airflow): 5 s earlier, breathing (0.554) is close to the chin
(0.534). The full set with oxygen, ECG and EEG keeps 0.616 5 s before the event;
6.4 shows where that comes from.

### 6.4 Which signal carries it (E21)

The same small models were trained on each of oxygen, ECG and EEG alone (with the chin re-trained as a reference),
on the full set, and on the full set with one of oxygen, ECG or EEG removed; three training runs (seeds) each, with
the three runs' scores averaged per window. Strictest test, within-stage AUC [95% CI]:

| Signal | At the event start | 5 s before |
|---|---|---|
| EEG | 0.605 [0.588-0.622] | 0.612 [0.595-0.629] |
| Oxygen (SpO2) | 0.588 [0.573-0.605] | 0.581 [0.566-0.596] |
| Chin EMG | 0.540 [0.523-0.556] | 0.535 [0.517-0.551] |
| ECG | 0.495 [0.477-0.512] | 0.493 [0.474-0.512] |
| Full set | 0.656 [0.639-0.673] | 0.623 [0.605-0.639] |

The *contribution* of a signal is the full set's AUC minus the AUC without it, on the same windows (paired bootstrap):

| Signal removed | Contribution at the event start | Contribution 5 s before | Holm p (5 s) |
|---|---|---|---|
| EEG | +0.029 [+0.020 to +0.037] | +0.026 [+0.017 to +0.034] | < 0.001 |
| Oxygen | +0.023 [+0.012 to +0.034] | +0.019 [+0.008 to +0.030] | < 0.001 |
| ECG | +0.004 [+0.001 to +0.007] | -0.004 [-0.007 to +0.000] | 0.792 |

The brain signal (EEG) and oxygen each carry a quiet-sleep signal that does not fade when the window ends 5 s early,
so it is not the start of the event; the heart signal (ECG) carries none. Training runs agree closely (largest
seed-to-seed range 0.018). Where it comes from was not tested: EEG may show changes within a sleep stage
(lighter sleep, events too small to be scored as arousals), and oxygen may fall slightly with breathing changes too
small to be scored as an event.

### 6.5 Both visits (E22)

E19 and E21 used visit 2 only. The same small models (three seeds each) were trained and tested separately on visit 1
and on visit 2, from one program; the visit-2 windows were rebuilt and are identical, bit for bit, to the ones used
before. Strictest test, within-stage AUC [95% CI]:

| Signal | Visit 1, at the start | Visit 1, 5 s before | Visit 2, at the start | Visit 2, 5 s before |
|---|---|---|---|---|
| EEG | 0.635 [0.624-0.646] | 0.631 [0.619-0.643] | 0.603 [0.587-0.620] | 0.610 [0.593-0.626] |
| Oxygen (SpO2) | 0.632 [0.619-0.644] | 0.627 [0.615-0.639] | 0.589 [0.573-0.605] | 0.582 [0.567-0.597] |
| Breathing | 0.648 [0.636-0.658] | 0.551 [0.540-0.563] | 0.594 [0.574-0.612] | 0.551 [0.532-0.570] |
| Chin EMG | 0.539 [0.527-0.551] | 0.535 [0.523-0.547] | 0.541 [0.525-0.558] | 0.536 [0.518-0.552] |
| ECG | 0.524 [0.511-0.536] | 0.522 [0.509-0.534] | 0.494 [0.476-0.512] | 0.492 [0.473-0.512] |
| Full set | 0.721 [0.711-0.732] | 0.653 [0.642-0.665] | 0.655 [0.639-0.672] | 0.622 [0.605-0.637] |

Contribution of each signal to the full set, 5 s before the start (paired bootstrap, Holm-corrected):

| Signal removed | Visit 1, 5 s before | Holm p | Visit 2, 5 s before | Holm p |
|---|---|---|---|---|
| EEG | +0.029 [+0.025 to +0.034] | < 0.001 | +0.025 [+0.016 to +0.033] | < 0.001 |
| Oxygen | +0.050 [+0.042 to +0.060] | < 0.001 | +0.020 [+0.009 to +0.032] | < 0.001 |
| ECG | +0.005 [+0.004 to +0.007] | < 0.001 | -0.004 [-0.007 to +0.000] | 1.000 |

The visit-2 pattern holds on visit 1: EEG and oxygen keep their quiet-sleep signal when the window ends 5 s early,
breathing loses most of its advantage, the chin stays near 0.54 and ECG adds at most about 0.005. Training runs agree
to within 0.017 AUC.

Visit-1 breathing uses the second airflow channel ("NEW AIR", "AUX" and variants) where a night has one. A first run
took the channel labelled "AIRFLOW", which on those nights is an unconnected input; it picks up some non-breathing
interference that carries pre-event information, and made every set with airflow look 0.02-0.04 better on visit 1.
The first run is kept in `pipeline_outputs/modality_ablation/cohorts/`.

### 6.6 Training on windows that end before the start (E23)

The models above were trained on windows that end at the start and only *tested* 5 s earlier. Here the training and
validation positives were also moved 5 s earlier (negatives unchanged) and the models re-trained, to see whether a
model built for an early warning does better. Both models are scored on the same 5-s test windows; strictest test:

| Model | Visit | Trained at the start | Trained 5 s before | Difference [95% CI] | Holm p |
|---|---|---|---|---|---|
| Chin EMG (small) | Visit 1 | 0.535 | 0.535 | +0.000 [-0.002 to +0.003] | 1.000 |
| Chin EMG (small) | Visit 2 | 0.536 | 0.536 | +0.000 [-0.003 to +0.003] | 1.000 |
| Breathing | Visit 1 | 0.551 | 0.574 | +0.023 [+0.011 to +0.035] | < 0.001 |
| Breathing | Visit 2 | 0.551 | 0.565 | +0.013 [+0.001 to +0.026] | 0.560 |
| Oxygen | Visit 1 | 0.627 | 0.632 | +0.005 [+0.003 to +0.007] | < 0.001 |
| Oxygen | Visit 2 | 0.582 | 0.584 | +0.002 [-0.001 to +0.006] | 1.000 |
| EEG | Visit 1 | 0.631 | 0.628 | -0.002 [-0.005 to +0.000] | 1.000 |
| EEG | Visit 2 | 0.610 | 0.609 | -0.001 [-0.008 to +0.007] | 1.000 |
| Full set | Visit 1 | 0.653 | 0.685 | +0.032 [+0.024 to +0.040] | < 0.001 |
| Full set | Visit 2 | 0.622 | 0.631 | +0.010 [+0.001 to +0.019] | 0.540 |
| Chin EMG EfficientNet | Visit 1 | 0.551 | 0.549 | -0.003 [-0.010 to +0.004] | 1.000 |
| Chin EMG EfficientNet | Visit 2 | 0.530 | 0.551 | +0.022 [+0.005 to +0.038] | 1.000 |
| EfficientNet, plain re-run (yardstick) | Visit 1 | 0.551 | 0.551 | -0.000 [-0.006 to +0.006] | 1.000 |
| EfficientNet, plain re-run (yardstick) | Visit 2 | 0.530 | 0.536 | +0.006 [-0.004 to +0.016] | 1.000 |

The last rows are the yardstick: re-training the chin EfficientNet with nothing changed moves the score by about this
much on its own. The chin EMG learns the same thing whichever end point it is trained on; oxygen and EEG barely
change, because their signal does not depend on the event start. Breathing (and so the full set) gains at 5 s on
visit 1 (on visit 2 the gain is smaller and does not survive the Holm correction), so some of breathing's early
signal is only found when the model is trained for it.

### 6.7 Arousal matched in the sampler (E24)

About a fifth of v3 positive windows follow a brief awakening (arousal), and those are the easy ones (E15). The window
code gained an option to pair each positive with a negative of the same sleep stage **and** the same "what came just
before" label (arousal in the previous 20 s, wake in the previous 30 s, quiet for 90 s, or other). All windows were
rebuilt on both visits and the chin EfficientNet re-trained.

| Visit | Positives, v3 | Positives, arousal-matched | After an arousal, v3 | After an arousal, matched |
|---|---|---|---|---|
| Visit 1 | 214494 | 210707 | 47844 | 36580 |
| Visit 2 | 96246 | 94943 | 21619 | 17909 |

Within-stage AUC [95% CI] except the all-windows rows (plain AUC):

| Test | Model | Visit 1 | Visit 2 |
|---|---|---|---|
| v3 test, all windows | original | 0.610 [0.604-0.617] | 0.605 [0.596-0.614] |
| v3 test, all windows | re-trained on matched windows | 0.586 [0.579-0.591] | 0.587 [0.579-0.596] |
| Arousal-matched test, all windows | original | 0.569 [0.564-0.575] | 0.575 [0.567-0.584] |
| Arousal-matched test, all windows | re-trained on matched windows | 0.564 [0.558-0.570] | 0.575 [0.567-0.584] |
| Arousal-matched test, strictest | original | 0.558 [0.547-0.569] | 0.557 [0.542-0.574] |
| Arousal-matched test, strictest | re-trained on matched windows | 0.538 [0.527-0.549] | 0.535 [0.520-0.550] |
| Arousal-matched test, after an arousal vs after an arousal | original | 0.574 [0.562-0.587] | 0.592 [0.576-0.611] |
| Arousal-matched test, after an arousal vs after an arousal | re-trained on matched windows | 0.581 [0.569-0.593] | 0.612 [0.596-0.629] |
| v3 test, after an arousal vs quiet sleep | original | 0.793 [0.784-0.803] | 0.764 [0.749-0.779] |
| v3 test, after an arousal vs quiet sleep | re-trained on matched windows | 0.689 [0.678-0.700] | 0.661 [0.644-0.678] |

Matching the test set alone lowers the original model's all-window score (0.610 to 0.569 on visit 1,
0.605 to 0.575 on visit 2): that part of the v3 score was the arousal burst. The re-trained model leans less on
arousals but does not find a better quiet-sleep signal (strictest change -0.020 [-0.030 to -0.011] on visit 1,
-0.022 [-0.035 to -0.010] on visit 2).

### 6.8 More networks, more gaps, more training runs (E25)

6.6 re-trained one network (EfficientNet) once, at one gap. Here, on visit 1 and visit 2:
every network re-trained on windows ending 5 s before the start; EfficientNet re-trained three times (seeds) both ways;
and EfficientNet re-trained at 1 and 10 s. Visit 1 was trained on the SciNet Trillium cluster (CPU) with window caches rebuilt there and checked against the Mac's.
Strictest test, 5 s before:

| Network | Visit | Original, 5 s before | Trained 5 s early | Difference [95% CI] | Holm p |
|---|---|---|---|---|---|
| EfficientNet-B0 | Visit 1 | 0.551 | 0.549 | -0.003 [-0.010 to +0.004] | 1.000 |
| EfficientNet-B0 | Visit 2 | 0.530 | 0.551 | +0.022 [+0.005 to +0.038] | 1.000 |
| MobileNetV2 | Visit 1 | 0.554 | 0.546 | -0.008 [-0.016 to -0.000] | 1.000 |
| MobileNetV2 | Visit 2 | 0.540 | 0.550 | +0.011 [-0.002 to +0.024] | 1.000 |
| ResNet-50 | Visit 1 | 0.558 | 0.554 | -0.004 [-0.013 to +0.005] | 1.000 |
| ResNet-50 | Visit 2 | 0.533 | 0.550 | +0.017 [+0.002 to +0.033] | 1.000 |
| VGG-16 | Visit 1 | 0.537 | 0.530 | -0.007 [-0.012 to -0.001] | 1.000 |
| VGG-16 | Visit 2 | 0.527 | 0.545 | +0.018 [+0.002 to +0.033] | 1.000 |
| DCNN (scalogram) | Visit 1 | 0.543 | 0.543 | +0.000 [-0.005 to +0.005] | 1.000 |
| DCNN (scalogram) | Visit 2 | 0.533 | 0.550 | +0.016 [+0.005 to +0.029] | 1.000 |
| Random forest | Visit 1 | 0.536 | 0.541 | +0.006 [-0.001 to +0.012] | 1.000 |
| Random forest | Visit 2 | 0.539 | 0.541 | +0.002 [-0.009 to +0.014] | 1.000 |

Three training runs of EfficientNet each way, strictest test 5 s before (each run scored alone):

| Training windows | Visit | Seed 42 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| Ending at the start (re-runs) | Visit 1 | 0.551 | 0.551 | 0.552 |
| Ending at the start (re-runs) | Visit 2 | 0.536 | 0.530 | 0.542 |
| Ending 5 s before | Visit 1 | 0.549 | 0.557 | 0.554 |
| Ending 5 s before | Visit 2 | 0.551 | 0.552 | 0.542 |

Averaging the three runs' scores removes most of the run-to-run noise. Trained at the start vs trained 5 s early:
visit 1 0.553 vs 0.556, difference +0.003 [-0.003 to +0.009] (Holm p 1.000); visit 2 0.540 vs 0.552, difference +0.012 [-0.003 to +0.027] (Holm p 1.000).

Other gaps (EfficientNet, tested at the same gap it was trained for):

| Gap | Visit | Original | Trained at that gap | Difference [95% CI] | Holm p |
|---|---|---|---|---|---|
| 1 s | Visit 1 | 0.559 | 0.555 | -0.003 [-0.010 to +0.004] | 1.000 |
| 1 s | Visit 2 | 0.539 | 0.554 | +0.016 [-0.001 to +0.032] | 1.000 |
| 5 s | Visit 1 | 0.551 | 0.549 | -0.003 [-0.010 to +0.004] | 1.000 |
| 5 s | Visit 2 | 0.530 | 0.551 | +0.022 [+0.005 to +0.038] | 1.000 |
| 10 s | Visit 1 | 0.538 | 0.545 | +0.008 [-0.001 to +0.017] | 1.000 |
| 10 s | Visit 2 | 0.522 | 0.548 | +0.026 [+0.007 to +0.042] | 0.452 |

On visit 2 training on earlier windows lifts every image network a little (about 0.01-0.02, always upward, none significant after the Holm correction; the random forest does not move). On visit 1 that lift does not come back: the three-run average barely moves and the other networks scatter around zero, several slightly lower. So there is no reproducible pre-onset pattern in the chin EMG that training for it finds, and every network still ends near 0.55: not a usable warning.

### 6.9 What the EEG and oxygen signal is, and unscored arousals (E26)

On the strictest-test windows (5 s before the start), each window was described with simple measurements from the
raw recording and the scoring. How well each separates event windows from quiet sleep on its own (within-stage
AUC [95% CI]):

| Measurement | Visit 1 | Visit 2 |
|---|---|---|
| EEG beta power (15-30 Hz, share) | 0.576 [0.563-0.589] | 0.562 [0.543-0.579] |
| EEG delta power (0.5-4 Hz, share) | 0.459 [0.448-0.471] | 0.451 [0.432-0.469] |
| EEG sub-threshold arousal index | 0.512 [0.501-0.523] | 0.519 [0.504-0.533] |
| SpO2 variability, previous 60 s | 0.561 [0.550-0.573] | 0.581 [0.564-0.600] |
| SpO2 level vs the night's median | 0.473 [0.461-0.485] | 0.464 [0.445-0.482] |
| Time since the last scored arousal | 0.447 [0.434-0.459] | 0.436 [0.417-0.454] |
| Time since the last scored desaturation | 0.469 [0.456-0.481] | 0.472 [0.453-0.489] |
| Chin muscle power | 0.538 [0.525-0.550] | 0.551 [0.532-0.568] |
| All of the measurements together (logistic, out-of-fold) | 0.590 [0.577-0.603] | 0.609 [0.593-0.626] |

Then each model's score was compared again with the comparison also held within fifths of one measurement (or of all
of them combined). If a measurement explains the model, the AUC falls to 0.50; "margin left" is how much of the
distance above 0.50 remains:

| Model | Held fixed | Visit 1: AUC -> AUC (margin left) | Visit 2 |
|---|---|---|---|
| EEG (small model) | EEG sub-threshold arousal index | 0.630 -> 0.630 (100%) | 0.610 -> 0.608 (99%) |
| EEG (small model) | EEG beta power (15-30 Hz, share) | 0.630 -> 0.604 (80%) | 0.610 -> 0.589 (81%) |
| EEG (small model) | all measurements | 0.630 -> 0.604 (79%) | 0.610 -> 0.575 (68%) |
| SpO2 (small model) | SpO2 variability, previous 60 s | 0.628 -> 0.608 (85%) | 0.582 -> 0.555 (67%) |
| SpO2 (small model) | all measurements | 0.628 -> 0.611 (87%) | 0.582 -> 0.560 (74%) |
| Chin EMG EfficientNet | EEG sub-threshold arousal index | 0.553 -> 0.552 (99%) | 0.530 -> 0.529 (98%) |
| Chin EMG EfficientNet | all measurements | 0.553 -> 0.550 (95%) | 0.530 -> 0.519 (64%) |

* **Unscored arousals do not explain it.** A burst of fast EEG too short or small to be scored as an arousal separates
  almost nothing, and holding it fixed leaves the EEG model and the chin network as they were. (E24 matched only
  *scored* arousals; this covers the ones below the scoring rules, as far as one EEG channel can show them.)
* **EEG: partly lighter sleep within the stage.** Before an event the EEG has a little more fast (beta) and a little
  less slow (delta) activity than quiet sleep of the same stage; that explains about a fifth of the EEG model's margin.
* **Oxygen: partly an oscillating SpO2.** In the minute before an event SpO2 varies a little more, as with small,
  unscored desaturation cycles; that explains about a sixth to a third of the SpO2 model's margin.
* Most of each model's signal is not captured by these simple measurements.

## 7. What it means

1. **The original numbers were a little too high.** Part of the at-onset score comes from the last second or so before
   the marked start, which most likely contains the beginning of the event (usually a hypopnea). On SHHS2 the 5-s
   gap removes 34-50% of the strictest-test margin above chance.
2. **The conclusion does not change, it gets firmer.** Even before the event could be in the window, the chin EMG is
   only slightly better than chance in quiet sleep (0.527 to 0.558 at 5 s,
   0.525 to 0.550 at 10 s).
3. **What this test cannot tell apart.** A drop in the first second fits "the event start was in the window", but it
   also fits a real warning sign that only appears in the final second. The data cannot separate those two.
4. **It holds up under the follow-up checks.** Training the models for an early warning (6.6, 6.8) or removing the
   arousal shortcut from the sampler (6.7) does not make the chin EMG better in quiet sleep, and the other-signal result
   (EEG and oxygen carry a signal 5 s ahead, ECG does not) is the same on both visits (6.5). That signal is not hidden
   arousals; it is partly lighter sleep and a slightly oscillating SpO2 (6.9).

## 8. Limitations

* **Re-training breadth.** Every network was re-trained at 5 s and EfficientNet also at 1 and 10 s, on both visits;
  only EfficientNet (at the start and at 5 s) was run with three seeds, so the other networks are single runs.
* **One way of scoring events.** SHHS hypopnea scoring rules and technicians' timing set where "the start" is; other
  datasets may differ.
* **Hypopneas dominate** (94.2% of the combined test positives), so apnea-specific statements are weak.
* **Window context** (arousal, wake, quiet) is judged at the end of the window, so at larger gaps an arousal in the gap
  between window and event is not counted.
* **Other signals** (6.3-6.6) use small one-network-per-signal models, three seeds, and only the 5-s gap.
* **Source of the signal** (6.9) is described with simple measurements from one EEG channel and a 1 Hz oximeter; they
  explain part of it, not all, and associations are not mechanisms.
* **Arousal matching** (6.7) uses scored arousals; unscored ones are covered only by the EEG proxy in 6.9.

## 9. Where everything is

| What | File |
|---|---|
| Short summary of the 5-s test | `pipeline_outputs/pi_feedback_oct2026/horizon5_summary.md` |
| This document | `pipeline_outputs/pi_feedback_oct2026/horizon_test_explained.md` |
| Tables per horizon (h = 1, 2, 3, 5, 10) | `pipeline_outputs/paper_analysis/tables/results/v3_horizon{h}_metrics.csv`, `_context_auc.csv`, `_paired_change.csv` |
| Sweep table | `pipeline_outputs/paper_analysis/tables/results/v3_horizon_sweep.csv` |
| Figure (paper and slide versions) | `pipeline_outputs/paper_analysis/figures/results/fig_horizon_sweep.{png,pdf}`, `fig_horizon_sweep_strict.{png,pdf}` |
| Original v3 tables (re-evaluated) | `pipeline_outputs/paper_analysis/tables/results/v3_metrics.csv`, `v3_context_auc.csv` |
| Window-level scores | `pipeline_outputs/paper_analysis/predictions/v3_horizon{h}/` (plus `score_checks.csv`) |
| Shifted windows and build checks | `cache/v3_horizon{h}/` (`build_log.jsonl` has the per-recording checks) |
| Experiment log (entry E20) | `pipeline_outputs/experiment_log/experiment_table.md` (`.csv`, `.xlsx`), rebuilt by `scripts/build_experiment_log.py` |
| Note and slides for the PI | `pipeline_outputs/pi_feedback_oct2026/NOTE_TO_PI_corrected.md`, `pi_update_corrected.pptx` (slides 4, 6, 9, 11) |
| Single-signal and drop-one models (E21) | `pipeline_outputs/modality_ablation/signals_metrics.csv`, `signals_paired.csv`, `signals/` |
| Other signals (E19) re-scored | `pipeline_outputs/modality_ablation/ablation_metrics_e15def.csv`, `_e15def_h5.csv`, `ablation_paired_change_h5.csv`, `reeval/` |
| Both visits, other signals (E22) and trained 5 s early, small models (E23) | `pipeline_outputs/modality_ablation/cohorts2/cohort_metrics.csv`, `cohort_paired.csv`, `early_paired.csv` |
| Re-trained models: 5 s early, arousal-matched, other networks, gaps, seeds (E23-E25) | `pipeline_outputs/v3_retrain/retrain_metrics.csv`, `retrain_paired.csv`, `retrain_seeds.csv`, `ctx_counts.csv`, `predictions/` |
| Where the EEG/oxygen signal comes from, unscored arousals (E26) | `pipeline_outputs/signal_source/feature_auc.csv`, `conditioned_auc.csv`, `interpretable_auc.csv`, `features.parquet` |
| Run log | `pipeline_outputs/v3_horizon5.log` |

**Code:** `pipeline/windows_v3.py` (horizon option), `pipeline/representations/scalogram.py` (precision),
`analysis/v3_scores.py` (person-level bootstrap, strictest fix), `analysis/v3_horizon.py` (this test),
`analysis/fig_horizon.py` (figure), `scripts/write_horizon5_summary.py`, `scripts/write_horizon_explainer.py`,
`scripts/build_experiment_log.py`, `scripts/update_pi_deck.py`, `scripts/update_pi_note.py`, `analysis/modality_reeval.py`, `analysis/modality_signals.py`, `analysis/modality_cohort.py` (E22, E23 small models),
`analysis/retrain_cnn.py` (E23-E25 re-training, E24), `analysis/signal_source.py` (E26), `pipeline/train.py`
(training from given windows).

## 10. How to reproduce it

From the project root, with the project's virtual environment (`.venv`):

```bash
python -m analysis.v3_scores                                                # v3 tables
python -m analysis.v3_horizon --horizon 5 --phase build --workers 6         # shifted windows + checks
python -m analysis.v3_horizon --horizon 5 --phase score --device mps        # or --device cpu
python -m analysis.v3_horizon --horizon 5 --phase eval
python -m analysis.v3_horizon --horizon 5 --phase paired
#   repeat the four lines above for --horizon 1, 2, 3, 10
python -m analysis.v3_horizon --phase sweep
python -m analysis.fig_horizon
python scripts/write_horizon5_summary.py
python scripts/write_horizon_explainer.py
python scripts/build_experiment_log.py
#   both visits, early training, arousal matching (E22-E24)
python -m analysis.modality_cohort --phase build --cohort shhs1     # and --cohort shhs2
python -m analysis.modality_cohort --phase train --cohort shhs1     # and --cohort shhs2
python -m analysis.modality_cohort --phase eval
python -m analysis.retrain_cnn --phase build --cohort shhs1         # and shhs2
python -m analysis.retrain_cnn --phase train --cohort shhs1 --variant h5   # ctx; h0rerun (shhs2)
python -m analysis.retrain_cnn --phase score --cohort shhs1         # and shhs2
python -m analysis.retrain_cnn --phase eval
#   more networks, gaps and seeds (E25): build --kinds h1 h10 (stft) and --kinds h5 --families scalogram features_mu,
#   train --model <m> --variant h5 | h1 | h10 | h0rerun_s1 | h5_s2 ..., score --model <m>, then eval
#   (SHHS1 on SciNet Trillium: scinet/README.md, "SHHS1 retraining", ending with sbatch scinet/retrain_shhs1.sh)
python -m analysis.signal_source --workers 6                        # E26
```

A 5-s build takes about 10 minutes for all 2187 recordings; scoring takes about 7 minutes per horizon on the GPU (about
2 hours on the CPU).
