# Experiment log — chin-EMG pre-apnea

One row per analysis. Numbers are read from the files named in `source`.
v2 rows are marked bug-affected when they use the six problems in
`pipeline_outputs/pi_packet_corrected/README_ERRATA.md`.
ROC-AUC is the preferred headline. v2 sensitivity was locked at 90% on the test set, so those operating-point metrics are not.

| id | date | question | result | status |
|---|---|---|---|---|
| E01 | 2026-09-16 | Can published chin-EMG architectures detect the 60 s before apnea/hypopnea on SHHS2? | Best by the then-used ranking: VGG-16 PR-AUC 0.788, ROC-AUC 0.770, specificity 45.9% at sensitivity 90.0% (n=18368). | bug-affected |
| E02 | 2026-09-19 | Does a shorter pre-apnea window (5-20 s) beat 60 s, on SHHS1, SHHS2, and pooled? | 10 s ROC-AUC: SHHS1 EfficientNet 0.651; SHHS2 VGG-16 0.739. Best adjusted PR-AUC on SHHS2 is VGG-16 at 20 s (0.599). | bug-affected (test-set threshold, hash() negatives, stage imbalance, dropped positives) |
| E03 | 2026-07-26 | Does the Rehman-style RBF SVM add anything over the random forest on the same MU-proxy features? | At 60 s, SVM PR-AUC 0.749 versus RF PR-AUC 0.749 (delta -0.001). At 5-20 s, SVM stays within about +0.01 raw PR-AUC of RF. | bug-affected (same v2 evaluation) |
| E04 | 2026-10-05 | Are v2 positives and negatives in the same sleep stages? | SHHS1 negatives 38.6% wake versus positives 22.2% wake and 23.7% REM. SHHS2 negatives 57.7% wake. | current diagnosis of the v2 design |
| E05 | 2026-10-04 | How much of the v2 AUC is just sleep stage, RMS, or sEMG features? | Stage only: SHHS1 0.717 [0.708-0.726], SHHS2 0.851 [0.843-0.858]. Best chin-EMG CNN on the same cached negatives is lower (SHHS1 EfficientNet 0.655 [0.646-0.665]; SHHS2 MobileNet 0.739 [0.727-0.751]). RMS only on SHHS1 0.515 [0.503-0.528]; sEMG features on SHHS1 0.603 [0.593-0.614]. Stage-matched AUC of the stage-only model is 0.500 by construction. | current negative control |
| E06 | 2026-10-05 | What is v2 CNN AUC if negatives are sleep-only or stage-matched? | SHHS2 MobileNetV2: cached 0.739 [0.727-0.751] to stage-matched 0.591 [0.577-0.605]. SHHS1 EfficientNet-B0: cached 0.655 [0.646-0.665] to stage-matched 0.630 [0.619-0.640]. | current re-score of v2 weights |
| E07 | 2026-10-04 | Among stage-matched windows, is the v2 score driven by arousals or by quiet sleep? | SHHS1 EfficientNet, arousal-preceded vs consolidated: 0.739 [0.725-0.754]. Isolated consolidated vs consolidated: 0.554 [0.544-0.564]. | current |
| E08 | 2026-10-04 | Is there a chin-EMG rise in the 90 s before an isolated respiratory event? | Consolidated sleep (51.0% of isolated events): level in the last 10 s 0.08 dB, change versus -90..-60 s -0.09 dB (-0.10 to -0.08). Arousal in the previous 20 s (21.5%): level 3.97 dB, change 1.71 dB (1.65 to 1.79). | current physiology result |
| E09 | 2026-10-04 | How large is the pre-event EMG change for isolated events versus events still in the previous-event tail? | SHHS1 isolated events (no event in the previous 120 s): change 0.08 dB (0.06 to 0.10), 54.5% of patients rising. | current |
| E10 | 2026-10-04 | Is the pre-event EMG effect the same across patients? | SHHS1 N2, all severities: pooled 1.343 dB [1.292 to 1.395], I-squared 84.0%, prediction interval -1.535 to 4.221 dB (4847 patients). | current |
| E11 | 2026-10-04 | Does a patient's pre-event EMG shift repeat from SHHS1 to SHHS2? | Pre-event shift: rho 0.143, ICC 0.097 (n=1683). AHI ICC 0.598 on the same pairs. | current |
| E12 | 2026-10-05 | Do CNN architectures differ once the evaluation is corrected? | Table has 90 pairwise rows. After the v3 retrain, 10 s CNN ROC-AUCs span only 0.593-0.618 (E14). | current supporting analysis |
| E13 | 2026-10-05 | What should replace the September PI packet? | Errata replaces pi_packet/ numbers. Stage-only AUC exceeds the best chin-EMG model on v2 windows (E05), and stage-matched AUC falls to about 0.59-0.63 (E06). | current corrected report of the v2 checkpoints |
| E14 | 2026-10-09 | If sampling is sleep-only, 1:1 stage-matched, and free of the recent event, can chin EMG still detect pre-apnea? | 10 s CNNs 0.593-0.618; RF 0.570-0.581. SHHS1 MobileNet 0.614 [0.607-0.620]; SHHS2 MobileNet 0.611 [0.602-0.621]; SHHS2 RF 0.570 [0.562-0.579]. | current primary model result |
| E15 | 2026-10-09 | Inside the v3 test set, which positives are still easy? | SHHS1: 22.9% of v3 positives follow an arousal (SHHS2 22.2%). Arousal-preceded versus consolidated negatives: SHHS1 EfficientNet 0.793 [0.784-0.803]; SHHS2 MobileNet 0.770 [0.755-0.785]. Strictest test: SHHS1 EfficientNet 0.565 [0.554-0.577]; SHHS2 MobileNet 0.560 [0.544-0.578]. | current |
| E16 | 2026-10-18 | Can chin EMG alone predict sleep stage on 30 s epochs? | 5-class kappa: SHHS1 0.238 [0.229-0.245], SHHS2 0.269 [0.258-0.281], pooled 0.240 [0.233-0.247]. SHHS2 per-class F1: W 0.757, REM 0.328, N3 0.308, N2 0.125, N1 0.088. 3-class kappa: SHHS1 0.358 [0.347-0.368], SHHS2 0.357 [0.343-0.370]. | current stand-alone finding |
| E17 | 2026-10-18 | Do putative motor-unit features from one chin-EMG channel detect pre-apnea on the v3 windows? | 10 s: 1.8% of 3786 windows had a source (median best silhouette 0.292, p90 0.443); test ROC-AUC 0.504 [0.500-0.509]. 30 s: 0.8% of 3236 windows; test ROC-AUC 0.500 [0.500-0.500]. Strictest and arousal slices stay at 0.50-0.51. | current pilot |
| E18 | 2026-10-18 | What else can a single SHHS chin-EMG channel measure, besides the pre-apnea label? | Supportable: REM atonia, wake tone, large bursts. Not supportable as a pre-apnea feature once stage is matched. Not supportable from this lead: heart rate, snoring as a respiratory measure, bruxism criteria, motor-unit decomposition. | current |
| E19 | 2026-10-19 | Do breathing, oxygen, heart, or brain signals add a pre-apnea warning beyond chin EMG? | All windows: chin 0.573 [0.563-0.582], breathing 0.637 [0.623-0.649], chin+breathing 0.644 [0.631-0.655], all signals 0.712 [0.700-0.722]; Wang 90 s 0.722 [0.708-0.735]. Strictest at onset: chin 0.539 [0.521-0.554], breathing 0.590 [0.572-0.609], chin+breathing 0.596 [0.577-0.615], all 0.646 [0.629-0.663]. Strictest 5 s before onset: chin 0.534 [0.516-0.551], breathing 0.554 [0.534-0.572], chin+breathing 0.554 [0.535-0.573], all 0.616 [0.599-0.632] (matched-event change: chin -0.003, breathing -0.036, all -0.029). | current comparison, re-evaluated 2026-10-24 |
| E20 | 2026-10-24 | Does the v3 result survive if the 10 s window ends before the scored onset (5 s; sweep 1-10 s)? | At 5 s, as tested: all windows SHHS1 -0.011 to -0.005, SHHS2 -0.033 to -0.019, combined -0.020 to -0.012; strictest SHHS1 -0.014 to -0.011, SHHS2 -0.033 to -0.020, combined -0.024 to -0.016. Same events, strictest: SHHS1 -0.012 to -0.007, SHHS2 -0.030 to -0.018, combined -0.023 to -0.015 (combined Holm p < 0.001 for every CNN); same events, all windows on SHHS1 -0.004 to +0.002. Sweep, strictest: -0.022 to -0.005 at 1 s, -0.038 to -0.016 at 10 s; CNN AUC at 10 s 0.525-0.550. RF all windows at 5 s +0.001 to +0.011. | current |
| E21 | 2026-10-24 | Which of oxygen, ECG and EEG carries the full set's quiet-sleep signal (E19)? | Strictest, alone, at onset / 5 s before: EEG 0.605 [0.588-0.622] / 0.612 [0.595-0.629]; SpO2 0.588 [0.573-0.605] / 0.581 [0.566-0.596]; chin 0.540 [0.523-0.556] / 0.535 [0.517-0.551]; ECG 0.495 [0.477-0.512] / 0.493 [0.474-0.512]; full set 0.656 [0.639-0.673] / 0.623 [0.605-0.639]. Contribution at 5 s: EEG +0.026 [+0.017 to +0.034], SpO2 +0.019 [+0.008 to +0.030], ECG -0.004 [-0.007 to +0.000]. Largest seed-to-seed range 0.018. | current |
| E22 | 2026-10-28 | Do the other-signal results (E19, E21) replicate on SHHS1? | Strictest at onset / 5 s before. SHHS1: EEG 0.635 [0.624-0.646] / 0.631 [0.619-0.643]; SpO2 0.632 [0.619-0.644] / 0.627 [0.615-0.639]; breathing 0.648 [0.636-0.658] / 0.551 [0.540-0.563]; chin 0.539 [0.527-0.551] / 0.535 [0.523-0.547]; ECG 0.524 [0.511-0.536] / 0.522 [0.509-0.534]; full set 0.721 [0.711-0.732] / 0.653 [0.642-0.665]. SHHS2: EEG 0.603 [0.587-0.620] / 0.610 [0.593-0.626]; SpO2 0.589 [0.573-0.605] / 0.582 [0.567-0.597]; breathing 0.594 [0.574-0.612] / 0.551 [0.532-0.570]; chin 0.541 [0.525-0.558] / 0.536 [0.518-0.552]; ECG 0.494 [0.476-0.512] / 0.492 [0.473-0.512]; full set 0.655 [0.639-0.672] / 0.622 [0.605-0.637]. Contribution at 5 s, SHHS1: EEG +0.029 [+0.025 to +0.034], SpO2 +0.050 [+0.042 to +0.060], ECG +0.005 [+0.004 to +0.007]; SHHS2: EEG +0.025 [+0.016 to +0.033], SpO2 +0.020 [+0.009 to +0.032], ECG -0.004 [-0.007 to +0.000]. Largest seed range 0.017. | current |
| E23 | 2026-10-28 | Does a model trained on windows that end 5 s before onset warn better than the at-onset models? | Strictest 5 s before onset, trained at onset -> trained 5 s early. Small models, SHHS1: chin 0.535 -> 0.535, breathing 0.551 -> 0.574, SpO2 0.627 -> 0.632, EEG 0.631 -> 0.628, full set 0.653 -> 0.685; SHHS2: chin 0.536 -> 0.536, breathing 0.551 -> 0.565, SpO2 0.582 -> 0.584, EEG 0.610 -> 0.609, full set 0.622 -> 0.631. EfficientNet: SHHS1 0.551 -> 0.549 (-0.003 [-0.010 to +0.004]); SHHS2 0.530 -> 0.551 (+0.022 [+0.005 to +0.038]). Plain re-run (SHHS2): +0.006 [-0.004 to +0.016]. | current |
| E24 | 2026-10-28 | With arousal controlled in the sampler, does the chin EMG find a pre-event signal? | SHHS1: matched positives 210707 of 214494 (after an arousal 36580 vs 47844). Original model, all windows, v3 test 0.610 [0.604-0.617] vs matched test 0.569 [0.564-0.575]. Matched test, original -> arousal-matched model: strictest -0.020 [-0.030 to -0.011], arousal vs arousal +0.007 [-0.003 to +0.016]; arousal-preceded vs consolidated on the v3 test 0.793 -> 0.689; SHHS2: matched positives 94943 of 96246 (after an arousal 17909 vs 21619). Original model, all windows, v3 test 0.605 [0.596-0.614] vs matched test 0.575 [0.567-0.584]. Matched test, original -> arousal-matched model: strictest -0.022 [-0.035 to -0.010], arousal vs arousal +0.020 [+0.006 to +0.036]; arousal-preceded vs consolidated on the v3 test 0.764 -> 0.661. | current |
| E25 | 2026-10-28 | Does E23 hold for the other networks, other gaps, repeated training runs and both visits? | SHHS1, strictest 5 s before, original -> re-trained 5 s early: EfficientNet 0.551 -> 0.549 (-0.003 [-0.010 to +0.004]); MobileNet 0.554 -> 0.546 (-0.008 [-0.016 to -0.000]); ResNet-50 0.558 -> 0.554 (-0.004 [-0.013 to +0.005]); VGG-16 0.537 -> 0.530 (-0.007 [-0.012 to -0.001]); DCNN 0.543 -> 0.543 (+0.000 [-0.005 to +0.005]); random forest 0.536 -> 0.541 (+0.006 [-0.001 to +0.012]). EfficientNet seeds (42, 1, 2), re-run: 0.551, 0.551, 0.552; trained 5 s early: 0.549, 0.557, 0.554; seed-averaged difference +0.003 [-0.003 to +0.009]. Other gaps: 1 s 0.559 -> 0.555 (-0.003 [-0.010 to +0.004]); 10 s 0.538 -> 0.545 (+0.008 [-0.001 to +0.017]). 0 of the six 5-s differences pass Holm. SHHS2, strictest 5 s before, original -> re-trained 5 s early: EfficientNet 0.530 -> 0.551 (+0.022 [+0.005 to +0.038]); MobileNet 0.540 -> 0.550 (+0.011 [-0.002 to +0.024]); ResNet-50 0.533 -> 0.550 (+0.017 [+0.002 to +0.033]); VGG-16 0.527 -> 0.545 (+0.018 [+0.002 to +0.033]); DCNN 0.533 -> 0.550 (+0.016 [+0.005 to +0.029]); random forest 0.539 -> 0.541 (+0.002 [-0.009 to +0.014]). EfficientNet seeds (42, 1, 2), re-run: 0.536, 0.530, 0.542; trained 5 s early: 0.551, 0.552, 0.542; seed-averaged difference +0.012 [-0.003 to +0.027]. Other gaps: 1 s 0.539 -> 0.554 (+0.016 [-0.001 to +0.032]); 10 s 0.522 -> 0.548 (+0.026 [+0.007 to +0.042]). 0 of the six 5-s differences pass Holm. | current |
| E26 | 2026-10-25 | Where does the EEG and oxygen quiet-sleep signal come from, and do unscored arousals explain what is left? | SHHS1: alone, EEG beta 0.576 [0.563-0.589], EEG delta 0.459 [0.448-0.471], sub-threshold arousal index 0.512 [0.501-0.523], SpO2 SD over the previous 60 s 0.561 [0.550-0.573], time since the last arousal 0.447 [0.434-0.459]; all measurements together 0.590 [0.577-0.603]. EEG model within beta quintiles 0.630 -> 0.604 (80% of the margin left); SpO2 model within SpO2-SD quintiles 0.628 -> 0.608 (85% of the margin left); EEG model within all measurements 0.630 -> 0.604 (79% of the margin left); chin EfficientNet within arousal-index quintiles 0.553 -> 0.552 (99% of the margin left); SHHS2: alone, EEG beta 0.562 [0.543-0.579], EEG delta 0.451 [0.432-0.469], sub-threshold arousal index 0.519 [0.504-0.533], SpO2 SD over the previous 60 s 0.581 [0.564-0.600], time since the last arousal 0.436 [0.417-0.454]; all measurements together 0.609 [0.593-0.626]. EEG model within beta quintiles 0.610 -> 0.589 (81% of the margin left); SpO2 model within SpO2-SD quintiles 0.582 -> 0.555 (67% of the margin left); EEG model within all measurements 0.610 -> 0.575 (68% of the margin left); chin EfficientNet within arousal-index quintiles 0.530 -> 0.529 (98% of the margin left). | current |
| E27 | 2026-10-27 | Does the Vetter et al. (2023) neonatal apnea model, with their preprocessing, predict apnea/hypopnea on SHHS, and how much of it survives our tests? | SHHS1: their design at 15 s, plain 0.725 [0.717-0.732], within stage 0.718 [0.709-0.726], strictest 0.660 [0.648-0.671] (controls 34% wake, positives 24%); strictest by lag 0 s 0.748, 15 s 0.660, 30 s 0.642, 60 s 0.627, 90 s 0.631, 120 s 0.622, 150 s 0.613; one signal at 15 s, strictest: airflow 0.583, effort 0.645, heart rate 0.543, SpO2 0.572. v3 windows, strictest: 10 s at onset 0.693 [0.682-0.704], 5 s before 0.597 [0.586-0.610]; 30 s at onset 0.728 [0.718-0.738], 15 s before 0.587 [0.577-0.597]; one signal, 10 s window 5 s before: airflow 0.540, effort 0.589, heart rate 0.549, SpO2 0.528; SHHS2: their design at 15 s, plain 0.802 [0.793-0.811], within stage 0.732 [0.716-0.747], strictest 0.693 [0.676-0.711] (controls 44% wake, positives 15%); strictest by lag 0 s 0.774, 15 s 0.693, 30 s 0.666, 60 s 0.649, 90 s 0.641, 120 s 0.631, 150 s 0.620; one signal at 15 s, strictest: airflow 0.577, effort 0.688, heart rate 0.556, SpO2 0.603. v3 windows, strictest: 10 s at onset 0.729 [0.715-0.746], 5 s before 0.600 [0.582-0.618]; 30 s at onset 0.746 [0.730-0.761], 15 s before 0.587 [0.571-0.600]; one signal, 10 s window 5 s before: airflow 0.552, effort 0.582, heart rate 0.553, SpO2 0.565. | current |
| E28 | 2026-10-27 | How often does the sliding 10-s window need to move: does a finer stride catch more events, and what does it cost? | SHHS1 (869 test nights, 164,080 events): sensitivity at 10 false alarms/h by stride 0.1 s 0.484, 0.5 s 0.484, 1 s 0.484, 2 s 0.481, 5 s 0.465, 10 s 0.452; isolated events 0.205 at 0.1 s, 0.200 at 10 s; at 2 false alarms/h 0.180 at 0.1 s and 0.172 at 10 s; median lead 36 s; chance (shifted tracks, 10 false alarms/h, 1 s): all events 0.345 [0.342-0.349] against 0.484, isolated 0.267 [0.262-0.272] against 0.206; model minus chance by stride 0.1 s +0.141, 1 s +0.139, 10 s +0.122; SHHS2 (397 test nights, 66,642 events): sensitivity at 10 false alarms/h by stride 0.1 s 0.400, 0.5 s 0.401, 1 s 0.398, 2 s 0.397, 5 s 0.389, 10 s 0.385; isolated events 0.156 at 0.1 s, 0.156 at 10 s; at 2 false alarms/h 0.125 at 0.1 s and 0.127 at 10 s; median lead 35 s; chance (shifted tracks, 10 false alarms/h, 1 s): all events 0.239 [0.230-0.249] against 0.398, isolated 0.179 [0.172-0.186] against 0.154; model minus chance by stride 0.1 s +0.161, 1 s +0.159, 10 s +0.150. Compute on 1 thread, 3 models: 5.99 s per hour of recording at 0.1 s, 0.60 s at 1 s, 0.058 s at 10 s; one window 2.7 ms. Chin EfficientNet-B0 (one model, 64x64 spectrogram): 38.5 s per hour at 0.1 s, 3.56 s at 1 s, 0.36 s at 10 s; one window 3.4 ms. | current |

## Full rows

### E01 — Can published chin-EMG architectures detect the 60 s before apnea/hypopnea on SHHS2?

- **Date:** 2026-09-16
- **What was done:** SHHS2; 60 s; v2 sampling (all positives, at most 20 negatives/patient); EfficientNet, MobileNet, VGG-16, ResNet-50, DCNN, RF MU-proxy. SVM was fit on SHHS2 only (E03).
- **Evaluation:** Patient-level split. Threshold set on the test labels for 90% sensitivity. ROC-AUC and PR-AUC reported alongside accuracy.
- **Result:** Best by the then-used ranking: VGG-16 PR-AUC 0.788, ROC-AUC 0.770, specificity 45.9% at sensitivity 90.0% (n=18368).
- **Why we got this result:** The operating point was tuned on the test set, so sensitivity, specificity, accuracy, and F2 are optimistic. ROC-AUC is not moved by that threshold, but the negatives are wake-heavy and partly post-event, so the AUC is not a pure pre-apnea signal.
- **Status:** bug-affected. Threshold metrics are superseded by the corrected re-score in pi_packet_corrected. ROC-AUC remains stage-confounded (E04-E06).
- **Source:** `pipeline/train.py; pipeline/evaluate.py; pipeline_outputs/comparison_readable.csv; pipeline_outputs/pi_packet_corrected/README_ERRATA.md`

### E02 — Does a shorter pre-apnea window (5-20 s) beat 60 s, on SHHS1, SHHS2, and pooled?

- **Date:** 2026-09-19
- **What was done:** SHHS1, SHHS2, and pooled; windows 5/10/15/20/60 s; v2 sampling; same chin-EMG model set (SVM only on SHHS2).
- **Evaluation:** Patient-level splits per cohort. Same test-set 90% sensitivity threshold. Models ranked by chance-adjusted PR-AUC.
- **Result:** 10 s ROC-AUC: SHHS1 EfficientNet 0.651; SHHS2 VGG-16 0.739. Best adjusted PR-AUC on SHHS2 is VGG-16 at 20 s (0.599).
- **Why we got this result:** Shorter windows look better on raw PR-AUC largely because the test set is more positive (chance baseline about 0.83-0.89 at 5-10 s versus about 0.57 at 60 s). Adjusted PR-AUC still favors mid windows on SHHS2, but that ranking is not stage-controlled.
- **Status:** bug-affected (test-set threshold, hash() negatives, stage imbalance, dropped positives). Heatmap of these runs: pi_packet_corrected/figures/fig_auc_heatmap.png. Corrected design is E14.
- **Source:** `pipeline_outputs/emg_chin/all_results.csv; pipeline_outputs/comparison_by_window.csv; pipeline_outputs/fig_emg_accuracy_by_window.png`

### E03 — Does the Rehman-style RBF SVM add anything over the random forest on the same MU-proxy features?

- **Date:** 2026-07-26
- **What was done:** SHHS2 only; 5/10/15/20/60 s; v2; svm_mu versus rf_mu. Features are SEMG proxies, not motor-unit decomposition.
- **Evaluation:** Same patient split and test-tuned 90% sensitivity threshold as E02.
- **Result:** At 60 s, SVM PR-AUC 0.749 versus RF PR-AUC 0.749 (delta -0.001). At 5-20 s, SVM stays within about +0.01 raw PR-AUC of RF.
- **Why we got this result:** Same features and nearly the same ranking. SHHS2 60 s SVM training took about 59 minutes (16:56 to 17:55 on 2026-07-26). Not repeated on SHHS1 or the pooled set.
- **Status:** bug-affected (same v2 evaluation). Decision stands: keep RF and leave SVM out of the main table. Separate sheet: pipeline_outputs/pi_packet/SVM_SHHS2_only_justification.csv.
- **Source:** `pipeline_outputs/svm_mu/report.json; pipeline_outputs/w5s/svm_mu/report.json; pipeline_outputs/w10s/svm_mu/report.json; pipeline_outputs/w15s/svm_mu/report.json; pipeline_outputs/w20s/svm_mu/report.json; pipeline_outputs/pi_packet/SVM_SHHS2_only_justification.csv`

### E04 — Are v2 positives and negatives in the same sleep stages?

- **Date:** 2026-10-05
- **What was done:** Stage labels of the cached v2 windows, SHHS1 and SHHS2.
- **Evaluation:** Descriptive mix of W/N1/N2/N3/REM. Not a trained model.
- **Result:** SHHS1 negatives 38.6% wake versus positives 22.2% wake and 23.7% REM. SHHS2 negatives 57.7% wake.
- **Why we got this result:** Event-free windows were allowed in wake and were N3-heavy; pre-event windows are REM-heavy. A stage classifier can separate the classes without any pre-apnea physiology.
- **Status:** current diagnosis of the v2 design. Motivates E05 and the v3 sampler.
- **Source:** `analysis/eval_models.py; pipeline_outputs/paper_analysis/tables/results/stage_mix_v2_windows.csv`

### E05 — How much of the v2 AUC is just sleep stage, RMS, or sEMG features?

- **Date:** 2026-10-04
- **What was done:** Logistic regression on the 10 s v2 windows: stage only, RMS only, 33 sEMG features, and features plus stage. SHHS1 and SHHS2.
- **Evaluation:** Fit on validation patients, tested on held-out patients. Patient-bootstrap 95% CI. Stage-matched AUC also reported.
- **Result:** Stage only: SHHS1 0.717 [0.708-0.726], SHHS2 0.851 [0.843-0.858]. Best chin-EMG CNN on the same cached negatives is lower (SHHS1 EfficientNet 0.655 [0.646-0.665]; SHHS2 MobileNet 0.739 [0.727-0.751]). RMS only on SHHS1 0.515 [0.503-0.528]; sEMG features on SHHS1 0.603 [0.593-0.614]. Stage-matched AUC of the stage-only model is 0.500 by construction.
- **Why we got this result:** Under v2 sampling the label is largely which stage the window came from. EMG features add less than stage.
- **Status:** current negative control. The stage-matched model result is E14.
- **Source:** `analysis/baselines.py; pipeline_outputs/paper_analysis/tables/results/baselines_negative_control.csv; pipeline_outputs/pi_packet_corrected/baselines_negative_control.csv`

### E06 — What is v2 CNN AUC if negatives are sleep-only or stage-matched?

- **Date:** 2026-10-05
- **What was done:** Same v2 checkpoints, 10 s, rescored on reproduced negatives: original cache, protocol replay, wake-only, sleep-only, stage-matched, and stage-matched with v3-like positives.
- **Evaluation:** Patient-level bootstrap CI. Models not retrained.
- **Result:** SHHS2 MobileNetV2: cached 0.739 [0.727-0.751] to stage-matched 0.591 [0.577-0.605]. SHHS1 EfficientNet-B0: cached 0.655 [0.646-0.665] to stage-matched 0.630 [0.619-0.640].
- **Why we got this result:** Most of the v2 AUC was the wake/REM imbalance. Matching stage drops AUC to about 0.59-0.63 before any retrain.
- **Status:** current re-score of v2 weights. Primary result after retraining is E14.
- **Source:** `analysis/infer_eval_stage.py; analysis/eval_models.py; pipeline_outputs/paper_analysis/tables/results/stage_controlled_auc.csv`

### E07 — Among stage-matched windows, is the v2 score driven by arousals or by quiet sleep?

- **Date:** 2026-10-04
- **What was done:** v2 models, 10 s, stage-matched sleep negatives, positives split by pre-event context.
- **Evaluation:** Patient-bootstrap AUC.
- **Result:** SHHS1 EfficientNet, arousal-preceded vs consolidated: 0.739 [0.725-0.754]. Isolated consolidated vs consolidated: 0.554 [0.544-0.564].
- **Why we got this result:** The remaining separation is mostly windows that follow an arousal. Isolated events in consolidated sleep are close to chance.
- **Status:** current. Repeated on the v3 test set in E15.
- **Source:** `analysis/context_auc.py; pipeline_outputs/paper_analysis/tables/results/context_stage_matched_auc.csv`

### E08 — Is there a chin-EMG rise in the 90 s before an isolated respiratory event?

- **Date:** 2026-10-04
- **What was done:** Event-locked RMS on isolated events, split by arousal, wake, consolidated sleep, and late arousal-or-wake.
- **Evaluation:** Wilcoxon on the within-patient median change, Holm-adjusted.
- **Result:** Consolidated sleep (51.0% of isolated events): level in the last 10 s 0.08 dB, change versus -90..-60 s -0.09 dB (-0.10 to -0.08). Arousal in the previous 20 s (21.5%): level 3.97 dB, change 1.71 dB (1.65 to 1.79).
- **Why we got this result:** In consolidated sleep the chin EMG before an event looks like event-free sleep. The rise is the arousal or wake burst.
- **Status:** current physiology result.
- **Source:** `analysis/fig_physiology.py; analysis/pre_event_context.py; pipeline_outputs/paper_analysis/tables/physiology/table_isolated_events_by_context.csv`

### E09 — How large is the pre-event EMG change for isolated events versus events still in the previous-event tail?

- **Date:** 2026-10-04
- **What was done:** SHHS1 and SHHS2; RMS change from -90..-60 s to -10..0 s, by isolation rule and event type.
- **Evaluation:** Patient-level medians, Wilcoxon, Holm.
- **Result:** SHHS1 isolated events (no event in the previous 120 s): change 0.08 dB (0.06 to 0.10), 54.5% of patients rising.
- **Why we got this result:** A +0.08 dB shift is negligible next to the multi-dB arousal-related changes in E08. It is detectable because the patient count is in the thousands.
- **Status:** current.
- **Source:** `pipeline_outputs/paper_analysis/tables/physiology/table_pre_event_trend.csv`

### E10 — Is the pre-event EMG effect the same across patients?

- **Date:** 2026-10-04
- **What was done:** Random-effects meta-analysis of the per-patient stage-matched pre-event effect, by cohort, stage, and AHI severity.
- **Evaluation:** DerSimonian-Laird; tau, I-squared, 95% prediction interval.
- **Result:** SHHS1 N2, all severities: pooled 1.343 dB [1.292 to 1.395], I-squared 84.0%, prediction interval -1.535 to 4.221 dB (4847 patients).
- **Why we got this result:** The mean is positive, but patients disagree (I-squared about 84%, prediction interval crosses zero). There is no single pre-event pattern.
- **Status:** current.
- **Source:** `analysis/fig_patients.py; pipeline_outputs/paper_analysis/tables/patients/table_meta_analysis_pre_event_effect.csv`

### E11 — Does a patient's pre-event EMG shift repeat from SHHS1 to SHHS2?

- **Date:** 2026-10-04
- **What was done:** Paired visits; AHI, event-free RMS, pre-event shift, and post-event level.
- **Evaluation:** Spearman rho and ICC(3,1).
- **Result:** Pre-event shift: rho 0.143, ICC 0.097 (n=1683). AHI ICC 0.598 on the same pairs.
- **Why we got this result:** The shift is not a stable person-level trait (ICC about 0.10), unlike AHI.
- **Status:** current.
- **Source:** `analysis/fig_patients.py; pipeline_outputs/paper_analysis/tables/patients/table_test_retest.csv`

### E12 — Do CNN architectures differ once the evaluation is corrected?

- **Date:** 2026-10-05
- **What was done:** Pairwise patient-bootstrap differences of ROC-AUC among the v2 CNNs after corrected scoring.
- **Evaluation:** Paired patient bootstrap. Full grid in pairwise_cnn_auc_differences.csv.
- **Result:** Table has 90 pairwise rows. After the v3 retrain, 10 s CNN ROC-AUCs span only 0.593-0.618 (E14).
- **Why we got this result:** The spectrogram CNN family is not the limiting factor. The label and the signal are.
- **Status:** current supporting analysis. Heatmap: pi_packet_corrected/figures/fig_auc_heatmap.png.
- **Source:** `analysis/eval_models.py; pipeline_outputs/paper_analysis/tables/results/pairwise_cnn_auc_differences.csv; pipeline_outputs/pi_packet_corrected/figures/fig_auc_heatmap.png`

### E13 — What should replace the September PI packet?

- **Date:** 2026-10-05
- **What was done:** Corrected packet: validation-chosen threshold, patient-bootstrap CIs, within-patient AUC, stage-controlled scenarios, baselines, and context physiology. Checkpoints not retrained.
- **Evaluation:** Six v2 bugs are listed in README_ERRATA.md.
- **Result:** Errata replaces pi_packet/ numbers. Stage-only AUC exceeds the best chin-EMG model on v2 windows (E05), and stage-matched AUC falls to about 0.59-0.63 (E06).
- **Why we got this result:** The original packet ranked models by a test-tuned sensitivity and by accuracy on a stage-imbalanced set.
- **Status:** current corrected report of the v2 checkpoints. Primary model result after retraining is E14.
- **Source:** `analysis/pi_packet_corrected.py; pipeline_outputs/pi_packet_corrected/README_ERRATA.md`

### E14 — If sampling is sleep-only, 1:1 stage-matched, and free of the recent event, can chin EMG still detect pre-apnea?

- **Date:** 2026-10-09
- **What was done:** v3 retrain. SHHS1, SHHS2, and pooled. 10 s for all models; 20 s for EfficientNet and RF on SHHS1 and SHHS2. Obstructive and mixed apneas and hypopneas (central apneas excluded), at least 15 s event-free, at most 40 pairs per patient. Models: EfficientNet, MobileNet, VGG-16, ResNet-50, DCNN, RF MU-proxy.
- **Evaluation:** Patient-level v3 split. Threshold from validation. ROC-AUC with person-level bootstrap CI (B=1000; both visits of a person resampled together) and within-patient AUC.
- **Result:** 10 s CNNs 0.593-0.618; RF 0.570-0.581. SHHS1 MobileNet 0.614 [0.607-0.620]; SHHS2 MobileNet 0.611 [0.602-0.621]; SHHS2 RF 0.570 [0.562-0.579].
- **Why we got this result:** Removing the stage confound and the post-event tail removes the v2 AUC. Architectures still cluster; none is a useful pre-apnea detector.
- **Status:** current primary model result. Re-evaluated 2026-10-24 with the person-level bootstrap (combined CIs slightly wider; estimates unchanged).
- **Source:** `scripts/run_v3_sweep.py; analysis/v3_scores.py; pipeline_outputs/paper_analysis/tables/results/v3_metrics.csv; pipeline_outputs/v3/`

### E15 — Inside the v3 test set, which positives are still easy?

- **Date:** 2026-10-09
- **What was done:** v3 scores stratified by pre-event context: all windows, consolidated versus consolidated, strictest (consolidated and no event in the previous 120 s), and arousal-preceded versus consolidated negatives.
- **Evaluation:** Within-stage AUC with person-level bootstrap (B=1000). Strictest includes positives with no earlier event that night. Share of positives after an arousal is reported separately (not an AUC).
- **Result:** SHHS1: 22.9% of v3 positives follow an arousal (SHHS2 22.2%). Arousal-preceded versus consolidated negatives: SHHS1 EfficientNet 0.793 [0.784-0.803]; SHHS2 MobileNet 0.770 [0.755-0.785]. Strictest test: SHHS1 EfficientNet 0.565 [0.554-0.577]; SHHS2 MobileNet 0.560 [0.544-0.578].
- **Why we got this result:** The easy positives are still post-arousal bursts. Arousal is not yet controlled in the sampler. Truly isolated consolidated sleep is about 0.55-0.58.
- **Status:** current. Arousal is controlled in the sampler in E24. Re-evaluated 2026-10-24 (person-level bootstrap, B=1000; first-of-night positives in the strictest test).
- **Source:** `analysis/v3_scores.py; pipeline_outputs/paper_analysis/tables/results/v3_context_auc.csv`

### E16 — Can chin EMG alone predict sleep stage on 30 s epochs?

- **Date:** 2026-10-18
- **What was done:** SHHS1 and SHHS2, excluding sleep/wake-only studies. Features are the 1 s chin-EMG RMS envelope already stored by analysis/patient_pass.py, aggregated over each 30 s epoch and scaled to that patient's event-free RMS (median, p10, p90, IQR, SD, fraction high, fraction low). Class-weighted logistic regression. 5-class W/N1/N2/N3/REM and 3-class W/NREM/REM. Same patient splits as the pre-apnea models (split_own; combined uses split_comb).
- **Evaluation:** Fit on train patients only. Test patients only for the reported metrics. Cohen's kappa with patient-bootstrap 95% CI (B=1000). Per-class F1. Confusion matrices.
- **Result:** 5-class kappa: SHHS1 0.238 [0.229-0.245], SHHS2 0.269 [0.258-0.281], pooled 0.240 [0.233-0.247]. SHHS2 per-class F1: W 0.757, REM 0.328, N3 0.308, N2 0.125, N1 0.088. 3-class kappa: SHHS1 0.358 [0.347-0.368], SHHS2 0.357 [0.343-0.370].
- **Why we got this result:** Chin EMG carries wake (high tone) and, more weakly, REM atonia. N1 and N2 are not separable from tone alone, and balancing the classes stops the model from always calling N2. This is the stage confound in E05, measured directly. It does not add a pre-apnea feature once stage is matched (v3).
- **Status:** current stand-alone finding. Not a replacement for the stage-matched pre-apnea result (E14).
- **Source:** `analysis/emg_stage.py; pipeline_outputs/paper_analysis/tables/results/emg_stage_metrics.csv; pipeline_outputs/paper_analysis/tables/results/emg_stage_confusion.csv; pipeline_outputs/paper_analysis/figures/results/fig_emg_stage_shhs2_5class.png`

### E17 — Do putative motor-unit features from one chin-EMG channel detect pre-apnea on the v3 windows?

- **Date:** 2026-10-18
- **What was done:** Pilot, 50 SHHS2 patients (35/8/7 on the existing split), not scaled up. v3 windows at 10 s and 30 s. 60 Hz notch, 20-50 Hz band-pass, 200 Hz, z-score. Convolutive extension R=16 and FastICA (at most 8 sources; M=300 is impossible on one channel). Sources kept only if spike-versus-noise silhouette >= 0.6. 33 sEMG features aggregated per window plus source count. Random forest.
- **Evaluation:** Patient-level split. Test-patient ROC-AUC with patient-bootstrap 95% CI. Also consolidated, strictest (gap >= 120 s), and arousal-preceded slices. Yield of accepted sources by window and by stage.
- **Result:** 10 s: 1.8% of 3786 windows had a source (median best silhouette 0.292, p90 0.443); test ROC-AUC 0.504 [0.500-0.509]. 30 s: 0.8% of 3236 windows; test ROC-AUC 0.500 [0.500-0.500]. Strictest and arousal slices stay at 0.50-0.51.
- **Why we got this result:** One bipolar channel does not support high-density motor-unit decomposition. FastICA sources do not clear the silhouette cutoff, so the feature matrix is empty and the classifier is chance. Source count does not differ meaningfully by stage.
- **Status:** current pilot. Do not scale to SHHS1 or the full cohort.
- **Source:** `analysis/mu_pilot.py; pipeline_outputs/paper_analysis/tables/results/mu_pilot_metrics.csv; pipeline_outputs/paper_analysis/tables/results/mu_pilot_yield.csv; pipeline_outputs/pi_feedback_oct2026/task2_summary.md`

### E18 — What else can a single SHHS chin-EMG channel measure, besides the pre-apnea label?

- **Date:** 2026-10-18
- **What was done:** Literature scan with DOIs: REM atonia, arousal bursts, inspiratory submental activity, ECG contamination, snoring, bruxism, spectral features, motor units. Judged against one bipolar channel at 125 Hz.
- **Evaluation:** No new model. Compared with Tasks 2 and 3 and the v3 pre-apnea results.
- **Result:** Supportable: REM atonia, wake tone, large bursts. Not supportable as a pre-apnea feature once stage is matched. Not supportable from this lead: heart rate, snoring as a respiratory measure, bruxism criteria, motor-unit decomposition.
- **Why we got this result:** Those other measurements need EEG, airflow, a microphone, masseter EMG, or a high-density grid. The chin lead mostly repeats stage and arousal.
- **Status:** current. Task 5 (respiratory channels) is the remaining open item.
- **Source:** `docs/chin_emg_literature.md; pipeline_outputs/pi_feedback_oct2026/task4_summary.md`

### E19 — Do breathing, oxygen, heart, or brain signals add a pre-apnea warning beyond chin EMG?

- **Date:** 2026-10-19
- **What was done:** SHHS2, same v3 10 s windows and patient split (395 test patients). One small 1D encoder per channel, concatenated. Missing channels masked. Configs: chin EMG; airflow+chest+abdomen; chin+those; all plus SpO2, ECG, EEG. Separate Wang-style run: 90 s of the three respiratory signals to predict an event in the next 30 s. Re-evaluated 2026-10-24 (no retraining) with the E15 slice definitions and with positives moved 5 s before onset (analysis/modality_reeval.py).
- **Evaluation:** Validation AUC for early stopping. Test ROC-AUC with patient-bootstrap 95% CI. Strictest as in E15: within-stage AUC, consolidated positives with no event in the previous 120 s (or none that night) against consolidated negatives, B=1000. 5 s change on matched events with a shared bootstrap.
- **Result:** All windows: chin 0.573 [0.563-0.582], breathing 0.637 [0.623-0.649], chin+breathing 0.644 [0.631-0.655], all signals 0.712 [0.700-0.722]; Wang 90 s 0.722 [0.708-0.735]. Strictest at onset: chin 0.539 [0.521-0.554], breathing 0.590 [0.572-0.609], chin+breathing 0.596 [0.577-0.615], all 0.646 [0.629-0.663]. Strictest 5 s before onset: chin 0.534 [0.516-0.551], breathing 0.554 [0.534-0.572], chin+breathing 0.554 [0.535-0.573], all 0.616 [0.599-0.632] (matched-event change: chin -0.003, breathing -0.036, all -0.029).
- **Why we got this result:** Breathing's quiet-sleep advantage at onset is mostly the start of the event (a hypopnea is defined by the airflow drop): 5 s earlier it is close to chin EMG. The full set (with SpO2, ECG, EEG) keeps a modest quiet-sleep signal 5 s before onset; which channel carries it was not tested. The original strictest slice (all negatives, plain AUC) hid this by comparing quiet-sleep positives with restless negatives.
- **Status:** current comparison, re-evaluated 2026-10-24. Main model stays chin EMG. Original strictest numbers (ablation_metrics.csv) are superseded by ablation_metrics_e15def*.csv. Both visits, 3 seeds: E22.
- **Source:** `analysis/modality_ablation.py; analysis/modality_reeval.py; pipeline_outputs/modality_ablation/ablation_metrics.csv; pipeline_outputs/modality_ablation/ablation_metrics_e15def.csv; pipeline_outputs/modality_ablation/ablation_metrics_e15def_h5.csv; pipeline_outputs/modality_ablation/ablation_paired_change_h5.csv; pipeline_outputs/pi_feedback_oct2026/task5_summary.md`

### E20 — Does the v3 result survive if the 10 s window ends before the scored onset (5 s; sweep 1-10 s)?

- **Date:** 2026-10-24
- **What was done:** Saved v3 10 s checkpoints for all six models, no retraining. Same test patients and the same negative windows as E14. Each test positive moved from [onset-10, onset] to [onset-10-h, onset-h] (pipeline/windows_v3.py, horizon_sec=h) and kept only if it still met the v3 rules (>= 15 s event-free before the window start, window in sleep); at h=5, 14.7-15.1% of positives were dropped, not replaced. Sweep h = 1, 2, 3, 5, 10 s on the events present at every h. Horizon-0 windows were re-derived from the EDFs and matched the cache.
- **Evaluation:** As analysis/v3_scores.py, with person-level bootstrap (B=1000; both visits of a person resampled together). Change tested with one bootstrap shared by both horizons, on each horizon's own test set and on matched events; Holm over all 108 paired tests.
- **Result:** At 5 s, as tested: all windows SHHS1 -0.011 to -0.005, SHHS2 -0.033 to -0.019, combined -0.020 to -0.012; strictest SHHS1 -0.014 to -0.011, SHHS2 -0.033 to -0.020, combined -0.024 to -0.016. Same events, strictest: SHHS1 -0.012 to -0.007, SHHS2 -0.030 to -0.018, combined -0.023 to -0.015 (combined Holm p < 0.001 for every CNN); same events, all windows on SHHS1 -0.004 to +0.002. Sweep, strictest: -0.022 to -0.005 at 1 s, -0.038 to -0.016 at 10 s; CNN AUC at 10 s 0.525-0.550. RF all windows at 5 s +0.001 to +0.011.
- **Why we got this result:** About half of the loss is already present one second before onset, so the last second (most likely the start of a hypopnea, whose onset is hard to time) carries part of the at-onset score; a precursor that strengthens right before onset cannot be excluded. On SHHS1 the all-windows drop is mostly which events survive the shift, not the shift itself.
- **Status:** current. E14/E15 at-onset AUCs are a modest overestimate; the conclusion (close to chance in quiet sleep) stands.
- **Source:** `analysis/v3_horizon.py; analysis/fig_horizon.py; scripts/write_horizon5_summary.py; pipeline_outputs/paper_analysis/tables/results/v3_horizon{1,2,3,5,10}_*.csv; pipeline_outputs/paper_analysis/tables/results/v3_horizon_sweep.csv; pipeline_outputs/paper_analysis/figures/results/fig_horizon_sweep.png; pipeline_outputs/pi_feedback_oct2026/horizon5_summary.md`

### E21 — Which of oxygen, ECG and EEG carries the full set's quiet-sleep signal (E19)?

- **Date:** 2026-10-24
- **What was done:** SHHS2, same cached v3 windows and split as E19, same recipe (LateFusion, Adam 1e-3, batch 64, <= 6 epochs, early stopping on validation AUC). Models on SpO2, ECG, EEG and chin EMG alone, the full set, and the full set minus each of SpO2, ECG, EEG; 3 seeds each, scores averaged per window. Windows ending at onset and positives moved 5 s earlier (same negatives).
- **Evaluation:** E15 strictest test (within-stage AUC, consolidated negatives, person bootstrap B=1000). Contribution of a signal = AUC(full) - AUC(full without it) on the same windows, shared bootstrap; Holm over all tests.
- **Result:** Strictest, alone, at onset / 5 s before: EEG 0.605 [0.588-0.622] / 0.612 [0.595-0.629]; SpO2 0.588 [0.573-0.605] / 0.581 [0.566-0.596]; chin 0.540 [0.523-0.556] / 0.535 [0.517-0.551]; ECG 0.495 [0.477-0.512] / 0.493 [0.474-0.512]; full set 0.656 [0.639-0.673] / 0.623 [0.605-0.639]. Contribution at 5 s: EEG +0.026 [+0.017 to +0.034], SpO2 +0.019 [+0.008 to +0.030], ECG -0.004 [-0.007 to +0.000]. Largest seed-to-seed range 0.018.
- **Why we got this result:** EEG and oxygen each carry a quiet-sleep signal that does not fade when the window ends 5 s early, so it is not the event onset; ECG carries none. Possible sources (not tested): sub-threshold arousal or sleep-depth changes within a stage in the EEG, and unscored flow limitation lowering SpO2 before a scored event.
- **Status:** current. The full set's quiet-sleep signal is EEG plus SpO2. Replicated on SHHS1 in E22.
- **Source:** `analysis/modality_signals.py; pipeline_outputs/modality_ablation/signals_metrics.csv; pipeline_outputs/modality_ablation/signals_paired.csv; pipeline_outputs/modality_ablation/signals/`

### E22 — Do the other-signal results (E19, E21) replicate on SHHS1?

- **Date:** 2026-10-28
- **What was done:** E19 and E21 configs (chin, breathing, chin+breathing, SpO2, ECG, EEG, full set, full set minus SpO2/ECG/EEG), same recipe and 3 seeds, trained and tested separately on SHHS1 and SHHS2 from one code path (analysis/modality_cohort.py). The SHHS2 windows were rebuilt and are bit-identical to the E19 cache. SHHS1 airflow is read from the second airflow channel (NEW AIR, AUX and variants) where a night has one, as in E27; the first SHHS1 run (modality_ablation/cohorts) took the channel labelled AIRFLOW, which on those nights is an unconnected input. Test windows: SHHS1 31356 positives, SHHS2 14630; recordings scored sleep/wake only are left out, as in v3_scores.
- **Evaluation:** E15 strictest test (within-stage AUC, consolidated negatives, person bootstrap B=1000), windows ending at onset and positives moved 5 s earlier (same negatives). Seed-averaged scores. Drop-one contribution = AUC(full) - AUC(full without X), shared bootstrap, Holm over the file.
- **Result:** Strictest at onset / 5 s before. SHHS1: EEG 0.635 [0.624-0.646] / 0.631 [0.619-0.643]; SpO2 0.632 [0.619-0.644] / 0.627 [0.615-0.639]; breathing 0.648 [0.636-0.658] / 0.551 [0.540-0.563]; chin 0.539 [0.527-0.551] / 0.535 [0.523-0.547]; ECG 0.524 [0.511-0.536] / 0.522 [0.509-0.534]; full set 0.721 [0.711-0.732] / 0.653 [0.642-0.665]. SHHS2: EEG 0.603 [0.587-0.620] / 0.610 [0.593-0.626]; SpO2 0.589 [0.573-0.605] / 0.582 [0.567-0.597]; breathing 0.594 [0.574-0.612] / 0.551 [0.532-0.570]; chin 0.541 [0.525-0.558] / 0.536 [0.518-0.552]; ECG 0.494 [0.476-0.512] / 0.492 [0.473-0.512]; full set 0.655 [0.639-0.672] / 0.622 [0.605-0.637]. Contribution at 5 s, SHHS1: EEG +0.029 [+0.025 to +0.034], SpO2 +0.050 [+0.042 to +0.060], ECG +0.005 [+0.004 to +0.007]; SHHS2: EEG +0.025 [+0.016 to +0.033], SpO2 +0.020 [+0.009 to +0.032], ECG -0.004 [-0.007 to +0.000]. Largest seed range 0.017.
- **Why we got this result:** The visit-2 pattern holds on visit 1: EEG and oxygen carry a quiet-sleep signal that survives a 5-s gap, breathing loses most of its advantage when the window ends before the event, chin EMG stays near 0.54, and ECG adds at most 0.005. Visit 1 scores are higher for the oxygen-containing sets. With the right SHHS1 airflow channel breathing 5 s before onset is the same on both visits; the first run was 0.02-0.04 higher for every set with airflow, all of it on the nights that had the unconnected channel, which picks up some non-breathing interference (power near 1-5 Hz) that carries pre-event information.
- **Status:** current. Supersedes the SHHS2-only scope of E19 and E21 (their numbers are reproduced within 0.002).
- **Source:** `analysis/modality_cohort.py; pipeline_outputs/modality_ablation/cohorts2/cohort_metrics.csv; pipeline_outputs/modality_ablation/cohorts2/cohort_paired.csv; pipeline_outputs/modality_ablation/cohorts2/<cohort>/`

### E23 — Does a model trained on windows that end 5 s before onset warn better than the at-onset models?

- **Date:** 2026-10-28
- **What was done:** Training and validation positives replaced by their windows ending 5 s before onset (dropped if a v3 rule fails; negatives unchanged); everything else as before. Small models (chin, breathing, SpO2, EEG, full set; 3 seeds) on both visits; chin-EMG EfficientNet (v3 recipe) on both visits, plus an unchanged re-run on SHHS2 to measure how much re-training alone moves the AUC.
- **Evaluation:** Same test windows for both models (positives 5 s before onset, v3 negatives); strictest within-stage AUC; difference trained-early minus trained-at-onset with a shared person bootstrap; Holm over each file.
- **Result:** Strictest 5 s before onset, trained at onset -> trained 5 s early. Small models, SHHS1: chin 0.535 -> 0.535, breathing 0.551 -> 0.574, SpO2 0.627 -> 0.632, EEG 0.631 -> 0.628, full set 0.653 -> 0.685; SHHS2: chin 0.536 -> 0.536, breathing 0.551 -> 0.565, SpO2 0.582 -> 0.584, EEG 0.610 -> 0.609, full set 0.622 -> 0.631. EfficientNet: SHHS1 0.551 -> 0.549 (-0.003 [-0.010 to +0.004]); SHHS2 0.530 -> 0.551 (+0.022 [+0.005 to +0.038]). Plain re-run (SHHS2): +0.006 [-0.004 to +0.016].
- **Why we got this result:** Chin EMG learns the same thing whichever end point it is trained on, and SpO2 and EEG change little: their signal does not depend on the onset. Breathing and the full set gain at 5 s on SHHS1 (smaller and not significant after Holm on SHHS2), so part of breathing's early-window signal is only found when it is trained for it.
- **Status:** current. The chin-EMG conclusion does not depend on how the model was trained.
- **Source:** `analysis/modality_cohort.py; analysis/retrain_cnn.py; pipeline_outputs/modality_ablation/cohorts2/early_paired.csv; pipeline_outputs/v3_retrain/retrain_paired.csv; pipeline_outputs/v3_retrain/retrain_metrics.csv`

### E24 — With arousal controlled in the sampler, does the chin EMG find a pre-event signal?

- **Date:** 2026-10-28
- **What was done:** pipeline/windows_v3.py gained an optional context match: every positive is paired with a negative of the same stage and the same preceding context at the window end (arousal in the previous 20 s, wake in the previous 30 s, consolidated for 90 s, other). All windows rebuilt on both visits (seed design 'v3ctx'); EfficientNet re-trained with the v3 recipe; original and re-trained models scored on the v3 and the arousal-matched test sets.
- **Evaluation:** Plain AUC on all windows; within-stage AUC for the context slices and within stage-and-context on the matched set; person bootstrap B=1000; paired differences against the original model, Holm over the file.
- **Result:** SHHS1: matched positives 210707 of 214494 (after an arousal 36580 vs 47844). Original model, all windows, v3 test 0.610 [0.604-0.617] vs matched test 0.569 [0.564-0.575]. Matched test, original -> arousal-matched model: strictest -0.020 [-0.030 to -0.011], arousal vs arousal +0.007 [-0.003 to +0.016]; arousal-preceded vs consolidated on the v3 test 0.793 -> 0.689; SHHS2: matched positives 94943 of 96246 (after an arousal 17909 vs 21619). Original model, all windows, v3 test 0.605 [0.596-0.614] vs matched test 0.575 [0.567-0.584]. Matched test, original -> arousal-matched model: strictest -0.022 [-0.035 to -0.010], arousal vs arousal +0.020 [+0.006 to +0.036]; arousal-preceded vs consolidated on the v3 test 0.764 -> 0.661.
- **Why we got this result:** Matching the arousal context in the test set alone lowers the original model's score, confirming that part of the v3 AUC was the arousal burst. Training without that shortcut makes the model use arousals less but does not find a better quiet-sleep signal.
- **Status:** current. Closes the arousal-control item left open in E15.
- **Source:** `pipeline/windows_v3.py (context option); analysis/retrain_cnn.py; pipeline_outputs/v3_retrain/retrain_metrics.csv; pipeline_outputs/v3_retrain/retrain_paired.csv; pipeline_outputs/v3_retrain/ctx_counts.csv`

### E25 — Does E23 hold for the other networks, other gaps, repeated training runs and both visits?

- **Date:** 2026-10-28
- **What was done:** SHHS1 and SHHS2, v3 recipe. All six chin-EMG models re-trained on windows ending 5 s before onset; EfficientNet re-trained three times (seeds 42, 1, 2) both on the v3 windows (plain re-run) and on the 5-s windows; EfficientNet re-trained on windows ending 1 s and 10 s before onset (analysis/retrain_cnn.py). SHHS1 was trained on SciNet Trillium (CPU; caches rebuilt there and identical to the Mac's, scinet/retrain_shhs1.sh).
- **Evaluation:** Strictest within-stage AUC on the test windows at the trained gap; re-trained minus original on the same windows, and seed-averaged 5-s runs minus seed-averaged re-runs, shared person bootstrap B=1000 per visit, Holm over the file.
- **Result:** SHHS1, strictest 5 s before, original -> re-trained 5 s early: EfficientNet 0.551 -> 0.549 (-0.003 [-0.010 to +0.004]); MobileNet 0.554 -> 0.546 (-0.008 [-0.016 to -0.000]); ResNet-50 0.558 -> 0.554 (-0.004 [-0.013 to +0.005]); VGG-16 0.537 -> 0.530 (-0.007 [-0.012 to -0.001]); DCNN 0.543 -> 0.543 (+0.000 [-0.005 to +0.005]); random forest 0.536 -> 0.541 (+0.006 [-0.001 to +0.012]). EfficientNet seeds (42, 1, 2), re-run: 0.551, 0.551, 0.552; trained 5 s early: 0.549, 0.557, 0.554; seed-averaged difference +0.003 [-0.003 to +0.009]. Other gaps: 1 s 0.559 -> 0.555 (-0.003 [-0.010 to +0.004]); 10 s 0.538 -> 0.545 (+0.008 [-0.001 to +0.017]). 0 of the six 5-s differences pass Holm. SHHS2, strictest 5 s before, original -> re-trained 5 s early: EfficientNet 0.530 -> 0.551 (+0.022 [+0.005 to +0.038]); MobileNet 0.540 -> 0.550 (+0.011 [-0.002 to +0.024]); ResNet-50 0.533 -> 0.550 (+0.017 [+0.002 to +0.033]); VGG-16 0.527 -> 0.545 (+0.018 [+0.002 to +0.033]); DCNN 0.533 -> 0.550 (+0.016 [+0.005 to +0.029]); random forest 0.539 -> 0.541 (+0.002 [-0.009 to +0.014]). EfficientNet seeds (42, 1, 2), re-run: 0.536, 0.530, 0.542; trained 5 s early: 0.551, 0.552, 0.542; seed-averaged difference +0.012 [-0.003 to +0.027]. Other gaps: 1 s 0.539 -> 0.554 (+0.016 [-0.001 to +0.032]); 10 s 0.522 -> 0.548 (+0.026 [+0.007 to +0.042]). 0 of the six 5-s differences pass Holm.
- **Why we got this result:** On SHHS2 training on earlier windows lifts every CNN slightly (about +0.01 to +0.02, the same direction for all, none significant after Holm; the random forest does not move). On SHHS1 the lift is gone: the seed-averaged EfficientNet difference is about zero and the other networks scatter around zero (several slightly lower). Every model stays near 0.55. No reproducible pre-onset signal in the chin EMG that training for it can find.
- **Status:** current. Closes the one-network, one-gap, one-run and one-visit limitations of E23.
- **Source:** `analysis/retrain_cnn.py; scinet/retrain_shhs1.sh; pipeline_outputs/v3_retrain/retrain_paired.csv; pipeline_outputs/v3_retrain/retrain_seeds.csv; pipeline_outputs/v3_retrain/retrain_metrics.csv`

### E26 — Where does the EEG and oxygen quiet-sleep signal come from, and do unscored arousals explain what is left?

- **Date:** 2026-10-25
- **What was done:** Strictest-test windows of the SHHS1 and SHHS2 test recordings (onset and 5 s before). Interpretable measurements from the raw EDF and scoring: EEG relative band powers, an 8-30 Hz shift and a sub-threshold arousal index (largest 3-s 8-30 Hz power over the previous 50 s), SpO2 level, slope and 60-s variability, chin power, time since the last desaturation, respiratory event and arousal, hours since sleep onset, stage-bout length (analysis/signal_source.py).
- **Evaluation:** Within-stage AUC of each measurement; each model's AUC within stage x quintile of one measurement (or of an out-of-fold logistic score of all of them), paired with a shared person bootstrap (B=1000), Holm.
- **Result:** SHHS1: alone, EEG beta 0.576 [0.563-0.589], EEG delta 0.459 [0.448-0.471], sub-threshold arousal index 0.512 [0.501-0.523], SpO2 SD over the previous 60 s 0.561 [0.550-0.573], time since the last arousal 0.447 [0.434-0.459]; all measurements together 0.590 [0.577-0.603]. EEG model within beta quintiles 0.630 -> 0.604 (80% of the margin left); SpO2 model within SpO2-SD quintiles 0.628 -> 0.608 (85% of the margin left); EEG model within all measurements 0.630 -> 0.604 (79% of the margin left); chin EfficientNet within arousal-index quintiles 0.553 -> 0.552 (99% of the margin left); SHHS2: alone, EEG beta 0.562 [0.543-0.579], EEG delta 0.451 [0.432-0.469], sub-threshold arousal index 0.519 [0.504-0.533], SpO2 SD over the previous 60 s 0.581 [0.564-0.600], time since the last arousal 0.436 [0.417-0.454]; all measurements together 0.609 [0.593-0.626]. EEG model within beta quintiles 0.610 -> 0.589 (81% of the margin left); SpO2 model within SpO2-SD quintiles 0.582 -> 0.555 (67% of the margin left); EEG model within all measurements 0.610 -> 0.575 (68% of the margin left); chin EfficientNet within arousal-index quintiles 0.530 -> 0.529 (98% of the margin left).
- **Why we got this result:** The EEG signal is partly lighter sleep within the scored stage (more beta, less delta) and the oxygen signal partly SpO2 oscillation in the minute before (unscored desaturation cycles); most of each is not captured by these measurements. A sub-threshold arousal burst does not separate the classes and explains none of the chin or EEG signal.
- **Status:** current. Closes the 'source untested' and 'scored arousals only' limitations of E21-E24, within these proxies.
- **Source:** `analysis/signal_source.py; pipeline_outputs/signal_source/feature_auc.csv; pipeline_outputs/signal_source/conditioned_auc.csv; pipeline_outputs/signal_source/interpretable_auc.csv`

### E27 — Does the Vetter et al. (2023) neonatal apnea model, with their preprocessing, predict apnea/hypopnea on SHHS, and how much of it survives our tests?

- **Date:** 2026-10-27
- **What was done:** Their published code re-implemented on SHHS1 and SHHS2 (analysis/vetter_nam.py). Four of their six inputs (airflow, thoracic plus abdominal effort, heart rate, SpO2; SHHS has no PPG or PCO2), decimated to 5 Hz, z-scored per window, heart rate and SpO2 scaled to [-1, 1] over 50-240 bpm and 60-100%. Neural additive model with one small CNN per signal, BCE, AdamW lr 1e-4, batch 64, 10 epochs, last epoch kept, per-recording class-balanced sampling. Their windows (30 s ending 0-150 s before onset, controls at least 3 min from any event) and our v3 windows (10 s and 30 s, at onset and half a window before); one-signal versions of both. Three seeds averaged, v3 patient splits. Airflow is read from the second airflow channel (NEW AIR, AUX and variants) where an SHHS1 night has one: the channel labelled AIRFLOW on those nights carries no breathing (analysis/airflow_check.py); 179 SHHS1 nights have only AIRFLOW.
- **Evaluation:** Plain AUC, within-stage AUC on sleep windows and the strictest test, person bootstrap B=1000, on the test recordings of each visit.
- **Result:** SHHS1: their design at 15 s, plain 0.725 [0.717-0.732], within stage 0.718 [0.709-0.726], strictest 0.660 [0.648-0.671] (controls 34% wake, positives 24%); strictest by lag 0 s 0.748, 15 s 0.660, 30 s 0.642, 60 s 0.627, 90 s 0.631, 120 s 0.622, 150 s 0.613; one signal at 15 s, strictest: airflow 0.583, effort 0.645, heart rate 0.543, SpO2 0.572. v3 windows, strictest: 10 s at onset 0.693 [0.682-0.704], 5 s before 0.597 [0.586-0.610]; 30 s at onset 0.728 [0.718-0.738], 15 s before 0.587 [0.577-0.597]; one signal, 10 s window 5 s before: airflow 0.540, effort 0.589, heart rate 0.549, SpO2 0.528; SHHS2: their design at 15 s, plain 0.802 [0.793-0.811], within stage 0.732 [0.716-0.747], strictest 0.693 [0.676-0.711] (controls 44% wake, positives 15%); strictest by lag 0 s 0.774, 15 s 0.693, 30 s 0.666, 60 s 0.649, 90 s 0.641, 120 s 0.631, 150 s 0.620; one signal at 15 s, strictest: airflow 0.577, effort 0.688, heart rate 0.556, SpO2 0.603. v3 windows, strictest: 10 s at onset 0.729 [0.715-0.746], 5 s before 0.600 [0.582-0.618]; 30 s at onset 0.746 [0.730-0.761], 15 s before 0.587 [0.571-0.600]; one signal, 10 s window 5 s before: airflow 0.552, effort 0.582, heart rate 0.553, SpO2 0.565.
- **Why we got this result:** Their design reproduces their headline on SHHS2, but part of it is wake: its controls are far more often wake than its positives, so the within-stage AUC is about 0.07 lower (on SHHS1 the wake gap and the drop are small). The strictest test lowers both further. Effort carries most of the signal on its own. The strictest AUC falls with lag and then levels off near 0.61-0.65 from 60 to 150 s, so far from any event it still separates event-prone stretches of the night rather than giving a warning. Their controls sit at least 3 min from any event, so their-design numbers are not comparable to v3 ones. On v3 windows the respiratory model is well above chin EMG at onset and still above it 5 s before, but drops by about 0.09-0.13 over those 5 s, so much of the onset margin is the event itself starting. A first run took the SHHS1 channel labelled AIRFLOW, which on most visit-1 nights that also carry NEW AIR or AUX is not airflow (breathing-band power 0.12 against 0.86-0.96, correlation with thorax 0.11 against 0.4-0.8); with the right channel airflow alone on SHHS1 matches SHHS2, and the four-signal model moves by under 0.01 because effort carries it.
- **Status:** current. Respiratory comparison for the chin-EMG results (E20-E26).
- **Source:** `analysis/vetter_nam.py; scinet/vetter_train_job.sh; pipeline_outputs/vetter2/vetter_metrics.csv; pipeline_outputs/vetter2/vetter_windows.csv; analysis/airflow_check.py; pipeline_outputs/vetter/airflow_check.csv`

### E28 — How often does the sliding 10-s window need to move: does a finer stride catch more events, and what does it cost?

- **Date:** 2026-10-27
- **What was done:** The E27 respiratory model on 10-s v3 windows (three seeds averaged) scored over whole nights every 0.1 s on every test night and 150 validation nights per visit, then read at strides of 0.1, 0.25, 0.5, 1, 2, 5 and 10 s (analysis/stride_sweep.py). An alarm is an upward threshold crossing with a 30-s refractory period; an event counts as caught by an alarm in the 60 s before its onset. Chance level: each test night's score track shifted circularly against its own events (at least 10 min, 20 random shifts), so the alarms keep their number and clustering but not their timing. Run time measured on 3 whole nights, 1 and 4 CPU threads, for the respiratory model and for the chin EfficientNet (timed on 2,000 windows per stride and scaled; its batched input checked equal to the training path).
- **Evaluation:** Threshold set on the validation nights for 2, 5 and 10 false alarms per hour, applied to the test nights; sensitivity for all and for isolated events (none in the previous 120 s), median lead time; the same thresholds on the shifted tracks (mean and 2.5-97.5% range over shifts).
- **Result:** SHHS1 (869 test nights, 164,080 events): sensitivity at 10 false alarms/h by stride 0.1 s 0.484, 0.5 s 0.484, 1 s 0.484, 2 s 0.481, 5 s 0.465, 10 s 0.452; isolated events 0.205 at 0.1 s, 0.200 at 10 s; at 2 false alarms/h 0.180 at 0.1 s and 0.172 at 10 s; median lead 36 s; chance (shifted tracks, 10 false alarms/h, 1 s): all events 0.345 [0.342-0.349] against 0.484, isolated 0.267 [0.262-0.272] against 0.206; model minus chance by stride 0.1 s +0.141, 1 s +0.139, 10 s +0.122; SHHS2 (397 test nights, 66,642 events): sensitivity at 10 false alarms/h by stride 0.1 s 0.400, 0.5 s 0.401, 1 s 0.398, 2 s 0.397, 5 s 0.389, 10 s 0.385; isolated events 0.156 at 0.1 s, 0.156 at 10 s; at 2 false alarms/h 0.125 at 0.1 s and 0.127 at 10 s; median lead 35 s; chance (shifted tracks, 10 false alarms/h, 1 s): all events 0.239 [0.230-0.249] against 0.398, isolated 0.179 [0.172-0.186] against 0.154; model minus chance by stride 0.1 s +0.161, 1 s +0.159, 10 s +0.150. Compute on 1 thread, 3 models: 5.99 s per hour of recording at 0.1 s, 0.60 s at 1 s, 0.058 s at 10 s; one window 2.7 ms. Chin EfficientNet-B0 (one model, 64x64 spectrogram): 38.5 s per hour at 0.1 s, 3.56 s at 1 s, 0.36 s at 10 s; one window 3.4 ms.
- **Why we got this result:** Consecutive windows at sub-second strides share almost all their samples, so the score barely changes between them and the same alarms fire: sensitivity is flat from 0.1 s to 2 s and only 1.5-3 points lower at 10 s. Cost grows with the number of windows, ten-fold per ten-fold finer stride. A 1-s stride keeps the 0.1-s detection at a tenth of the cost; for this small model even 0.1 s is cheap. The chin EfficientNet costs about six times as much as the three respiratory models together but stays far inside real time (a few ms per window against a 100-ms budget at 0.1 s). Events are frequent, so blind alarms at the same rate already catch about a quarter to a third of them. The model adds 0.13-0.16 on top of that for events overall (the lift too is flat down to 2 s), but on isolated events it is below chance: its alarms bunch up in event-dense stretches of the night and come less often than blind ones before an event that follows a quiet stretch. It knows when events cluster, not when the next one is coming.
- **Status:** current. Detection is for the respiratory model; run time for it and the chin EfficientNet.
- **Source:** `analysis/stride_sweep.py; pipeline_outputs/stride2/stride_events_v3w10.csv; pipeline_outputs/stride2/stride_chance_v3w10.csv; pipeline_outputs/stride2/stride_timing_v3w10_shhs2.csv; pipeline_outputs/stride2/stride_timing_chin_shhs2.csv`

## What we learned

1. The v2 AUCs (about 0.65 on SHHS1 and 0.74 on SHHS2 at 10 s) are mostly sleep stage: a stage-only logistic regression reaches 0.717 [0.708-0.726] and 0.851 [0.843-0.858], above the best chin-EMG CNN on the same windows.
2. Tuning the threshold on the test set forced every v2 report to 90% sensitivity and inflated specificity, accuracy, and F2. ROC-AUC and PR-AUC were not moved by that choice, but they were still computed on wake-heavy, partly post-event negatives.
3. Stage-matched re-scoring of the same checkpoints drops 10 s AUC to about 0.59-0.63. Retraining under v3 (sleep only, 1:1 stage match, at least 15 s event-free) leaves every CNN at 0.593-0.618 and the random forest at 0.570-0.581.
4. What still separates is arousal, not apnea. About 23% of v3 positives follow an arousal and those reach AUC about 0.75-0.80, while the strictest consolidated-sleep test is 0.548-0.580. In consolidated sleep the change over the 90 s before an isolated event is -0.09 dB (level in the last 10 s 0.08 dB).
5. The effect is neither shared nor stable: SHHS1 N2 I-squared is 84.0%, the 95% prediction interval crosses zero, and the within-person pre-event shift has ICC 0.097 across visits. Changing the CNN does not change this.
6. A window ending exactly at the hand-scored onset slightly flatters the CNNs. On the same events, ending it 5 s earlier lowers the strictest test by SHHS1 -0.012 to -0.007, SHHS2 -0.030 to -0.018, combined -0.023 to -0.015, about half of it already at 1 s, and at 10 s the strictest test is 0.525-0.550 (E20).
7. The loose ends do not change this. On both visits EEG (0.631, 0.610) and SpO2 (0.627, 0.582) keep a quiet-sleep signal 5 s before onset while chin EMG stays at 0.535 and 0.536 (E22). Training the chin EfficientNet on windows that end 5 s early gives 0.549 and 0.551 at 5 s (E23). Matching arousal context in the sampler lowers the original model from 0.610 to 0.569 (SHHS1) and 0.605 to 0.575 (SHHS2) on all windows, and re-training on matched windows gives 0.538 and 0.535 on the strictest test (E24).
8. The EEG and oxygen signals are not hidden arousals. A sub-threshold EEG arousal index separates almost nothing (0.512, 0.519) and holding it fixed leaves 100% and 99% of the EEG model's margin and 99% and 98% of the chin network's. Part of the EEG signal is lighter sleep within the stage (beta 0.576, 0.562) and part of the oxygen signal is SpO2 oscillation in the minute before (0.561, 0.581) (E26).
9. A respiratory model built the way Vetter et al. (2023) built theirs reaches their headline on SHHS2 (0.802 plain), but 0.660 and 0.693 on the strictest test. On v3 windows ending 5 s before onset it gives 0.597 and 0.600, against 0.535 and 0.536 for chin EMG; effort carries most of it (E27). Moving the window every 1 s instead of every 0.1 s gives the same alarms (sensitivity at 10 false alarms/h 0.484 vs 0.484, 0.400 vs 0.398) at a tenth of the compute (E28). Against blind alarms at the same rate it gains on events overall (0.484 vs 0.345, 0.398 vs 0.239) but is below chance on isolated ones (0.206 vs 0.267, 0.154 vs 0.179): it finds event-dense stretches, not the next event.
