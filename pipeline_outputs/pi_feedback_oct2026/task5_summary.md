# Task 5 summary — adding other signals

Same corrected 10-second windows and the same patient split as the rest of the project. SHHS2 only: 1,843 people to train, 395 to test (29,434 test windows). Each signal gets its own small neural net. The nets are combined at the end. If a recording is missing a signal, that signal is marked missing. It is not filled in with a fake flat line.

A score of 0.50 means the model is no better than chance. A score of 1.00 would mean it always ranks a true pre-apnea window above a quiet one. The range in brackets is the 95% confidence interval, computed by resampling people, not individual windows.

> **Correction (2026-10-24).** The "quiet sleep" column below compared quiet-sleep events against all normal windows, used a plain AUC, and left out first-of-night events, so it is not the same test as the chin-muscle networks' strictest test. Re-scored with the same definition (same saved models, no retraining; `analysis/modality_reeval.py`), and with windows ending 5 s before the event:
>
> | Signals | Quiet sleep, at the event | Quiet sleep, 5 s before |
> |---|---|---|
> | Chin muscle only | 0.54 | 0.53 |
> | Breathing (airflow, chest, abdomen) | 0.59 | 0.55 |
> | Chin + breathing | 0.60 | 0.55 |
> | Those, plus oxygen, ECG, and EEG | 0.65 | 0.62 |
>
> Breathing's quiet-sleep gain is mostly the start of the event; the full set keeps a modest signal 5 s early. Files: `pipeline_outputs/modality_ablation/ablation_metrics_e15def.csv`, `ablation_metrics_e15def_h5.csv`.

## Main comparison (10 seconds before the event)

| Signals | All test windows | Quiet sleep, no recent event | Window right after a brief awakening |
|---|---|---|---|
| Chin muscle only | 0.57 [0.56–0.58] | 0.51 [0.49–0.52] | 0.69 [0.68–0.71] |
| Breathing only (airflow, chest, abdomen) | 0.64 [0.62–0.65] | 0.55 [0.53–0.57] | 0.75 [0.74–0.77] |
| Chin muscle + breathing | 0.64 [0.63–0.66] | 0.55 [0.53–0.57] | 0.78 [0.76–0.79] |
| All of the above, plus oxygen, ECG, and EEG | 0.71 [0.70–0.72] | 0.57 [0.55–0.58] | 0.84 [0.83–0.85] |

Chin muscle alone matches the earlier conclusion: a little above chance on average, and chance when the sleep is quiet and no event just happened. Breathing helps. Adding oxygen, heart, and brain signals helps more on the average test, mostly because those windows often include a brief awakening. On the hard test (quiet sleep, nothing in the previous 2 minutes), even all signals together only reach 0.57.

This chin-only model is smaller than the image models in the earlier table, so 0.57 should be compared with the other rows here, not with the older 0.61. The pattern is the same.

## A published breathing setup, for comparison

Wang, Koprinska, and Jeffries (2023) used 90 seconds of airflow plus chest and abdominal movement to predict whether an event would start in the next 30 seconds. They reported accuracy above 81% on a different dataset, with equal numbers of event and non-event examples.

The same setup on our SHHS2 split scores 0.72 [0.71–0.74]. That is better than chin muscle on the 10-second task, and similar to our "all signals" row. It is not the hard test above. Their accuracy number is also not the same statistic as ours.

## What this means

The main model should stay chin muscle only, as already decided. Other signals raise the average score, but they do not create a reliable warning in quiet sleep. The gain shows up when a brief awakening is already under way.

Files: `pipeline_outputs/modality_ablation/ablation_metrics.csv`. Code: `analysis/modality_ablation.py`.
