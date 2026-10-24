# Horizon test: does v3 survive a window that ends 5 s before onset?

Saved v3 10-s checkpoints, no retraining. Same test patients (split.json) and the same negative windows as the
horizon-0 v3 test set. Each test positive was moved from [onset - 10 s, onset] to [onset - 15 s, onset - 5 s] and
kept only if the moved window still met the v3 rules (>= 15 s event-free before the window start, window entirely
in sleep); positives that failed were dropped, not replaced. "All windows" is the plain ROC-AUC
(v3_metrics.csv / v3_horizon5_metrics.csv). "Strictest" is the within-stage AUC for consolidated sleep with no event
in the previous 120 s, including positives with no earlier event that night (v3_context_auc.csv /
v3_horizon5_context_auc.csv). All 95% CIs come from 1,000 bootstrap replicates that resample people (both visits of
a person together). Change = horizon 5 minus horizon 0; its CI comes from one bootstrap shared by both horizons
(v3_horizon5_paired_change.csv).

### SHHS1

834 test recordings from 834 people; negatives unchanged (all windows n_neg 31356; strictest n_neg 23528).

| Model | All windows, horizon 0 | All windows, horizon 5 | Change [paired 95% CI] | n_pos 0 → 5 | Strictest, horizon 0 | Strictest, horizon 5 | Change [paired 95% CI] | n_pos 0 → 5 |
|---|---|---|---|---|---|---|---|---|
| efficientnet | 0.610 [0.604-0.617] | 0.601 [0.595-0.607] | -0.009 [-0.013 to -0.005] | 31356 → 26696 | 0.565 [0.554-0.577] | 0.551 [0.540-0.563] | -0.014 [-0.024 to -0.005] | 5031 → 4969 |
| mobilenet | 0.614 [0.607-0.620] | 0.605 [0.598-0.611] | -0.009 [-0.013 to -0.006] | 31356 → 26696 | 0.568 [0.557-0.579] | 0.554 [0.543-0.565] | -0.014 [-0.023 to -0.006] | 5031 → 4969 |
| resnet50 | 0.614 [0.607-0.620] | 0.602 [0.596-0.608] | -0.011 [-0.015 to -0.008] | 31356 → 26696 | 0.570 [0.559-0.580] | 0.558 [0.547-0.569] | -0.012 [-0.020 to -0.003] | 5031 → 4969 |
| vgg16 | 0.596 [0.590-0.602] | 0.590 [0.584-0.596] | -0.006 [-0.009 to -0.002] | 31356 → 26696 | 0.548 [0.536-0.560] | 0.537 [0.525-0.549] | -0.011 [-0.020 to -0.002] | 5031 → 4969 |
| dcnn_scalogram | 0.593 [0.587-0.599] | 0.588 [0.581-0.594] | -0.005 [-0.009 to -0.002] | 31356 → 26696 | 0.555 [0.544-0.568] | 0.543 [0.531-0.555] | -0.012 [-0.021 to -0.003] | 5031 → 4969 |
| rf_mu | 0.581 [0.575-0.588] | 0.583 [0.576-0.589] | +0.001 [-0.002 to +0.005] | 31356 → 26696 | 0.542 [0.531-0.553] | 0.536 [0.524-0.547] | -0.006 [-0.015 to +0.003] | 5031 → 4969 |

### SHHS2

392 test recordings from 392 people; negatives unchanged (all windows n_neg 14630; strictest n_neg 10672).

| Model | All windows, horizon 0 | All windows, horizon 5 | Change [paired 95% CI] | n_pos 0 → 5 | Strictest, horizon 0 | Strictest, horizon 5 | Change [paired 95% CI] | n_pos 0 → 5 |
|---|---|---|---|---|---|---|---|---|
| efficientnet | 0.605 [0.596-0.614] | 0.577 [0.567-0.587] | -0.028 [-0.035 to -0.022] | 14630 → 12484 | 0.558 [0.541-0.575] | 0.530 [0.514-0.546] | -0.028 [-0.047 to -0.011] | 2346 → 2277 |
| mobilenet | 0.611 [0.602-0.621] | 0.593 [0.584-0.602] | -0.019 [-0.025 to -0.012] | 14630 → 12484 | 0.560 [0.544-0.578] | 0.540 [0.524-0.557] | -0.020 [-0.037 to -0.005] | 2346 → 2277 |
| resnet50 | 0.608 [0.598-0.617] | 0.585 [0.576-0.594] | -0.023 [-0.029 to -0.016] | 14630 → 12484 | 0.566 [0.550-0.582] | 0.533 [0.517-0.550] | -0.033 [-0.050 to -0.016] | 2346 → 2277 |
| vgg16 | 0.601 [0.592-0.611] | 0.576 [0.566-0.585] | -0.026 [-0.033 to -0.019] | 14630 → 12484 | 0.553 [0.538-0.570] | 0.527 [0.512-0.543] | -0.027 [-0.042 to -0.010] | 2346 → 2277 |
| dcnn_scalogram | 0.606 [0.597-0.615] | 0.574 [0.565-0.583] | -0.033 [-0.040 to -0.026] | 14630 → 12484 | 0.563 [0.548-0.580] | 0.533 [0.517-0.550] | -0.030 [-0.049 to -0.013] | 2346 → 2277 |
| rf_mu | 0.570 [0.562-0.579] | 0.581 [0.572-0.591] | +0.011 [+0.005 to +0.016] | 14630 → 12484 | 0.544 [0.527-0.560] | 0.539 [0.523-0.555] | -0.005 [-0.019 to +0.009] | 2346 → 2277 |

### Combined (SHHS1 + SHHS2)

1209 test recordings from 843 people; negatives unchanged (all windows n_neg 45457; strictest n_neg 33881).

| Model | All windows, horizon 0 | All windows, horizon 5 | Change [paired 95% CI] | n_pos 0 → 5 | Strictest, horizon 0 | Strictest, horizon 5 | Change [paired 95% CI] | n_pos 0 → 5 |
|---|---|---|---|---|---|---|---|---|
| efficientnet | 0.616 [0.611-0.622] | 0.597 [0.591-0.603] | -0.019 [-0.023 to -0.016] | 45457 → 38588 | 0.575 [0.564-0.584] | 0.552 [0.542-0.562] | -0.022 [-0.031 to -0.013] | 7131 → 7076 |
| mobilenet | 0.610 [0.605-0.616] | 0.599 [0.593-0.604] | -0.012 [-0.015 to -0.008] | 45457 → 38588 | 0.580 [0.570-0.589] | 0.556 [0.547-0.566] | -0.024 [-0.032 to -0.015] | 7131 → 7076 |
| resnet50 | 0.618 [0.612-0.624] | 0.599 [0.593-0.604] | -0.020 [-0.023 to -0.016] | 45457 → 38588 | 0.575 [0.566-0.585] | 0.557 [0.548-0.567] | -0.018 [-0.026 to -0.009] | 7131 → 7076 |
| vgg16 | 0.602 [0.597-0.608] | 0.586 [0.580-0.591] | -0.017 [-0.020 to -0.013] | 45457 → 38588 | 0.563 [0.553-0.573] | 0.542 [0.532-0.552] | -0.021 [-0.030 to -0.013] | 7131 → 7076 |
| dcnn_scalogram | 0.599 [0.593-0.604] | 0.584 [0.579-0.590] | -0.014 [-0.017 to -0.011] | 45457 → 38588 | 0.562 [0.553-0.571] | 0.547 [0.537-0.556] | -0.016 [-0.023 to -0.008] | 7131 → 7076 |
| rf_mu | 0.580 [0.575-0.586] | 0.581 [0.576-0.587] | +0.001 [-0.002 to +0.003] | 45457 → 38588 | 0.548 [0.538-0.558] | 0.540 [0.530-0.551] | -0.008 [-0.015 to +0.000] | 7131 → 7076 |

## Same events at both horizons

The table above compares each horizon's own test set, which at horizon 5 has 14.7-15.1% fewer positives. Below,
both horizons use only the positives present at both, so the change is the window shift alone (the strictest set is
fixed by its horizon-0 definition). Change [paired 95% CI]; Holm p is adjusted over all 108 paired tests in the file
(with 1,000 replicates the smallest attainable unadjusted p is about 0.002).

| Dataset | Model | All windows | Strictest (Holm p) | Hypopneas only | Obstructive/mixed apneas only |
|---|---|---|---|---|---|
| SHHS1 | efficientnet | -0.002 [-0.006 to +0.002] | -0.012 [-0.023 to -0.003] (0.192) | -0.002 [-0.006 to +0.002] | -0.009 [-0.024 to +0.007] (n_pos 1062) |
| SHHS1 | mobilenet | -0.002 [-0.006 to +0.002] | -0.012 [-0.021 to -0.003] (0.192) | -0.002 [-0.005 to +0.002] | -0.001 [-0.017 to +0.016] (n_pos 1062) |
| SHHS1 | resnet50 | -0.004 [-0.008 to -0.000] | -0.011 [-0.019 to -0.001] (0.840) | -0.004 [-0.008 to +0.000] | -0.006 [-0.023 to +0.011] (n_pos 1062) |
| SHHS1 | vgg16 | +0.000 [-0.003 to +0.004] | -0.007 [-0.016 to +0.001] (1.000) | +0.000 [-0.003 to +0.004] | -0.003 [-0.018 to +0.012] (n_pos 1062) |
| SHHS1 | dcnn_scalogram | +0.002 [-0.002 to +0.005] | -0.011 [-0.019 to -0.002] (0.592) | +0.002 [-0.002 to +0.006] | -0.003 [-0.019 to +0.012] (n_pos 1062) |
| SHHS1 | rf_mu | +0.007 [+0.004 to +0.011] | -0.006 [-0.015 to +0.003] (1.000) | +0.007 [+0.004 to +0.010] | +0.011 [-0.006 to +0.027] (n_pos 1062) |
| SHHS2 | efficientnet | -0.020 [-0.028 to -0.014] | -0.026 [-0.044 to -0.008] (0.192) | -0.021 [-0.028 to -0.014] | -0.013 [-0.038 to +0.011] (n_pos 523) |
| SHHS2 | mobilenet | -0.012 [-0.018 to -0.005] | -0.018 [-0.034 to -0.003] (0.720) | -0.012 [-0.018 to -0.005] | -0.013 [-0.042 to +0.015] (n_pos 523) |
| SHHS2 | resnet50 | -0.015 [-0.022 to -0.008] | -0.030 [-0.046 to -0.013] (< 0.001) | -0.016 [-0.022 to -0.008] | +0.001 [-0.028 to +0.029] (n_pos 523) |
| SHHS2 | vgg16 | -0.018 [-0.024 to -0.011] | -0.023 [-0.040 to -0.008] (0.192) | -0.018 [-0.025 to -0.012] | -0.001 [-0.032 to +0.030] (n_pos 523) |
| SHHS2 | dcnn_scalogram | -0.026 [-0.032 to -0.019] | -0.026 [-0.044 to -0.010] (0.192) | -0.026 [-0.033 to -0.020] | -0.019 [-0.052 to +0.010] (n_pos 523) |
| SHHS2 | rf_mu | +0.015 [+0.010 to +0.021] | -0.001 [-0.014 to +0.012] (1.000) | +0.015 [+0.010 to +0.021] | +0.019 [-0.000 to +0.041] (n_pos 523) |
| combined | efficientnet | -0.012 [-0.015 to -0.009] | -0.021 [-0.030 to -0.012] (< 0.001) | -0.012 [-0.015 to -0.008] | -0.020 [-0.033 to -0.007] (n_pos 1854) |
| combined | mobilenet | -0.006 [-0.009 to -0.002] | -0.023 [-0.031 to -0.015] (< 0.001) | -0.005 [-0.008 to -0.002] | -0.015 [-0.030 to -0.000] (n_pos 1854) |
| combined | resnet50 | -0.012 [-0.015 to -0.009] | -0.017 [-0.025 to -0.009] (< 0.001) | -0.012 [-0.015 to -0.008] | -0.014 [-0.027 to -0.001] (n_pos 1854) |
| combined | vgg16 | -0.010 [-0.013 to -0.007] | -0.019 [-0.027 to -0.010] (< 0.001) | -0.010 [-0.013 to -0.007] | -0.019 [-0.032 to -0.008] (n_pos 1854) |
| combined | dcnn_scalogram | -0.008 [-0.011 to -0.005] | -0.015 [-0.022 to -0.008] (< 0.001) | -0.007 [-0.010 to -0.004] | -0.019 [-0.031 to -0.009] (n_pos 1854) |
| combined | rf_mu | +0.007 [+0.004 to +0.009] | -0.009 [-0.017 to -0.001] (0.840) | +0.007 [+0.004 to +0.009] | +0.004 [-0.008 to +0.016] (n_pos 1854) |

## What it means

Ending the window 5 s before onset lowered the AUC of every CNN in every dataset as tested (all windows
SHHS1 -0.011 to -0.005; SHHS2 -0.033 to -0.019; combined -0.020 to -0.012; strictest SHHS1 -0.014 to -0.011; SHHS2 -0.033 to -0.020; combined -0.024 to -0.016), while the MU-feature random forest did not drop on all windows
(+0.001 to +0.011).
On the same events, the strictest-test drop remains (SHHS1 -0.012 to -0.007; SHHS2 -0.030 to -0.018; combined -0.023 to -0.015; paired CI excludes zero for
SHHS1 4/5, SHHS2 5/5, combined 5/5 CNNs, and every combined-cohort drop survives Holm correction, p < 0.001),
but on SHHS1 the all-windows drop mostly disappears (-0.004 to +0.002), so there it
came from which events were counted rather than from the shift.
A sweep over 1, 2, 3, 5 and 10 s on one common set of events (v3_horizon_sweep.csv, fig_horizon_sweep) shows the
strictest-test AUC falling by -0.022 to -0.005 at 1 s and -0.038 to -0.016 at 10 s, so about half of the 10-s loss
(median 52%, range 26.1-74.6%) is already there one second before onset; on SHHS2 the 5-s
shift removes 33.9-50.1% of the strictest-test margin over chance.
So part of the at-onset score comes from the last second or so before the scored onset, which most likely holds the
start of the event (hypopneas, 95.2-96.0% of the matched positives, begin with a
gradual fall in airflow that is hard to time), although a precursor that strengthens just before onset would look the
same.
The at-onset result is a modest overestimate rather than an artefact: on the strictest test the CNNs still score
0.527 to 0.558 at 5 s and 0.525 to 0.550 at 10 s, so chin EMG remains only
slightly above chance before isolated events in quiet sleep.
