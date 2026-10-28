# E27 and E28: the Vetter et al. respiratory model on SHHS, and how often to slide the window

Numbers are from `pipeline_outputs/vetter2/vetter_metrics.csv` and `pipeline_outputs/stride2/stride_events_v3w10.csv`
(full rows in `pipeline_outputs/experiment_log/experiment_table.md`). Test recordings of the v3 patient splits, three
training seeds averaged, person bootstrap 95% intervals.

## E27: the Vetter et al. (2023) model

**What the paper did.** Vetter et al. predicted apnea in neonates from six bedside signals with a neural additive model:
one small CNN per signal, and the per-signal scores added up. They reported AUC 0.80.

**What we rebuilt.** We followed their published code, not just the paper text: same network, loss, optimiser, 10
epochs, per-patient class-balanced sampling, 5 Hz decimation, per-window z-scoring, heart-rate and SpO2 scaling, and
their windowing (30-s windows, controls at least 3 min from any event). SHHS has four of their six signals: airflow,
chest plus abdominal effort, heart rate and SpO2 (no PPG, no PCO2). We ran it on both visits and also on our own v3
windows, and trained one-signal versions to see which signal does the work.

**Airflow channel fix.** On SHHS1, most nights carry two airflow channels: one labelled "AIRFLOW" and a second one
labelled "NEW AIR", "AUX" or a variant. On those nights the "AIRFLOW" channel has no breathing rhythm (share of power
in the breathing band 0.12 against 0.86-0.96 for the other channel, correlation with chest effort 0.11 against
0.4-0.8; `analysis/airflow_check.py`, `pipeline_outputs/vetter/airflow_check.csv`). A first run took "AIRFLOW" and so
had dead airflow on about two thirds of SHHS1 nights. All numbers here are from the re-run with the second channel
preferred (`vetter2`, `stride2`); the first run is kept in `vetter` and `stride`. 179 SHHS1 nights have only
"AIRFLOW" and still use it. SHHS2 has only "AIRFLOW", which works, and its numbers are identical in both runs.

**What we found.**

| | SHHS1 | SHHS2 |
|---|---|---|
| Their design, 15 s before onset, plain AUC | 0.725 | 0.802 |
| same, within sleep stage | 0.718 | 0.732 |
| same, strictest test | 0.660 | 0.693 |
| Our v3 10-s windows at onset, strictest | 0.693 | 0.729 |
| Our v3 10-s windows 5 s before onset, strictest | 0.597 | 0.600 |
| Chin EMG, 5 s before onset, strictest (E22) | 0.535 | 0.536 |

1. **Their headline reproduces on SHHS2 (0.80), but part of it is wake.** In their design, 44% of controls are wake
   versus 15% of positives on SHHS2, and comparing within stage takes off about 0.07. On the strictest test it is
   0.66-0.69.
2. **Effort does most of the work.** Effort alone is almost as good as all four signals together (strictest 0.645 and
   0.688 versus 0.660 and 0.693). Airflow alone is weak on both visits (0.583 and 0.577); before the channel fix it
   was 0.533 on SHHS1, which is why the four-signal model barely moved (under 0.01).
3. **Far from the event it still separates a little.** In their design the strictest AUC falls with lag and then
   levels off at about 0.61-0.65 from 60 to 150 s before onset. This looks like "a stretch of the night where events
   happen" rather than a warning of the next event.
4. **On our windows it beats chin EMG, but much of the margin is the event starting.** At onset it reaches 0.69-0.73
   on the strictest test. Five seconds earlier it is 0.60, still above chin EMG (0.535) but 0.09-0.13 lower.
5. Their design and our v3 windows use different controls, so their-design and v3 numbers should not be compared
   directly. Theirs are at least 3 minutes from any event, which makes them easier.

## E28: how often to slide the 10-s window

**Question.** If the 10-s window is slid along the night, does sliding it every 0.1 s catch more events than every 1 s
or 10 s, and what does each cost?

**What we did.** We scored every test night (869 SHHS1, 397 SHHS2) every 0.1 s with the E27 v3 10-s model, then read
the scores at strides of 0.1 to 10 s. An alarm fires when the score crosses a threshold (30-s refractory). An event
counts as caught if an alarm fires in the 60 s before it. Thresholds were set on separate validation nights for 2, 5
and 10 false alarms per hour.

| stride | SHHS1 events caught at 10 FA/h | SHHS2 | compute per hour of recording (1 CPU thread) |
|---|---|---|---|
| 0.1 s | 0.484 | 0.400 | 6.0 s |
| 1 s | 0.484 | 0.398 | 0.60 s |
| 10 s | 0.452 | 0.385 | 0.06 s |

1. **Sliding faster than about every 1-2 s gains nothing.** Neighbouring windows share almost all their data, so the
   score and the alarms barely change. At 10 s, 1.5-3 points of sensitivity are lost.
2. **Cost scales with the number of windows**, ten times per ten-fold finer stride. A 1-s stride gives the 0.1-s
   result at a tenth of the cost. For this small model even 0.1 s is cheap: about 6 s of compute per hour of sleep, and
   2.7 ms per window, far within real time.
3. **Sensitivity itself is low:** 40-48% at 10 false alarms per hour, and 16-21% for isolated events.

**How much of that is luck.** Events are frequent in SHHS (about 170 per night), so an alarm fired blindly often lands
in the minute before one. To measure this, we shifted each night's score track in time against its own events (at
least 10 minutes, 20 random shifts). The alarms keep their number, spacing and bunching, but lose their timing. Same
thresholds, 1-s stride, 10 false alarms per hour:

| | SHHS1 model | SHHS1 chance | SHHS2 model | SHHS2 chance |
|---|---|---|---|---|
| all events caught | 0.484 | 0.345 | 0.398 | 0.239 |
| isolated events caught | 0.206 | 0.267 | 0.154 | 0.179 |

4. **On events overall the model beats chance by 0.14-0.16.** That gain is also flat from 0.1 s to 2 s and slightly
   smaller at 10 s, so the stride conclusion holds.
5. **On isolated events it is below chance.** Its alarms bunch up in stretches of the night full of events, so it fires
   less often than blind alarms before an event that follows a quiet stretch. It recognises when events cluster, not
   when the next one is coming. This fits E27, where it still separates 60-150 s before an event.

## Run time of the chin EfficientNet

The chin model (EfficientNet-B0 on a 64x64 spectrogram of the 10-s window) timed the same way on Trillium, on 2,000
windows per stride scaled to whole nights, with its input checked equal to the training path
(`pipeline_outputs/stride2/stride_timing_chin_shhs2.csv`):

| stride | chin EfficientNet, 1 thread | 4 threads | breathing model (3 models), 1 thread |
|---|---|---|---|
| 0.1 s | 38.5 s per hour | 12.7 s | 6.0 s |
| 1 s | 3.56 s | 1.24 s | 0.60 s |
| 10 s | 0.36 s | 0.12 s | 0.06 s |

One window takes 3.4 ms. The chin model costs about six times as much as the three breathing models together, but at
any stride it is far inside real time (at 0.1 s a window may take up to 100 ms). Run time does not limit the stride
for either model; a 1-s stride is enough for both.
