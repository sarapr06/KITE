# Note for the PI (corrected Oct 23)

Subject: Chin EMG before apnea — what we found, and what is not worth pursuing

We asked whether the chin muscle signal in the Sleep Heart Health Study can warn that an apnea or hypopnea is about to start. The short answer is no, not in quiet sleep. The signal mostly tells us whether the person is awake and whether they just had a brief awakening. Adding breathing, oxygen, heart, and brain signals improves the average score. In the hard case, breathing adds little once the window ends before the event, and the full set reaches about 0.68 and 0.62 on visits 1 and 2, mostly from the brain signal and oxygen.

How to read the scores below: 0.50 is chance and 1.00 would be perfect. The range in brackets is a 95% confidence interval, calculated by resampling people rather than single windows.

## What we did

We used SHHS visit 1 (about 5,800 nights) and visit 2 (2,651 nights). The sensor is one chin muscle channel. The first models looked at the 5 to 60 seconds before an event and compared that with other sleep. Several image-recognition networks and a random forest were trained. People were kept entirely in training or in testing, so the same person never appeared on both sides (but see problem 1: the cutoff was tuned on test data).

Those first scores looked moderate: about 0.65 on visit 1 and 0.74 on visit 2 at 10 seconds. They were not a fair test of "pre-apnea."

## Why the first scores were too high

Six problems, all now corrected:

1. The decision cutoff was chosen using the test answers, which forced every report to 90% sensitivity and made accuracy look better than it was.
2. The test sets were mostly "event coming" windows, so always saying "yes" already looked accurate.
3. The "normal" windows were not the same for every model, because of a programming quirk in the random sampler.
4. Some true pre-event windows were dropped by accident.
5. "Normal" windows were often wake (39% on visit 1, 58% on visit 2). Pre-event windows were enriched for REM. Sleep stage alone scored 0.72 and 0.85, higher than the chin-muscle models.
6. Many "pre-event" windows started only a few seconds after the previous event, so the model could be seeing the recovery, not a warning.

## The fair test

We rebuilt the comparison. Windows come only from sleep. Each pre-event window is paired with a normal window of the same sleep stage from the same person. The window must be at least 15 seconds clear of the previous event. Obstructive, mixed and hypopnea events are targets; central apneas are not. At most 40 pairs are kept per person.

On that test, every chin-muscle network scores about 0.59 to 0.62. A random forest on hand-built muscle features scores about 0.57 to 0.58. If we also require quiet sleep and no event in the previous 2 minutes, the score is about 0.55 to 0.58 (random forest 0.54 to 0.55).

About 23% of the positive windows still follow a brief awakening. Those are easy: about 0.75 to 0.80. In truly quiet sleep, the chin muscle in the 10 seconds before an event is within a tenth of a decibel of ordinary sleep. People also do not share one pattern (the between-person inconsistency is about 84%), and a person's pre-event change does not repeat from visit 1 to visit 2 (reliability 0.10).

## Checking the onset timing

Scorers mark event onsets by hand, so a window that ends exactly at the onset may already contain the first seconds of the event. We moved every test window to end 1, 2, 3, 5 or 10 seconds earlier, kept the same people and the same normal windows, and re-scored the same models without retraining. Every network dropped a little, and about half of the drop is already there when the window ends just one second early. In quiet sleep with no recent event the networks now score about 0.54 to 0.56 on visit 1 and 0.53 to 0.54 on visit 2 at 5 seconds, and 0.53 to 0.55 at 10 seconds. The random forest barely changed. So part of the at-onset score was most likely the start of the event itself, and the real pre-event signal in quiet sleep is even closer to chance than the numbers above. Details: `pipeline_outputs/pi_feedback_oct2026/horizon5_summary.md`.

## Three follow-ups

Chin muscle as a sleep stager. On 30-second epochs it can pick wake (F1 about 0.69 to 0.76). Agreement across all five stages is weak (kappa about 0.24 to 0.27, from a simple logistic regression, so a lower bound). Light sleep and deep sleep are not separable. This is the same stage information that inflated the first scores. It does not help once stage is already matched.

Motor units. Rehman et al. (2025, 2027) decomposed the standard single chin EMG lead into putative motor units with a toolbox built for high-density grids (Shirazi 2022), then classified events or severity; the 2027 paper also ran it on 1,000 SHHS1 subjects. Their high accuracies are counted per motor unit, many per subject, and the task was during-event or severity classification, not pre-event. Our pilot on 50 SHHS2 people was a Python reimplementation, not their MATLAB code: one 16-row extended channel gave 8 candidate sources (they allow 300), and our silhouette check was simpler than the toolbox's. Fewer than 2% of windows produced an accepted source, and the classifier was at chance (0.50). This says the method does not transfer easily to our data; it is not yet a failed replication. A short run of the authors' own code on about 10 patients would settle it. The support-vector machine on proxy features was run only on visit 2: it matched the random forest and cost about an hour for one setting.

Other uses of the chin channel. REM atonia and large bursts are measurable. Heart rate, snoring and tooth-grinding were not tested; they are unlikely to add pre-apnea information. A burst detector is worth keeping as a check for "this window is just an awakening."

## Adding other signals

Small models, one per signal, on the same fair 10-second windows, trained and tested separately on each visit (three
training runs each). Quiet sleep with no recent event, scored the same way as the networks above:

| Signals | Visit 1, window ends at the event | Visit 1, 5 s before | Visit 2, at the event | Visit 2, 5 s before |
|---|---|---|---|---|
| Chin muscle only | 0.54 | 0.54 | 0.54 | 0.54 |
| Breathing (airflow, chest, abdomen) | 0.68 | 0.59 | 0.59 | 0.55 |
| Chin + breathing | 0.68 | 0.60 | 0.60 | 0.56 |
| Oxygen | 0.63 | 0.63 | 0.59 | 0.58 |
| Brain (EEG) | 0.64 | 0.63 | 0.60 | 0.61 |
| Heart (ECG) | 0.52 | 0.52 | 0.49 | 0.49 |
| All of these | 0.74 | 0.68 | 0.66 | 0.62 |

Breathing looks helpful when the window ends at the event (0.68 and 0.59 on visits 1 and 2), but most of that is
the start of the event itself: a hypopnea is defined by the drop in airflow. Ending the window 5 seconds earlier brings
breathing down to 0.59 and 0.55. The brain signal (EEG, 0.63 and 0.61) and oxygen (0.63 and 0.58) keep their
score 5 seconds before the event, and taking either out of the full set lowers it on both visits; the heart signal (ECG)
is at chance. A published setup that uses 90 seconds of breathing to predict the next 30 seconds scored
0.72 here (visit 2). That paper's "above 81% accuracy" was a different dataset and a different statistic.

## Further checks

Training for the warning. The networks above were trained on windows that end at the event and only tested on
earlier ones. We re-trained the chin network (EfficientNet) on windows that end 5 seconds before the event. In quiet
sleep, 5 seconds before, it stayed at 0.55 on visit 1 and went from 0.53 to 0.55 on visit 2; simply re-training the original network
moves it by about
0.01. Repeating this on both visits for every network (and three times for EfficientNet, and at 1 and
10 seconds): on visit 2 every image network gains a little at 5 seconds (+0.01 to +0.02), on visit 1 none does
(-0.01 to 0.00), and every network ends at 0.53 to 0.55;
none of the changes survives correction for multiple tests.
The chin result does not depend on how the network was trained.

Controlling for brief awakenings. We changed how normal windows are picked: each event window is now paired with a
normal window from the same sleep stage and the same recent history (for example, both just after a brief awakening).
On these matched windows the original chin network falls from 0.61 to
0.57 on visit 1 and from 0.60 to 0.58
on visit 2, and a network re-trained on them does no better in quiet sleep (0.54 and
0.54, against 0.56 and 0.56).

Where the brain and oxygen signal comes from. It is not hidden brief awakenings: a measure of short bursts of fast EEG too small to be scored as arousals barely separates the windows (0.51 and 0.52), and holding it fixed leaves the brain model (99-100% of its margin above chance) and the chin network (98-99%) almost untouched. Part of the brain signal is slightly lighter sleep within the same stage (more fast EEG activity); holding that fixed leaves 80-81% of it. Part of the oxygen signal is oxygen varying a little more in the minute before, as with small unscored desaturations; holding that fixed leaves 67-85%. Most of both is not explained by these simple measures.

## Recommendation

Keep chin muscle as the main model, and always show it next to the stage-matched result. Do not describe it as a pre-apnea detector. The honest statement is that chin muscle carries sleep stage and awakening, and almost no additional warning before an isolated event. If the goal is a real warning, the next experiment is EEG and oxygen (with breathing), tested with windows that end before the event and reported beside this hard test, not instead of it. This holds on both visits. ECG can be left out.

The slides are in `pipeline_outputs/pi_feedback_oct2026/pi_update_corrected.pptx`. The detailed tables are in `pipeline_outputs/experiment_log/` and `pipeline_outputs/pi_feedback_oct2026/`.
