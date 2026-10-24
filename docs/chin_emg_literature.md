# What else a single chin-EMG channel can give us

Written for the KITE pre-apnea project. SHHS records one bipolar submental derivation. SHHS1 is sampled at 125 Hz and is resampled to 200 Hz in some external papers; our pipeline resamples to 128 Hz, so the usable band stops near 60 Hz. About 9% of SHHS studies had fewer than 2 hours of artifact-free submental EMG (Redline et al., 1998, [https://doi.org/10.1093/sleep/21.7.759](https://doi.org/10.1093/sleep/21.7.759)). Anything below assumes that channel only. A second electrode, a microphone, or airflow is named when the measurement needs it.

Our own results that this note has to stay consistent with:

- Chin EMG separates wake from sleep (5-class kappa about 0.24–0.27; wake F1 about 0.69–0.76) and does not separate N1 from N2. See `task3_summary.md`.
- After stage matching, pre-apnea ROC-AUC is about 0.55–0.62. The windows that still score well follow an arousal. See E14–E15.
- Motor-unit decomposition on this channel does not clear a silhouette of 0.6 (E17).

## Summary

| Measurement | SHHS chin only? | Use for pre-apnea |
|---|---|---|
| REM atonia index; tonic vs phasic REM | Yes, amplitude on 1 s bins | Explains the REM/wake part of the stage confound. Not a pre-event feature once stage is matched. |
| Arousal-related EMG bursts | Partly. REM arousals require the chin burst; NREM arousals are scored from EEG | This is the easy positive class we already measured. Worth a burst detector as a covariate, not as the pre-apnea label. |
| Inspiratory / respiratory-phasic submental activity | The burst can be seen. Timing against the breath needs airflow or effort | Possible upper bound on a true pre-event signal, but only if aligned to a respiratory channel. |
| Heart rate from ECG contamination | Unreliable on the chin. The literature is about trunk EMG | Do not replace the ECG lead. |
| Snoring vibration | Sometimes, as an artifact | A contaminant to flag, not a respiratory measure. |
| Bruxism / RMMA | Masseter is the standard muscle. Chin may pick up some bursts | A contaminant. Cannot meet research criteria without masseter and audio. |
| Spectral sEMG features | Yes, inside 10–50 Hz | Already in the negative-control logistic regression. Weaker than stage. |
| Motor-unit features | No. One bipolar lead is not a high-density grid | Pilot E17. Do not scale. |

## REM atonia and phasic REM activity

Ferri et al. (2008) built a sleep atonia index from the average amplitude of rectified submentalis EMG. In controls the index is near 1 in REM and lower in NREM; it falls further in REM sleep behavior disorder ([https://doi.org/10.1111/j.1365-2869.2008.00631.x](https://doi.org/10.1111/j.1365-2869.2008.00631.x)). Ferri et al. (2010) revised the computation ([https://doi.org/10.1016/j.sleep.2010.06.003](https://doi.org/10.1016/j.sleep.2010.06.003)). The index is a ratio of 1-second mini-epochs whose rectified amplitude falls below a fixed threshold, so 125 Hz is enough. McCarter et al. (2014) give diagnostic cutoffs for phasic burst duration, tonic activity, and the REM atonia index, including patients who also have OSA ([https://doi.org/10.5665/sleep.4074](https://doi.org/10.5665/sleep.4074)).

This is the physiology behind our stage model: wake is high tone, REM is atonia, and the two overlap with quiet NREM often enough that N1 and N2 stay hard. It does not predict an apnea. Once a window is forced to be stage-matched REM, the atonia is the background, not a pre-event change. Our consolidated-sleep shift was about −0.09 dB.

## Arousal bursts

The AASM rule scores an arousal from an EEG frequency shift of at least 3 seconds. In REM it also requires a concurrent rise in submental EMG of at least 1 second. That rule is quoted in Berry and Wagner (2015), Journal of Clinical Sleep Medicine ([https://doi.org/10.5664/jcsm.4618](https://doi.org/10.5664/jcsm.4618)). Najjar (2021) found chin tone was required for every REM arousal and for only about 4.5% of NREM epochs ([https://doi.org/10.7759/cureus.17216](https://doi.org/10.7759/cureus.17216)). Automatic detectors that report state-of-the-art numbers use EEG and EMG together, including on SHHS (Ehrlich et al., 2024, [https://doi.org/10.1038/s41598-024-67022-9](https://doi.org/10.1038/s41598-024-67022-9)).

Chin-only burst detection can mark the REM arousals and the large NREM movement bursts. It will miss EEG-only NREM arousals. That matters because about 23% of our v3 positive windows follow a scored arousal and those windows reach ROC-AUC about 0.76–0.80, while isolated consolidated sleep is about 0.55. A burst detector is useful as a covariate and as a negative control ("is this window just an arousal?"), not as a substitute for the pre-apnea label.

## Respiratory-phasic submental activity

Submental muscles, including genioglossus, activate with inspiration when the airway is loaded. Hollowell and Suratt (1991) recorded submental EMG with jaw position, airflow, and esophageal pressure: in OSA the jaw opened and submental and masseter activity rose at the end of inspiration, especially at apnea termination ([https://doi.org/10.1152/jappl.1991.71.6.2267](https://doi.org/10.1152/jappl.1991.71.6.2267)). Remmers et al. (1978) is the classic account of genioglossus and airway occlusion ([https://doi.org/10.1152/jappl.1978.44.6.931](https://doi.org/10.1152/jappl.1978.44.6.931)). A 2010 analysis of surface submentalis EMG during hypopneas, recorded at 160 Hz and band-passed at 10–100 Hz, described a predominantly phasic pattern in OSA that was not seen in controls ([https://doi.org/10.1109/issnip.2010.5706780](https://doi.org/10.1109/issnip.2010.5706780)).

The envelope of that phasic activity can sit inside a 125 Hz chin channel. Saying that a burst is inspiratory, rather than an arousal or a bruxism burst, needs the breath. Airflow or thoracic effort is the alignment signal. This is the one item on the list that could still be a pre-event respiratory sign, and it is a reason to keep a respiratory channel in the Task 5 ablation rather than to expect more from chin EMG alone.

## ECG contamination and heart rate

ECG artifact is a known problem for trunk surface EMG, where the cardiac field is large and overlaps the EMG spectrum. Zhou et al. (2007) compare high-pass filtering and spike clipping for prosthesis control ([https://doi.org/10.1088/0967-3334/28/4/006](https://doi.org/10.1088/0967-3334/28/4/006)). Petersen and Rostalski (2020) review gating, high-pass filtering, template subtraction, wavelets, and blind source separation on trunk EMG ([https://doi.org/10.3390/s20174890](https://doi.org/10.3390/s20174890)).

The chin is not the trunk. Cardiac contamination is smaller, and our existing 10 Hz high-pass already cuts most of the QRS energy. Pulling a heart-rate series out of the leftover spikes would be an occasional artifact detector, not a substitute for the SHHS ECG lead. Heart rate and HRV for this project should come from the ECG channel when a multimodal model is built.

## Snoring

Najjar (2021) shows snoring picked up on the submental electrodes as a vibration artifact, and notes that it is hard to tell apart from real dilator-muscle activity without the snore channel ([https://doi.org/10.7759/cureus.17216](https://doi.org/10.7759/cureus.17216)). Snoring energy is low-frequency and mechanical. At 125 Hz some of it can alias or leak into the chin trace, especially if an electrode is loose. It is not a measure of airflow. Treat it as a quality flag. A snore microphone, which SHHS also recorded, is the right sensor if snoring itself becomes a feature.

## Bruxism and RMMA

Lavigne, Rompré, and Montplaisir (1996) validated research cutoffs on masseter and temporalis EMG plus grinding sounds: more than 4 episodes per hour, more than 6 bursts per episode or 25 bursts per hour, and at least 2 episodes with sound ([https://doi.org/10.1177/00220345960750010601](https://doi.org/10.1177/00220345960750010601)). Lavigne et al. (2001) defined RMMA as three or more masseter bursts and found it in about 60% of normal sleepers ([https://doi.org/10.1177/00220345010800020801](https://doi.org/10.1177/00220345010800020801)). Lobbezoo et al. (2018) keep EMG as an instrumental measure and warn against a single cutoff in otherwise healthy people ([https://doi.org/10.1111/joor.12663](https://doi.org/10.1111/joor.12663)).

Bursts last a few tenths of a second to a few seconds, so 125 Hz can represent them. The muscle in the criteria is the masseter, not the chin, and the criteria want audio. Chin EMG will contain some of this activity and it will look like the arousal bursts above. We cannot call a chin burst bruxism. We can treat large rhythmic bursts as a contaminant of the pre-apnea features.

## Spectral features and motor units

Phinyomark, Phukpattaranont, and Limsakul (2012) compared 37 time- and frequency-domain surface-EMG features and found most time-domain features redundant ([https://doi.org/10.1016/j.eswa.2012.01.102](https://doi.org/10.1016/j.eswa.2012.01.102)). Mean and median frequency and spectral entropy are in that set and in our 33-feature negative control. On the v2 windows, sEMG features reached ROC-AUC 0.603 [0.593–0.614] on SHHS1, below stage alone (0.717). The band those features can see on SHHS stops near 50–60 Hz, so the high-frequency part of a 10–500 Hz EMG spectrum is absent. They are worth keeping as a cheap baseline. They are not a new pre-apnea signal.

Motor-unit features are the Rehman pipeline (Eng Appl Artif Intell 2025, [https://doi.org/10.1016/j.engappai.2024.109534](https://doi.org/10.1016/j.engappai.2024.109534); Rehman, Saleh, Khandoker, and Al-Qutayri, Expert Syst Appl 333:133654, 2027). Both papers decompose chin EMG with FastICA after a temporal extension (R = 16) and a silhouette cutoff of 0.6. That extension assumes a spatial mixture. On our one channel the pilot accepted a source in 1.8% of 10 s windows and 0.8% of 30 s windows, and the classifier was chance. Do not repeat it on the full cohort.

## What is worth doing next

1. Keep chin EMG as the main pre-apnea model, and keep reporting it next to the stage-matched result.
2. Add an arousal-burst covariate from the chin envelope. That is the confound we have already measured.
3. If a second modality is added, prefer airflow or respiratory effort, aligned to the same windows, over any further transform of the chin channel. Wang, Koprinska, and Jeffries (2023) predict an event 30 s ahead from 90 s of nasal flow, thorax, and abdomen ([https://doi.org/10.1109/JBHI.2023.3305980](https://doi.org/10.1109/JBHI.2023.3305980)).
4. Do not mine heart rate, snoring, bruxism, or motor units from the chin lead. Each of those has a proper sensor, and SHHS recorded it.
