# Paper analyses (October 2026)

Re-evaluation of the v2 chin-EMG pre-apnea results, their presentation in the
formats of the four reference papers, per-patient analysis, and the fixes to
the sampling design. Run every module from the project root
(`/Volumes/MAK Drive/kite`) with the project venv; outputs go to
`pipeline_outputs/paper_analysis/`.

## What was wrong with the v2 results, and the fix

| # | Problem (v2) | Evidence | Fix |
|---|---|---|---|
| 1 | Operating threshold chosen on the **test** labels | `pipeline/evaluate.py::_finalize_report`; every report has sensitivity = 0.9000 | Threshold from validation (`--threshold-source val`, now default); `analysis/eval_models.py` re-scores all checkpoints |
| 2 | Accuracy below the always-positive baseline | test prevalence 57-89 % (all positives kept, negatives capped at 20/patient) | Report balanced accuracy, MCC, kappa, LR+/LR-, ROC-AUC with chance baseline |
| 3 | Negatives irreproducible, different for each representation family | seed = `hash(patient_id)` (salted per process), each family preprocessed in its own process | crc32 seeds (`pipeline/windows_v3.stable_seed`, also in `preprocess.py`) |
| 4 | ~23-43 % of valid positives silently dropped | rounded onset makes a window "overlap" its own event (`extract_positive_indices`) | v3 sampler compares against *other* events only; measured per patient (`self_drop10`) |
| 5 | Sleep-stage confound | negatives 39 % (SHHS1) / 56 % (SHHS2) wake and N3-heavy; positives REM-heavy | stage-controlled re-evaluation (`analysis/infer_eval_stage.py`); v3: sleep-only, stage-matched 1:1 |
| 6 | Post-event contamination; central apneas as positives; severe patients dominate positives | median inter-event gap 26 s, 25 % < 16 s | stratified by clean time before window; v3: >= 15 s event-free, OA/MA/H only, <= 40 pairs/patient; within-patient AUC |

Minor: the effective band is 10-57.6 Hz (100 Hz edge capped at 0.45 fs);
SHHS1 EMG is 125 Hz resampled to 128 Hz; the v2 sweep trained 5 epochs.

## Modules

| Module | Purpose |
|---|---|
| `common.py` | XML parsing (stages, events, desaturations, arousals), pipeline-identical EMG loader, splits |
| `semg_features.py` | 33 sEMG features (Rehman et al. tables), uV, patient-relative thresholds |
| `patient_pass.py` | one EDF read per recording: sleep/AHI, QC, event-locked RMS/PSD/spectrogram, features, metadata of every cached positive, stage-labelled test negatives, v3 caches |
| `aggregate.py` | patient table, profiles, PSDs, ERSP sums, window features, positive metadata |
| `infer_cached.py` | re-scores every v2 checkpoint (test + 40 % validation sample), checkpointed |
| `infer_eval_stage.py` | scores the stage-labelled negatives with the v2 models |
| `stats.py` | patient-level bootstrap (weighted, O(n) per replicate), within-patient and stage-matched AUC, paired differences, Holm/BH |
| `eval_models.py` | corrected tables: metrics + CIs, stratified AUC, pairwise CNN tests, stage-controlled AUC |
| `fig_physiology.py` | Moradhasel Figs 2-4 / Tables 1-3; Rehman Tables 1, 2, 6, Figs 8-9 |
| `fig_results.py` | heatmaps, ROC/PR with operating points, confusion matrices, metric bars, training curves, stratified and stage-controlled AUC |
| `fig_patients.py` | per-patient cards, all-patient heatmap, small multiples, random-effects meta-analysis, phenotypes, associations, test-retest, model-vs-physiology |
| `exemplars.py` | multi-channel event figure, single-event time/frequency, whole-night detection |
| `literature.py` | appraisal of the four papers, format map, prior-studies table |
| `baselines.py` | negative controls: logistic regressions on sleep stage only, RMS only, sEMG features, features + stage |
| `pre_event_context.py` | isolated events split by what precedes them (arousal / wake / consolidated sleep; rule in `common.pre_event_context`) |
| `build_deck.py` | lab-meeting deck (Slides artifact files); every number is read from the tables above |
| `v3_scores.py` | v3 test scores, ROC-AUC with person-level bootstrap, context strata (E14, E15) |
| `v3_horizon.py` | onset-timing test: v3 checkpoints on positives that end h s before onset (build, score, eval, paired change, sweep; E20) |
| `fig_horizon.py` | horizon-sweep figure (`fig_horizon_sweep`, slide version `_strict`) |
| `modality_signals.py` | oxygen, ECG, EEG alone and dropped from the full set, 3 seeds, strictest test at onset and 5 s before (E21) |
| `modality_reeval.py` | E19 channel ablation re-scored with the E15 slice definitions, at onset and 5 s before (no retraining) |
| `modality_cohort.py` | E19/E21 configs on SHHS1 and SHHS2 from one code path (E22), and small models trained on windows ending 5 s before onset (E23) |
| `retrain_cnn.py` | chin-EMG models re-trained before onset (E23; all networks, 1/5/10 s and 3 seeds in E25) and on arousal-matched windows (`windows_v3` context option, E24), plus plain re-runs |
| `signal_source.py` | interpretable EEG/SpO2/scoring measurements on the strictest-test windows: what the EEG and oxygen signal is, and whether unscored arousals explain it (E26) |

## Run order

```bash
python -m analysis.patient_pass --workers 2          # hours; resumable
python -m analysis.infer_cached --device mps          # hours; resumable
python -m analysis.infer_eval_stage --device mps
python -m analysis.aggregate
python -m analysis.eval_models --stage                # incremental; --force re-evaluates everything
python -m analysis.eval_models --val-auc              # only for tables written before val_roc_auc existed
python -m analysis.fig_physiology
python -m analysis.pre_event_context
python -m analysis.baselines
python -m analysis.fig_results
python -m analysis.fig_patients --summary --cards all
python -m analysis.exemplars
python -m analysis.literature
python -u scripts/run_v3_sweep.py --device mps        # corrected-design retraining
python -m analysis.v3_scores
for h in 1 2 3 5 10; do                               # onset-timing test (see pi_feedback_oct2026/horizon_test_explained.md)
  python -m analysis.v3_horizon --horizon $h --phase build --workers 6
  python -m analysis.v3_horizon --horizon $h --phase score --device mps
  python -m analysis.v3_horizon --horizon $h --phase eval
  python -m analysis.v3_horizon --horizon $h --phase paired
done
python -m analysis.v3_horizon --phase sweep
python -m analysis.fig_horizon
python scripts/write_horizon5_summary.py; python scripts/write_horizon_explainer.py
for c in shhs2 shhs1; do                               # both visits, early training, arousal matching (E22-E24)
  python -m analysis.modality_cohort --phase build --cohort $c --workers 6
  python -m analysis.modality_cohort --phase train --cohort $c --device mps
  python -m analysis.retrain_cnn --phase build --cohort $c --workers 4
  for v in h5 ctx h0rerun; do python -m analysis.retrain_cnn --phase train --cohort $c --variant $v --device mps; done
  python -m analysis.retrain_cnn --phase score --cohort $c --device mps
done                                                  # (h0rerun was run on SHHS2 only)
python -m analysis.modality_cohort --phase eval; python -m analysis.retrain_cnn --phase eval
# E25 (SHHS2): build --kinds h1 h10, --kinds h5 --families scalogram features_mu; train each model --variant h5,
#   efficientnet --variant h0rerun_s1 h0rerun_s2 h5_s1 h5_s2 h1 h10; score --model <m>; eval
python -m analysis.signal_source --workers 6           # E26
python scripts/build_experiment_log.py; python scripts/update_pi_deck.py; python scripts/update_pi_note.py
```

## Statistical conventions

* Patients are the independent unit. Window-level results carry patient-level
  bootstrap 95 % CIs (B = 1000; in the combined SHHS1+SHHS2 set both visits of a
  person are resampled together, `v3_scores.clusters`); phase/feature comparisons use one value per
  patient (Friedman / repeated-measures ANOVA, Wilcoxon signed-rank, Holm or
  Benjamini-Hochberg correction, Cohen's dz).
* Between-patient consistency: DerSimonian-Laird random effects on the
  per-patient stage-matched pre-event effect; tau, I^2 and the 95 % prediction
  interval answer "is there a common pattern across patients?".
* AHI3% is derived from the NSRR XML (apneas + hypopneas with a >= 3 %
  desaturation starting between onset and 30 s after the event) and is an
  approximation of the official `ahi_a0h3`; demographics (age, sex, BMI, ESS)
  need the SHHS covariate files, which are not on the drive.
* "Best model" is always chosen by **validation** ROC-AUC (`common.best_by_validation`);
  the prior-studies table uses the pre-specified 10 s window. Test labels are
  used only to report the chosen model.
* Pre-event context of a time point (`common.pre_event_context`): *arousal* if a
  scored arousal overlaps the previous 20 s; else *wake* if an epoch in the
  previous 30 s is not N1-N3/REM; else *consolidated* if neither occurs in the
  previous 90 s; otherwise *other*.
* Associations are reported as associations; nothing here establishes a causal
  physiological mechanism.
