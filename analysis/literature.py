"""Literature tables: critical appraisal of the four reference papers, the map
from each paper's figures/tables to our reproductions, and the comparison-with-
prior-studies table (Moradhasel Table 5 / Rehman Table 9 format).

Every number below was transcribed from the papers themselves; anything a paper
does not report is written as "Not reported". Our own rows are filled from the
corrected evaluation (tables/results/main_metrics.csv) when it exists.

Usage::

    python -m analysis.literature
"""
from __future__ import annotations

import pandas as pd

from analysis.common import best_by_validation, ANALYSIS_OUT
from analysis.plotstyle import MODEL_LABEL

TAB = ANALYSIS_OUT / "tables" / "literature"

APPRAISAL = [
    {
        "Paper": "Moradhasel et al., Biomed Signal Process Control 79:104215 (2023)",
        "Task": "Classify 1-s chin-EMG spectrograms as apnea vs non-apnea (before/after-apnea segments labelled non-apnea)",
        "Dataset (N)": "100 patients, Danesh sleep clinic, Tehran; all OSA (AHI >= 15); 39 female; age 28-70",
        "Inclusion / exclusion": "Initial clinical OSA diagnosis with AHI >= 15; jaw/throat activity, bruxism and sleep speech 'controlled and removed'; no controls",
        "Signals": "Chin EMG only (200 Hz); nasal airflow used only for labelling",
        "Preprocessing": "Notch (line noise); Butterworth band-pass 10-100 Hz (upper edge = Nyquist at 200 Hz); z-score; 100 one-minute segments split into before/during/after; 1-s epochs",
        "Representation / features": "Welch PSD (Hamming, 50% overlap) for analysis; STFT spectrograms resized to 224x224x3 for CNNs",
        "Models": "EfficientNet, MobileNet, VGG-16 (pre-trained, Keras), MLP (2 hidden layers)",
        "Validation": "Random 80/20 split of 6,000 spectrograms (sample level); no subject-level split; no external set",
        "Reported metrics (best)": "EfficientNet: accuracy 99.1%, sensitivity 99.2%, specificity 98.5%, precision 99.5%, F1 99.3%, AUC 0.989",
        "PR-AUC": "Not reported",
        "Methodological flaws & limitations": (
            "Sample-level random split: 60 one-second epochs per patient (from one 1-min segment) appear in both train and test -> strong leakage; "
            "no subject-level or external validation; class ratio in the confusion matrix is ~916:284 (76% positive) although described as 'approximately equivalent'; "
            "accuracy-centric reporting; MLP AUC 0.502 with specificity 0.003 (degenerate); upper filter edge at Nyquist; ANOVA on segments ignores within-patient correlation; "
            "only OSA patients, so 'diagnosis' is not tested; segments hand-selected."),
    },
    {
        "Paper": "Rehman et al., Eng Appl Artif Intell 139:109534 (2025)",
        "Task": "Screen OSA vs non-OSA (normal breathing) events from features of motor units (MUs) decomposed from chin EMG",
        "Dataset (N)": "ACPN: 12 of 80 OSAHS patients (4 mild, 4 moderate, 4 severe) without depression; 616 MUs. External: ISRUC-Sleep subgroup 1 (100 subjects; 21 for ADA validation)",
        "Inclusion / exclusion": "ACPN subjects with OSAHS only (comorbid depression excluded); ISRUC subgroup 1 includes multiple comorbidities and medications",
        "Signals": "Chin EMG (200 Hz); airflow and SpO2 for the automatic apnea detection algorithm (ADA); hypnogram",
        "Preprocessing": "4th-order 50 Hz notch + 20-50 Hz band-pass (ACPN); ISRUC 10-70 Hz + notch; events labelled by ADA (airflow thresholds tuned per subject, 1-20 ml/s)",
        "Representation / features": "FastICA + PCA MU decomposition; 41 sEMG features per MU (Table 2); MRMR ranking; SHAP",
        "Models": "Random forest (30 trees), linear/quadratic/cubic/Gaussian SVMs (MATLAB Classification Learner)",
        "Validation": "MU-level 80:20 split (493/123 MUs) with 10-fold CV; MUs from the same subject and epoch in train and test",
        "Reported metrics (best)": "RF test: accuracy 97%, sensitivity 93.2%, specificity 100%, precision 100%, F1 96.48%, AUC 0.996; LR+ 60.56, LR- 0.0691, DOR 876.40; ISRUC accuracy 67.5-72.5% by subgroup",
        "PR-AUC": "Not reported",
        "Methodological flaws & limitations": (
            "N = 12 subjects; MU-level random split leaks subject and epoch information; labels from a per-subject-tuned ADA rather than expert scoring; "
            "'MU decomposition' of a single bipolar surface chin channel is not physiologically validated (ICA is under-determined); 20-50 Hz band discards much of the EMG spectrum; "
            "reported LR+ = 60.56 is inconsistent with specificity = 100% (LR+ would be infinite) and validation accuracy appears as both 95.94% and 95.54%; "
            "external ISRUC accuracy falls to ~70% with heavy class imbalance (72,000 vs 1,300 samples) reported only as accuracy; no CIs."),
    },
    {
        "Paper": "Wang, Koprinska, Jeffries, IEEE J Biomed Health Inform 27(11):5644-5654 (2023)",
        "Task": "Predict whether the next 30 s contains an OSA event (apnea/hypopnea) from the preceding 90 s",
        "Dataset (N)": "MESA (NSRR): 1,507 of 2,056 subjects with obstructive events; 46,155 balanced segments (23,078 normal / 23,077 OSA)",
        "Inclusion / exclusion": "Subjects with obstructive apnea or hypopnea events; central apneas excluded; events >= 10 s (AASM)",
        "Signals": "Nasal flow (pressure cannula), thoracic and abdominal effort (RIP), 32 Hz",
        "Preprocessing": "Normalised with the mean/SD of each subject's normal samples; down-sampling analysis (32 to 0.5 Hz); Morlet CWT scalograms (128x128) for the 2D model",
        "Representation / features": "Raw signals (1D models) or scalograms (2D-CNN-LSTM); no hand-crafted features",
        "Models": "1D-CNN, ConvLSTM, 1D-CNN-LSTM, 2D-CNN-LSTM (time-distributed layers, bi-LSTM)",
        "Validation": "Stratified 75/25 train/test split of segments (10% of train for validation); subject-level separation not stated; 10 runs; 5x2cv F-test between models",
        "Reported metrics (best)": "1D-CNN-LSTM: accuracy 83.53%, sensitivity 81.73%, specificity 85.30%; 2D-CNN-LSTM: 83.90%, 81.21%, 86.59% (means of 10 runs)",
        "PR-AUC": "Not reported",
        "Methodological flaws & limitations": (
            "Segment-level split (subject separation not reported) -> possible leakage; balanced subsampling of 23k from >229k normal epochs makes PPV/accuracy prevalence-dependent; "
            "normalising with each subject's labelled normal samples uses label information at test time; no AUC/PR-AUC/F1 for the binary task; no external validation; "
            "their own transition analysis shows much of the skill comes from temporal correlation of events (90.75% when both segments normal, 76.40% for normal-to-OSA)."),
    },
    {
        "Paper": "Rehman, Saleh, Khandoker, Al-Qutayri, Expert Syst Appl 333:133654 (2027)",
        "Task": "Three-class OSA severity (mild/moderate/severe) from MU-level chin-EMG features; weak labels from whole-night AHI",
        "Dataset (N)": "ACPN: 20 subjects (12 OSA-only, 8 OSA + MDD/bipolar), 1,221 MUs. External: UCDDB (25), SHHS1 stratified sample (N = 1,000)",
        "Inclusion / exclusion": "AHI >= 5 (no non-OSA controls); SHHS1: age >= 20, complete covariates, AHI >= 5, sampled by severity",
        "Signals": "Chin EMG (ACPN 200 Hz; SHHS1 125 Hz resampled to 200 Hz; UCDDB 64 Hz resampled); airflow for ADA",
        "Preprocessing": "4th-order 50 Hz notch + 20-50 Hz Butterworth band-pass; 30-s event-centred segments, z-scored; hdEMG decomposition (FastICA, R = 16, silhouette >= 0.6)",
        "Representation / features": "41 sEMG features per MU; MRMR; SHAP and permutation importance",
        "Models": "Decision tree, AdaBoost, RUSBoost, random forest (Bayesian-optimised); 1D CNN-BiLSTM baseline on raw 30-s windows",
        "Validation": "Subject-level 16/4 split (MU-level metrics) + leave-one-subject-out (LOSO); external UCDDB and SHHS1 without retraining",
        "Reported metrics (best)": "AdaBoost test MU accuracy 98.4% (kappa 0.972); LOSO MU accuracy 81.2%, macro F1 81.7%, subject-level 16/20 (80%); SHHS1 subgroup accuracies 62.6-78.0%",
        "PR-AUC": "Not reported",
        "Methodological flaws & limitations": (
            "Very small training cohort (20); the model was chosen on MU-level results before LOSO (selection bias); 10-fold CV inside the training subjects is MU-level; "
            "weak labels (whole-night AHI) applied to every MU; z-scoring removes amplitude (Table 1 RMS ~1); external SHHS1/UCDDB reported only as subgroup accuracy (overall SHHS1 accuracy not reported); "
            "no healthy controls; CNN-BiLSTM baseline untuned (likely a straw man); single-channel MU decomposition validity assumed."),
    },
]

FORMAT_MAP = [
    ("Moradhasel Fig 1", "Time and frequency domain of before/during/after apnea", "figures/exemplars/fig_single_event_time_frequency"),
    ("Moradhasel Fig 2 & 4", "Welch PSD before/during/after (and comparison)", "figures/physiology/fig_psd_before_during_after"),
    ("Moradhasel Fig 3", "Spectrograms before/during/after", "figures/physiology/fig_event_locked_spectrogram"),
    ("Moradhasel Tables 1-3", "ANOVA, mean differences, normalised mean power", "tables/physiology/table_phase_power_1/2/3 (patient-level RM-ANOVA, Friedman, Wilcoxon-Holm)"),
    ("Moradhasel Fig 5-6", "Confusion matrices + training curves", "figures/results/fig_confusion_w10s, fig_training_curves_w10s"),
    ("Moradhasel Fig 7 & Table 4", "Evaluation parameters per model", "figures/results/fig_metric_bars_w10s; tables/results/main_metrics.csv"),
    ("Moradhasel Table 5 / Rehman Table 9", "Comparison with previous studies", "tables/literature/table_prior_studies.csv"),
    ("Rehman EAAI Fig 1 / ESWA Fig 1", "Workflow", "slides (pipeline diagram)"),
    ("Rehman EAAI Table 1 / ESWA Table S2", "Cohort demographics", "tables/physiology/table1_cohort_characteristics.csv (sleep/AHI/EMG; age, sex, BMI need the SHHS covariate files)"),
    ("Rehman EAAI Figs 5-7", "Multi-channel pre-OSA / OSA / post-OSA and normal breathing", "figures/exemplars/fig_event_multichannel"),
    ("Rehman EAAI Table 2 / ESWA Table 1", "sEMG features, equations, mean +/- SD (by severity)", "tables/physiology/table_semg_features.csv"),
    ("Rehman EAAI Fig 8 / ESWA Fig 2b", "2-D feature scatter by class / severity", "figures/physiology/fig_mrmr_feature_scatter (b, c)"),
    ("Rehman EAAI Fig 9 / ESWA Fig 2a", "MRMR feature ranking", "figures/physiology/fig_mrmr_feature_scatter (a)"),
    ("Rehman EAAI Table 6", "Events by sleep stage per subject", "tables/physiology/table_events_by_sleep_stage.csv (+ example subjects)"),
    ("Rehman EAAI Figs 10-13 / ESWA Figs 3-4", "Confusion matrices and ROC with operating points", "figures/results/fig_confusion_*, fig_roc_pr_*"),
    ("Rehman EAAI Tables 7-8 / ESWA Tables 3-4", "Classifier comparison (acc, sens, spec, prec, F1, AUC)", "tables/results/main_metrics.csv (+ 95% CIs, MCC, LR+/LR-, DOR, kappa)"),
    ("Rehman EAAI Tables 10-11 / ESWA Table 5", "Performance by age group / AHI severity / covariates", "tables/results/stratified_auc.csv (severity, stage, event type); age/sex/BMI need covariates"),
    ("Rehman EAAI Fig 15", "Whole-night predicted vs missed events", "figures/exemplars/fig_night_detection_*"),
    ("Rehman EAAI Fig 16", "Firing patterns pre/during/post", "Not reproducible: bipolar chin EMG cannot be decomposed into MUs; event-locked RMS/spectrogram used instead"),
    ("ESWA LOSO / subject-level analysis", "Per-subject performance", "tables/results/per_patient_auc.csv; figures/results/fig_per_patient_auc_*"),
    ("ESWA Figs 5-6", "SHAP / permutation importance", "RF permutation importance (shap package not installed)"),
    ("Wang Table I", "Mean (SD) over runs", "Patient-bootstrap 95% CIs instead (single trained model per configuration)"),
    ("Wang Table II", "5x2cv F-test p-values between models", "tables/results/pairwise_cnn_auc_differences.csv (paired patient bootstrap, Holm)"),
    ("Wang Table III", "Accuracy by preceding/target segment class", "tables/results/stratified_auc.csv (clean time before window)"),
    ("Wang Table IV", "Performance vs down-sampling", "figures/results/fig_auc_vs_window (performance vs window length)"),
    ("Wang Figs 1-4, 8", "Example segments / scalograms", "figures/exemplars + per-patient cards"),
]


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(APPRAISAL).to_csv(TAB / "table_literature_appraisal.csv", index=False)
    pd.DataFrame(FORMAT_MAP, columns=["Reference figure/table", "Content", "Our reproduction"]).to_csv(
        TAB / "table_format_map.csv", index=False)
    prior = [
        {"Study": "Moradhasel et al. 2023", "Task": "Apnea vs non-apnea 1-s segments", "Signal": "Chin EMG",
         "Subjects": 100, "Split level": "Sample (random 80/20)", "Method": "EfficientNet", "Accuracy (%)": 99.1,
         "Balanced accuracy (%)": "Not reported", "Test positive share": "~76% (916/1200 in Fig 5)",
         "Sensitivity (%)": 99.2, "Specificity (%)": 98.5, "AUC": 0.989},
        {"Study": "Rehman et al. 2025 (EAAI)", "Task": "OSA vs non-OSA events", "Signal": "Chin EMG (MU features)",
         "Subjects": 12, "Split level": "Motor unit (random 80/20)", "Method": "Random forest", "Accuracy (%)": 97.0,
         "Balanced accuracy (%)": "Not reported", "Test positive share": "48% (59/123)",
         "Sensitivity (%)": 93.2, "Specificity (%)": 100.0, "AUC": 0.996},
        {"Study": "Wang et al. 2023 (JBHI)", "Task": "Predict OSA event in next 30 s", "Signal": "Nasal flow + thoracic + abdominal",
         "Subjects": 1507, "Split level": "Segment (stratified 75/25)", "Method": "1D-CNN-LSTM", "Accuracy (%)": 83.53,
         "Balanced accuracy (%)": "Not reported", "Test positive share": "50% (balanced by design)",
         "Sensitivity (%)": 81.73, "Specificity (%)": 85.30, "AUC": "Not reported"},
        {"Study": "Rehman et al. 2027 (ESWA)", "Task": "OSA severity (3 classes)", "Signal": "Chin EMG (MU features)",
         "Subjects": 20, "Split level": "Subject (LOSO)", "Method": "AdaBoost", "Accuracy (%)": "81.2 (MU) / 80 (subject)",
         "Balanced accuracy (%)": "81.3 (macro recall)", "Test positive share": "3 classes",
         "Sensitivity (%)": "81.3 (macro recall)", "Specificity (%)": "Not reported", "AUC": "Not reported (LOSO)"},
    ]
    mm = ANALYSIS_OUT / "tables" / "results" / "main_metrics.csv"
    if mm.exists():
        m = pd.read_csv(mm)
        m = m[((m.tag.isna()) | (m.tag == "")) & (m.window == 10.0)]   # pre-specified main window, no test-set pick
        for ds, n in (("shhs1", "5,793"), ("shhs2", "2,651"), ("combined", "5,797 subjects")):
            d = m[m.dataset == ds]
            if not len(d):
                continue
            b = best_by_validation(d).iloc[0]
            prior.append({"Study": f"This study ({ds.upper()}, corrected)", "Task": f"Pre-event {int(b.window)} s window vs event-free window",
                          "Signal": "Chin EMG", "Subjects": n, "Split level": "Patient (70/15/15)",
                          "Method": MODEL_LABEL.get(b.model, b.model),
                          "Accuracy (%)": round(100 * b.youden_accuracy, 1),
                          "Balanced accuracy (%)": round(100 * b.youden_balanced_accuracy, 1),
                          "Test positive share": f"{100 * b.prevalence:.0f}%",
                          "Sensitivity (%)": round(100 * b.youden_sensitivity, 1),
                          "Specificity (%)": round(100 * b.youden_specificity, 1),
                          "AUC": f"{b.roc_auc:.3f} [{b.roc_auc_lo:.3f}-{b.roc_auc_hi:.3f}]"})
    bl = ANALYSIS_OUT / "tables" / "results" / "baselines_negative_control.csv"
    if bl.exists():
        for r in pd.read_csv(bl).query("model == 'stage only'").itertuples():
            prior.append({"Study": f"This study ({r.cohort.upper()}), negative control", "Task": "Same windows, 10 s",
                          "Signal": "Sleep stage of the window only (no EMG)", "Subjects": f"{r.test_patients:,} test patients",
                          "Split level": "Patient (fit on validation, test on test)", "Method": "Logistic regression",
                          "Accuracy (%)": "-", "Balanced accuracy (%)": "-", "Test positive share": f"{100 * r.prevalence:.0f}%",
                          "Sensitivity (%)": "-", "Specificity (%)": "-", "AUC": f"{r.roc_auc:.3f} [{r.lo:.3f}-{r.hi:.3f}]"})
    pd.DataFrame(prior).to_csv(TAB / "table_prior_studies.csv", index=False)


if __name__ == "__main__":
    main()
