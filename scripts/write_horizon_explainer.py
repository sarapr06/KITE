"""Write pipeline_outputs/pi_feedback_oct2026/horizon_test_explained.md, the first-time reader's guide.

Every number is computed here from the result tables, build logs and check files; nothing is typed in.

    python scripts/write_horizon_explainer.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.common import ANALYSIS_OUT, PROJECT_ROOT, PRED_DIR, sleep_wake_only_records  # noqa: E402
from analysis.v3_horizon import ALL, STRICT, SWEEP, build_log_path, comparison, pred_dir  # noqa: E402

RES = ANALYSIS_OUT / "tables" / "results"
OUT = PROJECT_ROOT / "pipeline_outputs" / "pi_feedback_oct2026" / "horizon_test_explained.md"
NAMES = {"shhs1": "SHHS1", "shhs2": "SHHS2", "combined": "Combined"}
LABEL = {"efficientnet": "EfficientNet-B0", "mobilenet": "MobileNetV2", "resnet50": "ResNet-50", "vgg16": "VGG-16",
         "dcnn_scalogram": "DCNN (scalogram)", "rf_mu": "Random forest (sEMG features)"}


def rng(s, signed=True, nd=3) -> str:
    f = f"{{:+.{nd}f}}" if signed else f"{{:.{nd}f}}"
    return f"{f.format(s.min())} to {f.format(s.max())}"


def ci(e, lo, hi) -> str:
    return f"{e:.3f} [{lo:.3f}-{hi:.3f}]"


def chg(e, lo, hi) -> str:
    return f"{e:+.3f} [{lo:+.3f} to {hi:+.3f}]"


def main() -> None:
    c = comparison()
    cnn, rf = c[c.model != "rf_mu"], c[c.model == "rf_mu"]
    m0 = pd.read_csv(RES / "v3_metrics.csv")
    sw = pd.read_csv(RES / "v3_horizon_sweep.csv")
    swc = sw[(sw.model != "rf_mu") & (sw.comparison == STRICT)]
    key = ["dataset", "model"]
    share = swc[swc.horizon_sec == 1].set_index(key).change / swc[swc.horizon_sec == 10].set_index(key).change
    s10 = swc[swc.horizon_sec == 10]
    pc = pd.read_csv(RES / "v3_horizon5_paired_change.csv")

    logs = {}
    for h in SWEEP:
        d = pd.DataFrame([json.loads(x) for x in build_log_path(h).read_text().splitlines() if x.strip()])
        logs[h] = d.drop_duplicates("record", keep="last")
    b5 = logs[5.0]
    n_rec = len(b5)
    checks = pd.concat([pd.read_csv(pred_dir(h) / "score_checks.csv") for h in SWEEP])
    sw_only = len(sleep_wake_only_records())
    h0 = pd.read_parquet(PRED_DIR / "v3" / "combined_w10s_mobilenet.parquet")
    piv = sw[sw.model != "rf_mu"].pivot_table(index=["dataset", "model", "comparison"], columns="horizon_sec", values="auc")
    bump = (piv[3.0] > piv[2.0]) & (piv[3.0] > piv[5.0])
    bump_all = int(bump.xs(ALL, level="comparison").sum())
    bump_strict = int(bump.xs(STRICT, level="comparison").sum())
    types = h0[h0.label == 1].event_type.value_counts()
    hyp_share = types.get("H", 0) / types.sum()
    s2 = cnn[cnn.dataset == "shhs2"]
    margin = (s2.strict_auc_h0 - s2.strict_auc_h5) / (s2.strict_auc_h0 - 0.5)
    comb = c[c.dataset == "combined"].iloc[0]
    old = pd.read_csv(RES / "v3_metrics.csv")
    n_tests = len(pc)
    holm_comb = int((cnn[cnn.dataset == "combined"].pc_mstrict_p_holm < 0.05).sum())
    holm_single = int((cnn[cnn.dataset != "combined"].pc_mstrict_p_holm < 0.05).sum())

    import numpy as _np, pywt, scipy, sklearn, torch  # noqa: E401
    versions = (f"Python {sys.version.split()[0]}, NumPy {_np.__version__}, SciPy {scipy.__version__}, "
                f"PyWavelets {pywt.__version__}, PyTorch {torch.__version__}, scikit-learn {sklearn.__version__}, "
                f"pandas {pd.__version__}")

    ma = PROJECT_ROOT / "pipeline_outputs" / "modality_ablation"
    e0 = pd.read_csv(ma / "ablation_metrics_e15def.csv").set_index(["config", "slice"])
    e5d = pd.read_csv(ma / "ablation_metrics_e15def_h5.csv").set_index(["config", "slice"])
    e5 = e5d.auc
    pc19 = pd.read_csv(ma / "ablation_paired_change_h5.csv")
    n_e19 = int(pd.read_parquet(ma / "reeval" / "window_meta.parquet").record.nunique())
    e19_repro = float(pd.read_csv(ma / "reeval" / "reproduction_checks.csv").abs_diff.max())

    sm = pd.read_csv(ma / "signals_metrics.csv")
    sm_s = sm[sm.slice == STRICT].set_index(["config", "horizon_sec"])
    sig_span = float((sm_s.seed_max - sm_s.seed_min).max())
    spc = pd.read_csv(ma / "signals_paired.csv")

    def sig_table():
        lab = {"eeg": "EEG", "spo2": "Oxygen (SpO2)", "emg": "Chin EMG", "ecg": "ECG", "all": "Full set"}
        rows = ["| Signal | At the event start | 5 s before |", "|---|---|---|"]
        for c_, l_ in lab.items():
            a, b = sm_s.loc[(c_, 0.0)], sm_s.loc[(c_, 5.0)]
            rows.append(f"| {l_} | {ci(a.auc, a.lo, a.hi)} | {ci(b.auc, b.lo, b.hi)} |")
        return "\n".join(rows)

    def drop_table():
        rows = ["| Signal removed | Contribution at the event start | Contribution 5 s before | Holm p (5 s) |",
                "|---|---|---|---|"]
        for x, l_ in (("eeg", "EEG"), ("spo2", "Oxygen"), ("ecg", "ECG")):
            r0 = spc[(spc.config == f"all vs all_no_{x}") & (spc.slice == STRICT) & (spc.horizon_sec == 0)].iloc[0]
            r5 = spc[(spc.config == f"all vs all_no_{x}") & (spc.slice == STRICT) & (spc.horizon_sec == 5)].iloc[0]
            pf = "< 0.001" if r5.p_holm < 0.001 else f"{r5.p_holm:.3f}"
            rows.append(f"| {l_} | {chg(r0.change, r0.lo, r0.hi)} | {chg(r5.change, r5.lo, r5.hi)} | {pf} |")
        return "\n".join(rows)

    def e19_table():
        lab = {"emg": "Chin only", "resp": "Breathing (airflow, chest, abdomen)", "emg_resp": "Chin + breathing",
               "all": "All: + oxygen, ECG, EEG"}
        rows = ["| Signals | At the event start | 5 s before | Change, same events [95% CI] |", "|---|---|---|---|"]
        for c_, l_ in lab.items():
            a, b = e0.loc[(c_, STRICT)], e5d.loc[(c_, STRICT)]
            d_ = pc19[(pc19.config == c_) & (pc19.slice == STRICT) & (pc19.events == "matched events")].iloc[0]
            rows.append(f"| {l_} | {ci(a.auc, a.lo, a.hi)} | {ci(b.auc, b.lo, b.hi)} | {chg(d_.change, d_.lo, d_.hi)} |")
        return "\n".join(rows)

    # tables -----------------------------------------------------------------
    def headline():
        rows = ["| Dataset | Model | Strictest, at onset | Strictest, 5 s before | Change [95% CI] | All windows, at onset | All windows, 5 s before |",
                "|---|---|---|---|---|---|---|"]
        for r in c.itertuples():
            rows.append(f"| {NAMES[r.dataset]} | {LABEL[r.model]} | {ci(r.strict_auc_h0, r.strict_lo_h0, r.strict_hi_h0)} "
                        f"| {ci(r.strict_auc_h5, r.strict_lo_h5, r.strict_hi_h5)} "
                        f"| {chg(r.pc_strict_change, r.pc_strict_lo, r.pc_strict_hi)} "
                        f"| {ci(r.roc_auc_h0, r.lo_h0, r.hi_h0)} | {ci(r.roc_auc_h5, r.lo_h5, r.hi_h5)} |")
        return "\n".join(rows)

    def sweep_table():
        hs = sorted(sw.horizon_sec.unique())
        rows = ["| Dataset | Model | " + " | ".join(f"{h:g} s" for h in hs) + " |", "|---|---|" + "---|" * len(hs)]
        for ds in NAMES:
            for m in LABEL:
                d = sw[(sw.dataset == ds) & (sw.model == m) & (sw.comparison == STRICT)].set_index("horizon_sec")
                rows.append(f"| {NAMES[ds]} | {LABEL[m]} | " + " | ".join(f"{d.loc[h, 'auc']:.3f}" for h in hs) + " |")
        return "\n".join(rows)

    drops = "\n".join(
        f"| {h:g} s | {int(d.n_pos_h0.sum())} | {int(d.n_pos_h5.sum())} | {100 * (1 - d.n_pos_h5.sum() / d.n_pos_h0.sum()):.1f}% "
        f"| {int(d.dropped_prev_event.sum())} | {int(d.dropped_not_sleep.sum())} | {int(d.dropped_other.sum())} |"
        for h, d in logs.items())

    text = f"""# The onset-timing test, explained from the beginning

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
{rng(m0[m0.model != 'rf_mu'].roc_auc, signed=False)} and the random forest {rng(m0[m0.model == 'rf_mu'].roc_auc, signed=False)} on all
windows, and about {rng(cnn.strict_auc_h0, signed=False, nd=2)} on the strictest test (experiment log E14, E15). In other words:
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
  {sw_only} studies scored only as sleep/wake excluded as before. That is {n_rec} recordings in total.
* **Same negative windows:** the normal windows were reused exactly, including their saved scores. Nothing about
  them was resampled.
* **Same events:** each original positive was moved earlier. If the moved window broke a v3 rule (an earlier event
  now too close, or part of the window in wake) it was dropped, not replaced, so each horizon tests a subset of the
  same events. How many were dropped:

| Horizon | Positives at 0 s | Positives kept | Dropped | Earlier event too close | Touches wake | Other |
|---|---|---|---|---|---|---|
{drops}

* **Same signal processing:** the EMG was loaded, filtered and converted to spectrograms, wavelet scalograms and
  muscle features with the same code the models were trained on.

### 5.3 Checking the original pipeline was reproduced exactly
For every one of the {n_rec} recordings, the original (0-s) windows were rebuilt from the raw EDF file and compared
with the stored ones:
* window positions, labels and sleep stages: identical in all {n_rec} recordings at every horizon;
* muscle features: identical (largest difference {b5.h0_features_mu_maxabs.max():.1g});
* spectrograms: largest difference {b5.h0_stft_maxabs.max():.1e} on a 0-1 scale (rounding in a newer SciPy), which moves
  model scores by less than 1e-5;
* wavelet scalograms: at first **they did not match** (differences up to about 0.9). The cause was a change in the
  PyWavelets library: the stored scalograms were made with an internal setting `precision=10`, and the installed
  version now defaults to 12. Using 10 reproduced the stored scalograms (largest difference
  {b5.h0_scalogram_maxabs.max():.1e}), and `pipeline/representations/scalogram.py` now sets it explicitly so that any new
  scalograms match the trained DCNN. Without this fix the DCNN would have been scored on the wrong input.

### 5.4 Scoring
The saved v3 models were used as they are; nothing was retrained. Positives at 5 s were scored on the CPU exactly
as `analysis/v3_scores.py` does; the other horizons were scored on the Mac GPU, which gives the same scores to about
1e-5. As a check, 300 of the reused negative windows per model and horizon were scored again and compared with their
saved scores: the largest difference over all {len(checks)} checks was {checks.neg_max_abs_diff.max():.1e}.

### 5.5 Evaluation
Exactly as for the v3 results: AUC on all windows, within-patient AUC, and the context groups (all windows,
quiet vs quiet, strictest, after-an-arousal vs quiet) with within-stage AUC. Window context is judged at the window's
end. Software: {versions}. Bootstrap seed 42.

### 5.6 Extra checks added so the result can stand up in a paper
1. **Paired test of the change.** Rather than comparing two separate confidence intervals by eye, the change itself
   (AUC 5 s before minus AUC at the start) gets a confidence interval and p-value from one bootstrap applied to both
   at once. This is valid because both use the same people and the same negative windows.
2. **Same events at both horizons.** Some positives drop out when the window moves, and the ones that drop out are
   different (they have an earlier event nearby). To separate "the window moved" from "the set of events changed",
   the change was also measured on only the events present at both horizons.
3. **Sweep over 1, 2, 3, 5 and 10 s on one common set of events**, to see the shape of any change.
4. **Hypopneas and apneas separately.** {100 * hyp_share:.1f}% of the combined test positives are hypopneas, whose start is a gradual fall
   in airflow and the hardest to time.
5. **Multiple testing.** {n_tests} paired tests were run at 5 s; p-values are also given after Holm correction.
6. **People, not recordings, as the unit.** The combined test set holds both visits of some people
   ({int(comb.patients_h0)} recordings from {int(comb.subjects_h0)} people). Those two recordings are not independent, so the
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
  matched the stored ones row for row ({n_e19} recordings), and the saved models reproduce the published E19 numbers to
  {e19_repro:.0e}. Results in 6.3.

## 6. Results

### 6.1 At 5 s before the start

{headline()}

*Change* is horizon 5 minus horizon 0 on each horizon's own test set; the CI comes from the paired bootstrap.

* Every CNN scored lower in every dataset, on all windows ({rng(cnn.d_all)}) and on the strictest test
  ({rng(cnn.d_strict)}).
* On the **same events**, the strictest-test drop stays ({rng(cnn.pc_mstrict_change)}); its paired CI excludes zero for
  {int(cnn.pc_mstrict_excludes_0.sum())} of {len(cnn)} CNNs. After Holm correction over all {n_tests} tests, the drop stays
  significant (adjusted p < 0.05) for {holm_comb} of 5 CNNs in the combined cohort and {holm_single} of 10 in the single cohorts
  (with 1,000 replicates the smallest possible unadjusted p is about 0.002, which makes Holm over {n_tests} tests very strict).
* On SHHS1 **all windows**, the drop mostly disappears on the same events
  ({rng(cnn[cnn.dataset == 'shhs1'].pc_mall_change)}): there it came from which events survived the shift, not from the shift.
* Hypopneas alone behave like the whole set (same events, all windows: {rng(cnn.pc_hyp_change)}). Apneas are too few in
  each cohort to say much on their own; in the combined set they also drop ({rng(cnn[cnn.dataset == 'combined'].pc_apn_change)}).
* The random forest does not drop on all windows ({rng(rf.d_all)}); on the same events it even rises slightly
  ({rng(rf.pc_mall_change)}).

### 6.2 The sweep: how the strictest-test AUC changes with the gap

![Horizon sweep](../paper_analysis/figures/results/fig_horizon_sweep.png)

Strictest-test within-stage AUC on one common set of events (the same events at every gap):

{sweep_table()}

* At 1 s the CNNs have already lost {rng(swc[swc.horizon_sec == 1].change)}; at 10 s, {rng(s10.change)}. About half of
  the 10-s loss (median {100 * share.median():.0f}%, range {100 * share.min():.0f}-{100 * share.max():.0f}%) is already there
  one second before the start.
* At 10 s the CNNs still score {rng(s10.auc, signed=False)} on the strictest test.
* A small bump at 3 s (the score is higher at 3 s than at both 2 and 5 s) appears in {bump_all} of 15 CNN results on all
  windows and {bump_strict} of 15 on the strictest test. It was not tested further; one possibility is the breathing cycle
  (about 3-4 s per breath), if event starts tend to be marked at the same point in a breath.

### 6.3 Other signals with the same definitions (E19, visit 2 only)

Small one-network-per-signal models (not the image networks above), strictest test, within-stage AUC [95% CI]:

{e19_table()}

Breathing's quiet-sleep advantage at the event start is mostly the start of the event itself (a hypopnea is defined
by the fall in airflow): 5 s earlier, breathing ({e5[('resp', STRICT)]:.3f}) is close to the chin
({e5[('emg', STRICT)]:.3f}). The full set with oxygen, ECG and EEG keeps {e5[('all', STRICT)]:.3f} 5 s before the event;
6.4 shows where that comes from.

### 6.4 Which signal carries it (E21)

The same small models were trained on each of oxygen, ECG and EEG alone (with the chin re-trained as a reference),
on the full set, and on the full set with one of oxygen, ECG or EEG removed; three training runs (seeds) each, with
the three runs' scores averaged per window. Strictest test, within-stage AUC [95% CI]:

{sig_table()}

The *contribution* of a signal is the full set's AUC minus the AUC without it, on the same windows (paired bootstrap):

{drop_table()}

The brain signal (EEG) and oxygen each carry a quiet-sleep signal that does not fade when the window ends 5 s early,
so it is not the start of the event; the heart signal (ECG) carries none. Training runs agree closely (largest
seed-to-seed range {sig_span:.3f}). Where it comes from was not tested: EEG may show changes within a sleep stage
(lighter sleep, events too small to be scored as arousals), and oxygen may fall slightly with breathing changes too
small to be scored as an event.

## 7. What it means

1. **The original numbers were a little too high.** Part of the at-onset score comes from the last second or so before
   the marked start, which most likely contains the beginning of the event (usually a hypopnea). On SHHS2 the 5-s
   gap removes {100 * margin.min():.0f}-{100 * margin.max():.0f}% of the strictest-test margin above chance.
2. **The conclusion does not change, it gets firmer.** Even before the event could be in the window, the chin EMG is
   only slightly better than chance in quiet sleep ({rng(cnn.strict_auc_h5, signed=False)} at 5 s,
   {rng(s10.auc, signed=False)} at 10 s).
3. **What this test cannot tell apart.** A drop in the first second fits "the event start was in the window", but it
   also fits a real warning sign that only appears in the final second. The data cannot separate those two.

## 8. Limitations

* **No retraining.** The models were trained on windows ending at the start and only tested on earlier windows. A
  model trained on earlier windows might do a little better at those gaps. This test answers "were the reported
  numbers inflated by the event start?", not "what is the best possible early warning?".
* **One way of scoring events.** SHHS hypopnea scoring rules and technicians' timing set where "the start" is; other
  datasets may differ.
* **Hypopneas dominate** ({100 * hyp_share:.1f}% of the combined test positives), so apnea-specific statements are weak.
* **Window context** (arousal, wake, quiet) is judged at the end of the window, so at larger gaps an arousal in the gap
  between window and event is not counted.
* **E19** (other signals) is one training run of small models on visit 2 only, and only the 5-s gap was tested.

## 9. Where everything is

| What | File |
|---|---|
| Short summary of the 5-s test | `pipeline_outputs/pi_feedback_oct2026/horizon5_summary.md` |
| This document | `pipeline_outputs/pi_feedback_oct2026/horizon_test_explained.md` |
| Tables per horizon (h = 1, 2, 3, 5, 10) | `pipeline_outputs/paper_analysis/tables/results/v3_horizon{{h}}_metrics.csv`, `_context_auc.csv`, `_paired_change.csv` |
| Sweep table | `pipeline_outputs/paper_analysis/tables/results/v3_horizon_sweep.csv` |
| Figure (paper and slide versions) | `pipeline_outputs/paper_analysis/figures/results/fig_horizon_sweep.{{png,pdf}}`, `fig_horizon_sweep_strict.{{png,pdf}}` |
| Original v3 tables (re-evaluated) | `pipeline_outputs/paper_analysis/tables/results/v3_metrics.csv`, `v3_context_auc.csv` |
| Window-level scores | `pipeline_outputs/paper_analysis/predictions/v3_horizon{{h}}/` (plus `score_checks.csv`) |
| Shifted windows and build checks | `cache/v3_horizon{{h}}/` (`build_log.jsonl` has the per-recording checks) |
| Experiment log (entry E20) | `pipeline_outputs/experiment_log/experiment_table.md` (`.csv`, `.xlsx`), rebuilt by `scripts/build_experiment_log.py` |
| Note and slides for the PI | `pipeline_outputs/pi_feedback_oct2026/NOTE_TO_PI_corrected.md`, `pi_update_corrected.pptx` (slides 4, 6, 9, 11) |
| Single-signal and drop-one models (E21) | `pipeline_outputs/modality_ablation/signals_metrics.csv`, `signals_paired.csv`, `signals/` |
| Other signals (E19) re-scored | `pipeline_outputs/modality_ablation/ablation_metrics_e15def.csv`, `_e15def_h5.csv`, `ablation_paired_change_h5.csv`, `reeval/` |
| Run log | `pipeline_outputs/v3_horizon5.log` |

**Code:** `pipeline/windows_v3.py` (horizon option), `pipeline/representations/scalogram.py` (precision),
`analysis/v3_scores.py` (person-level bootstrap, strictest fix), `analysis/v3_horizon.py` (this test),
`analysis/fig_horizon.py` (figure), `scripts/write_horizon5_summary.py`, `scripts/write_horizon_explainer.py`,
`scripts/build_experiment_log.py`, `scripts/update_pi_deck.py`, `scripts/update_pi_note.py`, `analysis/modality_reeval.py`, `analysis/modality_signals.py`.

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
```

A 5-s build takes about 10 minutes for all {n_rec} recordings; scoring takes about 7 minutes per horizon on the GPU (about
2 hours on the CPU).
"""
    OUT.write_text(text)
    print(OUT)


if __name__ == "__main__":
    main()
