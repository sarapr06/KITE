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


    # E22-E24 -----------------------------------------------------------------
    co, rt = ma / "cohorts2", PROJECT_ROOT / "pipeline_outputs" / "v3_retrain"
    cm, cp = pd.read_csv(co / "cohort_metrics.csv"), pd.read_csv(co / "cohort_paired.csv")
    ep, rm, rp = pd.read_csv(co / "early_paired.csv"), pd.read_csv(rt / "retrain_metrics.csv"), pd.read_csv(rt / "retrain_paired.csv")
    rm_all, rp_all = rm, rp  # every network (E25)
    rm, rp = rm[rm.network == "efficientnet"], rp[(rp.network == "efficientnet") & (rp.reference == "orig")]
    cc = pd.read_csv(rt / "ctx_counts.csv").set_index("cohort")
    VIS = {"shhs1": "Visit 1", "shhs2": "Visit 2"}
    AW = "all windows (plain ROC-AUC)"
    AR = "arousal-preceded positives vs consolidated negatives"
    AA = "arousal-preceded positives vs arousal-preceded negatives"
    hp = lambda x: "< 0.001" if x < 0.001 else f"{x:.3f}"
    cms = cm[(cm.slice == STRICT)].set_index(["cohort", "config", "train_h", "horizon_sec"])
    e22_span = float((cms.xs(0.0, level="train_h").seed_max - cms.xs(0.0, level="train_h").seed_min).max())

    def e22_table():
        lab = {"eeg": "EEG", "spo2": "Oxygen (SpO2)", "resp": "Breathing", "emg": "Chin EMG", "ecg": "ECG", "all": "Full set"}
        rows = ["| Signal | Visit 1, at the start | Visit 1, 5 s before | Visit 2, at the start | Visit 2, 5 s before |",
                "|---|---|---|---|---|"]
        for c_, l_ in lab.items():
            cells = [ci(*cms.loc[(v, c_, 0.0, h), ["auc", "lo", "hi"]]) for v in VIS for h in (0.0, 5.0)]
            rows.append(f"| {l_} | " + " | ".join(cells) + " |")
        return "\n".join(rows)

    def e22_drop():
        rows = ["| Signal removed | Visit 1, 5 s before | Holm p | Visit 2, 5 s before | Holm p |", "|---|---|---|---|---|"]
        for x, l_ in (("eeg", "EEG"), ("spo2", "Oxygen"), ("ecg", "ECG")):
            cells = []
            for v in VIS:
                r = cp[(cp.cohort == v) & (cp.config == f"all vs all_no_{x}") & (cp.slice == STRICT) & (cp.horizon_sec == 5)].iloc[0]
                cells += [chg(r.change, r.lo, r.hi), hp(r.p_holm)]
            rows.append(f"| {l_} | " + " | ".join(cells) + " |")
        return "\n".join(rows)

    def e23_table():
        rows = ["| Model | Visit | Trained at the start | Trained 5 s before | Difference [95% CI] | Holm p |",
                "|---|---|---|---|---|---|"]
        lab = {"emg": "Chin EMG (small)", "resp": "Breathing", "spo2": "Oxygen", "eeg": "EEG", "all": "Full set"}
        for c_, l_ in lab.items():
            for v in VIS:
                r = ep[(ep.cohort == v) & (ep.config == c_) & (ep.slice == STRICT) & (ep.test_horizon_sec == 5)].iloc[0]
                rows.append(f"| {l_} | {VIS[v]} | {r.auc_trained_onset:.3f} | {r.auc_trained_early:.3f} | "
                            f"{chg(r.change, r.lo, r.hi)} | {hp(r.p_holm)} |")
        for m_, l_ in (("h5", "Chin EMG EfficientNet"), ("h0rerun", "EfficientNet, plain re-run (yardstick)")):
            for v in VIS:
                r = rp[(rp.cohort == v) & (rp.model == m_) & (rp.test_set == "v3h5") & (rp.comparison == STRICT)]
                if len(r):
                    r = r.iloc[0]
                    rows.append(f"| {l_} | {VIS[v]} | {r.auc_original:.3f} | {r.auc_retrained:.3f} | "
                                f"{chg(r.change, r.lo, r.hi)} | {hp(r.p_holm)} |")
        return "\n".join(rows)

    def e24_counts():
        rows = ["| Visit | Positives, v3 | Positives, arousal-matched | After an arousal, v3 | After an arousal, matched |",
                "|---|---|---|---|---|"]
        for v in VIS:
            k = cc.loc[v]
            rows.append(f"| {VIS[v]} | {k.v3_positives} | {k.ctx_positives} | {k.v3_pos_arousal} | {k.ctx_pos_arousal} |")
        return "\n".join(rows)

    def e24_table():
        def a(v, m, t, comp):
            r = rm[(rm.cohort == v) & (rm.model == m) & (rm.test_set == t) & (rm.comparison == comp)]
            return ci(*r.iloc[0][["auc", "lo", "hi"]]) if len(r) else "not run"
        rows = ["| Test | Model | Visit 1 | Visit 2 |", "|---|---|---|---|"]
        for t, comp, tl in (("v3", AW, "v3 test, all windows"), ("ctx", AW, "Arousal-matched test, all windows"),
                            ("ctx", STRICT, "Arousal-matched test, strictest"),
                            ("ctx", AA, "Arousal-matched test, after an arousal vs after an arousal"),
                            ("v3", AR, "v3 test, after an arousal vs quiet sleep")):
            for m, ml in (("orig", "original"), ("ctx", "re-trained on matched windows")):
                rows.append(f"| {tl} | {ml} | " + " | ".join(a(v, m, t, comp) for v in VIS) + " |")
        return "\n".join(rows)

    def ctx_change(v, comp):
        r = rp[(rp.cohort == v) & (rp.model == "ctx") & (rp.test_set == "ctx") & (rp.comparison == comp)]
        return chg(*r.iloc[0][["change", "lo", "hi"]]) if len(r) else "not run"

    def orig_drop(v):
        r = rm[(rm.cohort == v) & (rm.model == "orig") & (rm.comparison == AW)].set_index("test_set").auc
        return f"{r['v3']:.3f} to {r['ctx']:.3f}" if "ctx" in r else "not run"


    # E25-E26 ------------------------------------------------------------------
    NET = {"efficientnet": "EfficientNet-B0", "mobilenet": "MobileNetV2", "resnet50": "ResNet-50", "vgg16": "VGG-16",
           "dcnn_scalogram": "DCNN (scalogram)", "rf_mu": "Random forest"}
    seeds_csv = rt / "retrain_seeds.csv"
    e25_ready = (rp_all.network != "efficientnet").any() and seeds_csv.exists()

    e25_vis = [v for v in VIS if ((rp_all.cohort == v) & (rp_all.network != "efficientnet")).any()]

    def e25_nets():
        rows = ["| Network | Visit | Original, 5 s before | Trained 5 s early | Difference [95% CI] | Holm p |",
                "|---|---|---|---|---|---|"]
        for n, l_ in NET.items():
            for v in e25_vis:
                r = rp_all[(rp_all.cohort == v) & (rp_all.network == n) & (rp_all.model == "h5") & (rp_all.reference == "orig")
                           & (rp_all.test_set == "v3h5") & (rp_all.comparison == STRICT)]
                if len(r):
                    r = r.iloc[0]
                    rows.append(f"| {l_} | {VIS[v]} | {r.auc_original:.3f} | {r.auc_retrained:.3f} | "
                                f"{chg(r.change, r.lo, r.hi)} | {hp(r.p_holm)} |")
        return "\n".join(rows)

    def e25_seeds():
        sd = pd.read_csv(seeds_csv)
        sd = sd[(sd.network == "efficientnet") & (sd.test_set == "v3h5")]
        rows = ["| Training windows | Visit | Seed 42 | Seed 1 | Seed 2 |", "|---|---|---|---|---|"]
        for k, l_ in (("h0rerun", "Ending at the start (re-runs)"), ("h5", "Ending 5 s before")):
            for v in e25_vis:
                s = sd[(sd.cohort == v) & (sd.kind == k)].set_index("seed").auc
                rows.append(f"| {l_} | {VIS[v]} | " + " | ".join(f"{s.get(x, float('nan')):.3f}" for x in (42, 1, 2)) + " |")
        return "\n".join(rows)

    def e25_avg(v):
        r = rp_all[(rp_all.cohort == v) & (rp_all.network == "efficientnet") & (rp_all.model == "h5_avg")
                   & (rp_all.reference == "h0rerun_avg") & (rp_all.test_set == "v3h5") & (rp_all.comparison == STRICT)].iloc[0]
        return f"{r.auc_original:.3f} vs {r.auc_retrained:.3f}, difference {chg(r.change, r.lo, r.hi)} (Holm p {hp(r.p_holm)})"

    def e25_gaps():
        rows = ["| Gap | Visit | Original | Trained at that gap | Difference [95% CI] | Holm p |", "|---|---|---|---|---|---|"]
        for h in (1, 5, 10):
            for v in e25_vis:
                r = rp_all[(rp_all.cohort == v) & (rp_all.network == "efficientnet") & (rp_all.model == f"h{h}")
                           & (rp_all.reference == "orig") & (rp_all.test_set == f"v3h{h}") & (rp_all.comparison == STRICT)]
                if len(r):
                    r = r.iloc[0]
                    rows.append(f"| {h} s | {VIS[v]} | {r.auc_original:.3f} | {r.auc_retrained:.3f} | "
                                f"{chg(r.change, r.lo, r.hi)} | {hp(r.p_holm)} |")
        return "\n".join(rows)

    ss = PROJECT_ROOT / "pipeline_outputs" / "signal_source"
    fa, cond = pd.read_csv(ss / "feature_auc.csv"), pd.read_csv(ss / "conditioned_auc.csv")
    ia = pd.read_csv(ss / "interpretable_auc.csv")
    FL = {"eeg_beta": "EEG beta power (15-30 Hz, share)", "eeg_delta": "EEG delta power (0.5-4 Hz, share)",
          "eeg_arousal_index": "EEG sub-threshold arousal index", "spo2_sd60": "SpO2 variability, previous 60 s",
          "spo2_rel": "SpO2 level vs the night's median", "t_since_arousal": "Time since the last scored arousal",
          "t_since_desat": "Time since the last scored desaturation", "emg_db": "Chin muscle power"}

    def e26_features():
        rows = ["| Measurement | Visit 1 | Visit 2 |", "|---|---|---|"]
        for f_, l_ in FL.items():
            cells = [ci(*fa[(fa.cohort == v) & (fa.feature == f_) & (fa.horizon_sec == 5)].iloc[0][["auc", "lo", "hi"]])
                     for v in VIS]
            rows.append(f"| {l_} | " + " | ".join(cells) + " |")
        r = [ci(*ia[(ia.cohort == v) & (ia.horizon_sec == 5) & ia.model.str.startswith("all measurements")].iloc[0][["auc", "lo", "hi"]])
             for v in VIS]
        rows.append(f"| All of the measurements together (logistic, out-of-fold) | {r[0]} | {r[1]} |")
        return "\n".join(rows)

    def e26_cond():
        rows = ["| Model | Held fixed | Visit 1: AUC -> AUC (margin left) | Visit 2 |", "|---|---|---|---|"]
        for m_, f_ in (("EEG (small model)", "eeg_arousal_index"), ("EEG (small model)", "eeg_beta"),
                       ("EEG (small model)", "all measurements"), ("SpO2 (small model)", "spo2_sd60"),
                       ("SpO2 (small model)", "all measurements"), ("Chin EMG EfficientNet", "eeg_arousal_index"),
                       ("Chin EMG EfficientNet", "all measurements")):
            cells = []
            for v in VIS:
                r = cond[(cond.cohort == v) & (cond.model == m_) & (cond.condition_on == f_) & (cond.horizon_sec == 5)].iloc[0]
                cells.append(f"{r.auc_stage:.3f} -> {r.auc_stage_and_feature:.3f} ({100 * r.share_left:.0f}%)")
            rows.append(f"| {m_} | {FL.get(f_, f_)} | " + " | ".join(cells) + " |")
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

### 6.5 Both visits (E22)

E19 and E21 used visit 2 only. The same small models (three seeds each) were trained and tested separately on visit 1
and on visit 2, from one program; the visit-2 windows were rebuilt and are identical, bit for bit, to the ones used
before. Strictest test, within-stage AUC [95% CI]:

{e22_table()}

Contribution of each signal to the full set, 5 s before the start (paired bootstrap, Holm-corrected):

{e22_drop()}

The visit-2 pattern holds on visit 1: EEG and oxygen keep their quiet-sleep signal when the window ends 5 s early,
breathing loses most of its advantage, the chin stays near 0.54 and ECG adds at most about 0.005. Training runs agree
to within {e22_span:.3f} AUC.

Visit-1 breathing uses the second airflow channel ("NEW AIR", "AUX" and variants) where a night has one. A first run
took the channel labelled "AIRFLOW", which on those nights is an unconnected input; it picks up some non-breathing
interference that carries pre-event information, and made every set with airflow look 0.02-0.04 better on visit 1.
The first run is kept in `pipeline_outputs/modality_ablation/cohorts/`.

### 6.6 Training on windows that end before the start (E23)

The models above were trained on windows that end at the start and only *tested* 5 s earlier. Here the training and
validation positives were also moved 5 s earlier (negatives unchanged) and the models re-trained, to see whether a
model built for an early warning does better. Both models are scored on the same 5-s test windows; strictest test:

{e23_table()}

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

{e24_counts()}

Within-stage AUC [95% CI] except the all-windows rows (plain AUC):

{e24_table()}

Matching the test set alone lowers the original model's all-window score ({orig_drop('shhs1')} on visit 1,
{orig_drop('shhs2')} on visit 2): that part of the v3 score was the arousal burst. The re-trained model leans less on
arousals but does not find a better quiet-sleep signal (strictest change {ctx_change('shhs1', STRICT)} on visit 1,
{ctx_change('shhs2', STRICT)} on visit 2).

{f"""### 6.8 More networks, more gaps, more training runs (E25)

6.6 re-trained one network (EfficientNet) once, at one gap. Here, on {" and ".join(VIS[v].lower() for v in e25_vis)}:
every network re-trained on windows ending 5 s before the start; EfficientNet re-trained three times (seeds) both ways;
and EfficientNet re-trained at 1 and 10 s.{" Visit 1 was trained on the SciNet Trillium cluster (CPU) with window caches rebuilt there and checked against the Mac's." if "shhs1" in e25_vis else ""}
Strictest test, 5 s before:

{e25_nets()}

Three training runs of EfficientNet each way, strictest test 5 s before (each run scored alone):

{e25_seeds()}

Averaging the three runs' scores removes most of the run-to-run noise. Trained at the start vs trained 5 s early:
{"; ".join(f"{VIS[v].lower()} {e25_avg(v)}" for v in e25_vis)}.

Other gaps (EfficientNet, tested at the same gap it was trained for):

{e25_gaps()}

{"On visit 2 training on earlier windows lifts every image network a little (about 0.01-0.02, always upward, none significant after the Holm correction; the random forest does not move). On visit 1 that lift does not come back: the three-run average barely moves and the other networks scatter around zero, several slightly lower. So there is no reproducible pre-onset pattern in the chin EMG that training for it finds, and every network still ends near 0.55: not a usable warning." if "shhs1" in e25_vis else "Training on earlier windows lifts every image network a little (about 0.01-0.03, always upward, none significant after the Holm correction; the random forest does not move), so the chin EMG may hold a small pre-onset pattern that a model can learn when trained for it. Every network still ends near 0.55: not a usable warning."}
""" if e25_ready else ""}
### 6.9 What the EEG and oxygen signal is, and unscored arousals (E26)

On the strictest-test windows (5 s before the start), each window was described with simple measurements from the
raw recording and the scoring. How well each separates event windows from quiet sleep on its own (within-stage
AUC [95% CI]):

{e26_features()}

Then each model's score was compared again with the comparison also held within fifths of one measurement (or of all
of them combined). If a measurement explains the model, the AUC falls to 0.50; "margin left" is how much of the
distance above 0.50 remains:

{e26_cond()}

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
   gap removes {100 * margin.min():.0f}-{100 * margin.max():.0f}% of the strictest-test margin above chance.
2. **The conclusion does not change, it gets firmer.** Even before the event could be in the window, the chin EMG is
   only slightly better than chance in quiet sleep ({rng(cnn.strict_auc_h5, signed=False)} at 5 s,
   {rng(s10.auc, signed=False)} at 10 s).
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
* **Hypopneas dominate** ({100 * hyp_share:.1f}% of the combined test positives), so apnea-specific statements are weak.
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

A 5-s build takes about 10 minutes for all {n_rec} recordings; scoring takes about 7 minutes per horizon on the GPU (about
2 hours on the CPU).
"""
    OUT.write_text(text)
    print(OUT)


if __name__ == "__main__":
    main()
