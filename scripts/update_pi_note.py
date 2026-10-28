"""Refresh the E19-based parts of pipeline_outputs/pi_feedback_oct2026/NOTE_TO_PI_corrected.md.

Rewrites the opening summary sentence on other signals, the "Adding other signals" section (both visits,
E22: E15 slice definitions, at onset and 5 s before), the "Two more checks" section (E23-E26) and the
recommendation, with every number read from pipeline_outputs/modality_ablation/ and pipeline_outputs/v3_retrain/.

    python scripts/update_pi_note.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from analysis.common import PROJECT_ROOT  # noqa: E402

NOTE = PROJECT_ROOT / "pipeline_outputs" / "pi_feedback_oct2026" / "NOTE_TO_PI_corrected.md"
MA = PROJECT_ROOT / "pipeline_outputs" / "modality_ablation"
STRICT = "strictest: consolidated, no event in previous 120 s"
AROUSAL = "arousal-preceded positives vs consolidated negatives"


def source_paragraph() -> str:
    """E26: where the EEG and oxygen signal comes from, and unscored arousals."""
    ss = PROJECT_ROOT / "pipeline_outputs" / "signal_source"
    fa, cd = pd.read_csv(ss / "feature_auc.csv"), pd.read_csv(ss / "conditioned_auc.csv")
    fa, cd = fa[fa.horizon_sec == 5], cd[cd.horizon_sec == 5]
    f = lambda v, x: fa[(fa.cohort == v) & (fa.feature == x)].auc.iloc[0]
    left = lambda m, x: [100 * cd[(cd.cohort == v) & (cd.model == m) & (cd.condition_on == x)].share_left.iloc[0]
                         for v in ("shhs1", "shhs2")]
    ar_eeg, ar_chin = left("EEG (small model)", "eeg_arousal_index"), left("Chin EMG EfficientNet", "eeg_arousal_index")
    beta, sd = left("EEG (small model)", "eeg_beta"), left("SpO2 (small model)", "spo2_sd60")
    return (f"Where the brain and oxygen signal comes from. It is not hidden brief awakenings: a measure of short bursts of "
            f"fast EEG too small to be scored as arousals barely separates the windows ({f('shhs1', 'eeg_arousal_index'):.2f} "
            f"and {f('shhs2', 'eeg_arousal_index'):.2f}), and holding it fixed leaves the brain model "
            f"({min(ar_eeg):.0f}-{max(ar_eeg):.0f}% of its margin above chance) and the chin network "
            f"({min(ar_chin):.0f}-{max(ar_chin):.0f}%) almost untouched. Part of the brain signal is slightly lighter sleep "
            f"within the same stage (more fast EEG activity); holding that fixed leaves {min(beta):.0f}-{max(beta):.0f}% of it. "
            f"Part of the oxygen signal is oxygen varying a little more in the minute before, as with small unscored "
            f"desaturations; holding that fixed leaves {min(sd):.0f}-{max(sd):.0f}%. Most of both is not explained by these "
            f"simple measures.\n")


def main() -> None:
    old = pd.read_csv(MA / "ablation_metrics.csv")
    e0 = pd.read_csv(MA / "ablation_metrics_e15def.csv").set_index(["config", "slice"]).auc
    e5 = pd.read_csv(MA / "ablation_metrics_e15def_h5.csv").set_index(["config", "slice"]).auc
    avg = old[old.slice == "all test windows"].set_index("config").roc_auc
    cm = pd.read_csv(MA / "cohorts2" / "cohort_metrics.csv")
    q = cm[(cm.slice == STRICT) & (cm.train_h == 0)].set_index(["config", "cohort", "horizon_sec"]).auc
    rows = [("emg", "Chin muscle only"), ("resp", "Breathing (airflow, chest, abdomen)"), ("emg_resp", "Chin + breathing"),
            ("spo2", "Oxygen"), ("eeg", "Brain (EEG)"), ("ecg", "Heart (ECG)"), ("all", "All of these")]
    table = "\n".join(f"| {label} | " + " | ".join(f"{q[(c, v, h)]:.2f}" for v in ("shhs1", "shhs2") for h in (0.0, 5.0))
                      + " |" for c, label in rows)
    b2 = lambda c, h: f"{q[(c, 'shhs1', h)]:.2f} and {q[(c, 'shhs2', h)]:.2f}"
    section = f"""## Adding other signals

Small models, one per signal, on the same fair 10-second windows, trained and tested separately on each visit (three
training runs each). Quiet sleep with no recent event, scored the same way as the networks above:

| Signals | Visit 1, window ends at the event | Visit 1, 5 s before | Visit 2, at the event | Visit 2, 5 s before |
|---|---|---|---|---|
{table}

Breathing looks helpful when the window ends at the event ({b2('resp', 0.0)} on visits 1 and 2), but most of that is
the start of the event itself: a hypopnea is defined by the drop in airflow. Ending the window 5 seconds earlier brings
breathing down to {b2('resp', 5.0)}. The brain signal (EEG, {b2('eeg', 5.0)}) and oxygen ({b2('spo2', 5.0)}) keep their
score 5 seconds before the event, and taking either out of the full set lowers it on both visits; the heart signal (ECG)
is at chance. A published setup that uses 90 seconds of breathing to predict the next 30 seconds scored
{avg['wang90']:.2f} here (visit 2). That paper's "above 81% accuracy" was a different dataset and a different statistic.

"""
    rt = PROJECT_ROOT / "pipeline_outputs" / "v3_retrain"
    rm, rp = pd.read_csv(rt / "retrain_metrics.csv"), pd.read_csv(rt / "retrain_paired.csv")
    rm, rp = rm[rm.network == "efficientnet"], rp[(rp.network == "efficientnet") & (rp.reference == "orig")]
    pr = lambda v, m, t: rp[(rp.cohort == v) & (rp.model == m) & (rp.test_set == t) & (rp.comparison == STRICT)].iloc[0]
    aw = lambda v, m, t: rm[(rm.cohort == v) & (rm.model == m) & (rm.test_set == t)
                            & (rm.comparison == "all windows (plain ROC-AUC)")].auc.iloc[0]
    h1, h2, re2 = pr("shhs1", "h5", "v3h5"), pr("shhs2", "h5", "v3h5"), pr("shhs2", "h0rerun", "v3h5")
    c1, c2 = pr("shhs1", "ctx", "ctx"), pr("shhs2", "ctx", "ctx")
    allp = pd.read_csv(rt / "retrain_paired.csv")
    early5 = allp[(allp.model == "h5") & (allp.reference == "orig") & (allp.test_set == "v3h5")
                  & (allp.comparison == STRICT) & (allp.network != "rf_mu")]
    sgn = lambda x: "0.00" if round(x, 2) == 0 else f"{x:+.2f}"
    gain = lambda v: f"{sgn(early5[early5.cohort == v].change.min())} to {sgn(early5[early5.cohort == v].change.max())}"
    end_lo, end_hi = early5.auc_retrained.min(), early5.auc_retrained.max()
    n_holm = int((early5.p_holm < 0.05).sum())

    def went(r):
        a, b = f"{r.auc_original:.2f}", f"{r.auc_retrained:.2f}"
        return f"stayed at {a}" if a == b else f"went from {a} to {b}"

    checks = f"""## Further checks

Training for the warning. The networks above were trained on windows that end at the event and only tested on
earlier ones. We re-trained the chin network (EfficientNet) on windows that end 5 seconds before the event. In quiet
sleep, 5 seconds before, it {went(h1)} on visit 1 and {went(h2)} on visit 2; simply re-training the original network
moves it by about
{abs(re2.change):.2f}. Repeating this on both visits for every network (and three times for EfficientNet, and at 1 and
10 seconds): on visit 2 every image network gains a little at 5 seconds ({gain('shhs2')}), on visit 1 none does
({gain('shhs1')}), and every network ends at {end_lo:.2f} to {end_hi:.2f};
{"none of the changes survives" if n_holm == 0 else f"{n_holm} of the changes survive"} correction for multiple tests.
The chin result does not depend on how the network was trained.

Controlling for brief awakenings. We changed how normal windows are picked: each event window is now paired with a
normal window from the same sleep stage and the same recent history (for example, both just after a brief awakening).
On these matched windows the original chin network falls from {aw('shhs1', 'orig', 'v3'):.2f} to
{aw('shhs1', 'orig', 'ctx'):.2f} on visit 1 and from {aw('shhs2', 'orig', 'v3'):.2f} to {aw('shhs2', 'orig', 'ctx'):.2f}
on visit 2, and a network re-trained on them does no better in quiet sleep ({c1.auc_retrained:.2f} and
{c2.auc_retrained:.2f}, against {c1.auc_original:.2f} and {c2.auc_original:.2f}).

{source_paragraph()}
"""
    rec = ("If the goal is a real warning, the next experiment is EEG and oxygen (with breathing), tested with windows that "
           "end before the event and reported beside this hard test, not instead of it. This holds on both visits. ECG "
           "can be left out.")
    t = NOTE.read_text()
    t, n1 = re.subn(r"## Adding other signals\n\n.*?(?=## Recommendation)", section + checks, t, flags=re.S)
    t, n2 = re.subn(r"If the goal is a real warning, the next experiment is [^\n]*", rec, t)
    t, n3 = re.subn(r"In the hard case, breathing adds little[^\n]*",
                    f"In the hard case, breathing adds little once the window ends before the event, and the full set "
                    f"reaches about {b2('all', 5.0)} on visits 1 and 2, mostly from the brain signal and oxygen.", t)
    t, n4 = re.subn(r"The slides are in `pipeline_outputs/pi_feedback_oct2026/pi_update\.pptx`",
                    "The slides are in `pipeline_outputs/pi_feedback_oct2026/pi_update_corrected.pptx`", t)
    assert n1 == 1 and n2 == 1, (n1, n2, n3, n4)
    NOTE.write_text(t)
    print(f"updated {NOTE} (section {n1}, recommendation {n2}, intro {n3}, slides path {n4})")
    rows = [("emg", "Chin muscle only"), ("resp", "Breathing (airflow, chest, abdomen)"),
            ("emg_resp", "Chin + breathing"), ("all", "Those, plus oxygen, ECG, and EEG")]

    # task5_summary.md keeps its original text below a dated correction
    t5 = NOTE.parent / "task5_summary.md"
    s = t5.read_text()
    s = re.sub(r"> \*\*Correction \(2026-10-24\).*?\n\n(?=## Main comparison)", "", s, flags=re.S)
    tab = "\n".join(f"> | {label} | {e0[(c, STRICT)]:.2f} | {e5[(c, STRICT)]:.2f} |" for c, label in rows)
    corr = (
        "> **Correction (2026-10-24).** The \"quiet sleep\" column below compared quiet-sleep events against all normal "
        "windows, used a plain AUC, and left out first-of-night events, so it is not the same test as the chin-muscle "
        "networks' strictest test. Re-scored with the same definition (same saved models, no retraining; "
        "`analysis/modality_reeval.py`), and with windows ending 5 s before the event:\n>\n"
        "> | Signals | Quiet sleep, at the event | Quiet sleep, 5 s before |\n> |---|---|---|\n"
        f"{tab}\n>\n"
        "> Breathing's quiet-sleep gain is mostly the start of the event; the full set keeps a modest signal 5 s early. "
        "Files: `pipeline_outputs/modality_ablation/ablation_metrics_e15def.csv`, `ablation_metrics_e15def_h5.csv`.\n\n"
    )
    s = s.replace("## Main comparison", corr + "## Main comparison", 1)
    t5.write_text(s)
    print(f"updated {t5}")


if __name__ == "__main__":
    main()
