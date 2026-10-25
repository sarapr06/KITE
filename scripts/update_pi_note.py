"""Refresh the E19-based parts of pipeline_outputs/pi_feedback_oct2026/NOTE_TO_PI_corrected.md.

Rewrites the opening summary sentence on other signals, the "Adding other signals" section (E15
slice definitions, at onset and 5 s before) and the recommendation, with every number read from
pipeline_outputs/modality_ablation/ablation_metrics*.csv.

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


def main() -> None:
    old = pd.read_csv(MA / "ablation_metrics.csv")
    e0 = pd.read_csv(MA / "ablation_metrics_e15def.csv").set_index(["config", "slice"]).auc
    e5 = pd.read_csv(MA / "ablation_metrics_e15def_h5.csv").set_index(["config", "slice"]).auc
    avg = old[old.slice == "all test windows"].set_index("config").roc_auc
    sig = pd.read_csv(MA / "signals_metrics.csv")
    sig = sig[sig.slice == STRICT].set_index(["config", "horizon_sec"]).auc
    rows = [("emg", "Chin muscle only"), ("resp", "Breathing (airflow, chest, abdomen)"),
            ("emg_resp", "Chin + breathing"), ("all", "Those, plus oxygen, ECG, and EEG")]
    table = "\n".join(f"| {label} | {avg[c]:.2f} | {e0[(c, STRICT)]:.2f} | {e5[(c, STRICT)]:.2f} | {e0[(c, AROUSAL)]:.2f} |"
                      for c, label in rows)
    section = f"""## Adding other signals

On visit 2, same fair 10-second windows, a small model per signal (scored the same way as the networks above):

| Signals | Average test | Quiet sleep, no recent event | Same, window ending 5 s before the event | Just after a brief awakening |
|---|---|---|---|---|
{table}

Breathing looks helpful in quiet sleep when the window ends at the event ({e0[('resp', STRICT)]:.2f}), but most of that is
the start of the event itself: a hypopnea is defined by the drop in airflow. Ending the window 5 seconds earlier brings
breathing down to {e5[('resp', STRICT)]:.2f}, close to the chin's {e5[('emg', STRICT)]:.2f}. The full set, with oxygen,
ECG and EEG, keeps {e5[('all', STRICT)]:.2f} even 5 seconds early. Training each signal on its own (three runs each) shows
where that comes from: the brain signal (EEG) scores {sig[('eeg', 5.0)]:.2f} and oxygen {sig[('spo2', 5.0)]:.2f} in quiet
sleep 5 seconds before the event, while the heart signal (ECG) is at chance ({sig[('ecg', 5.0)]:.2f}); taking EEG or oxygen
out of the full set lowers it, taking ECG out does not. A published setup that uses 90 seconds of breathing to predict the next 30 seconds scored {avg['wang90']:.2f} here. That
paper's "above 81% accuracy" was a different dataset and a different statistic.

"""
    rec = ("If the goal is a real warning, the next experiment is EEG and oxygen (with breathing), tested with windows that "
           "end before the event and reported beside this hard test, not instead of it. ECG can be left out.")
    t = NOTE.read_text()
    t, n1 = re.subn(r"## Adding other signals\n\n.*?(?=## Recommendation)", section, t, flags=re.S)
    t, n2 = re.subn(r"If the goal is a real warning, the next experiment is [^\n]*", rec, t)
    t, n3 = re.subn(r"Adding breathing, oxygen, heart, and brain signals improves the average score, but the hard case "
                    r"stays close to chance\.",
                    f"Adding breathing, oxygen, heart, and brain signals improves the average score. In the hard case, "
                    f"breathing adds little once the window ends before the event, and the full set reaches about "
                    f"{e5[('all', STRICT)]:.2f}.", t)
    t, n4 = re.subn(r"The slides are in `pipeline_outputs/pi_feedback_oct2026/pi_update\.pptx`",
                    "The slides are in `pipeline_outputs/pi_feedback_oct2026/pi_update_corrected.pptx`", t)
    assert n1 == 1 and n2 == 1, (n1, n2, n3, n4)
    NOTE.write_text(t)
    print(f"updated {NOTE} (section {n1}, recommendation {n2}, intro {n3}, slides path {n4})")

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
