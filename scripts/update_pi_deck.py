"""Add the onset-timing slide to pi_feedback_oct2026/pi_update_corrected.pptx and refresh slide 4.

Copies slide 5's title and body text boxes (so fonts and spacing match the deck), fills them
with numbers read from the result CSVs, adds the horizon-sweep figure, and inserts the slide
after slide 5. Running it twice does nothing the second time.

    python scripts/update_pi_deck.py
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.util import Inches  # noqa: E402

from analysis.common import ANALYSIS_OUT, PROJECT_ROOT  # noqa: E402
from analysis.v3_horizon import STRICT, comparison  # noqa: E402

DECK = PROJECT_ROOT / "pipeline_outputs" / "pi_feedback_oct2026" / "pi_update_corrected.pptx"
FIG = ANALYSIS_OUT / "figures" / "results" / "fig_horizon_sweep_strict.png"
TITLE = "Checking the onset timing"


def set_paragraphs(shape, texts: list[str]) -> None:
    """Replace the shape's paragraphs with texts, cloning the first paragraph's formatting."""
    body = shape.text_frame._txBody
    paras = body.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}p")
    template = paras[0]
    for p in paras:
        body.remove(p)
    for t in texts:
        p = copy.deepcopy(template)
        runs = p.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}r")
        for r in runs[1:]:
            p.remove(r)
        runs[0].find("{http://schemas.openxmlformats.org/drawingml/2006/main}t").text = t
        body.append(p)


def main() -> None:
    c = comparison()
    cnn = c[c.model != "rf_mu"]
    sw = pd.read_csv(ANALYSIS_OUT / "tables" / "results" / "v3_horizon_sweep.csv")
    swc = sw[(sw.model != "rf_mu") & (sw.comparison == STRICT)]
    key = ["dataset", "model"]
    share = (swc[swc.horizon_sec == 1].set_index(key).change / swc[swc.horizon_sec == 10].set_index(key).change)
    s10 = swc[swc.horizon_sec == 10]
    ctx = pd.read_csv(ANALYSIS_OUT / "tables" / "results" / "v3_context_auc.csv")
    strict0 = ctx[ctx.comparison.str.startswith("strictest") & (ctx.model != "rf_mu")].auc

    prs = Presentation(DECK)
    if not any(s.shapes[0].has_text_frame and s.shapes[0].text_frame.text == TITLE for s in prs.slides):
        add_onset_slide(prs, cnn, share, s10, strict0)
    refresh_other_signals(prs)
    prs.save(DECK)
    print(DECK)


def add_onset_slide(prs, cnn, share, s10, strict0) -> None:

    # slide 4: strictest range at onset after the first-of-night fix
    body4 = prs.slides[3].shapes[1].text_frame
    for p in body4.paragraphs:
        for r in p.runs:
            if "nothing happened in the previous 2 minutes" in r.text:
                r.text = (f"If the sleep is quiet and nothing happened in the previous 2 minutes: about "
                          f"{strict0.min():.2f} to {strict0.max():.2f}.")

    src = prs.slides[4]
    new = prs.slides.add_slide(src.slide_layout)
    for sh in list(new.shapes):
        sh._element.getparent().remove(sh._element)
    for sh in src.shapes:
        new.shapes._spTree.append(copy.deepcopy(sh._element))
    title, body = new.shapes[0], new.shapes[1]
    title.text_frame.paragraphs[0].runs[0].text = TITLE
    body.height = Inches(2.6)
    set_paragraphs(body, [
        "Scorers mark each event's start by hand, so a window ending exactly there may hold its first second. We "
        "ended every test window 1 to 10 seconds earlier, with the same people and models.",
        f"Every network dropped, about half of it (median {100 * share.median():.0f}%) within the first second. Quiet "
        f"sleep, no recent event: about {cnn.strict_auc_h5.min():.2f} to {cnn.strict_auc_h5.max():.2f} at 5 seconds, "
        f"{s10.auc.min():.2f} to {s10.auc.max():.2f} at 10. The random forest barely moved.",
        "Part of the at-onset score was the event itself. The conclusion stands, a little closer to chance.",
    ])
    new.shapes.add_picture(str(FIG), Inches(1.6), Inches(4.4), height=Inches(2.95))

    ids = prs.slides._sldIdLst
    el = ids[-1]
    ids.remove(el)
    ids.insert(5, el)


def refresh_other_signals(prs) -> None:
    """Slides 'Adding other signals' and 'Recommendation': E19 with the E15 definitions, at onset and 5 s before."""
    ma = PROJECT_ROOT / "pipeline_outputs" / "modality_ablation"
    old = pd.read_csv(ma / "ablation_metrics.csv")
    avg = old[old.slice == "all test windows"].set_index("config").roc_auc
    e0 = pd.read_csv(ma / "ablation_metrics_e15def.csv").set_index(["config", "slice"]).auc
    e5 = pd.read_csv(ma / "ablation_metrics_e15def_h5.csv").set_index(["config", "slice"]).auc
    q0 = lambda c: e0[(c, STRICT)]
    q5 = lambda c: e5[(c, STRICT)]
    sig = pd.read_csv(ma / "signals_metrics.csv")
    sig = sig[sig.slice == STRICT].set_index(["config", "horizon_sec"]).auc
    for s in prs.slides:
        title = s.shapes[0].text_frame.text if s.shapes[0].has_text_frame else ""
        if title.startswith("Adding other signals"):
            set_paragraphs(s.shapes[1], [
                f"Chin only: {avg['emg']:.2f} average; quiet sleep {q0('emg'):.2f}, or {q5('emg'):.2f} if the window "
                "ends 5 seconds before the event.",
                f"Breathing (airflow, chest, abdomen): {avg['resp']:.2f}; quiet sleep {q0('resp'):.2f}, but "
                f"{q5('resp'):.2f} at 5 seconds before. Most of it was the start of the event.",
                f"Chin plus breathing: {avg['emg_resp']:.2f}; quiet sleep {q0('emg_resp'):.2f}, {q5('emg_resp'):.2f} at "
                "5 seconds before.",
                f"All of those plus oxygen, ECG, and EEG: {avg['all']:.2f}; quiet sleep {q0('all'):.2f}, still "
                f"{q5('all'):.2f} at 5 seconds before.",
                f"In quiet sleep, the signal comes from EEG ({sig[('eeg', 5.0)]:.2f} alone) and oxygen "
                f"({sig[('spo2', 5.0)]:.2f}), 5 seconds before the event. ECG adds nothing.",
            ])
        if title.startswith("Recommendation"):
            for par in s.shapes[1].text_frame.paragraphs:
                for r in par.runs:
                    if r.text.startswith("If the goal is a real warning"):  # idempotent: matches old and new text
                        r.text = ("If the goal is a real warning, test EEG and oxygen next, with windows that end "
                                  "before the event, and keep the quiet-sleep result in the same table.")


if __name__ == "__main__":
    main()
