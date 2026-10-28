"""Add the onset-timing slide to pi_feedback_oct2026/pi_update_corrected.pptx and refresh slide 4.

Copies slide 5's title and body text boxes (so fonts and spacing match the deck), fills them
with numbers read from the result CSVs, adds the horizon-sweep figure, and inserts the slide
after slide 5. Also rewrites "Adding other signals" with both visits (E22) and adds or refreshes
"Two more checks on the chin result" (E23, E24) after the onset slide. Running it again only refreshes text.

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
    checks_slide(prs)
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
    """Slides 'Adding other signals' and 'Recommendation': both visits (E22), quiet sleep at onset and 5 s before."""
    cm = pd.read_csv(PROJECT_ROOT / "pipeline_outputs" / "modality_ablation" / "cohorts2" / "cohort_metrics.csv")
    q = cm[(cm.slice == STRICT) & (cm.train_h == 0)].set_index(["config", "cohort", "horizon_sec"]).auc
    both = lambda c, h: f"{q[(c, 'shhs1', h)]:.2f} and {q[(c, 'shhs2', h)]:.2f}"
    for s in prs.slides:
        title = s.shapes[0].text_frame.text if s.shapes[0].has_text_frame else ""
        if title.startswith("Adding other signals"):
            s.shapes[0].text_frame.paragraphs[0].runs[0].text = "Adding other signals (visits 1 and 2, quiet sleep)"
            set_paragraphs(s.shapes[1], [
                "Small models, one per signal, trained and tested on each visit. Scores are visit 1 and visit 2, quiet "
                "sleep with no recent event.",
                f"Chin only: {both('emg', 0.0)}; {both('emg', 5.0)} if the window ends 5 seconds before the event.",
                f"Breathing: {both('resp', 0.0)}, but {both('resp', 5.0)} at 5 seconds before. Most of it was the "
                "start of the event.",
                f"5 seconds before: EEG {both('eeg', 5.0)}, oxygen {both('spo2', 5.0)}, ECG {both('ecg', 5.0)} "
                "(nothing).",
                f"All signals together: {both('all', 5.0)} at 5 seconds before. Taking out EEG or oxygen lowers it "
                "on both visits.",
                "Not hidden awakenings: part of the EEG signal is slightly lighter sleep, part of the oxygen signal is "
                "oxygen varying a little more in the minute before.",
            ])
        if title.startswith("Recommendation"):
            for par in s.shapes[1].text_frame.paragraphs:
                for r in par.runs:
                    if r.text.startswith("If the goal is a real warning"):  # idempotent: matches old and new text
                        r.text = ("If the goal is a real warning, test EEG and oxygen next, with windows that end "
                                  "before the event, and keep the quiet-sleep result in the same table.")


CHECKS = "Two more checks on the chin result"


def move(r) -> str:
    a, b = f"{r.auc_original:.2f}", f"{r.auc_retrained:.2f}"
    return f"stayed at {a}" if a == b else f"{a} to {b}"


def checks_slide(prs) -> None:
    """Text slide after 'Checking the onset timing': training 5 s early (E23) and arousal matching (E24)."""
    rt = PROJECT_ROOT / "pipeline_outputs" / "v3_retrain"
    rm, rp = pd.read_csv(rt / "retrain_metrics.csv"), pd.read_csv(rt / "retrain_paired.csv")
    rm, rp = rm[rm.network == "efficientnet"], rp[(rp.network == "efficientnet") & (rp.reference == "orig")]
    pr = lambda v, m, t: rp[(rp.cohort == v) & (rp.model == m) & (rp.test_set == t) & (rp.comparison == STRICT)].iloc[0]
    aw = lambda v, m, t: rm[(rm.cohort == v) & (rm.model == m) & (rm.test_set == t)
                            & (rm.comparison == "all windows (plain ROC-AUC)")].auc.iloc[0]
    h1, h2, re2 = pr("shhs1", "h5", "v3h5"), pr("shhs2", "h5", "v3h5"), pr("shhs2", "h0rerun", "v3h5")
    c1, c2 = pr("shhs1", "ctx", "ctx"), pr("shhs2", "ctx", "ctx")
    allp = pd.read_csv(rt / "retrain_paired.csv")
    e5 = allp[(allp.model == "h5") & (allp.reference == "orig") & (allp.test_set == "v3h5") & (allp.comparison == STRICT)]
    sgn = lambda x: "0.00" if round(x, 2) == 0 else f"{x:+.2f}"
    span = lambda v: f"{sgn(e5[e5.cohort == v].change.min())} to {sgn(e5[e5.cohort == v].change.max())}"
    texts = [
        "Trained for the warning: we re-trained the chin network on windows that end 5 seconds before the event. "
        f"Quiet sleep, 5 seconds before: {move(h1)} (visit 1), {move(h2)} (visit 2). A plain re-run moves it by about "
        f"{abs(re2.change):.2f}. Every network, both visits: {span('shhs2')} (visit 2), {span('shhs1')} (visit 1).",
        "Matched for awakenings: each event window is paired with a normal window from the same sleep stage and the "
        "same recent history (for example, both just after a brief awakening).",
        f"On those matched windows the original chin network falls from {aw('shhs1', 'orig', 'v3'):.2f} to "
        f"{aw('shhs1', 'orig', 'ctx'):.2f} (visit 1) and {aw('shhs2', 'orig', 'v3'):.2f} to "
        f"{aw('shhs2', 'orig', 'ctx'):.2f} (visit 2). Re-trained on them, it does not do better in quiet sleep "
        f"({c1.auc_retrained:.2f} and {c2.auc_retrained:.2f}).",
        "Neither change finds a warning in the chin muscle.",
    ]
    existing = [sl for sl in prs.slides if sl.shapes[0].has_text_frame and sl.shapes[0].text_frame.text == CHECKS]
    if existing:
        set_paragraphs(existing[0].shapes[1], texts)
        return
    src = prs.slides[4]
    new = prs.slides.add_slide(src.slide_layout)
    for sh in list(new.shapes):
        sh._element.getparent().remove(sh._element)
    for sh in src.shapes:
        new.shapes._spTree.append(copy.deepcopy(sh._element))
    new.shapes[0].text_frame.paragraphs[0].runs[0].text = CHECKS
    set_paragraphs(new.shapes[1], texts)
    ids = prs.slides._sldIdLst
    el = ids[-1]
    ids.remove(el)
    ids.insert(6, el)  # after "Checking the onset timing" (slide 6)


if __name__ == "__main__":
    main()
