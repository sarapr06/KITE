"""Build the chronological experiment log from output files (PI Task 1).

Numbers are read from pipeline_outputs tables at runtime.
"""
from __future__ import annotations

import csv
import statistics
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

from pipeline.config import PROJECT_ROOT  # noqa: E402

ROOT = PROJECT_ROOT
OUT = ROOT / "pipeline_outputs"
PA = OUT / "paper_analysis" / "tables"


def load(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def f3(x) -> str:
    return f"{float(x):.3f}"


def ci(row, auc="roc_auc", lo="lo", hi="hi") -> str:
    return f"{f3(row[auc])} [{f3(row[lo])}-{f3(row[hi])}]"


def pick(rows, **kw):
    for r in rows:
        if all(str(r.get(k)) == str(v) for k, v in kw.items()):
            return r
    raise KeyError(kw)


def mdate(*paths: Path) -> str:
    stamps = [p.stat().st_mtime for p in paths if p.exists()]
    if not stamps:
        return ""
    return datetime.fromtimestamp(max(stamps)).strftime("%Y-%m-%d")


def _horizon():
    """Horizon-test numbers (E20), read through analysis.v3_horizon from the result CSVs."""
    import sys

    import pandas as pd

    sys.path.insert(0, str(ROOT))
    from analysis.v3_horizon import STRICT, comparison

    c = comparison()
    cnn, rf = c[c.model != "rf_mu"], c[c.model == "rf_mu"]
    sw = pd.read_csv(PA / "results" / "v3_horizon_sweep.csv")
    swc = sw[(sw.model != "rf_mu") & (sw.comparison == STRICT)]
    names = {"shhs1": "SHHS1", "shhs2": "SHHS2", "combined": "combined"}
    rng = lambda s: f"{s.min():+.3f} to {s.max():+.3f}"
    by = lambda col: ", ".join(f"{names[d]} {rng(cnn[cnn.dataset == d][col])}" for d in names)
    lost = 1 - c.all_n_pos_h5 / c.all_n_pos_h0
    return c, cnn, rf, swc, by, rng, lost


def horizon_entry() -> dict:
    c, cnn, rf, swc, by, rng, lost = _horizon()
    s10 = swc[swc.horizon_sec == 10]
    return dict(
        id="E20",
        date=mdate(PA / "results" / "v3_horizon_sweep.csv"),
        question="Does the v3 result survive if the 10 s window ends before the scored onset (5 s; sweep 1-10 s)?",
        what=(
            "Saved v3 10 s checkpoints for all six models, no retraining. Same test patients and the same negative "
            "windows as E14. Each test positive moved from [onset-10, onset] to [onset-10-h, onset-h] "
            "(pipeline/windows_v3.py, horizon_sec=h) and kept only if it still met the v3 rules (>= 15 s event-free "
            f"before the window start, window in sleep); at h=5, {100 * lost.min():.1f}-{100 * lost.max():.1f}% of "
            "positives were dropped, not replaced. Sweep h = 1, 2, 3, 5, 10 s on the events present at every h. "
            "Horizon-0 windows were re-derived from the EDFs and matched the cache."
        ),
        evaluation=(
            "As analysis/v3_scores.py, with person-level bootstrap (B=1000; both visits of a person resampled together). "
            "Change tested with one bootstrap shared by both horizons, on each horizon's own test set and on matched "
            "events; Holm over all 108 paired tests."
        ),
        result=(
            f"At 5 s, as tested: all windows {by('d_all')}; strictest {by('d_strict')}. Same events, strictest: "
            f"{by('pc_mstrict_change')} (combined Holm p < 0.001 for every CNN); same events, all windows on SHHS1 "
            f"{rng(cnn[cnn.dataset == 'shhs1'].pc_mall_change)}. Sweep, strictest: {rng(swc[swc.horizon_sec == 1].change)} "
            f"at 1 s, {rng(s10.change)} at 10 s; CNN AUC at 10 s {s10.auc.min():.3f}-{s10.auc.max():.3f}. "
            f"RF all windows at 5 s {rng(rf.d_all)}."
        ),
        why=(
            "About half of the loss is already present one second before onset, so the last second (most likely the "
            "start of a hypopnea, whose onset is hard to time) carries part of the at-onset score; a precursor that "
            "strengthens right before onset cannot be excluded. On SHHS1 the all-windows drop is mostly which events "
            "survive the shift, not the shift itself."
        ),
        status=(
            "current. E14/E15 at-onset AUCs are a modest overestimate; the conclusion (close to chance in quiet sleep) "
            "stands."
        ),
        source=(
            "analysis/v3_horizon.py; analysis/fig_horizon.py; scripts/write_horizon5_summary.py; "
            "pipeline_outputs/paper_analysis/tables/results/v3_horizon{1,2,3,5,10}_*.csv; "
            "pipeline_outputs/paper_analysis/tables/results/v3_horizon_sweep.csv; "
            "pipeline_outputs/paper_analysis/figures/results/fig_horizon_sweep.png; "
            "pipeline_outputs/pi_feedback_oct2026/horizon5_summary.md"
        ),
    )


def horizon_learned() -> str:
    c, cnn, rf, swc, by, rng, lost = _horizon()
    s10 = swc[swc.horizon_sec == 10]
    return (
        "A window ending exactly at the hand-scored onset slightly flatters the CNNs. On the same events, ending it 5 s "
        f"earlier lowers the strictest test by {by('pc_mstrict_change')}, about half of it already at 1 s, and at 10 s "
        f"the strictest test is {s10.auc.min():.3f}-{s10.auc.max():.3f} (E20)."
    )


def eff(rows: list[dict]) -> list[dict]:
    """EfficientNet rows of the re-training tables (against the original checkpoint where paired)."""
    return [r for r in rows if r.get("network", "efficientnet") == "efficientnet" and r.get("reference", "orig") == "orig"]


def gap_entries() -> list[dict]:
    """E22-E24: both visits, training on earlier windows, arousal-matched sampling (read from the result CSVs)."""
    co = OUT / "modality_ablation" / "cohorts2"
    rt = OUT / "v3_retrain"
    S = "strictest: consolidated, no event in previous 120 s"
    A = "all windows (plain ROC-AUC)"
    cm, cp, ep = load(co / "cohort_metrics.csv"), load(co / "cohort_paired.csv"), load(co / "early_paired.csv")
    rm, rp, cc = eff(load(rt / "retrain_metrics.csv")), eff(load(rt / "retrain_paired.csv")), load(rt / "ctx_counts.csv")
    V = {"shhs1": "SHHS1", "shhs2": "SHHS2"}
    dci = lambda r: f"{float(r['change']):+.3f} [{float(r['lo']):+.3f} to {float(r['hi']):+.3f}]"
    sv = lambda c, cfg, h, th="0.0": ci(pick(cm, cohort=c, config=cfg, slice=S, horizon_sec=h, train_h=th), auc="auc")
    sig = lambda c: "; ".join(f"{lab} {sv(c, k, '0.0')} / {sv(c, k, '5.0')}" for k, lab in
                              (("eeg", "EEG"), ("spo2", "SpO2"), ("resp", "breathing"), ("emg", "chin"), ("ecg", "ECG"),
                               ("all", "full set")))
    contrib = lambda c: ", ".join(
        f"{lab} {dci(pick(cp, cohort=c, config=f'all vs all_no_{k}', slice=S, horizon_sec='5.0'))}"
        for k, lab in (("eeg", "EEG"), ("spo2", "SpO2"), ("ecg", "ECG")))
    span = max(float(r["seed_max"]) - float(r["seed_min"]) for r in cm if r.get("seed_max") and r["train_h"] == "0.0")
    nrec = {c: pick(cm, cohort=c, config="all", slice=A, horizon_sec="0.0", train_h="0.0") for c in V}
    e22 = dict(
        id="E22",
        date=mdate(co / "cohort_metrics.csv"),
        question="Do the other-signal results (E19, E21) replicate on SHHS1?",
        what=(
            "E19 and E21 configs (chin, breathing, chin+breathing, SpO2, ECG, EEG, full set, full set minus SpO2/ECG/EEG), "
            "same recipe and 3 seeds, trained and tested separately on SHHS1 and SHHS2 from one code path "
            "(analysis/modality_cohort.py). The SHHS2 windows were rebuilt and are bit-identical to the E19 cache. "
            "SHHS1 airflow is read from the second airflow channel (NEW AIR, AUX and variants) where a night has one, as "
            "in E27; the first SHHS1 run (modality_ablation/cohorts) took the channel labelled AIRFLOW, which on those "
            "nights is an unconnected input. "
            f"Test windows: SHHS1 {nrec['shhs1']['n_pos']} positives, SHHS2 {nrec['shhs2']['n_pos']}; recordings scored "
            "sleep/wake only are left out, as in v3_scores."
        ),
        evaluation=(
            "E15 strictest test (within-stage AUC, consolidated negatives, person bootstrap B=1000), windows ending at "
            "onset and positives moved 5 s earlier (same negatives). Seed-averaged scores. Drop-one contribution = "
            "AUC(full) - AUC(full without X), shared bootstrap, Holm over the file."
        ),
        result=(
            f"Strictest at onset / 5 s before. SHHS1: {sig('shhs1')}. SHHS2: {sig('shhs2')}. Contribution at 5 s, SHHS1: "
            f"{contrib('shhs1')}; SHHS2: {contrib('shhs2')}. Largest seed range {span:.3f}."
        ),
        why=(
            "The visit-2 pattern holds on visit 1: EEG and oxygen carry a quiet-sleep signal that survives a 5-s gap, "
            "breathing loses most of its advantage when the window ends before the event, chin EMG stays near 0.54, "
            "and ECG adds at most 0.005. Visit 1 scores are higher for the oxygen-containing sets. With the right SHHS1 "
            "airflow channel breathing 5 s before onset is the same on both visits; the first run was 0.02-0.04 higher "
            "for every set with airflow, all of it on the nights that had the unconnected channel, which picks up some "
            "non-breathing interference (power near 1-5 Hz) that carries pre-event information."
        ),
        status="current. Supersedes the SHHS2-only scope of E19 and E21 (their numbers are reproduced within 0.002).",
        source=(
            "analysis/modality_cohort.py; pipeline_outputs/modality_ablation/cohorts2/cohort_metrics.csv; "
            "pipeline_outputs/modality_ablation/cohorts2/cohort_paired.csv; pipeline_outputs/modality_ablation/cohorts2/<cohort>/"
        ),
    )

    early = lambda c, cfg: pick(ep, cohort=c, config=cfg, test_horizon_sec="5.0", slice=S)
    sm_early = lambda c: ", ".join(
        f"{lab} {float(early(c, k)['auc_trained_onset']):.3f} -> {float(early(c, k)['auc_trained_early']):.3f}"
        for k, lab in (("emg", "chin"), ("resp", "breathing"), ("spo2", "SpO2"), ("eeg", "EEG"), ("all", "full set")))
    rpk = lambda c, m, t, comp: pick(rp, cohort=c, model=m, test_set=t, comparison=comp)
    cnn = lambda c: (f"{float(rpk(c, 'h5', 'v3h5', S)['auc_original']):.3f} -> "
                     f"{float(rpk(c, 'h5', 'v3h5', S)['auc_retrained']):.3f} ({dci(rpk(c, 'h5', 'v3h5', S))})")
    has = lambda c, m: any(r["cohort"] == c and r["model"] == m for r in rp)
    rerun = rpk("shhs2", "h0rerun", "v3h5", S)
    e23 = dict(
        id="E23",
        date=mdate(co / "early_paired.csv", rt / "retrain_paired.csv"),
        question="Does a model trained on windows that end 5 s before onset warn better than the at-onset models?",
        what=(
            "Training and validation positives replaced by their windows ending 5 s before onset (dropped if a v3 rule "
            "fails; negatives unchanged); everything else as before. Small models (chin, breathing, SpO2, EEG, full set; "
            "3 seeds) on both visits; chin-EMG EfficientNet (v3 recipe) on both visits, plus an unchanged re-run on SHHS2 "
            "to measure how much re-training alone moves the AUC."
        ),
        evaluation=(
            "Same test windows for both models (positives 5 s before onset, v3 negatives); strictest within-stage AUC; "
            "difference trained-early minus trained-at-onset with a shared person bootstrap; Holm over each file."
        ),
        result=(
            f"Strictest 5 s before onset, trained at onset -> trained 5 s early. Small models, SHHS1: {sm_early('shhs1')}; "
            f"SHHS2: {sm_early('shhs2')}. EfficientNet: SHHS1 {cnn('shhs1') if has('shhs1', 'h5') else 'not run'}; "
            f"SHHS2 {cnn('shhs2')}. Plain re-run (SHHS2): {dci(rerun)}."
        ),
        why=(
            "Chin EMG learns the same thing whichever end point it is trained on, and SpO2 and EEG change little: their "
            "signal does not depend on the onset. Breathing and the full set gain at 5 s on SHHS1 (smaller and not "
            "significant after Holm on SHHS2), so part of breathing's early-window signal is only found when it is "
            "trained for it."
        ),
        status="current. The chin-EMG conclusion does not depend on how the model was trained.",
        source=(
            "analysis/modality_cohort.py; analysis/retrain_cnn.py; pipeline_outputs/modality_ablation/cohorts2/early_paired.csv; "
            "pipeline_outputs/v3_retrain/retrain_paired.csv; pipeline_outputs/v3_retrain/retrain_metrics.csv"
        ),
    )

    rmk = lambda c, m, t, comp: pick(rm, cohort=c, model=m, test_set=t, comparison=comp)
    AR = "arousal-preceded positives vs consolidated negatives"
    AA = "arousal-preceded positives vs arousal-preceded negatives"
    cnt = {r["cohort"]: r for r in cc}

    def ctx_res(c):
        if not has(c, "ctx"):
            return f"{V[c]}: not run"
        k = cnt[c]
        return (f"{V[c]}: matched positives {k['ctx_positives']} of {k['v3_positives']} (after an arousal "
                f"{k['ctx_pos_arousal']} vs {k['v3_pos_arousal']}). Original model, all windows, v3 test "
                f"{ci(rmk(c, 'orig', 'v3', A), auc='auc')} vs matched test {ci(rmk(c, 'orig', 'ctx', A), auc='auc')}. "
                f"Matched test, original -> arousal-matched model: strictest {dci(rpk(c, 'ctx', 'ctx', S))}, arousal vs "
                f"arousal {dci(rpk(c, 'ctx', 'ctx', AA))}; arousal-preceded vs consolidated on the v3 test "
                f"{float(rmk(c, 'orig', 'v3', AR)['auc']):.3f} -> {float(rmk(c, 'ctx', 'v3', AR)['auc']):.3f}")

    e24 = dict(
        id="E24",
        date=mdate(rt / "retrain_metrics.csv"),
        question="With arousal controlled in the sampler, does the chin EMG find a pre-event signal?",
        what=(
            "pipeline/windows_v3.py gained an optional context match: every positive is paired with a negative of the "
            "same stage and the same preceding context at the window end (arousal in the previous 20 s, wake in the "
            "previous 30 s, consolidated for 90 s, other). All windows rebuilt on both visits (seed design 'v3ctx'); "
            "EfficientNet re-trained with the v3 recipe; original and re-trained models scored on the v3 and the "
            "arousal-matched test sets."
        ),
        evaluation=(
            "Plain AUC on all windows; within-stage AUC for the context slices and within stage-and-context on the "
            "matched set; person bootstrap B=1000; paired differences against the original model, Holm over the file."
        ),
        result="; ".join(ctx_res(c) for c in V) + ".",
        why=(
            "Matching the arousal context in the test set alone lowers the original model's score, confirming that part "
            "of the v3 AUC was the arousal burst. Training without that shortcut makes the model use arousals less "
            "but does not find a better quiet-sleep signal."
        ),
        status="current. Closes the arousal-control item left open in E15.",
        source=(
            "pipeline/windows_v3.py (context option); analysis/retrain_cnn.py; pipeline_outputs/v3_retrain/retrain_metrics.csv; "
            "pipeline_outputs/v3_retrain/retrain_paired.csv; pipeline_outputs/v3_retrain/ctx_counts.csv"
        ),
    )
    return [e22, e23, e24] + extra_entries() + vetter_entries() + check_entries()


def check_learned() -> str:
    """'What we learned' item 10 (E29-E31)."""
    ec = load(OUT / "event_chance" / "event_chance.csv")
    g = lambda c, m, k: float(pick(ec, cohort=c, model=m, fa_target_per_h="10.0")[k])
    models = ("nam_v3w10", "chin_effnet", "small_emg", "small_resp", "small_spo2", "small_eeg", "small_all")
    iso = [g(c, m, "minus_chance_isolated") for c in ("shhs1", "shhs2") for m in models]
    sens = load(OUT / "vetter2" / "airflow_only_sensitivity.csv")
    shift = max(abs(float(a["auc"]) - float(b["auc"])) for a in sens for b in sens
                if a["experiment"] == b["experiment"] and a["model"] == b["model"] and a["lag_sec"] == b["lag_sec"]
                and a["test_set"] != b["test_set"])
    return (f"Over whole nights no model warns of isolated events: against blind alarms at the same rate (10 false "
            f"alarms/h) every model is between {min(iso):+.3f} and {max(iso):+.3f} on them, the chin models at the top "
            f"and EEG, oxygen, all signals and the respiratory model below chance; EEG is below chance even on all events "
            f"({g('shhs1', 'small_eeg', 'minus_chance'):+.3f}, {g('shhs2', 'small_eeg', 'minus_chance'):+.3f}) (E29). "
            "Hypopneas make up nearly all strictest-test positives and apneas show no difference that repeats (E30). On "
            "most SHHS1 nights the channel labelled AIRFLOW is an unconnected input; reading the working channel changes "
            f"E22 and E27, and the nights without one move no result by more than {shift:.3f} (E31).")


def check_entries() -> list[dict]:
    """E29-E31: event-level chance for the chin and other-signal models, event type, the SHHS1 airflow channel."""
    out = []
    S = "strictest: consolidated, no event in previous 120 s"
    V = {"shhs1": "SHHS1", "shhs2": "SHHS2"}
    med = lambda xs: float(statistics.median([float(x) for x in xs if x not in ("", "nan")]))

    ec_path = OUT / "event_chance" / "event_chance.csv"
    if ec_path.exists():
        ec = load(ec_path)
        M = (("nam_v3w10", "respiratory model"), ("chin_effnet", "chin EfficientNet"), ("small_emg", "chin small model"),
             ("small_resp", "breathing"), ("small_spo2", "SpO2"), ("small_eeg", "EEG"), ("small_all", "all signals"))
        g = lambda c, m: pick(ec, cohort=c, model=m, fa_target_per_h="10.0")
        d = lambda r, k: f"{float(r[k]):+.3f} [{float(r[k + '_lo']):+.3f} to {float(r[k + '_hi']):+.3f}]"
        res = lambda c: "; ".join(
            f"{lab} {float(g(c, m)['sensitivity']):.3f} vs {float(g(c, m)['chance_sensitivity']):.3f} "
            f"({d(g(c, m), 'minus_chance')}), isolated {float(g(c, m)['sensitivity_isolated']):.3f} vs "
            f"{float(g(c, m)['chance_sensitivity_isolated']):.3f} ({d(g(c, m), 'minus_chance_isolated')})" for m, lab in M)
        iso_max = max(float(g(c, m)["minus_chance_isolated"]) for c in V for m, _ in M)
        out.append(dict(
            id="E29",
            date=mdate(ec_path),
            question="Does any model, run over whole nights, warn of isolated events better than blind alarms at the same rate?",
            what=("E28's whole-night alarm test (1-s stride; thresholds on 150 validation nights for 2, 5 and 10 false "
                  "alarms/h; 30-s refractory; an event caught by an alarm in the 60 s before onset; chance from each night's "
                  "score track shifted against its events, 20 shifts) for the chin EfficientNet and the E22 small models "
                  "(chin, breathing, SpO2, EEG, all signals; analysis/event_chance.py), with the E27 respiratory model read "
                  "from its E28 tracks so all go through the same code. Inputs checked equal to the training path."),
            evaluation=("Sensitivity for all events and isolated events (none in the previous 120 s); model minus chance with "
                        "a night bootstrap (B=1000), real and chance counts resampled together."),
            result="Caught at 10 false alarms/h, model vs chance (model minus chance). " + " ".join(
                f"{V[c]} ({g(c, 'chin_effnet')['nights']} test nights): {res(c)}." for c in V),
            why=("Events are frequent, so blind alarms already catch a tenth to a third of them. The respiratory and oxygen "
                 "models beat that on events overall but fall below it on isolated events: they fire in event-dense "
                 "stretches. EEG, the best single signal at the window level, is below chance even overall, so its "
                 "quiet-sleep signal does not turn into well-timed alarms over a whole night. Only the chin models stay at "
                 f"or slightly above chance on isolated events (at most {iso_max:+.3f}), in line with their arousal signal "
                 "(E15, E24): an alarm on an arousal sometimes precedes the next event. No model gives a useful warning of "
                 "an event that follows a quiet stretch."),
            status="current. Extends E28 to every model; the event-level counterpart of E14-E25.",
            source=("analysis/event_chance.py; scinet/e29_job.sh; pipeline_outputs/event_chance/event_chance.csv; "
                    "pipeline_outputs/event_chance/event_chance_nights.csv; pipeline_outputs/event_chance/<model>/<cohort>/scores/"),
        ))

    et_path = OUT / "event_type" / "event_type_auc.csv"
    if et_path.exists():
        et = load(et_path)
        g = lambda c, m, h, e: pick(et, cohort=c, model=m, horizon_sec=h, events=e)
        M = (("chin_effnet", "chin EfficientNet"), ("small_emg", "chin small model"), ("small_resp", "breathing"),
             ("small_spo2", "SpO2"), ("small_eeg", "EEG"), ("small_all", "all signals"))
        res = lambda c: "; ".join(f"{lab} {ci(g(c, m, '5.0', 'hypopnea'), auc='auc')} / "
                                  f"{ci(g(c, m, '5.0', 'apnea (OA, MA)'), auc='auc')}" for m, lab in M)
        n = lambda c, e: int(g(c, "chin_effnet", "5.0", e)["n_pos"])
        share = lambda c: 100 * n(c, "hypopnea") / (n(c, "hypopnea") + n(c, "apnea (OA, MA)"))
        out.append(dict(
            id="E30",
            date=mdate(et_path),
            question="Do the strictest-test results differ between obstructive apneas and hypopneas?",
            what=("The strictest test split by the type of the positive's event, apneas (obstructive and mixed) against "
                  "hypopneas, with the same consolidated negatives, at onset and 5 s before (analysis/event_type.py). "
                  "Chin EfficientNet (v3 and v3h5 predictions) and the E22 small models (cohorts2, seed-averaged); a "
                  "positive's type is that of the scored event starting at its window end plus the gap."),
            evaluation="Within-stage AUC, person bootstrap B=1000, per type.",
            result=(f"Strictest 5 s before onset, hypopneas / apneas. " + " ".join(
                f"{V[c]} ({n(c, 'hypopnea'):,} / {n(c, 'apnea (OA, MA)'):,} positives, chin EfficientNet): {res(c)}."
                for c in V)),
            why=(f"Hypopneas are {share('shhs1'):.0f}-{share('shhs2'):.0f}% of the strictest-test positives, so every "
                 "strictest result is in effect a hypopnea result. Apneas are too few for a firm comparison (wide "
                 "intervals that overlap the hypopnea ones), and no difference repeats on both visits. Oxygen keeps its "
                 "5-s signal for apneas on SHHS1, which are scored without an oxygen criterion, so that signal is not "
                 "only the 4% desaturation rule SHHS uses to score hypopneas."),
            status="current. Robustness check for E14-E29.",
            source="analysis/event_type.py; pipeline_outputs/event_type/event_type_auc.csv",
        ))

    pk_path = OUT / "vetter2" / "airflow_picks.csv"
    if pk_path.exists():
        pk = load(pk_path)
        s1 = [r for r in pk if r["cohort"] == "shhs1"]
        cnt = lambda f: sum(1 for r in s1 if f(r))
        switched = cnt(lambda r: r["first_run_pick"] == "AIRFLOW" and r["fixed_pick"] != "AIRFLOW")
        only = [r for r in s1 if r["fixed_pick"] == "AIRFLOW"]
        only_dead = sum(1 for r in only if r["airflow_header_pm1_no_unit"] == "True")
        gained = cnt(lambda r: r["first_run_pick"] == "" and r["fixed_pick"] != "")
        ac = [r for r in load(OUT / "vetter" / "airflow_check.csv") if r["cohort"] == "shhs1"]
        dead = [r for r in ac if r["label"] == "AIRFLOW" and r["picked"] == "True"
                and any(a in r["labels"].lower() for a in ("new air", "newair", "new a/f", "aux"))]
        b2 = med(r["breath_frac"] for r in load(OUT / "vetter" / "airflow_check.csv") if r["cohort"] == "shhs2")
        alt = {}
        for r in ac:
            if r["label"] == "AIRFLOW" and r["channel"] != "AIRFLOW":
                alt.setdefault(r["channel"], []).append(r)
        alt_b = [med(x["breath_frac"] for x in v) for v in alt.values()]
        alt_t = [med(x["thor_corr"] for x in v) for v in alt.values()]
        ide = load(OUT / "vetter2" / "airflow_identify.csv")
        idm = lambda unc, k: med(r[k] for r in ide if (r["channel"] == "unconnected AIRFLOW") == unc)
        pm = load(OUT / "vetter2" / "airflow_permute.csv")
        pmv = lambda a, nights, h: float(pick(pm, model="resp", airflow=a, nights=nights, horizon_sec=h, slice=S)["auc"])
        UN, WK = "nights with the unconnected input", "nights with working airflow only"
        sens = load(OUT / "vetter2" / "airflow_only_sensitivity.csv")
        shift = max(abs(float(a["auc"]) - float(b["auc"])) for a in sens for b in sens
                    if a["experiment"] == b["experiment"] and a["model"] == b["model"] and a["lag_sec"] == b["lag_sec"]
                    and a["test_set"] != b["test_set"])
        e22o = load(OUT / "modality_ablation" / "cohorts" / "cohort_metrics.csv")
        e22n = load(OUT / "modality_ablation" / "cohorts2" / "cohort_metrics.csv")
        r22 = lambda t, cfg, h: float(pick(t, cohort="shhs1", config=cfg, slice=S, horizon_sec=h, train_h="0.0")["auc"])
        v1, v2 = load(OUT / "vetter" / "vetter_metrics.csv"), load(OUT / "vetter2" / "vetter_metrics.csv")
        r27 = lambda t: float(pick(t, cohort="shhs1", run="paper_lag15_gap_airflow", test_lag="15.0", comparison=S)["auc"])
        out.append(dict(
            id="E31",
            date=mdate(pk_path, OUT / "vetter2" / "airflow_permute.csv"),
            question="Is the SHHS1 channel labelled AIRFLOW airflow, and what did reading it do to E22 and E27?",
            what=("Every SHHS1/SHHS2 header scanned for airflow labels (analysis/airflow_check.py --phase picks); the "
                  "channels measured for breathing-band power and correlation with thorax (E27 check sample, and every "
                  "night whose only airflow label is AIRFLOW); the unconnected input compared on the same nights with "
                  "ECG, heart rate, chin EMG, SOUND, POSITION and the working airflow channel (--phase identify); the "
                  "first-run E22 models re-scored with that input shuffled across windows (--phase permute); E22 and "
                  "E27 SHHS1 re-scored without the test nights that only have that input (--phase only)."),
            evaluation="Medians over nights; strictest-test AUC as in E22 and E27.",
            result=(f"SHHS1: {switched:,} nights carry AIRFLOW next to a second airflow channel (NEW AIR, AUX and variants) "
                    f"and the first runs read AIRFLOW; {len(only)} have only AIRFLOW ({only_dead} of them with a +1 to -1 "
                    f"header range and no unit); {gained} had no channel the first order found. On the checked nights the "
                    f"AIRFLOW channel has breathing-band power {med(r['breath_frac'] for r in dead):.2f} and thorax "
                    f"correlation {med(r['thor_corr'] for r in dead):.2f}, against {min(alt_b):.2f}-{max(alt_b):.2f} and "
                    f"{min(alt_t):.2f}-{max(alt_t):.2f} for the second channel. Against the working channel on "
                    f"{len({r['record'] for r in ide})} nights: distinct values {idm(True, 'levels'):.0f} vs "
                    f"{idm(False, 'levels'):.0f}; breathing-band coherence with airflow {idm(True, 'breath_coh'):.3f} "
                    f"(working channel with thorax {idm(False, 'breath_coh'):.3f}); ECG coherence {idm(True, 'ecg_coh'):.3f} "
                    f"vs {idm(False, 'ecg_coh'):.3f}; chin-EMG correlation {idm(True, 'emg_corr'):.3f} vs "
                    f"{idm(False, 'emg_corr'):.3f}; SOUND {idm(True, 'sound_corr'):.3f} vs {idm(False, 'sound_corr'):.3f}; "
                    f"power around position changes x{idm(True, 'pos_change'):.2f} vs x{idm(False, 'pos_change'):.2f}. "
                    f"First-run E22 breathing model, strictest on its nights, as recorded -> input shuffled: onset "
                    f"{pmv('as recorded', UN, '0.0'):.3f} -> {pmv('shuffled', UN, '0.0'):.3f}, 5 s before "
                    f"{pmv('as recorded', UN, '5.0'):.3f} -> {pmv('shuffled', UN, '5.0'):.3f} (other nights "
                    f"{pmv('as recorded', WK, '5.0'):.3f} -> {pmv('shuffled', WK, '5.0'):.3f}). Fixed channel order: E22 "
                    f"SHHS1 breathing 5 s before {r22(e22o, 'resp', '5.0'):.3f} -> {r22(e22n, 'resp', '5.0'):.3f}, E27 "
                    f"airflow alone {r27(v1):.3f} -> {r27(v2):.3f}; leaving out the test nights with only the unconnected "
                    f"input moves no E22 or E27 strictest AUC by more than {shift:.3f}. SHHS2 has only AIRFLOW, a working "
                    f"channel (median breathing-band power {b2:.2f} on the checked nights)."),
            why=("On most SHHS1 nights the channel labelled AIRFLOW is an unconnected input: a near-constant trace with a "
                 "few dozen digital levels that follows neither breathing, heart, chin muscle, sound nor body position. "
                 "It still carries some pre-event information (shuffling it lowers the first-run breathing model on its "
                 "nights), which made breathing look better on SHHS1 in the first E22 run and airflow alone worse in "
                 "the first E27 run. Its source is not identified. Every reported number now reads the working channel; "
                 "the few nights without one do not move the results."),
            status="current. Data note for anyone using SHHS1 airflow; E22, E23, E27, E28 use the fixed order.",
            source=("analysis/airflow_check.py; pipeline_outputs/vetter2/airflow_picks.csv; "
                    "pipeline_outputs/vetter/airflow_check.csv; pipeline_outputs/vetter2/airflow_identify.csv; "
                    "pipeline_outputs/vetter2/airflow_permute.csv; pipeline_outputs/vetter2/airflow_only_nights.csv; "
                    "pipeline_outputs/vetter2/airflow_only_sensitivity.csv"),
        ))
    return out


def extra_entries() -> list[dict]:
    """E25 (more networks, gaps, seeds) when its tables exist, and E26 (signal source, unscored arousals)."""
    out = []
    e25 = retrain_robustness_entry()
    if e25:
        out.append(e25)
    ss = OUT / "signal_source"
    if not (ss / "conditioned_auc.csv").exists():
        return out
    fa, ca, ia = load(ss / "feature_auc.csv"), load(ss / "conditioned_auc.csv"), load(ss / "interpretable_auc.csv")
    V = {"shhs1": "SHHS1", "shhs2": "SHHS2"}
    feat = lambda c, f: ci(pick(fa, cohort=c, feature=f, horizon_sec="5.0"), auc="auc")
    cond = lambda c, m, f: pick(ca, cohort=c, model=m, condition_on=f, horizon_sec="5.0")
    left = lambda c, m, f: (f"{float(cond(c, m, f)['auc_stage']):.3f} -> {float(cond(c, m, f)['auc_stage_and_feature']):.3f}"
                            f" ({100 * float(cond(c, m, f)['share_left']):.0f}% of the margin left)")
    inter = lambda c: ci(pick(ia, cohort=c, model="all measurements (logistic, out-of-fold)", horizon_sec="5.0"), auc="auc")

    def res(c):
        return (f"{V[c]}: alone, EEG beta {feat(c, 'eeg_beta')}, EEG delta {feat(c, 'eeg_delta')}, sub-threshold arousal "
                f"index {feat(c, 'eeg_arousal_index')}, SpO2 SD over the previous 60 s {feat(c, 'spo2_sd60')}, time since "
                f"the last arousal {feat(c, 't_since_arousal')}; all measurements together {inter(c)}. EEG model within "
                f"beta quintiles {left(c, 'EEG (small model)', 'eeg_beta')}; SpO2 model within SpO2-SD quintiles "
                f"{left(c, 'SpO2 (small model)', 'spo2_sd60')}; EEG model within all measurements "
                f"{left(c, 'EEG (small model)', 'all measurements')}; chin EfficientNet within arousal-index quintiles "
                f"{left(c, 'Chin EMG EfficientNet', 'eeg_arousal_index')}")

    out.append(dict(
        id="E26",
        date=mdate(ss / "conditioned_auc.csv"),
        question="Where does the EEG and oxygen quiet-sleep signal come from, and do unscored arousals explain what is left?",
        what=(
            "Strictest-test windows of the SHHS1 and SHHS2 test recordings (onset and 5 s before). Interpretable "
            "measurements from the raw EDF and scoring: EEG relative band powers, an 8-30 Hz shift and a sub-threshold "
            "arousal index (largest 3-s 8-30 Hz power over the previous 50 s), SpO2 level, slope and 60-s variability, chin "
            "power, time since the last desaturation, respiratory event and arousal, hours since sleep onset, stage-bout "
            "length (analysis/signal_source.py)."
        ),
        evaluation=(
            "Within-stage AUC of each measurement; each model's AUC within stage x quintile of one measurement (or of an "
            "out-of-fold logistic score of all of them), paired with a shared person bootstrap (B=1000), Holm."
        ),
        result="; ".join(res(c) for c in V) + ".",
        why=(
            "The EEG signal is partly lighter sleep within the scored stage (more beta, less delta) and the oxygen signal "
            "partly SpO2 oscillation in the minute before (unscored desaturation cycles); most of each is not captured by "
            "these measurements. A sub-threshold arousal burst does not separate the classes and explains none of the chin "
            "or EEG signal."
        ),
        status="current. Closes the 'source untested' and 'scored arousals only' limitations of E21-E24, within these proxies.",
        source=(
            "analysis/signal_source.py; pipeline_outputs/signal_source/feature_auc.csv; "
            "pipeline_outputs/signal_source/conditioned_auc.csv; pipeline_outputs/signal_source/interpretable_auc.csv"
        ),
    ))
    return out


def retrain_robustness_entry() -> dict | None:
    """E25: other networks at 5 s, other gaps and extra seeds for EfficientNet (SHHS2, and SHHS1 once run)."""
    rt = OUT / "v3_retrain"
    if not (rt / "retrain_seeds.csv").exists():
        return None
    rp, sd = load(rt / "retrain_paired.csv"), load(rt / "retrain_seeds.csv")
    if not any(r["network"] != "efficientnet" for r in rp):
        return None
    S = "strictest: consolidated, no event in previous 120 s"
    NET = {"efficientnet": "EfficientNet", "mobilenet": "MobileNet", "resnet50": "ResNet-50", "vgg16": "VGG-16",
           "dcnn_scalogram": "DCNN", "rf_mu": "random forest"}
    dci = lambda r: f"{float(r['change']):+.3f} [{float(r['lo']):+.3f} to {float(r['hi']):+.3f}]"
    cohorts = [c for c in ("shhs1", "shhs2") if any(r["cohort"] == c and r["network"] != "efficientnet" for r in rp)]

    def result(c: str) -> str:
        nets = "; ".join(f"{lab} {float(r['auc_original']):.3f} -> {float(r['auc_retrained']):.3f} ({dci(r)})"
                         for n, lab in NET.items()
                         for r in [x for x in rp if x["cohort"] == c and x["network"] == n and x["model"] == "h5"
                                   and x["reference"] == "orig" and x["test_set"] == "v3h5" and x["comparison"] == S])
        seeds = lambda k: ", ".join(f"{float(r['auc']):.3f}" for r in sorted(
            (x for x in sd if x["cohort"] == c and x["network"] == "efficientnet" and x["kind"] == k
             and x["test_set"] == "v3h5"), key=lambda x: int(x["seed"]) % 42))
        avg = pick(rp, cohort=c, comparison=S, network="efficientnet", model="h5_avg", reference="h0rerun_avg",
                   test_set="v3h5")
        gaps = "; ".join(f"{h} s {float(r['auc_original']):.3f} -> {float(r['auc_retrained']):.3f} ({dci(r)})"
                         for h in (1, 10)
                         for r in [x for x in rp if x["cohort"] == c and x["network"] == "efficientnet"
                                   and x["model"] == f"h{h}" and x["reference"] == "orig" and x["test_set"] == f"v3h{h}"
                                   and x["comparison"] == S])
        n_sig = sum(1 for x in rp if x["cohort"] == c and x["model"] == "h5" and x["reference"] == "orig"
                    and x["test_set"] == "v3h5" and x["comparison"] == S and float(x["p_holm"]) < 0.05)
        return (f"{c.upper()}, strictest 5 s before, original -> re-trained 5 s early: {nets}. EfficientNet seeds "
                f"(42, 1, 2), re-run: {seeds('h0rerun')}; trained 5 s early: {seeds('h5')}; seed-averaged difference "
                f"{dci(avg)}. Other gaps: {gaps}. {n_sig} of the six 5-s differences pass Holm.")

    return dict(
        id="E25",
        date=mdate(rt / "retrain_seeds.csv"),
        question="Does E23 hold for the other networks, other gaps, repeated training runs and both visits?",
        what=(
            f"{' and '.join(c.upper() for c in cohorts)}, v3 recipe. All six chin-EMG models re-trained on windows "
            "ending 5 s before onset; EfficientNet re-trained three times (seeds 42, 1, 2) both on the v3 windows (plain "
            "re-run) and on the 5-s windows; EfficientNet re-trained on windows ending 1 s and 10 s before onset "
            "(analysis/retrain_cnn.py). SHHS1 was trained on SciNet Trillium (CPU; caches rebuilt there and identical to "
            "the Mac's, scinet/retrain_shhs1.sh)."
        ),
        evaluation=(
            "Strictest within-stage AUC on the test windows at the trained gap; re-trained minus original on the same "
            "windows, and seed-averaged 5-s runs minus seed-averaged re-runs, shared person bootstrap B=1000 per visit, "
            "Holm over the file."
        ),
        result=" ".join(result(c) for c in cohorts),
        why=(
            "On SHHS2 training on earlier windows lifts every CNN slightly (about +0.01 to +0.02, the same direction for "
            "all, none significant after Holm; the random forest does not move). On SHHS1 the lift is gone: the "
            "seed-averaged EfficientNet difference is about zero and the other networks scatter around zero (several "
            "slightly lower). Every model stays near 0.55. No reproducible pre-onset signal in the chin EMG that training "
            "for it can find."
            if "shhs1" in cohorts else
            "Training on earlier windows lifts every CNN slightly (about +0.01 to +0.03, the same direction for all, none "
            "significant after Holm; the random forest does not move) and leaves them near 0.55. At most a small learnable "
            "pre-onset signal in the chin EMG, not a warning."
        ),
        status="current. Closes the one-network, one-gap, one-run and one-visit limitations of E23.",
        source=(
            "analysis/retrain_cnn.py; scinet/retrain_shhs1.sh; pipeline_outputs/v3_retrain/retrain_paired.csv; "
            "pipeline_outputs/v3_retrain/retrain_seeds.csv; pipeline_outputs/v3_retrain/retrain_metrics.csv"
        ),
    )


def source_learned() -> str:
    """'What we learned' item 8 (E26)."""
    ss = OUT / "signal_source"
    fa, ca = load(ss / "feature_auc.csv"), load(ss / "conditioned_auc.csv")
    f = lambda c, x: float(pick(fa, cohort=c, feature=x, horizon_sec="5.0")["auc"])
    sl = lambda c, m, x: 100 * float(pick(ca, cohort=c, model=m, condition_on=x, horizon_sec="5.0")["share_left"])
    return (f"The EEG and oxygen signals are not hidden arousals. A sub-threshold EEG arousal index separates almost nothing "
            f"({f('shhs1', 'eeg_arousal_index'):.3f}, {f('shhs2', 'eeg_arousal_index'):.3f}) and holding it fixed leaves "
            f"{sl('shhs1', 'EEG (small model)', 'eeg_arousal_index'):.0f}% and "
            f"{sl('shhs2', 'EEG (small model)', 'eeg_arousal_index'):.0f}% of the EEG model's margin and "
            f"{sl('shhs1', 'Chin EMG EfficientNet', 'eeg_arousal_index'):.0f}% and "
            f"{sl('shhs2', 'Chin EMG EfficientNet', 'eeg_arousal_index'):.0f}% of the chin network's. Part of the EEG "
            f"signal is lighter sleep within the stage (beta {f('shhs1', 'eeg_beta'):.3f}, {f('shhs2', 'eeg_beta'):.3f}) and "
            f"part of the oxygen signal is SpO2 oscillation in the minute before ({f('shhs1', 'spo2_sd60'):.3f}, "
            f"{f('shhs2', 'spo2_sd60'):.3f}) (E26).")


def vetter_entries() -> list[dict]:
    """E27 (Vetter et al. 2023 respiratory NAM on SHHS) and E28 (stride of the sliding window), when their tables exist."""
    vm_path, ev_path = OUT / "vetter2" / "vetter_metrics.csv", OUT / "stride2" / "stride_events_v3w10.csv"
    if not vm_path.exists():
        return []
    vm, vw = load(vm_path), load(OUT / "vetter2" / "vetter_windows.csv")
    V = {"shhs1": "SHHS1", "shhs2": "SHHS2"}
    A, W, S = ("all windows (plain ROC-AUC)", "sleep windows, within stage",
               "strictest: consolidated, no event in previous 120 s")
    m = lambda c, r, lag, cmp: ci(pick(vm, cohort=c, run=r, test_lag=f"{float(lag):.1f}", comparison=cmp), auc="auc")
    a = lambda c, r, lag, cmp=S: float(pick(vm, cohort=c, run=r, test_lag=f"{float(lag):.1f}", comparison=cmp)["auc"])
    wake = lambda c: pick(vw, cohort=c, run="paper_lag15")
    sig = {"airflow": "airflow", "effort": "effort", "hr": "heart rate", "spo2": "SpO2"}

    def res27(c):
        lags = ", ".join(f"{lag} s {a(c, f'paper_lag{lag}', lag):.3f}" for lag in (0, 15, 30, 60, 90, 120, 150))
        alone = ", ".join(f"{lab} {a(c, f'paper_lag15_gap_{s}', 15):.3f}" for s, lab in sig.items())
        alone_v3 = ", ".join(f"{lab} {a(c, f'v3w10_gap_{s}', 5):.3f}" for s, lab in sig.items())
        return (f"{V[c]}: their design at 15 s, plain {m(c, 'paper_lag15', 15, A)}, within stage "
                f"{m(c, 'paper_lag15', 15, W)}, strictest {m(c, 'paper_lag15', 15, S)} (controls "
                f"{100 * float(wake(c)['neg_wake']):.0f}% wake, positives {100 * float(wake(c)['pos_wake']):.0f}%); "
                f"strictest by lag {lags}; one signal at 15 s, strictest: {alone}. v3 windows, strictest: 10 s at onset "
                f"{m(c, 'v3w10', 0, S)}, 5 s before {m(c, 'v3w10', 5, S)}; 30 s at onset {m(c, 'v3w30', 0, S)}, 15 s "
                f"before {m(c, 'v3w30', 15, S)}; one signal, 10 s window 5 s before: {alone_v3}")

    e27 = dict(
        id="E27",
        date=mdate(vm_path),
        question=("Does the Vetter et al. (2023) neonatal apnea model, with their preprocessing, predict apnea/hypopnea on "
                  "SHHS, and how much of it survives our tests?"),
        what=(
            "Their published code re-implemented on SHHS1 and SHHS2 (analysis/vetter_nam.py). Four of their six inputs "
            "(airflow, thoracic plus abdominal effort, heart rate, SpO2; SHHS has no PPG or PCO2), decimated to 5 Hz, "
            "z-scored per window, heart rate and SpO2 scaled to [-1, 1] over 50-240 bpm and 60-100%. Neural additive model "
            "with one small CNN per signal, BCE, AdamW lr 1e-4, batch 64, 10 epochs, last epoch kept, per-recording "
            "class-balanced sampling. Their windows (30 s ending 0-150 s before onset, controls at least 3 min from any "
            "event) and our v3 windows (10 s and 30 s, at onset and half a window before); one-signal versions of both. "
            "Three seeds averaged, v3 patient splits. Airflow is read from the second airflow channel (NEW AIR, AUX and "
            "variants) where an SHHS1 night has one: the channel labelled AIRFLOW on those nights carries no breathing "
            "(analysis/airflow_check.py); 179 SHHS1 nights have only AIRFLOW."
        ),
        evaluation=("Plain AUC, within-stage AUC on sleep windows and the strictest test, person bootstrap B=1000, on the "
                    "test recordings of each visit."),
        result="; ".join(res27(c) for c in V) + ".",
        why=(
            "Their design reproduces their headline on SHHS2, but part of it is wake: its controls are far more often "
            "wake than its positives, so the within-stage AUC is about 0.07 lower (on SHHS1 the wake gap and the drop are "
            "small). The strictest test lowers both further. Effort carries most of the signal on its own. The strictest AUC "
            "falls with lag and then levels off near 0.61-0.65 from 60 to 150 s, so far from any event it still separates "
            "event-prone stretches of the night rather than giving a warning. Their controls sit at least 3 min from any "
            "event, so their-design numbers are not comparable to v3 ones. On v3 windows the respiratory model is well "
            "above chin EMG at onset and still above it 5 s before, but drops by about 0.09-0.13 over those 5 s, so much of "
            "the onset margin is the event itself starting. A first run took the SHHS1 channel labelled AIRFLOW, which on "
            "most visit-1 nights that also carry NEW AIR or AUX is not airflow (breathing-band power 0.12 against "
            "0.86-0.96, correlation with thorax 0.11 against 0.4-0.8); with the right channel airflow alone on SHHS1 "
            "matches SHHS2, and the four-signal model moves by under 0.01 because effort carries it."
        ),
        status="current. Respiratory comparison for the chin-EMG results (E20-E26).",
        source=("analysis/vetter_nam.py; scinet/vetter_train_job.sh; pipeline_outputs/vetter2/vetter_metrics.csv; "
                "pipeline_outputs/vetter2/vetter_windows.csv; analysis/airflow_check.py; pipeline_outputs/vetter/airflow_check.csv"),
    )
    if not ev_path.exists():
        return [e27]
    ev = load(ev_path)
    ch_path = OUT / "stride2" / "stride_chance_v3w10.csv"
    ch = load(ch_path) if ch_path.exists() else []
    tm = [r for r in load(OUT / "stride2" / "stride_timing_v3w10_shhs2.csv") if r["threads"] == "1"]
    e = lambda c, st, fa=10: pick(ev, cohort=c, stride_sec=str(float(st)), fa_target_per_h=str(float(fa)))
    cost = lambda st: sum(float(r["sec_per_hour"]) for r in tm if float(r["stride_sec"]) == st) / \
        sum(1 for r in tm if float(r["stride_sec"]) == st)
    lat = sum(float(r["latency_ms_one_window"]) for r in tm) / len(tm)
    cn_path = OUT / "stride2" / "stride_timing_chin_shhs2.csv"
    cn = [r for r in load(cn_path) if r["threads"] == "1"] if cn_path.exists() else []
    ccost = lambda st: sum(float(r["sec_per_hour"]) for r in cn if float(r["stride_sec"]) == st) / \
        sum(1 for r in cn if float(r["stride_sec"]) == st)
    chin = (f" Chin EfficientNet-B0 (one model, 64x64 spectrogram): {ccost(0.1):.1f} s per hour at 0.1 s, "
            f"{ccost(1):.2f} s at 1 s, {ccost(10):.2f} s at 10 s; one window "
            f"{sum(float(r['latency_ms_one_window']) for r in cn) / len(cn):.1f} ms.") if cn else ""

    def res28(c):
        sens = ", ".join(f"{st:g} s {float(e(c, st)['sensitivity']):.3f}" for st in (0.1, 0.5, 1, 2, 5, 10))
        return (f"{V[c]} ({e(c, 1)['test_nights']} test nights, {int(e(c, 1)['events']):,} events): sensitivity at 10 "
                f"false alarms/h by stride {sens}; isolated events {float(e(c, 0.1)['sensitivity_isolated']):.3f} at "
                f"0.1 s, {float(e(c, 10)['sensitivity_isolated']):.3f} at 10 s; at 2 false alarms/h "
                f"{float(e(c, 0.1, 2)['sensitivity']):.3f} at 0.1 s and {float(e(c, 10, 2)['sensitivity']):.3f} at 10 s; "
                f"median lead {float(e(c, 1)['median_lead_sec']):.0f} s" + (f"; {chance28(c)}" if ch else ""))

    def chance28(c):
        g = lambda st, k: pick(ch, cohort=c, stride_sec=str(float(st)), fa_target_per_h="10.0")[k]
        x = lambda st, k, lo, hi: f"{float(g(st, k)):.3f} [{float(g(st, lo)):.3f}-{float(g(st, hi)):.3f}]"
        lift = ", ".join(f"{st:g} s {float(g(st, 'sensitivity')) - float(g(st, 'chance_sensitivity')):+.3f}"
                         for st in (0.1, 1, 10))
        return (f"chance (shifted tracks, 10 false alarms/h, 1 s): all events "
                f"{x(1, 'chance_sensitivity', 'chance_lo', 'chance_hi')} against {float(g(1, 'sensitivity')):.3f}, "
                f"isolated {x(1, 'chance_sensitivity_isolated', 'chance_isolated_lo', 'chance_isolated_hi')} against "
                f"{float(g(1, 'sensitivity_isolated')):.3f}; model minus chance by stride {lift}")

    e28 = dict(
        id="E28",
        date=mdate(ev_path),
        question="How often does the sliding 10-s window need to move: does a finer stride catch more events, and what does it cost?",
        what=(
            "The E27 respiratory model on 10-s v3 windows (three seeds averaged) scored over whole nights every 0.1 s on "
            "every test night and 150 validation nights per visit, then read at strides of 0.1, 0.25, 0.5, 1, 2, 5 and 10 s "
            "(analysis/stride_sweep.py). An alarm is an upward threshold crossing with a 30-s refractory period; an event "
            "counts as caught by an alarm in the 60 s before its onset. Chance level: each test night's score track "
            "shifted circularly against its own events (at least 10 min, 20 random shifts), so the alarms keep their "
            "number and clustering but not their timing. Run time measured on 3 whole nights, 1 and 4 CPU threads, for "
            "the respiratory model and for the chin EfficientNet (timed on 2,000 windows per stride and scaled; its "
            "batched input checked equal to the training path)."
        ),
        evaluation=("Threshold set on the validation nights for 2, 5 and 10 false alarms per hour, applied to the test "
                    "nights; sensitivity for all and for isolated events (none in the previous 120 s), median lead time; "
                    "the same thresholds on the shifted tracks (mean and 2.5-97.5% range over shifts)."),
        result=("; ".join(res28(c) for c in V) + f". Compute on 1 thread, 3 models: {cost(0.1):.2f} s per hour of "
                f"recording at 0.1 s, {cost(1):.2f} s at 1 s, {cost(10):.3f} s at 10 s; one window {lat:.1f} ms." + chin),
        why=(
            "Consecutive windows at sub-second strides share almost all their samples, so the score barely changes "
            "between them and the same alarms fire: sensitivity is flat from 0.1 s to 2 s and only 1.5-3 points lower at "
            "10 s. Cost grows with the number of windows, ten-fold per ten-fold finer stride. A 1-s stride keeps the 0.1-s "
            "detection at a tenth of the cost; for this small model even 0.1 s is cheap. The chin EfficientNet costs about "
            "six times as much as the three respiratory models together but stays far inside real time (a few ms per window against a 100-ms budget at "
            "0.1 s). Events are frequent, so blind "
            "alarms at the same rate already catch about a quarter to a third of them. The model adds 0.13-0.16 on top "
            "of that for events overall (the lift too is flat down to 2 s), but on isolated events it is below chance: "
            "its alarms bunch up in event-dense stretches of the night and come less often than blind ones before an "
            "event that follows a quiet stretch. It knows when events cluster, not when the next one is coming."
        ),
        status="current. Detection is for the respiratory model; run time for it and the chin EfficientNet.",
        source=("analysis/stride_sweep.py; pipeline_outputs/stride2/stride_events_v3w10.csv; "
                "pipeline_outputs/stride2/stride_chance_v3w10.csv; pipeline_outputs/stride2/stride_timing_v3w10_shhs2.csv; "
                "pipeline_outputs/stride2/stride_timing_chin_shhs2.csv"),
    )
    return [e27, e28]


def vetter_learned() -> str:
    """'What we learned' item 9 (E27, E28)."""
    vm = load(OUT / "vetter2" / "vetter_metrics.csv")
    cm = load(OUT / "modality_ablation" / "cohorts2" / "cohort_metrics.csv")
    S = "strictest: consolidated, no event in previous 120 s"
    a = lambda c, r, lag, cmp=S: float(pick(vm, cohort=c, run=r, test_lag=f"{float(lag):.1f}", comparison=cmp)["auc"])
    emg = lambda c: float(pick(cm, cohort=c, config="emg", slice=S, horizon_sec="5.0", train_h="0.0")["auc"])
    out = (f"A respiratory model built the way Vetter et al. (2023) built theirs reaches their headline on SHHS2 "
           f"({a('shhs2', 'paper_lag15', 15, 'all windows (plain ROC-AUC)'):.3f} plain), but "
           f"{a('shhs1', 'paper_lag15', 15):.3f} and {a('shhs2', 'paper_lag15', 15):.3f} on the strictest test. On v3 "
           f"windows ending 5 s before onset it gives {a('shhs1', 'v3w10', 5):.3f} and {a('shhs2', 'v3w10', 5):.3f}, "
           f"against {emg('shhs1'):.3f} and {emg('shhs2'):.3f} for chin EMG; effort carries most of it (E27).")
    ev_path = OUT / "stride2" / "stride_events_v3w10.csv"
    if ev_path.exists():
        ev = load(ev_path)
        s = lambda c, st: float(pick(ev, cohort=c, stride_sec=str(float(st)), fa_target_per_h="10.0")["sensitivity"])
        out += (f" Moving the window every 1 s instead of every 0.1 s gives the same alarms (sensitivity at 10 false "
                f"alarms/h {s('shhs1', 0.1):.3f} vs {s('shhs1', 1):.3f}, {s('shhs2', 0.1):.3f} vs {s('shhs2', 1):.3f}) at a "
                f"tenth of the compute (E28).")
    ch_path = OUT / "stride2" / "stride_chance_v3w10.csv"
    if ch_path.exists():
        ch = load(ch_path)
        g = lambda c, k: float(pick(ch, cohort=c, stride_sec="1.0", fa_target_per_h="10.0")[k])
        out += (f" Against blind alarms at the same rate it gains on events overall ({g('shhs1', 'sensitivity'):.3f} vs "
                f"{g('shhs1', 'chance_sensitivity'):.3f}, {g('shhs2', 'sensitivity'):.3f} vs "
                f"{g('shhs2', 'chance_sensitivity'):.3f}) but is below chance on isolated ones "
                f"({g('shhs1', 'sensitivity_isolated'):.3f} vs {g('shhs1', 'chance_sensitivity_isolated'):.3f}, "
                f"{g('shhs2', 'sensitivity_isolated'):.3f} vs {g('shhs2', 'chance_sensitivity_isolated'):.3f}): it finds "
                f"event-dense stretches, not the next event.")
    return out


def gap_learned() -> str:
    """'What we learned' item 7 (E22-E24), from the result CSVs."""
    rt = OUT / "v3_retrain"
    cm = load(OUT / "modality_ablation" / "cohorts2" / "cohort_metrics.csv")
    rp, rm = eff(load(rt / "retrain_paired.csv")), eff(load(rt / "retrain_metrics.csv"))
    S = "strictest: consolidated, no event in previous 120 s"
    A = "all windows (plain ROC-AUC)"
    q = lambda c, cfg: float(pick(cm, cohort=c, config=cfg, slice=S, horizon_sec="5.0", train_h="0.0")["auc"])
    e = lambda c, m: pick(rp, cohort=c, model=m, test_set="v3h5", comparison=S)
    x = lambda c, m: pick(rp, cohort=c, model=m, test_set="ctx", comparison=S)
    o = lambda c, t: float(pick(rm, cohort=c, model="orig", test_set=t, comparison=A)["auc"])
    return (f"The loose ends do not change this. On both visits EEG ({q('shhs1', 'eeg'):.3f}, {q('shhs2', 'eeg'):.3f}) and SpO2 "
            f"({q('shhs1', 'spo2'):.3f}, {q('shhs2', 'spo2'):.3f}) keep a quiet-sleep signal 5 s before onset while chin EMG "
            f"stays at {q('shhs1', 'emg'):.3f} and {q('shhs2', 'emg'):.3f} (E22). Training the chin EfficientNet on windows "
            f"that end 5 s early gives {float(e('shhs1', 'h5')['auc_retrained']):.3f} and "
            f"{float(e('shhs2', 'h5')['auc_retrained']):.3f} at 5 s (E23). Matching arousal context in the sampler lowers the "
            f"original model from {o('shhs1', 'v3'):.3f} to {o('shhs1', 'ctx'):.3f} (SHHS1) and {o('shhs2', 'v3'):.3f} to "
            f"{o('shhs2', 'ctx'):.3f} (SHHS2) on all windows, and re-training on matched windows gives "
            f"{float(x('shhs1', 'ctx')['auc_retrained']):.3f} and {float(x('shhs2', 'ctx')['auc_retrained']):.3f} on the "
            f"strictest test (E24).")


def main() -> None:
    all_res = load(OUT / "emg_chin" / "all_results.csv")
    v2_60 = load(OUT / "comparison_readable.csv")
    bas = load(PA / "results" / "baselines_negative_control.csv")
    stage = load(PA / "results" / "stage_controlled_auc.csv")
    v3m = load(PA / "results" / "v3_metrics.csv")
    v3c = load(PA / "results" / "v3_context_auc.csv")
    ctx = load(PA / "results" / "context_stage_matched_auc.csv")
    mix = load(PA / "results" / "stage_mix_v2_windows.csv")
    trend = load(PA / "physiology" / "table_pre_event_trend.csv")
    isol = load(PA / "physiology" / "table_isolated_events_by_context.csv")
    meta = load(PA / "patients" / "table_meta_analysis_pre_event_effect.csv")
    icc = load(PA / "patients" / "table_test_retest.csv")
    pair = load(PA / "results" / "pairwise_cnn_auc_differences.csv")

    def roc(ds, win, arch):
        r = pick(all_res, dataset=ds, window_sec=str(win), architecture=arch)
        return f3(r["roc_auc"])

    def best_v2(ds, win, metric="pr_auc_norm"):
        group = [
            r
            for r in all_res
            if r["dataset"] == ds
            and r["window_sec"] == str(win)
            and "SVM" not in r["architecture"]
        ]
        return max(group, key=lambda r: float(r[metric]))

    sh2_10 = best_v2("shhs2", 10)
    sh1_10 = best_v2("shhs1", 10)
    sh2_20 = best_v2("shhs2", 20)
    sh2_60_row = next(r for r in v2_60 if r["Architecture"] == "VGG-16")

    sc_s2 = pick(
        stage,
        dataset="shhs2",
        window="10.0",
        model="mobilenet",
        scenario="5 stage-matched (N1/N2/N3/REM)",
    )
    sc_s2_orig = pick(
        stage,
        dataset="shhs2",
        window="10.0",
        model="mobilenet",
        scenario="1 original cached negatives",
    )
    sc_s1 = pick(
        stage,
        dataset="shhs1",
        window="10.0",
        model="efficientnet",
        scenario="5 stage-matched (N1/N2/N3/REM)",
    )
    sc_s1_orig = pick(
        stage,
        dataset="shhs1",
        window="10.0",
        model="efficientnet",
        scenario="1 original cached negatives",
    )

    v3_s1 = pick(v3m, dataset="shhs1", window="10.0", model="mobilenet")
    v3_s2 = pick(v3m, dataset="shhs2", window="10.0", model="mobilenet")
    v3_rf_s2 = pick(v3m, dataset="shhs2", window="10.0", model="rf_mu")
    cnns_10 = [r for r in v3m if r["window"] == "10.0" and r["model"] != "rf_mu"]
    cnn_lo = min(float(r["roc_auc"]) for r in cnns_10)
    cnn_hi = max(float(r["roc_auc"]) for r in cnns_10)
    strict_cnn = [float(r["auc"]) for r in v3c
                  if r["comparison"].startswith("strictest") and r["model"] != "rf_mu"]
    strict_lo, strict_hi = min(strict_cnn), max(strict_cnn)
    arousal_cnn = [float(r["auc"]) for r in v3c
                   if r["comparison"].startswith("arousal-preceded") and r["model"] != "rf_mu"]
    rf_10 = [r for r in v3m if r["model"] == "rf_mu"]
    rf_lo = min(float(r["roc_auc"]) for r in rf_10)
    rf_hi = max(float(r["roc_auc"]) for r in rf_10)

    v3_strict_s1 = pick(
        v3c,
        dataset="shhs1",
        window="10.0",
        model="efficientnet",
        comparison="strictest: consolidated, no event in previous 120 s",
    )
    v3_ar_s1 = pick(
        v3c,
        dataset="shhs1",
        window="10.0",
        model="efficientnet",
        comparison="arousal-preceded positives vs consolidated negatives",
    )
    v3_share_s1 = pick(
        v3c,
        dataset="shhs1",
        window="10.0",
        model="efficientnet",
        comparison="share of positives after an arousal",
    )
    v3_strict_s2 = pick(
        v3c,
        dataset="shhs2",
        window="10.0",
        model="mobilenet",
        comparison="strictest: consolidated, no event in previous 120 s",
    )
    v3_ar_s2 = pick(
        v3c,
        dataset="shhs2",
        window="10.0",
        model="mobilenet",
        comparison="arousal-preceded positives vs consolidated negatives",
    )
    v3_share_s2 = pick(
        v3c,
        dataset="shhs2",
        window="10.0",
        model="mobilenet",
        comparison="share of positives after an arousal",
    )

    stage_s1 = pick(bas, cohort="shhs1", model="stage only")
    stage_s2 = pick(bas, cohort="shhs2", model="stage only")
    rms_s1 = pick(bas, cohort="shhs1", model="RMS only")
    feat_s1 = pick(bas, cohort="shhs1", model="sEMG features")
    pos_s1 = pick(mix, cohort="shhs1", cls="Positives (pre-event)")
    neg_w = pick(mix, cohort="shhs1", cls="Negatives (event-free)")
    neg_w2 = pick(mix, cohort="shhs2", cls="Negatives (event-free)")

    cons = next(r for r in isol if r["Context before isolated event"].startswith("Consolidated"))
    arou = next(r for r in isol if r["Context before isolated event"].startswith("Arousal in previous"))
    iso_s1 = next(r for r in trend if r["Cohort"] == "SHHS1" and r["Events"].startswith("Isolated"))
    meta_n2 = next(
        r for r in meta if r["cohort"] == "SHHS1" and r["stage"] == "N2" and r["severity"] == ""
    )
    icc_shift = next(r for r in icc if "Pre-event shift" in r["variable"])
    icc_ahi = next(r for r in icc if r["variable"].startswith("AHI"))

    ctx_ar = pick(
        ctx,
        dataset="shhs1",
        window="10.0",
        model="efficientnet",
        comparison="arousal-preceded vs consolidated",
    )
    ctx_iso = pick(
        ctx,
        dataset="shhs1",
        window="10.0",
        model="efficientnet",
        comparison="isolated consolidated vs consolidated",
    )

    rows_out: list[dict] = []

    def add(**kw):
        rows_out.append(kw)

    add(
        id="E01",
        date=mdate(OUT / "comparison_readable.csv"),
        question="Can published chin-EMG architectures detect the 60 s before apnea/hypopnea on SHHS2?",
        what=(
            "SHHS2; 60 s; v2 sampling (all positives, at most 20 negatives/patient); "
            "EfficientNet, MobileNet, VGG-16, ResNet-50, DCNN, RF MU-proxy. SVM was fit on SHHS2 only (E03)."
        ),
        evaluation=(
            "Patient-level split. Threshold set on the test labels for 90% sensitivity. "
            "ROC-AUC and PR-AUC reported alongside accuracy."
        ),
        result=(
            f"Best by the then-used ranking: VGG-16 PR-AUC {sh2_60_row['PR-AUC']}, "
            f"ROC-AUC {sh2_60_row['ROC-AUC']}, specificity {sh2_60_row['Specificity']} "
            f"at sensitivity {sh2_60_row['Sensitivity']} (n={sh2_60_row['Test Windows (N)']})."
        ),
        why=(
            "The operating point was tuned on the test set, so sensitivity, specificity, accuracy, and F2 "
            "are optimistic. ROC-AUC is not moved by that threshold, but the negatives are wake-heavy and "
            "partly post-event, so the AUC is not a pure pre-apnea signal."
        ),
        status=(
            "bug-affected. Threshold metrics are superseded by the corrected re-score in "
            "pi_packet_corrected. ROC-AUC remains stage-confounded (E04-E06)."
        ),
        source=(
            "pipeline/train.py; pipeline/evaluate.py; "
            "pipeline_outputs/comparison_readable.csv; "
            "pipeline_outputs/pi_packet_corrected/README_ERRATA.md"
        ),
    )
    add(
        id="E02",
        date=mdate(OUT / "emg_chin" / "all_results.csv"),
        question="Does a shorter pre-apnea window (5-20 s) beat 60 s, on SHHS1, SHHS2, and pooled?",
        what=(
            "SHHS1, SHHS2, and pooled; windows 5/10/15/20/60 s; v2 sampling; "
            "same chin-EMG model set (SVM only on SHHS2)."
        ),
        evaluation=(
            "Patient-level splits per cohort. Same test-set 90% sensitivity threshold. "
            "Models ranked by chance-adjusted PR-AUC."
        ),
        result=(
            f"10 s ROC-AUC: SHHS1 {sh1_10['architecture']} {roc('shhs1', 10, sh1_10['architecture'])}; "
            f"SHHS2 {sh2_10['architecture']} {roc('shhs2', 10, sh2_10['architecture'])}. "
            f"Best adjusted PR-AUC on SHHS2 is {sh2_20['architecture']} at 20 s "
            f"({f3(sh2_20['pr_auc_norm'])})."
        ),
        why=(
            "Shorter windows look better on raw PR-AUC largely because the test set is more positive "
            "(chance baseline about 0.83-0.89 at 5-10 s versus about 0.57 at 60 s). "
            "Adjusted PR-AUC still favors mid windows on SHHS2, but that ranking is not stage-controlled."
        ),
        status=(
            "bug-affected (test-set threshold, hash() negatives, stage imbalance, dropped positives). "
            "Heatmap of these runs: pi_packet_corrected/figures/fig_auc_heatmap.png. Corrected design is E14."
        ),
        source=(
            "pipeline_outputs/emg_chin/all_results.csv; "
            "pipeline_outputs/comparison_by_window.csv; "
            "pipeline_outputs/fig_emg_accuracy_by_window.png"
        ),
    )
    add(
        id="E03",
        date=mdate(OUT / "svm_mu" / "report.json"),
        question="Does the Rehman-style RBF SVM add anything over the random forest on the same MU-proxy features?",
        what="SHHS2 only; 5/10/15/20/60 s; v2; svm_mu versus rf_mu. Features are SEMG proxies, not motor-unit decomposition.",
        evaluation="Same patient split and test-tuned 90% sensitivity threshold as E02.",
        result=(
            "At 60 s, SVM PR-AUC 0.749 versus RF PR-AUC 0.749 (delta -0.001). "
            "At 5-20 s, SVM stays within about +0.01 raw PR-AUC of RF."
        ),
        why=(
            "Same features and nearly the same ranking. SHHS2 60 s SVM training took about 59 minutes "
            "(16:56 to 17:55 on 2026-07-26). Not repeated on SHHS1 or the pooled set."
        ),
        status=(
            "bug-affected (same v2 evaluation). Decision stands: keep RF and leave SVM out of the main table. "
            "Separate sheet: pipeline_outputs/pi_packet/SVM_SHHS2_only_justification.csv."
        ),
        source=(
            "pipeline_outputs/svm_mu/report.json; "
            "pipeline_outputs/w5s/svm_mu/report.json; "
            "pipeline_outputs/w10s/svm_mu/report.json; "
            "pipeline_outputs/w15s/svm_mu/report.json; "
            "pipeline_outputs/w20s/svm_mu/report.json; "
            "pipeline_outputs/pi_packet/SVM_SHHS2_only_justification.csv"
        ),
    )
    add(
        id="E04",
        date=mdate(PA / "results" / "stage_mix_v2_windows.csv"),
        question="Are v2 positives and negatives in the same sleep stages?",
        what="Stage labels of the cached v2 windows, SHHS1 and SHHS2.",
        evaluation="Descriptive mix of W/N1/N2/N3/REM. Not a trained model.",
        result=(
            f"SHHS1 negatives {float(neg_w['W']):.1f}% wake versus positives "
            f"{float(pos_s1['W']):.1f}% wake and {float(pos_s1['REM']):.1f}% REM. "
            f"SHHS2 negatives {float(neg_w2['W']):.1f}% wake."
        ),
        why=(
            "Event-free windows were allowed in wake and were N3-heavy; pre-event windows are REM-heavy. "
            "A stage classifier can separate the classes without any pre-apnea physiology."
        ),
        status="current diagnosis of the v2 design. Motivates E05 and the v3 sampler.",
        source="analysis/eval_models.py; pipeline_outputs/paper_analysis/tables/results/stage_mix_v2_windows.csv",
    )
    add(
        id="E05",
        date=mdate(PA / "results" / "baselines_negative_control.csv"),
        question="How much of the v2 AUC is just sleep stage, RMS, or sEMG features?",
        what=(
            "Logistic regression on the 10 s v2 windows: stage only, RMS only, 33 sEMG features, "
            "and features plus stage. SHHS1 and SHHS2."
        ),
        evaluation="Fit on validation patients, tested on held-out patients. Patient-bootstrap 95% CI. Stage-matched AUC also reported.",
        result=(
            f"Stage only: SHHS1 {ci(stage_s1)}, SHHS2 {ci(stage_s2)}. "
            f"Best chin-EMG CNN on the same cached negatives is lower "
            f"(SHHS1 EfficientNet {ci(sc_s1_orig, auc='auc')}; SHHS2 MobileNet {ci(sc_s2_orig, auc='auc')}). "
            f"RMS only on SHHS1 {ci(rms_s1)}; sEMG features on SHHS1 {ci(feat_s1)}. "
            "Stage-matched AUC of the stage-only model is 0.500 by construction."
        ),
        why="Under v2 sampling the label is largely which stage the window came from. EMG features add less than stage.",
        status="current negative control. The stage-matched model result is E14.",
        source=(
            "analysis/baselines.py; "
            "pipeline_outputs/paper_analysis/tables/results/baselines_negative_control.csv; "
            "pipeline_outputs/pi_packet_corrected/baselines_negative_control.csv"
        ),
    )
    add(
        id="E06",
        date=mdate(PA / "results" / "stage_controlled_auc.csv"),
        question="What is v2 CNN AUC if negatives are sleep-only or stage-matched?",
        what=(
            "Same v2 checkpoints, 10 s, rescored on reproduced negatives: original cache, protocol replay, "
            "wake-only, sleep-only, stage-matched, and stage-matched with v3-like positives."
        ),
        evaluation="Patient-level bootstrap CI. Models not retrained.",
        result=(
            f"SHHS2 MobileNetV2: cached {ci(sc_s2_orig, auc='auc')} to stage-matched {ci(sc_s2, auc='auc')}. "
            f"SHHS1 EfficientNet-B0: cached {ci(sc_s1_orig, auc='auc')} to stage-matched {ci(sc_s1, auc='auc')}."
        ),
        why="Most of the v2 AUC was the wake/REM imbalance. Matching stage drops AUC to about 0.59-0.63 before any retrain.",
        status="current re-score of v2 weights. Primary result after retraining is E14.",
        source=(
            "analysis/infer_eval_stage.py; analysis/eval_models.py; "
            "pipeline_outputs/paper_analysis/tables/results/stage_controlled_auc.csv"
        ),
    )
    add(
        id="E07",
        date=mdate(PA / "results" / "context_stage_matched_auc.csv"),
        question="Among stage-matched windows, is the v2 score driven by arousals or by quiet sleep?",
        what="v2 models, 10 s, stage-matched sleep negatives, positives split by pre-event context.",
        evaluation="Patient-bootstrap AUC.",
        result=(
            f"SHHS1 EfficientNet, arousal-preceded vs consolidated: {ci(ctx_ar, auc='auc')}. "
            f"Isolated consolidated vs consolidated: {ci(ctx_iso, auc='auc')}."
        ),
        why="The remaining separation is mostly windows that follow an arousal. Isolated events in consolidated sleep are close to chance.",
        status="current. Repeated on the v3 test set in E15.",
        source="analysis/context_auc.py; pipeline_outputs/paper_analysis/tables/results/context_stage_matched_auc.csv",
    )
    add(
        id="E08",
        date=mdate(PA / "physiology" / "table_isolated_events_by_context.csv"),
        question="Is there a chin-EMG rise in the 90 s before an isolated respiratory event?",
        what="Event-locked RMS on isolated events, split by arousal, wake, consolidated sleep, and late arousal-or-wake.",
        evaluation="Wilcoxon on the within-patient median change, Holm-adjusted.",
        result=(
            f"Consolidated sleep ({cons['Share of isolated events (%)']}% of isolated events): "
            f"level in the last 10 s {cons['Level -10..0 s (dB)']} dB, change versus -90..-60 s "
            f"{cons['Change -10..0 vs -90..-60 (median dB)']} dB ({cons['95% CI']}). "
            f"Arousal in the previous 20 s ({arou['Share of isolated events (%)']}%): "
            f"level {arou['Level -10..0 s (dB)']} dB, change {arou['Change -10..0 vs -90..-60 (median dB)']} dB "
            f"({arou['95% CI']})."
        ),
        why="In consolidated sleep the chin EMG before an event looks like event-free sleep. The rise is the arousal or wake burst.",
        status="current physiology result.",
        source=(
            "analysis/fig_physiology.py; analysis/pre_event_context.py; "
            "pipeline_outputs/paper_analysis/tables/physiology/table_isolated_events_by_context.csv"
        ),
    )
    add(
        id="E09",
        date=mdate(PA / "physiology" / "table_pre_event_trend.csv"),
        question="How large is the pre-event EMG change for isolated events versus events still in the previous-event tail?",
        what="SHHS1 and SHHS2; RMS change from -90..-60 s to -10..0 s, by isolation rule and event type.",
        evaluation="Patient-level medians, Wilcoxon, Holm.",
        result=(
            f"SHHS1 isolated events (no event in the previous 120 s): change "
            f"{iso_s1['Change -10..0 vs -90..-60 (median dB)']} dB ({iso_s1['95% CI']}), "
            f"{iso_s1['Patients rising (%)']}% of patients rising."
        ),
        why="A +0.08 dB shift is negligible next to the multi-dB arousal-related changes in E08. It is detectable because the patient count is in the thousands.",
        status="current.",
        source="pipeline_outputs/paper_analysis/tables/physiology/table_pre_event_trend.csv",
    )
    add(
        id="E10",
        date=mdate(PA / "patients" / "table_meta_analysis_pre_event_effect.csv"),
        question="Is the pre-event EMG effect the same across patients?",
        what="Random-effects meta-analysis of the per-patient stage-matched pre-event effect, by cohort, stage, and AHI severity.",
        evaluation="DerSimonian-Laird; tau, I-squared, 95% prediction interval.",
        result=(
            f"SHHS1 N2, all severities: pooled {f3(meta_n2['pooled_dB'])} dB "
            f"[{f3(meta_n2['ci_lo'])} to {f3(meta_n2['ci_hi'])}], "
            f"I-squared {float(meta_n2['I2_pct']):.1f}%, "
            f"prediction interval {f3(meta_n2['PI_lo'])} to {f3(meta_n2['PI_hi'])} dB "
            f"({meta_n2['patients']} patients)."
        ),
        why="The mean is positive, but patients disagree (I-squared about 84%, prediction interval crosses zero). There is no single pre-event pattern.",
        status="current.",
        source="analysis/fig_patients.py; pipeline_outputs/paper_analysis/tables/patients/table_meta_analysis_pre_event_effect.csv",
    )
    add(
        id="E11",
        date=mdate(PA / "patients" / "table_test_retest.csv"),
        question="Does a patient's pre-event EMG shift repeat from SHHS1 to SHHS2?",
        what="Paired visits; AHI, event-free RMS, pre-event shift, and post-event level.",
        evaluation="Spearman rho and ICC(3,1).",
        result=(
            f"Pre-event shift: rho {f3(icc_shift['spearman_rho'])}, ICC {f3(icc_shift['ICC_3_1'])} "
            f"(n={icc_shift['subjects']}). AHI ICC {f3(icc_ahi['ICC_3_1'])} on the same pairs."
        ),
        why="The shift is not a stable person-level trait (ICC about 0.10), unlike AHI.",
        status="current.",
        source="analysis/fig_patients.py; pipeline_outputs/paper_analysis/tables/patients/table_test_retest.csv",
    )
    add(
        id="E12",
        date=mdate(PA / "results" / "pairwise_cnn_auc_differences.csv"),
        question="Do CNN architectures differ once the evaluation is corrected?",
        what="Pairwise patient-bootstrap differences of ROC-AUC among the v2 CNNs after corrected scoring.",
        evaluation="Paired patient bootstrap. Full grid in pairwise_cnn_auc_differences.csv.",
        result=(
            f"Table has {len(pair)} pairwise rows. After the v3 retrain, 10 s CNN ROC-AUCs span only "
            f"{cnn_lo:.3f}-{cnn_hi:.3f} (E14)."
        ),
        why="The spectrogram CNN family is not the limiting factor. The label and the signal are.",
        status="current supporting analysis. Heatmap: pi_packet_corrected/figures/fig_auc_heatmap.png.",
        source=(
            "analysis/eval_models.py; "
            "pipeline_outputs/paper_analysis/tables/results/pairwise_cnn_auc_differences.csv; "
            "pipeline_outputs/pi_packet_corrected/figures/fig_auc_heatmap.png"
        ),
    )
    add(
        id="E13",
        date=mdate(OUT / "pi_packet_corrected" / "README_ERRATA.md"),
        question="What should replace the September PI packet?",
        what=(
            "Corrected packet: validation-chosen threshold, patient-bootstrap CIs, within-patient AUC, "
            "stage-controlled scenarios, baselines, and context physiology. Checkpoints not retrained."
        ),
        evaluation="Six v2 bugs are listed in README_ERRATA.md.",
        result=(
            "Errata replaces pi_packet/ numbers. Stage-only AUC exceeds the best chin-EMG model on v2 windows (E05), "
            "and stage-matched AUC falls to about 0.59-0.63 (E06)."
        ),
        why="The original packet ranked models by a test-tuned sensitivity and by accuracy on a stage-imbalanced set.",
        status="current corrected report of the v2 checkpoints. Primary model result after retraining is E14.",
        source="analysis/pi_packet_corrected.py; pipeline_outputs/pi_packet_corrected/README_ERRATA.md",
    )
    add(
        id="E14",
        date="2026-10-09",
        question="If sampling is sleep-only, 1:1 stage-matched, and free of the recent event, can chin EMG still detect pre-apnea?",
        what=(
            "v3 retrain. SHHS1, SHHS2, and pooled. 10 s for all models; 20 s for EfficientNet and RF on SHHS1 and SHHS2. "
            "Obstructive and mixed apneas and hypopneas (central apneas excluded), at least 15 s event-free, at most 40 pairs per patient. "
            "Models: EfficientNet, MobileNet, VGG-16, ResNet-50, DCNN, RF MU-proxy."
        ),
        evaluation=(
            "Patient-level v3 split. Threshold from validation. ROC-AUC with person-level bootstrap CI (B=1000; both visits of a "
            "person resampled together) and within-patient AUC."
        ),
        result=(
            f"10 s CNNs {cnn_lo:.3f}-{cnn_hi:.3f}; RF {rf_lo:.3f}-{rf_hi:.3f}. "
            f"SHHS1 MobileNet {ci(v3_s1)}; SHHS2 MobileNet {ci(v3_s2)}; SHHS2 RF {ci(v3_rf_s2)}."
        ),
        why="Removing the stage confound and the post-event tail removes the v2 AUC. Architectures still cluster; none is a useful pre-apnea detector.",
        status="current primary model result. Re-evaluated 2026-10-24 with the person-level bootstrap (combined CIs slightly wider; estimates unchanged).",
        source=(
            "scripts/run_v3_sweep.py; analysis/v3_scores.py; "
            "pipeline_outputs/paper_analysis/tables/results/v3_metrics.csv; "
            "pipeline_outputs/v3/"
        ),
    )
    add(
        id="E15",
        date="2026-10-09",
        question="Inside the v3 test set, which positives are still easy?",
        what=(
            "v3 scores stratified by pre-event context: all windows, consolidated versus consolidated, "
            "strictest (consolidated and no event in the previous 120 s), and arousal-preceded versus consolidated negatives."
        ),
        evaluation=(
            "Within-stage AUC with person-level bootstrap (B=1000). Strictest includes positives with no earlier event "
            "that night. Share of positives after an arousal is reported separately (not an AUC)."
        ),
        result=(
            f"SHHS1: {float(v3_share_s1['auc'])*100:.1f}% of v3 positives follow an arousal "
            f"(SHHS2 {float(v3_share_s2['auc'])*100:.1f}%). "
            f"Arousal-preceded versus consolidated negatives: SHHS1 EfficientNet {ci(v3_ar_s1, auc='auc')}; "
            f"SHHS2 MobileNet {ci(v3_ar_s2, auc='auc')}. "
            f"Strictest test: SHHS1 EfficientNet {ci(v3_strict_s1, auc='auc')}; SHHS2 MobileNet {ci(v3_strict_s2, auc='auc')}."
        ),
        why=f"The easy positives are still post-arousal bursts. Arousal is not yet controlled in the sampler. Truly isolated consolidated sleep is about {strict_lo:.2f}-{strict_hi:.2f}.",
        status="current. Arousal is controlled in the sampler in E24. Re-evaluated 2026-10-24 (person-level bootstrap, B=1000; first-of-night positives in the strictest test).",
        source="analysis/v3_scores.py; pipeline_outputs/paper_analysis/tables/results/v3_context_auc.csv",
    )

    stg = load(PA / "results" / "emg_stage_metrics.csv")
    k5 = {r["dataset"]: r for r in stg if r["task"] == "5class"}
    k3 = {r["dataset"]: r for r in stg if r["task"] == "3class"}
    kci = lambda r: ci(r, auc="kappa", lo="kappa_lo", hi="kappa_hi")
    add(
        id="E16",
        date=mdate(PA / "results" / "emg_stage_metrics.csv"),
        question="Can chin EMG alone predict sleep stage on 30 s epochs?",
        what=(
            "SHHS1 and SHHS2, excluding sleep/wake-only studies. Features are the 1 s chin-EMG RMS envelope already stored "
            "by analysis/patient_pass.py, aggregated over each 30 s epoch and scaled to that patient's event-free RMS "
            "(median, p10, p90, IQR, SD, fraction high, fraction low). Class-weighted logistic regression. 5-class "
            "W/N1/N2/N3/REM and 3-class W/NREM/REM. Same patient splits as the pre-apnea models (split_own; combined uses "
            "split_comb)."
        ),
        evaluation=(
            "Fit on train patients only. Test patients only for the reported metrics. Cohen's kappa with patient-bootstrap "
            "95% CI (B=1000). Per-class F1. Confusion matrices."
        ),
        result=(
            f"5-class kappa: SHHS1 {kci(k5['shhs1'])}, SHHS2 {kci(k5['shhs2'])}, pooled {kci(k5['combined'])}. "
            f"SHHS2 per-class F1: W {f3(k5['shhs2']['f1_W'])}, REM {f3(k5['shhs2']['f1_REM'])}, "
            f"N3 {f3(k5['shhs2']['f1_N3'])}, N2 {f3(k5['shhs2']['f1_N2'])}, N1 {f3(k5['shhs2']['f1_N1'])}. "
            f"3-class kappa: SHHS1 {kci(k3['shhs1'])}, SHHS2 {kci(k3['shhs2'])}."
        ),
        why=(
            "Chin EMG carries wake (high tone) and, more weakly, REM atonia. N1 and N2 are not separable from tone alone, "
            "and balancing the classes stops the model from always calling N2. This is the stage confound in E05, measured "
            "directly. It does not add a pre-apnea feature once stage is matched (v3)."
        ),
        status="current stand-alone finding. Not a replacement for the stage-matched pre-apnea result (E14).",
        source=(
            "analysis/emg_stage.py; pipeline_outputs/paper_analysis/tables/results/emg_stage_metrics.csv; "
            "pipeline_outputs/paper_analysis/tables/results/emg_stage_confusion.csv; "
            "pipeline_outputs/paper_analysis/figures/results/fig_emg_stage_shhs2_5class.png"
        ),
    )

    mum = load(PA / "results" / "mu_pilot_metrics.csv")
    muy = {r["window_sec"]: r for r in load(PA / "results" / "mu_pilot_yield.csv")}
    mu_all = {r["window_sec"]: r for r in mum if r["slice"] == "all test windows"}
    mu_other = [float(r["roc_auc"]) for r in mum if r["slice"] != "all test windows"]
    add(
        id="E17",
        date=mdate(PA / "results" / "mu_pilot_metrics.csv"),
        question="Do putative motor-unit features from one chin-EMG channel detect pre-apnea on the v3 windows?",
        what=(
            "Pilot, 50 SHHS2 patients (35/8/7 on the existing split), not scaled up. v3 windows at 10 s and 30 s. 60 Hz "
            "notch, 20-50 Hz band-pass, 200 Hz, z-score. Convolutive extension R=16 and FastICA (at most 8 sources; M=300 "
            "is impossible on one channel). Sources kept only if spike-versus-noise silhouette >= 0.6. 33 sEMG features "
            "aggregated per window plus source count. Random forest."
        ),
        evaluation=(
            "Patient-level split. Test-patient ROC-AUC with patient-bootstrap 95% CI. Also consolidated, strictest "
            "(gap >= 120 s), and arousal-preceded slices. Yield of accepted sources by window and by stage."
        ),
        result=(
            f"10 s: {float(muy['10.0']['pct_with_mu']):.1f}% of {int(float(muy['10.0']['windows']))} windows had a source "
            f"(median best silhouette {f3(muy['10.0']['median_best_sil'])}, p90 {f3(muy['10.0']['p90_best_sil'])}); "
            f"test ROC-AUC {ci(mu_all['10.0'])}. 30 s: {float(muy['30.0']['pct_with_mu']):.1f}% of "
            f"{int(float(muy['30.0']['windows']))} windows; test ROC-AUC {ci(mu_all['30.0'])}. "
            f"Strictest and arousal slices stay at {min(mu_other):.2f}-{max(mu_other):.2f}."
        ),
        why=(
            "One bipolar channel does not support high-density motor-unit decomposition. FastICA sources do not clear the "
            "silhouette cutoff, so the feature matrix is empty and the classifier is chance. Source count does not differ "
            "meaningfully by stage."
        ),
        status="current pilot. Do not scale to SHHS1 or the full cohort.",
        source=(
            "analysis/mu_pilot.py; pipeline_outputs/paper_analysis/tables/results/mu_pilot_metrics.csv; "
            "pipeline_outputs/paper_analysis/tables/results/mu_pilot_yield.csv; pipeline_outputs/pi_feedback_oct2026/task2_summary.md"
        ),
    )
    add(  # literature review; no result table
        id="E18",
        date="2026-10-18",
        question="What else can a single SHHS chin-EMG channel measure, besides the pre-apnea label?",
        what=(
            "Literature scan with DOIs: REM atonia, arousal bursts, inspiratory submental activity, ECG contamination, "
            "snoring, bruxism, spectral features, motor units. Judged against one bipolar channel at 125 Hz."
        ),
        evaluation="No new model. Compared with Tasks 2 and 3 and the v3 pre-apnea results.",
        result=(
            "Supportable: REM atonia, wake tone, large bursts. Not supportable as a pre-apnea feature once stage is matched. "
            "Not supportable from this lead: heart rate, snoring as a respiratory measure, bruxism criteria, motor-unit "
            "decomposition."
        ),
        why=(
            "Those other measurements need EEG, airflow, a microphone, masseter EMG, or a high-density grid. The chin lead "
            "mostly repeats stage and arousal."
        ),
        status="current. Task 5 (respiratory channels) is the remaining open item.",
        source="docs/chin_emg_literature.md; pipeline_outputs/pi_feedback_oct2026/task4_summary.md",
    )

    abl = load(OUT / "modality_ablation" / "ablation_metrics.csv")
    e0 = load(OUT / "modality_ablation" / "ablation_metrics_e15def.csv")
    e5 = load(OUT / "modality_ablation" / "ablation_metrics_e15def_h5.csv")
    pc5 = load(OUT / "modality_ablation" / "ablation_paired_change_h5.csv")
    ab = lambda cfg_, sl: pick(abl, config=cfg_, slice=sl)
    A = "all test windows"
    S = "strictest: consolidated, no event in previous 120 s"
    eci = lambda rows, cfg_: ci(pick(rows, config=cfg_, slice=S), auc="auc")
    dch = lambda cfg_: pick(pc5, config=cfg_, slice=S, events="matched events")
    add(
        id="E19",
        date=mdate(OUT / "modality_ablation" / "ablation_metrics.csv"),
        question="Do breathing, oxygen, heart, or brain signals add a pre-apnea warning beyond chin EMG?",
        what=(
            f"SHHS2, same v3 10 s windows and patient split ({ab('emg', A)['n_patients']} test patients). One small 1D "
            "encoder per channel, concatenated. Missing channels masked. Configs: chin EMG; airflow+chest+abdomen; "
            "chin+those; all plus SpO2, ECG, EEG. Separate Wang-style run: 90 s of the three respiratory signals to predict "
            "an event in the next 30 s. Re-evaluated 2026-10-24 (no retraining) with the E15 slice definitions and with "
            "positives moved 5 s before onset (analysis/modality_reeval.py)."
        ),
        evaluation=(
            "Validation AUC for early stopping. Test ROC-AUC with patient-bootstrap 95% CI. Strictest as in E15: "
            "within-stage AUC, consolidated positives with no event in the previous 120 s (or none that night) against "
            "consolidated negatives, B=1000. 5 s change on matched events with a shared bootstrap."
        ),
        result=(
            f"All windows: chin {ci(ab('emg', A))}, breathing {ci(ab('resp', A))}, chin+breathing {ci(ab('emg_resp', A))}, "
            f"all signals {ci(ab('all', A))}; Wang 90 s {ci(ab('wang90', A))}. Strictest at onset: chin {eci(e0, 'emg')}, "
            f"breathing {eci(e0, 'resp')}, chin+breathing {eci(e0, 'emg_resp')}, all {eci(e0, 'all')}. Strictest 5 s "
            f"before onset: chin {eci(e5, 'emg')}, breathing {eci(e5, 'resp')}, chin+breathing {eci(e5, 'emg_resp')}, "
            f"all {eci(e5, 'all')} (matched-event change: chin {float(dch('emg')['change']):+.3f}, breathing "
            f"{float(dch('resp')['change']):+.3f}, all {float(dch('all')['change']):+.3f})."
        ),
        why=(
            "Breathing's quiet-sleep advantage at onset is mostly the start of the event (a hypopnea is defined by the "
            "airflow drop): 5 s earlier it is close to chin EMG. The full set (with SpO2, ECG, EEG) keeps a modest "
            "quiet-sleep signal 5 s before onset; which channel carries it was not tested. The original strictest slice "
            "(all negatives, plain AUC) hid this by comparing quiet-sleep positives with restless negatives."
        ),
        status=(
            "current comparison, re-evaluated 2026-10-24. Main model stays chin EMG. Original strictest numbers "
            "(ablation_metrics.csv) are superseded by ablation_metrics_e15def*.csv. Both visits, 3 seeds: E22."
        ),
        source=(
            "analysis/modality_ablation.py; analysis/modality_reeval.py; pipeline_outputs/modality_ablation/ablation_metrics.csv; "
            "pipeline_outputs/modality_ablation/ablation_metrics_e15def.csv; "
            "pipeline_outputs/modality_ablation/ablation_metrics_e15def_h5.csv; "
            "pipeline_outputs/modality_ablation/ablation_paired_change_h5.csv; pipeline_outputs/pi_feedback_oct2026/task5_summary.md"
        ),
    )

    add(**horizon_entry())

    sm = load(OUT / "modality_ablation" / "signals_metrics.csv")
    sp = load(OUT / "modality_ablation" / "signals_paired.csv")
    sv = lambda c, h: ci(pick(sm, config=c, slice=S, horizon_sec=h), auc="auc")
    drop = lambda x: pick(sp, config=f"all vs all_no_{x}", slice=S, horizon_sec="5.0")
    dci = lambda r: f"{float(r['change']):+.3f} [{float(r['lo']):+.3f} to {float(r['hi']):+.3f}]"
    seed_span = max(float(r["seed_max"]) - float(r["seed_min"]) for r in sm if r["seed_max"])
    add(
        id="E21",
        date=mdate(OUT / "modality_ablation" / "signals_metrics.csv"),
        question="Which of oxygen, ECG and EEG carries the full set's quiet-sleep signal (E19)?",
        what=(
            "SHHS2, same cached v3 windows and split as E19, same recipe (LateFusion, Adam 1e-3, batch 64, <= 6 epochs, "
            "early stopping on validation AUC). Models on SpO2, ECG, EEG and chin EMG alone, the full set, and the full "
            "set minus each of SpO2, ECG, EEG; 3 seeds each, scores averaged per window. Windows ending at onset and "
            "positives moved 5 s earlier (same negatives)."
        ),
        evaluation=(
            "E15 strictest test (within-stage AUC, consolidated negatives, person bootstrap B=1000). Contribution of a "
            "signal = AUC(full) - AUC(full without it) on the same windows, shared bootstrap; Holm over all tests."
        ),
        result=(
            f"Strictest, alone, at onset / 5 s before: EEG {sv('eeg', '0.0')} / {sv('eeg', '5.0')}; SpO2 "
            f"{sv('spo2', '0.0')} / {sv('spo2', '5.0')}; chin {sv('emg', '0.0')} / {sv('emg', '5.0')}; ECG "
            f"{sv('ecg', '0.0')} / {sv('ecg', '5.0')}; full set {sv('all', '0.0')} / {sv('all', '5.0')}. Contribution at "
            f"5 s: EEG {dci(drop('eeg'))}, SpO2 {dci(drop('spo2'))}, ECG {dci(drop('ecg'))}. Largest seed-to-seed range "
            f"{seed_span:.3f}."
        ),
        why=(
            "EEG and oxygen each carry a quiet-sleep signal that does not fade when the window ends 5 s early, so it is "
            "not the event onset; ECG carries none. Possible sources (not tested): sub-threshold arousal or sleep-depth "
            "changes within a stage in the EEG, and unscored flow limitation lowering SpO2 before a scored event."
        ),
        status="current. The full set's quiet-sleep signal is EEG plus SpO2. Replicated on SHHS1 in E22.",
        source=(
            "analysis/modality_signals.py; pipeline_outputs/modality_ablation/signals_metrics.csv; "
            "pipeline_outputs/modality_ablation/signals_paired.csv; pipeline_outputs/modality_ablation/signals/"
        ),
    )

    for entry in gap_entries():
        add(**entry)

    dest = OUT / "experiment_log"
    dest.mkdir(parents=True, exist_ok=True)
    cols = [
        "id",
        "date",
        "question",
        "what was done",
        "evaluation",
        "result",
        "why we got this result",
        "status",
        "source",
    ]
    key_map = {
        "id": "id",
        "date": "date",
        "question": "question",
        "what was done": "what",
        "evaluation": "evaluation",
        "result": "result",
        "why we got this result": "why",
        "status": "status",
        "source": "source",
    }
    csv_path = dest / "experiment_table.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows_out:
            w.writerow({c: r[key_map[c]] for c in cols})

    wb = Workbook()
    ws = wb.active
    ws.title = "experiments"
    header_fill = PatternFill("solid", fgColor="1F4E79")
    header_font = Font(color="FFFFFF", bold=True)
    for j, c in enumerate(cols, 1):
        cell = ws.cell(1, j, c)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for i, r in enumerate(rows_out, 2):
        for j, c in enumerate(cols, 1):
            cell = ws.cell(i, j, r[key_map[c]])
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[i].height = 72
    for j, width in enumerate([8, 12, 36, 42, 36, 52, 42, 36, 46], 1):
        ws.column_dimensions[get_column_letter(j)].width = width
    ws.auto_filter.ref = f"A1:I{len(rows_out)+1}"
    ws.freeze_panes = "A2"
    xlsx_path = dest / "experiment_table.xlsx"
    wb.save(xlsx_path)

    lines = [
        "# Experiment log — chin-EMG pre-apnea",
        "",
        "One row per analysis. Numbers are read from the files named in `source`.",
        "v2 rows are marked bug-affected when they use the six problems in",
        "`pipeline_outputs/pi_packet_corrected/README_ERRATA.md`.",
        "ROC-AUC is the preferred headline. v2 sensitivity was locked at 90% on the test set, so those operating-point metrics are not.",
        "",
        "| id | date | question | result | status |",
        "|---|---|---|---|---|",
    ]
    for r in rows_out:
        q = r["question"].replace("|", "/")
        res = r["result"].replace("|", "/")
        lines.append(f"| {r['id']} | {r['date']} | {q} | {res} | {r['status'].split('.')[0]} |")
    lines += ["", "## Full rows", ""]
    for r in rows_out:
        lines += [
            f"### {r['id']} — {r['question']}",
            "",
            f"- **Date:** {r['date']}",
            f"- **What was done:** {r['what']}",
            f"- **Evaluation:** {r['evaluation']}",
            f"- **Result:** {r['result']}",
            f"- **Why we got this result:** {r['why']}",
            f"- **Status:** {r['status']}",
            f"- **Source:** `{r['source']}`",
            "",
        ]
    lines += [
        "## What we learned",
        "",
        f"1. The v2 AUCs (about 0.65 on SHHS1 and 0.74 on SHHS2 at 10 s) are mostly sleep stage: a stage-only logistic regression reaches {ci(stage_s1)} and {ci(stage_s2)}, above the best chin-EMG CNN on the same windows.",
        "2. Tuning the threshold on the test set forced every v2 report to 90% sensitivity and inflated specificity, accuracy, and F2. ROC-AUC and PR-AUC were not moved by that choice, but they were still computed on wake-heavy, partly post-event negatives.",
        f"3. Stage-matched re-scoring of the same checkpoints drops 10 s AUC to about 0.59-0.63. Retraining under v3 (sleep only, 1:1 stage match, at least 15 s event-free) leaves every CNN at {cnn_lo:.3f}-{cnn_hi:.3f} and the random forest at {rf_lo:.3f}-{rf_hi:.3f}.",
        f"4. What still separates is arousal, not apnea. About {float(v3_share_s1['auc'])*100:.0f}% of v3 positives follow an arousal and those reach AUC about {min(arousal_cnn):.2f}-{max(arousal_cnn):.2f}, while the strictest consolidated-sleep test is {strict_lo:.3f}-{strict_hi:.3f}. In consolidated sleep the change over the 90 s before an isolated event is {cons['Change -10..0 vs -90..-60 (median dB)']} dB (level in the last 10 s {cons['Level -10..0 s (dB)']} dB).",
        f"5. The effect is neither shared nor stable: SHHS1 N2 I-squared is {float(meta_n2['I2_pct']):.1f}%, the 95% prediction interval crosses zero, and the within-person pre-event shift has ICC {f3(icc_shift['ICC_3_1'])} across visits. Changing the CNN does not change this.",
        f"6. {horizon_learned()}",
        f"7. {gap_learned()}",
        *([f"8. {source_learned()}"] if (OUT / "signal_source" / "conditioned_auc.csv").exists() else []),
        *([f"9. {vetter_learned()}"] if (OUT / "vetter2" / "vetter_metrics.csv").exists() else []),
        *([f"10. {check_learned()}"] if (OUT / "event_chance" / "event_chance.csv").exists() else []),
        "",
    ]
    md_path = dest / "experiment_table.md"
    md_path.write_text("\n".join(lines))
    print(f"rows {len(rows_out)}")
    print(csv_path)
    print(md_path)
    print(xlsx_path)


if __name__ == "__main__":
    main()
