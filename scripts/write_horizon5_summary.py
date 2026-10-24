"""Write pipeline_outputs/pi_feedback_oct2026/horizon5_summary.md.

Every number is read from the result CSVs (v3_metrics, v3_context_auc, v3_horizon5_metrics,
v3_horizon5_context_auc, v3_horizon5_paired_change, v3_horizon_sweep) via
analysis.v3_horizon.comparison.

    python scripts/write_horizon5_summary.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from analysis.common import PROJECT_ROOT  # noqa: E402
from analysis.v3_horizon import ALL, STRICT, comparison, summary_tables  # noqa: E402
from analysis.v3_scores import RES  # noqa: E402

NAMES = {"shhs1": "SHHS1", "shhs2": "SHHS2", "combined": "combined"}


def rng(s, signed=True) -> str:
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(s.min())} to {f.format(s.max())}"


def pct(s) -> str:
    return f"{100 * s.min():.1f}-{100 * s.max():.1f}%"


def pfmt(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def chg(r, t) -> str:
    return f"{getattr(r, f'pc_{t}_change'):+.3f} [{getattr(r, f'pc_{t}_lo'):+.3f} to {getattr(r, f'pc_{t}_hi'):+.3f}]"


def matched_table(c: pd.DataFrame) -> str:
    out = ["| Dataset | Model | All windows | Strictest (Holm p) | Hypopneas only | Obstructive/mixed apneas only |",
           "|---|---|---|---|---|---|"]
    for r in c.itertuples():
        out.append(f"| {NAMES[r.dataset]} | {r.model} | {chg(r, 'mall')} | {chg(r, 'mstrict')} ({pfmt(r.pc_mstrict_p_holm)}) "
                   f"| {chg(r, 'hyp')} | {chg(r, 'apn')} (n_pos {int(r.pc_apn_n_pos_h)}) |")
    return "\n".join(out)


def main() -> None:
    c = comparison()
    cnn, rf = c[c.model != "rf_mu"], c[c.model == "rf_mu"]
    assert (cnn.d_all < 0).all() and (cnn.d_strict < 0).all(), "prose assumes every CNN dropped as tested"
    sw = pd.read_csv(RES / "v3_horizon_sweep.csv")
    swc = sw[(sw.model != "rf_mu") & (sw.comparison == STRICT)]

    def by_ds(col, d=cnn):
        return "; ".join(f"{NAMES[ds]} {rng(d[d.dataset == ds][col])}" for ds in NAMES)

    def excl(col):
        return ", ".join(f"{NAMES[ds]} {int(cnn[cnn.dataset == ds][col].sum())}/{(cnn.dataset == ds).sum()}"
                         for ds in NAMES)

    lost = 1 - c.all_n_pos_h5 / c.all_n_pos_h0
    s2 = cnn[cnn.dataset == "shhs2"]
    margin_lost = (s2.strict_auc_h0 - s2.strict_auc_h5) / (s2.strict_auc_h0 - 0.5)
    holm_strict = cnn[cnn.dataset == "combined"].pc_mstrict_p_holm.max()
    sw1 = swc[swc.horizon_sec == 1]
    sw10 = swc[swc.horizon_sec == 10]
    key = ["dataset", "model"]
    share = sw1.set_index(key).change / sw10.set_index(key).change

    text = f"""# Horizon test: does v3 survive a window that ends 5 s before onset?

Saved v3 10-s checkpoints, no retraining. Same test patients (split.json) and the same negative windows as the
horizon-0 v3 test set. Each test positive was moved from [onset - 10 s, onset] to [onset - 15 s, onset - 5 s] and
kept only if the moved window still met the v3 rules (>= 15 s event-free before the window start, window entirely
in sleep); positives that failed were dropped, not replaced. "All windows" is the plain ROC-AUC
(v3_metrics.csv / v3_horizon5_metrics.csv). "Strictest" is the within-stage AUC for consolidated sleep with no event
in the previous 120 s, including positives with no earlier event that night (v3_context_auc.csv /
v3_horizon5_context_auc.csv). All 95% CIs come from 1,000 bootstrap replicates that resample people (both visits of
a person together). Change = horizon 5 minus horizon 0; its CI comes from one bootstrap shared by both horizons
(v3_horizon5_paired_change.csv).

{summary_tables(c)}
## Same events at both horizons

The table above compares each horizon's own test set, which at horizon 5 has {pct(lost)} fewer positives. Below,
both horizons use only the positives present at both, so the change is the window shift alone (the strictest set is
fixed by its horizon-0 definition). Change [paired 95% CI]; Holm p is adjusted over all 108 paired tests in the file
(with 1,000 replicates the smallest attainable unadjusted p is about 0.002).

{matched_table(c)}

## What it means

Ending the window 5 s before onset lowered the AUC of every CNN in every dataset as tested (all windows
{by_ds("d_all")}; strictest {by_ds("d_strict")}), while the MU-feature random forest did not drop on all windows
({rng(rf.d_all)}).
On the same events, the strictest-test drop remains ({by_ds("pc_mstrict_change")}; paired CI excludes zero for
{excl("pc_mstrict_excludes_0")} CNNs, and every combined-cohort drop survives Holm correction, p {pfmt(holm_strict)}),
but on SHHS1 the all-windows drop mostly disappears ({rng(cnn[cnn.dataset == "shhs1"].pc_mall_change)}), so there it
came from which events were counted rather than from the shift.
A sweep over 1, 2, 3, 5 and 10 s on one common set of events (v3_horizon_sweep.csv, fig_horizon_sweep) shows the
strictest-test AUC falling by {rng(sw1.change)} at 1 s and {rng(sw10.change)} at 10 s, so about half of the 10-s loss
(median {100 * share.median():.0f}%, range {pct(share)}) is already there one second before onset; on SHHS2 the 5-s
shift removes {pct(margin_lost)} of the strictest-test margin over chance.
So part of the at-onset score comes from the last second or so before the scored onset, which most likely holds the
start of the event (hypopneas, {pct(cnn.pc_hyp_n_pos_h / cnn.pc_mall_n_pos_h)} of the matched positives, begin with a
gradual fall in airflow that is hard to time), although a precursor that strengthens just before onset would look the
same.
The at-onset result is a modest overestimate rather than an artefact: on the strictest test the CNNs still score
{rng(cnn.strict_auc_h5, signed=False)} at 5 s and {rng(sw10.auc, signed=False)} at 10 s, so chin EMG remains only
slightly above chance before isolated events in quiet sleep.
"""
    out = PROJECT_ROOT / "pipeline_outputs" / "pi_feedback_oct2026" / "horizon5_summary.md"
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
