"""SHHS covariates from the NSRR datasets (version 0.21.0, data/nsrr/shhs/datasets/).

One row per recording, keyed like the rest of the analysis ("shhs1-200001"):

  age, sex, race, ethnicity, bmi      harmonized file (nsrr_*); a visit-2 sex of
                                      "not reported" is filled from visit 1
  ahi_official, ahi4_official         nsrr_ahi_hp3u (all apneas + hypopneas with >= 3 %
                                      desaturation) and nsrr_ahi_hp4u_aasm15, per hour of sleep
  severity_official                   ahi_official < 5 / 5-15 / 15-30 / >= 30
  arousal_index_official              nsrr_phrnumar_f1
  sleep_wake_only                     study scored sleep/wake only (staging5 SHHS1, slewake
                                      SHHS2): every sleep epoch is "N2" and no arousals are
                                      scored, so stage- and arousal-based analyses must skip it.
                                      Where the official flag is missing, the hypnogram rule
                                      (only N2 sleep and no scored arousal) is used instead.
  chin_hours                          hours of artifact-free chin EMG (chindur)
  chin_grade, chin_grade_scale        chinqual (SHHS1, 1-4 by hours) / quchin (SHHS2, 1-5 by % time)

Outputs
  aggregates/covariates.parquet
  tables/patients/table_ahi_validation.csv       our XML-derived AHI3% vs the official index
  tables/patients/table_covariate_flags.csv      official flags vs our heuristics and EMG QC
  tables/results/table_quality_sensitivity.csv   corrected test AUC by official chin-EMG quality

Usage::

    python -m analysis.covariates
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.stats as ss

from analysis import stats as st
from analysis.aggregate import AGG
from analysis.common import ANALYSIS_OUT, PRED_DIR, best_by_validation
from pipeline.config import PROJECT_ROOT, window_tag
from pipeline.utils import get_logger

LOG = get_logger("analysis.covariates")
DS = PROJECT_ROOT / "data" / "nsrr" / "shhs" / "datasets"
VERSION = "0.21.0"
TABP = ANALYSIS_OUT / "tables" / "patients"
TABR = ANALYSIS_OUT / "tables" / "results"
SEV_BINS = [-np.inf, 5, 15, 30, np.inf]
SEV_LABELS = ["normal", "mild", "moderate", "severe"]
CHIN_OK_HOURS = 4          # >= 4 h of artifact-free chin EMG (both visits record chindur in hours)


def _visit_file(visit: int, cols) -> pd.DataFrame:
    f = DS / f"shhs{visit}-dataset-{VERSION}.csv"
    return pd.read_csv(f, usecols=lambda c: c in set(cols) | {"nsrrid"}, encoding="cp1252", low_memory=False)


def build(pt: pd.DataFrame) -> pd.DataFrame:
    h = pd.read_csv(DS / f"shhs-harmonized-dataset-{VERSION}.csv", low_memory=False)
    sex_v1 = h[h.visitnumber == 1].set_index("nsrrid")["nsrr_sex"]
    v1 = _visit_file(1, ["staging5", "chinqual", "chindur"]).rename(
        columns={"staging5": "sw_flag", "chinqual": "chin_grade", "chindur": "chin_hours"}).assign(visitnumber=1)
    v2 = _visit_file(2, ["slewake", "quchin", "chindur"]).rename(
        columns={"slewake": "sw_flag", "quchin": "chin_grade", "chindur": "chin_hours"}).assign(visitnumber=2)
    q = pd.concat([v1, v2], ignore_index=True)
    rec = pt[["record", "cohort", "pct_N1", "pct_N3", "pct_REM", "arousal_index", "ahi3", "severity"]].copy()
    rec["nsrrid"] = rec.record.str.split("-").str[1].astype(int)
    rec["visitnumber"] = np.where(rec.cohort == "shhs1", 1, 2)
    out = (rec.merge(h, on=["nsrrid", "visitnumber"], how="left")
              .merge(q, on=["nsrrid", "visitnumber"], how="left"))
    sex = out["nsrr_sex"].where(out["nsrr_sex"].isin(["female", "male"]), out.nsrrid.map(sex_v1))
    heuristic = (out.pct_N1 == 0) & (out.pct_N3 == 0) & (out.pct_REM == 0) & (out.arousal_index == 0)
    cov = pd.DataFrame({
        "record": out.record, "cohort": out.cohort, "nsrrid": out.nsrrid,
        "age": out.nsrr_age, "sex": sex, "race": out.nsrr_race, "ethnicity": out.nsrr_ethnicity, "bmi": out.nsrr_bmi,
        "ahi_official": out.nsrr_ahi_hp3u, "ahi4_official": out.nsrr_ahi_hp4u_aasm15,
        "arousal_index_official": out.nsrr_phrnumar_f1,
        "severity_official": pd.cut(out.nsrr_ahi_hp3u, SEV_BINS, right=False, labels=SEV_LABELS).astype(str),
        "sleep_wake_only": np.where(out.sw_flag.notna(), out.sw_flag == 1, heuristic),
        "sleep_wake_source": np.where(out.sw_flag.notna(), "official", "hypnogram rule"),
        "sleep_wake_heuristic": heuristic,
        "chin_hours": out.chin_hours, "chin_grade": out.chin_grade,
        "chin_grade_scale": np.where(out.cohort == "shhs1", "SHHS1 1-4 (hours artifact-free)", "SHHS2 1-5 (% time artifact-free)"),
    })
    cov.loc[cov.ahi_official.isna(), "severity_official"] = np.nan
    cov["chin_ok_official"] = cov.chin_hours >= CHIN_OK_HOURS
    return cov


def ahi_validation(pt: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    d = pt[["record", "cohort", "ahi3", "severity"]].merge(cov[["record", "ahi_official", "severity_official"]], on="record")
    rows = []
    for c, g in [("SHHS1", d[d.cohort == "shhs1"]), ("SHHS2", d[d.cohort == "shhs2"]), ("SHHS1+2", d)]:
        g = g.dropna(subset=["ahi3", "ahi_official"])
        diff = g.ahi3 - g.ahi_official
        rho = ss.spearmanr(g.ahi3, g.ahi_official).correlation
        # ICC(2,1)-style agreement on the two measurements of the same night
        M = g[["ahi3", "ahi_official"]].to_numpy(float)
        n, k = M.shape
        grand = M.mean()
        msr = k * np.sum((M.mean(1) - grand) ** 2) / (n - 1)
        msc = n * np.sum((M.mean(0) - grand) ** 2) / (k - 1)
        mse = np.sum((M - M.mean(1, keepdims=True) - M.mean(0) + grand) ** 2) / ((n - 1) * (k - 1))
        icc = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
        sev = g.dropna(subset=["severity_official"])
        po = (sev.severity == sev.severity_official).mean()
        pe = sum(sev.severity.eq(s).mean() * sev.severity_official.eq(s).mean() for s in SEV_LABELS)
        rows.append({"Cohort": c, "Recordings": len(g), "Spearman rho": round(rho, 3), "ICC(2,1)": round(icc, 3),
                     "Mean difference ours - official (/h)": round(diff.mean(), 2),
                     "95% limits of agreement (/h)": f"{diff.mean() - 1.96 * diff.std(ddof=1):.1f} to {diff.mean() + 1.96 * diff.std(ddof=1):.1f}",
                     "Severity agreement (%)": round(100 * po, 1), "Severity kappa": round((po - pe) / (1 - pe), 3)})
    t = pd.DataFrame(rows)
    t.to_csv(TABP / "table_ahi_validation.csv", index=False)
    return t


def flag_table(pt: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    d = pt[["record", "qc_clip_frac", "qc_rms_ref"]].merge(cov, on="record")
    ours_ok = (d.qc_clip_frac < 0.10) & d.qc_rms_ref.between(0.3, 15)
    rows = []
    for c in ("shhs1", "shhs2"):
        g, ok = d[d.cohort == c], ours_ok[d.cohort == c]
        off = g.sleep_wake_source == "official"
        rows += [
            {"Cohort": c.upper(), "Item": "Recordings", "Value": len(g)},
            {"Cohort": c.upper(), "Item": "Sleep/wake-only scoring (official flag)", "Value": int((g.sleep_wake_only & off).sum())},
            {"Cohort": c.upper(), "Item": "Sleep/wake-only by hypnogram rule where no official flag", "Value": int((g.sleep_wake_only & ~off).sum())},
            {"Cohort": c.upper(), "Item": "Hypnogram rule agrees with official flag (%)",
             "Value": round(100 * float((g.sleep_wake_heuristic[off] == g.sleep_wake_only[off]).mean()), 1)},
            {"Cohort": c.upper(), "Item": "Official flag recordings caught by the hypnogram rule",
             "Value": f"{int((g.sleep_wake_heuristic & g.sleep_wake_only & off).sum())} of {int((g.sleep_wake_only & off).sum())}"},
            {"Cohort": c.upper(), "Item": f"Chin EMG >= {CHIN_OK_HOURS} h artifact-free (official)", "Value": int(g.chin_ok_official.sum())},
            {"Cohort": c.upper(), "Item": "Chin EMG 0 h artifact-free (official)", "Value": int((g.chin_hours == 0).sum())},
            {"Cohort": c.upper(), "Item": "Pass our clipping/level QC", "Value": int(ok.sum())},
            {"Cohort": c.upper(), "Item": "Pass our QC but official chin < 4 h", "Value": int((ok & ~g.chin_ok_official).sum())},
            {"Cohort": c.upper(), "Item": "Fail our QC but official chin >= 4 h", "Value": int((~ok & g.chin_ok_official).sum())},
        ]
    t = pd.DataFrame(rows)
    t.to_csv(TABP / "table_covariate_flags.csv", index=False)
    return t


def quality_sensitivity(cov: pd.DataFrame, window: float = 10.0) -> pd.DataFrame:
    """Corrected test ROC-AUC of the best (validation-selected) models by official chin-EMG quality."""
    m = pd.read_csv(TABR / "main_metrics.csv")
    m = m[(m.tag.isna() | (m.tag == "")) & (m.window == window)]
    best = best_by_validation(m).groupby("dataset").head(1)
    c = cov.set_index("record")
    rows = []
    for b in best.itertuples():
        df = pd.read_parquet(PRED_DIR / "v2" / f"{b.dataset}_{window_tag(window)}_{b.model}.parquet")
        te = df[df.split == "test"]
        hours = te.record.map(c.chin_hours)
        sw = te.record.map(c.sleep_wake_only).fillna(False).astype(bool)
        subsets = {"all test patients": np.ones(len(te), bool),
                   f"chin EMG >= {CHIN_OK_HOURS} h artifact-free": (hours >= CHIN_OK_HOURS).values,
                   f"chin EMG < {CHIN_OK_HOURS} h artifact-free": (hours < CHIN_OK_HOURS).values,
                   "excluding sleep/wake-only studies": (~sw).values}
        for name, mask in subsets.items():
            y, p, g = te.label.values[mask], te.prob.values[mask], te.record.values[mask]
            if y.sum() < 20 or (1 - y).sum() < 20:
                continue
            r = st.evaluate(y, p, g, {}, B=1000, within=False)["roc_auc"]
            rows.append({"dataset": b.dataset, "window": window, "model": b.model, "subset": name,
                         "patients": int(len(set(g))), "windows": int(mask.sum()),
                         "roc_auc": r["est"], "lo": r["lo"], "hi": r["hi"]})
            LOG.info("%s %s %-36s AUC %.3f [%.3f, %.3f] (%d patients)", b.dataset, b.model, name, r["est"], r["lo"], r["hi"],
                     len(set(g)))
    t = pd.DataFrame(rows)
    t.to_csv(TABR / "table_quality_sensitivity.csv", index=False)
    return t


COV_COLS = ["age", "sex", "race", "ethnicity", "bmi", "ahi_official", "ahi4_official", "arousal_index_official",
            "severity_official", "sleep_wake_only", "chin_hours", "chin_grade", "chin_ok_official"]


def apply_covariates(pt: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    """Add the covariates to the patient table; severity groups follow the official AHI from here on.

    The XML-derived grouping is kept as severity_xml (created once, never overwritten), so the
    function can be applied repeatedly.
    """
    pt = pt.copy()
    if "severity_xml" in pt.columns:
        pt["severity"] = pt["severity_xml"]
    else:
        pt["severity_xml"] = pt["severity"]
    pt = pt.drop(columns=[c for c in COV_COLS if c in pt.columns])
    pt = pt.merge(cov[["record"] + COV_COLS], on="record", how="left")
    pt["severity"] = pt["severity_official"].where(pt["severity_official"].isin(SEV_LABELS), pt["severity_xml"])
    pt["sleep_wake_only"] = pt["sleep_wake_only"].fillna(False).astype(bool)
    return pt


def main() -> None:
    TABP.mkdir(parents=True, exist_ok=True)
    pt = pd.read_parquet(AGG / "patients.parquet")
    if "severity_xml" in pt.columns:          # validate against the XML-derived grouping, not the official one
        pt = pt.assign(severity=pt["severity_xml"])
    cov = build(pt)
    cov.to_parquet(AGG / "covariates.parquet", index=False)
    apply_covariates(pt, cov).to_parquet(AGG / "patients.parquet", index=False)
    LOG.info("covariates for %d recordings (age missing %d, official AHI missing %d)", len(cov),
             int(cov.age.isna().sum()), int(cov.ahi_official.isna().sum()))
    LOG.info("\n%s", ahi_validation(pt, cov).to_string(index=False))
    LOG.info("\n%s", flag_table(pt, cov).to_string(index=False))
    quality_sensitivity(cov)


if __name__ == "__main__":
    main()
