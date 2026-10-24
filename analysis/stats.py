"""Statistics for the corrected evaluation.

* Patient-level (cluster) bootstrap: windows from one patient are correlated,
  so CIs resample patients, not windows. A bootstrap replicate is a vector of
  multinomial patient counts used as window weights; with the predictions
  pre-sorted once, weighted ROC-AUC and average precision are O(n) per
  replicate, which makes B = 1000 cheap even for ~200k windows.
* Paired model comparisons reuse the same replicate weights for both models
  (valid only when both models scored the same windows).
* Within-patient AUC removes between-patient confounding: only pairs of a
  positive and a negative from the same patient are compared.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
from scipy.stats import rankdata

B_DEFAULT = 1000
SEED = 42


# --------------------------------------------------------------------------- core metrics
def auc_mw(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney U statistic (ties count 1/2)."""
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def threshold_counts(y: np.ndarray, p: np.ndarray, thr: float) -> np.ndarray:
    pred = p >= thr
    y = y.astype(bool)
    return np.array([np.sum(pred & y), np.sum(pred & ~y), np.sum(~pred & y), np.sum(~pred & ~y)], float)


def metrics_from_counts(c: np.ndarray) -> Dict[str, np.ndarray]:
    """c[..., 4] = tp, fp, fn, tn (works on stacks of replicates)."""
    tp, fp, fn, tn = (c[..., i] for i in range(4))
    with np.errstate(divide="ignore", invalid="ignore"):
        sens = tp / (tp + fn)
        spec = tn / (tn + fp)
        prec = tp / (tp + fp)
        npv = tn / (tn + fn)
        n = tp + fp + fn + tn
        acc = (tp + tn) / n
        f1 = 2 * prec * sens / (prec + sens)
        f2 = 5 * prec * sens / (4 * prec + sens)
        bacc = 0.5 * (sens + spec)
        mcc = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
        kappa = (acc - pe) / (1 - pe)
        lrp = sens / (1 - spec)
        lrn = (1 - sens) / spec
        dor = lrp / lrn
    return {"sensitivity": sens, "specificity": spec, "precision": prec, "npv": npv,
            "accuracy": acc, "balanced_accuracy": bacc, "f1": f1, "f2": f2, "mcc": mcc,
            "kappa": kappa, "lr_pos": lrp, "lr_neg": lrn, "dor": dor}


def threshold_for_sensitivity(y: np.ndarray, p: np.ndarray, target: float = 0.90) -> float:
    """Largest threshold whose sensitivity is >= target (same rule as the pipeline)."""
    pos = np.sort(p[y.astype(bool)])[::-1]
    if pos.size == 0:
        return 0.5
    k = int(np.ceil(target * pos.size)) - 1
    return float(pos[min(max(k, 0), pos.size - 1)])


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_curve

    fpr, tpr, thr = roc_curve(y.astype(int), p)
    k = int(np.argmax(tpr - fpr))
    return float(min(thr[k], 1.0))


# --------------------------------------------------------------------------- bootstrap
@dataclass
class Prepared:
    """Predictions sorted once, with tie groups, for fast weighted metrics."""
    y_asc: np.ndarray
    g_asc: np.ndarray
    starts_asc: np.ndarray
    y_desc: np.ndarray
    g_desc: np.ndarray
    starts_desc: np.ndarray


def prepare(y: np.ndarray, p: np.ndarray, group_idx: np.ndarray) -> Prepared:
    o = np.argsort(p, kind="mergesort")
    ps = p[o]
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    od = o[::-1]
    pd_ = p[od]
    starts_d = np.flatnonzero(np.r_[True, pd_[1:] != pd_[:-1]])
    return Prepared(y[o].astype(float), group_idx[o], starts, y[od].astype(float), group_idx[od], starts_d)


def weighted_auc(pr: Prepared, w_group: np.ndarray) -> float:
    w = w_group[pr.g_asc]
    wp = np.add.reduceat(w * pr.y_asc, pr.starts_asc)
    wn = np.add.reduceat(w * (1 - pr.y_asc), pr.starts_asc)
    tp, tn = wp.sum(), wn.sum()
    if tp <= 0 or tn <= 0:
        return float("nan")
    below = np.cumsum(wn) - wn
    return float(np.sum(wp * (below + 0.5 * wn)) / (tp * tn))


def weighted_ap(pr: Prepared, w_group: np.ndarray) -> float:
    w = w_group[pr.g_desc]
    tp = np.add.reduceat(w * pr.y_desc, pr.starts_desc)
    fp = np.add.reduceat(w * (1 - pr.y_desc), pr.starts_desc)
    ctp, cfp = np.cumsum(tp), np.cumsum(fp)
    if ctp[-1] <= 0:
        return float("nan")
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    rec = ctp / ctp[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def replicate_weights(n_groups: int, B: int = B_DEFAULT, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=B).astype(float)


def ci(values: np.ndarray, point: float, alpha: float = 0.05) -> Dict[str, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"est": point, "lo": float("nan"), "hi": float("nan")}
    return {"est": point, "lo": float(np.quantile(v, alpha / 2)), "hi": float(np.quantile(v, 1 - alpha / 2))}


def per_group_counts(y, p, group_idx, n_groups, thr) -> np.ndarray:
    pred = p >= thr
    y = y.astype(bool)
    out = np.zeros((n_groups, 4))
    for j, m in enumerate((pred & y, pred & ~y, ~pred & y, ~pred & ~y)):
        out[:, j] = np.bincount(group_idx, weights=m.astype(float), minlength=n_groups)
    return out


def within_patient_auc(y, p, group_idx, n_groups, min_each: int = 5):
    """Per-patient AUCs and their pair-weighted mean (pairs within patients only)."""
    aucs = np.full(n_groups, np.nan)
    pairs = np.zeros(n_groups)
    order = np.argsort(group_idx, kind="stable")
    bounds = np.flatnonzero(np.r_[True, np.diff(group_idx[order]) != 0, True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]
        g = group_idx[idx[0]]
        yy = y[idx].astype(bool)
        n1, n0 = yy.sum(), (~yy).sum()
        if n1 >= min_each and n0 >= min_each:
            aucs[g] = auc_mw(yy, p[idx])
            pairs[g] = n1 * n0
    return aucs, pairs


def evaluate(
    y: np.ndarray,
    p: np.ndarray,
    groups: Sequence,
    thresholds: Dict[str, float],
    B: int = B_DEFAULT,
    seed: int = SEED,
    within: bool = True,
) -> Dict:
    """Point estimates + patient-bootstrap 95% CIs for one model's test predictions."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    uniq, gidx = np.unique(np.asarray(groups), return_inverse=True)
    G = len(uniq)
    W = replicate_weights(G, B, seed)
    pr = prepare(y, p, gidx)
    ones = np.ones(G)
    prev = y.mean()
    out: Dict = {"n_windows": int(y.size), "n_pos": int(y.sum()), "n_patients": int(G), "prevalence": float(prev)}
    auc0, ap0 = weighted_auc(pr, ones), weighted_ap(pr, ones)
    auc_b = np.array([weighted_auc(pr, w) for w in W])
    ap_b = np.array([weighted_ap(pr, w) for w in W])
    prev_b = np.array([(w[gidx] * y).sum() / w[gidx].sum() for w in W])
    out["roc_auc"] = ci(auc_b, auc0)
    out["pr_auc"] = ci(ap_b, ap0)
    adj_b = (ap_b - prev_b) / (1 - prev_b)
    out["pr_auc_adj"] = ci(adj_b, (ap0 - prev) / (1 - prev))
    for name, thr in thresholds.items():
        cg = per_group_counts(y, p, gidx, G, thr)
        point = metrics_from_counts(cg.sum(0))
        boot = metrics_from_counts(W @ cg)
        out[f"thr_{name}"] = {"threshold": thr, "counts": cg.sum(0).astype(int).tolist(),
                              **{k: ci(boot[k], float(point[k])) for k in point}}
    if within:
        aucs, pairs = within_patient_auc(y, p, gidx, G)
        ok = pairs > 0
        if ok.any():
            pooled = np.nansum(aucs[ok] * pairs[ok]) / pairs[ok].sum()
            wb = np.array([np.nansum(w[ok] * aucs[ok] * pairs[ok]) / np.sum(w[ok] * pairs[ok]) for w in W])
            mb = np.array([np.nansum(w[ok] * aucs[ok]) / np.sum(w[ok]) for w in W])
            out["within_auc_pooled"] = ci(wb, float(pooled))
            out["within_auc_mean"] = ci(mb, float(np.nanmean(aucs[ok])))
            out["within_auc_median"] = float(np.nanmedian(aucs[ok]))
            out["within_n_patients"] = int(ok.sum())
            out["_per_patient"] = {"patient": uniq[ok].tolist(), "auc": aucs[ok].tolist(), "pairs": pairs[ok].tolist()}
    return out


def paired_auc_difference(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, groups: Sequence, B: int = B_DEFAULT, seed: int = SEED
) -> Dict[str, float]:
    """AUC(a) - AUC(b) on identical windows with a shared patient bootstrap."""
    uniq, gidx = np.unique(np.asarray(groups), return_inverse=True)
    W = replicate_weights(len(uniq), B, seed)
    pa, pb = prepare(y, p_a, gidx), prepare(y, p_b, gidx)
    ones = np.ones(len(uniq))
    d0 = weighted_auc(pa, ones) - weighted_auc(pb, ones)
    db = np.array([weighted_auc(pa, w) - weighted_auc(pb, w) for w in W])
    db = db[np.isfinite(db)]
    p_two = float(min(1.0, 2 * min(np.mean(db <= 0), np.mean(db >= 0)))) if db.size else float("nan")
    return {"diff": float(d0), "lo": float(np.quantile(db, 0.025)), "hi": float(np.quantile(db, 0.975)), "p": p_two}


def holm(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = p.size
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, float)
    m = p.size
    order = np.argsort(p)
    q = np.empty(m)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        prev = min(prev, p[i] * m / (rank + 1))
        q[i] = prev
    return q


def stratified_auc(y, p, strata, groups, B: int = B_DEFAULT, seed: int = SEED, min_each: int = 1) -> Dict[str, float]:
    """AUC over positive-negative pairs that share a stratum (e.g. sleep stage,
    or patient x stage), weighted by pair counts; patient bootstrap CI."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    strata = np.asarray(strata)
    uniq, gidx = np.unique(np.asarray(groups), return_inverse=True)
    W = replicate_weights(len(uniq), B, seed)
    parts = []
    for s in np.unique(strata):
        m = strata == s
        n1, n0 = y[m].sum(), (1 - y[m]).sum()
        if n1 >= min_each and n0 >= min_each:
            parts.append((prepare(y[m], p[m], gidx[m]), gidx[m], y[m].astype(float)))
    if not parts:
        return {"est": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_pairs": 0}

    def value(w):
        num = den = 0.0
        for pr, g, yy in parts:
            wp, wn = float((w[g] * yy).sum()), float((w[g] * (1 - yy)).sum())
            if wp > 0 and wn > 0:
                num += weighted_auc(pr, w) * wp * wn
                den += wp * wn
        return num / den if den else float("nan")

    point = value(np.ones(len(uniq)))
    out = ci(np.array([value(w) for w in W]), point)
    out["n_pairs"] = float(sum(yy.sum() * (1 - yy).sum() for _, _, yy in parts))
    out["n_strata"] = len(parts)
    return out
