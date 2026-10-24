"""Re-evaluate the E19 channel ablation with the v3 / E15 context definitions.

analysis.modality_ablation scored its "strictest" slice differently from analysis.v3_scores
(E15): plain AUC against all negatives, gap >= 120 s from the window start, and positives
with no earlier event that night left out. Its cache does not store window start times, so
negatives have no context. This module (no retraining):

1. Rebuilds the window list of every test recording with the same code path as
   modality_ablation.build_patient (same seed, 64 Hz, same channel checks) and checks it
   row by row against the cached label, stage, gap and strict flag; adds the start time and
   the pre-event context at the window end (common.pre_event_context, as in v3_scores).
2. Re-scores the saved models (emg/resp/emg_resp/all.pt) on the cached test windows and
   checks that the published "all test windows" and old "strictest" AUCs are reproduced.
3. Evaluates the E15 slices: all windows (plain ROC-AUC), consolidated vs consolidated,
   strictest (consolidated, no event in the previous 120 s or none that night, vs
   consolidated negatives) and arousal-preceded vs consolidated negatives, with within-stage
   AUC, B = 1000 subject bootstrap (as v3_scores).

Outputs (new files; ablation_metrics.csv is left as it was)
  pipeline_outputs/modality_ablation/reeval/window_meta.parquet
  pipeline_outputs/modality_ablation/ablation_metrics_e15def.csv

    python -m analysis.modality_reeval --workers 6
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch

from analysis import stats as st
from analysis.common import SLEEP_CODES, parse_annotations_full, pre_event_context
from analysis.modality_ablation import (CACHE, CHANNELS, CONFIGS, FS, OUT, WINDOW, LateFusion, _auc, _boot,
                                        _condition, _read_selected, _slice)
from analysis.v3_scores import B, _rec_context, clusters, roc_auc_ci
from pipeline.config import config_for_run
from pipeline.io.annotations import parse_annotations, parse_hypnogram
from pipeline.windows_v3 import extract_windows_v3, stable_seed

REEVAL = OUT / "reeval"
OLD_STRICT = "strictest: consolidated, gap >= 120 s"


def window_meta(record: str) -> pd.DataFrame | str:
    """modality_ablation.build_patient's window loop, keeping start times (no cubes)."""
    cfg = config_for_run(WINDOW, "shhs2", design="v3")
    edf = cfg.paths.edf_dir / f"{record}.edf"
    xml = cfg.paths.annot_dir / f"{record}-nsrr.xml"
    raw = _read_selected(edf, [c[0] for c in CHANNELS])
    processed = {name: _condition(*raw[name], band) for name, _c, band in CHANNELS if name in raw}
    ann = parse_annotations_full(xml)
    events = parse_annotations(xml)
    hyp = parse_hypnogram(xml, record_sec=ann.record_sec)
    wins = extract_windows_v3(int(processed["chin_emg"].size), FS, events, hyp, cfg,
                              np.random.default_rng(stable_seed(record, WINDOW, "v3")))
    rows = []
    for w in wins:
        ok = all(_slice(processed[name], w.t_start, WINDOW) is not None and
                 _slice(processed[name], w.t_start, WINDOW).size == int(WINDOW * FS)
                 for name, _c, _b in CHANNELS if name in processed)
        if not ok:
            continue
        gap = float(w.prev_gap) if np.isfinite(w.prev_gap) else -1.0
        onset = w.t_start + WINDOW if w.label == 1 else w.t_start
        ctx_old = pre_event_context(onset, ann.arousals, hyp) if w.label == 1 else "negative"
        strict_old = int(w.label == 1 and ctx_old == "consolidated" and gap >= 120)
        rows.append({"record": record, "label": int(w.label), "stage": int(w.stage), "t_start": float(w.t_start),
                     "gap_old": gap, "strict_old": strict_old,
                     "prev_gap": float(w.prev_gap) if w.label == 1 else np.nan})
    df = pd.DataFrame(rows)
    z = np.load(CACHE / f"{record}.npz", allow_pickle=False)
    same = (len(df) == len(z["label"]) and np.array_equal(df.label.values, z["label"]) and
            np.array_equal(df.stage.values, z["stage"]) and np.allclose(df.gap_old.values, z["prev_gap"], atol=1e-3) and
            np.array_equal(df.strict_old.values, z["strict"]))
    if not same:
        return f"{record}: rebuilt windows do not match the cache"
    ar, hyp_pass = _rec_context(record)
    df["context"] = [pre_event_context(t + WINDOW, ar, hyp_pass) for t in df.t_start]
    df["row"] = np.arange(len(df))
    return df


def shifted_windows(record: str, h: float) -> pd.DataFrame | str:
    """Positives of the cached test windows moved h s earlier (v3 rules re-applied), with their cubes.

    Same loading, conditioning and per-window normalisation as modality_ablation.build_patient;
    a positive whose moved window breaks a v3 rule is dropped, not replaced. Negatives are not
    rebuilt (the cached ones are reused).
    """
    from pipeline.windows_v3 import _candidates

    cfg = config_for_run(WINDOW, "shhs2", design="v3")
    edf = cfg.paths.edf_dir / f"{record}.edf"
    xml = cfg.paths.annot_dir / f"{record}-nsrr.xml"
    raw = _read_selected(edf, [c[0] for c in CHANNELS])
    processed = {name: _condition(*raw[name], band) for name, _c, band in CHANNELS if name in raw}
    ann = parse_annotations_full(xml)
    events = parse_annotations(xml)
    hyp = parse_hypnogram(xml, record_sec=ann.record_sec)
    pos_h, _ = _candidates(int(processed["chin_emg"].size), FS, events, hyp, cfg,
                           np.random.default_rng(stable_seed(record, WINDOW, "v3", h)), h)
    by_start = {x.start_idx: x for x in pos_h}
    shift = int(round(h * FS))
    meta0 = pd.read_parquet(REEVAL / "window_meta.parquet", filters=[("record", "==", record)])
    z = np.load(CACHE / f"{record}.npz", allow_pickle=False)
    names = [c[0] for c in CHANNELS]
    rows, cubes = [], []
    for r in meta0[meta0.label == 1].itertuples():
        x = by_start.get(int(round(r.t_start * FS)) - shift)
        if x is None:
            continue
        cube = np.zeros((len(names), int(WINDOW * FS)), np.float32)
        ok = True
        for i, name in enumerate(names):
            if name not in processed:
                continue
            sl = _slice(processed[name], x.t_start, WINDOW)
            if sl is None or sl.size != cube.shape[1]:
                ok = False
                break
            cube[i] = sl
        if not ok:
            continue
        cubes.append(cube * z["mask"][r.row][:, None])
        rows.append({"record": record, "row0": int(r.row), "label": 1, "stage": int(x.stage), "t_start": float(x.t_start),
                     "prev_gap": float(x.prev_gap), "mask": z["mask"][r.row]})
    if not rows:
        return pd.DataFrame(columns=["record", "row0", "label", "stage", "t_start", "prev_gap", "context"])
    df = pd.DataFrame(rows)
    ar, hyp_pass = _rec_context(record)
    df["context"] = [pre_event_context(t + WINDOW, ar, hyp_pass) for t in df.t_start]
    out = REEVAL / f"h{h:g}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{record}.npz", x=np.stack(cubes), mask=np.stack(df["mask"].values))
    return df.drop(columns="mask")


def build_meta(records, workers: int) -> pd.DataFrame:
    dst = REEVAL / "window_meta.parquet"
    if dst.exists():
        return pd.read_parquet(dst)
    parts, bad = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(window_meta, r): r for r in records}
        for k, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if isinstance(res, str):
                bad.append(res)
            else:
                parts.append(res)
            if k % 50 == 0 or k == len(records):
                print(f"meta {k}/{len(records)} ({len(bad)} mismatched)", flush=True)
    if bad:
        raise RuntimeError(f"{len(bad)} recordings did not reproduce: {bad[:5]}")
    df = pd.concat(parts, ignore_index=True)
    REEVAL.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dst, index=False)
    return df


@torch.no_grad()
def score(name: str, files, device) -> pd.DataFrame:
    chans = CONFIGS[name]
    idx = [i for i, (n, _, _) in enumerate(CHANNELS) if n in chans]
    model = LateFusion(len(chans))
    model.load_state_dict(torch.load(OUT / f"{name}.pt", map_location="cpu"))
    model.to(device).eval()
    parts = []
    for f in files:  # same loop as modality_ablation.train_one's test scoring
        z = np.load(f, allow_pickle=False)
        x, mask = torch.from_numpy(z["x"][:, idx]), torch.from_numpy(z["mask"][:, idx])
        s = torch.sigmoid(model(x.to(device), mask.to(device))).cpu().numpy()
        parts.append(pd.DataFrame({"record": f.stem, "row": np.arange(len(s)), "label": z["label"].astype(int),
                                   "prob": s, "strict_old": z["strict"]}))
    return pd.concat(parts, ignore_index=True)


def within_stage(pp: pd.DataFrame, nn: pd.DataFrame) -> dict:
    pp, nn = pp[pp.stage.isin(SLEEP_CODES)], nn[nn.stage.isin(SLEEP_CODES)]
    y = np.r_[np.ones(len(pp)), np.zeros(len(nn))]
    a = st.stratified_auc(y, np.r_[pp.prob.values, nn.prob.values], np.r_[pp.stage.values, nn.stage.values],
                          clusters(np.r_[pp.record.values, nn.record.values]), B=B)
    return {"auc": a["est"], "lo": a["lo"], "hi": a["hi"], "n_pos": len(pp), "n_neg": len(nn)}


STRICT = "strictest: consolidated, no event in previous 120 s"


def isolated(pos: pd.DataFrame) -> pd.Series:
    """No event in the 120 s before the window, or none earlier that night (prev_gap inf/NaN)."""
    return pos.prev_gap.fillna(np.inf) >= 120 + WINDOW


def slices(d: pd.DataFrame, base: dict) -> list:
    """The E15 slices for one config's scored windows."""
    pos, neg = d[d.label == 1], d[d.label == 0]
    cons_neg = neg[neg.context == "consolidated"]
    r = roc_auc_ci(d)
    rows = [{**base, "slice": "all windows (plain ROC-AUC)", "auc": r["est"], "lo": r["lo"], "hi": r["hi"],
             "n_pos": len(pos), "n_neg": len(neg)}]
    for sl, pp, nn in (
        ("consolidated vs consolidated", pos[pos.context == "consolidated"], cons_neg),
        (STRICT, pos[(pos.context == "consolidated") & isolated(pos)], cons_neg),
        ("arousal-preceded positives vs consolidated negatives", pos[pos.context == "arousal"], cons_neg),
    ):
        rows.append({**base, "slice": sl, **within_stage(pp, nn)})
    for r in rows:
        print(f"{base['config']} h={base.get('horizon_sec', 0):g} {r['slice']}: {r['auc']:.3f} "
              f"[{r['lo']:.3f}-{r['hi']:.3f}] n_pos {r['n_pos']}", flush=True)
    return rows


def paired(d0: pd.DataFrame, dh: pd.DataFrame, name: str, h: float) -> list:
    """AUC(h) - AUC(0), shared subject bootstrap, as tested and on matched events (as analysis.v3_horizon)."""
    from analysis.v3_horizon import _change

    uniq = np.unique(clusters(d0.record.values))
    Wb = st.replicate_weights(len(uniq), B, st.SEED)
    sleep = lambda d: d[d.stage.isin(SLEEP_CODES)]
    pos0, neg = d0[d0.label == 1], d0[d0.label == 0]
    posh = dh[dh.label == 1]
    cons = sleep(neg[neg.context == "consolidated"])
    k0, kh = pos0.record + "#" + pos0.row.astype(str), posh.record + "#" + posh.row0.astype(int).astype(str)
    m0, mh = pos0[k0.isin(set(kh))], posh[kh.isin(set(k0))]
    strict0 = set((pos0.record + "#" + pos0.row.astype(str))[(pos0.context == "consolidated") & isolated(pos0)])
    s0 = m0[(m0.record + "#" + m0.row.astype(str)).isin(strict0)]
    sh = mh[(mh.record + "#" + mh.row0.astype(int).astype(str)).isin(strict0)]
    strict_tested = lambda p: pd.concat([sleep(p[(p.context == "consolidated") & isolated(p)]), cons])
    tests = [("all windows (plain ROC-AUC)", "as tested", False, d0, dh),
             (STRICT, "as tested", True, strict_tested(pos0), strict_tested(posh)),
             ("all windows (plain ROC-AUC)", "matched events", False, pd.concat([m0, neg]), pd.concat([mh, neg])),
             (STRICT, "matched events", True, pd.concat([sleep(s0), cons]), pd.concat([sleep(sh), cons]))]
    return [{"config": name, "horizon_sec": h, "slice": sl, "events": ev,
             "auc_type": "within-stage" if strat else "plain ROC-AUC", **_change(a, b, strat, Wb, uniq)}
            for sl, ev, strat, a, b in tests]


def main() -> None:
    ap = argparse.ArgumentParser(description="E19 ablation with the E15 context definitions.")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--horizon", type=float, default=0.0, help="also test positives that end h s before onset")
    args = ap.parse_args()
    split = json.loads(config_for_run(WINDOW, "shhs2", design="v3").paths.split_path.read_text())
    files = [CACHE / f"{r}.npz" for r in sorted(split["test"]) if (CACHE / f"{r}.npz").exists()]
    meta = build_meta([f.stem for f in files], args.workers)
    published = pd.read_csv(OUT / "ablation_metrics.csv")
    device = torch.device(args.device)
    h = args.horizon
    if h > 0:
        hdir = REEVAL / f"h{h:g}"
        meta_h_path = hdir / "meta.parquet"
        if meta_h_path.exists():
            meta_h = pd.read_parquet(meta_h_path)
        else:
            parts = []
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(shifted_windows, f.stem, h) for f in files]
                for k, fut in enumerate(as_completed(futs), 1):
                    parts.append(fut.result())
                    if k % 50 == 0 or k == len(files):
                        print(f"shift h={h:g}: {k}/{len(files)}", flush=True)
            meta_h = pd.concat([p for p in parts if len(p)], ignore_index=True)
            meta_h.to_parquet(meta_h_path, index=False)
    rows, rows_h, pairs, checks = [], [], [], []
    for name in CONFIGS:
        d = score(name, files, device).merge(meta[["record", "row", "stage", "t_start", "prev_gap", "context"]],
                                             on=["record", "row"], how="left", validate="one_to_one")
        assert d.stage.notna().all()
        # 1) the saved model reproduces the published numbers
        for sl, keep in (("all test windows", np.ones(len(d), bool)),
                         (OLD_STRICT, (d.label == 0).values | (d.strict_old == 1).values)):
            auc, lo, hi = _boot(d.record.values[keep], d.label.values[keep], d.prob.values[keep])
            pub = published[(published.config == name) & (published.slice == sl)].iloc[0]
            checks.append({"config": name, "slice": sl, "reproduced": auc, "published": pub.roc_auc,
                           "abs_diff": abs(auc - pub.roc_auc)})
            print(f"check {name} {sl}: {auc:.4f} vs published {pub.roc_auc:.4f}", flush=True)
        # 2) E15 definitions
        base = {"config": name, "channels": "+".join(CONFIGS[name]), "patients": d.record.nunique()}
        rows += slices(d, base)
        # 3) positives h s before onset, same negatives
        if h > 0:
            sh = score_shifted(name, meta_h, hdir, device)
            dh = pd.concat([sh, d[d.label == 0]], ignore_index=True)
            rows_h += slices(dh, {**base, "horizon_sec": h})
            pairs += paired(d, dh, name, h)
    pd.DataFrame(rows).to_csv(OUT / "ablation_metrics_e15def.csv", index=False)
    pd.DataFrame(checks).to_csv(REEVAL / "reproduction_checks.csv", index=False)
    print(f"wrote {OUT / 'ablation_metrics_e15def.csv'}", flush=True)
    if h > 0:
        pd.DataFrame(rows_h).to_csv(OUT / f"ablation_metrics_e15def_h{h:g}.csv", index=False)
        pc = pd.DataFrame(pairs)
        pc.assign(p_holm=st.holm(pc.p.values)).to_csv(OUT / f"ablation_paired_change_h{h:g}.csv", index=False)
        print(f"wrote {OUT / f'ablation_metrics_e15def_h{h:g}.csv'} and the paired changes", flush=True)


@torch.no_grad()
def score_shifted(name: str, meta_h: pd.DataFrame, hdir, device) -> pd.DataFrame:
    """Score the moved positives with the saved model; rows keep their horizon-0 row index (row0)."""
    chans = CONFIGS[name]
    idx = [i for i, (n, _, _) in enumerate(CHANNELS) if n in chans]
    model = LateFusion(len(chans))
    model.load_state_dict(torch.load(OUT / f"{name}.pt", map_location="cpu"))
    model.to(device).eval()
    parts = []
    for rec, m in meta_h.groupby("record", sort=True):
        z = np.load(hdir / f"{rec}.npz", allow_pickle=False)
        x, mask = torch.from_numpy(z["x"][:, idx]), torch.from_numpy(z["mask"][:, idx])
        s = torch.sigmoid(model(x.to(device), mask.to(device))).cpu().numpy()
        parts.append(m.reset_index(drop=True).assign(prob=s))
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    main()
