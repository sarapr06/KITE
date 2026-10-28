"""Other signals on both SHHS visits (E22), and small models trained on windows that end before onset (E23).

E19/E21 (analysis.modality_ablation, modality_reeval, modality_signals) used SHHS2 only. This module
runs the same recipe on SHHS1 and SHHS2 from one code path:

Cache, one file per recording: pipeline_outputs/modality_ablation/cohorts2/<cohort>/cache/<record>.npz
  x, mask, label, stage, t_start, prev_gap, context   v3 10-s windows at onset, built exactly as
      modality_ablation.build_patient (same channels, 64 Hz, conditioning, seed, per-window z-score);
      prev_gap is inf for a positive with no earlier event that night and NaN for negatives;
      context = common.pre_event_context at the window end (patient-pass arousals, as v3_scores)
  x5, mask5, row0, t5, stage5, prev_gap5, context5     the positives moved 5 s earlier
      (modality_reeval.shifted_windows: v3 rules re-applied, a positive that breaks one is dropped)
For SHHS2 the onset windows are compared with the E19 cache (build log column same_as_e19).

Training (MPS): modality_signals.train (E19 recipe, 3 seeds) for every E19 and E21 config at onset
("train_h" 0); for emg, resp, spo2, eeg and all also on windows that end 5 s before onset ("train_h" 5:
each training/validation positive replaced by its moved version, dropped if it has none; negatives
unchanged). Every model is scored on the test windows at onset and with the positives 5 s earlier.

Evaluation (seed-averaged scores, as modality_signals): E15 slices with within-stage AUC and a B = 1000
subject bootstrap (modality_reeval.slices); recordings scored sleep/wake only are left out, as in v3_scores. Paired, one shared bootstrap per cohort:
  cohort_paired.csv     5-s change per config; drop-one contributions of spo2, ecg, eeg at onset and 5 s
  early_paired.csv      AUC(trained 5 s early) - AUC(trained at onset), on the same test windows
Holm within each file.

    python -m analysis.modality_cohort --phase build --cohort shhs1 --workers 6
    python -m analysis.modality_cohort --phase train --cohort shhs1 --device mps
    python -m analysis.modality_cohort --phase eval

cohorts2 is the SHHS1 re-run with the airflow channel fixed (modality_ablation.CHANNELS); its shhs2 is a link to
cohorts/shhs2, which the fix does not change. cohorts/ is the first run, kept unchanged.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch

from analysis import stats as st
from analysis.common import SLEEP_CODES, parse_annotations_full, pre_event_context, sleep_wake_only_records
from analysis.modality_ablation import (CACHE, CHANNELS, FS, OUT, WINDOW, LateFusion, _auc, _condition,
                                        _read_selected, _slice)
from analysis.modality_ablation import CONFIGS as E19_CONFIGS
from analysis.modality_reeval import STRICT, isolated, paired, slices
from analysis.modality_signals import CONFIGS as E21_CONFIGS
from analysis.modality_signals import NAMES, SEEDS, channel_idx, frames, predict, strict_auc, take, train
from analysis.v3_horizon import _change
from analysis.v3_scores import B, _rec_context, clusters
from pipeline.config import config_for_run
from pipeline.io.annotations import parse_annotations, parse_hypnogram
from pipeline.windows_v3 import _candidates, extract_windows_v3, stable_seed

ROOT = OUT / "cohorts2"
COHORTS = ("shhs1", "shhs2")
H = 5.0
CONFIGS = {**E19_CONFIGS, **E21_CONFIGS}
EARLY = ("emg", "resp", "spo2", "eeg", "all")
DROPS = ("spo2", "ecg", "eeg")


def cache_dir(cohort: str):
    return ROOT / cohort / "cache"


def model_path(cohort: str, name: str, train_h: float, seed: int):
    return ROOT / cohort / "models" / f"{name}_h{train_h:g}_s{seed}.pt"


# --- build -----------------------------------------------------------------

def build_record(record: str, cohort: str, split: str) -> dict:
    """One EDF read: onset windows and their 5-s-early positives (see module docstring)."""
    t_begin = time.time()
    out = {"record": record, "cohort": cohort, "split": split}
    try:
        cfg = config_for_run(WINDOW, cohort, design="v3")
        edf, xml = cfg.paths.edf_dir / f"{record}.edf", cfg.paths.annot_dir / f"{record}-nsrr.xml"
        if not edf.exists() or not xml.exists():
            return {**out, "status": "missing files"}
        raw = _read_selected(edf, NAMES)
        if "chin_emg" not in raw:
            return {**out, "status": "no chin EMG"}
        processed = {name: _condition(*raw[name], band) for name, _c, band in CHANNELS if name in raw}
        ann = parse_annotations_full(xml)
        events = parse_annotations(xml)
        hyp = parse_hypnogram(xml, record_sec=ann.record_sec)
        n = int(processed["chin_emg"].size)
        wins = extract_windows_v3(n, FS, events, hyp, cfg, np.random.default_rng(stable_seed(record, WINDOW, "v3")))
        present = np.array([1.0 if nm in processed else 0.0 for nm in NAMES], np.float32)
        L = int(WINDOW * FS)

        def cube_at(t0):
            cube = np.zeros((len(NAMES), L), np.float32)
            for i, nm in enumerate(NAMES):
                if nm not in processed:
                    continue
                sl = _slice(processed[nm], t0, WINDOW)
                if sl is None or sl.size != L:
                    return None
                cube[i] = sl
            return cube * present[:, None]

        rows, cubes = [], []
        for w in wins:
            c = cube_at(w.t_start)
            if c is None:
                continue
            cubes.append(c)
            rows.append((int(w.label), int(w.stage), float(w.t_start), float(w.prev_gap) if w.label == 1 else np.nan))
        if not rows:
            return {**out, "status": "no windows"}
        ar, hyp_pass = _rec_context(record)
        label, stage, t_start, prev_gap = (np.array(c) for c in zip(*rows))
        context = np.array([pre_event_context(t + WINDOW, ar, hyp_pass) for t in t_start])

        pos_h, _ = _candidates(n, FS, events, hyp, cfg, np.random.default_rng(stable_seed(record, WINDOW, "v3", H)), H)
        by_start = {x.start_idx: x for x in pos_h}
        shift = int(round(H * FS))
        r5, c5 = [], []
        for j in np.flatnonzero(label == 1):
            x = by_start.get(int(round(t_start[j] * FS)) - shift)
            c = None if x is None else cube_at(x.t_start)
            if c is None:
                continue
            c5.append(c)
            r5.append((j, int(x.stage), float(x.t_start), float(x.prev_gap)))
        row0, stage5, t5, gap5 = (np.array(c) for c in zip(*r5)) if r5 else (np.zeros(0, int),) * 4
        ctx5 = np.array([pre_event_context(t + WINDOW, ar, hyp_pass) for t in t5], dtype=str)
        x = np.stack(cubes)
        if cohort == "shhs2" and (CACHE / f"{record}.npz").exists():
            z = np.load(CACHE / f"{record}.npz", allow_pickle=False)
            same_rows = len(z["label"]) == len(label) and np.array_equal(z["label"], label)
            out["same_as_e19"] = bool(same_rows and np.array_equal(z["x"], x) and np.array_equal(z["mask"][0], present))
            out["max_abs_diff_e19"] = float(np.abs(z["x"] - x).max()) if same_rows else None
        dest = cache_dir(cohort) / f"{record}.npz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dest, x=x, mask=np.repeat(present[None], len(label), 0), label=label.astype(np.int8),
            stage=stage.astype(np.int8), t_start=t_start, prev_gap=prev_gap.astype(np.float64), context=context,
            x5=np.stack(c5) if c5 else np.zeros((0, len(NAMES), L), np.float32),
            mask5=np.repeat(present[None], len(r5), 0), row0=row0.astype(np.int64), stage5=stage5.astype(np.int8),
            t5=t5.astype(np.float64), prev_gap5=gap5.astype(np.float64), context5=ctx5, split=split)
        out.update(status="ok", n=len(label), n_pos=int(label.sum()), n_pos5=len(r5),
                   channels="+".join(nm for nm in NAMES if nm in processed), seconds=round(time.time() - t_begin, 1))
    except Exception as exc:  # logged per record
        out.update(status="error", error=f"{exc}\n{traceback.format_exc()}")
    return out


def build_log(cohort: str):
    return ROOT / cohort / "build_log.jsonl"


def build(cohort: str, workers: int, limit: int) -> None:
    split = json.loads(config_for_run(WINDOW, cohort, design="v3").paths.split_path.read_text())
    todo = [(r, name) for name, ids in split.items() for r in (sorted(ids)[:limit] if limit else sorted(ids))]
    done = set()
    if build_log(cohort).exists():
        done = {json.loads(line)["record"] for line in build_log(cohort).read_text().splitlines() if line.strip()
                and json.loads(line)["status"] != "error"}
    todo = [t for t in todo if t[0] not in done]
    print(f"build {cohort}: {len(todo)} records ({len(done)} already built)", flush=True)
    build_log(cohort).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(build_log(cohort), "a") as fh, ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(build_record, r, cohort, s) for r, s in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            if res["status"] == "error":
                print(f"[{k}/{len(todo)}] {res['record']} ERROR {res['error'].splitlines()[0]}", flush=True)
            elif k % 100 == 0 or k == len(todo) or res.get("same_as_e19") is False:
                print(f"[{k}/{len(todo)}] {res['record']} {res['status']} n={res.get('n')} pos {res.get('n_pos')} -> "
                      f"{res.get('n_pos5')} same_as_e19={res.get('same_as_e19')} ({time.time() - t0:.0f}s)", flush=True)


def read_build_log(cohort: str) -> pd.DataFrame:
    df = pd.DataFrame([json.loads(line) for line in build_log(cohort).read_text().splitlines() if line.strip()])
    return df.drop_duplicates("record", keep="last")


# --- load ------------------------------------------------------------------

def files_by_split(cohort: str, limit: int = 0) -> dict:
    split = json.loads(config_for_run(WINDOW, cohort, design="v3").paths.split_path.read_text())
    d = cache_dir(cohort)
    files = {k: [d / f"{r}.npz" for r in sorted(ids) if (d / f"{r}.npz").exists()] for k, ids in split.items()}
    return {k: v[:limit] for k, v in files.items()} if limit else files


def load(files, train_h: float = 0.0) -> dict:
    """In-memory arrays; with train_h = 5 the positives are the moved ones (row = onset row index)."""
    def one(f):
        z = np.load(f, allow_pickle=False)
        if train_h == 0:
            x, mask, label, row = z["x"], z["mask"], z["label"], np.arange(len(z["label"]))
        else:
            neg = z["label"] == 0
            x = np.concatenate([z["x"][neg], z["x5"]])
            mask = np.concatenate([z["mask"][neg], z["mask5"]])
            label = np.r_[np.zeros(neg.sum(), np.int8), np.ones(len(z["row0"]), np.int8)]
            row = np.r_[np.flatnonzero(neg), z["row0"]]
        return x, mask, label.astype(np.float32), np.array([f.stem] * len(label)), row

    # Filled into one preallocated array per field: concatenating the parts would need twice the memory.
    def size(f):
        z = np.load(f, allow_pickle=False)
        return len(z["label"]) if train_h == 0 else int((z["label"] == 0).sum()) + len(z["row0"])

    with ThreadPoolExecutor(max_workers=8) as ex:
        sizes = list(ex.map(size, files))
    offsets = np.r_[0, np.cumsum(sizes)]
    out = {"x": np.empty((offsets[-1], len(NAMES), int(WINDOW * FS)), np.float32),
           "mask": np.empty((offsets[-1], len(NAMES)), np.float32), "label": np.empty(offsets[-1], np.float32),
           "record": np.empty(offsets[-1], dtype=object), "row": np.empty(offsets[-1], np.int64)}

    def fill(i):
        a, b = offsets[i], offsets[i + 1]
        for k, v in zip(("x", "mask", "label", "record", "row"), one(files[i])):
            out[k][a:b] = v

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(fill, range(len(files))))
    out["record"] = out["record"].astype(str)
    return out


def test_meta(files) -> tuple[pd.DataFrame, pd.DataFrame]:
    """meta (onset windows) and meta_h (moved positives) in the format of modality_signals.frames."""
    m0, m5 = [], []
    for f in files:
        z = np.load(f, allow_pickle=False)
        m0.append(pd.DataFrame({"record": f.stem, "row": np.arange(len(z["label"])), "label": z["label"].astype(int),
                                "stage": z["stage"].astype(int), "t_start": z["t_start"], "prev_gap": z["prev_gap"],
                                "context": z["context"]}))
        m5.append(pd.DataFrame({"record": f.stem, "row0": z["row0"], "label": 1, "stage": z["stage5"].astype(int),
                                "t_start": z["t5"], "prev_gap": z["prev_gap5"], "context": z["context5"]}))
    return pd.concat(m0, ignore_index=True), pd.concat(m5, ignore_index=True)


# --- train and score --------------------------------------------------------

def run_training(cohort: str, device, limit: int, configs, seeds, train_only: bool = False) -> None:
    """Train missing models, then score all of them on the test windows. train_only (for parallel jobs, which
    would overwrite each other's scores.parquet) stops after training and writes its own training log."""
    files = files_by_split(cohort, limit)
    out = ROOT / cohort / ("smoke" if limit else "")
    (ROOT / cohort / "models").mkdir(parents=True, exist_ok=True)
    if not train_only:
        te, te5 = load(files["test"]), load(files["test"], H)
        pos5 = te5["label"] == 1
    scores, logs = [], []
    for train_h in (0.0, H):
        jobs = [(n, s) for n in configs for s in seeds if train_h == 0 or n in EARLY]
        if not jobs:
            continue
        t0 = time.time()
        data = {k: load(files[k], train_h) for k in ("train", "val")}
        print(f"{cohort} train_h={train_h:g}: {({k: len(v['label']) for k, v in data.items()})} loaded in "
              f"{time.time() - t0:.0f}s", flush=True)
        for name, seed in jobs:
            path = model_path(cohort, name, train_h, seed) if not limit else out / f"{name}_h{train_h:g}_s{seed}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                state = torch.load(path, map_location="cpu")
            else:
                state, log = train(name, seed, data, device, chans=CONFIGS[name])
                torch.save(state, path)
                logs += [dict(r, cohort=cohort, train_h=train_h) for r in log]
            if train_only:
                continue
            idx = channel_idx(CONFIGS[name])
            model = LateFusion(len(idx))
            model.load_state_dict(state)
            model.to(device)
            p0 = predict(model, take(te["x"], idx), take(te["mask"], idx), device)
            p5 = predict(model, take(te5["x"][pos5], idx), take(te5["mask"][pos5], idx), device)
            base = {"cohort": cohort, "config": name, "train_h": train_h, "seed": seed}
            scores.append(pd.DataFrame({**base, "horizon_sec": 0.0, "record": te["record"], "row": te["row"],
                                        "label": te["label"].astype(int), "prob": p0}))
            scores.append(pd.DataFrame({**base, "horizon_sec": H, "record": te5["record"][pos5],
                                        "row": te5["row"][pos5], "label": 1, "prob": p5}))
            print(f"{cohort} {name} train_h={train_h:g} s{seed}: test AUC at onset {_auc(te['label'], p0):.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        del data
    out.mkdir(parents=True, exist_ok=True)
    if not train_only:
        pd.concat(scores, ignore_index=True).to_parquet(out / "scores.parquet", index=False)
    if logs:
        log_path = out / ("train_log.csv" if not train_only else f"train_log_{'+'.join(configs)}_s{'+'.join(map(str, seeds))}.csv")
        pd.DataFrame(logs).to_csv(log_path, mode="a", index=False, header=not log_path.exists())


# --- evaluate ---------------------------------------------------------------

def strict_set(d: pd.DataFrame) -> pd.DataFrame:
    sleep = lambda x: x[x.stage.isin(SLEEP_CODES)]
    pos, neg = d[d.label == 1], d[d.label == 0]
    return pd.concat([sleep(pos[(pos.context == "consolidated") & isolated(pos)]), sleep(neg[neg.context == "consolidated"])])


def evaluate(sub: str = "") -> None:
    rows, pairs, early = [], [], []
    for cohort in COHORTS:
        base_dir = ROOT / cohort / sub
        if not (base_dir / "scores.parquet").exists():
            print(f"skip {cohort}: no scores", flush=True)
            continue
        sc = pd.read_parquet(base_dir / "scores.parquet")
        sc = sc[~sc.record.isin(sleep_wake_only_records())]  # as v3_scores (context is undefined there)
        meta, meta_h = test_meta(sorted({cache_dir(cohort) / f"{r}.npz" for r in sc.record.unique()}))
        fr = {}
        for train_h in sorted(sc.train_h.unique()):
            s_h = sc[sc.train_h == train_h]
            for name in s_h.config.unique():
                d0, d5 = frames(s_h, meta, meta_h, name)  # "row" of a moved positive is its onset row
                fr[(train_h, name)] = (d0, d5)
                b = {"cohort": cohort, "config": name, "channels": "+".join(CONFIGS[name]), "train_h": train_h,
                     "seeds": s_h[s_h.config == name].seed.nunique()}
                for h, d in ((0.0, d0), (H, d5)):
                    r = slices(d, {**b, "horizon_sec": h})
                    per_seed = [strict_auc(frames(s_h, meta, meta_h, name, seed)[0 if h == 0 else 1])
                                for seed in sorted(s_h[s_h.config == name].seed.unique())]
                    for x in r:
                        if x["slice"] == STRICT:
                            x.update(seed_min=min(per_seed), seed_max=max(per_seed))
                    rows += r
                if train_h == 0:
                    pairs += [dict(p, cohort=cohort, comparison="5 s before minus at onset")
                              for p in paired(d0, d5, name, H)]
        uniq = np.unique(clusters(meta.record.values))
        Wb = st.replicate_weights(len(uniq), B, st.SEED)
        tests = (("all windows (plain ROC-AUC)", lambda d: d, False), (STRICT, strict_set, True))
        if (0.0, "all") in fr:
            for drop in DROPS:
                if (0.0, f"all_no_{drop}") not in fr:
                    continue
                for i, h in enumerate((0.0, H)):
                    full, minus = fr[(0.0, "all")][i], fr[(0.0, f"all_no_{drop}")][i]
                    for sl, sel, strat in tests:
                        pairs.append({"cohort": cohort, "config": f"all vs all_no_{drop}", "horizon_sec": h, "slice": sl,
                                      "events": "same windows", "auc_type": "within-stage" if strat else "plain ROC-AUC",
                                      **_change(sel(minus), sel(full), strat, Wb, uniq),
                                      "comparison": f"contribution of {drop} (all minus all_no_{drop})"})
        for name in EARLY:
            if (H, name) not in fr or (0.0, name) not in fr:
                continue
            for i, h in enumerate((0.0, H)):
                at0, at5 = fr[(0.0, name)][i], fr[(H, name)][i]
                for sl, sel, strat in tests:
                    early.append({"cohort": cohort, "config": name, "test_horizon_sec": h, "slice": sl,
                                  "auc_type": "within-stage" if strat else "plain ROC-AUC",
                                  **_change(sel(at0), sel(at5), strat, Wb, uniq),
                                  "comparison": "trained 5 s early minus trained at onset (same test windows)"})
    dest = ROOT / sub if sub else ROOT
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest / "cohort_metrics.csv", index=False)
    early = [{{"auc_h0": "auc_trained_onset", "auc_h": "auc_trained_early", "n_pos_h0": "n_pos"}.get(k, k): v
              for k, v in r.items() if k != "n_pos_h"} for r in early]
    for nm, part in (("cohort_paired.csv", pairs), ("early_paired.csv", early)):
        if part:
            pc = pd.DataFrame(part)
            pc.assign(p_holm=st.holm(pc.p.values)).to_csv(dest / nm, index=False)
    print(f"wrote {dest / 'cohort_metrics.csv'}, cohort_paired.csv, early_paired.csv", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Other signals on both visits, and models trained 5 s before onset.")
    ap.add_argument("--phase", choices=["build", "train", "eval"], required=True)
    ap.add_argument("--cohort", choices=COHORTS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int, default=0, help="records per split (dry run)")
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    ap.add_argument("--train-only", action="store_true", help="train missing models, no scoring (parallel jobs)")
    args = ap.parse_args()
    if args.phase == "build":
        build(args.cohort, args.workers, args.limit)
    elif args.phase == "train":
        run_training(args.cohort, torch.device(args.device), args.limit, args.configs, args.seeds, args.train_only)
    else:
        evaluate("smoke" if args.limit else "")


if __name__ == "__main__":
    main()
