"""Vetter et al. (2023, medRxiv 10.1101/2023.03.14.23287021) neural additive model on SHHS (E27).

The paper predicted individual apneas/hypopneas in 19 infants with Robin sequence (average leave-one-out
AUC 0.80). This re-implements their method from their code (github.com/mackelab/neonatal_apnea_prediction,
which differs from the paper text in places; the code wins):

Windows ("paper" design, their create_time_windows)
  The night is cut at every apnea/hypopnea (all four kinds; SHHS has no movement annotation, their only
  other cut). In every event-free stretch except the last one of the night, one target window of 30 s
  ends `lag` s before the next event (15 s in the main analysis), if the stretch is long enough; control
  windows tile, without overlap and from the end, the part of a stretch at least 3 min from both of its
  ends. Wake is not excluded and nothing is matched.

Preprocessing (their feature_extraction, applied per window)
  airflow (their nasal pressure) and thorax + abdomen effort: anti-aliased downsampling to 5 Hz
  (scipy.signal.decimate: 8th-order Chebyshev I, zero phase; SHHS2 sites recorded at 8 Hz use
  resample_poly instead), z-scored per window; effort = z(z(thorax) + z(abdomen)).
  heart rate and SpO2 (native 1 Hz): range-normalised 50-240 bpm and 60-100 % to [-1, 1].
  SHHS has no photoplethysmogram or PCO2, so the model has 4 of their 6 inputs. Airflow is the
  thermistor (or the "NEW AIR" channel where AIRFLOW is missing, as E19), not a nasal-pressure cannula.
  Heart rate is the H.R. channel (SHHS1) or the oximeter pulse rate PR (SHHS2).

Model and training (their NeuralAdditiveModel / GlobalAveragePooling, config/network/nam.yaml)
  One fully convolutional net per signal (3 conv + BN + ReLU blocks and a final conv, 20 channels,
  kernel 17 for the 5 Hz signals and 11 for the 1 Hz ones), global average pooling, a linear read-out to
  one logit; the logits are summed with a learned weight each plus a bias. BCE, AdamW (lr 1e-4, weight
  decay 0.01), batch 64, 10 epochs, last epoch kept; every epoch draws a class-balanced subsample of each
  training recording (their MultiDatasetBalancedSampler). Seeds 0, 1, 2; scores are seed-averaged.
  Single-signal nets ("gap_<signal>") as their single-modality analysis.

Differences that are ours: the v3 patient split of each visit (train / validation / test) instead of
leave-one-out over 19 infants; validation is only reported.

The same model is also trained on our windows ("v3w10": the v3 windows of E19/E22, 10 s, ending at onset;
"v3w30": v3 rules with 30-s windows), and scored on positives moved 5 s (v3w10) or 15 s (v3w30) before
onset with the same negatives, as analysis.v3_horizon.

Evaluation: plain ROC-AUC and the paper's mean per-recording AUC (test recordings with both classes),
the within-stage AUC on sleep windows, and the strictest test (consolidated positives with no event in the
120 s before the window against consolidated negatives, within stage); subject bootstrap B = 1000.

Outputs
  cache/vetter/<cohort>/<design>/<record>.npz                       preprocessed windows
  pipeline_outputs/vetter2/<run>/<cohort>/s<seed>/model.pt, train_log.csv
  pipeline_outputs/vetter2/predictions/<cohort>_<run>.parquet        seed-averaged test/val scores (+ logits)
  pipeline_outputs/vetter2/vetter_metrics.csv, vetter_windows.csv

    python -m analysis.vetter_nam --phase build --cohort shhs2 --workers 180
    python -m analysis.vetter_nam --phase train --cohort shhs2 --run paper_lag15
    python -m analysis.vetter_nam --phase eval
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import SLEEP_CODES, parse_annotations_full, pre_event_context, sleep_wake_only_records, window_stage
from pipeline.config import PROJECT_ROOT, config_for_run
from pipeline.io import annotation_for, load_channels, parse_annotations
from pipeline.io.annotations import parse_hypnogram
from pipeline.io.edf import find_channel, read_channel_fast, read_edf_header
from pipeline.windows_v3 import _candidates, extract_windows_v3, stable_seed

# v2: airflow channel order fixed. cache/vetter and pipeline_outputs/vetter are the first run, which took the dead
# SHHS1 "AIRFLOW" channel on about two thirds of visit-1 nights; kept unchanged.
CACHE = PROJECT_ROOT / "cache" / "vetter2"
OUT = PROJECT_ROOT / "pipeline_outputs" / "vetter2"
PRED = OUT / "predictions"
COHORTS = ("shhs1", "shhs2")
SIGNALS = ("airflow", "effort", "hr", "spo2")
RATE = {"airflow": 5, "effort": 5, "hr": 1, "spo2": 1}
KERNEL = {"airflow": 17, "effort": 17, "hr": 11, "spo2": 11}
# SHHS1 nights that carry "AIRFLOW" next to a second airflow label have a dead "AIRFLOW" channel (no breathing
# rhythm, analysis.airflow_check); the second one is the airflow. SHHS2 has only "AIRFLOW", and it works.
CHANNELS = {"airflow": ["NEW AIR", "New Air", "NEWAIR", "New A/F", "AUX", "AIRFLOW"], "thorax": ["THOR RES"],
            "abdomen": ["ABDO RES"], "hr": ["H.R.", "PR"], "spo2": ["SaO2", "SAO2", "SpO2"]}
RANGES = {"hr": (50.0, 240.0), "spo2": (60.0, 100.0)}
PAPER_W, AWAY = 30.0, 180.0
LAGS = (0.0, 15.0, 30.0, 60.0, 90.0, 120.0, 150.0)
V3 = {"v3w10": (10.0, 5.0), "v3w30": (30.0, 15.0)}   # design -> (window, moved-positive horizon)
SEEDS = (0, 1, 2)
EPOCHS, BATCH, LR, WD = 10, 64, 1e-4, 0.01
B = 1000


# --- preprocessing (their feature_extraction) ---------------------------------

def standardize(x: np.ndarray) -> np.ndarray:
    s = np.std(x)
    return (x - np.mean(x)) / (s if s > 0 else 1.0)


def normalize_range(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return 2.0 * (x - lo) / (hi - lo) - 1.0


def to_5hz(x: np.ndarray, fs: float) -> np.ndarray:
    from scipy.signal import decimate, resample_poly

    if fs == 10:
        return decimate(x, 2)
    if fs == 5:
        return x
    return resample_poly(x, 5, int(round(fs)))


def preprocess(raw: dict, t0: float, w: float) -> dict | None:
    """One window [t0, t0 + w) of every input, as the paper's code prepares it; None if it runs off the end."""
    def cut(key):
        x, fs = raw[key]
        i0, n = int(round(t0 * fs)), int(round(w * fs))
        return (x[i0:i0 + n], fs) if i0 >= 0 and i0 + n <= len(x) else (None, fs)

    seg = {k: cut(k) for k in raw}
    if any(v[0] is None for v in seg.values()):
        return None
    return {"airflow": standardize(to_5hz(*seg["airflow"])),
            "effort": standardize(standardize(to_5hz(*seg["thorax"])) + standardize(to_5hz(*seg["abdomen"]))),
            "hr": normalize_range(seg["hr"][0], *RANGES["hr"]),
            "spo2": normalize_range(seg["spo2"][0], *RANGES["spo2"])}


# --- windows ---------------------------------------------------------------

def paper_windows(resp, record_sec: float):
    """(t_start, label, lag, onset) of their design: targets per event-free stretch and lag, then controls."""
    ev = sorted(resp, key=lambda e: e.start)
    stretches, prev_end = [], 0.0
    for e in ev:  # event-free stretches that end at an event (their slice_ls[:-1] drops the last one)
        if e.start > prev_end:
            stretches.append((prev_end, e.start))
        prev_end = max(prev_end, e.start + e.duration)
    out = []
    for s, e in stretches:
        for lag in LAGS:
            if e - s >= lag + PAPER_W:
                out.append((e - lag - PAPER_W, 1, lag, e))
        lo, hi = s + AWAY, e - AWAY
        k = int((hi - lo) // PAPER_W) if e - s >= AWAY + PAPER_W else 0
        out += [(hi - (i + 1) * PAPER_W, 0, -1.0, np.nan) for i in range(max(k, 0))]
    return out, stretches


def _gap(t: float, ends: np.ndarray) -> float:
    """Seconds since the last event ended before t (inf if none)."""
    m = ends[ends <= t + 1e-9]
    return float(t - m.max()) if m.size else np.inf


def build_record(record: str) -> dict:
    cohort = record.split("-")[0]
    out = {"record": record}
    try:
        cfg10 = config_for_run(10.0, cohort, design="v3")
        edf = cfg10.paths.edf_dir / f"{record}.edf"
        xml = annotation_for(record, cfg10)
        h = read_edf_header(edf)
        raw = {}
        for key, cands in CHANNELS.items():
            ch = find_channel(h["labels"], cands)
            if ch is None:
                out["error"] = f"no {key} channel"
                return out
            raw[key] = read_channel_fast(edf, ch, h)
            out[f"ch_{key}"] = ch
        out["fs_airflow"] = raw["airflow"][1]
        ann = parse_annotations_full(xml)
        hyp, ar = ann.hypnogram, ann.arousals
        # events that end an event-free gap: as the v3 guard, respiratory events and "Unsure" ones
        ends = np.array([e.end for e in ann.resp] + [s + d for s, d in ann.unsure])
        ctx = lambda t: pre_event_context(t, ar, hyp)

        def store(design, rows):
            win = [(r, preprocess(raw, r["t_start"], r["w"])) for r in rows]
            win = [(r, x) for r, x in win if x is not None]
            d = CACHE / cohort / design
            d.mkdir(parents=True, exist_ok=True)
            if not win:
                return 0
            arrays = {s: np.stack([x[s] for _, x in win]).astype(np.float32) for s in SIGNALS}
            meta = {k: np.array([r[k] for r, _ in win]) for k in ("t_start", "label", "lag", "stage", "context",
                                                                  "gap_onset", "event_type")}
            np.savez(d / f"{record}.npz", **arrays, **meta)
            return len(win)

        # their design
        wins, _ = paper_windows(ann.resp, ann.record_sec or len(raw["spo2"][0]))
        kinds = {round(e.start + 0.0, 4): e.kind for e in ann.resp}
        rows = []
        for t0, lab, lag, onset in wins:
            end = t0 + PAPER_W
            ref = onset if lab == 1 else end
            rows.append({"t_start": t0, "w": PAPER_W, "label": lab, "lag": lag, "stage": window_stage(hyp, t0, end)[0],
                         "context": ctx(ref), "gap_onset": _gap(ref, ends),
                         "event_type": kinds.get(round(onset, 4), "?") if lab == 1 else "normal"})
        out["paper"] = store("paper", rows)

        # v3 rules (E19/E22 windows at 10 s), positives also moved h s earlier with the same negatives
        events, hyp_p = parse_annotations(xml), parse_hypnogram(xml)
        emg, fs = load_channels(edf, ("emg",), cfg10)["emg"]
        for design, (w, hmove) in V3.items():
            cfg = config_for_run(w, cohort, design="v3")
            wins0 = extract_windows_v3(len(emg), fs, events, hyp_p, cfg, np.random.default_rng(stable_seed(record, w, "v3")))
            pos_h, _ = _candidates(len(emg), fs, events, hyp_p, cfg, np.random.default_rng(stable_seed(record, w, "v3", hmove)),
                                   hmove)
            by_start = {x.start_idx: x for x in pos_h}
            shift = int(round(hmove * fs))
            rows = []
            for x in wins0:
                onset = x.t_start + w
                ref = onset if x.label == 1 else x.t_start + w
                base = {"w": w, "label": x.label, "stage": int(x.stage), "context": ctx(ref),
                        "gap_onset": _gap(onset, ends) if x.label == 1 else np.nan, "event_type": x.event_type}
                rows.append({**base, "t_start": x.t_start, "lag": 0.0 if x.label == 1 else -1.0})
                y = by_start.get(x.start_idx - shift) if x.label == 1 else None
                if y is not None:
                    rows.append({**base, "t_start": y.t_start, "lag": hmove})
            out[design] = store(design, rows)
            out[f"{design}_t_start_h0"] = [round(x.t_start, 4) for x in wins0[:3]]
    except Exception as exc:  # logged per record
        out["error"] = f"{exc}\n{traceback.format_exc()}"
    return out


def records(cohort: str) -> list:
    cfg = config_for_run(10.0, cohort, design="v3")
    return sorted(p.stem for p in cfg.paths.edf_dir.glob(f"{cohort}-*.edf"))


def build(cohort: str, workers: int, limit: int) -> None:
    log = CACHE / cohort / "build_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    done = {r["record"] for r in map(json.loads, log.read_text().splitlines()) if "error" not in r} if log.exists() else set()
    todo = [r for r in records(cohort) if r not in done][: limit or None]
    print(f"build {cohort}: {len(todo)} records ({len(done)} done)", flush=True)
    t0 = time.time()
    with open(log, "a") as fh, ProcessPoolExecutor(max_workers=workers) as ex:
        for k, fut in enumerate(as_completed([ex.submit(build_record, r) for r in todo]), 1):
            res = fut.result()
            fh.write(json.dumps(res, default=str) + "\n")
            fh.flush()
            if "error" in res:
                print(f"[{k}/{len(todo)}] {res['record']} ERROR {res['error'].splitlines()[0]}", flush=True)
            elif k % 250 == 0 or k == len(todo):
                print(f"[{k}/{len(todo)}] {res['record']} ({time.time() - t0:.0f}s)", flush=True)


# --- model (their src/modules.py) ---------------------------------------------

def _nets():
    import torch
    import torch.nn as nn

    class GlobalAveragePooling(nn.Module):
        def __init__(self, hidden=20, kernel=17):
            super().__init__()
            pad = (kernel - 1) // 2
            block = lambda cin: [nn.Conv1d(cin, hidden, kernel, padding=pad), nn.BatchNorm1d(hidden), nn.ReLU()]
            self.conv_pool = nn.Sequential(*block(1), *block(hidden), *block(hidden))
            self.final_conv = nn.Conv1d(hidden, hidden, kernel, padding=pad)
            self.lin_comb = nn.Linear(hidden, 1)

        def forward_logit(self, x):
            return self.lin_comb(torch.mean(self.final_conv(self.conv_pool(x)), dim=2))

    class NeuralAdditiveModel(nn.Module):
        def __init__(self, signals):
            super().__init__()
            self.signals = list(signals)
            self.module_list = nn.ModuleList([GlobalAveragePooling(kernel=KERNEL[s]) for s in signals])
            self.multiplier_list = nn.ParameterList([nn.Parameter(torch.tensor([1.0])) for _ in signals])
            self.bias = nn.Parameter(torch.tensor([0.0]))

        def logits(self, xs):
            return [m * mod.forward_logit(x) for mod, m, x in zip(self.module_list, self.multiplier_list, xs)]

        def forward(self, xs):
            return torch.sigmoid(torch.stack(self.logits(xs)).sum(dim=0) + self.bias)

    return NeuralAdditiveModel


def run_spec(run: str):
    """'paper_lag15' / 'paper_lag15_gap_spo2' / 'v3w10' / 'v3w30_gap_airflow' -> (design, train lag, signals, test lags)."""
    sig = list(SIGNALS)
    if "_gap_" in run:
        run, s = run.split("_gap_")
        sig = [s]
    if run.startswith("paper_lag"):
        lag = float(run[len("paper_lag"):])
        return "paper", lag, sig, [lag]
    w, hmove = V3[run]
    return run, 0.0, sig, [0.0, hmove]


def split_of(cohort: str, split_file: str | None = None) -> dict:
    p = Path(split_file) if split_file else config_for_run(10.0, cohort, design="v3").paths.split_path
    s = json.loads(p.read_text())
    return {k: sorted(set(s[k])) for k in ("train", "val", "test")}


def load(cohort: str, design: str, recs, lags, signals) -> dict:
    """Windows of the given recordings: controls plus positives at the given lags."""
    from concurrent.futures import ThreadPoolExecutor

    def one(r):
        p = CACHE / cohort / design / f"{r}.npz"
        if not p.exists():
            return None
        z = np.load(p)
        keep = (z["label"] == 0) | np.isin(z["lag"], lags)
        return {**{s: z[s][keep] for s in signals},
                **{k: z[k][keep] for k in ("label", "lag", "stage", "context", "gap_onset", "t_start", "event_type")},
                "record": np.full(int(keep.sum()), r)}

    with ThreadPoolExecutor(16) as ex:
        parts = [p for p in ex.map(one, recs) if p is not None]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def train(cohort: str, run: str, seed: int, device: str, split_file: str | None, limit: int) -> None:
    import torch

    design, lag, signals, test_lags = run_spec(run)
    dest = OUT / ("smoke" if limit else "") / run / cohort / f"s{seed}"
    if (dest / "model.pt").exists():
        print(f"{cohort} {run} s{seed}: already trained", flush=True)
        return
    sp = split_of(cohort, split_file)
    if limit:
        sp = {k: v[:limit] for k, v in sp.items()}
    tr = load(cohort, design, sp["train"], [lag], signals)
    print(f"{cohort} {run} s{seed}: {len(tr['label'])} training windows ({int(tr['label'].sum())} positive), "
          f"{len(set(tr['record']))} recordings", flush=True)
    torch.set_num_threads(int(os.environ.get("VETTER_THREADS", "4")))  # tiny convs: more threads only add overhead
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = _nets()(signals).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    lossf = torch.nn.BCELoss()
    X = [torch.from_numpy(tr[s]).unsqueeze(1) for s in signals]
    y = torch.from_numpy(tr["label"].astype(np.float32)).unsqueeze(1)
    _, rec_idx = np.unique(tr["record"], return_inverse=True)
    groups = [np.flatnonzero(rec_idx == g) for g in range(rec_idx.max() + 1)]
    log = []
    for epoch in range(EPOCHS):
        net.train()
        idx = []
        for g in groups:  # their BalancedSampler: weights 1/class count, 2 x minority draws without replacement
            lab = tr["label"][g]
            n1, n0 = int(lab.sum()), int(len(lab) - lab.sum())
            if not n1 or not n0:
                continue
            wts = np.where(lab == 1, 1.0 / n1, 1.0 / n0)
            idx.append(rng.choice(g, size=2 * min(n1, n0), replace=False, p=wts / wts.sum()))
        idx = rng.permutation(np.concatenate(idx))
        t0, tot = time.time(), 0.0
        for b in range(0, len(idx), BATCH):
            j = torch.from_numpy(idx[b:b + BATCH])
            p = net([x[j].to(device) for x in X])
            loss = lossf(p, y[j].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
        log.append({"epoch": epoch + 1, "loss": tot / len(idx), "windows": len(idx), "sec": time.time() - t0})
        print(f"{cohort} {run} s{seed} epoch {epoch + 1}: loss {tot / len(idx):.4f} on {len(idx)} windows "
              f"({time.time() - t0:.0f}s)", flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(dest / "train_log.csv", index=False)
    torch.save(net.state_dict(), dest / "model.pt")
    for part in ("val", "test"):
        d = load(cohort, design, sp[part], test_lags, signals)
        prob, logits = score(net, d, signals, device)
        df = pd.DataFrame({k: d[k] for k in ("record", "t_start", "label", "lag", "stage", "context", "gap_onset",
                                             "event_type")}).assign(split=part, prob=prob)
        for s, lg in zip(signals, logits):
            df[f"logit_{s}"] = lg
        df.to_parquet(dest / f"{part}.parquet", index=False)


def score(net, d: dict, signals, device: str, batch: int = 4096):
    import torch

    net.eval()
    probs, logits = [], []
    with torch.no_grad():
        for b in range(0, len(d["label"]), batch):
            xs = [torch.from_numpy(d[s][b:b + batch]).unsqueeze(1).to(device) for s in signals]
            lg = net.logits(xs)
            probs.append(torch.sigmoid(torch.stack(lg).sum(0) + net.bias).cpu().numpy().ravel())
            logits.append(np.stack([l.cpu().numpy().ravel() for l in lg]))
    return np.concatenate(probs), np.concatenate(logits, axis=1)


# --- evaluate ----------------------------------------------------------------

def seed_average(run: str, cohort: str, smoke: bool = False) -> pd.DataFrame | None:
    root = OUT / ("smoke" if smoke else "") / run / cohort
    fr = [pd.read_parquet(p) for p in sorted(root.glob("s*/test.parquet"))]
    if not fr:
        return None
    keys = ["record", "t_start", "label", "lag"]
    base = fr[0].drop(columns=[c for c in fr[0] if c == "prob" or c.startswith("logit_")])
    num = [c for c in fr[0] if c == "prob" or c.startswith("logit_")]
    avg = pd.concat([f[keys + num] for f in fr]).groupby(keys, as_index=False)[num].mean()
    return base.merge(avg, on=keys, validate="one_to_one").assign(n_seeds=len(fr))


def evaluate(smoke: bool = False) -> None:
    from analysis import stats as st
    from analysis.v3_scores import clusters, roc_auc_ci

    sw = sleep_wake_only_records()
    rows, comp = [], []
    root = OUT / ("smoke" if smoke else "")
    runs = sorted({p.parents[2].name for p in root.glob("*/*/s*/test.parquet")} - {"smoke"})
    for run in runs:
        design, _, signals, test_lags = run_spec(run)
        w = PAPER_W if design == "paper" else V3[design][0]
        for cohort in COHORTS:
            d = seed_average(run, cohort, smoke)
            if d is None:
                continue
            d = d[~d.record.isin(sw)]
            neg = d[d.label == 0]
            sleep = lambda x: x[x.stage.isin(SLEEP_CODES)]
            for lag in test_lags:
                pos = d[(d.label == 1) & (d.lag == lag)]
                iso = pos.gap_onset.fillna(np.inf) >= 120 + 2 * w
                tests = {"all windows (plain ROC-AUC)": (pos, neg, None),
                         "sleep windows, within stage": (sleep(pos), sleep(neg), "stage"),
                         "strictest: consolidated, no event in previous 120 s": (
                             sleep(pos[(pos.context == "consolidated") & iso]), sleep(neg[neg.context == "consolidated"]),
                             "stage")}
                for name, (pp, nn, by) in tests.items():
                    if len(pp) < 20 or len(nn) < 20:
                        continue
                    both = pd.concat([pp, nn])
                    if by is None:
                        a = roc_auc_ci(both)
                    else:
                        a = st.stratified_auc(both.label.values, both.prob.values, both[by].values,
                                              clusters(both.record.values), B=B)
                    per = [st.auc_mw(g.label.values, g.prob.values) for _, g in both.groupby("record")
                           if 0 < g.label.sum() < len(g)]
                    rows.append({"cohort": cohort, "run": run, "design": design, "signals": "+".join(signals),
                                 "test_lag": lag, "comparison": name, "auc": a["est"], "lo": a["lo"], "hi": a["hi"],
                                 "mean_recording_auc": float(np.mean(per)) if per else np.nan,
                                 "sd_recording_auc": float(np.std(per)) if per else np.nan, "recordings_both": len(per),
                                 "n_pos": len(pp), "n_neg": len(nn), "seeds": int(d.n_seeds.iloc[0])})
                if run == f"paper_lag{lag:g}" or (design != "paper" and "_gap_" not in run):
                    comp.append({"cohort": cohort, "run": run, "test_lag": lag, "positives": len(pos), "controls": len(neg),
                                 "pos_wake": float((pos.stage == 0).mean()), "neg_wake": float((neg.stage == 0).mean()),
                                 "pos_after_arousal": float((pos.context == "arousal").mean()),
                                 "neg_after_arousal": float((neg.context == "arousal").mean()),
                                 "pos_consolidated": float((pos.context == "consolidated").mean()),
                                 "neg_consolidated": float((neg.context == "consolidated").mean()),
                                 **{f"logit_sd_{s}": float(d[f"logit_{s}"].std()) for s in signals}})
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(root / "vetter_metrics.csv", index=False)
    pd.DataFrame(comp).to_csv(root / "vetter_windows.csv", index=False)
    print(f"wrote {root / 'vetter_metrics.csv'} ({len(rows)} rows), vetter_windows.csv", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", choices=["build", "train", "eval"], required=True)
    ap.add_argument("--cohort", choices=COHORTS)
    ap.add_argument("--run", help="paper_lag<L>, v3w10, v3w30, optionally _gap_<signal>")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--split-file", help="patient split JSON (default: the cohort's v3 split)")
    ap.add_argument("--limit", type=int, default=0, help="records (build) or records per split (train): smoke run")
    args = ap.parse_args()
    if args.phase == "build":
        build(args.cohort, args.workers, args.limit)
    elif args.phase == "train":
        for s in args.seeds:
            train(args.cohort, args.run, s, args.device, args.split_file, args.limit)
    else:
        evaluate(bool(args.limit))


if __name__ == "__main__":
    main()
