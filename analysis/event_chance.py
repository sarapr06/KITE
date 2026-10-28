"""Event-level warning against chance for the chin and other-signal models (E29).

E28 showed, for the E27 respiratory model, that whole-night alarms catch more events than blind alarms overall
but fewer isolated ones. This runs the same test on the models behind E14-E25:

  chin_effnet     the v3 chin-EMG EfficientNet-B0 (pipeline_outputs/v3/<cohort>/w10s/efficientnet/best_model.pt)
  small_<config>  the E22 small models (analysis.modality_cohort, cohorts2), seed-averaged: emg (chin), resp
                  (breathing), spo2, eeg, all (every signal)
  nam_v3w10       the E27/E28 respiratory model: its E28 0.1-s score tracks (stride2) read every 1 s, so that
                  it goes through the same chance test and bootstrap as the others

Every test night and the first VAL_NIGHTS validation nights (as E28) are scored on a 1-s grid of window end
times: E28 found the same alarms at 1 s as at 0.1 s. Inputs are built as for training, vectorised:
stride_sweep.chin_inputs for the EfficientNet, and for the small models the whole-night conditioning of
modality_cohort.build_record followed by its per-window slice and z-score. A window the training build would
have dropped (a present channel out of range or not finite) gets score 0 and never raises an alarm.

Alarms, warned events, isolated events (no event in the previous 120 s), false alarms, the threshold for 2, 5
and 10 false alarms per hour on the validation nights, and the shifted-track chance level are those of
analysis.stride_sweep (E28), at a 1-s stride. The shifted-track range covers the luck of the shifts only; the
model's own count varies too, so model minus chance gets a night bootstrap (B = 1000; one night per person and
visit): per night the real warned count and the mean warned count over its shifts, resampled together.

Outputs
  pipeline_outputs/event_chance/<model>/<cohort>/scores/<record>.npz    1-s grid of scores
  pipeline_outputs/event_chance/event_chance.csv                         model vs chance per cohort and target
  pipeline_outputs/event_chance/event_chance_nights.csv                  per night: events, real and chance counts

    python -m analysis.event_chance --phase score --cohort shhs1 --model chin_effnet --workers 180
    python -m analysis.event_chance --phase chance --workers 180
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from analysis.modality_ablation import CHANNELS as SMALL_CHANNELS
from analysis.modality_ablation import FS as SMALL_FS
from analysis.modality_ablation import WINDOW, _condition, _read_selected
from analysis.common import parse_annotations_full
from analysis.stride_sweep import CHANCE_SHIFTS, FA_TARGETS, MIN_SHIFT, chin_inputs, grid_ends, night_counts, night_events
from analysis.stride_sweep import GRID as STRIDE_GRID
from analysis.stride_sweep import OUT as STRIDE_OUT
from analysis.vetter_nam import split_of
from pipeline.config import PROJECT_ROOT, config_for_run
from pipeline.io import annotation_for

OUT = PROJECT_ROOT / "pipeline_outputs" / "event_chance"
STEP = 1.0
VAL_NIGHTS = 150
SMALL = ("emg", "resp", "spo2", "eeg", "all")
MODELS = ("nam_v3w10", "chin_effnet") + tuple(f"small_{c}" for c in SMALL)
B, SEED = 1000, 0


def _torch():
    import torch

    torch.set_num_threads(int(os.environ.get("EVENT_THREADS", "1")))
    return torch


def chin_scores(record: str, cohort: str, ends_of) -> tuple[np.ndarray, np.ndarray]:
    from pipeline.io.edf import load_channels
    from pipeline.models.torch_models import build_torch_model, load_checkpoint

    torch = _torch()
    cfg = config_for_run(WINDOW, cohort, design="v3")
    net = load_checkpoint(build_torch_model("efficientnet", cfg), cfg.paths.model_dir("efficientnet") / "best_model.pt")
    emg, fs = load_channels(cfg.paths.edf_dir / f"{record}.edf", ("emg",), cfg)["emg"]
    ends = ends_of({"emg": (emg, fs)})
    out = []
    with torch.no_grad():
        for b in range(0, len(ends), 2048):
            out.append(torch.sigmoid(net(chin_inputs(emg, fs, ends[b:b + 2048], WINDOW, cfg))).numpy().ravel())
    return ends, np.concatenate(out) if out else np.zeros(0)


def small_scores(record: str, cohort: str, config: str, ends_of) -> tuple[np.ndarray, np.ndarray]:
    from analysis.modality_ablation import LateFusion
    from analysis.modality_cohort import CONFIGS, model_path
    from analysis.modality_signals import NAMES, SEEDS, channel_idx, predict

    torch = _torch()
    cfg = config_for_run(WINDOW, cohort, design="v3")
    raw = _read_selected(cfg.paths.edf_dir / f"{record}.edf", NAMES)
    proc = {name: _condition(*raw[name], band) for name, _c, band in SMALL_CHANNELS if name in raw}
    ends = ends_of({k: (v, SMALL_FS) for k, v in proc.items()})
    idx = channel_idx(CONFIGS[config])
    present = np.array([1.0 if NAMES[i] in proc else 0.0 for i in idx], np.float32)
    nets = []
    for seed in SEEDS:
        net = LateFusion(len(idx))
        net.load_state_dict(torch.load(model_path(cohort, config, 0.0, seed), map_location="cpu"))
        nets.append(net.eval())
    L = int(round(WINDOW * SMALL_FS))
    prob = np.zeros(len(ends), np.float32)
    for b in range(0, len(ends), 4096):
        i0 = np.round((ends[b:b + 4096] - WINDOW) * SMALL_FS).astype(int)
        x = np.zeros((len(i0), len(idx), L), np.float32)
        ok = np.ones(len(i0), bool)
        for j, i in enumerate(idx):
            if NAMES[i] not in proc:
                continue
            sig = proc[NAMES[i]]
            inside = (i0 >= 0) & (i0 + L <= sig.size)
            rows = np.lib.stride_tricks.sliding_window_view(sig, L)[np.clip(i0, 0, sig.size - L)].astype(np.float32)
            fin = np.isfinite(rows).all(1)
            sd = rows.std(1)
            z = np.where(sd[:, None] < 1e-6, 0.0, (rows - rows.mean(1, keepdims=True)) / np.where(sd < 1e-6, 1.0, sd)[:, None])
            x[:, j] = z * present[j]
            ok &= inside & fin
        if ok.any():
            mask = np.repeat(present[None], int(ok.sum()), 0)
            prob[b:b + len(i0)][ok] = np.mean([predict(n, np.ascontiguousarray(x[ok]), mask, "cpu") for n in nets], axis=0)
    return ends, prob


def score_record(record: str, model: str) -> dict:
    out = {"record": record, "model": model}
    try:
        cohort = record.split("-")[0]
        ann = parse_annotations_full(annotation_for(record, config_for_run(WINDOW, cohort, design="v3")))
        ends_of = lambda raw: grid_ends(raw, ann, WINDOW, STEP)
        t0 = time.time()
        if model == "nam_v3w10":
            z = np.load(STRIDE_OUT / "v3w10" / cohort / "scores" / f"{record}.npz")
            k = int(round(STEP / STRIDE_GRID))
            ends, prob = z["t_end"][::k], z["prob"][::k]
        elif model == "chin_effnet":
            ends, prob = chin_scores(record, cohort, ends_of)
        else:
            ends, prob = small_scores(record, cohort, model.removeprefix("small_"), ends_of)
        dest = OUT / model / cohort / "scores" / f"{record}.npz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dest, t_end=ends.astype(np.float64), prob=prob.astype(np.float32))
        out.update(windows=len(ends), sec=round(time.time() - t0, 1))
    except Exception as exc:  # logged per record
        out["error"] = f"{exc}\n{traceback.format_exc()}"
    return out


def score(cohort: str, models, workers: int, limit: int) -> None:
    sp = split_of(cohort)
    recs = sp["test"][: limit or None] + sp["val"][: min(VAL_NIGHTS, limit or VAL_NIGHTS)]
    for model in models:
        log = OUT / model / cohort / "score_log.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        done = {r["record"] for r in map(json.loads, log.read_text().splitlines()) if "error" not in r} if log.exists() else set()
        todo = [r for r in recs if r not in done]
        print(f"score {cohort} {model}: {len(todo)} nights ({len(done)} done)", flush=True)
        t0 = time.time()
        with open(log, "a") as fh, ProcessPoolExecutor(max_workers=workers) as ex:
            for k, fut in enumerate(as_completed([ex.submit(score_record, r, model) for r in todo]), 1):
                res = fut.result()
                fh.write(json.dumps(res) + "\n")
                fh.flush()
                if "error" in res:
                    print(f"[{k}/{len(todo)}] {res['record']} ERROR {res['error'].splitlines()[0]}", flush=True)
                elif k % 200 == 0 or k == len(todo):
                    print(f"[{k}/{len(todo)}] {res['record']} ({time.time() - t0:.0f}s)", flush=True)


def _night(job):
    """Real counts at every threshold, and counts for every circular shift of the track (stride_sweep._chance_night)."""
    path, thr = job
    z = np.load(path)
    t, p = z["t_end"], z["prob"]
    ons, iso, spans, sleep_h = night_events(path.stem)
    real = {k: night_counts(t, p, th, ons, iso, spans) for k, th in thr.items()}
    n = len(p)
    lo = min(int(MIN_SHIFT / STEP), n // 4)
    rng = np.random.default_rng(zlib.crc32(path.stem.encode()))
    offs = rng.integers(lo, n - lo, size=CHANCE_SHIFTS) if n - 2 * lo > 0 and lo > 0 else np.zeros(0, int)
    shifted = []
    for i, off in enumerate(offs):
        ps = np.roll(p, off)
        for k, th in thr.items():
            c = night_counts(t, ps, th, ons, iso, spans)
            shifted.append((k, i, c["alarms"], c["false"], int(c["warned"].sum()), int((c["warned"] & iso).sum())))
    real = {k: (c["alarms"], c["false"], int(c["warned"].sum()), int((c["warned"] & iso).sum())) for k, c in real.items()}
    return len(ons), int(iso.sum()), sleep_h, len(offs), real, shifted


def _fa(job):
    path, thrs = job
    z = np.load(path)
    ons, iso, spans, sleep_h = night_events(path.stem)
    return sleep_h, [night_counts(z["t_end"], z["prob"], th, ons, iso, spans)["false"] for th in thrs]


def thresholds(paths, ex) -> dict:
    """Per false-alarm target, the threshold whose validation rate meets it (stride_sweep.events' bisection,
    all validation nights evaluated in parallel at each step)."""
    allp = np.concatenate([np.load(p)["prob"] for p in paths])
    out = {}
    for target in FA_TARGETS:
        lo, hi = float(np.quantile(allp, 0.5)), float(allp.max())
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            res = list(ex.map(_fa, [(p, [mid]) for p in paths], chunksize=2))
            rate = sum(f[0] for _, f in res) / sum(h for h, _ in res)
            lo, hi = (mid, hi) if rate > target else (lo, mid)
        out[target] = hi
    return out


def chance(models, workers: int) -> None:
    rows, nights = [], []
    rng = np.random.default_rng(SEED)
    with ProcessPoolExecutor(workers) as ex:
        for model in models:
            for cohort in ("shhs1", "shhs2"):
                root = OUT / model / cohort / "scores"
                if not root.exists():
                    continue
                sp = split_of(cohort)
                val = [root / f"{r}.npz" for r in sp["val"] if (root / f"{r}.npz").exists()]
                test = [root / f"{r}.npz" for r in sp["test"] if (root / f"{r}.npz").exists()]
                thr = thresholds(val, ex)
                ev = iso_n = 0
                hours, skipped, real, acc = 0.0, 0, {}, {}
                for p, (n_ev, n_iso, h, n_off, r, sh) in zip(test, ex.map(_night, [(p, thr) for p in test], chunksize=2)):
                    if not n_off:  # too short to shift: left out of model and chance alike
                        skipped += 1
                        continue
                    for k in thr:
                        g_ = np.array([x for kk, _, *x in sh if kk == k])
                        nights.append({"model": model, "cohort": cohort, "record": p.stem, "fa_target_per_h": k,
                                       "events": n_ev, "events_isolated": n_iso, "warned": r[k][2],
                                       "warned_isolated": r[k][3], "chance_warned": g_[:, 2].mean(),
                                       "chance_warned_isolated": g_[:, 3].mean()})
                    ev, iso_n, hours = ev + n_ev, iso_n + n_iso, hours + h
                    for k, x in r.items():
                        real[k] = real.get(k, np.zeros(4)) + x
                    for k, i, *x in sh:
                        acc[(k, i)] = acc.get((k, i), np.zeros(4)) + x
                val_fa = {}
                for k, th in thr.items():
                    res = list(ex.map(_fa, [(p, [th]) for p in val], chunksize=2))
                    val_fa[k] = sum(f[0] for _, f in res) / sum(h for h, _ in res)
                for k, th in thr.items():
                    g = np.array([x for (kk, _), x in acc.items() if kk == k])
                    sens, sens_iso = g[:, 2] / ev, g[:, 3] / iso_n
                    a, f, w, wi = real[k]
                    nd = pd.DataFrame([x for x in nights if x["model"] == model and x["cohort"] == cohort
                                       and x["fa_target_per_h"] == k])
                    idx = rng.integers(0, len(nd), size=(B, len(nd)))
                    cols = nd[["events", "events_isolated", "warned", "warned_isolated", "chance_warned",
                               "chance_warned_isolated"]].to_numpy(float)
                    bs = cols[idx].sum(1)  # (B, 6) resampled totals
                    d_all = (bs[:, 2] - bs[:, 4]) / bs[:, 0]
                    d_iso = (bs[:, 3] - bs[:, 5]) / bs[:, 1]
                    rows.append({"model": model, "cohort": cohort, "stride_sec": STEP, "fa_target_per_h": k,
                                 "threshold": th, "val_fa_per_h": val_fa[k], "test_fa_per_h": f / hours,
                                 "test_alarms_per_h": a / hours, "events": ev, "events_isolated": iso_n,
                                 "nights": len(test) - skipped, "nights_too_short": skipped, "val_nights": len(val),
                                 "shifts": len(g), "sensitivity": w / ev, "chance_sensitivity": sens.mean(),
                                 "chance_lo": np.quantile(sens, 0.025), "chance_hi": np.quantile(sens, 0.975),
                                 "sensitivity_isolated": wi / iso_n, "chance_sensitivity_isolated": sens_iso.mean(),
                                 "chance_isolated_lo": np.quantile(sens_iso, 0.025),
                                 "chance_isolated_hi": np.quantile(sens_iso, 0.975),
                                 "chance_fa_per_h": (g[:, 1] / hours).mean(), "chance_alarms_per_h": (g[:, 0] / hours).mean(),
                                 "minus_chance": w / ev - sens.mean(), "minus_chance_lo": np.quantile(d_all, 0.025),
                                 "minus_chance_hi": np.quantile(d_all, 0.975),
                                 "minus_chance_isolated": wi / iso_n - sens_iso.mean(),
                                 "minus_chance_isolated_lo": np.quantile(d_iso, 0.025),
                                 "minus_chance_isolated_hi": np.quantile(d_iso, 0.975)})
                r10 = rows[-1]
                print(f"{model} {cohort}: 10 FA/h all {r10['sensitivity']:.3f} vs chance {r10['chance_sensitivity']:.3f}; "
                      f"isolated {r10['sensitivity_isolated']:.3f} vs {r10['chance_sensitivity_isolated']:.3f}; minus chance "
                      f"{r10['minus_chance']:+.3f} [{r10['minus_chance_lo']:+.3f}, {r10['minus_chance_hi']:+.3f}], isolated "
                      f"{r10['minus_chance_isolated']:+.3f} [{r10['minus_chance_isolated_lo']:+.3f}, "
                      f"{r10['minus_chance_isolated_hi']:+.3f}] "
                      f"({len(test) - skipped} nights)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "event_chance.csv", index=False)
    pd.DataFrame(nights).to_csv(OUT / "event_chance_nights.csv", index=False)
    print(f"wrote {OUT / 'event_chance.csv'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", choices=["score", "chance"], required=True)
    ap.add_argument("--cohort", choices=["shhs1", "shhs2"])
    ap.add_argument("--model", nargs="*", default=list(MODELS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="test and validation nights (smoke run)")
    args = ap.parse_args()
    if args.phase == "score":
        score(args.cohort, args.model, args.workers, args.limit)
    else:
        chance(args.model, args.workers)


if __name__ == "__main__":
    main()
