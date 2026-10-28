"""How often a sliding window has to be scored: stride against warning performance and runtime (E28).

Training and the window-level tests use one window per event (v3), so the stride never enters them. It
does as soon as a model runs over a whole night the way a monitor would: the window moves every s seconds
and each position is scored. This scores every test night with a trained model on a 0.1-s grid of window
end times over the scored part of the night; a coarser stride s is every (s / 0.1)-th position of that grid,
so all strides see identical scores where they overlap.

Warnings (per stride): an alarm is an upward crossing of a threshold; crossings less than REFRACTORY s after
the previous alarm are merged. An event (obstructive / mixed apnea or hypopnea starting in sleep) is warned
if an alarm fell in the WARN s before its onset; the lead time is onset minus the first such alarm. An
alarm is false if no event starts within WARN s after it and it is not inside an event. For each stride the
threshold giving a target false-alarm rate (per hour of sleep) on validation nights is applied to the test
nights. Events are also reported for the "isolated" subset (no event in the 120 s before onset), where the
previous event cannot give the warning away.

Chance (--phase chance): events are frequent, so an alarm can land in the WARN s before one by luck. Each test
night's score track is shifted circularly against its own events by a random offset (at least 10 min where the
night allows), CHANCE_SHIFTS times, and scored with the same thresholds. The alarms keep their number, spacing
and clustering but no longer know when the events are; sensitivity of the shifted tracks is the chance level.

Runtime (--phase timing): for each stride, preprocessing and model time per night on one CPU thread and on a
whole node, measured on a few nights, plus the per-window latency a real-time monitor would need to stay
below the stride.

Models: the E27 neural additive model (analysis.vetter_nam, seed-averaged), --run v3w10 (10-s windows as
our chin models) or paper_lag15 (their 30-s windows).

Outputs
  pipeline_outputs/stride2/<run>/<cohort>/scores/<record>.npz       0.1-s grid of scores
  pipeline_outputs/stride2/stride_events.csv, stride_chance.csv, stride_timing.csv

    python -m analysis.stride_sweep --phase score --cohort shhs2 --run v3w10 --workers 48
    python -m analysis.stride_sweep --phase events
    python -m analysis.stride_sweep --phase chance --workers 48
    python -m analysis.stride_sweep --phase timing --cohort shhs2 --run v3w10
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

from analysis.common import SLEEP_CODES, EPOCH_SEC, parse_annotations_full
from analysis.vetter_nam import (CHANNELS, OUT as NAM_OUT, PAPER_W, RANGES, SIGNALS, V3, _nets, normalize_range,
                                 run_spec)
from analysis.vetter_nam import split_of as _split_of
from pipeline.config import PROJECT_ROOT, config_for_run
from pipeline.io import annotation_for
from pipeline.io.edf import find_channel, read_channel_fast, read_edf_header

# STRIDE_SMOKE=<split json>: code test with the smoke models of analysis.vetter_nam and a throwaway split
SMOKE = os.environ.get("STRIDE_SMOKE")
# stride2: scored with the vetter2 models (fixed SHHS1 airflow channel); pipeline_outputs/stride is the first run
OUT = PROJECT_ROOT / "pipeline_outputs" / "stride2" / ("smoke" if SMOKE else "")
MODELS = NAM_OUT / ("smoke" if SMOKE else "")
GRID = 0.1
STRIDES = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
WARN, REFRACTORY = 60.0, 30.0
FA_TARGETS = (2.0, 5.0, 10.0)
POS_KINDS = ("OA", "MA", "H")
CHANCE_SHIFTS, MIN_SHIFT = 20, 600.0


def split_of(cohort: str) -> dict:
    return _split_of(cohort, SMOKE)


def window_len(run: str) -> float:
    design = run_spec(run)[0]
    return PAPER_W if design == "paper" else V3[design][0]


def load_models(run: str, cohort: str):
    import torch

    torch.set_num_threads(int(os.environ.get("STRIDE_THREADS", "1")))
    signals = run_spec(run)[2]
    nets = []
    for p in sorted((MODELS / run / cohort).glob("s*/model.pt")):
        net = _nets()(signals)
        net.load_state_dict(torch.load(p, map_location="cpu"))
        nets.append(net.eval())
    if not nets:
        raise FileNotFoundError(f"no trained {run} models for {cohort}")
    return nets, signals


def night(record: str):
    cohort = record.split("-")[0]
    cfg = config_for_run(10.0, cohort, design="v3")
    edf = cfg.paths.edf_dir / f"{record}.edf"
    h = read_edf_header(edf)
    raw = {k: read_channel_fast(edf, find_channel(h["labels"], c), h) for k, c in CHANNELS.items()}
    return raw, parse_annotations_full(annotation_for(record, cfg))


def _rows(x: np.ndarray, fs: float, ends: np.ndarray, w: float) -> np.ndarray:
    """(len(ends), w*fs) windows ending at the given times, cut as vetter_nam.preprocess."""
    n = int(round(w * fs))
    i0 = np.round((ends - w) * fs).astype(int)
    return np.lib.stride_tricks.sliding_window_view(x, n)[i0]


def _z(a: np.ndarray) -> np.ndarray:
    s = a.std(axis=1, keepdims=True)
    return (a - a.mean(axis=1, keepdims=True)) / np.where(s > 0, s, 1.0)


def _to5(a: np.ndarray, fs: float) -> np.ndarray:
    from scipy.signal import decimate, resample_poly

    if fs == 10:
        return decimate(a, 2, axis=1)
    return a if fs == 5 else resample_poly(a, 5, int(round(fs)), axis=1)


def inputs(raw: dict, ends: np.ndarray, w: float) -> dict:
    """Every window, preprocessed exactly as vetter_nam.preprocess (row by row; checked in --phase check)."""
    return {"airflow": _z(_to5(_rows(*raw["airflow"], ends, w), raw["airflow"][1])),
            "effort": _z(_z(_to5(_rows(*raw["thorax"], ends, w), raw["thorax"][1]))
                         + _z(_to5(_rows(*raw["abdomen"], ends, w), raw["abdomen"][1]))),
            "hr": normalize_range(_rows(*raw["hr"], ends, w), *RANGES["hr"]),
            "spo2": normalize_range(_rows(*raw["spo2"], ends, w), *RANGES["spo2"])}


def predict(nets, signals, x: dict, batch: int = 8192) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for b in range(0, len(x[signals[0]]), batch):
            xs = [torch.from_numpy(np.ascontiguousarray(x[s][b:b + batch], dtype=np.float32)).unsqueeze(1) for s in signals]
            out.append(np.mean([n(xs).numpy().ravel() for n in nets], axis=0))
    return np.concatenate(out)


def grid_ends(raw: dict, ann, w: float, step: float = GRID) -> np.ndarray:
    """Window end times on the grid over the scored part of the night (every window inside the recording)."""
    scored = np.flatnonzero(ann.hypnogram >= 0)
    if not scored.size:
        return np.zeros(0)
    t0 = max(scored[0] * EPOCH_SEC + w, w)
    t1 = min((scored[-1] + 1) * EPOCH_SEC, min(len(x) / fs for x, fs in raw.values()))
    k0, k1 = int(np.ceil(t0 / step - 1e-9)), int(np.floor(t1 / step + 1e-9))
    return np.arange(k0, k1 + 1) * step


def score_record(record: str, run: str, chunk: int = 20000) -> dict:
    out = {"record": record}
    try:
        cohort = record.split("-")[0]
        dest = OUT / run / cohort / "scores" / f"{record}.npz"
        nets, signals = load_models(run, cohort)
        w = window_len(run)
        raw, ann = night(record)
        ends = grid_ends(raw, ann, w)
        t0 = time.time()
        prob = np.concatenate([predict(nets, signals, inputs(raw, ends[i:i + chunk], w))
                               for i in range(0, len(ends), chunk)]) if len(ends) else np.zeros(0)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dest, t_end=ends.astype(np.float64), prob=prob.astype(np.float32))
        out.update(windows=len(ends), sec=time.time() - t0)
    except Exception as exc:  # logged per record
        out["error"] = f"{exc}\n{traceback.format_exc()}"
    return out


def score(cohort: str, run: str, workers: int, limit: int, val_nights: int) -> None:
    sp = split_of(cohort)
    recs = sp["test"][: limit or None] + sp["val"][: min(val_nights, limit or val_nights)]
    log = OUT / run / cohort / "score_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    done = {r["record"] for r in map(json.loads, log.read_text().splitlines()) if "error" not in r} if log.exists() else set()
    todo = [r for r in recs if r not in done]
    print(f"score {cohort} {run}: {len(todo)} nights ({len(done)} done)", flush=True)
    t0 = time.time()
    with open(log, "a") as fh, ProcessPoolExecutor(max_workers=workers) as ex:
        for k, fut in enumerate(as_completed([ex.submit(score_record, r, run) for r in todo]), 1):
            res = fut.result()
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            if "error" in res:
                print(f"[{k}/{len(todo)}] {res['record']} ERROR {res['error'].splitlines()[0]}", flush=True)
            elif k % 50 == 0 or k == len(todo):
                print(f"[{k}/{len(todo)}] {res['record']} ({time.time() - t0:.0f}s)", flush=True)


# --- warnings ----------------------------------------------------------------

def alarms(t: np.ndarray, p: np.ndarray, thr: float) -> np.ndarray:
    """Upward threshold crossings, merged within REFRACTORY s of the previous alarm."""
    above = p >= thr
    up = t[np.flatnonzero(above & ~np.r_[False, above[:-1]])]
    keep, last = [], -np.inf
    for a in up:
        if a - last >= REFRACTORY:
            keep.append(a)
            last = a
    return np.array(keep)


def night_events(record: str):
    """Onsets of positive-kind events in sleep, their isolation, event spans and hours of sleep."""
    ann = parse_annotations_full(annotation_for(record, config_for_run(10.0, record.split("-")[0], design="v3")))
    hyp = ann.hypnogram
    ev = sorted(ann.resp, key=lambda e: e.start)
    spans = np.array([(e.start, e.end) for e in ev] + [(s, s + d) for s, d in ann.unsure]).reshape(-1, 2)
    spans = spans[np.argsort(spans[:, 0])]
    ons, iso = [], []
    for e in ev:
        ep = int(e.start // EPOCH_SEC)
        if e.kind not in POS_KINDS or not (0 <= ep < hyp.size and hyp[ep] in SLEEP_CODES):
            continue
        prev = spans[spans[:, 1] <= e.start + 1e-9, 1]
        ons.append(e.start)
        iso.append(not prev.size or e.start - prev.max() >= 120.0)
    sleep_h = np.isin(hyp, SLEEP_CODES).sum() * EPOCH_SEC / 3600.0
    return np.array(ons), np.array(iso, bool), spans, sleep_h


def night_counts(t, p, thr, ons, iso, spans) -> dict:
    a = alarms(t, p, thr)
    k = np.searchsorted(a, ons - WARN, side="left")  # first alarm in [onset - WARN, onset)
    first = a[np.minimum(k, max(len(a) - 1, 0))] if len(a) else np.full(len(ons), np.inf)
    warned = (k < len(a)) & (first < ons)
    lead = np.where(warned, ons - first, np.nan)
    j = np.searchsorted(ons, a, side="right")  # next onset after each alarm
    true = (j < len(ons)) & (ons[np.minimum(j, max(len(ons) - 1, 0))] <= a + WARN) if len(ons) else np.zeros(len(a), bool)
    i = np.searchsorted(spans[:, 0], a, side="right") - 1  # alarm inside an event: an earlier-starting span still open
    cummax_end = np.maximum.accumulate(spans[:, 1]) if len(spans) else np.zeros(0)
    inside = (i >= 0) & (cummax_end[np.maximum(i, 0)] > a) if len(spans) else np.zeros(len(a), bool)
    return {"alarms": len(a), "false": int((~true & ~inside).sum()), "warned": warned, "lead": lead, "iso": iso}


def events(run: str) -> None:
    rows = []
    for cohort in ("shhs1", "shhs2"):
        root = OUT / run / cohort / "scores"
        if not root.exists():
            continue
        sp = split_of(cohort)
        nights = {}
        for p in sorted(root.glob("*.npz")):
            z = np.load(p)
            nights[p.stem] = (z["t_end"], z["prob"], *night_events(p.stem))
        val = [r for r in nights if r in set(sp["val"])]
        test = [r for r in nights if r in set(sp["test"])]
        for s in STRIDES:
            k = int(round(s / GRID))
            sub = {r: (t[::k], p[::k], *rest) for r, (t, p, *rest) in nights.items()}

            def fa_rate(recs, thr):
                return sum(night_counts(*sub[r][:2], thr, sub[r][2], sub[r][3], sub[r][4])["false"] for r in recs) / \
                    sum(sub[r][5] for r in recs)

            allp = np.concatenate([sub[r][1] for r in val])
            for target in FA_TARGETS:
                lo, hi = float(np.quantile(allp, 0.5)), float(allp.max())  # false alarms fall as the threshold rises
                for _ in range(30):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if fa_rate(val, mid) > target else (lo, mid)
                thr = hi
                c = [night_counts(*sub[r][:2], thr, *sub[r][2:5]) for r in test]
                warned = np.concatenate([x["warned"] for x in c])
                lead = np.concatenate([x["lead"] for x in c])
                iso = np.concatenate([x["iso"] for x in c])
                hours = sum(sub[r][5] for r in test)
                rows.append({"cohort": cohort, "run": run, "stride_sec": s, "fa_target_per_h": target, "threshold": thr,
                             "val_fa_per_h": fa_rate(val, thr),
                             "test_fa_per_h": sum(x["false"] for x in c) / hours,
                             "test_alarms_per_h": sum(x["alarms"] for x in c) / hours,
                             "sensitivity": float(warned.mean()), "sensitivity_isolated": float(warned[iso].mean()),
                             "median_lead_sec": float(np.nanmedian(lead)), "events": len(warned),
                             "events_isolated": int(iso.sum()), "test_nights": len(test), "val_nights": len(val),
                             "windows_per_hour": 3600.0 / s})
            print(f"{cohort} {run} stride {s:g}s done", flush=True)
    dest = OUT / f"stride_events_{run}.csv"
    pd.DataFrame(rows).to_csv(dest, index=False)
    print(f"wrote {dest}", flush=True)


def _chance_night(job):
    """One test night: counts for every stride x threshold x circular shift of its score track."""
    record, run, cohort, thr = job
    z = np.load(OUT / run / cohort / "scores" / f"{record}.npz")
    t, p = z["t_end"], z["prob"]
    ons, iso, spans, sleep_h = night_events(record)
    n = len(p)
    lo = min(int(MIN_SHIFT / GRID), n // 4)
    rng = np.random.default_rng(zlib.crc32(record.encode()))
    offs = rng.integers(lo, n - lo, size=CHANCE_SHIFTS) if n - 2 * lo > 0 and lo > 0 else np.zeros(0, int)
    out = []
    for i, off in enumerate(offs):
        ps = np.roll(p, off)
        for (s, target), th in thr.items():
            k = int(round(s / GRID))
            c = night_counts(t[::k], ps[::k], th, ons, iso, spans)
            out.append((s, target, i, c["alarms"], c["false"], int(c["warned"].sum()), int((c["warned"] & iso).sum())))
    return record, len(ons), int(iso.sum()), sleep_h, len(offs), out


def chance(run: str, workers: int) -> None:
    ev = pd.read_csv(OUT / f"stride_events_{run}.csv")
    rows = []
    for cohort in ("shhs1", "shhs2"):
        root = OUT / run / cohort / "scores"
        e = ev[ev.cohort == cohort]
        if not root.exists() or e.empty:
            continue
        thr = {(r.stride_sec, r.fa_target_per_h): r.threshold for r in e.itertuples()}
        test = sorted(r for r in split_of(cohort)["test"] if (root / f"{r}.npz").exists())
        acc, ev_n, iso_n, hours, skipped = {}, 0, 0, 0.0, 0
        with ProcessPoolExecutor(workers) as ex:
            for record, n_ev, n_iso, h, n_off, out in ex.map(_chance_night, [(r, run, cohort, thr) for r in test],
                                                             chunksize=4):
                if not n_off:  # too short to shift: left out of chance and its denominators
                    skipped += 1
                    continue
                ev_n, iso_n, hours = ev_n + n_ev, iso_n + n_iso, hours + h
                for s, target, i, a, f, w, wi in out:
                    x = acc.setdefault((s, target, i), np.zeros(4))
                    x += (a, f, w, wi)
        for (s, target), g in pd.DataFrame(
                [(s, tg, i, *x) for (s, tg, i), x in acc.items()],
                columns=["s", "t", "i", "a", "f", "w", "wi"]).groupby(["s", "t"]):
            sens, sens_iso = g.w / ev_n, g.wi / iso_n
            real = e[(e.stride_sec == s) & (e.fa_target_per_h == target)].iloc[0]
            rows.append({"cohort": cohort, "run": run, "stride_sec": s, "fa_target_per_h": target,
                         "threshold": thr[(s, target)], "shifts": len(g), "nights": len(test) - skipped,
                         "nights_too_short": skipped,
                         "sensitivity": real.sensitivity, "chance_sensitivity": sens.mean(),
                         "chance_lo": sens.quantile(0.025), "chance_hi": sens.quantile(0.975),
                         "sensitivity_isolated": real.sensitivity_isolated,
                         "chance_sensitivity_isolated": sens_iso.mean(),
                         "chance_isolated_lo": sens_iso.quantile(0.025), "chance_isolated_hi": sens_iso.quantile(0.975),
                         "test_fa_per_h": real.test_fa_per_h, "chance_fa_per_h": (g.f / hours).mean(),
                         "test_alarms_per_h": real.test_alarms_per_h, "chance_alarms_per_h": (g.a / hours).mean()})
        print(f"{cohort} {run} chance done ({len(test) - skipped} nights, {skipped} too short)", flush=True)
    dest = OUT / f"stride_chance_{run}.csv"
    pd.DataFrame(rows).to_csv(dest, index=False)
    print(f"wrote {dest}", flush=True)


# --- runtime -----------------------------------------------------------------

def timing(cohort: str, run: str, nights: int) -> None:
    import torch

    rows = []
    recs = split_of(cohort)["test"][:nights]
    w = window_len(run)
    for threads in (1, torch.get_num_threads() if os.environ.get("STRIDE_THREADS") is None else int(os.environ["STRIDE_THREADS"])):
        os.environ["STRIDE_THREADS"] = str(threads)
        nets, signals = load_models(run, cohort)
        torch.set_num_threads(threads)
        for r in recs:
            raw, ann = night(r)
            for s in STRIDES:
                ends = grid_ends(raw, ann, w, s)
                t0 = time.perf_counter()
                x = inputs(raw, ends, w)
                t1 = time.perf_counter()
                predict(nets, signals, x)
                t2 = time.perf_counter()
                single = []  # a monitor scores one window at a time: latency per window
                for e in ends[: 200]:
                    u0 = time.perf_counter()
                    predict(nets, signals, inputs(raw, np.array([e]), w))
                    single.append(time.perf_counter() - u0)
                hours = (ends[-1] - ends[0]) / 3600.0 if len(ends) > 1 else np.nan
                rows.append({"cohort": cohort, "run": run, "record": r, "threads": threads, "stride_sec": s,
                             "windows": len(ends), "hours": hours, "prep_sec": t1 - t0, "model_sec": t2 - t1,
                             "total_sec": t2 - t0, "sec_per_hour": (t2 - t0) / hours,
                             "latency_ms_one_window": 1000 * float(np.median(single)),
                             "models_in_ensemble": len(nets)})
                print(rows[-1], flush=True)
    dest = OUT / f"stride_timing_{run}_{cohort}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest, index=False)
    print(f"wrote {dest}", flush=True)


def chin_inputs(emg: np.ndarray, fs: float, ends: np.ndarray, w: float, cfg):
    """Chin EfficientNet input for every window ending at `ends`: signal_to_spectrogram, then the 64x64
    3-channel image of SpectrogramDataset (batched; checked in --phase chin_timing)."""
    import torch
    import torch.nn.functional as F
    from scipy.signal import stft

    n = int(round(w * fs))
    idx = np.round(ends * fs).astype(int)
    x = np.lib.stride_tricks.sliding_window_view(emg, n)[idx - n]
    nper = min(cfg.stft.nperseg, n)
    _, _, z = stft(x, fs=fs, nperseg=nper, noverlap=min(cfg.stft.noverlap, nper - 1), nfft=cfg.stft.nfft,
                   boundary=None, padded=False, axis=-1)
    s = 20.0 * np.log10(np.abs(z) + 1e-10)
    s = np.maximum(s, s.max((1, 2), keepdims=True) - cfg.stft.top_db)
    lo, hi = s.min((1, 2), keepdims=True), s.max((1, 2), keepdims=True)
    s = np.where(hi - lo < 1e-8, 0.0, (s - lo) / np.maximum(hi - lo, 1e-30)).astype(np.float32)
    t = F.interpolate(torch.from_numpy(s).unsqueeze(1), size=tuple(cfg.image.image_size), mode="bilinear",
                      align_corners=False)
    return t.repeat(1, cfg.image.in_channels, 1, 1) if cfg.image.in_channels == 3 else t


def chin_timing(cohort: str, nights: int, sample: int = 2000) -> None:
    """Run time of the chin EfficientNet (E19-E25) per stride on the E28 timing nights. Its cost is linear in the
    number of windows, so each stride is timed on `sample` evenly spaced windows and scaled to the night. The
    weights are not loaded: run time does not depend on them."""
    import dataclasses

    import torch

    from pipeline.io.edf import load_channels
    from pipeline.models.torch_models import build_torch_model
    from pipeline.representations.stft import signal_to_spectrogram

    w = 10.0
    cfg = config_for_run(w, cohort, design="v3")
    cfg = dataclasses.replace(cfg, image=dataclasses.replace(cfg.image, pretrained=False))
    net = build_torch_model("efficientnet", cfg).eval()
    rows = []
    recs = split_of(cohort)["test"][:nights]
    for r in recs:
        emg, fs = load_channels(cfg.paths.edf_dir / f"{r}.edf", ("emg",), cfg)["emg"]
        _, ann = night(r)
        ends_all = grid_ends({"emg": (emg, fs)}, ann, w, GRID)
        # the batched input equals the per-window path the models were trained on
        e = ends_all[:: max(1, len(ends_all) // 50)][:50]
        n = int(round(w * fs))
        ref = torch.stack([torch.nn.functional.interpolate(
            torch.from_numpy(signal_to_spectrogram(emg[int(round(t * fs)) - n:int(round(t * fs))], fs, cfg))[None, None],
            size=tuple(cfg.image.image_size), mode="bilinear", align_corners=False)[0].repeat(3, 1, 1) for t in e])
        diff = float((chin_inputs(emg, fs, e, w, cfg) - ref).abs().max())
        for threads in (1, 4):
            torch.set_num_threads(threads)
            for s in STRIDES:
                ends = grid_ends({"emg": (emg, fs)}, ann, w, s)
                sub = ends[np.linspace(0, len(ends) - 1, min(sample, len(ends))).astype(int)]
                t0 = time.perf_counter()
                x = chin_inputs(emg, fs, sub, w, cfg)
                t1 = time.perf_counter()
                with torch.no_grad():
                    for b in range(0, len(x), 256):
                        net(x[b:b + 256])
                t2 = time.perf_counter()
                single = []
                with torch.no_grad():
                    for t in sub[:100]:
                        u0 = time.perf_counter()
                        net(chin_inputs(emg, fs, np.array([t]), w, cfg))
                        single.append(time.perf_counter() - u0)
                k = len(ends) / len(sub)
                hours = (ends[-1] - ends[0]) / 3600.0
                rows.append({"cohort": cohort, "model": "chin EfficientNet-B0 (64x64 STFT)", "record": r,
                             "threads": threads, "stride_sec": s, "windows": len(ends), "timed_windows": len(sub),
                             "hours": hours, "prep_sec": k * (t1 - t0), "model_sec": k * (t2 - t1),
                             "total_sec": k * (t2 - t0), "sec_per_hour": k * (t2 - t0) / hours,
                             "latency_ms_one_window": 1000 * float(np.median(single)),
                             "models_in_ensemble": 1, "max_input_diff": diff})
                print(rows[-1], flush=True)
    dest = OUT / f"stride_timing_chin_{cohort}.csv"
    pd.DataFrame(rows).to_csv(dest, index=False)
    print(f"wrote {dest}", flush=True)


def check(cohort: str, run: str, n: int = 2) -> None:
    """The vectorised windows equal vetter_nam.preprocess on the same windows."""
    from analysis.vetter_nam import preprocess

    w = window_len(run)
    for r in split_of(cohort)["test"][:n]:
        raw, ann = night(r)
        ends = grid_ends(raw, ann, w, 37.3)[:50]
        x = inputs(raw, ends, w)
        d = max(float(np.abs(x[s][i] - preprocess(raw, e - w, w)[s]).max()) for i, e in enumerate(ends) for s in SIGNALS)
        print(f"{r}: max |vectorised - per-window| = {d:.2e} over {len(ends)} windows", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", choices=["score", "events", "chance", "timing", "chin_timing", "check"], required=True)
    ap.add_argument("--cohort", choices=["shhs1", "shhs2"])
    ap.add_argument("--run", default="v3w10")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="test nights (smoke run)")
    ap.add_argument("--val-nights", type=int, default=150)
    ap.add_argument("--nights", type=int, default=3, help="timing: nights to time")
    args = ap.parse_args()
    if args.phase == "score":
        score(args.cohort, args.run, args.workers, args.limit, args.val_nights)
    elif args.phase == "events":
        events(args.run)
    elif args.phase == "chance":
        chance(args.run, args.workers)
    elif args.phase == "timing":
        timing(args.cohort, args.run, args.nights)
    elif args.phase == "chin_timing":
        chin_timing(args.cohort, args.nights)
    else:
        check(args.cohort, args.run)


if __name__ == "__main__":
    main()
