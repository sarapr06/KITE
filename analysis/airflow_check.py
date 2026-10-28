"""Why airflow alone is weak on SHHS1 (E27 follow-up): the airflow channel compared by its EDF label.

The E27 one-signal airflow model is at chance on SHHS1 nights whose airflow channel is labelled "AIRFLOW"
and works on "NEW AIR" nights (and on SHHS2). For a sample of test nights per label this reads the raw
airflow and thorax channels and reports what the channel looks like:

  labels         every respiratory-looking label in the EDF (does an "AIRFLOW" night also carry "NEW AIR"?)
  channel        each airflow-candidate channel of the night (analysis.vetter_nam CHANNELS), measured alike;
                 "picked" marks the one E27 used (first candidate in list order)
  unit, range    physical dimension and range from the header
  breath_frac    share of 0.05-4.5 Hz power in the breathing band 0.1-0.7 Hz (Welch)
  thor_corr      median over 5-min sleep segments of the largest |correlation| with thorax within +-3 s,
                 both band-passed to 0.1-0.7 Hz (a working airflow sensor follows the breathing effort)
  flat_frac      share of 30-s epochs whose SD is below 5% of the night's median epoch SD

    python -m analysis.airflow_check --per-label 40

--phase only: the SHHS1 nights whose only airflow label is "AIRFLOW" (no second channel to fall back on), all of
them measured the same way and grouped by the header range; the unconnected-input signature is a +1 to -1 range
with no unit. Then E22 (modality_ablation/cohorts2) and E27 (vetter2) SHHS1 strictest AUCs with and without the
test nights that carry that signature, each with its own evaluation code.

    python -m analysis.airflow_check --phase only

--phase identify: what the unconnected "AIRFLOW" input picks up. On the checked nights that carry it next to a
working airflow channel, both channels are compared, the same way, with the night's other channels:
  ecg_coh       mean magnitude-squared coherence with ECG (low-passed and resampled to the channel's rate),
                0.7-4.5 Hz, 30-s segments
  hr_track      share of 60-s segments whose spectral peak in 0.7-3 Hz is within 0.1 Hz of the mean heart rate
                (H.R. channel) or twice it
  sound_corr    correlation of 1-s RMS with 1-s RMS of SOUND (10 Hz)
  emg_corr      Spearman correlation of log 1-s RMS (0.7-4.5 Hz) with log 1-s RMS of the chin EMG (10-45 Hz)
  pos_change    ratio of 1-s RMS in the 30 s around a POSITION change to its night median
  breath_coh    mean coherence with the working airflow channel (unconnected input) or with THOR RES (working
                channel), 0.15-0.5 Hz, 60-s segments
  levels        distinct sample values over the night

    python -m analysis.airflow_check --phase identify

--phase permute: does the unconnected input itself carry the first E22 run's extra breathing signal? The first-run
models (modality_ablation/cohorts, which read it on those nights) are scored on their own SHHS1 test windows as they
are, and with the airflow channel of the nights that carried the unconnected input shuffled across those nights'
windows (rng 0). If the input carried pre-event information, shuffling it lowers the AUC on those nights.

    python -m analysis.airflow_check --phase permute

--phase picks: every SHHS1 and SHHS2 night's airflow-candidate labels, the channel the first runs took ("AIRFLOW"
first) and the fixed order takes, and whether the "AIRFLOW" header has a +1 to -1 range and no unit. On SHHS1 that
marks the unconnected input; on SHHS2 the same header form is a working channel (the checked nights all breathe).

    python -m analysis.airflow_check --phase picks
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch

from analysis.vetter_nam import CHANNELS, split_of
from pipeline.config import PROJECT_ROOT, config_for_run
from pipeline.io.edf import read_channel_fast, read_edf_header

# the first E27 run, whose channel choice this diagnoses
CACHE = PROJECT_ROOT / "cache" / "vetter"
OUT = PROJECT_ROOT / "pipeline_outputs" / "vetter"
OUT2 = PROJECT_ROOT / "pipeline_outputs" / "vetter2"  # --phase only: the fixed-channel runs
RESP_WORDS = ("AIR", "FLOW", "AUX", "NASAL", "PRES", "CANN", "THERM")


def _dims(edf) -> list[str]:
    with open(edf, "rb") as fh:
        hdr = fh.read(256)
        ns = int(hdr[252:256].decode().strip())
        sh = fh.read(ns * 256)
    return [sh[96 * ns + i * 8: 96 * ns + (i + 1) * 8].decode("latin-1").strip() for i in range(ns)]


def _band(x: np.ndarray, fs: float) -> np.ndarray:
    return sosfiltfilt(butter(2, [0.1, 0.7], btype="band", fs=fs, output="sos"), x)


def _channel(edf, h, i: int):
    """Channel i by index (labels can repeat, so read_channel_fast's lookup by name is not enough)."""
    hh = dict(h, labels=[f"#{j}" for j in range(len(h["labels"]))])
    return read_channel_fast(edf, f"#{i}", hh)


def check(record: str, label: str, i: int, picked: bool) -> dict:
    cfg = config_for_run(10.0, record.split("-")[0], design="v3")
    edf = cfg.paths.edf_dir / f"{record}.edf"
    h = read_edf_header(edf)
    air, fs = _channel(edf, h, i)
    thor, fst = read_channel_fast(edf, "THOR RES", h)
    if fst != fs:
        thor = np.interp(np.arange(air.size) / fs, np.arange(thor.size) / fst, thor)
    n = min(air.size, thor.size)
    air, thor = air[:n], thor[:n]
    f, p = welch(air, fs=fs, nperseg=int(60 * fs))
    breath = p[(f >= 0.1) & (f <= 0.7)].sum() / p[(f >= 0.05) & (f <= 4.5)].sum()
    ep = int(30 * fs)
    sd = air[: n // ep * ep].reshape(-1, ep).std(1)
    a, t = _band(air, fs), _band(thor, fs)
    seg, lag = int(300 * fs), int(3 * fs)
    corrs = []
    for s in range(0, n - seg, seg):
        x, y = a[s:s + seg], t[s:s + seg]
        if x.std() < 1e-9 or y.std() < 1e-9:
            continue
        c = [abs(np.corrcoef(x[max(0, k):seg + min(0, k)], y[max(0, -k):seg - max(0, k)])[0, 1])
             for k in range(-lag, lag + 1, max(1, int(fs / 2)))]
        corrs.append(max(c))
    return {"record": record, "label": label, "channel": h["labels"][i], "channel_index": i, "picked": picked,
            "labels": "|".join(l for l in h["labels"] if any(w in l.upper() for w in RESP_WORDS)),
            "unit": _dims(edf)[i], "pmin": h["pmin"][i], "pmax": h["pmax"][i], "fs": fs,
            "breath_frac": float(breath), "thor_corr": float(np.median(corrs)) if corrs else np.nan,
            "flat_frac": float((sd < 0.05 * np.median(sd)).mean())}


def _labels(p):
    return p.stem, read_edf_header(p)["labels"]


def _only_one(job):
    r, labels = job
    try:
        return check(r, "AIRFLOW", [x.lower() for x in labels].index("airflow"), True)
    except Exception as exc:  # noqa: BLE001
        return {"record": r, "label": "AIRFLOW", "error": str(exc)[:120]}


def airflow_only(workers: int) -> None:
    from concurrent.futures import ProcessPoolExecutor

    if (OUT2 / "airflow_only_nights.csv").exists():  # measured already: the AUCs only
        d = pd.read_csv(OUT2 / "airflow_only_nights.csv")
        sensitivity(set(d.record[d.unconnected_signature]))
        return
    edf_dir = config_for_run(10.0, "shhs1", design="v3").paths.edf_dir
    alt = [c.lower() for c in CHANNELS["airflow"] if c.lower() != "airflow"]
    with ProcessPoolExecutor(workers) as ex:
        hl = dict(ex.map(_labels, sorted(edf_dir.glob("shhs1-*.edf")), chunksize=50))
        only = sorted(r for r, labs in hl.items() if "airflow" in [x.lower() for x in labs]
                      and not any(x.lower() in alt for x in labs))
        d = pd.DataFrame(list(ex.map(_only_one, [(r, hl[r]) for r in only])))
    sp = split_of("shhs1")
    d["split"] = d.record.map({r: k for k, v in sp.items() for r in v})
    d["unconnected_signature"] = (d.pmin == 1) & (d.pmax == -1) & (d.unit == "")
    d.to_csv(OUT2 / "airflow_only_nights.csv", index=False)
    print(d.groupby("unconnected_signature").agg(n=("record", "size"), breath_frac=("breath_frac", "median"),
                                                 thor_corr=("thor_corr", "median")).to_string(), flush=True)
    drop = set(d.record[d.unconnected_signature])
    sensitivity(drop)


def sensitivity(drop: set) -> None:
    """SHHS1 strictest AUC of the E22 and E27 models with and without the given recordings."""
    from analysis import modality_cohort as mc
    from analysis import vetter_nam as vn
    from analysis import stats as st
    from analysis.common import SLEEP_CODES, sleep_wake_only_records
    from analysis.modality_reeval import STRICT, slices
    from analysis.modality_signals import frames
    from analysis.v3_scores import clusters

    sw = sleep_wake_only_records()
    rows = []
    sc = pd.read_parquet(mc.ROOT / "shhs1" / "scores.parquet")
    sc = sc[(sc.train_h == 0) & ~sc.record.isin(sw)]
    meta, meta_h = mc.test_meta(sorted({mc.cache_dir("shhs1") / f"{r}.npz" for r in sc.record.unique()}))
    for keep, label in ((lambda r: r == r, "all test nights"), (lambda r: ~r.isin(drop), "without unconnected-AIRFLOW nights")):
        s = sc[keep(sc.record)]
        for name in ("resp", "emg_resp", "all"):
            d0, d5 = frames(s, meta, meta_h, name)
            for h, d in ((0.0, d0), (5.0, d5)):
                r = [x for x in slices(d, {"config": name}) if x["slice"] == STRICT][0]
                rows.append({"experiment": "E22", "model": name, "lag_sec": h, "test_set": label, "auc": r["auc"],
                             "lo": r["lo"], "hi": r["hi"], "n_pos": r["n_pos"], "recordings": d.record.nunique()})
    sleep = lambda x: x[x.stage.isin(SLEEP_CODES)]
    for run, lag in (("paper_lag15", 15), ("paper_lag15_gap_airflow", 15), ("v3w10", 0), ("v3w10", 5),
                     ("v3w10_gap_airflow", 5)):
        w = vn.PAPER_W if run.startswith("paper") else vn.V3["v3w10"][0]
        d = vn.seed_average(run, "shhs1")
        d = d[~d.record.isin(sw)]
        for keep, label in ((d.record == d.record, "all test nights"), (~d.record.isin(drop), "without unconnected-AIRFLOW nights")):
            x = d[keep]
            pos, neg = x[(x.label == 1) & (x.lag == lag)], x[x.label == 0]
            iso = pos.gap_onset.fillna(np.inf) >= 120 + 2 * w
            both = pd.concat([sleep(pos[(pos.context == "consolidated") & iso]), sleep(neg[neg.context == "consolidated"])])
            a = st.stratified_auc(both.label.values, both.prob.values, both.stage.values, clusters(both.record.values), B=vn.B)
            rows.append({"experiment": "E27", "model": run, "lag_sec": lag, "test_set": label, "auc": a["est"],
                         "lo": a["lo"], "hi": a["hi"], "n_pos": int(both.label.sum()), "recordings": both.record.nunique()})
    out = pd.DataFrame(rows)
    out.to_csv(OUT2 / "airflow_only_sensitivity.csv", index=False)
    print(out.round(3).to_string(), flush=True)


def _rms1(x: np.ndarray, fs: float) -> np.ndarray:
    n = int(fs)
    return np.sqrt((x[: x.size // n * n].reshape(-1, n) ** 2).mean(1))


def identify_one(record: str) -> list[dict]:
    from scipy.signal import coherence, resample_poly
    from scipy.stats import spearmanr

    cfg = config_for_run(10.0, "shhs1", design="v3")
    edf = cfg.paths.edf_dir / f"{record}.edf"
    h = read_edf_header(edf)
    labs = [x.lower() for x in h["labels"]]
    get = lambda name: read_channel_fast(edf, h["labels"][labs.index(name.lower())], h)
    ecg, fe = get("ECG")
    hr, fh = get("H.R.")
    emg, fm = get("EMG")
    snd, fsd = get("SOUND") if "sound" in labs else (None, None)
    pos, fp = get("POSITION") if "position" in labs else (None, None)
    alt = next(i for i, x in enumerate(labs) if x in [c.lower() for c in CHANNELS["airflow"]] and x != "airflow")
    working, _ = _channel(edf, h, alt)
    thor, _ = get("THOR RES")
    rows = []
    for which, i in (("unconnected AIRFLOW", labs.index("airflow")), (h["labels"][alt], alt)):
        x, fs = _channel(edf, h, i)
        e = resample_poly(sosfiltfilt(butter(4, 0.45 * fs, fs=fe, output="sos"), ecg), int(fs), int(fe))
        n = min(x.size, e.size)
        f, c = coherence(x[:n], e[:n], fs=fs, nperseg=int(30 * fs))
        band = (f >= 0.7) & (f <= 4.5)
        seg, hits = int(60 * fs), []
        for k in range(0, n - seg, seg):
            ff, pp = welch(x[k:k + seg] - x[k:k + seg].mean(), fs=fs, nperseg=seg)
            m = (ff >= 0.7) & (ff <= 3.0)
            hz = np.nanmean(hr[int(k / fs * fh):int((k + seg) / fs * fh)]) / 60.0
            if not np.isfinite(hz) or hz <= 0 or pp[m].sum() <= 0:
                continue
            peak = ff[m][np.argmax(pp[m])]
            hits.append(min(abs(peak - hz), abs(peak - 2 * hz)) < 0.1)
        xb = sosfiltfilt(butter(2, [0.7, min(4.5, 0.45 * fs)], btype="band", fs=fs, output="sos"), x)
        r_x = _rms1(xb, fs)
        r_m = _rms1(sosfiltfilt(butter(4, [10, 45], btype="band", fs=fm, output="sos"), emg), fm)
        k = min(r_x.size, r_m.size)
        ok = (r_x[:k] > 0) & (r_m[:k] > 0)
        ref = working if i != alt else thor
        k2 = min(x.size, ref.size)
        fb, cb = coherence(x[:k2], ref[:k2], fs=fs, nperseg=int(60 * fs))
        row = {"record": record, "channel": which, "levels": int(np.unique(x).size),
               "breath_coh": float(cb[(fb >= 0.15) & (fb <= 0.5)].mean()), "ecg_coh": float(c[band].mean()),
               "hr_track": float(np.mean(hits)) if hits else np.nan,
               "emg_corr": float(spearmanr(np.log(r_x[:k][ok]), np.log(r_m[:k][ok]))[0]) if ok.sum() > 100 else np.nan}
        if snd is not None:
            r_s = _rms1(snd - snd.mean(), fsd)
            k = min(r_s.size, _rms1(x, fs).size)
            row["sound_corr"] = float(np.corrcoef(_rms1(x - x.mean(), fs)[:k], r_s[:k])[0, 1])
        if pos is not None:
            ch = np.flatnonzero(np.diff(np.round(pos)) != 0) / fp
            near = np.zeros(r_x.size, bool)
            for t in ch:
                near[max(0, int(t) - 15):int(t) + 15] = True
            row["pos_change"] = float(np.median(r_x[near]) / np.median(r_x)) if near.any() else np.nan
            row["pos_changes"] = len(ch)
        rows.append(row)
    return rows


def identify(workers: int) -> None:
    from concurrent.futures import ProcessPoolExecutor

    d = pd.read_csv(OUT / "airflow_check.csv")
    recs = sorted(d[(d.cohort == "shhs1") & (d.channel == "AIRFLOW") & d.picked & (d.breath_frac < 0.4)
                    & d.labels.str.contains("NEW AIR|New Air|NEWAIR|New A/F|AUX", regex=True)].record.unique())
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for part in ex.map(identify_one, recs) for r in part]
    out = pd.DataFrame(rows)
    out.to_csv(OUT2 / "airflow_identify.csv", index=False)
    out["kind"] = np.where(out.channel == "unconnected AIRFLOW", "unconnected AIRFLOW", "working airflow")
    print(f"{len(recs)} nights", flush=True)
    print(out.drop(columns=["record", "channel"]).groupby("kind").median().round(3).T.to_string(), flush=True)


def permute() -> None:
    import torch

    from analysis import modality_cohort as mc
    from analysis.common import sleep_wake_only_records
    from analysis.modality_ablation import LateFusion
    from analysis.modality_ablation import OUT as MA
    from analysis.modality_reeval import STRICT, slices
    from analysis.modality_signals import SEEDS, channel_idx, frames, predict

    old = MA / "cohorts" / "shhs1"
    edf_dir = config_for_run(10.0, "shhs1", design="v3").paths.edf_dir
    alt = [c.lower() for c in CHANNELS["airflow"] if c.lower() != "airflow"]
    sw = sleep_wake_only_records()
    test = [r for r in split_of("shhs1")["test"] if (old / "cache" / f"{r}.npz").exists() and r not in sw]
    changed = {r for r in test if (lambda l: "airflow" in l and any(a in l for a in alt))(
        [x.lower() for x in read_edf_header(edf_dir / f"{r}.edf")["labels"]])}
    files = [old / "cache" / f"{r}.npz" for r in test]
    te, te5 = mc.load(files), mc.load(files, mc.H)
    pos5 = te5["label"] == 1
    meta, meta_h = mc.test_meta(files)
    rng = np.random.default_rng(0)
    ai = mc.NAMES.index("airflow")
    rows = []
    for name in ("resp", "all"):
        idx = channel_idx(mc.CONFIGS[name])
        j = idx.index(ai)
        for shuffled in (False, True):
            parts = []
            for seed in SEEDS:
                net = LateFusion(len(idx))
                net.load_state_dict(torch.load(old / "models" / f"{name}_h0_s{seed}.pt", map_location="cpu"))
                for h, src, sel in ((0.0, te, np.ones(len(te["label"]), bool)), (mc.H, te5, pos5)):
                    x, m = src["x"][sel][:, idx], src["mask"][sel][:, idx]
                    if shuffled:
                        x = x.copy()
                        on = np.flatnonzero(np.isin(src["record"][sel], list(changed)))
                        x[on, j] = x[rng.permutation(on), j]
                    parts.append(pd.DataFrame({"config": name, "seed": seed, "horizon_sec": h, "record": src["record"][sel],
                                               "row": src["row"][sel], "label": src["label"][sel].astype(int),
                                               "prob": predict(net, np.ascontiguousarray(x), np.ascontiguousarray(m), "cpu")}))
            sc = pd.concat(parts, ignore_index=True)
            for group, keep in (("nights with the unconnected input", list(changed)),
                                ("nights with working airflow only", sorted(set(test) - changed))):
                g = sc[sc.record.isin(keep)]
                d0, d5 = frames(g, meta[meta.record.isin(keep)], meta_h[meta_h.record.isin(keep)], name)
                for h, d in ((0.0, d0), (mc.H, d5)):
                    for r in slices(d, {"config": name}):
                        if r["slice"] in (STRICT, "all windows (plain ROC-AUC)"):
                            rows.append({"model": name, "airflow": "shuffled" if shuffled else "as recorded",
                                         "nights": group, "horizon_sec": h, "slice": r["slice"], "auc": r["auc"],
                                         "lo": r["lo"], "hi": r["hi"], "n_pos": r["n_pos"]})
    out = pd.DataFrame(rows)
    out.to_csv(OUT2 / "airflow_permute.csv", index=False)
    print(out.round(3).to_string(), flush=True)


def _picks(p):
    h = read_edf_header(p)
    labs = h["labels"]
    dims = _dims(p)
    first = lambda order: next((l for c in order for l in labs if l.lower() == c.lower() or c.lower() in l.lower()), None)
    i = next((k for k, l in enumerate(labs) if l.lower() == "airflow"), None)
    return {"record": p.stem, "cohort": p.stem.split("-")[0],
            "airflow_labels": "|".join(l for l in labs if any(w in l.upper() for w in ("AIR", "AUX", "A/F"))),
            "first_run_pick": first(["AIRFLOW", "NEW AIR", "NASAL"]), "fixed_pick": first(CHANNELS["airflow"] + ["NASAL"]),
            "airflow_header_pm1_no_unit": i is not None and h["pmin"][i] == 1 and h["pmax"][i] == -1 and dims[i] == ""}


def picks(workers: int) -> None:
    from concurrent.futures import ProcessPoolExecutor

    edfs = [p for c in ("shhs1", "shhs2") for p in sorted(config_for_run(10.0, c, design="v3").paths.edf_dir.glob(f"{c}-*.edf"))]
    with ProcessPoolExecutor(workers) as ex:
        d = pd.DataFrame(list(ex.map(_picks, edfs, chunksize=50)))
    d.to_csv(OUT2 / "airflow_picks.csv", index=False)
    print(d.groupby(["cohort", "first_run_pick", "fixed_pick", "airflow_header_pm1_no_unit"], dropna=False).size().to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", choices=["check", "only", "identify", "permute", "picks"], default="check")
    ap.add_argument("--per-label", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.phase == "only":
        airflow_only(args.workers)
        return
    if args.phase == "identify":
        identify(args.workers)
        return
    if args.phase == "permute":
        permute()
        return
    if args.phase == "picks":
        picks(args.workers)
        return
    rows = []
    for cohort in ("shhs1", "shhs2"):
        log = [json.loads(l) for l in (CACHE / cohort / "build_log.jsonl").open()]
        test = set(split_of(cohort)["test"])
        by = {}
        for j in log:
            if j["record"] in test and j.get("ch_airflow"):
                by.setdefault(j["ch_airflow"], []).append(j["record"])
        rng = np.random.default_rng(0)
        for label, recs in sorted(by.items()):
            for r in rng.choice(sorted(recs), size=min(args.per_label, len(recs)), replace=False):
                labels = read_edf_header(config_for_run(10.0, cohort, design="v3").paths.edf_dir / f"{r}.edf")["labels"]
                cands = [c.lower() for c in CHANNELS["airflow"]]
                for i, lab in enumerate(labels):
                    if lab.lower() not in cands:
                        continue
                    try:
                        rows.append({"cohort": cohort, **check(str(r), label, i, i == labels.index(label))})
                    except Exception as exc:  # noqa: BLE001
                        print(f"{r} {lab}: {exc}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "airflow_check.csv", index=False)
    print(d.groupby(["cohort", "label", "picked", "channel"]).agg(n=("record", "size"), unit=("unit", lambda s: s.value_counts().to_dict()),
                                             breath_frac=("breath_frac", "median"), thor_corr=("thor_corr", "median"),
                                             flat_frac=("flat_frac", "median")).to_string())
    print(d.groupby(["cohort", "label"]).labels.value_counts().to_string())


if __name__ == "__main__":
    main()
