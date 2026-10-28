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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-label", type=int, default=40)
    args = ap.parse_args()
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
