"""One-pass cache builder for the corrected (v3) sampling design.

The v2 builder re-read every EDF once per (window length x family), i.e. 15
times per recording for the chin-EMG sweep. This reads each EDF once and
writes every window length and every chin-EMG family (STFT, scalogram,
MU-proxy features) from the same, reproducibly-seeded windows. Each store's
JSON sidecar also records the window's sleep stage, start time and the
event-free gap before it, so results can be stratified without
re-deriving window positions.

Usage (from project root)::

    python -m pipeline.preprocess_v3 --dataset shhs2 --workers 3
    python -m pipeline.preprocess_v3 --dataset shhs2 --manifest-only
"""
from __future__ import annotations

import argparse
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from pipeline.cache_io import is_cached, rows_from_store_dir, write_patient_store
from pipeline.config import EMG_FAMILIES, WINDOW_SWEEP_SEC, Config, config_for_run
from pipeline.io import annotation_for, load_channels, parse_annotations
from pipeline.io.annotations import parse_hypnogram
from pipeline.representations.features_mu import extract_mu_proxy_features
from pipeline.representations.scalogram import signal_to_scalogram
from pipeline.representations.stft import signal_to_spectrogram
from pipeline.utils import get_logger, list_edf_files, parse_patient_id, write_manifest
from pipeline.windows_v3 import extract_windows_v3, stable_seed

LOG = get_logger("pipeline.preprocess_v3")


def family_dir(cfg: Config, family: str) -> Path:
    return {
        "stft": cfg.paths.stft_dir,
        "scalogram": cfg.paths.scalogram_dir,
        "features_mu": cfg.paths.features_mu_dir,
    }[family]


def family_manifest(cfg: Config, family: str) -> Path:
    return {
        "stft": cfg.paths.stft_manifest,
        "scalogram": cfg.paths.scalogram_manifest,
        "features_mu": cfg.paths.features_mu_manifest,
    }[family]


def _encode(family: str, x: np.ndarray, fs: float, cfg: Config) -> np.ndarray:
    if family == "stft":
        return signal_to_spectrogram(x, fs, cfg)
    if family == "scalogram":
        return signal_to_scalogram(x, fs, cfg)
    if family == "features_mu":
        return extract_mu_proxy_features(x, fs)
    raise ValueError(family)


def build_patient_stores(
    patient_id: str,
    emg: np.ndarray,
    fs: float,
    events,
    hypnogram: np.ndarray,
    dataset: str,
    windows: Sequence[float] = WINDOW_SWEEP_SEC,
    families: Sequence[str] = EMG_FAMILIES,
    resume: bool = True,
) -> Dict[float, Tuple[int, int]]:
    """Write v3 stores for one recording from an already-loaded, filtered EMG.

    ``emg`` must come from ``pipeline.io.load_channels(edf, ("emg",))`` so the
    signal matches what the models see. Returns {window: (n_pos, n_neg)}.
    """
    summary: Dict[float, Tuple[int, int]] = {}
    for w in windows:
        cfg = config_for_run(w, dataset, design="v3")
        todo = [f for f in families if not (resume and is_cached(family_dir(cfg, f), patient_id))]
        if not todo:
            continue
        seed = stable_seed(patient_id, w, "v3")
        wins = extract_windows_v3(len(emg), fs, events, hypnogram, cfg, np.random.default_rng(seed))
        n_pos = sum(x.label for x in wins)
        summary[w] = (n_pos, len(wins) - n_pos)
        if not wins:
            continue
        extra = {
            "design": "v3",
            "seed": int(seed),
            "t_start": [round(x.t_start, 4) for x in wins],
            "stage": [int(x.stage) for x in wins],
            "prev_gap": [None if not np.isfinite(x.prev_gap) else round(x.prev_gap, 3) for x in wins],
        }
        labels = [x.label for x in wins]
        types = [x.event_type for x in wins]
        for fam in todo:
            arrays = [_encode(fam, emg[x.start_idx:x.end_idx], fs, cfg) for x in wins]
            write_patient_store(family_dir(cfg, fam), patient_id, arrays, labels, types,
                                window_sec=w, extra=extra)
    return summary


def process_record(edf_path: Path, dataset: str, windows, families, resume: bool) -> str:
    try:
        pid = parse_patient_id(edf_path.name)
        cfg = config_for_run(windows[0], dataset, design="v3")
        if resume and all(
            is_cached(family_dir(config_for_run(w, dataset, design="v3"), f), pid)
            for w in windows for f in families
        ):
            return f"{pid}: cached"
        ann = annotation_for(pid, cfg)
        if ann is None:
            return f"{pid}: no annotation"
        events = parse_annotations(ann)
        hyp = parse_hypnogram(ann)
        emg, fs = load_channels(edf_path, ("emg",), cfg)["emg"]
        summary = build_patient_stores(pid, emg, fs, events, hyp, dataset, windows, families, resume)
        return f"{pid}: " + ", ".join(f"{w:g}s {p}+{n}" for w, (p, n) in summary.items())
    except Exception as exc:  # pragma: no cover - logged per record
        return f"{edf_path.name}: ERROR {exc}\n{traceback.format_exc()}"


def rebuild_manifests(dataset: str, windows, families) -> None:
    for w in windows:
        cfg = config_for_run(w, dataset, design="v3")
        for fam in families:
            rows = rows_from_store_dir(family_dir(cfg, fam))
            write_manifest(rows, family_manifest(cfg, fam))
            LOG.info("%s %gs %s: %d windows (%d pos)", dataset, w, fam, len(rows),
                     sum(r["label"] == 1 for r in rows))


def main() -> None:
    ap = argparse.ArgumentParser(description="Build v3 (corrected) chin-EMG caches.")
    ap.add_argument("--dataset", required=True, choices=["shhs1", "shhs2"])
    ap.add_argument("--windows", type=float, nargs="*", default=list(WINDOW_SWEEP_SEC))
    ap.add_argument("--families", nargs="*", default=list(EMG_FAMILIES))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--manifest-only", action="store_true")
    args = ap.parse_args()

    if not args.manifest_only:
        cfg = config_for_run(args.windows[0], args.dataset, design="v3")
        edfs = list_edf_files(cfg.paths.edf_dir, limit=args.limit)
        LOG.info("%s: %d recordings, windows=%s, families=%s", args.dataset, len(edfs),
                 args.windows, args.families)
        resume = not args.no_resume
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(process_record, e, args.dataset, args.windows, args.families, resume)
                        for e in edfs]
                for i, fut in enumerate(as_completed(futs), 1):
                    LOG.info("[%d/%d] %s", i, len(edfs), fut.result().splitlines()[0])
        else:
            for i, e in enumerate(edfs, 1):
                LOG.info("[%d/%d] %s", i, len(edfs),
                         process_record(e, args.dataset, args.windows, args.families, resume).splitlines()[0])
    rebuild_manifests(args.dataset, args.windows, args.families)


if __name__ == "__main__":
    main()
