"""Stage 1: build spectrogram windows for every patient and cache them.

Reads EDFs + annotations, extracts positive (pre-event) and negative (normal)
60 s windows, converts each to an STFT spectrogram, saves each as a ``.npy``
under ``cache/spectrograms/``, and writes ``cache/manifest.csv``.

Usage::

    python preprocess.py                 # process all patients
    python preprocess.py --limit 50      # quick subset for a smoke test
    python preprocess.py --workers 4     # parallel across patients
"""
from __future__ import annotations

import argparse
import re
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from config import CONFIG, Config
from data_loader import (
    extract_negative_windows,
    extract_positive_windows,
    filter_respiratory_events,
    load_emg_signal,
    parse_annotations,
    signal_to_spectrogram,
)
from utils import get_logger, parse_patient_id, set_seed, write_manifest

LOG = get_logger("preprocess")


def _annotation_for(patient_id: str, cfg: Config) -> Optional[Path]:
    """Find the annotation xml matching a patient id."""
    matches = list(cfg.paths.annot_dir.glob(f"{patient_id}*.xml"))
    # Prefer the NSRR scored-event file if multiple exist.
    for m in matches:
        if "nsrr" in m.name.lower():
            return m
    return matches[0] if matches else None


def _cache_rows_from_disk(cfg: Config) -> List[dict]:
    """Rebuild manifest rows by scanning cached .npy files.

    Robust to partial/interrupted runs: the manifest always reflects whatever
    is currently on disk. Label + patient come from the filename convention
    ``{patient_id}_{pos|neg}_{idx}.npy``.
    """
    rows: List[dict] = []
    for p in sorted(cfg.paths.spectrogram_dir.glob("*.npy")):
        if p.name.startswith("._"):
            continue
        m = re.match(r"(shhs2-\d+)_(pos|neg)_\d+\.npy", p.name)
        if not m:
            continue
        pid, kind = m.group(1), m.group(2)
        rows.append(
            {
                "patient_id": pid,
                "label": 1 if kind == "pos" else 0,
                "event_type": "event" if kind == "pos" else "normal",
                "npy_path": str(p),
            }
        )
    return rows


def _already_cached(patient_id: str, cfg: Config) -> bool:
    """True if this patient already has cached spectrograms."""
    return any(cfg.paths.spectrogram_dir.glob(f"{patient_id}_*.npy"))


def process_patient(edf_path: Path, cfg: Config, resume: bool = False) -> Tuple[List[dict], str]:
    """Process one patient; return (manifest_rows, status_message)."""
    rows: List[dict] = []
    try:
        patient_id = parse_patient_id(edf_path.name)
        if resume and _already_cached(patient_id, cfg):
            return rows, f"{patient_id}: already cached, skipped"
        ann_path = _annotation_for(patient_id, cfg)
        if ann_path is None:
            return rows, f"{patient_id}: no annotation, skipped"

        events = parse_annotations(ann_path)
        resp_events = filter_respiratory_events(events, cfg)
        if not resp_events:
            return rows, f"{patient_id}: no respiratory events, skipped"

        signal, fs = load_emg_signal(edf_path, cfg)
        rng = np.random.default_rng(hash(patient_id) % (2**32))

        positives = extract_positive_windows(signal, fs, resp_events, cfg)
        negatives = extract_negative_windows(signal, fs, resp_events, cfg, rng=rng)

        out_dir = cfg.paths.spectrogram_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        for i, (window, ev_type) in enumerate(positives):
            spec = signal_to_spectrogram(window, fs, cfg)
            npy_path = out_dir / f"{patient_id}_pos_{i:04d}.npy"
            np.save(npy_path, spec)
            rows.append(
                {
                    "patient_id": patient_id,
                    "label": 1,
                    "event_type": ev_type,
                    "npy_path": str(npy_path),
                }
            )

        for i, window in enumerate(negatives):
            spec = signal_to_spectrogram(window, fs, cfg)
            npy_path = out_dir / f"{patient_id}_neg_{i:04d}.npy"
            np.save(npy_path, spec)
            rows.append(
                {
                    "patient_id": patient_id,
                    "label": 0,
                    "event_type": "normal",
                    "npy_path": str(npy_path),
                }
            )

        return rows, f"{patient_id}: {len(positives)} pos, {len(negatives)} neg"
    except Exception as exc:  # keep the batch alive on a single bad file
        return rows, f"{edf_path.name}: ERROR {exc}\n{traceback.format_exc()}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build cached spectrograms.")
    parser.add_argument("--limit", type=int, default=None, help="Process only N patients.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes.")
    parser.add_argument("--resume", action="store_true",
                        help="Skip patients already cached (robust to interruptions).")
    args = parser.parse_args()

    cfg = CONFIG
    cfg.paths.ensure_dirs()
    set_seed(cfg.split.seed)

    # Skip macOS AppleDouble metadata files ("._foo.edf") that appear on exFAT.
    edf_files = sorted(
        p for p in cfg.paths.edf_dir.glob("*.edf") if not p.name.startswith("._")
    )
    if not edf_files:
        LOG.error("No EDF files in %s. Run extract_data.py first.", cfg.paths.edf_dir)
        return
    if args.limit:
        edf_files = edf_files[: args.limit]
    LOG.info("Processing %d patients with %d worker(s).", len(edf_files), args.workers)

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(process_patient, f, cfg, args.resume): f for f in edf_files}
            for done, fut in enumerate(as_completed(futures), 1):
                _, msg = fut.result()
                LOG.info("[%d/%d] %s", done, len(edf_files), msg.splitlines()[0])
                # Refresh manifest from disk periodically so an interruption
                # still leaves a usable manifest.
                if done % 50 == 0:
                    write_manifest(_cache_rows_from_disk(cfg), cfg.paths.manifest_path)
    else:
        for done, f in enumerate(edf_files, 1):
            _, msg = process_patient(f, cfg, args.resume)
            LOG.info("[%d/%d] %s", done, len(edf_files), msg.splitlines()[0])
            if done % 50 == 0:
                write_manifest(_cache_rows_from_disk(cfg), cfg.paths.manifest_path)

    # Final manifest reflects everything currently cached on disk.
    all_rows = _cache_rows_from_disk(cfg)
    n_pos = sum(r["label"] == 1 for r in all_rows)
    n_neg = sum(r["label"] == 0 for r in all_rows)
    write_manifest(all_rows, cfg.paths.manifest_path)
    LOG.info(
        "Manifest: %d windows (%d positive, %d negative) across %d patients -> %s",
        len(all_rows), n_pos, n_neg,
        len({r["patient_id"] for r in all_rows}), cfg.paths.manifest_path,
    )


if __name__ == "__main__":
    main()
