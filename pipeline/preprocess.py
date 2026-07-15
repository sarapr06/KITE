"""Build representation caches for each model family.

Usage (from project root)::

    python -m pipeline.preprocess --family stft --limit 50
    python -m pipeline.preprocess --family all
"""
from __future__ import annotations

import argparse
import re
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from pipeline.config import CONFIG, Config
from pipeline.io import (
    annotation_for,
    filter_respiratory_events,
    load_channels,
    parse_annotations,
)
from pipeline.representations.features_eeg_emg import extract_eeg_emg_features
from pipeline.representations.features_mu import extract_mu_proxy_features
from pipeline.representations.features_wavelet import extract_wavelet_multimodal_features
from pipeline.representations.scalogram import signal_to_scalogram
from pipeline.representations.sequences import pack_ecg_emg_sequence
from pipeline.representations.stft import signal_to_spectrogram
from pipeline.utils import get_logger, list_edf_files, parse_patient_id, set_seed, write_manifest
from pipeline.windows import (
    extract_negative_indices,
    extract_positive_indices,
    slice_multichannel,
)

LOG = get_logger("pipeline.preprocess")

FAMILIES = ("stft", "scalogram", "features_mu", "features_wavelet", "features_eeg_emg", "sequences")


def _cache_rows_from_disk(cache_dir: Path, kind_re: str = r"(shhs2-\d+)_(pos|neg)_\d+\.npy") -> List[dict]:
    rows: List[dict] = []
    for p in sorted(cache_dir.glob("*.npy")):
        if p.name.startswith("._"):
            continue
        m = re.match(kind_re, p.name)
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


def _family_paths(cfg: Config, family: str) -> Tuple[Path, Path, Tuple[str, ...]]:
    mapping = {
        "stft": (cfg.paths.stft_dir, cfg.paths.stft_manifest, ("emg",)),
        "scalogram": (cfg.paths.scalogram_dir, cfg.paths.scalogram_manifest, ("emg",)),
        "features_mu": (cfg.paths.features_mu_dir, cfg.paths.features_mu_manifest, ("emg",)),
        "features_wavelet": (
            cfg.paths.features_wavelet_dir,
            cfg.paths.features_wavelet_manifest,
            ("emg", "ecg", "eeg"),
        ),
        "features_eeg_emg": (
            cfg.paths.features_eeg_emg_dir,
            cfg.paths.features_eeg_emg_manifest,
            ("emg", "eeg"),
        ),
        "sequences": (cfg.paths.sequences_dir, cfg.paths.sequences_manifest, ("emg", "ecg")),
    }
    return mapping[family]


def _encode_window(family: str, chans: Dict[str, np.ndarray], fs_map: Dict[str, float], cfg: Config) -> np.ndarray:
    if family == "stft":
        return signal_to_spectrogram(chans["emg"], fs_map["emg"], cfg)
    if family == "scalogram":
        return signal_to_scalogram(chans["emg"], fs_map["emg"], cfg)
    if family == "features_mu":
        return extract_mu_proxy_features(chans["emg"], fs_map["emg"])
    if family == "features_wavelet":
        return extract_wavelet_multimodal_features(chans)
    if family == "features_eeg_emg":
        return extract_eeg_emg_features(chans, fs_map["emg"], fs_map["eeg"])
    if family == "sequences":
        return pack_ecg_emg_sequence(chans, cfg)
    raise ValueError(family)


def process_patient(
    edf_path: Path, family: str, cfg: Config, resume: bool = False
) -> Tuple[List[dict], str]:
    rows: List[dict] = []
    try:
        patient_id = parse_patient_id(edf_path.name)
        out_dir, _, needed = _family_paths(cfg, family)
        out_dir.mkdir(parents=True, exist_ok=True)
        if resume and any(out_dir.glob(f"{patient_id}_*.npy")):
            return rows, f"{patient_id}: already cached, skipped"

        ann_path = annotation_for(patient_id, cfg)
        if ann_path is None:
            return rows, f"{patient_id}: no annotation, skipped"

        events = parse_annotations(ann_path)
        resp_events = filter_respiratory_events(events, cfg)
        if not resp_events:
            return rows, f"{patient_id}: no respiratory events, skipped"

        loaded = load_channels(edf_path, needed, cfg)
        # Use EMG as reference timeline when present, else first channel.
        ref = "emg" if "emg" in loaded else next(iter(loaded))
        ref_sig, ref_fs = loaded[ref]
        fs_map = {k: v[1] for k, v in loaded.items()}
        rng = np.random.default_rng(hash(patient_id) % (2**32))

        pos_idx = extract_positive_indices(len(ref_sig), ref_fs, resp_events, cfg)
        neg_idx = extract_negative_indices(len(ref_sig), ref_fs, resp_events, cfg, rng=rng)

        for i, (s0, s1, ev_type) in enumerate(pos_idx):
            chans = slice_multichannel(loaded, s0, s1, ref_key=ref)
            arr = _encode_window(family, chans, fs_map, cfg)
            npy_path = out_dir / f"{patient_id}_pos_{i:04d}.npy"
            np.save(npy_path, arr)
            rows.append(
                {
                    "patient_id": patient_id,
                    "label": 1,
                    "event_type": ev_type,
                    "npy_path": str(npy_path),
                }
            )

        for i, (s0, s1) in enumerate(neg_idx):
            chans = slice_multichannel(loaded, s0, s1, ref_key=ref)
            arr = _encode_window(family, chans, fs_map, cfg)
            npy_path = out_dir / f"{patient_id}_neg_{i:04d}.npy"
            np.save(npy_path, arr)
            rows.append(
                {
                    "patient_id": patient_id,
                    "label": 0,
                    "event_type": "normal",
                    "npy_path": str(npy_path),
                }
            )

        return rows, f"{patient_id}: {len(pos_idx)} pos, {len(neg_idx)} neg"
    except Exception as exc:
        return rows, f"{edf_path.name}: ERROR {exc}\n{traceback.format_exc()}"


def run_family(family: str, cfg: Config, limit: Optional[int], workers: int, resume: bool) -> None:
    out_dir, manifest_path, _ = _family_paths(cfg, family)
    edf_files = list_edf_files(cfg.paths.edf_dir, limit=limit)
    if not edf_files:
        LOG.error("No EDF files in %s", cfg.paths.edf_dir)
        return
    LOG.info("Family=%s | %d patients | %d workers", family, len(edf_files), workers)

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(process_patient, f, family, cfg, resume): f for f in edf_files
            }
            for done, fut in enumerate(as_completed(futures), 1):
                _, msg = fut.result()
                LOG.info("[%d/%d] %s", done, len(edf_files), msg.splitlines()[0])
                if done % 50 == 0:
                    write_manifest(_cache_rows_from_disk(out_dir), manifest_path)
    else:
        for done, f in enumerate(edf_files, 1):
            _, msg = process_patient(f, family, cfg, resume)
            LOG.info("[%d/%d] %s", done, len(edf_files), msg.splitlines()[0])
            if done % 50 == 0:
                write_manifest(_cache_rows_from_disk(out_dir), manifest_path)

    all_rows = _cache_rows_from_disk(out_dir)
    write_manifest(all_rows, manifest_path)
    n_pos = sum(r["label"] == 1 for r in all_rows)
    LOG.info(
        "Family %s: %d windows (%d pos) -> %s",
        family,
        len(all_rows),
        n_pos,
        manifest_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build representation caches.")
    parser.add_argument(
        "--family",
        default="stft",
        choices=list(FAMILIES) + ["all"],
        help="Representation family to build.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = CONFIG
    cfg.paths.ensure_dirs()
    set_seed(cfg.split.seed)

    families = list(FAMILIES) if args.family == "all" else [args.family]
    for fam in families:
        run_family(fam, cfg, args.limit, args.workers, args.resume)


if __name__ == "__main__":
    main()
