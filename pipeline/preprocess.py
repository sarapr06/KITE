"""Build representation caches for each model family.

Usage (from project root)::

    python -m pipeline.preprocess --family stft --limit 50
    python -m pipeline.preprocess --family all
"""
from __future__ import annotations

import argparse
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from pipeline.cache_io import is_cached, rows_from_store_dir, write_patient_store
from pipeline.config import CONFIG, Config, config_for_run, EMG_FAMILIES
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
from pipeline.windows_v3 import stable_seed

LOG = get_logger("pipeline.preprocess")

FAMILIES = ("stft", "scalogram", "features_mu", "features_wavelet", "features_eeg_emg", "sequences")


def _cache_rows_from_disk(cache_dir: Path) -> List[dict]:
    return rows_from_store_dir(cache_dir)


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
        if resume and is_cached(out_dir, patient_id):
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
        # crc32-based seed: Python's str hash() is salted per process, which
        # made v2 negatives irreproducible and different for every family.
        rng = np.random.default_rng(stable_seed(patient_id, cfg.window.window_sec, "v2"))

        pos_idx = extract_positive_indices(len(ref_sig), ref_fs, resp_events, cfg)
        neg_idx = extract_negative_indices(len(ref_sig), ref_fs, resp_events, cfg, rng=rng)

        arrays: List[np.ndarray] = []
        labels: List[int] = []
        event_types: List[str] = []

        for s0, s1, ev_type in pos_idx:
            chans = slice_multichannel(loaded, s0, s1, ref_key=ref)
            arrays.append(_encode_window(family, chans, fs_map, cfg))
            labels.append(1)
            event_types.append(ev_type)

        for s0, s1 in neg_idx:
            chans = slice_multichannel(loaded, s0, s1, ref_key=ref)
            arrays.append(_encode_window(family, chans, fs_map, cfg))
            labels.append(0)
            event_types.append("normal")

        if not arrays:
            return rows, f"{patient_id}: no usable windows, skipped"

        rows = write_patient_store(
            out_dir,
            patient_id,
            arrays,
            labels,
            event_types,
            window_sec=cfg.window.window_sec,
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

    # Rebuilding the manifest rescans every sidecar, so checkpoint sparingly.
    checkpoint_every = 200

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(process_patient, f, family, cfg, resume): f for f in edf_files
            }
            for done, fut in enumerate(as_completed(futures), 1):
                _, msg = fut.result()
                LOG.info("[%d/%d] %s", done, len(edf_files), msg.splitlines()[0])
                if done % checkpoint_every == 0:
                    write_manifest(_cache_rows_from_disk(out_dir), manifest_path)
    else:
        for done, f in enumerate(edf_files, 1):
            _, msg = process_patient(f, family, cfg, resume)
            LOG.info("[%d/%d] %s", done, len(edf_files), msg.splitlines()[0])
            if done % checkpoint_every == 0:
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
        choices=list(FAMILIES) + ["all", "emg"],
        help="Representation family to build.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--window-sec",
        type=float,
        default=None,
        help="Pre-apnea window length in seconds (default: config 60). Use 5 or 10 for shorter horizons.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="shhs2",
        choices=["shhs1", "shhs2"],
        help="SHHS1 or SHHS2 (combined is trained from both caches, not preprocessed separately).",
    )
    args = parser.parse_args()

    cfg = config_for_run(args.window_sec, args.dataset)
    cfg.paths.ensure_dirs()
    set_seed(cfg.split.seed)
    LOG.info(
        "dataset=%s | window_sec=%.1f | cache=%s | edf=%s",
        cfg.dataset,
        cfg.window.window_sec,
        cfg.paths.cache_dir,
        cfg.paths.edf_dir,
    )

    if args.family == "all":
        families = list(FAMILIES)
    elif args.family == "emg":
        families = list(EMG_FAMILIES)
    else:
        families = [args.family]
    for fam in families:
        run_family(fam, cfg, args.limit, args.workers, args.resume)


if __name__ == "__main__":
    main()
