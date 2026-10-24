"""Per-patient window stores.

Each (patient, family) pair is cached as one stacked ``.npy`` plus a small JSON
sidecar holding per-window labels. The stacked file is opened with ``mmap_mode``
so individual windows are still read lazily.

The earlier layout wrote one ``.npy`` per window. That is unusable on the exFAT
volume this project lives on: its allocation block is 1 MiB, so a 4.5 KB
spectrogram consumed 1 MiB of disk, and exFAT has no directory index, so every
create in a 150k-entry directory degraded into a linear scan.
"""
from __future__ import annotations

import json
import re
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Shuffled training touches all ~2.6k patient stores per epoch, so the cache is
# sized to hold every one of them; re-opening a memmap on each miss made epochs
# I/O-bound. Memmaps cost address space and file descriptors (limit here is ~1M),
# not resident memory.
_STORE_CACHE_MAX = 4096
_STORE_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()


def store_paths(out_dir: Path, patient_id: str) -> Tuple[Path, Path]:
    return out_dir / f"{patient_id}.npy", out_dir / f"{patient_id}.json"


def is_cached(out_dir: Path, patient_id: str) -> bool:
    data_path, meta_path = store_paths(out_dir, patient_id)
    if data_path.exists() and meta_path.exists():
        return True
    # The 60 s cache predates the store layout. Probe the two possible first
    # windows by name rather than globbing, which is ruinous on exFAT.
    return (out_dir / f"{patient_id}_pos_0000.npy").exists() or (
        out_dir / f"{patient_id}_neg_0000.npy"
    ).exists()


def write_patient_store(
    out_dir: Path,
    patient_id: str,
    arrays: Sequence[np.ndarray],
    labels: Sequence[int],
    event_types: Sequence[str],
    window_sec: Optional[float] = None,
    extra: Optional[Dict] = None,
) -> List[dict]:
    """Write one patient's windows and return their manifest rows.

    ``extra`` holds per-window metadata (e.g. sleep stage, start time) that is
    stored in the JSON sidecar next to the labels.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path, meta_path = store_paths(out_dir, patient_id)

    if not arrays:
        return []

    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError(
            f"{patient_id}: inconsistent window shapes {sorted(shapes)}; "
            "cannot stack into a single store"
        )

    stacked = np.stack([np.asarray(a, dtype=np.float32) for a in arrays], axis=0)

    # np.save appends ".npy" unless handed an open file object, which would
    # defeat the atomic rename below.
    tmp_path = data_path.with_suffix(".npy.tmp")
    with open(tmp_path, "wb") as fh:
        np.save(fh, stacked)
    tmp_path.replace(data_path)

    meta = {
        "patient_id": patient_id,
        "count": int(stacked.shape[0]),
        "shape": [int(s) for s in stacked.shape[1:]],
        "window_sec": window_sec,
        "labels": [int(v) for v in labels],
        "event_types": list(event_types),
    }
    if extra:
        meta.update(extra)
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta))
    tmp_meta.replace(meta_path)

    return _rows_from_meta(meta, data_path)


def _rows_from_meta(meta: Dict, data_path: Path) -> List[dict]:
    rows: List[dict] = []
    for i, (label, ev_type) in enumerate(zip(meta["labels"], meta["event_types"])):
        rows.append(
            {
                "patient_id": meta["patient_id"],
                "label": int(label),
                "event_type": ev_type,
                "npy_path": "",
                "store_path": str(data_path),
                "store_index": i,
            }
        )
    return rows


def rows_from_store_dir(cache_dir: Path) -> List[dict]:
    """Rebuild manifest rows by reading the JSON sidecars (one per patient)."""
    rows: List[dict] = []
    if not cache_dir.exists():
        return rows
    for meta_path in sorted(cache_dir.glob("*.json")):
        if meta_path.name.startswith("._"):
            continue
        try:
            meta = json.loads(meta_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        data_path = meta_path.with_suffix(".npy")
        if not data_path.exists():
            continue
        rows.extend(_rows_from_meta(meta, data_path))
    if not rows:
        rows = _legacy_rows_from_dir(cache_dir)
    return rows


_LEGACY_RE = re.compile(r"(shhs2-\d+)_(pos|neg)_\d+\.npy$")


def _legacy_rows_from_dir(cache_dir: Path) -> List[dict]:
    """Scan the pre-store layout so an existing cache is never wiped."""
    rows: List[dict] = []
    for p in sorted(cache_dir.glob("*.npy")):
        if p.name.startswith("._"):
            continue
        m = _LEGACY_RE.match(p.name)
        if not m:
            continue
        pid, kind = m.group(1), m.group(2)
        rows.append(
            {
                "patient_id": pid,
                "label": 1 if kind == "pos" else 0,
                "event_type": "event" if kind == "pos" else "normal",
                "npy_path": str(p),
                "store_path": "",
                "store_index": "",
            }
        )
    return rows


def _open_store(path: str) -> np.ndarray:
    arr = _STORE_CACHE.get(path)
    if arr is not None:
        _STORE_CACHE.move_to_end(path)
        return arr
    arr = np.load(path, mmap_mode="r")
    _STORE_CACHE[path] = arr
    while len(_STORE_CACHE) > _STORE_CACHE_MAX:
        _STORE_CACHE.popitem(last=False)
    return arr


def load_window(row: dict) -> np.ndarray:
    """Load a single window, supporting both the store and legacy per-file layout."""
    store_path = row.get("store_path")
    if store_path:
        store = _open_store(str(store_path))
        return np.asarray(store[int(row["store_index"])])
    return np.load(row["npy_path"])


__all__ = [
    "store_paths",
    "is_cached",
    "write_patient_store",
    "rows_from_store_dir",
    "load_window",
]
