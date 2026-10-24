"""Shared utilities: seeding, logging, patient ids, splits, manifest I/O."""
from __future__ import annotations

import logging
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

MANIFEST_COLUMNS = [
    "patient_id",
    "label",
    "event_type",
    "npy_path",
    "store_path",
    "store_index",
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_logger(name: str = "kite", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


_PID_RE = re.compile(r"(shhs[12]-\d+)", re.IGNORECASE)


def parse_patient_id(filename: str) -> str:
    match = _PID_RE.search(Path(filename).name)
    if not match:
        raise ValueError(f"Could not parse patient id from '{filename}'")
    return match.group(1).lower()


def subject_key(patient_id: str) -> str:
    """Visit-agnostic subject id: shhs1-200001 and shhs2-200001 -> 200001."""
    match = re.search(r"(\d+)$", str(patient_id))
    return match.group(1) if match else str(patient_id).lower()


def split_patients(
    patient_ids: Sequence[str],
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int = 42,
) -> Dict[str, List[str]]:
    total = train_frac + val_frac + test_frac
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split fractions must sum to 1.0 (got {total}).")

    unique = sorted(set(patient_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)

    n = len(unique)
    n_train = int(round(n * train_frac))
    n_val = int(round(n * val_frac))
    return {
        "train": unique[:n_train],
        "val": unique[n_train : n_train + n_val],
        "test": unique[n_train + n_val :],
    }


def write_manifest(rows: List[dict], manifest_path: Path) -> None:
    import csv

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in MANIFEST_COLUMNS})


def read_manifest(manifest_path: Path) -> List[dict]:
    import csv

    with open(manifest_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            row["label"] = int(row["label"])
            rows.append(row)
    return rows


def list_edf_files(edf_dir: Path, limit: Optional[int] = None) -> List[Path]:
    files = sorted(p for p in edf_dir.glob("*.edf") if not p.name.startswith("._"))
    if limit:
        files = files[:limit]
    return files
