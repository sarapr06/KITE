"""Shared utilities: seeding, logging, patient-level splitting, manifest I/O."""
from __future__ import annotations

import logging
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Seed python, numpy, and torch (if available) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # torch not installed in this environment
        pass


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str = "kite", level: int = logging.INFO) -> logging.Logger:
    """Return a module logger with a single stream handler."""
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


# ---------------------------------------------------------------------------
# Patient id parsing
# ---------------------------------------------------------------------------

_PID_RE = re.compile(r"(shhs2-\d+)", re.IGNORECASE)


def parse_patient_id(filename: str) -> str:
    """Extract the ``shhs2-XXXXXX`` id from an EDF or annotation filename."""
    match = _PID_RE.search(Path(filename).name)
    if not match:
        raise ValueError(f"Could not parse patient id from '{filename}'")
    return match.group(1).lower()


# ---------------------------------------------------------------------------
# Patient-level splitting
# ---------------------------------------------------------------------------

def split_patients(
    patient_ids: Sequence[str],
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Split unique patient ids into train/val/test with no patient overlap.

    Returns a dict with keys ``train``, ``val``, ``test`` mapping to id lists.
    """
    total = train_frac + val_frac + test_frac
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split fractions must sum to 1.0 (got {total}).")

    unique = sorted(set(patient_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)

    n = len(unique)
    n_train = int(round(n * train_frac))
    n_val = int(round(n * val_frac))
    # Remainder goes to test to guarantee every id is assigned exactly once.
    train_ids = unique[:n_train]
    val_ids = unique[n_train : n_train + n_val]
    test_ids = unique[n_train + n_val :]

    return {"train": train_ids, "val": val_ids, "test": test_ids}


# ---------------------------------------------------------------------------
# Manifest I/O
# ---------------------------------------------------------------------------

MANIFEST_COLUMNS = ["patient_id", "label", "event_type", "npy_path"]


def write_manifest(rows: List[dict], manifest_path: Path) -> None:
    """Write manifest rows to CSV (pandas-free to avoid a hard dependency)."""
    import csv

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in MANIFEST_COLUMNS})


def read_manifest(manifest_path: Path) -> List[dict]:
    """Read a manifest CSV into a list of dicts."""
    import csv

    with open(manifest_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            row["label"] = int(row["label"])
            rows.append(row)
    return rows
