"""Validate and extract the SHHS2 archives into ``data/edf`` and ``data/annotations``.

The OneDrive archives nest their contents under ``SHHS Dataset 2/`` and
``SHHS2 Annotation/``. This script flattens that structure so downstream code
sees a clean ``data/edf/shhs2-XXXXXX.edf`` and
``data/annotations/shhs2-XXXXXX-nsrr.xml`` layout.

Usage::

    python extract_data.py            # extract both archives
    python extract_data.py --check    # validate archives only, do not extract
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from typing import Optional

from config import CONFIG
from utils import get_logger

LOG = get_logger("extract")


def validate_zip(zip_path: Path) -> Optional[zipfile.ZipFile]:
    """Open a zip and run testzip(); return the handle or None if unusable."""
    if not zip_path.exists():
        LOG.error("Archive not found: %s", zip_path)
        return None
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as exc:
        LOG.error(
            "Archive appears corrupt/truncated (%s): %s. "
            "Re-download from OneDrive.",
            zip_path.name,
            exc,
        )
        return None
    bad = zf.testzip()
    if bad is not None:
        LOG.error("CRC error in %s inside %s (truncated download?).", bad, zip_path.name)
        return None
    LOG.info("%s OK: %d entries.", zip_path.name, len(zf.namelist()))
    return zf


def extract_flat(zf: zipfile.ZipFile, dest_dir: Path, suffix: str) -> int:
    """Extract all entries ending in ``suffix`` into ``dest_dir`` (flattened)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = info.filename
        if not name.lower().endswith(suffix.lower()):
            continue
        target = dest_dir / Path(name).name
        if target.exists() and target.stat().st_size == info.file_size:
            count += 1
            continue  # already extracted
        with zf.open(info) as src, open(target, "wb") as dst:
            dst.write(src.read())
        count += 1
        if count % 250 == 0:
            LOG.info("  ...extracted %d %s files", count, suffix)
    LOG.info("Extracted %d '%s' files -> %s", count, suffix, dest_dir)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract SHHS2 archives.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only validate the archives; do not extract.",
    )
    args = parser.parse_args()

    paths = CONFIG.paths
    paths.ensure_dirs()

    dataset_zip = validate_zip(paths.dataset_zip)
    annotation_zip = validate_zip(paths.annotation_zip)

    if args.check:
        ok = dataset_zip is not None and annotation_zip is not None
        LOG.info("Validation %s.", "passed" if ok else "FAILED")
        return

    if dataset_zip is not None:
        extract_flat(dataset_zip, paths.edf_dir, ".edf")
    else:
        LOG.warning("Skipping EDF extraction (archive unusable).")

    if annotation_zip is not None:
        # NSRR scored-event annotations end in -nsrr.xml.
        extract_flat(annotation_zip, paths.annot_dir, ".xml")
    else:
        LOG.warning("Skipping annotation extraction (archive unusable).")

    n_edf = len(list(paths.edf_dir.glob("*.edf")))
    n_xml = len(list(paths.annot_dir.glob("*.xml")))
    LOG.info("Done. %d EDF files, %d annotation files on disk.", n_edf, n_xml)


if __name__ == "__main__":
    main()
