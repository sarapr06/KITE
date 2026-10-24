"""Validate and extract SHHS2 archives into data/edf and data/annotations."""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from typing import Optional

from pipeline.config import CONFIG
from pipeline.utils import get_logger

LOG = get_logger("pipeline.extract")


def validate_zip(zip_path: Path) -> Optional[zipfile.ZipFile]:
    if not zip_path.exists():
        LOG.error("Archive not found: %s", zip_path)
        return None
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as exc:
        LOG.error("Archive appears corrupt/truncated (%s): %s.", zip_path.name, exc)
        return None
    bad = zf.testzip()
    if bad is not None:
        LOG.error("CRC error in %s inside %s.", bad, zip_path.name)
        return None
    LOG.info("%s OK: %d entries.", zip_path.name, len(zf.namelist()))
    return zf


def extract_flat(zf: zipfile.ZipFile, dest_dir: Path, suffix: str) -> int:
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
            continue
        with zf.open(info) as src, open(target, "wb") as dst:
            dst.write(src.read())
        count += 1
        if count % 250 == 0:
            LOG.info("  ...extracted %d %s files", count, suffix)
    LOG.info("Extracted %d '%s' files -> %s", count, suffix, dest_dir)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract SHHS2 archives.")
    parser.add_argument("--check", action="store_true", help="Validate only.")
    args = parser.parse_args()

    paths = CONFIG.paths
    paths.ensure_dirs()

    # Prefer root-level / data/ zips; also accept MAK Drive download names.
    mak_dataset_dir = Path("/Volumes/MAK Drive/kite shhs2 dataset")
    dataset_candidates = [
        paths.project_root / "SHHS2_Dataset.zip",
        paths.data_dir / "SHHS2_Dataset.zip",
        paths.data_dir / "shhs2.zip",
        mak_dataset_dir / "shhs2.zip",
    ]
    annot_candidates = [
        paths.project_root / "SHHS2_Annotation.zip",
        paths.data_dir / "SHHS2 Annotations.zip",
        paths.data_dir / "SHHS2_Annotation.zip",
        paths.data_dir / "annotations.zip",
        mak_dataset_dir / "annotations.zip",
    ]
    dataset_zip_path = next((p for p in dataset_candidates if p.exists()), dataset_candidates[0])
    annotation_zip_path = next((p for p in annot_candidates if p.exists()), annot_candidates[0])

    dataset_zip = validate_zip(dataset_zip_path)
    annotation_zip = validate_zip(annotation_zip_path)

    if args.check:
        ok = dataset_zip is not None and annotation_zip is not None
        LOG.info("Validation %s.", "passed" if ok else "FAILED")
        return

    if dataset_zip is not None:
        extract_flat(dataset_zip, paths.edf_dir, ".edf")
    else:
        LOG.warning("Skipping EDF extraction (archive unusable / missing).")

    if annotation_zip is not None:
        extract_flat(annotation_zip, paths.annot_dir, ".xml")
    else:
        LOG.warning("Skipping annotation extraction (archive unusable / missing).")

    n_edf = len([p for p in paths.edf_dir.glob("*.edf") if not p.name.startswith("._")])
    n_xml = len(list(paths.annot_dir.glob("*.xml")))
    LOG.info("Done. %d EDF files, %d annotation files on disk.", n_edf, n_xml)


if __name__ == "__main__":
    main()
