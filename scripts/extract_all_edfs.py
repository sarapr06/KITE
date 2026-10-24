"""Extract SHHS2 EDFs from MAK streaming zip + USB batch zips without duplicates.

The MAK Drive ``shhs2.zip`` is a truncated streaming ZIP (no EOCD, data
descriptors with zero sizes in local headers). We parse local headers and
``PK\\x07\\x08`` descriptors to recover every intact stored EDF.
"""
from __future__ import annotations

import re
import struct
import zipfile
from pathlib import Path

MAK_ZIP = Path("/Volumes/MAK Drive/kite shhs2 dataset/shhs2.zip")
ANNOT_ZIP = Path("/Volumes/MAK Drive/kite shhs2 dataset/annotations.zip")
USB_BATCH_DIR = Path("/Volumes/Sara_USB/kite/data/shhs2")
EDF_DIR = Path("/Volumes/MAK Drive/kite/data/edf")
ANNOT_DIR = Path("/Volumes/MAK Drive/kite/data/annotations")

PID_RE = re.compile(r"(shhs2-\d+)", re.I)


def patient_id(name: str) -> str | None:
    m = PID_RE.search(name)
    return m.group(1).lower() if m else None


def existing_edf_sizes(edf_dir: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for p in edf_dir.glob("shhs2-*.edf"):
        if p.name.startswith("._"):
            continue
        pid = patient_id(p.name)
        if pid:
            out[pid] = p.stat().st_size
    return out


def extract_annotations() -> int:
    """Extract XML annotations; skip files that already match zip size."""
    ANNOT_DIR.mkdir(parents=True, exist_ok=True)
    if not ANNOT_ZIP.exists():
        print(f"WARN: missing {ANNOT_ZIP}", flush=True)
        return 0
    n = 0
    with zipfile.ZipFile(ANNOT_ZIP) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".xml"):
                continue
            name = Path(info.filename).name
            if name.startswith("._"):
                continue
            target = ANNOT_DIR / name
            if target.exists() and target.stat().st_size == info.file_size:
                n += 1
                continue
            with zf.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())
            n += 1
            if n % 500 == 0:
                print(f"  annotations extracted/kept: {n}", flush=True)
    print(f"Annotations done: {n} xml files in {ANNOT_DIR}", flush=True)
    return n


def extract_usb_batches(have: dict[str, int]) -> int:
    """Extract missing EDFs from Sara_USB batch zips."""
    if not USB_BATCH_DIR.exists():
        print(f"WARN: USB batch dir missing: {USB_BATCH_DIR}", flush=True)
        return 0
    EDF_DIR.mkdir(parents=True, exist_ok=True)
    added = 0
    for zp in sorted(USB_BATCH_DIR.glob("shhs*.zip")):
        if zp.name.startswith("._"):
            continue
        try:
            zf = zipfile.ZipFile(zp)
        except zipfile.BadZipFile as exc:
            print(f"WARN: bad zip {zp.name}: {exc}", flush=True)
            continue
        with zf:
            for info in zf.infolist():
                if info.is_dir() or not info.filename.lower().endswith(".edf"):
                    continue
                name = Path(info.filename).name
                if name.startswith("._"):
                    continue
                pid = patient_id(name)
                if not pid:
                    continue
                target = EDF_DIR / name
                if pid in have and have[pid] == info.file_size:
                    continue
                if target.exists() and target.stat().st_size == info.file_size:
                    have[pid] = info.file_size
                    continue
                with zf.open(info) as src, open(target, "wb") as dst:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        dst.write(chunk)
                have[pid] = info.file_size
                added += 1
                if added % 25 == 0:
                    print(f"  USB batches: +{added} new EDFs (have={len(have)})", flush=True)
        print(f"  finished {zp.name}; total have={len(have)} (+{added} this run so far)", flush=True)
    print(f"USB batches done: +{added} new EDFs", flush=True)
    return added


def _read_local_header(f) -> tuple[dict, int] | None:
    sig = f.read(4)
    if len(sig) < 4:
        return None
    if sig != b"PK\x03\x04":
        return None
    hdr = f.read(26)
    if len(hdr) < 26:
        return None
    ver, flags, method, _mt, _md, crc, csize, usize, nlen, elen = struct.unpack(
        "<HHHHHIIIHH", hdr
    )
    name = f.read(nlen)
    f.read(elen)
    return (
        {
            "flags": flags,
            "method": method,
            "crc": crc,
            "csize": csize,
            "usize": usize,
            "name": name.decode("utf-8", "replace"),
        },
        f.tell(),
    )


def _find_data_descriptor(f, data_start: int, max_scan: int = 300_000_000) -> tuple[int, int, int] | None:
    """Return (desc_pos, csize, usize) for a PK\\x07\\x08 descriptor after data_start."""
    f.seek(data_start)
    scanned = 0
    prev = b""
    while scanned < max_scan:
        chunk = f.read(1 << 20)
        if not chunk:
            return None
        buf = prev + chunk
        idx = buf.find(b"PK\x07\x08")
        if idx >= 0:
            desc_pos = data_start + scanned - len(prev) + idx
            f.seek(desc_pos)
            desc = f.read(16)
            if len(desc) < 16 or not desc.startswith(b"PK\x07\x08"):
                return None
            _crc, csize, usize = struct.unpack("<III", desc[4:16])
            if csize == usize and csize > 0 and desc_pos - data_start == csize:
                return desc_pos, csize, usize
            # false positive inside EDF payload — continue after this match
            f.seek(desc_pos + 4)
            scanned = desc_pos + 4 - data_start
            prev = b""
            continue
        scanned += len(chunk)
        prev = buf[-8:]
    return None


def extract_mak_streaming_zip(have: dict[str, int]) -> int:
    """Recover EDFs from truncated MAK streaming zip."""
    if not MAK_ZIP.exists():
        print(f"WARN: missing {MAK_ZIP}", flush=True)
        return 0
    EDF_DIR.mkdir(parents=True, exist_ok=True)
    added = skipped = failed = 0
    with open(MAK_ZIP, "rb") as f:
        entry_i = 0
        while True:
            pos = f.tell()
            header = _read_local_header(f)
            if header is None:
                # try resync to next local header
                f.seek(pos)
                window = f.read(1 << 20)
                if not window:
                    break
                idx = window.find(b"PK\x03\x04")
                if idx < 0:
                    # advance and keep looking a bit further from EOF gap
                    if f.tell() >= MAK_ZIP.stat().st_size:
                        break
                    continue
                f.seek(pos + idx)
                continue

            meta, data_start = header
            name = Path(meta["name"]).name
            entry_i += 1
            pid = patient_id(name)

            if meta["method"] != 0:
                print(f"SKIP unsupported method={meta['method']} {name}", flush=True)
                # cannot skip unknown compressed payload reliably
                break

            desc = _find_data_descriptor(f, data_start)
            if desc is None:
                print(
                    f"STOP: no intact descriptor after {name} at {data_start} "
                    f"(zip likely truncated here). entries_seen={entry_i}",
                    flush=True,
                )
                break
            desc_pos, csize, usize = desc

            if not name.lower().endswith(".edf") or name.startswith("._") or not pid:
                f.seek(desc_pos + 16)
                continue

            target = EDF_DIR / name
            if pid in have and have[pid] == usize:
                skipped += 1
                f.seek(desc_pos + 16)
            else:
                f.seek(data_start)
                with open(target, "wb") as out:
                    remaining = csize
                    while remaining:
                        chunk = f.read(min(1 << 20, remaining))
                        if not chunk:
                            break
                        out.write(chunk)
                        remaining -= len(chunk)
                if target.stat().st_size != usize:
                    print(f"ERROR size mismatch {name}", flush=True)
                    target.unlink(missing_ok=True)
                    failed += 1
                else:
                    have[pid] = usize
                    added += 1
                f.seek(desc_pos + 16)

            if entry_i % 25 == 0:
                print(
                    f"  MAK zip: entry={entry_i} +{added} skipped={skipped} have={len(have)}",
                    flush=True,
                )

    print(
        f"MAK streaming zip done: +{added} new, skipped={skipped}, failed={failed}, have={len(have)}",
        flush=True,
    )
    return added


def inventory() -> None:
    have = existing_edf_sizes(EDF_DIR)
    ann_ids = set()
    for p in ANNOT_DIR.glob("*.xml"):
        if p.name.startswith("._"):
            continue
        pid = patient_id(p.name)
        if pid:
            ann_ids.add(pid)
    both = ann_ids & set(have)
    print("==== INVENTORY ====", flush=True)
    print(f"EDFs: {len(have)}", flush=True)
    print(f"Annotations: {len(ann_ids)}", flush=True)
    print(f"Paired (edf+xml): {len(both)}", flush=True)
    print(f"Annotation-only (missing EDF): {len(ann_ids - set(have))}", flush=True)
    print(f"EDF-only (missing xml): {len(set(have) - ann_ids)}", flush=True)


def main() -> None:
    EDF_DIR.mkdir(parents=True, exist_ok=True)
    ANNOT_DIR.mkdir(parents=True, exist_ok=True)

    print("== 1) Annotations from MAK annotations.zip ==", flush=True)
    extract_annotations()

    have = existing_edf_sizes(EDF_DIR)
    print(f"Starting with {len(have)} EDFs already on disk", flush=True)

    print("== 2) Missing EDFs from USB batch zips ==", flush=True)
    extract_usb_batches(have)

    print("== 3) Remaining EDFs from MAK shhs2.zip (streaming) ==", flush=True)
    extract_mak_streaming_zip(have)

    inventory()


if __name__ == "__main__":
    main()
