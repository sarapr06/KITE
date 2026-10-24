#!/usr/bin/env python3
"""Recover complete EDFs from the truncated SharePoint SHHS1 zip.

The archive has no central directory (download stopped mid-file). Member
offsets are found by scanning local headers. The last EDF in the zip
(shhs1-200539) is truncated and is skipped — copy the separately downloaded
file instead.
"""
from __future__ import annotations

import argparse
import re
import struct
import sys
from pathlib import Path

SIG_LOCAL = b"PK\x03\x04"
NEEDLE = b"Aayush/SHHS Dataset 1/shhs1-"
NAME_RE = re.compile(r"shhs1-(\d+)\.edf$", re.I)
SKIP_TRUNCATED = {"shhs1-200539.edf"}


def scan_headers(zip_path: Path) -> list[tuple[int, str, int]]:
    """Return (header_pos, filename, data_start) for every EDF local header."""
    size = zip_path.stat().st_size
    hits: list[int] = []
    chunk = 8 << 20
    overlap = 64
    prev = b""
    offset = 0
    with zip_path.open("rb") as f:
        while True:
            data = f.read(chunk)
            if not data:
                break
            buf = prev + data
            abs_base = offset - len(prev)
            start = 0
            while True:
                i = buf.find(NEEDLE, start)
                if i < 0:
                    break
                hits.append(abs_base + i)
                start = i + 1
            prev = buf[-overlap:]
            offset += len(data)

    members: list[tuple[int, str, int]] = []
    with zip_path.open("rb") as f:
        for name_pos in hits:
            hdr_pos = name_pos - 30
            if hdr_pos < 0:
                continue
            f.seek(hdr_pos)
            hdr = f.read(30)
            if len(hdr) < 30 or hdr[:4] != SIG_LOCAL:
                continue
            _ver, _flags, _method, _mt, _md, _crc, _cs, _us, nlen, elen = struct.unpack(
                "<HHHHHIIIHH", hdr[4:]
            )
            name = f.read(nlen).decode("utf-8", "replace")
            if not NAME_RE.search(name):
                continue
            data_start = hdr_pos + 30 + nlen + elen
            members.append((hdr_pos, Path(name).name, data_start))
    return members


def extract(zip_path: Path, dest_dir: Path, skip_truncated: bool = True) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    members = scan_headers(zip_path)
    size = zip_path.stat().st_size
    print(f"zip={zip_path}  members={len(members)}  dest={dest_dir}", flush=True)
    written = skipped = missing = 0
    with zip_path.open("rb") as src:
        for i, (_hdr, fname, data_start) in enumerate(members):
            if skip_truncated and fname.lower() in SKIP_TRUNCATED:
                print(f"skip truncated {fname}", flush=True)
                skipped += 1
                continue
            next_hdr = members[i + 1][0] if i + 1 < len(members) else size
            payload = next_hdr - data_start - 16  # 16-byte data descriptor
            if payload <= 0:
                print(f"skip empty {fname}", flush=True)
                skipped += 1
                continue
            out = dest_dir / fname
            if out.exists() and out.stat().st_size == payload:
                skipped += 1
                if (written + skipped) % 50 == 0:
                    print(f"[{i+1}/{len(members)}] already {fname}", flush=True)
                continue
            if i + 1 == len(members):
                # Last member has no following header; only keep it if it looks
                # like a full night (~20 MB+). Otherwise it is the truncated tail.
                remaining = size - data_start
                if remaining < 20_000_000:
                    print(
                        f"skip truncated tail {fname} ({remaining/1e6:.1f} MB left in zip)",
                        flush=True,
                    )
                    skipped += 1
                    continue
                payload = remaining
            src.seek(data_start)
            tmp = out.with_suffix(out.suffix + ".partial")
            copied = 0
            with tmp.open("wb") as dst:
                left = payload
                while left:
                    buf = src.read(min(8 << 20, left))
                    if not buf:
                        break
                    dst.write(buf)
                    copied += len(buf)
                    left -= len(buf)
            if copied != payload:
                tmp.unlink(missing_ok=True)
                print(f"INCOMPLETE {fname}: got {copied} expected {payload}", flush=True)
                missing += 1
                continue
            tmp.replace(out)
            written += 1
            print(f"[{i+1}/{len(members)}] wrote {fname} ({payload/1e6:.1f} MB)", flush=True)
    print(f"done written={written} skipped={skipped} incomplete={missing}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--zip",
        type=Path,
        default=Path("/Volumes/MAK Drive/kite shhs1 dataset.zip"),
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path(
            "/Volumes/MAK Drive/kite/data/nsrr/shhs/polysomnography/edfs/shhs1"
        ),
    )
    args = parser.parse_args()
    if not args.zip.exists():
        sys.exit(f"zip not found: {args.zip}")
    extract(args.zip, args.dest)


if __name__ == "__main__":
    main()
