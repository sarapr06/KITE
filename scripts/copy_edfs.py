"""Copy SHHS2 EDFs from Sara_USB onto MAK Drive (skips complete files)."""
from __future__ import annotations

import shutil
from pathlib import Path

SRC = Path("/Volumes/Sara_USB/kite/data/edf")
DST = Path("/Volumes/MAK Drive/kite/data/edf")


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in SRC.glob("shhs2-*.edf") if not p.name.startswith("._"))
    copied = skipped = errors = 0
    for i, p in enumerate(files, 1):
        target = DST / p.name
        try:
            if target.exists() and target.stat().st_size == p.stat().st_size:
                skipped += 1
            else:
                shutil.copy2(p, target)
                copied += 1
        except Exception as e:  # noqa: BLE001
            errors += 1
            print(f"ERROR {p.name}: {e}", flush=True)
        if i % 25 == 0 or i == len(files):
            print(
                f"[{i}/{len(files)}] copied={copied} skipped={skipped} errors={errors}",
                flush=True,
            )
    print(f"DONE copied={copied} skipped={skipped} errors={errors}", flush=True)


if __name__ == "__main__":
    main()
