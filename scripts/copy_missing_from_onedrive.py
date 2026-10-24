"""Copy the 677 missing EDFs from OneDrive onto MAK Drive (skip duplicates)."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

OD = Path(
    "/Users/saraparvaresh/Library/CloudStorage/OneDrive-UHN/"
    "Khan, Muhammad Ahmed's files - SHHS Dataset 2"
)
DST = Path("/Volumes/MAK Drive/kite/data/edf")
MISSING_LIST = Path("/Volumes/MAK Drive/kite/pipeline_outputs/missing_edf_patients.txt")
PID_RE = re.compile(r"(shhs2-\d+)", re.I)


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    missing = [line.strip() for line in MISSING_LIST.read_text().splitlines() if line.strip()]
    print(f"Missing list: {len(missing)} patients", flush=True)
    print(f"Source: {OD}", flush=True)
    print(f"Dest:   {DST}", flush=True)

    copied = skipped = errors = 0
    for i, pid in enumerate(missing, 1):
        src = OD / f"{pid}.edf"
        dst = DST / f"{pid}.edf"
        try:
            if not src.exists():
                # case / naming fallback
                matches = list(OD.glob(f"{pid}*.edf"))
                matches = [m for m in matches if not m.name.startswith("._")]
                if not matches:
                    print(f"ERROR missing in OneDrive: {pid}", flush=True)
                    errors += 1
                    continue
                src = matches[0]
                dst = DST / src.name

            if dst.exists() and dst.stat().st_size == src.stat().st_size and dst.stat().st_size > 0:
                skipped += 1
            else:
                # copyfile: exFAT on MAK Drive rejects copy2 metadata/xattrs (Errno 22)
                shutil.copyfile(src, dst)
                if dst.stat().st_size != src.stat().st_size:
                    print(f"ERROR size mismatch {pid}", flush=True)
                    dst.unlink(missing_ok=True)
                    errors += 1
                else:
                    copied += 1
        except Exception as e:  # noqa: BLE001
            print(f"ERROR {pid}: {e}", flush=True)
            errors += 1

        if i % 25 == 0 or i == len(missing):
            print(
                f"[{i}/{len(missing)}] copied={copied} skipped={skipped} errors={errors}",
                flush=True,
            )

    # Final inventory
    have = set()
    for p in DST.glob("shhs2-*.edf"):
        if p.name.startswith("._"):
            continue
        m = PID_RE.search(p.name)
        if m:
            have.add(m.group(1).lower())
    still = [pid for pid in missing if pid not in have]
    print(f"DONE copied={copied} skipped={skipped} errors={errors}", flush=True)
    print(f"MAK EDFs now: {len(have)}", flush=True)
    print(f"Still missing from list: {len(still)}", flush=True)
    if still:
        Path("/Volumes/MAK Drive/kite/pipeline_outputs/missing_edf_patients.txt").write_text(
            "\n".join(still) + "\n"
        )
        print("Updated missing list with remaining IDs.", flush=True)
    else:
        Path("/Volumes/MAK Drive/kite/pipeline_outputs/missing_edf_patients.txt").write_text("")
        print("All previously missing patients now present.", flush=True)


if __name__ == "__main__":
    main()
