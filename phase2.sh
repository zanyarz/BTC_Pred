#!/usr/bin/env bash

python - <<'PY'
from pathlib import Path
import re
import shutil

KEEP = {
    34, 37, 40, 41, 43, 45, 46, 47, 48, 49,
    50, 52, 54, 55, 56, 70, 73, 75, 76, 77,
    78, 79, 80, 81, 82, 83, 84, 85, 86, 87
}

root = Path("experiments/offline")

if not root.is_dir():
    raise SystemExit("ERROR: experiments/offline not found.")

keep = []
remove = []
found = set()

for path in sorted(root.iterdir()):
    if not path.is_dir() or path.is_symlink():
        continue

    match = re.fullmatch(
        r"attention_residual_unified_v(\d+)_\d+",
        path.name
    )

    if not match:
        continue

    version = int(match.group(1))

    if version in KEEP:
        keep.append(path)
        found.add(version)
    else:
        remove.append(path)

print("\nKEEP:")
for path in keep:
    print(f"  {path.name}")

print("\nREMOVE:")
for path in remove:
    print(f"  {path.name}")

print("\nSUMMARY")
print(f"Architectures retained: {len(found)}/30")
print(f"Directories retained:   {len(keep)}")
print(f"Directories to remove:  {len(remove)}")

missing = KEEP - found

if missing:
    print("\nMissing architectures:", sorted(missing))
    raise SystemExit("Aborted: incomplete selection.")

if not remove:
    raise SystemExit("Nothing to remove.")
############
#if input("\nType DELETE to confirm: ") != "DELETE":
#    raise SystemExit("Cancelled. Nothing deleted.")

with open("/dev/tty", "r") as tty:
    print("\nType DELETE to confirm: ", end="", flush=True)
    confirmation = tty.readline().strip()

if confirmation != "DELETE":
    raise SystemExit("Cancelled. Nothing deleted.")
############
for path in remove:
    shutil.rmtree(path)
    print(f"Deleted: {path.name}")

print("\nCleanup complete.")
print(f"Retained {len(keep)} experiment directories.")
PY
