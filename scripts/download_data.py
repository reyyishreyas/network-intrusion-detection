#!/usr/bin/env python3
"""Download the NSL-KDD dataset into ``data/``.

The official UNB download link is behind an interactive page, so this pulls
the mirrored copies of the original files from GitHub instead.  Only the raw
``.txt`` files are fetched -- they are byte-identical to the official archive.

Usage
-----
    python scripts/download_data.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master"
FILES = ["KDDTrain+.txt", "KDDTest+.txt", "KDDTrain+_20Percent.txt"]

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def download(name: str) -> Path:
    dest = DATA_DIR / name
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {name} already present ({dest.stat().st_size:,} bytes)")
        return dest

    print(f"  [get ] {name} ...", end=" ", flush=True)
    urllib.request.urlretrieve(f"{BASE}/{name}", dest)
    print(f"{dest.stat().st_size:,} bytes")
    return dest


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading NSL-KDD into {DATA_DIR}")
    for name in FILES:
        try:
            download(name)
        except Exception as exc:  # pragma: no cover - network failures
            print(f"\n  [fail] {name}: {exc}")
            return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
