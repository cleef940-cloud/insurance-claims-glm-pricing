#!/usr/bin/env python3
"""Download freMTPL2 frequency and severity tables from OpenML."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import FREQ_PARQUET_URL, SEV_PARQUET_URL, download_file  # noqa: E402


def main() -> None:
    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    download_file(FREQ_PARQUET_URL, data_dir / "fremtpl2freq.parquet")
    download_file(SEV_PARQUET_URL, data_dir / "fremtpl2sev.parquet")
    print(f"Saved OpenML extracts under {data_dir}")


if __name__ == "__main__":
    main()
