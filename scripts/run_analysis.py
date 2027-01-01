#!/usr/bin/env python3
"""Run the full GLM pricing analysis and write figures plus numeric results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import run_analysis  # noqa: E402


def main() -> None:
    results = run_analysis(ROOT)
    print(json.dumps(results["metrics"], indent=2))
    print("Wrote figures/ and outputs/results.json")


if __name__ == "__main__":
    main()
