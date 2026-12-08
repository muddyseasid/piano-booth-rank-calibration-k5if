#!/usr/bin/env python3
"""Generate the deterministic annotated calibration corpus.

Usage (from repository root):

    PYTHONPATH=src python3 scripts/build_calibration_dataset.py

The generated ``sample_data/calibration_annotated_requests.json`` is the
annotated-request entry consumed by ``cli calibrate-release``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from piano_booth_rank.calibration_release.dataset_builder import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
