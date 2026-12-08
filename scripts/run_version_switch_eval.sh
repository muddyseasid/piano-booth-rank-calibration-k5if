#!/usr/bin/env bash
# One-command version-switch calibration release:
#   build annotated corpus (if absent) -> fit era sharing -> acceptance ->
#   FRR gate -> optimistic-lock publish -> HTTP consistency -> 评估单.
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

DATASET="${DATASET:-sample_data/calibration_annotated_requests.json}"
OUT_DIR="${OUT_DIR:-reports}"
DB="${DB:-data/calibration_release.sqlite3}"

if [ ! -f "$DATASET" ]; then
  python3 scripts/build_calibration_dataset.py --output "$DATASET"
fi

python3 -m piano_booth_rank.cli \
  --db "$DB" \
  calibrate-release \
  --dataset "$DATASET" \
  --out-dir "$OUT_DIR" \
  "$@"

echo
echo "评估单: $OUT_DIR/换版评估单.md"
echo "明细:   $OUT_DIR/version_switch_eval.json"
