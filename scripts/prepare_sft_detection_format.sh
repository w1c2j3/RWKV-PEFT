#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi

SFT_JSONL="${SFT_JSONL:?set SFT_JSONL to the source jsonl}"

DETECT_OUTPUT_DIR="${DETECT_OUTPUT_DIR:-$ROOT_DIR/data/sft_detection}"
DETECT_STRUCT_JSONL="${DETECT_STRUCT_JSONL:-$DETECT_OUTPUT_DIR/sft.doubao-compare.detect.train.jsonl}"
DETECT_TEXT_JSONL="${DETECT_TEXT_JSONL:-$DETECT_OUTPUT_DIR/sft.doubao-compare.detect.train.text_only.jsonl}"
DETECT_SUMMARY_JSON="${DETECT_SUMMARY_JSON:-$DETECT_OUTPUT_DIR/sft.doubao-compare.detect.summary.json}"

mkdir -p "$DETECT_OUTPUT_DIR"

CMD=(
  "$PYTHON_BIN"
  "$ROOT_DIR/scripts/normalize_sft_detection_format.py"
  --input-path "$SFT_JSONL"
  --output-path "$DETECT_STRUCT_JSONL"
  --text-only-output-path "$DETECT_TEXT_JSONL"
  --summary-path "$DETECT_SUMMARY_JSON"
)

printf 'normalizing sft detection format:'
printf ' %q' "${CMD[@]}"
printf '\n'
"${CMD[@]}"

echo "detection structured train: $DETECT_STRUCT_JSONL"
echo "detection text train:       $DETECT_TEXT_JSONL"
echo "detection summary:          $DETECT_SUMMARY_JSON"
echo
echo "train example:"
echo "  MODEL_PATH=/path/to/rwkv.pth SFT_JSONL=$DETECT_STRUCT_JSONL bash scripts/run_sft.sh"
