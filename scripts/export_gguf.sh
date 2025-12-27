#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/export_gguf.sh /path/to/merged_model /path/to/output_dir q4_0
#
# This script expects llama.cpp in ~/src/llama.cpp with its Python venv available.
# You can adjust LLAMA_CPP_DIR if you keep it elsewhere.

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/src/llama.cpp}"
MODEL_DIR="${1:-}"
OUT_DIR="${2:-}"
QUANT="${3:-q4_0}"

if [[ -z "$MODEL_DIR" || -z "$OUT_DIR" ]]; then
  echo "Usage: $0 /path/to/merged_model /path/to/output_dir q4_0"
  exit 1
fi

mkdir -p "$OUT_DIR"

python3 "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" \
  "$MODEL_DIR" \
  --outfile "$OUT_DIR/model.f16.gguf"

"$LLAMA_CPP_DIR/quantize" \
  "$OUT_DIR/model.f16.gguf" \
  "$OUT_DIR/model.${QUANT}.gguf" \
  "$QUANT"

echo "Wrote $OUT_DIR/model.${QUANT}.gguf"
