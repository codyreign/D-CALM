#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/setup_llama_cpp.sh /path/to/llama.cpp
#
# Defaults to ~/src/llama.cpp if no path is provided.

LLAMA_CPP_DIR="${1:-$HOME/src/llama.cpp}"

if [[ -d "$LLAMA_CPP_DIR/.git" ]]; then
  echo "llama.cpp already exists at $LLAMA_CPP_DIR"
else
  mkdir -p "$(dirname "$LLAMA_CPP_DIR")"
  git clone https://github.com/ggerganov/llama.cpp "$LLAMA_CPP_DIR"
fi

cd "$LLAMA_CPP_DIR"

# Build with GPU support if CUDA is available. WSL can fail on "native",
# so allow override via CUDA_ARCH (default: 89 for RTX 4090).
if command -v nvidia-smi >/dev/null 2>&1; then
  CUDA_ARCH="${CUDA_ARCH:-89}"
  cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
else
  cmake -S . -B build
fi

cmake --build build -j

echo "llama.cpp ready at $LLAMA_CPP_DIR"
