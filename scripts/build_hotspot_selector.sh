#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${1:-${SCRIPT_DIR}/../build/tools/hotspot_selector}"
OUTPUT_BIN="${BUILD_DIR}/hotspot_selector_old_cuda"

mkdir -p "${BUILD_DIR}"

/usr/local/cuda-12.3/bin/nvcc \
  -O3 \
  -std=c++17 \
  -o "${OUTPUT_BIN}" \
  "${SCRIPT_DIR}/old_cuda/hotspot_selector_old_cuda.cu"

printf '%s\n' "${OUTPUT_BIN}"
