#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib/datasets.sh"

DATASET="${1:?usage: train_rvq.sh <dataset> <output-model-path> [num-vectors] [coarse] [fine] [batch-size] [build-dir] }"
OUTPUT_MODEL_PATH="${2:?usage: train_rvq.sh <dataset> <output-model-path> [num-vectors] [coarse] [fine] [batch-size] [build-dir] }"
NUM_VECTORS="${3:-10000}"
NUM_COARSE="${4:-200}"
NUM_FINE="${5:-200}"
BATCH_SIZE="${6:-10000}"
BUILD_DIR="${7:-${ANNS_REPO_ROOT}/build/${DATASET}_rvq_tool}"

anns_dataset_export "${DATASET}"

RAW_FLOAT_PATH="${ANNS_OUTPUT_DIR}/${DATASET}_rvq_train_${NUM_VECTORS}.rawf32"
python3 "${SCRIPT_DIR}/prepare_raw_float_vectors.py" \
  --input-path "${ANNS_BASE_DATA_PATH}" \
  --input-format "${ANNS_BASE_DATA_FORMAT}" \
  --output-path "${RAW_FLOAT_PATH}" \
  --dim "${ANNS_DIM}" \
  --size "${ANNS_NUM_POINTS}" \
  --count "${NUM_VECTORS}"

cmake -S "${ANNS_REPO_ROOT}" -B "${BUILD_DIR}" \
  -Dno_module=true \
  -Dno_fio=true \
  -DANNS_BUILD_BACKEND_BENCHMARKS=OFF \
  -DANNS_STORAGE_BACKEND=GMT_GAS \
  -DANNS_SEARCH_DIM="${ANNS_DIM}"
cmake --build "${BUILD_DIR}" --target rvq_tool -j "${ANNS_BUILD_JOBS}"

ANNS_RVQ_OUTPUT_DIR="${ANNS_RVQ_OUTPUT_DIR}" \
  "${BUILD_DIR}/rvq_tool" train_export \
  "${RAW_FLOAT_PATH}" \
  "${ANNS_DIM}" \
  "${NUM_VECTORS}" \
  "${NUM_COARSE}" \
  "${NUM_FINE}" \
  "${BATCH_SIZE}" \
  "${OUTPUT_MODEL_PATH}"

ANNS_RVQ_OUTPUT_DIR="${ANNS_RVQ_OUTPUT_DIR}" \
  "${BUILD_DIR}/rvq_tool" verify \
  "${OUTPUT_MODEL_PATH}" \
  "${RAW_FLOAT_PATH}" \
  "${ANNS_DIM}" \
  32 \
  "${NUM_COARSE}" \
  "${NUM_FINE}"
