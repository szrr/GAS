#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib/datasets.sh"

DATASET="${1:?usage: generate_hotspot_old_cuda.sh <dataset> <output-root> [iterations] [base-prob] [power] [fixed-hotspot-id] }"
OUTPUT_ROOT="${2:?usage: generate_hotspot_old_cuda.sh <dataset> <output-root> [iterations] [base-prob] [power] [fixed-hotspot-id] }"
ITERATIONS="${3:-1}"
BASE_PROB="${4:-0.000000001}"
POWER_EXPONENT="${5:-10}"
FIXED_HOTSPOT_ID="${6:-}"

anns_dataset_export "${DATASET}"
SELECTOR_BIN="$("${SCRIPT_DIR}/build_hotspot_selector.sh")"

BASE_OUTPUT_DIR="${OUTPUT_ROOT}/candidates"
REJECTED_DIR="${OUTPUT_ROOT}/rejected"
LOG_FILE="${OUTPUT_ROOT}/hotspots.log"
mkdir -p "${BASE_OUTPUT_DIR}" "${REJECTED_DIR}"
touch "${LOG_FILE}"

for ((i = 1; i <= ITERATIONS; ++i)); do
  anns_log "${LOG_FILE}" "Generating hotspot candidate ${i}/${ITERATIONS} for ${DATASET}"
  selector_args=(
    "${SELECTOR_BIN}"
    "${ANNS_BASE_DATA_PATH}"
    "${BASE_OUTPUT_DIR}"
    1
    "${BASE_PROB}"
    "${POWER_EXPONENT}"
    "${ANNS_DIM}"
    "${ANNS_NUM_POINTS}"
    "${ANNS_BASE_DTYPE}"
    "${ANNS_BASE_DATA_FORMAT}"
    1048576
  )
  if [[ -n "${FIXED_HOTSPOT_ID}" ]]; then
    selector_args+=("${FIXED_HOTSPOT_ID}")
  fi
  "${selector_args[@]}"

  candidate_id="$(tail -n 1 "${LOG_FILE}" | tr -dc '0-9')"
  if [[ -z "${candidate_id}" ]]; then
    echo "Failed to determine candidate id from ${LOG_FILE}" >&2
    exit 1
  fi

  if python3 "${SCRIPT_DIR}/old_cuda/hotspot_query_init.py" \
    --base-path "${BASE_OUTPUT_DIR}" \
    --log-file "${LOG_FILE}" \
    --dataset-path "${ANNS_BASE_DATA_PATH}" \
    --dataset-format "${ANNS_BASE_DATA_FORMAT}" \
    --dataset-dim "${ANNS_DIM}" \
    --dataset-size "${ANNS_NUM_POINTS}" \
    --output-dtype "${ANNS_WORKLOAD_OUTPUT_DTYPE}" \
    --num-queries 100000 \
    --candidate-id "${candidate_id}"; then
    anns_log "${LOG_FILE}" "Hotspot candidate ${candidate_id} ready at ${BASE_OUTPUT_DIR}/${candidate_id}"
  else
    anns_log "${LOG_FILE}" "Hotspot candidate ${candidate_id} rejected during query extraction"
    mv "${BASE_OUTPUT_DIR}/${candidate_id}" "${REJECTED_DIR}/${candidate_id}"
  fi
done
