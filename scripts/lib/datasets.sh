#!/usr/bin/env bash

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

anns_dataset_key() {
  case "$1" in
    sift1b) printf 'SIFT1B\n' ;;
    deep1b) printf 'DEEP1B\n' ;;
    spacev1b) printf 'SPACEV1B\n' ;;
    *) echo "Unsupported dataset: $1" >&2; exit 1 ;;
  esac
}

anns_dtype_bytes() {
  case "$1" in
    int8|uint8) printf '1\n' ;;
    float) printf '4\n' ;;
    *) echo "Unsupported dtype: $1" >&2; exit 1 ;;
  esac
}

anns_dataset_export() {
  local dataset="${1:?dataset is required}"
  local key
  key="$(anns_dataset_key "${dataset}")"
  local prefix=""

  anns_value() {
    local suffix="$1"
    local var_name="ANNS_${key}_${suffix}"
    printf '%s' "${!var_name}"
  }

  local prefixes=(
    BASE_DATA_PATH
    BASE_DATA_FORMAT
    SEARCH_INDEX_PATH
    WRITE_INDEX_PATH
    STARLING_ROOT
    RVQ_PATH
    STANDARD_QUERY_PATH
    STANDARD_GT_PATH
    STANDARD_QUERY_COUNT
    HOTSPOT_QUERY_PATH
    HOTSPOT_GT_PATH
    HOTSPOT_SHIFT_QUERY_PATH
    HOTSPOT_SHIFT_GT_PATH
    NUM_POINTS
    DIM
    DEGREE
    BASE_DTYPE
    QUERY_DTYPE
  )
  local suffix var
  for suffix in "${prefixes[@]}"; do
    var="ANNS_${key}_${suffix}"
    anns_require_var "${var}"
  done

  export ANNS_DATASET_ID="${dataset}"
  export ANNS_BASE_DATA_PATH="$(anns_value BASE_DATA_PATH)"
  export ANNS_BASE_DATA_FORMAT="$(anns_value BASE_DATA_FORMAT)"
  export ANNS_SEARCH_INDEX_PATH="$(anns_value SEARCH_INDEX_PATH)"
  export ANNS_WRITE_INDEX_PATH="$(anns_value WRITE_INDEX_PATH)"
  export ANNS_STARLING_ROOT="$(anns_value STARLING_ROOT)"
  local entry_graph_var="ANNS_${key}_ENTRY_GRAPH_PATH"
  export ANNS_ENTRY_GRAPH_PATH="${!entry_graph_var:-${ANNS_STARLING_ROOT}/entry_graph/vamana}"
  export ANNS_RVQ_PATH="$(anns_value RVQ_PATH)"
  export ANNS_STANDARD_QUERY_PATH="$(anns_value STANDARD_QUERY_PATH)"
  export ANNS_STANDARD_GT_PATH="$(anns_value STANDARD_GT_PATH)"
  export ANNS_STANDARD_QUERY_COUNT="$(anns_value STANDARD_QUERY_COUNT)"
  export ANNS_HOTSPOT_QUERY_PATH="$(anns_value HOTSPOT_QUERY_PATH)"
  export ANNS_HOTSPOT_GT_PATH="$(anns_value HOTSPOT_GT_PATH)"
  export ANNS_HOTSPOT_SHIFT_QUERY_PATH="$(anns_value HOTSPOT_SHIFT_QUERY_PATH)"
  export ANNS_HOTSPOT_SHIFT_GT_PATH="$(anns_value HOTSPOT_SHIFT_GT_PATH)"
  export ANNS_NUM_POINTS="$(anns_value NUM_POINTS)"
  export ANNS_DIM="$(anns_value DIM)"
  export ANNS_DEGREE="$(anns_value DEGREE)"
  export ANNS_BASE_DTYPE="$(anns_value BASE_DTYPE)"
  export ANNS_QUERY_DTYPE="$(anns_value QUERY_DTYPE)"
  export ANNS_GRAPH_PATH="${ANNS_ENTRY_GRAPH_PATH}"
  case "${ANNS_QUERY_DTYPE}" in
    float) export ANNS_WORKLOAD_OUTPUT_DTYPE="float32" ;;
    int8) export ANNS_WORKLOAD_OUTPUT_DTYPE="int8" ;;
    uint8) export ANNS_WORKLOAD_OUTPUT_DTYPE="uint8" ;;
    *) echo "Unsupported query dtype: ${ANNS_QUERY_DTYPE}" >&2; exit 1 ;;
  esac

  case "${dataset}" in
    sift1b|deep1b)
      export ANNS_PREIO_DELTA_DEFAULT="1.0f"
      export ANNS_PAGE_FILTER_DELTA_DEFAULT="1.5f"
      export ANNS_PREIO_RANK_GATE_DEFAULT="90"
      export ANNS_PREIO_USE_VERTEX_FP16_ERROR_DEFAULT="ON"
      ;;
    spacev1b)
      export ANNS_PREIO_DELTA_DEFAULT="0.64f"
      export ANNS_PAGE_FILTER_DELTA_DEFAULT="1.5f"
      export ANNS_PREIO_RANK_GATE_DEFAULT="90"
      export ANNS_PREIO_USE_VERTEX_FP16_ERROR_DEFAULT="ON"
      ;;
  esac
}

anns_num_elements_per_block() {
  local dim="${ANNS_DIM:?}"
  local degree="${ANNS_DEGREE:?}"
  local dtype_bytes
  dtype_bytes="$(anns_dtype_bytes "${ANNS_BASE_DTYPE}")"
  local element_size=$(( dim * dtype_bytes + degree * 4 + 4 ))
  printf '%s\n' $(( 4096 / element_size ))
}
