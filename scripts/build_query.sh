#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib/datasets.sh"

DATASET="${1:?usage: build_query.sh <dataset> <mode> [backend] [build-dir] }"
MODE="${2:?usage: build_query.sh <dataset> <mode> [backend] [build-dir] }"
BACKEND="${3:-GMT_GAS}"
BUILD_DIR="${4:-${ANNS_REPO_ROOT}/build/${DATASET}_${BACKEND}_${MODE}}"

anns_dataset_export "${DATASET}"

ENABLE_SEARCH=ON
SEARCH_HOT_SPOT=OFF
WRITE_SSD=OFF
case "${MODE}" in
  standard)
    ;;
  hotspot|hotspot_shift)
    SEARCH_HOT_SPOT=ON
    ;;
  write)
    ENABLE_SEARCH=OFF
    WRITE_SSD=ON
    ;;
  *)
    echo "Unsupported mode: ${MODE}" >&2
    exit 1
    ;;
esac

FILTER_VARIANT="${ANNS_FILTER_VARIANT:-preio}"
PAGE_FILTER_MODE="DELTA"
PREIO_SKIP_MODE="PAGE_ALL_VERTEX_LB"
PAGE_FILTER_RATIO="0.3f"
PREIO_DELTA="${ANNS_PREIO_DELTA_OVERRIDE:-${ANNS_PREIO_DELTA_DEFAULT}}"
PAGE_FILTER_DELTA="${ANNS_PAGE_FILTER_DELTA_OVERRIDE:-${ANNS_PAGE_FILTER_DELTA_DEFAULT}}"

case "${FILTER_VARIANT}" in
  preio)
    ;;
  ratio)
    PAGE_FILTER_MODE="RATIO"
    PREIO_SKIP_MODE="OFF"
    ;;
  no_filter)
    PAGE_FILTER_MODE="OFF"
    PREIO_SKIP_MODE="OFF"
    ;;
  *)
    echo "Unsupported filter variant: ${FILTER_VARIANT}" >&2
    exit 1
    ;;
esac

cmake -S "${ANNS_REPO_ROOT}" -B "${BUILD_DIR}" \
  -Dno_module=true \
  -Dno_fio=true \
  -DANNS_BUILD_BACKEND_BENCHMARKS=OFF \
  -DANNS_STORAGE_BACKEND="${BACKEND}" \
  -DANNS_ENABLE_SEARCH="${ENABLE_SEARCH}" \
  -DANNS_SEARCH_HOT_SPOT="${SEARCH_HOT_SPOT}" \
  -DANNS_WRITE_SSD="${WRITE_SSD}" \
  -DANNS_SEARCH_DIM="${ANNS_DIM}" \
  -DANNS_PAGE_FILTER_MODE="${PAGE_FILTER_MODE}" \
  -DANNS_PAGE_FILTER_RATIO="${PAGE_FILTER_RATIO}" \
  -DANNS_PAGE_FILTER_DELTA="${PAGE_FILTER_DELTA}" \
  -DANNS_PREIO_SKIP_MODE="${PREIO_SKIP_MODE}" \
  -DANNS_PREIO_DELTA="${PREIO_DELTA}" \
  -DANNS_GMT_FASTPATH_NON_HOST_TAG=ON \
  -DANNS_PREIO_SKIP_EXACT_VERTEX=ON

cmake --build "${BUILD_DIR}" --target query -j "${ANNS_BUILD_JOBS}"

printf '%s\n' "${BUILD_DIR}"
