#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib/datasets.sh"

DATASET="${1:?usage: run_hotspot.sh <dataset> <hotspot|hotspot_shift> <candidate-list> [results-dir] [backend] }"
QUERY_KIND="${2:?usage: run_hotspot.sh <dataset> <hotspot|hotspot_shift> <candidate-list> [results-dir] [backend] }"
CANDIDATES="${3:?usage: run_hotspot.sh <dataset> <hotspot|hotspot_shift> <candidate-list> [results-dir] [backend] }"
RESULTS_DIR="${4:-${ANNS_OUTPUT_DIR}/${DATASET}_${QUERY_KIND}}"
BACKEND="${5:-GMT}"
read -r -a QUERY_LAUNCHER <<< "${ANNS_QUERY_LAUNCHER:-}"

anns_dataset_export "${DATASET}"
BUILD_DIR="$("${SCRIPT_DIR}/build_query.sh" "${DATASET}" "${QUERY_KIND}" "${BACKEND}")"

case "${QUERY_KIND}" in
  hotspot)
    QUERY_PATH="${ANNS_HOTSPOT_QUERY_PATH}"
    GT_PATH="${ANNS_HOTSPOT_GT_PATH}"
    ;;
  hotspot_shift)
    QUERY_PATH="${ANNS_HOTSPOT_SHIFT_QUERY_PATH}"
    GT_PATH="${ANNS_HOTSPOT_SHIFT_GT_PATH}"
    ;;
  *)
    echo "Unsupported query kind: ${QUERY_KIND}" >&2
    exit 1
    ;;
esac

mkdir -p "${RESULTS_DIR}"
SUMMARY_TSV="${RESULTS_DIR}/summary_all_candidates.tsv"
printf 'candidate\toverall_total_time_with_idle_ms\toverall_total_qps_with_idle\toverall_total_recall\ttotal_ssd_reads_misses\ttotal_host_cache_hits\ttotal_tier_page_reads\ttotal_search_time_ms\toverall_avg_batch_qps\toverall_search_only_qps\toverall_bandwidth_gib_s\n' > "${SUMMARY_TSV}"

for cand in ${CANDIDATES}; do
  CAND_DIR="${RESULTS_DIR}/c${cand}"
  mkdir -p "${CAND_DIR}"
  LOG_FILE="${CAND_DIR}/search.log"
  anns_log "${LOG_FILE}" "Running ${DATASET} ${QUERY_KIND} candidate=${cand}"
  ANNS_STARLING_ROOT="${ANNS_STARLING_ROOT}" \
  ANNS_OUTPUT_DIR="${ANNS_OUTPUT_DIR}" \
  ANNS_BLOCK_ACCESS_DIR="${ANNS_BLOCK_ACCESS_DIR}" \
  ANNS_SUBDATA_DIR="${ANNS_SUBDATA_DIR}" \
  ANNS_RVQ_OUTPUT_DIR="${ANNS_RVQ_OUTPUT_DIR}" \
  ANNS_HOTSPOT_GT_PATH="${GT_PATH}" \
  "${QUERY_LAUNCHER[@]}" "${BUILD_DIR}/query" \
    "${ANNS_SEARCH_INDEX_PATH}" \
    "${ANNS_STANDARD_QUERY_PATH}" \
    "${ANNS_GRAPH_PATH}" \
    "${ANNS_STANDARD_GT_PATH}" \
    "${ANNS_RVQ_PATH}" \
    "${cand}" \
    2 \
    10 \
    "${ANNS_NUM_POINTS}" \
    "${ANNS_DIM}" \
    "${ANNS_DEGREE}" \
    16777216 \
    8 \
    128 \
    "${ANNS_STANDARD_QUERY_COUNT}" \
    4096 \
    2000 \
    200 \
    "${ANNS_QUERY_DTYPE}" \
    "${QUERY_PATH}" \
    >> "${LOG_FILE}" 2>&1

  python3 "${SCRIPT_DIR}/final_suite_tools.py" parse-hotspot \
    --log "${LOG_FILE}" \
    --out-batches "${CAND_DIR}/batches.tsv" \
    --out-overall "${CAND_DIR}/overall.tsv" \
    > "${CAND_DIR}/overall.json"

  python3 - "${CAND_DIR}/overall.tsv" "${SUMMARY_TSV}" "${cand}" <<'PY'
import csv
import sys
from pathlib import Path

overall = next(csv.DictReader(Path(sys.argv[1]).open(), delimiter="\t"))
summary = Path(sys.argv[2])
candidate = sys.argv[3]
with summary.open("a", newline="") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow([
        candidate,
        overall.get("overall_total_time_with_idle_ms"),
        overall.get("overall_total_qps_with_idle"),
        overall.get("overall_total_recall"),
        overall.get("total_ssd_reads_misses"),
        overall.get("total_host_cache_hits"),
        overall.get("total_tier_page_reads"),
        overall.get("total_search_time_ms"),
        overall.get("overall_avg_batch_qps"),
        overall.get("overall_search_only_qps"),
        overall.get("overall_bandwidth_gib_s"),
    ])
PY
done
