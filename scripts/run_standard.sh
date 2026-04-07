#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib/datasets.sh"

DATASET="${1:?usage: run_standard.sh <dataset> <candidate-list> [results-dir] [backend] }"
CANDIDATES="${2:?usage: run_standard.sh <dataset> <candidate-list> [results-dir] [backend] }"
RESULTS_DIR="${3:-${ANNS_OUTPUT_DIR}/${DATASET}_standard10k}"
BACKEND="${4:-GMT}"
read -r -a QUERY_LAUNCHER <<< "${ANNS_QUERY_LAUNCHER:-}"

anns_dataset_export "${DATASET}"
BUILD_DIR="$("${SCRIPT_DIR}/build_query.sh" "${DATASET}" standard "${BACKEND}")"

mkdir -p "${RESULTS_DIR}"
SUMMARY_TSV="${RESULTS_DIR}/summary.tsv"
printf 'candidate\tqps\trecall\tsearch_time_ms\tavg_io\tavg_actual_page_reads\tavg_skipped_pages\tavg_skipped_exact_vertices\tssd_accesses\n' > "${SUMMARY_TSV}"

for cand in ${CANDIDATES}; do
  LOG_FILE="${RESULTS_DIR}/cand_${cand}.log"
  anns_log "${LOG_FILE}" "Running ${DATASET} standard candidate=${cand}"
  ANNS_STARLING_ROOT="${ANNS_STARLING_ROOT}" \
  ANNS_OUTPUT_DIR="${ANNS_OUTPUT_DIR}" \
  ANNS_BLOCK_ACCESS_DIR="${ANNS_BLOCK_ACCESS_DIR}" \
  ANNS_SUBDATA_DIR="${ANNS_SUBDATA_DIR}" \
  ANNS_RVQ_OUTPUT_DIR="${ANNS_RVQ_OUTPUT_DIR}" \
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
    "${ANNS_STANDARD_QUERY_PATH}" \
    >> "${LOG_FILE}" 2>&1

  ANNS_REPO_ROOT="${ANNS_REPO_ROOT}" python3 - "${LOG_FILE}" "${SUMMARY_TSV}" "${cand}" <<'PY'
import csv
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(os.environ["ANNS_REPO_ROOT"]) / "scripts"))
from final_suite_tools import parse_standard_log

log = Path(sys.argv[1])
summary = Path(sys.argv[2])
candidate = sys.argv[3]
row = parse_standard_log(log)
with summary.open("a", newline="") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow([
        candidate,
        row.get("qps"),
        row.get("recall"),
        row.get("search_time_ms"),
        row.get("avg_io"),
        row.get("avg_actual_page_reads"),
        row.get("avg_skipped_pages", 0.0),
        row.get("avg_skipped_exact_vertices", 0.0),
        row.get("ssd_accesses"),
    ])
PY
done
