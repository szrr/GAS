#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib/datasets.sh"

DATASET="${1:?usage: run_ablation.sh <dataset> <candidate-list> [results-dir] [backend] }"
CANDIDATES="${2:?usage: run_ablation.sh <dataset> <candidate-list> [results-dir] [backend] }"
RESULTS_DIR="${3:-${ANNS_OUTPUT_DIR}/${DATASET}_ablation_standard10k}"
BACKEND="${4:-GMT_GAS}"

anns_dataset_export "${DATASET}"
NUM_ELEMENTS_PER_BLOCK="$(anns_num_elements_per_block)"

mkdir -p "${RESULTS_DIR}"
SUMMARY_TSV="${RESULTS_DIR}/summary.tsv"
printf 'mode\tcandidate\tqps\trecall\tavg_io\tavg_actual_page_reads\tavg_skipped_pages\tavg_skipped_exact_vertices\tssd_accesses\tio_reduction_vs_nofilter\tssd_access_reduction_vs_nofilter\texact_reduction_from_page_skips\texact_reduction_total_vs_nofilter\n' > "${SUMMARY_TSV}"

declare -A MODE_ENV
MODE_ENV[NO_FILTER]="ANNS_FILTER_VARIANT=no_filter"
MODE_ENV[RATIO_0.3]="ANNS_FILTER_VARIANT=ratio"
MODE_ENV[PREIO]="ANNS_FILTER_VARIANT=preio"

declare -A BUILD_DIRS
for mode in NO_FILTER RATIO_0.3 PREIO; do
  BUILD_DIRS[${mode}]="$(env "${MODE_ENV[${mode}]}" \
    "${SCRIPT_DIR}/build_query.sh" "${DATASET}" standard "${BACKEND}" \
    "${ANNS_REPO_ROOT}/build/${DATASET}_${BACKEND}_ablation_${mode}")"
done

declare -A NOFILTER_IO
declare -A NOFILTER_SSD
declare -A NOFILTER_EXACT

for mode in NO_FILTER RATIO_0.3 PREIO; do
  for cand in ${CANDIDATES}; do
    CAND_DIR="${RESULTS_DIR}/${mode,,}/c${cand}"
    mkdir -p "${CAND_DIR}"
    LOG_FILE="${CAND_DIR}/search.log"
    anns_log "${LOG_FILE}" "Running ${DATASET} ablation ${mode} candidate=${cand}"
    ANNS_STARLING_ROOT="${ANNS_STARLING_ROOT}" \
    ANNS_OUTPUT_DIR="${ANNS_OUTPUT_DIR}" \
    ANNS_BLOCK_ACCESS_DIR="${ANNS_BLOCK_ACCESS_DIR}" \
    ANNS_SUBDATA_DIR="${ANNS_SUBDATA_DIR}" \
    ANNS_RVQ_OUTPUT_DIR="${ANNS_RVQ_OUTPUT_DIR}" \
    "${BUILD_DIRS[${mode}]}/query" \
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

    row_json="$(python3 "${SCRIPT_DIR}/final_suite_tools.py" parse-standard --log "${LOG_FILE}")"
    qps="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["qps"])' "${row_json}")"
    recall="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["recall"])' "${row_json}")"
    avg_io="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("avg_io"))' "${row_json}")"
    avg_actual_page_reads="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("avg_actual_page_reads"))' "${row_json}")"
    avg_skipped_pages="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("avg_skipped_pages",0.0))' "${row_json}")"
    avg_skipped_exact_vertices="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("avg_skipped_exact_vertices",0.0))' "${row_json}")"
    ssd_accesses="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("ssd_accesses"))' "${row_json}")"

    exact_from_page_skips="$(python3 -c 'import sys; print(float(sys.argv[1]) * int(sys.argv[2]))' "${avg_skipped_pages}" "${NUM_ELEMENTS_PER_BLOCK}")"
    exact_total="${avg_skipped_exact_vertices}"

    if [[ "${mode}" == "NO_FILTER" ]]; then
      NOFILTER_IO["${cand}"]="${avg_actual_page_reads}"
      NOFILTER_SSD["${cand}"]="${ssd_accesses}"
      NOFILTER_EXACT["${cand}"]="0"
      io_reduction="0"
      ssd_reduction="0"
      exact_reduction_total="0"
    else
      io_reduction="$(python3 -c 'import sys; print(float(sys.argv[1]) - float(sys.argv[2]))' "${NOFILTER_IO[${cand}]}" "${avg_actual_page_reads}")"
      ssd_reduction="$(python3 -c 'import sys; print(float(sys.argv[1]) - float(sys.argv[2]))' "${NOFILTER_SSD[${cand}]}" "${ssd_accesses}")"
      exact_reduction_total="$(python3 -c 'import sys; print(float(sys.argv[1]) + float(sys.argv[2]))' "${exact_from_page_skips}" "${avg_skipped_exact_vertices}")"
    fi

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "${mode}" "${cand}" "${qps}" "${recall}" "${avg_io}" \
      "${avg_actual_page_reads}" "${avg_skipped_pages}" \
      "${avg_skipped_exact_vertices}" "${ssd_accesses}" \
      "${io_reduction}" "${ssd_reduction}" \
      "${exact_from_page_skips}" "${exact_reduction_total}" >> "${SUMMARY_TSV}"
  done
done

python3 "${SCRIPT_DIR}/final_suite_tools.py" plot-ablation \
  --summary-tsv "${SUMMARY_TSV}" \
  --png "${RESULTS_DIR}/qps_recall_ablation.png" \
  --title "${DATASET} standard-query ablation"
