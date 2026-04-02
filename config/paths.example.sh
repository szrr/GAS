#!/usr/bin/env bash

# Copy this file to config/paths.sh and edit the values for your machine.

export ANNS_NVME_DEVICE="/dev/libnvm0"
export ANNS_BUILD_JOBS="16"

# Runtime scratch/output directories.
export ANNS_OUTPUT_DIR="/path/to/gas_outputs"
export ANNS_BLOCK_ACCESS_DIR="${ANNS_OUTPUT_DIR}/block_access"
export ANNS_SUBDATA_DIR="${ANNS_OUTPUT_DIR}/subdata"
export ANNS_RVQ_OUTPUT_DIR="${ANNS_OUTPUT_DIR}/rvq"

# Each ANNS_<DATASET>_STARLING_ROOT should contain:
#   starlingIndex.bin
#   starlingResverIndex.bin
#   starlingBlockPrefix.bin
#   _pq_pivots.bin
#   _pq_compressed.bin
# Optional files used by auxiliary features:
#   entry_graph/vamana(.data/.tags)
#   pq_page_min_error.bin
#   pq_vertex_fp16_error.bin

# SIFT1B
export ANNS_SIFT1B_BASE_DATA_PATH="/path/to/sift1b_base.bvecs"
export ANNS_SIFT1B_BASE_DATA_FORMAT="bvecs"
export ANNS_SIFT1B_SEARCH_INDEX_PATH="/path/to/sift1b/_disk_starling.index"
export ANNS_SIFT1B_WRITE_INDEX_PATH="/path/to/sift1b/_disk_starling.index"
export ANNS_SIFT1B_STARLING_ROOT="/path/to/sift1b_starling_root"
export ANNS_SIFT1B_ENTRY_GRAPH_PATH="${ANNS_SIFT1B_STARLING_ROOT}/entry_graph/vamana"
export ANNS_SIFT1B_RVQ_PATH="/path/to/sift1b_rvq.bin"
export ANNS_SIFT1B_STANDARD_QUERY_PATH="/path/to/sift1b_standard_query.bin"
export ANNS_SIFT1B_STANDARD_GT_PATH="/path/to/sift1b_standard_gt.bin"
export ANNS_SIFT1B_STANDARD_QUERY_COUNT="10000"
export ANNS_SIFT1B_HOTSPOT_QUERY_PATH="/path/to/sift1b_hotspot_100k.bin"
export ANNS_SIFT1B_HOTSPOT_GT_PATH="/path/to/sift1b_hotspot_100k.ivecs"
export ANNS_SIFT1B_HOTSPOT_SHIFT_QUERY_PATH="/path/to/sift1b_hotspot_shift_300k.bin"
export ANNS_SIFT1B_HOTSPOT_SHIFT_GT_PATH="/path/to/sift1b_hotspot_shift_300k.ivecs"
export ANNS_SIFT1B_NUM_POINTS="1000000000"
export ANNS_SIFT1B_DIM="128"
export ANNS_SIFT1B_DEGREE="64"
export ANNS_SIFT1B_BASE_DTYPE="uint8"
export ANNS_SIFT1B_QUERY_DTYPE="float"

# DEEP1B
export ANNS_DEEP1B_BASE_DATA_PATH="/path/to/deep1b_base.fbin"
export ANNS_DEEP1B_BASE_DATA_FORMAT="fbin"
export ANNS_DEEP1B_SEARCH_INDEX_PATH="/path/to/deep1b/_disk_starling.index"
export ANNS_DEEP1B_WRITE_INDEX_PATH="/path/to/deep1b/_disk_starling.index"
export ANNS_DEEP1B_STARLING_ROOT="/path/to/deep1b_starling_root"
export ANNS_DEEP1B_ENTRY_GRAPH_PATH="${ANNS_DEEP1B_STARLING_ROOT}/entry_graph/vamana"
export ANNS_DEEP1B_RVQ_PATH="/path/to/deep1b_rvq.bin"
export ANNS_DEEP1B_STANDARD_QUERY_PATH="/path/to/deep1b_standard_query.fbin"
export ANNS_DEEP1B_STANDARD_GT_PATH="/path/to/deep1b_standard_gt.ibin"
export ANNS_DEEP1B_STANDARD_QUERY_COUNT="10000"
export ANNS_DEEP1B_HOTSPOT_QUERY_PATH="/path/to/deep1b_hotspot_100k.bin"
export ANNS_DEEP1B_HOTSPOT_GT_PATH="/path/to/deep1b_hotspot_100k.ivecs"
export ANNS_DEEP1B_HOTSPOT_SHIFT_QUERY_PATH="/path/to/deep1b_hotspot_shift_300k.bin"
export ANNS_DEEP1B_HOTSPOT_SHIFT_GT_PATH="/path/to/deep1b_hotspot_shift_300k.ivecs"
export ANNS_DEEP1B_NUM_POINTS="1000000000"
export ANNS_DEEP1B_DIM="96"
export ANNS_DEEP1B_DEGREE="64"
export ANNS_DEEP1B_BASE_DTYPE="float"
export ANNS_DEEP1B_QUERY_DTYPE="float"

# SPACEV1B
export ANNS_SPACEV1B_BASE_DATA_PATH="/path/to/spacev1b_vectors.bin"
export ANNS_SPACEV1B_BASE_DATA_FORMAT="i8bin"
export ANNS_SPACEV1B_SEARCH_INDEX_PATH="/path/to/spacev1b/_disk_starling.index"
export ANNS_SPACEV1B_WRITE_INDEX_PATH="/path/to/spacev1b/_disk_starling.index"
export ANNS_SPACEV1B_STARLING_ROOT="/path/to/spacev1b_starling_root"
export ANNS_SPACEV1B_ENTRY_GRAPH_PATH="${ANNS_SPACEV1B_STARLING_ROOT}/entry_graph/vamana"
export ANNS_SPACEV1B_RVQ_PATH="/path/to/spacev1b_rvq.bin"
export ANNS_SPACEV1B_STANDARD_QUERY_PATH="/path/to/spacev1b_standard_query.bin"
export ANNS_SPACEV1B_STANDARD_GT_PATH="/path/to/spacev1b_standard_gt.bin"
export ANNS_SPACEV1B_STANDARD_QUERY_COUNT="29316"
export ANNS_SPACEV1B_HOTSPOT_QUERY_PATH="/path/to/spacev1b_hotspot_100k.bin"
export ANNS_SPACEV1B_HOTSPOT_GT_PATH="/path/to/spacev1b_hotspot_100k.ivecs"
export ANNS_SPACEV1B_HOTSPOT_SHIFT_QUERY_PATH="/path/to/spacev1b_hotspot_shift_300k.bin"
export ANNS_SPACEV1B_HOTSPOT_SHIFT_GT_PATH="/path/to/spacev1b_hotspot_shift_300k.ivecs"
export ANNS_SPACEV1B_NUM_POINTS="1402020720"
export ANNS_SPACEV1B_DIM="100"
export ANNS_SPACEV1B_DEGREE="64"
export ANNS_SPACEV1B_BASE_DTYPE="int8"
export ANNS_SPACEV1B_QUERY_DTYPE="int8"
