#!/usr/bin/env bash

set -euo pipefail

ANNS_SCRIPT_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANNS_REPO_ROOT="$(cd "${ANNS_SCRIPT_LIB_DIR}/../.." && pwd)"
ANNS_CONFIG_PATH="${ANNS_CONFIG_PATH:-${ANNS_REPO_ROOT}/config/paths.sh}"

if [[ ! -f "${ANNS_CONFIG_PATH}" ]]; then
  echo "Missing config file: ${ANNS_CONFIG_PATH}" >&2
  echo "Copy ${ANNS_REPO_ROOT}/config/paths.example.sh to config/paths.sh and edit it." >&2
  exit 1
fi

# shellcheck disable=SC1090
source "${ANNS_CONFIG_PATH}"

: "${ANNS_BUILD_JOBS:=16}"
: "${ANNS_OUTPUT_DIR:=${ANNS_REPO_ROOT}/artifacts}"
: "${ANNS_BLOCK_ACCESS_DIR:=${ANNS_OUTPUT_DIR}/block_access}"
: "${ANNS_SUBDATA_DIR:=${ANNS_OUTPUT_DIR}/subdata}"
: "${ANNS_RVQ_OUTPUT_DIR:=${ANNS_OUTPUT_DIR}/rvq}"

mkdir -p "${ANNS_OUTPUT_DIR}" "${ANNS_BLOCK_ACCESS_DIR}" \
         "${ANNS_SUBDATA_DIR}" "${ANNS_RVQ_OUTPUT_DIR}"

export ANNS_REPO_ROOT
export ANNS_BUILD_JOBS
export ANNS_OUTPUT_DIR
export ANNS_BLOCK_ACCESS_DIR
export ANNS_SUBDATA_DIR
export ANNS_RVQ_OUTPUT_DIR

anns_require_var() {
  local name="$1"
  local value="${!name:-}"
  if [[ -z "${value}" ]]; then
    echo "Missing required config variable: ${name}" >&2
    exit 1
  fi
}

anns_now_utc() {
  date -u +"%Y-%m-%dT%H:%M:%SZ"
}

anns_log() {
  local log_file="$1"
  shift
  printf '[%s] %s\n' "$(anns_now_utc)" "$*" | tee -a "${log_file}"
}
