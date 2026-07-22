# GAS Open-Source Artifact

## Artifact Metadata

- Paper: GAS: Scaling GPU-based ANN Search to Billion-Scale through
  Algorithm-Storage Co-Design
- Venue: CODES 2026
- Badge requested: Available
- Development repository: https://github.com/szrr/GAS
- Accepted paper: `GAS_Codes2026_Accepted.pdf`
- License: Apache-2.0 for GAS original code; third-party components retain
  their own licenses, including `GMT/LICENSE`.

## Artifact Scope

This repository provides the GAS source code, build and run scripts,
configuration templates, documentation, accepted paper, and reference smoke-test
outputs. Full execution requires specialized GPU-NVMe hardware and
system-level configuration described in `REQUIREMENTS.md`.

The final artifact submission should refer to a fixed GitHub Release and its
corresponding archival record after this repository is finalized. This README
does not list a release archive identifier before that final release exists.

This repository contains the `query` runtime used in our GAS experiments. The
same codebase supports:

- `standard` queries: GMT backend, light search path, `bounded_pq_filter`
- `hotspot` queries: GMT backend, host-cache promotion/hit/idle eviction
- `hotspot_shift` queries: same GMT hotspot path with phased workloads

This README is written so a reviewer can minimally reproduce the `sift1b`
standard `10K`, hotspot `100K`, and hotspot-shift `300K` runs without rebuilding
the 1B-scale index.

## 1. Environment

Required:

- Linux
- NVIDIA GPU with CUDA 12.3
- `g++` / `gcc`
- `cmake >= 3.21`
- Intel oneMKL with `MKLROOT` exported
- `python3`
- Python packages:
  - `numpy`
    - used by `scripts/query_workload_io.py`
    - used by `scripts/compute_pq_vertex_fp16_error.py`
    - used by `scripts/compute_pq_page_min_error.py`
    - used by `scripts/exact_streaming_groundtruth.py`
    - used by `scripts/old_cuda/hotspot_query_init.py`
- `torch`
    - used by `scripts/exact_streaming_groundtruth.py`
- A working `libnvm` device, usually `/dev/libnvm0`

Important distinction:

- for building the GAS application code, this repository uses the bundled
  `GMT/` subtree and does not require linking against a second external BaM
  source checkout
- for actually running NVMe-backed search, the machine must already expose a
  working `libnvm` device such as `/dev/libnvm0`

That device is provided by the BaM/libnvm kernel-module and NVMe binding
workflow. If `/dev/libnvm0` is not already present on the machine, you must
first complete the BaM device setup before using this repository.

On some systems, GMT runtime mapping also requires elevated privilege. If the
runtime fails with:

- `cudaHostRegister: operation not permitted`

export:

```bash
export ANNS_QUERY_LAUNCHER="sudo -E"
```

before invoking the run scripts, or grant the current user equivalent device /
IO-memory access.

To keep CPU usage moderate during build, set:

```bash
export ANNS_BUILD_JOBS=4
```

`config/paths.example.sh` already uses `4`.

## 2. Repository Layout

Core source:

- `query.cu`
- `search.cuh`
- `blockSearch.cuh`
- `blockSearch_hotspot_pqv2.cuh`
- `bounded_pq_filter_blocksearch.cuh`
- `RVQ/`
- `graph/`
- `GMT/`

Helpers:

- `config/paths.example.sh`
- `scripts/build_query.sh`
- `scripts/run_standard.sh`
- `scripts/run_hotspot.sh`
- `scripts/run_ablation.sh`
- `scripts/write.cpp`
- `scripts/compute_pq_vertex_fp16_error.py`
- `scripts/compute_pq_page_min_error.py`
- `scripts/exact_streaming_groundtruth.py`
- `scripts/generate_hotspot_old_cuda.sh`

## 3. Minimal SIFT1B Preparation

### 3.1 Data you must already have

We assume the user already has:

- SIFT1B base data
- a Starling-built disk index
- an RVQ model
- the public `10K` standard query set
- the prepared `100K` hotspot query set
- the prepared `300K` hotspot-shift query set

Large public datasets, externally built 1B-scale indexes, RVQ models, and
prepared hotspot workloads are not redistributed in this source repository.
Users should provide these files locally and configure their paths in
`config/paths.sh`. See `REQUIREMENTS.md` for the consolidated environment and
input-data requirements.

For the 1B-scale disk index itself, this repository does **not** rebuild it.
Use Starling externally and report the parameters. For the SIFT1B experiments in
this repository, the index was built with:

- `M=512`
- `R=64`
- `L=100`
- `B=32`

### 3.2 Starling files expected by GAS

At runtime, `ANNS_SIFT1B_STARLING_ROOT` must contain:

- `_partition.bin`
- `_pq_pivots.bin`
- `_pq_compressed.bin`
- `_disk_starling.index`

From `_partition.bin`, GAS also needs three sidecar files:

- `starlingIndex.bin`
- `starlingResverIndex.bin`
- `starlingBlockPrefix.bin`

Generate them once with:

```bash
g++ -O2 -std=c++17 scripts/write.cpp -o /tmp/gas_write_sidecars

/tmp/gas_write_sidecars \
  /path/to/_partition.bin \
  /path/to/starlingIndex.bin \
  /path/to/starlingResverIndex.bin \
  /path/to/starlingBlockPrefix.bin
```

### 3.3 `bounded_pq_filter` auxiliary file

The default SIFT1B configuration uses per-vertex FP16 PQ reconstruction error.
Generate:

- `pq_vertex_fp16_error.bin`

with:

```bash
python3 scripts/compute_pq_vertex_fp16_error.py \
  --base-path /path/to/bigann_base.bvecs \
  --base-format bvecs \
  --starling-root /path/to/starling_root \
  --output-bin /path/to/starling_root/pq_vertex_fp16_error.bin
```

`pq_page_min_error.bin` is optional and is **not** required by the default
SIFT1B setup in this repository.

### 3.4 Query and groundtruth formats

SIFT1B standard query file:

- `SIFT1B_QUERY.bin`
- format: `[int32 num_queries][int32 dim][float32 payload]`

SIFT1B hotspot / hotspot_shift query file:

- raw contiguous `float32`
- no header
- query count is inferred from file size and dimension

Groundtruth accepted by `query`:

- `ivecs` style rows: `[int32 k][k * int32 ids]`
- or binary packed format: `[int32 num_queries][int32 k][payload]`

## 4. Local Configuration

Create the local config file:

```bash
cp config/paths.example.sh config/paths.sh
```

For minimal SIFT1B reproduction, fill at least:

- `ANNS_NVME_DEVICE`
- `ANNS_OUTPUT_DIR`
- `ANNS_SIFT1B_BASE_DATA_PATH`
- `ANNS_SIFT1B_SEARCH_INDEX_PATH`
- `ANNS_SIFT1B_WRITE_INDEX_PATH`
- `ANNS_SIFT1B_STARLING_ROOT`
- `ANNS_SIFT1B_RVQ_PATH`
- `ANNS_SIFT1B_STANDARD_QUERY_PATH`
- `ANNS_SIFT1B_STANDARD_GT_PATH`
- `ANNS_SIFT1B_HOTSPOT_QUERY_PATH`
- `ANNS_SIFT1B_HOTSPOT_GT_PATH`
- `ANNS_SIFT1B_HOTSPOT_SHIFT_QUERY_PATH`
- `ANNS_SIFT1B_HOTSPOT_SHIFT_GT_PATH`

`config/paths.sh` is intended to be local-only machine configuration. Use
`config/paths.example.sh` as the portable template for new environments.

## 5. Build

Standard build:

```bash
scripts/build_query.sh sift1b standard
```

Hotspot build:

```bash
scripts/build_query.sh sift1b hotspot
```

Hotspot-shift uses the same hotspot build:

```bash
scripts/build_query.sh sift1b hotspot_shift
```

By default, builds are written under:

- `${ANNS_OUTPUT_DIR}/builds/`

so the source tree stays clean.

If your machine requires elevated privilege for GMT runtime mapping, keep:

```bash
export ANNS_QUERY_LAUNCHER="sudo -E"
```

set before running the commands below.

## 6. Run the Minimal SIFT1B Reproduction

### 6.1 Standard 10K

```bash
scripts/run_standard.sh sift1b "16" results/sift1b_standard_smoke
```

Outputs:

- `cand_16.log`
- `summary.tsv`

`summary.tsv` includes:

- `qps`
- `recall`
- `search_time_ms`
- `avg_io`
- `avg_actual_page_reads`
- `avg_skipped_pages`
- `avg_skipped_exact_vertices`
- `ssd_accesses`

### 6.2 Hotspot 100K

```bash
scripts/run_hotspot.sh sift1b hotspot "16" results/sift1b_hotspot_smoke
```

Outputs:

- `c16/search.log`
- `c16/batches.tsv`
- `c16/overall.tsv`
- `summary_all_candidates.tsv`

Per-batch statistics include:

- search-only `QPS`
- recall
- hit rate
- search time
- idle eviction time
- SSD reads
- host-cache hits
- bandwidth

### 6.3 Hotspot-shift 300K

```bash
scripts/run_hotspot.sh sift1b hotspot_shift "16" results/sift1b_hotspot_shift_smoke
```

Outputs are the same as `hotspot`.

## 7. Full Candidate Sweeps

To reproduce the standard sweep:

```bash
scripts/run_standard.sh sift1b "16 32 64 128 256 512 1024 2048" results/sift1b_standard
```

To reproduce hotspot and hotspot-shift sweeps:

```bash
scripts/run_hotspot.sh sift1b hotspot "16 32 64 128 256 512 1024 2048" results/sift1b_hotspot
scripts/run_hotspot.sh sift1b hotspot_shift "16 32 64 128 256 512 1024 2048" results/sift1b_hotspot_shift
```

## 8. Ablation

Run standard-query ablation for:

- `bounded_pq_filter`
- `ratio`
- `no_filter`

with:

```bash
scripts/run_ablation.sh sift1b "16 32 64 128 256 512 1024 2048" results/sift1b_ablation
```

This exports:

- `summary.tsv`
- `qps_recall_ablation.png`

The summary reports:

- `QPS`
- `Recall`
- reduced I/O vs `NO_FILTER`
- reduced exact-distance evaluations

## 9. Optional: Regenerate Hotspot Query Sets

The old CUDA hotspot generator is included for workload reproduction:

```bash
scripts/generate_hotspot_old_cuda.sh sift1b /tmp/sift1b_hotspot_gen 1
```

This uses:

- `scripts/old_cuda/hotspot_selector_old_cuda.cu`
- `scripts/old_cuda/hotspot_query_init.py`

and writes a `100K` raw query file under the selected candidate directory.

## 10. Optional: Generate Groundtruth

For large workloads, use:

```bash
python3 scripts/exact_streaming_groundtruth.py \
  --dataset /path/to/base.bvecs \
  --format bvecs \
  --query-file /path/to/query_vectors.bin \
  --query-format rawf32 \
  --query-dtype float32 \
  --num-queries 100000 \
  --dim 128 \
  --topk 10 \
  --devices 0 \
  --output /path/to/gt_exact_100k_top10.ivecs
```

## 11. Notes

- Standard and hotspot workloads both link the same `GMT` backend.
- Standard queries use the light search path and do not rely on host-cache
  promotion/eviction for performance.
- Hotspot and hotspot-shift queries use the GMT heavy path with promotion, tier
  hits, and idle eviction.
- For SIFT1B, use `float` query input for `SIFT1B_QUERY.bin`. Using `uint8`
  will read the file with the wrong format.

## 12. Verified Smoke Results

The following minimal SIFT1B smoke runs were executed on the current machine
using the commands in this README. On this machine, the GMT runtime required:

```bash
export ANNS_QUERY_LAUNCHER="sudo -E"
```

Verified results:

- `standard 10K`, `candidate=16`
  - `QPS = 45827`
  - `Recall = 0.68348`
  - `#SSDAccesses = 198634`
  - log: `results/repro_sift1b_standard_smoke_direct/search.log`

- `hotspot 100K`, `candidate=16`
  - `overall_total_recall = 0.711332`
  - `overall_search_only_qps = 89917.79`
  - batch table: `results/repro_sift1b_hotspot_smoke_direct/batches.tsv`
  - overall table: `results/repro_sift1b_hotspot_smoke_direct/overall.tsv`

- `hotspot_shift 300K`, `candidate=16`
  - verified that the workload was correctly recognized as `300000` queries
  - verified that the first hotspot phase warmed up normally and the second
    phase triggered the expected phase-change / idle-eviction behavior
  - this smoke run was intentionally stopped before full completion.
  - partial result: `results/repro_sift1b_hotspot_shift_smoke_direct/search.log`
