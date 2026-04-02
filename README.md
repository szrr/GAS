# GAS

This repository contains the public artifact for GAS/GMT-based GPU-accelerated SSD ANN search.

## Repository Layout

- `query.cu`, `search.cuh`, `blockSearch.cuh`: main write/search entrypoints and CUDA kernels.
- `RVQ/`: RVQ codebook loading and entry-point logic.
- `graph/`: PQ data handling, SSD layout helpers, and optional in-memory entry graph support.
- `GMT_GAS/`, `bam/`: backend storage libraries.
- `config/paths.example.sh`: machine-local path template.
- `scripts/`: build, run, parsing, and groundtruth helper scripts.

## Prerequisites

- Linux with NVIDIA GPUs and CUDA 12.3.
- `MKLROOT` exported to an Intel oneMKL installation.
- A working `libnvm` device such as `/dev/libnvm0`. Please refer to [BaM](https://github.com/ZaidQureshi/bam) for installation.
- Dataset/index/query files already prepared on local storage.

## Configuration

1. Copy the template:

```bash
cp config/paths.example.sh config/paths.sh
```

2. Edit `config/paths.sh` and fill in:

- the SSD device path (`ANNS_NVME_DEVICE`)
- runtime scratch directories (`ANNS_OUTPUT_DIR`, `ANNS_SUBDATA_DIR`, ...)
- per-dataset index/query/groundtruth/RVQ paths for:
  - `sift1b`
  - `deep1b`
  - `spacev1b`
- optional per-dataset entry-graph paths if you want to enable an in-memory
  entry graph (defaults to `${ANNS_<DATASET>_STARLING_ROOT}/entry_graph/vamana`)

All machine-specific paths are loaded from `config/paths.sh` or environment variables. The source tree does not require code edits for dataset relocation.

## Build

The main build entrypoint is:

```bash
scripts/build_query.sh <dataset> <mode> [backend] [build-dir]
```

Arguments:

- `dataset`: `sift1b`, `deep1b`, or `spacev1b`
- `mode`:
  - `standard`
  - `hotspot`
  - `hotspot_shift`
  - `write`
- `backend`: defaults to `GMT_GAS`
- `build-dir`: optional. For a clean public checkout, prefer an out-of-tree path
  such as `/tmp/gas_builds/<name>` instead of `GAS_v1/build/...`.

Examples:

```bash
scripts/build_query.sh sift1b standard
scripts/build_query.sh deep1b hotspot
scripts/build_query.sh spacev1b write
```

The scripts automatically set:

- `ANNS_SEARCH_DIM`
- the default `bounded_pq_filter` parameters
- `GMT` fastpath for non-host-tag pages
- backend benchmark/module builds disabled

The default `bounded_pq_filter` parameters are:

- `sift1b`: `bounded_pq_filter = (1.0, 1.5)`
- `deep1b`: `bounded_pq_filter = (1.0, 1.5)`
- `spacev1b`: `bounded_pq_filter = (0.64, 1.5)`

## Run Standard Queries

Run a candidate sweep and summarize `QPS` and `Recall`:

```bash
scripts/run_standard.sh sift1b "16 32 64 128 256 512 1024 2048" results/sift1b_standard
```

This produces:

- per-candidate logs `cand_<candidate>.log`
- `summary.tsv`

## Run Hotspot or Hotspot-Shift Queries

Run hotspot workloads and export per-batch statistics:

```bash
scripts/run_hotspot.sh sift1b hotspot "16 32 64 128 256 512 1024 2048" results/sift1b_hotspot
scripts/run_hotspot.sh sift1b hotspot_shift "16 32 64 128 256 512 1024 2048" results/sift1b_hotspot_shift
```

This produces, for each candidate:

- `search.log`
- `batches.tsv`
- `overall.tsv`
- top-level `summary_all_candidates.tsv`

The hotspot parser reports:

- search-only QPS
- recall
- GPU/CPU/SSD tier access counts
- bandwidth computed from tier page reads and search time
- hit rate
- idle-eviction time

## Run Ablation

Standard-query ablation for `bounded_pq_filter`, `ratio=0.3`, and `no_filter`:

```bash
scripts/run_ablation.sh sift1b "16 32 64 128 256 512 1024 2048" results/sift1b_ablation
```

This produces:

- `summary.tsv`
- `qps_recall_ablation.png`

The summary includes:

- `QPS`
- `Recall`
- average and total I/O statistics
- reduced I/O versus `NO_FILTER`
- reduced exact-distance evaluations

In the exported tables and plots, `bounded_pq_filter` corresponds to the
former internal `preio` implementation.

`exact_reduction_from_page_skips` is computed as:

```text
skipped_pages * num_elements_per_block
```

and `exact_reduction_total_vs_nofilter` adds any explicit skipped exact-distance counts.

## Groundtruth Helper

`scripts/exact_streaming_groundtruth.py` provides exact top-k generation for large datasets with multiple GPUs. It depends on:

- `scripts/query_workload_io.py`

Example:

```bash
python3 scripts/exact_streaming_groundtruth.py \
  --dataset /path/to/base.fbin \
  --format fbin \
  --query-file /path/to/query.bin \
  --query-format raw \
  --query-dtype float32 \
  --num-queries 100000 \
  --dim 128 \
  --topk 10 \
  --devices 0,1,2,3 \
  --output /path/to/gt.ivecs
```

## Notes

- The public tree intentionally excludes unrelated benchmark/module targets from the default build.
- Runtime path overrides used by the C++ code include:
  - `ANNS_NVME_DEVICE`
  - `ANNS_STARLING_ROOT`
  - `ANNS_OUTPUT_DIR`
  - `ANNS_BLOCK_ACCESS_DIR`
  - `ANNS_SUBDATA_DIR`
  - `ANNS_RVQ_OUTPUT_DIR`
- Standard-query and hotspot-query builds both use the `GMT_GAS` backend.
- In standard-query workloads, host-cache promotion and eviction remains inactive, so the measured performance should match the standard
  non-evicting path.
- In hotspot and hotspot-shift workloads, the same backend additionally
  enables GMT host-cache promotion, tier hits, and idle-eviction behavior.
