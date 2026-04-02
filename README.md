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
- CMake 3.21 or newer.
- A C++/CUDA toolchain compatible with CUDA 12.3 (`gcc/g++`, `nvcc`, OpenMP, pthreads).
- `MKLROOT` exported to an Intel oneMKL installation.
- A working `libnvm` device such as `/dev/libnvm0`. Please refer to [BaM](https://github.com/ZaidQureshi/bam) for installation.
- Dataset/index/query files already prepared on local storage.
- Python 3 with:
  - `numpy` for `scripts/query_workload_io.py`,
    `scripts/compute_pq_vertex_fp16_error.py`,
    `scripts/compute_pq_page_min_error.py`, and
    `scripts/exact_streaming_groundtruth.py`
  - `torch` for `scripts/exact_streaming_groundtruth.py`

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
- per-dataset base-vector paths and formats:
  - `ANNS_<DATASET>_BASE_DATA_PATH`
  - `ANNS_<DATASET>_BASE_DATA_FORMAT`
- optional per-dataset entry-graph paths if you want to enable an in-memory
  entry graph (defaults to `${ANNS_<DATASET>_STARLING_ROOT}/entry_graph/vamana`)

All machine-specific paths are loaded from `config/paths.sh` or environment variables. The source tree does not require code edits for dataset relocation.

## Required Data Artifacts

For each dataset, the runtime expects:

- the SSD search index file (`ANNS_<DATASET>_SEARCH_INDEX_PATH`)
- a Starling root directory (`ANNS_<DATASET>_STARLING_ROOT`) containing:
  - `starlingIndex.bin`
  - `starlingResverIndex.bin`
  - `starlingBlockPrefix.bin`
  - `_pq_pivots.bin`
  - `_pq_compressed.bin`
- an RVQ model (`ANNS_<DATASET>_RVQ_PATH`)
- query files and groundtruth files for standard, hotspot, and hotspot-shift workloads

The following files are not consumed at runtime by default, but may be required
for auxiliary preprocessing or optional features:

- `entry_graph/vamana`, `entry_graph/vamana.data`, `entry_graph/vamana.tags`
  when `ANNS_HNSW_ENTRY_POINT=ON`
- `pq_page_min_error.bin` when `ANNS_PREIO_USE_PAGE_MIN_ERROR=ON`
- `pq_vertex_fp16_error.bin` when `ANNS_PREIO_USE_VERTEX_FP16_ERROR=ON`
- base vector data (`ANNS_<DATASET>_BASE_DATA_PATH`) when generating hotspot
  queries or training RVQ models

About file provenance:

- Starling's own output is expected to provide `_partition.bin`,
  `_pq_pivots.bin`, and `_pq_compressed.bin`.
- `starlingIndex.bin`, `starlingResverIndex.bin`, and `starlingBlockPrefix.bin`
  are GAS sidecar files derived from Starling's `_partition.bin`. The public
  tree includes `scripts/write.cpp`, a small utility that converts
  `_partition.bin` into those three runtime files.

Example conversion:

```bash
g++ -O2 -std=c++14 scripts/write.cpp -o /tmp/gas_partition_convert
/tmp/gas_partition_convert \
  /path/to/_partition.bin \
  /path/to/starlingIndex.bin \
  /path/to/starlingResverIndex.bin \
  /path/to/starlingBlockPrefix.bin
```

## Generate Hotspot Query Sets

The repository includes the original CUDA hotspot selector used to generate
locality-heavy query workloads. Build it with:

```bash
scripts/build_hotspot_selector.sh
```

Then generate one or more hotspot candidates:

```bash
scripts/generate_hotspot_old_cuda.sh sift1b /tmp/sift1b_hotspots 4 1e-9 10
```

Arguments:

- `dataset`: `sift1b`, `deep1b`, or `spacev1b`
- `output-root`: where candidates and logs are written
- `iterations`: number of candidate hotspots to generate
- `base-prob`: base sampling probability
- `power`: Zipf-like power exponent used by the old CUDA generator
- `fixed-hotspot-id`: optional. Reuse a specific hotspot id instead of drawing
  one randomly

Outputs:

- `hotspots.log`
- `candidates/<hotspot_id>/selected_indices.bin`
- `candidates/<hotspot_id>/selected_distances.bin`
- `candidates/<hotspot_id>/sample_distances.bin`
- `candidates/<hotspot_id>/query_vectors.bin`

`query_vectors.bin` is materialized by
`scripts/old_cuda/hotspot_query_init.py`, which gathers vectors from
`ANNS_<DATASET>_BASE_DATA_PATH` using the selected indices.

If you want to test multiple candidates and keep only the good ones, use
`scripts/run_hotspot.sh` with `candidate=16` and inspect the first few batch
hit rates from the generated `batches.tsv`.

## Train and Export RVQ Models

The public tree exposes a full RVQ training/export path.

Step 1: train codebooks, build cluster membership, and export a runtime model:

```bash
scripts/train_rvq.sh sift1b /tmp/sift1b_rvq.bin 100000 200 200 10000
```

Arguments:

- `dataset`: `sift1b`, `deep1b`, or `spacev1b`
- `output-model-path`: path to the final RVQ model used at runtime
- `num-vectors`: number of base vectors to use for training/build
- `coarse`: number of coarse clusters
- `fine`: number of fine clusters per coarse cluster
- `batch-size`: batch size used during index build
- `build-dir`: optional out-of-tree build directory for `rvq_tool`

The wrapper script performs three steps:

1. Convert the configured base dataset into a contiguous raw `float32` matrix
   using `scripts/prepare_raw_float_vectors.py`
2. Run `rvq_tool train_export` to:
   - train the RVQ codebook
   - build cluster membership/index structures
   - save the final runtime model
3. Run `rvq_tool verify` to confirm the model can be loaded and queried

The training output directory is controlled by `ANNS_RVQ_OUTPUT_DIR`.

### RVQ File Formats

- `RVQ::train` writes a codebook file into `ANNS_RVQ_OUTPUT_DIR`
- runtime search expects a full RVQ model, not just the codebook
- `scripts/train_rvq.sh` handles the complete flow and produces the final
  `ANNS_<DATASET>_RVQ_PATH` artifact

If you already have a raw `float32` matrix, you can use the underlying tool
directly:

```bash
cmake -S . -B /tmp/gas_rvq_build \
  -DANNS_STORAGE_BACKEND=GMT_GAS \
  -DANNS_SEARCH_DIM=128 \
  -DANNS_BUILD_BACKEND_BENCHMARKS=OFF \
  -Dno_module=true \
  -Dno_fio=true
cmake --build /tmp/gas_rvq_build --target rvq_tool -j 16

ANNS_RVQ_OUTPUT_DIR=/tmp/gas_rvq \
  /tmp/gas_rvq_build/rvq_tool train_export \
  /path/to/base.rawf32 128 100000 200 200 10000 /tmp/sift1b_rvq.bin

ANNS_RVQ_OUTPUT_DIR=/tmp/gas_rvq \
  /tmp/gas_rvq_build/rvq_tool verify \
  /tmp/sift1b_rvq.bin /path/to/base.rawf32 128 32 200 200
```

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
  such as `/tmp/gas_builds/<name>` instead of `GAS/build/...`.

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
- Python packages: `numpy`, `torch`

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

## Optional Preprocessing Helpers

Generate per-vertex fp16 PQ reconstruction errors for
`ANNS_PREIO_USE_VERTEX_FP16_ERROR=ON`:

```bash
python3 scripts/compute_pq_vertex_fp16_error.py \
  --base-path /path/to/base.fbin \
  --base-format fbin \
  --starling-root /path/to/starling_root \
  --output-bin /path/to/starling_root/pq_vertex_fp16_error.bin
```

Generate per-page minimum PQ reconstruction errors for
`ANNS_PREIO_USE_PAGE_MIN_ERROR=ON`:

```bash
python3 scripts/compute_pq_page_min_error.py \
  --base-path /path/to/base.fbin \
  --starling-root /path/to/starling_root \
  --output-bin /path/to/starling_root/pq_page_min_error.bin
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
