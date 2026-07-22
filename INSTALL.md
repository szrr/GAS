# Installation and Basic Test

## 1. Prerequisites

Read `REQUIREMENTS.md` first. Before running NVMe-backed search, the system must
already expose a working BaM/libnvm device, normally `/dev/libnvm0`.

If GMT runtime mapping requires elevated privileges, export:

```bash
export ANNS_QUERY_LAUNCHER="sudo -E"
```

To keep compilation moderate on shared systems, export:

```bash
export ANNS_BUILD_JOBS=4
```

## 2. Configure Local Paths

Create a local path configuration:

```bash
cp config/paths.example.sh config/paths.sh
```

Edit `config/paths.sh` and set the dataset, Starling index, RVQ model, query,
groundtruth, output, and NVMe-device paths listed in `README.md`.

## 3. Build

For the standard SIFT1B workload:

```bash
scripts/build_query.sh sift1b standard
```

For the hotspot path:

```bash
scripts/build_query.sh sift1b hotspot
```

The hotspot-shift workload uses the same hotspot build:

```bash
scripts/build_query.sh sift1b hotspot_shift
```

## 4. Basic Smoke Test

Run the standard 10K smoke test:

```bash
scripts/run_standard.sh sift1b "16" results/sift1b_standard_smoke
```

A successful run:

- exits without CUDA, libnvm, permission, or file-path errors;
- produces `cand_16.log` and `summary.tsv`;
- reports QPS, recall, search time, I/O statistics, and SSD accesses.

Reference output on the tested host:

- QPS: approximately 45,827;
- Recall@10: approximately 0.68348;
- SSD accesses: approximately 198,634.

Performance varies by hardware and system configuration. For installation
validation, the success criterion is that the command completes and produces
the expected output files and metrics; exact QPS is not required.

## 5. Additional Runs

See `README.md` for hotspot, hotspot-shift, candidate sweeps, ablation, query
generation, and groundtruth generation.
