#!/usr/bin/env python3

import argparse
import re
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from query_workload_io import VectorDataset, write_raw_vectors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize hotspot query vectors from selected_indices.bin."
    )
    parser.add_argument("--base-path", required=True)
    parser.add_argument("--log-file", required=True)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--dataset-format", required=True)
    parser.add_argument("--dataset-dim", type=int, default=None)
    parser.add_argument("--dataset-size", type=int, default=None)
    parser.add_argument("--output-dtype", default="float32")
    parser.add_argument("--num-queries", type=int, default=100000)
    parser.add_argument("--candidate-id", default="")
    return parser.parse_args()


def get_latest_index_from_log(log_path: Path) -> str:
    lines = log_path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"log file is empty: {log_path}")
    match = re.search(r"\d+", lines[-1].strip())
    if not match:
        raise ValueError(f"failed to parse hotspot id from: {lines[-1]!r}")
    return match.group(0)


def main() -> int:
    args = parse_args()
    base_path = Path(args.base_path)
    log_path = Path(args.log_file)
    candidate_id = args.candidate_id or get_latest_index_from_log(log_path)
    candidate_dir = base_path / candidate_id
    index_path = candidate_dir / "selected_indices.bin"
    output_path = candidate_dir / "query_vectors.bin"

    if not index_path.exists():
        raise FileNotFoundError(f"selected index file not found: {index_path}")

    indices = np.fromfile(index_path, dtype=np.int32)
    if indices.size != args.num_queries:
        raise ValueError(
            f"expected {args.num_queries} selected indices, got {indices.size} in {index_path}"
        )
    if indices.size == 0:
        raise ValueError("selected_indices.bin is empty")

    dataset = VectorDataset.open(
        args.dataset_path,
        args.dataset_format,
        dim=args.dataset_dim,
        size=args.dataset_size,
    )
    if np.any(indices < 0) or np.any(indices >= dataset.size):
        raise ValueError(
            f"indices out of range for dataset size {dataset.size}: "
            f"min={int(indices.min())}, max={int(indices.max())}"
        )

    out_dtype = np.dtype(args.output_dtype)
    vectors = dataset.load_rows(indices.astype(np.int64), out_dtype=out_dtype)
    write_raw_vectors(output_path, vectors, dtype=out_dtype)

    print(f"Hotspot id: {candidate_id}")
    print(f"Selected indices: {indices.size}")
    print(
        f"Dataset: {dataset.path} format={dataset.fmt} dim={dataset.dim} size={dataset.size}"
    )
    print(f"Output dtype: {out_dtype.name}")
    print(f"Query vectors saved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
