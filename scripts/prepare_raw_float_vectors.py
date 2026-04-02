#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np

from query_workload_io import VectorDataset, write_raw_float_vectors


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert vectors from bvecs/fvecs/fbin/i8bin/u8bin/rawf32 into raw float32."
    )
    parser.add_argument("--input-path", required=True)
    parser.add_argument("--input-format", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()

    dataset = VectorDataset.open(
        args.input_path,
        args.input_format,
        dim=args.dim,
        size=args.size,
    )
    end = args.start + args.count
    if args.start < 0 or end > dataset.size:
        raise ValueError(
            f"requested range [{args.start}, {end}) is outside dataset size {dataset.size}"
        )
    vectors = dataset.load_range(args.start, end, out_dtype=np.float32)
    write_raw_float_vectors(args.output_path, vectors)
    print(f"Wrote {vectors.shape[0]} x {vectors.shape[1]} float32 vectors to {args.output_path}")


if __name__ == "__main__":
    main()
