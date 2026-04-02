#!/usr/bin/env python3

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from query_workload_io import VectorDataset, write_json


def load_bin_array(path: Path, dtype: np.dtype, offset: int = 0) -> np.ndarray:
    with path.open("rb") as f:
        f.seek(offset)
        header = f.read(8)
        if len(header) != 8:
            raise ValueError(f"invalid bin header in {path} at offset {offset}")
        nrows, ncols = struct.unpack("ii", header)
        arr = np.fromfile(f, dtype=dtype, count=nrows * ncols)
    return arr.reshape(nrows, ncols)


def load_pq_pivots(pivots_path: Path):
    offsets = load_bin_array(pivots_path, np.uint64).reshape(-1)
    if offsets.size not in (4, 5):
        raise ValueError(f"unexpected number of PQ offsets: {offsets.size}")
    chunk_offset_index = 2 if offsets.size == 4 else 3
    tables = load_bin_array(pivots_path, np.float32, int(offsets[0]))
    centroid = load_bin_array(pivots_path, np.float32, int(offsets[1])).reshape(-1)
    chunk_offsets = load_bin_array(
        pivots_path, np.uint32, int(offsets[chunk_offset_index])
    ).reshape(-1)
    return tables, centroid, chunk_offsets


def load_codes(codes_path: Path):
    with codes_path.open("rb") as f:
        header = f.read(8)
    npts, nchunks = struct.unpack("ii", header)
    codes = np.memmap(codes_path, dtype=np.uint8, mode="r", offset=8, shape=(npts, nchunks))
    return codes


def maybe_preload_array(arr: np.ndarray, enabled: bool, label: str) -> np.ndarray:
    if not enabled:
        return arr
    t0 = time.time()
    loaded = np.array(arr, copy=True)
    elapsed = time.time() - t0
    print(
        json.dumps(
            {
                "stage": f"preload_{label}",
                "shape": list(loaded.shape),
                "dtype": str(loaded.dtype),
                "elapsed_sec": round(elapsed, 2),
            }
        ),
        flush=True,
    )
    return loaded


def reconstruct_chunk(
    codes_chunk: np.ndarray,
    tables: np.ndarray,
    centroid: np.ndarray,
    chunk_offsets: np.ndarray,
) -> np.ndarray:
    batch = codes_chunk.shape[0]
    recon = np.broadcast_to(centroid, (batch, centroid.shape[0])).astype(
        np.float32, copy=True
    )
    for chunk_id in range(codes_chunk.shape[1]):
        start = int(chunk_offsets[chunk_id])
        end = int(chunk_offsets[chunk_id + 1])
        recon[:, start:end] += tables[codes_chunk[:, chunk_id], start:end]
    return recon


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-path", required=True)
    parser.add_argument("--base-format", default=None)
    parser.add_argument("--starling-root", required=True)
    parser.add_argument("--chunk-size", type=int, default=250_000)
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument("--output-bin", required=True)
    parser.add_argument("--preload-base", action="store_true")
    parser.add_argument("--preload-codes", action="store_true")
    args = parser.parse_args()

    base = VectorDataset.open(args.base_path, fmt=args.base_format)
    starling_root = Path(args.starling_root)
    tables, centroid, chunk_offsets = load_pq_pivots(starling_root / "_pq_pivots.bin")
    codes = load_codes(starling_root / "_pq_compressed.bin")
    base_data = maybe_preload_array(base.data, args.preload_base, "base")
    codes_data = maybe_preload_array(codes, args.preload_codes, "codes")

    if base.size != codes_data.shape[0]:
        raise ValueError(f"base size {base.size} != PQ codes size {codes_data.shape[0]}")

    output_bin = Path(args.output_bin)
    output_bin.parent.mkdir(parents=True, exist_ok=True)
    output = np.memmap(output_bin, dtype=np.float16, mode="w+", shape=(base.size,))

    chunk_size = max(1, args.chunk_size)
    total_chunks = (base.size + chunk_size - 1) // chunk_size
    t0 = time.time()

    global_min = np.inf
    global_max = 0.0
    running_sum = 0.0

    for chunk_idx, start in enumerate(range(0, base.size, chunk_size), start=1):
        end = min(start + chunk_size, base.size)
        base_chunk = base_data[start:end].astype(np.float32, copy=False)
        code_chunk = np.asarray(codes_data[start:end])
        recon_chunk = reconstruct_chunk(code_chunk, tables, centroid, chunk_offsets)
        diff = base_chunk - recon_chunk
        errors = np.linalg.norm(diff, axis=1).astype(np.float32)
        output[start:end] = errors.astype(np.float16)
        global_min = min(global_min, float(np.min(errors)))
        global_max = max(global_max, float(np.max(errors)))
        running_sum += float(np.sum(errors))

        if (
            chunk_idx == 1
            or chunk_idx == total_chunks
            or chunk_idx % max(1, args.progress_every) == 0
        ):
            elapsed = time.time() - t0
            processed = end
            pct = processed / base.size * 100.0
            throughput_mvecs = processed / max(elapsed, 1e-9) / 1e6
            print(
                json.dumps(
                    {
                        "chunk": chunk_idx,
                        "total_chunks": total_chunks,
                        "processed_vectors": int(processed),
                        "progress_percent": round(pct, 4),
                        "elapsed_sec": round(elapsed, 2),
                        "throughput_mvecs_per_sec": round(throughput_mvecs, 4),
                    }
                ),
                flush=True,
            )

    output.flush()

    payload = {
        "base_path": str(Path(args.base_path)),
        "base_format": base.fmt,
        "starling_root": str(starling_root),
        "output_bin": str(output_bin),
        "chunk_size": int(chunk_size),
        "dtype": "float16",
        "num_vertices": int(base.size),
        "elapsed_sec": round(time.time() - t0, 2),
        "preload_base": bool(args.preload_base),
        "preload_codes": bool(args.preload_codes),
        "min_error": float(global_min),
        "max_error": float(global_max),
        "mean_error": float(running_sum / max(base.size, 1)),
    }
    write_json(output_bin.with_suffix(output_bin.suffix + ".json"), payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
