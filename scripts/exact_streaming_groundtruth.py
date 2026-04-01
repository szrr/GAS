import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from query_workload_io import VectorDataset, write_ivecs, write_json


def parse_args():
    parser = argparse.ArgumentParser(description="Exact streaming groundtruth with multiple GPUs.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--query-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--format", default=None)
    parser.add_argument("--query-format", default="raw")
    parser.add_argument("--query-dtype", default="float32")
    parser.add_argument("--num-queries", type=int, required=True)
    parser.add_argument("--dim", type=int, required=True)
    parser.add_argument("--topk", type=int, default=1000)
    parser.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--vectors-per-gpu", type=int, default=1_000_000)
    parser.add_argument("--query-batch-size", type=int, default=128)
    parser.add_argument("--max-vectors", type=int, default=1_000_000_000)
    parser.add_argument("--progress-interval-sec", type=int, default=180)
    return parser.parse_args()


def merge_topk(best_d, best_i, cur_d, cur_i, k):
    merged_d = np.concatenate([best_d, cur_d], axis=1)
    merged_i = np.concatenate([best_i, cur_i], axis=1)
    part = np.argpartition(merged_d, kth=k - 1, axis=1)[:, :k]
    row_ids = np.arange(merged_d.shape[0])[:, None]
    top_d = merged_d[row_ids, part]
    top_i = merged_i[row_ids, part]
    sorted_d = np.empty_like(top_d)
    sorted_i = np.empty_like(top_i)
    for row in range(top_d.shape[0]):
        order = np.lexsort((top_i[row], top_d[row]))
        sorted_d[row] = top_d[row, order]
        sorted_i[row] = top_i[row, order]
    return sorted_d, sorted_i


def merge_topk_gpu(best_d, best_i, cur_d, cur_i, k, max_id):
    merged_d = torch.cat([best_d, cur_d], dim=1)
    merged_i = torch.cat([best_i, cur_i], dim=1)

    if merged_d.dtype.is_floating_point:
        vals, part = torch.topk(merged_d, k=k, dim=1, largest=False, sorted=False)
        ids = torch.gather(merged_i, 1, part)
        return vals, ids

    keys = merged_d.to(torch.int64) * int(max_id + 1) + merged_i.to(torch.int64)
    _, part = torch.topk(keys, k=k, dim=1, largest=False, sorted=False)
    vals = torch.gather(merged_d, 1, part)
    ids = torch.gather(merged_i, 1, part)
    return vals, ids


def local_topk_float(q_dev, q_norms, xb_np, offset, k, device):
    with torch.cuda.device(device):
        xb = torch.from_numpy(xb_np).to(device=device, dtype=torch.float32, non_blocking=False)
        xb_norms = (xb * xb).sum(dim=1)
        dots = torch.matmul(q_dev, xb.t())
        dists = q_norms[:, None] + xb_norms[None, :] - 2.0 * dots
        vals, ids = torch.topk(dists, k=k, dim=1, largest=False, sorted=True)
        ids = ids + int(offset)
        del xb, xb_norms, dots, dists
    return vals, ids


def local_topk_bvecs(q_shift_dev, q_u8_norms, q_shift_sums, xb_np, offset, k, device, dim):
    with torch.cuda.device(device):
        xb_u8 = torch.from_numpy(xb_np).to(device=device, dtype=torch.uint8, non_blocking=False)
        xb_i16 = xb_u8.to(torch.int16) - 128
        xb_shift = xb_i16.to(torch.int8)
        xb_shift_sums = xb_i16.sum(dim=1, dtype=torch.int32)
        xb_u8_norms = (xb_u8.to(torch.int32) * xb_u8.to(torch.int32)).sum(dim=1, dtype=torch.int32)

        if q_shift_dev.size(0) <= 16:
            dot_shift = torch.matmul(q_shift_dev.to(torch.float32), xb_shift.t().to(torch.float32)).to(torch.int32)
        else:
            dot_shift = torch._int_mm(q_shift_dev, xb_shift.t())
        dot_u8 = (
            dot_shift
            + 128 * q_shift_sums[:, None]
            + 128 * xb_shift_sums[None, :]
            + dim * 128 * 128
        )
        dists = q_u8_norms[:, None] + xb_u8_norms[None, :] - 2 * dot_u8
        vals, ids = torch.topk(dists, k=k, dim=1, largest=False, sorted=True)
        ids = ids + int(offset)
        del xb_u8, xb_i16, xb_shift, xb_shift_sums, xb_u8_norms, dot_shift, dot_u8, dists
    return vals, ids


def local_topk_i8bin(q_i8_dev, q_i8_norms, xb_np, offset, k, device, dim):
    with torch.cuda.device(device):
        xb_i8 = torch.from_numpy(xb_np).to(device=device, dtype=torch.int8, non_blocking=False)
        xb_i32 = xb_i8.to(torch.int32)
        xb_i8_norms = (xb_i32 * xb_i32).sum(dim=1, dtype=torch.int32)

        padded_dim = ((dim + 7) // 8) * 8
        if padded_dim != dim:
            q_i8_mm = torch.nn.functional.pad(q_i8_dev, (0, padded_dim - dim))
            xb_i8_mm = torch.nn.functional.pad(xb_i8, (0, padded_dim - dim))
        else:
            q_i8_mm = q_i8_dev
            xb_i8_mm = xb_i8

        if q_i8_mm.size(0) <= 16:
            dot_i8 = torch.matmul(q_i8_mm.to(torch.float32), xb_i8_mm.t().to(torch.float32)).to(torch.int32)
        else:
            dot_i8 = torch._int_mm(q_i8_mm, xb_i8_mm.t())
        dists = q_i8_norms[:, None] + xb_i8_norms[None, :] - 2 * dot_i8
        vals, ids = torch.topk(dists, k=k, dim=1, largest=False, sorted=True)
        ids = ids + int(offset)
        del xb_i8, xb_i32, xb_i8_norms, q_i8_mm, xb_i8_mm, dot_i8, dists
    return vals, ids


def load_queries(query_file, query_format, query_dtype, dim, num_queries):
    if query_format != "raw":
        query_ds = VectorDataset.open(query_file, query_format)
        if query_ds.dim != dim:
            raise ValueError(f"Query dim mismatch: expected {dim}, got {query_ds.dim}")
        return np.asarray(query_ds.data[:num_queries]).copy()

    qdtype = np.dtype(query_dtype)
    query_arr = np.fromfile(query_file, dtype=qdtype)
    if query_arr.size % dim != 0:
        raise ValueError(
            f"Query file size is not divisible by dim: entries={query_arr.size}, dim={dim}, path={query_file}"
        )
    return query_arr.reshape(-1, dim)[:num_queries].copy()


def main():
    args = parse_args()
    devices = [int(x) for x in args.devices.split(",") if x.strip()]
    assert devices, "No CUDA devices provided"

    dataset = VectorDataset.open(args.dataset, args.format)
    if dataset.dim != args.dim:
        raise ValueError(f"Dataset dim mismatch: expected {args.dim}, got {dataset.dim}")
    max_vectors = min(dataset.size, args.max_vectors)

    query_native = load_queries(args.query_file, args.query_format, args.query_dtype, args.dim, args.num_queries)
    num_queries = query_native.shape[0]
    use_bvecs_fast_path = dataset.fmt == "bvecs"
    use_i8bin_fast_path = dataset.fmt == "i8bin" and query_native.dtype == np.int8
    if use_bvecs_fast_path:
        if query_native.dtype == np.uint8:
            query_u8 = query_native
        else:
            rounded = np.rint(query_native.astype(np.float32, copy=False))
            max_error = np.max(np.abs(query_native.astype(np.float32, copy=False) - rounded))
            if max_error > 1e-3:
                raise ValueError(f"Query file is not integral enough for exact bvecs path. max_error={max_error}")
            query_u8 = np.clip(rounded, 0, 255).astype(np.uint8)
    else:
        query_u8 = None
    query_arr = None if (use_bvecs_fast_path or use_i8bin_fast_path) else query_native.astype(np.float32, copy=False)

    t0 = time.time()
    all_I = np.empty((num_queries, args.topk), dtype=np.int32)
    all_D = np.empty((num_queries, args.topk), dtype=np.float32)

    q_per_batch = args.query_batch_size
    round_size = args.vectors_per_gpu * len(devices)
    total_rounds = math.ceil(max_vectors / round_size)
    total_query_batches = math.ceil(num_queries / q_per_batch)
    total_work = num_queries * max_vectors
    processed_work = 0
    last_progress = t0

    for q0 in range(0, num_queries, q_per_batch):
        q1 = min(q0 + q_per_batch, num_queries)
        q_tensors = {}
        q_norms = {}
        q_shift_sums = {}
        for dev in devices:
            with torch.cuda.device(dev):
                if use_bvecs_fast_path:
                    q_u8_batch = query_u8[q0:q1]
                    q_u8_dev = torch.from_numpy(q_u8_batch).to(device=dev, dtype=torch.uint8, non_blocking=False)
                    q_i16_dev = q_u8_dev.to(torch.int16) - 128
                    q_shift_dev = q_i16_dev.to(torch.int8)
                    q_tensors[dev] = q_shift_dev
                    q_norms[dev] = (q_u8_dev.to(torch.int32) * q_u8_dev.to(torch.int32)).sum(dim=1, dtype=torch.int32)
                    q_shift_sums[dev] = q_i16_dev.sum(dim=1, dtype=torch.int32)
                    del q_u8_dev, q_i16_dev
                elif use_i8bin_fast_path:
                    q_i8_batch = query_native[q0:q1]
                    q_i8_dev = torch.from_numpy(q_i8_batch).to(device=dev, dtype=torch.int8, non_blocking=False)
                    q_tensors[dev] = q_i8_dev
                    q_i32_dev = q_i8_dev.to(torch.int32)
                    q_norms[dev] = (q_i32_dev * q_i32_dev).sum(dim=1, dtype=torch.int32)
                    del q_i32_dev
                else:
                    q = query_arr[q0:q1]
                    q_dev = torch.from_numpy(q).to(device=dev, dtype=torch.float32, non_blocking=False)
                    q_tensors[dev] = q_dev
                    q_norms[dev] = (q_dev * q_dev).sum(dim=1)

        per_device_best = {}

        for round_id in range(total_rounds):
            round_base = round_id * round_size
            for dev_pos, dev in enumerate(devices):
                start = round_base + dev_pos * args.vectors_per_gpu
                end = min(start + args.vectors_per_gpu, max_vectors)
                if start >= end:
                    continue
                if use_bvecs_fast_path:
                    xb_np = dataset.data[start:end]
                    cur_d, cur_i = local_topk_bvecs(
                        q_tensors[dev], q_norms[dev], q_shift_sums[dev], xb_np, start, args.topk, dev, args.dim
                    )
                elif use_i8bin_fast_path:
                    xb_np = dataset.data[start:end]
                    cur_d, cur_i = local_topk_i8bin(
                        q_tensors[dev], q_norms[dev], xb_np, start, args.topk, dev, args.dim
                    )
                else:
                    xb_np = dataset.load_range(start, end, out_dtype=np.float32)
                    cur_d, cur_i = local_topk_float(q_tensors[dev], q_norms[dev], xb_np, start, args.topk, dev)

                if dev in per_device_best:
                    best_d_dev, best_i_dev = per_device_best[dev]
                    per_device_best[dev] = merge_topk_gpu(best_d_dev, best_i_dev, cur_d, cur_i, args.topk, max_vectors)
                    del best_d_dev, best_i_dev, cur_d, cur_i
                else:
                    per_device_best[dev] = (cur_d, cur_i)

            processed_work += (q1 - q0) * min(round_size, max_vectors - round_base)
            now = time.time()
            if now - last_progress >= args.progress_interval_sec:
                frac = min(processed_work / total_work, 1.0)
                elapsed = now - t0
                eff_qps = (frac * num_queries) / elapsed if elapsed else 0.0
                eta = (elapsed / frac - elapsed) if frac > 0 else float("inf")
                completed_query_batches = q0 // q_per_batch
                print(
                    f"[progress] elapsed={elapsed/60:.2f} min "
                    f"query_batch={completed_query_batches + 1}/{total_query_batches} "
                    f"round={round_id + 1}/{total_rounds} "
                    f"work={frac*100:.2f}% eff_qps={eff_qps:.2f} "
                    f"eta={eta/60:.2f} min",
                    flush=True,
                )
                last_progress = now

        best_D = np.full((q1 - q0, args.topk), np.inf, dtype=np.float32)
        best_I = np.full((q1 - q0, args.topk), -1, dtype=np.int32)
        for dev in devices:
            if dev not in per_device_best:
                continue
            best_d_dev, best_i_dev = per_device_best[dev]
            vals_cpu = best_d_dev.to(torch.float32).cpu().numpy()
            ids_cpu = best_i_dev.cpu().numpy().astype(np.int32, copy=False)
            best_D, best_I = merge_topk(best_D, best_I, vals_cpu, ids_cpu, args.topk)
            del best_d_dev, best_i_dev

        all_D[q0:q1] = best_D
        all_I[q0:q1] = best_I
        for dev in devices:
            del q_tensors[dev], q_norms[dev]
            if use_bvecs_fast_path:
                del q_shift_sums[dev]

        elapsed = time.time() - t0
        done_queries = q1
        eff_qps = done_queries / elapsed if elapsed else 0.0
        eta = ((num_queries - done_queries) / eff_qps) if eff_qps > 0 else float("inf")
        print(
            f"[query-batch-done] queries={done_queries}/{num_queries} "
            f"elapsed={elapsed/60:.2f} min eff_qps={eff_qps:.2f} eta={eta/60:.2f} min",
            flush=True,
        )

    elapsed = time.time() - t0
    write_ivecs(args.output, all_I)
    write_json(
        Path(args.output).with_suffix(".timing.json"),
        {
            "dataset": args.dataset,
            "query_file": args.query_file,
            "num_queries": int(num_queries),
            "dim": int(args.dim),
            "topk": int(args.topk),
            "devices": devices,
            "vectors_per_gpu": int(args.vectors_per_gpu),
            "query_batch_size": int(args.query_batch_size),
            "max_vectors": int(max_vectors),
            "total_rounds": int(total_rounds),
            "elapsed_sec": elapsed,
            "qps": num_queries / elapsed if elapsed else 0.0,
            "use_bvecs_fast_path": use_bvecs_fast_path,
            "use_i8bin_fast_path": use_i8bin_fast_path,
            "query_format": args.query_format,
            "query_dtype": args.query_dtype,
        },
    )
    print(f"Finished exact groundtruth for {num_queries} queries in {elapsed:.2f}s ({num_queries / elapsed:.2f} QPS)")


if __name__ == "__main__":
    main()
