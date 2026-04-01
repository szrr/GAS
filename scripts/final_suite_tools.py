#!/usr/bin/env python3

import argparse
import csv
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def parse_standard_log(path: Path) -> dict:
    text = _read_text(path)

    def last_float(pattern: str, default=None):
        matches = re.findall(pattern, text)
        if not matches:
            return default
        return float(matches[-1])

    def last_int(pattern: str, default=None):
        matches = re.findall(pattern, text)
        if not matches:
            return default
        return int(matches[-1])

    return {
        "qps": last_float(r"QPS:\s+([0-9.]+)"),
        "recall": last_float(r"Recall:\s+([0-9.]+)"),
        "search_time_ms": last_float(r"Search Time:\s+([0-9.]+)\s*ms"),
        "avg_io": last_float(r"average IO:\s+([0-9.]+)"),
        "avg_actual_page_reads": last_float(r"average actual page reads:\s+([0-9.]+)"),
        "avg_skipped_pages": last_float(r"average skipped pages:\s+([0-9.]+)", 0.0),
        "avg_skipped_exact_vertices": last_float(r"average skipped exact vertices:\s+([0-9.]+)", 0.0),
        "total_actual_page_reads": last_int(r"total actual page reads:\s+([0-9]+)"),
        "total_skipped_pages": last_int(r"total skipped pages:\s+([0-9]+)", 0),
        "total_skipped_exact_vertices": last_int(r"total skipped exact vertices:\s+([0-9]+)", 0),
        "ssd_accesses": last_int(r"#SSDAccesses:\s*([0-9]+)"),
    }


def parse_hotspot_log(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    batches = []
    batch_by_key = {}
    current = {
        "search_time_ms": None,
        "qps": None,
        "avg_io": None,
        "avg_actual_page_reads": None,
        "total_actual_page_reads": None,
        "avg_skipped_exact_vertices": None,
        "total_skipped_exact_vertices": None,
        "idle_time_ms": 0.0,
        "ssd_accesses": None,
        "ssd_reads_misses": None,
        "host_cache_hits": None,
        "hit_rate_pct": None,
        "pages_evicted": None,
        "total_pages_evicted": None,
    }
    overall = {
        "overall_total_time_with_idle_ms": None,
        "overall_total_qps_with_idle": None,
        "overall_total_recall": None,
    }

    patterns = {
        "search_time_ms": re.compile(r"Search Time:\s+([0-9.]+)\s*ms"),
        "qps": re.compile(r"QPS:\s+([0-9.]+)"),
        "avg_io": re.compile(r"average IO:\s+([0-9.]+)"),
        "avg_actual_page_reads": re.compile(r"average actual page reads:\s+([0-9.]+)"),
        "total_actual_page_reads": re.compile(r"total actual page reads:\s+([0-9]+)"),
        "avg_skipped_exact_vertices": re.compile(r"average skipped exact vertices:\s+([0-9.]+)"),
        "total_skipped_exact_vertices": re.compile(r"total skipped exact vertices:\s+([0-9]+)"),
        "idle_time_ms": re.compile(r"run_idle_time_partial_eviction\(\).*执行时间:\s*([0-9.]+)"),
        "ssd_accesses": re.compile(r"#SSDAccesses:\s*([0-9]+)"),
        "ssd_reads_misses": re.compile(r"SSD Reads \(Misses\):\s*([0-9]+)"),
        "host_cache_hits": re.compile(r"Host Cache Hits:\s*([0-9]+)"),
        "hit_rate_pct": re.compile(r"Current Host Cache Hit Rate:\s*([0-9.]+)%"),
        "pages_evicted": re.compile(r"Pages Evicted:\s*([0-9]+)"),
        "total_pages_evicted": re.compile(r"Total Pages Evicted:\s*([0-9]+)"),
        "batch_total": re.compile(
            r"Batch \[(\d+)-(\d+)\] total time \(with idle\):\s+([0-9.]+)\s*ms"
        ),
        "batch_qps": re.compile(
            r"Batch \[(\d+)-(\d+)\] total QPS \(with idle\):\s+([0-9.]+)"
        ),
        "batch_recall": re.compile(
            r"Batch \[(\d+)-(\d+)\] recall@\d+:\s+([0-9.]+)"
        ),
        "batch_total_recall": re.compile(
            r"Batch \[(\d+)-(\d+)\] total recall@\d+:\s+([0-9.]+)"
        ),
        "overall_total_time": re.compile(
            r"Overall hotspot total time \(with idle\):\s+([0-9.]+)\s*ms"
        ),
        "overall_total_qps": re.compile(
            r"Overall hotspot total QPS \(with idle\):\s+([0-9.]+)"
        ),
        "overall_total_recall": re.compile(
            r"Overall hotspot total recall@\d+:\s+([0-9.]+)"
        ),
    }

    pending_qps = {}
    pending_recall = {}
    pending_total_recall = {}

    def _ensure_batch(key):
        batch = batch_by_key.get(key)
        if batch is None:
            batch = {
                "batch_start": key[0],
                "batch_end": key[1],
                "batch_queries": key[1] - key[0] + 1,
                "search_time_ms": None,
                "batch_total_time_with_idle_ms": None,
                "batch_total_qps_with_idle": None,
                "qps": None,
                "idle_time_ms": 0.0,
                "avg_io": None,
                "avg_actual_page_reads": None,
                "total_actual_page_reads": None,
                "avg_skipped_exact_vertices": None,
                "total_skipped_exact_vertices": None,
                "bandwidth_gib_s": 0.0,
                "batch_recall": None,
                "batch_total_recall": None,
                "ssd_accesses": None,
                "ssd_reads_misses": None,
                "host_cache_hits": None,
                "hit_rate_pct": None,
                "pages_evicted": None,
                "total_pages_evicted": None,
            }
            batches.append(batch)
            batch_by_key[key] = batch
        return batch

    for line in lines:
        for key in (
            "search_time_ms",
            "qps",
            "avg_io",
            "avg_actual_page_reads",
            "total_actual_page_reads",
            "avg_skipped_exact_vertices",
            "total_skipped_exact_vertices",
            "idle_time_ms",
            "ssd_accesses",
            "ssd_reads_misses",
            "host_cache_hits",
            "hit_rate_pct",
            "pages_evicted",
            "total_pages_evicted",
        ):
            match = patterns[key].search(line)
            if match:
                val = match.group(1)
                current[key] = float(val) if "." in val else int(val)

        match = patterns["batch_qps"].search(line)
        if match:
            key = (int(match.group(1)), int(match.group(2)))
            value = float(match.group(3))
            pending_qps[key] = value
            _ensure_batch(key)["batch_total_qps_with_idle"] = value
            continue

        match = patterns["batch_recall"].search(line)
        if match:
            key = (int(match.group(1)), int(match.group(2)))
            value = float(match.group(3))
            pending_recall[key] = value
            _ensure_batch(key)["batch_recall"] = value
            continue

        match = patterns["batch_total_recall"].search(line)
        if match:
            key = (int(match.group(1)), int(match.group(2)))
            value = float(match.group(3))
            pending_total_recall[key] = value
            _ensure_batch(key)["batch_total_recall"] = value
            continue

        match = patterns["batch_total"].search(line)
        if match:
            batch_start = int(match.group(1))
            batch_end = int(match.group(2))
            total_time_with_idle_ms = float(match.group(3))
            batch_queries = batch_end - batch_start + 1
            total_actual_page_reads = current["total_actual_page_reads"]
            if total_actual_page_reads is None and current["avg_actual_page_reads"] is not None:
                total_actual_page_reads = current["avg_actual_page_reads"] * batch_queries
            ssd_reads_misses = current["ssd_reads_misses"]
            host_cache_hits = current["host_cache_hits"]
            search_time_ms = current["search_time_ms"] or 0.0
            page_reads_for_bw = None
            if ssd_reads_misses is not None or host_cache_hits is not None:
                page_reads_for_bw = float(ssd_reads_misses or 0.0) + float(host_cache_hits or 0.0)
            else:
                page_reads_for_bw = total_actual_page_reads
            bytes_read = (page_reads_for_bw or 0.0) * 4096.0
            bandwidth_gib_s = 0.0
            if search_time_ms > 0:
                bandwidth_gib_s = bytes_read / (search_time_ms / 1000.0) / (1024.0 ** 3)
            key = (batch_start, batch_end)
            batch = _ensure_batch(key)
            batch.update(
                {
                    "batch_start": batch_start,
                    "batch_end": batch_end,
                    "batch_queries": batch_queries,
                    "search_time_ms": search_time_ms,
                    "batch_total_time_with_idle_ms": total_time_with_idle_ms,
                    "batch_total_qps_with_idle": pending_qps.get(key),
                    "qps": current["qps"],
                    "idle_time_ms": current["idle_time_ms"] or 0.0,
                    "avg_io": current["avg_io"],
                    "avg_actual_page_reads": current["avg_actual_page_reads"],
                    "total_actual_page_reads": total_actual_page_reads,
                    "avg_skipped_exact_vertices": current["avg_skipped_exact_vertices"],
                    "total_skipped_exact_vertices": current["total_skipped_exact_vertices"],
                    "bandwidth_gib_s": bandwidth_gib_s,
                    "batch_recall": pending_recall.get(key),
                    "batch_total_recall": pending_total_recall.get(key),
                    "ssd_accesses": current["ssd_accesses"],
                    "ssd_reads_misses": ssd_reads_misses,
                    "host_cache_hits": host_cache_hits,
                    "hit_rate_pct": current["hit_rate_pct"],
                    "pages_evicted": current["pages_evicted"],
                    "total_pages_evicted": current["total_pages_evicted"],
                }
            )
            current = {
                "search_time_ms": None,
                "qps": None,
                "avg_io": None,
                "avg_actual_page_reads": None,
                "total_actual_page_reads": None,
                "avg_skipped_exact_vertices": None,
                "total_skipped_exact_vertices": None,
                "idle_time_ms": 0.0,
                "ssd_accesses": None,
                "ssd_reads_misses": None,
                "host_cache_hits": None,
                "hit_rate_pct": None,
                "pages_evicted": None,
                "total_pages_evicted": None,
            }
            continue

        match = patterns["overall_total_time"].search(line)
        if match:
            overall["overall_total_time_with_idle_ms"] = float(match.group(1))
            continue

        match = patterns["overall_total_qps"].search(line)
        if match:
            overall["overall_total_qps_with_idle"] = float(match.group(1))
            continue

        match = patterns["overall_total_recall"].search(line)
        if match:
            overall["overall_total_recall"] = float(match.group(1))
            continue

    total_actual_pages = sum(float(b["total_actual_page_reads"] or 0.0) for b in batches)
    total_ssd_reads_misses = sum(float(b["ssd_reads_misses"] or 0.0) for b in batches)
    total_host_cache_hits = sum(float(b["host_cache_hits"] or 0.0) for b in batches)
    total_search_time_ms = sum(float(b["search_time_ms"] or 0.0) for b in batches)
    avg_batch_qps = (
        sum(float(b["qps"] or 0.0) for b in batches) / len(batches)
        if batches
        else 0.0
    )
    overall["total_actual_page_reads"] = total_actual_pages
    overall["total_ssd_reads_misses"] = total_ssd_reads_misses
    overall["total_host_cache_hits"] = total_host_cache_hits
    overall["total_tier_page_reads"] = total_ssd_reads_misses + total_host_cache_hits
    overall["total_search_time_ms"] = total_search_time_ms
    overall["overall_avg_batch_qps"] = avg_batch_qps
    overall["overall_search_only_qps"] = (
        sum(int(b["batch_queries"]) for b in batches) / (total_search_time_ms / 1000.0)
        if total_search_time_ms > 0
        else 0.0
    )
    overall["overall_bandwidth_gib_s"] = (
        (total_ssd_reads_misses + total_host_cache_hits) * 4096.0 / (total_search_time_ms / 1000.0) / (1024.0 ** 3)
        if total_search_time_ms > 0
        else 0.0
    )
    return {"batches": batches, "overall": overall}


def write_tsv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def cmd_parse_standard(args):
    data = parse_standard_log(Path(args.log))
    data["log"] = args.log
    print(json.dumps(data, indent=2))


def cmd_parse_hotspot(args):
    parsed = parse_hotspot_log(Path(args.log))
    batches_path = Path(args.out_batches)
    overall_path = Path(args.out_overall)
    write_tsv(
        batches_path,
        parsed["batches"],
        [
            "batch_start",
            "batch_end",
            "batch_queries",
            "search_time_ms",
            "batch_total_time_with_idle_ms",
            "batch_total_qps_with_idle",
            "qps",
            "idle_time_ms",
            "avg_io",
            "avg_actual_page_reads",
            "total_actual_page_reads",
            "avg_skipped_exact_vertices",
            "total_skipped_exact_vertices",
            "bandwidth_gib_s",
            "batch_recall",
            "batch_total_recall",
            "ssd_accesses",
            "ssd_reads_misses",
            "host_cache_hits",
            "hit_rate_pct",
            "pages_evicted",
            "total_pages_evicted",
        ],
    )
    write_tsv(overall_path, [parsed["overall"]], list(parsed["overall"].keys()))
    print(json.dumps(parsed["overall"], indent=2))


def cmd_plot_ablation(args):
    rows = list(csv.DictReader(Path(args.summary_tsv).open(), delimiter="\t"))
    series = {}
    for row in rows:
        mode = row["mode"]
        series.setdefault(mode, {"recall": [], "qps": []})
        series[mode]["recall"].append(float(row["recall"]))
        series[mode]["qps"].append(float(row["qps"]))

    colors = {
        "NO_FILTER": "#4E79A7",
        "RATIO_0.3": "#F28E2B",
        "PREIO": "#E15759",
    }
    fig, ax = plt.subplots(figsize=(8, 6))
    for mode, values in series.items():
        ax.plot(
            values["recall"],
            values["qps"],
            marker="o",
            linewidth=2,
            label=mode,
            color=colors.get(mode, None),
        )
    ax.set_xlabel("Recall@10")
    ax.set_ylabel("QPS")
    ax.set_title(args.title)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    Path(args.png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.png, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("parse-standard")
    p.add_argument("--log", required=True)
    p.set_defaults(func=cmd_parse_standard)

    p = sub.add_parser("parse-hotspot")
    p.add_argument("--log", required=True)
    p.add_argument("--out-batches", required=True)
    p.add_argument("--out-overall", required=True)
    p.set_defaults(func=cmd_parse_hotspot)

    p = sub.add_parser("plot-ablation")
    p.add_argument("--summary-tsv", required=True)
    p.add_argument("--png", required=True)
    p.add_argument("--title", required=True)
    p.set_defaults(func=cmd_plot_ablation)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
