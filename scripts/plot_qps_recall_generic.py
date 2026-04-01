#!/usr/bin/env python3

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--output-prefix", default="qps_recall")
    args = parser.parse_args()

    root = Path(args.root)
    rows = []
    for summary in sorted(root.glob("*/summary.tsv")):
        df = pd.read_csv(summary, sep="\t")
        rows.append(df)
    if not rows:
        raise SystemExit(f"no summary.tsv found under {root}")

    all_df = pd.concat(rows, ignore_index=True)
    all_df.to_csv(root / f"{args.output_prefix}.tsv", sep="\t", index=False)

    plt.figure(figsize=(10, 7))
    for mode, mode_df in all_df.groupby("mode"):
        mode_df = mode_df.sort_values("recall")
        plt.plot(mode_df["recall"], mode_df["qps"], marker="o", label=mode)

    plt.xlabel("Recall")
    plt.ylabel("QPS")
    plt.title(args.title)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(root / f"{args.output_prefix}.png", dpi=200)


if __name__ == "__main__":
    main()
