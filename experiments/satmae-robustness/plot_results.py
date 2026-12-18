#!/usr/bin/env python3
"""Render the robustness comparison figure from robustness_summary.csv.

Usage: python plot_results.py --summary results/robustness_summary.csv \
                               --out results/robustness_comparison.png

Uses only measured values already written by run_robustness_eval.py; it
does not recompute or invent any metric.
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_summary(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def group_color(name):
    if name == "baseline":
        return "#444444"
    if "visible_nir" in name:
        return "#1f77b4"
    if "red_edge" in name:
        return "#d62728"
    if "swir" in name:
        return "#2ca02c"
    return "#999999"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="results/robustness_summary.csv")
    parser.add_argument("--out", default="results/robustness_comparison.png")
    args = parser.parse_args()

    rows = load_summary(args.summary)
    names = [r["condition"] for r in rows]
    top1 = [float(r["top1_accuracy"]) for r in rows]
    top5 = [float(r["top5_accuracy"]) for r in rows]
    agreement = [float(r["agreement_with_baseline"]) * 100 for r in rows]
    colors = [group_color(n) for n in names]

    fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)

    x = range(len(names))
    ax = axes[0]
    ax.bar([i - 0.2 for i in x], top1, width=0.4, label="Top-1 accuracy", color=colors)
    ax.bar([i + 0.2 for i in x], top5, width=0.4, label="Top-5 accuracy",
           color=colors, alpha=0.55)
    ax.axhline(top1[0], color="black", linestyle="--", linewidth=0.8,
               label="Baseline top-1")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("SatMAE land-use classification under spectral band masking/corruption")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax2 = axes[1]
    ax2.bar(x, agreement, color=colors)
    ax2.axhline(100, color="black", linestyle="--", linewidth=0.8)
    ax2.set_ylabel("Prediction agreement\nwith baseline (%)")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
