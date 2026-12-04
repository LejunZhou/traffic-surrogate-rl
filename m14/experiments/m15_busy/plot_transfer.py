"""Plot three-lane policy transfer against pass-through from the verified paired results."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

METHODS = {
    "deeponet": "DeepONet",
    "gru_direct": "GRU-direct",
    "mlp": "MLP",
    "fno": "FNO",
    "ctm_calibrated": "Calibrated CTM",
    "ctm_residual": "Hybrid CTM",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    comparisons = json.loads(args.results.read_text())["paired_reductions"]
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.5), layout="constrained", sharex=True, sharey=True)
    positions = np.arange(len(METHODS))
    for ax, split, title in zip(axes, ("test", "ood"), ("ID · 30 profiles", "OOD · 12 profiles")):
        ax.axvline(0, color="#536473", linestyle="--", linewidth=0.9, zorder=1)
        for i, method in enumerate(METHODS):
            row = comparisons[f"{method}_vs_u=1.0"][split]
            low, high = row["profile_cluster_ci95_pct"]
            color = "#086966" if method == "deeponet" else "#335581"
            ax.plot([low, high], [i, i], color=color, linewidth=2)
            ax.scatter(row["reduction_pct"], i, s=29, color=color, zorder=3)
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="x", color="#dce2e5", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#b1bbbf")
        ax.tick_params(axis="both", length=0, pad=5)
    axes[0].set_yticks(positions, list(METHODS.values()))
    axes[0].set_ylim(len(METHODS) - 0.5, -0.5)
    axes[0].margins(x=0.12)
    fig.supxlabel("Reduction in total time spent versus an open meter (%)", fontsize=10)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
