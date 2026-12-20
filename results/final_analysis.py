"""
Analysis of the final campaign (results of final_campaign.py).

For every condition (signal type x number of channels) and every method:
- mean F1 (15 and 50 ms) and mean alike over the 90 test windows,
  +/- standard deviation over the 5 seeds;
- convergence curves of the optimisers, for 4, 3 and 2 channels (best fitness found vs number of evaluations).

Outputs, in final_analysis/ (next to this file): table_<metric>.csv and figures (png + pdf).
Usage: python final_analysis.py
"""

import glob
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).parent / "final_campaign"
OUT_DIR = Path(__file__).parent / "final_analysis"

METHODS = ["identity", "fastica", "random", "pso", "es", "dea", "ga"]
OPTIMISERS = ["random", "pso", "es", "dea", "ga"]
SIGNALS = ["raw", "filtered", "subtracted"]
CHANNELS = [4, 3, 2]
METRICS = {"f1_50": "F1 (50 ms)", "f1_15": "F1 (15 ms)", "alike": "alike"}
LABELS = {"identity": "Identity", "fastica": "FastICA", "random": "Random",
          "pso": "PSO", "es": "ES", "dea": "DE", "ga": "GA"}


def save(fig, name):
    fig.savefig(OUT_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def table(runs, metric):
    # mean over the windows for each seed, then mean and std over the seeds
    per_seed = runs.groupby(["signal", "n_channels", "method", "seed"])[metric].mean()
    mean = per_seed.groupby(["signal", "n_channels", "method"]).mean().unstack("method")[METHODS].loc[SIGNALS]
    std = per_seed.groupby(["signal", "n_channels", "method"]).std().unstack("method")[METHODS].loc[SIGNALS]
    mean.round(3).astype(str).add(" ± ").add(std.round(3).astype(str)).to_csv(OUT_DIR / f"table_{metric}.csv")
    return mean, std


def fig_metric(mean, std, metric):
    # one panel per signal type, grouped bars: channels on the x axis, one bar per method
    fig, axes = plt.subplots(1, len(SIGNALS), figsize=(15, 4), sharey=True)
    width = 0.8 / len(METHODS)
    for ax, sig in zip(axes, SIGNALS):
        for k, m in enumerate(METHODS):
            x = np.arange(len(CHANNELS)) + (k - len(METHODS) / 2 + 0.5) * width
            ax.bar(x, mean.loc[sig][m].loc[CHANNELS], width, yerr=std.loc[sig][m].loc[CHANNELS], label=LABELS[m])
        ax.set_xticks(range(len(CHANNELS)), [f"{c} channels" for c in CHANNELS])
        ax.set_title(sig)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel(METRICS[metric])
    axes[0].legend(fontsize=8, ncol=2)
    save(fig, metric)


def fig_convergence(n_channels=4):
    # median over windows and seeds of the best fitness found so far
    grid = np.arange(10, 301, 10)
    fig, axes = plt.subplots(1, len(SIGNALS), figsize=(15, 4))
    for ax, sig in zip(axes, SIGNALS):
        for m in OPTIMISERS:
            curves = []
            for file in glob.glob(str(RESULTS_DIR / "details" / f"{m}_{sig}_{n_channels}ch_seed*.pkl")):
                with open(file, "rb") as f:
                    for run in pickle.load(f).values():
                        evals, best = np.array(run["history"]).T
                        idx = np.searchsorted(evals, grid, side="right") - 1
                        curves.append(np.where(idx >= 0, best[np.clip(idx, 0, None)], np.nan))
            ax.plot(grid, np.nanmedian(curves, axis=0), label=LABELS[m])
        ax.set_title(f"{sig}, {n_channels} channels")
        ax.set_xlabel("fitness evaluations")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("best fitness so far (median)")
    axes[0].legend()
    save(fig, f"convergence_{n_channels}ch")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(RESULTS_DIR / "runs.csv")
    for metric in METRICS:
        mean, std = table(runs, metric)
        fig_metric(mean, std, metric)
        print(f"\nMean {metric} over the test windows (rows: signal, channels):")
        print(mean.round(3).to_string())
    for n_channels in CHANNELS:
        fig_convergence(n_channels)


if __name__ == "__main__":
    main()
