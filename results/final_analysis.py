"""
Analysis of the final campaign: tables and bar plots of the F1 (15 and 50 ms) and alike,
and convergence curves of the search methods. Everything is saved in final_analysis/.
"""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).parent / "final_campaign"
OUT_DIR = Path(__file__).parent / "final_analysis"

METHODS = {"identity": "Identity", "fastica": "FastICA", "random": "Random",
           "pso": "PSO", "es": "ES", "dea": "DE", "ga": "GA"}
SIGNALS = ["raw", "filtered", "subtracted"]
CHANNELS = [4, 3, 2]
METRICS = {"f1_50": "F1 (50 ms)", "f1_15": "F1 (15 ms)", "alike": "alike"}


def save(fig, name):
    fig.savefig(OUT_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def mean_and_std(runs, metric):
    # Mean over the 90 windows for each seed, then mean and std over the 5 seeds
    per_seed = runs.groupby(["signal", "n_channels", "seed", "method"])[metric].mean().unstack()[list(METHODS)]
    seeds = per_seed.groupby(["signal", "n_channels"])
    return seeds.mean().loc[SIGNALS], seeds.std().loc[SIGNALS]


def plot_metric(mean, std, metric):
    # One panel per signal, one group of bars per number of channels
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, signal in zip(axes, SIGNALS):
        mean.loc[signal].loc[CHANNELS].plot.bar(ax=ax, yerr=std.loc[signal].loc[CHANNELS], width=0.8, rot=0,
                                                legend=False, title=signal, xlabel="", ylabel=METRICS[metric])
        ax.set_xticklabels([f"{n} channels" for n in CHANNELS])
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(METHODS.values(), fontsize=8, ncol=2)
    save(fig, metric)


def plot_convergence(n_channels):
    # Best fitness found so far, median over the windows and the seeds
    evaluations = np.arange(10, 301, 10)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, signal in zip(axes, SIGNALS):
        for method in ["random", "pso", "es", "dea", "ga"]:
            curves = []
            for file in (RESULTS_DIR / "details").glob(f"{method}_{signal}_{n_channels}ch_seed*.pkl"):
                for run in pickle.loads(file.read_bytes()).values():
                    n_evals, best = np.array(run["history"]).T
                    curves.append(best[np.searchsorted(n_evals, evaluations, side="right") - 1])
            ax.plot(evaluations, np.median(curves, axis=0), label=METHODS[method])
        ax.set(title=f"{signal}, {n_channels} channels", xlabel="fitness evaluations")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("best fitness so far (median)")
    axes[0].legend()
    save(fig, f"convergence_{n_channels}ch")


if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    runs = pd.read_csv(RESULTS_DIR / "runs.csv")
    for metric in METRICS:
        mean, std = mean_and_std(runs, metric)
        (mean.round(3).astype(str) + " ± " + std.round(3).astype(str)).to_csv(OUT_DIR / f"table_{metric}.csv")
        plot_metric(mean, std, metric)
        print(f"\n{METRICS[metric]}\n{mean.round(3).to_string()}")
    for n_channels in CHANNELS:
        plot_convergence(n_channels)
