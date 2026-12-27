"""
Analysis of the PSO tuning. Selection rule, chosen before looking at the results: lowest mean rank of
the fitness on the raw and filtered signals. The rank is computed inside each problem (one window, one
signal, one seed), so that easy and hard windows weigh the same. F1 and alike are only a check.
Saved in pso_tuning_results/: summary_<signal>.csv and the convergence figure.
"""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).parent / "pso_tuning_results"
SIGNALS = ["raw", "filtered", "subtracted"]
DEFAULT = "w0.7_c1.5-1.5_p10_star"                 # configuration used before the tuning


def summary(runs):
    # One row per configuration, best first
    return runs.groupby("config")[["fitness_rank", "fitness", "f1_15", "f1_50", "alike"]].mean().sort_values("fitness_rank")


def plot_convergence(histories, configs):
    # Best fitness found so far, median over the windows and the seeds
    evaluations = np.arange(10, 301, 10)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, signal in zip(axes, SIGNALS):
        for name, config in configs.items():
            curves = [pd.Series(dict(history)).reindex(evaluations, method="ffill")
                      for key, history in histories.items() if key[:2] == (config, signal)]
            ax.plot(evaluations, np.median(curves, axis=0), label=f"{name}: {config}")
        ax.set(title=signal, xlabel="fitness evaluations")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("best fitness so far (median)")
    axes[0].legend(fontsize=8)
    fig.savefig(OUT_DIR / "convergence.png", dpi=150, bbox_inches="tight")
    fig.savefig(OUT_DIR / "convergence.pdf", bbox_inches="tight")


if __name__ == "__main__":
    runs = pd.read_csv(OUT_DIR / "runs.csv")
    histories = pickle.loads((OUT_DIR / "histories.pkl").read_bytes())
    runs["fitness_rank"] = runs.groupby(["signal", "record", "t0", "seed"])["fitness"].rank()     # 1 = lowest

    for signal in SIGNALS:
        summary(runs[runs["signal"] == signal]).round(3).to_csv(OUT_DIR / f"summary_{signal}.csv")

    ranking = summary(runs[runs["signal"] != "subtracted"])
    print(ranking.head(10).round(3).to_string())
    print(f"\nSelected: {ranking.index[0]}")
    print(f"Default: {DEFAULT}, rank {ranking.index.get_loc(DEFAULT) + 1} / {len(ranking)}")
    plot_convergence(histories, {"selected": ranking.index[0], "default": DEFAULT, "worst": ranking.index[-1]})
