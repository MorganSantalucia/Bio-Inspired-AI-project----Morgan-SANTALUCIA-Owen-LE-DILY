"""
Analysis of the PSO tuning (results of pso_tuning.py).

Selection rule (decided BEFORE looking at the results):
- criterion = mean rank of the final fitness (rank 1 = lowest fitness), computed inside each
  optimisation problem (signal x record x window x seed), so that easy and hard windows weigh the same;
- only on raw and filtered signals: after maternal subtraction, W = identity already gives F1 = 0.98,
  so the subtracted signal says nothing about the PSO;
- the fitness is the only quantity the PSO sees (no annotations needed);
  F1 and alike only check that the chosen configuration is not worse on the task.

Outputs, in pso_tuning_results/:
- summary_<signal>.csv : one row per configuration (mean fitness rank, fitness, F1, alike), best first
- convergence.png|pdf  : convergence of the selected, default and worst configurations

Usage (from this folder): python pso_tuning_analysis.py
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).parent / "pso_tuning_results"
DEFAULT = "w0.7_c1.5-1.5_p10_star"                 # configuration used before the tuning
SELECTION_SIGNALS = ["raw", "filtered"]
ALL_SIGNALS = ["raw", "filtered", "subtracted"]
PROBLEM = ["signal", "record", "t0", "seed"]       # one optimisation problem


def summary(runs):
    table = runs.groupby("config")[["fitness_rank", "fitness", "f1_15", "f1_50", "alike"]].mean()
    return table.sort_values("fitness_rank")


def fig_convergence(histories, configs):
    # median over windows and seeds of the best fitness found so far
    grid = np.arange(10, 301, 10)
    fig, axes = plt.subplots(1, len(ALL_SIGNALS), figsize=(15, 4))
    for ax, sig in zip(axes, ALL_SIGNALS):
        for name, cfg in configs.items():
            curves = []
            for key, history in histories.items():
                if key[0] == cfg and key[1] == sig:
                    evals, best = np.array(history).T
                    idx = np.searchsorted(evals, grid, side="right") - 1
                    curves.append(np.where(idx >= 0, best[np.clip(idx, 0, None)], np.nan))
            ax.plot(grid, np.nanmedian(curves, axis=0), label=f"{name}: {cfg}")
        ax.set_title(sig)
        ax.set_xlabel("fitness evaluations")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("best fitness so far (median)")
    axes[0].legend(fontsize=8)
    fig.savefig(OUT_DIR / "convergence.png", dpi=150, bbox_inches="tight")
    fig.savefig(OUT_DIR / "convergence.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    runs = pd.read_csv(OUT_DIR / "runs.csv")
    with open(OUT_DIR / "histories.pkl", "rb") as f:
        histories = pickle.load(f)
    runs["fitness_rank"] = runs.groupby(PROBLEM)["fitness"].rank()   # 1 = lowest fitness

    for sig in ALL_SIGNALS:
        summary(runs[runs["signal"] == sig]).round(3).to_csv(OUT_DIR / f"summary_{sig}.csv")
    table = summary(runs[runs["signal"].isin(SELECTION_SIGNALS)])
    selected, worst = table.index[0], table.index[-1]

    print("Top 10 configurations (raw + filtered):")
    print(table.head(10).round(3).to_string())
    print(f"\nSelected: {selected}")
    print(f"Default: {DEFAULT}, rank {list(table.index).index(DEFAULT) + 1} / {len(table)}")
    print("\nSelected vs default, per signal:")
    for sig in ALL_SIGNALS:
        s = summary(runs[runs["signal"] == sig]).loc[[selected, DEFAULT], ["fitness", "f1_50", "alike"]]
        print(f"{sig}\n{s.round(3).to_string()}")

    fig_convergence(histories, {"selected": selected, "default": DEFAULT, "worst": worst})


if __name__ == "__main__":
    main()
