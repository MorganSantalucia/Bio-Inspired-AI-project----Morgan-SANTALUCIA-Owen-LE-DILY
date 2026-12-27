"""
PSO tuning: 160 configurations x 3 signals x 3 seeds, on the 10 windows kept for the tuning.
Saved in pso_tuning_results/: one row per run in runs.csv (fitness, F1 at 15 and 50 ms, alike),
and the convergence of every run in histories.pkl. These files are read by pso_tuning_analysis.py.
"""

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OUT_DIR = HERE / "pso_tuning_results"
sys.path.append(str(HERE.parent))     # to import utils/

from utils.bioinspired import standardise, run_pso
from utils.data import load_data
from utils.detection import evaluate_outputs
from utils.preprocessing import (observation_matrices, bandpass_all, maternal_beats, subtract_mother, cut_windows, qrs_in_windows)
from utils.separation import fetal_output

# Grid of parameters
INERTIAS = [0.4, 0.55, 0.7, 0.85]
RATES = [(1.0, 1.0), (1.5, 1.5), (2.0, 2.0), (2.5, 0.5), (0.5, 2.5)]     # (cognitive, social)
POP_SIZES = [10, 20, 30, 50]          # divisors of 300, to use exactly the same budget
TOPOLOGIES = ["star", "ring"]
MAX_EVALUATIONS = 300

SIGNALS = ["raw", "filtered", "subtracted"]
SEEDS = [101, 102, 103]

# Windows of 15 s, not used in the final campaign
DURATION = 15
STARTS = [30, 165]

# Data: the three versions of the signals, cut into windows (same as the final campaign)
signals, qrs, _, fs = load_data(HERE.parent / "csv")
fs = int(fs)                          # 1000 Hz
records, raw = observation_matrices(signals, ["Abdomen_1", "Abdomen_2", "Abdomen_3", "Abdomen_4"])
_, filtered = bandpass_all(raw, records, fs, 5, 40, 4)
subtracted = {rec: subtract_mother(filtered[rec], maternal_beats(filtered[rec], fs), fs) for rec in records}

windows = {name: cut_windows(X, records, DURATION * fs, STARTS)
           for name, X in zip(SIGNALS, [raw, filtered, subtracted])}

# Reference, only used for the evaluation: direct fetal ECG and annotated beats
direct = {rec: {t0: signals[rec]["Direct_1"].to_numpy()[t0 * fs:(t0 + DURATION) * fs] for t0 in STARTS}
          for rec in records}
annotations = qrs_in_windows(qrs, records, STARTS, DURATION)


def run_condition(inertia, rates, pop_size, topology, signal, seed):
    # One configuration on the 10 windows, for one signal and one seed
    config = f"w{inertia}_c{rates[0]}-{rates[1]}_p{pop_size}_{topology}"
    fetal, histories = {rec: {} for rec in records}, {}
    for rec, t0 in product(records, STARTS):
        x = standardise(windows[signal][rec][t0])
        W, _, history = run_pso(Random(seed), x, fs, num_vars=len(x) ** 2, pop_init_range=[-1, 1],
                                inertia=inertia, cognitive_rate=rates[0], social_rate=rates[1], pop_size=pop_size,
                                topology=topology, neighborhood_size=3, max_evaluations=MAX_EVALUATIONS)
        fetal[rec][t0] = fetal_output(W @ x, fs)
        evaluations, scores = zip(*history)                  # keep the best fitness found so far
        histories[config, signal, rec, t0, seed] = list(zip(evaluations, np.minimum.accumulate(scores)))

    f1_15, f1_50, alike = evaluate_outputs(fetal, annotations, direct, records, STARTS, fs)
    runs = pd.DataFrame({"f1_15": f1_15.stack(), "f1_50": f1_50.stack(), "alike": alike.stack()})
    runs["fitness"] = [histories[config, signal, rec, t0, seed][-1][1] for rec, t0 in runs.index]
    runs = runs.rename_axis(["record", "t0"]).reset_index()
    return runs.assign(config=config, signal=signal, seed=seed), histories


if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    conditions = list(product(INERTIAS, RATES, POP_SIZES, TOPOLOGIES, SIGNALS, SEEDS))
    with ProcessPoolExecutor() as pool:                      # one condition per CPU core at a time
        runs, histories = zip(*pool.map(run_condition, *zip(*conditions)))
    pd.concat(runs).to_csv(OUT_DIR / "runs.csv", index=False)
    with open(OUT_DIR / "histories.pkl", "wb") as f:
        pickle.dump({key: history for h in histories for key, history in h.items()}, f)
