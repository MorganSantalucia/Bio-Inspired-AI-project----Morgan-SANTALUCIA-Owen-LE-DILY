"""
Final campaign: 7 methods x 3 signals x 4, 3 or 2 channels x 5 seeds, on the 90 test windows.
Saved in final_campaign/: one row per run in runs.csv (fitness, F1 at 15 and 50 ms, alike),
and the convergence of the search methods in details/. These files are read by final_analysis.py.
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
OUT_DIR = HERE / "final_campaign"
sys.path.append(str(HERE.parent))     # to import utils/

from utils.bioinspired import standardise, generator, fitness, run_pso, run_es, run_dea, run_ga
from utils.data import load_data
from utils.detection import evaluate_outputs
from utils.preprocessing import (observation_matrices, bandpass_all, maternal_beats, subtract_mother, cut_windows, qrs_in_windows)
from utils.separation import fastica_all, fetal_output

# What we compare
METHODS = ["identity", "fastica", "random", "pso", "es", "dea", "ga"]
SIGNALS = ["raw", "filtered", "subtracted"]
CHANNELS = [4, 3, 2]
SEEDS = [42, 73, 28, 3, 7]

# Same budget for every search method
BUDGET = {"pop_size": 10, "max_evaluations": 300}
PSO_ARGS = {"inertia": 0.55, "cognitive_rate": 1.5, "social_rate": 1.5}     # result of the PSO tuning

# Windows of 15 s, without the two used for the tuning (30 s and 165 s)
DURATION = 15
STARTS = [t0 for t0 in range(0, 300, DURATION) if t0 not in (30, 165)]

# Data: the three versions of the signals, cut into windows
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


def separate(method, x, seed):
    # Outputs Y = W x of one window, and history = [(number of evaluations, best fitness so far), ...]
    n, x, random = len(x), standardise(x), Random(seed)
    search_space = {"num_vars": n * n, "pop_init_range": [-1, 1]}
    if method == "identity":
        return x, []
    if method == "random":
        candidates = [generator(random, search_space).reshape(n, n) for _ in range(BUDGET["max_evaluations"])]
        scores = [fitness(W, x, fs) for W in candidates]
        W, history = candidates[np.argmin(scores)], enumerate(scores, 1)
    elif method == "pso":
        W, _, history = run_pso(random, x, fs, **search_space, **PSO_ARGS, **BUDGET)
    else:
        run = {"es": run_es, "dea": run_dea, "ga": run_ga}[method]
        W, _, history = run(random, x, fs, **BUDGET)
    evaluations, scores = zip(*history)
    return W @ x, list(zip(evaluations, np.minimum.accumulate(scores)))


def run_condition(method, signal, n_channels, seed):
    # One method on the 90 windows, for one signal, one number of channels and one seed
    x = {rec: {t0: windows[signal][rec][t0][:n_channels] for t0 in STARTS} for rec in records}
    if method == "fastica":
        Y, _, _ = fastica_all(x, records, STARTS, seed)
    else:
        Y, details = {rec: {} for rec in records}, {}
        for rec, t0 in product(records, STARTS):
            Y[rec][t0], history = separate(method, x[rec][t0], seed)
            details[rec, t0] = {"history": history}
        if method != "identity":
            with open(OUT_DIR / "details" / f"{method}_{signal}_{n_channels}ch_seed{seed}.pkl", "wb") as f:
                pickle.dump(details, f)

    fetal = {rec: {t0: fetal_output(Y[rec][t0], fs) for t0 in STARTS} for rec in records}
    f1_15, f1_50, alike = evaluate_outputs(fetal, annotations, direct, records, STARTS, fs)
    runs = pd.DataFrame({"f1_15": f1_15.stack(), "f1_50": f1_50.stack(), "alike": alike.stack()})
    runs["fitness"] = [fitness(np.eye(n_channels), Y[rec][t0], fs) for rec, t0 in runs.index]
    runs = runs.rename_axis(["record", "t0"]).reset_index()
    return runs.assign(method=method, signal=signal, n_channels=n_channels, seed=seed)


if __name__ == "__main__":
    (OUT_DIR / "details").mkdir(parents=True, exist_ok=True)
    conditions = list(product(METHODS, SIGNALS, CHANNELS, SEEDS))
    with ProcessPoolExecutor() as pool:                      # one condition per CPU core at a time (Claude)
        runs = pd.concat(pool.map(run_condition, *zip(*conditions)))
    runs.to_csv(OUT_DIR / "runs.csv", index=False)
    print(runs.groupby(["signal", "n_channels", "method"])[["f1_15", "f1_50", "alike"]].mean().round(3).to_string())
