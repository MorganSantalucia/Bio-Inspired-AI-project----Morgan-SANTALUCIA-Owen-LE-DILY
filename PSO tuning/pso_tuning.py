"""
PSO hyper-parameter tuning on the reserved tuning windows.

What it does
------------
1. Loads the data and builds the three kinds of signals used in the project
   (raw, band-pass filtered, filtered + maternal subtraction) with the repo modules.
2. Keeps only the TUNING windows (t0 = 30 s and 165 s of every record = 10 windows).
   These windows are reserved and are not used in the evaluation campaign.
3. Runs the PSO for every configuration of a full factorial grid
   (inertia x acceleration coefficients x swarm size x topology),
   on every tuning window, for every signal type and several seeds,
   always with the same budget of evaluations (300).
4. Saves one row per run in pso_tuning_results/runs.csv
   and the convergence curve of every run in pso_tuning_results/histories.pkl.

The analysis is in pso_tuning_analysis.py.
"""

import os
import sys
import time
import pickle
import itertools
from pathlib import Path
from random import Random

import numpy as np
import pandas as pd
import inspyred
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).parent
sys.path.append(str(HERE.parent))     # to import utils/ from the root of the repo

from utils.data import load_data
from utils.preprocessing import observation_matrices, bandpass_all, maternal_beats, subtract_mother
from utils.detection import detect_peaks, F1, alike
from utils.bioinspired import standardise, generator, evaluator
from utils.separation import fetal_output


# settings
DATA_DIR = HERE.parent / "csv"
OUT_DIR = HERE / "pso_tuning_results"

ABDOMINAL_CHANNELS = ["Abdomen_1", "Abdomen_2", "Abdomen_3", "Abdomen_4"]
WINDOW_DURATION = 15                      
TUNING_STARTS = [30, 165]                 # s, reserved windows (excluded from the evaluation to do not evaluate trained windows)
SIGNAL_TYPES = ["raw", "filtered", "subtracted"]
TUNING_SEEDS = [101, 102, 103]            
MAX_EVALUATIONS = 300                   

GRID = {
    "inertia": [0.4, 0.55, 0.7, 0.85],
    "rates": [(1.0, 1.0), (1.5, 1.5), (2.0, 2.0), (2.5, 0.5), (0.5, 2.5)],   
    "pop_size": [10, 20, 30, 50],
    "topology": ["star", "ring"],
}
NEIGHBORHOOD_SIZE = 3                    

# config of the notebook 
DEFAULT_CONFIG = {"inertia": 0.7, "cognitive_rate": 1.5, "social_rate": 1.5, "pop_size": 10, "topology": "star"}

N_JOBS = max(1, (os.cpu_count() or 2) - 1)   # parallel runs, aked Claude to use all but one CPU core


# tuning windows only
def tuning_windows():
    # Returns windows[signal][rec][t0] (4 x n), direct[rec][t0], annotations[rec][t0], fs
    signals, qrs, channels, fs = load_data(DATA_DIR)
    records, X = observation_matrices(signals, ABDOMINAL_CHANNELS)
    _, X_f = bandpass_all(X, records, fs, 5, 40, 4)
    maternal_peaks = {rec: maternal_beats(X_f[rec], fs) for rec in records}
    X_res = {rec: subtract_mother(X_f[rec], maternal_peaks[rec], fs) for rec in records}
    full = {"raw": X, "filtered": X_f, "subtracted": X_res}

    n = int(WINDOW_DURATION * fs)
    windows, direct, annotations = {}, {}, {}
    for sig in SIGNAL_TYPES:
        windows[sig] = {rec: {t0: full[sig][rec][:, int(t0 * fs): int(t0 * fs) + n] for t0 in TUNING_STARTS}
                        for rec in records}
    for rec in records:
        d = signals[rec]["Direct_1"].to_numpy()
        q = qrs.loc[qrs["record"] == rec, "t_s"].to_numpy()
        direct[rec] = {t0: d[int(t0 * fs): int(t0 * fs) + n] for t0 in TUNING_STARTS}
        annotations[rec] = {t0: q[(q >= t0) & (q < t0 + WINDOW_DURATION)] - t0 for t0 in TUNING_STARTS}
    return records, windows, direct, annotations, fs


# topologies
def best_so_far_observer(population, num_generations, num_evaluations, args):
    # Best fitness found so far (the PSO population moves, so we keep the running minimum).
    # No statistics.csv here: parallel runs would all write in the same file.
    best = min(ind.fitness for ind in population)
    previous = args["history"][-1][1] if args["history"] else np.inf
    args["history"].append((num_evaluations, min(best, previous)))

def run_pso_config(random, x, fs, inertia, cognitive_rate, social_rate, pop_size, topology, max_evaluations):
    n = x.shape[0]
    algorithm = inspyred.swarm.PSO(random)
    algorithm.topology = (inspyred.swarm.topologies.star_topology if topology == "star"
                          else inspyred.swarm.topologies.ring_topology)
    algorithm.terminator = inspyred.ec.terminators.evaluation_termination
    algorithm.observer = best_so_far_observer
    args = {"history": []}
    algorithm.evolve(generator=generator, evaluator=evaluator, bounder=inspyred.ec.Bounder(-1, 1),
                     maximize=False, x=x, fs_x=fs, num_vars=n * n, pop_init_range=[-1, 1],
                     pop_size=pop_size, num_selected=pop_size, max_evaluations=max_evaluations,
                     inertia=inertia, cognitive_rate=cognitive_rate, social_rate=social_rate,
                     neighborhood_size=NEIGHBORHOOD_SIZE, **args)
    best = max(algorithm.archive)                  # best personal position of the swarm
    return np.reshape(best.candidate, (n, n)), best.fitness, args["history"]

# one run = one configuration x one window x one signal type x one seed
def config_id(cfg):
    return (f"w{cfg['inertia']}_c{cfg['cognitive_rate']}-{cfg['social_rate']}"
            f"_p{cfg['pop_size']}_{cfg['topology']}")

def all_configs():
    configs = []
    for w, (c1, c2), p, topo in itertools.product(GRID["inertia"], GRID["rates"], GRID["pop_size"], GRID["topology"]):
        configs.append({"inertia": w, "cognitive_rate": c1, "social_rate": c2, "pop_size": p, "topology": topo})
    if DEFAULT_CONFIG not in configs:
        configs.append(dict(DEFAULT_CONFIG))
    return configs

def one_run(cfg, sig, rec, t0, seed, x_raw, direct, annotations, fs):
    x = standardise(x_raw)
    start = time.perf_counter()
    W, fit, history = run_pso_config(Random(seed), x, fs, max_evaluations=MAX_EVALUATIONS, **cfg)
    run_time = time.perf_counter() - start

    y = fetal_output(W @ x, fs)                   
    peaks = detect_peaks(y, fs)
    row = {"config": config_id(cfg), **cfg, "signal": sig, "record": rec, "t0": t0, "seed": seed,
           "fitness": fit, "f1_15": F1(annotations, peaks)[2], "f1_50": F1(annotations, peaks, size=0.05)[2],
           "alike": alike(y, direct, annotations, fs), "n_evaluations": history[-1][0], "run_time": run_time}
    return row, history


# full grid, resumable, saved by blocks
def main():
    OUT_DIR.mkdir(exist_ok=True)
    runs_file, hist_file = OUT_DIR / "runs.csv", OUT_DIR / "histories.pkl"

    records, windows, direct, annotations, fs = tuning_windows()
    configs = all_configs()

    done = set()
    histories = {}
    if runs_file.exists():
        prev = pd.read_csv(runs_file)
        done = set(zip(prev["config"], prev["signal"], prev["record"], prev["t0"], prev["seed"]))
        with open(hist_file, "rb") as f:
            histories = pickle.load(f)

    jobs = [(cfg, sig, rec, t0, seed)
            for cfg in configs for sig in SIGNAL_TYPES for rec in records for t0 in TUNING_STARTS for seed in TUNING_SEEDS
            if (config_id(cfg), sig, rec, t0, seed) not in done]
    total = len(configs) * len(SIGNAL_TYPES) * len(records) * len(TUNING_STARTS) * len(TUNING_SEEDS)
    print(f"{len(configs)} configurations, {total} runs in total, {len(jobs)} still to do, {N_JOBS} parallel jobs")

    block = 200                                   
    start = time.perf_counter()
    # Standard-library process pool (joblib fails with the Microsoft Store Python 3.13 on Windows)
    pool = ProcessPoolExecutor(max_workers=N_JOBS)
    for b in range(0, len(jobs), block):
        chunk = jobs[b: b + block]
        out = list(pool.map(one_run, *zip(*[(cfg, sig, rec, t0, seed, windows[sig][rec][t0], direct[rec][t0],
                                              annotations[rec][t0], fs) for cfg, sig, rec, t0, seed in chunk])))
        rows = [r for r, _ in out]
        for r, h in out:
            histories[(r["config"], r["signal"], r["record"], r["t0"], r["seed"])] = h
        pd.DataFrame(rows).to_csv(runs_file, mode="a", header=not runs_file.exists(), index=False)
        with open(hist_file, "wb") as f:
            pickle.dump(histories, f)
        elapsed = time.perf_counter() - start
        n_done = min(b + block, len(jobs))
        print(f"{n_done}/{len(jobs)} runs, {elapsed / 60:.1f} min, ~{elapsed / n_done * (len(jobs) - n_done) / 60:.0f} min left")
    pool.shutdown()


if __name__ == "__main__":  # for parallel runs 
    main()
