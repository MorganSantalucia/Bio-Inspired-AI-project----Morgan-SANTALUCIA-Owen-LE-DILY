"""
Final campaign: every method on the 90 test windows, for every signal type, number of channels and seed.

Methods: identity (no separation), FastICA, random search, PSO (tuned), ES, DE, GA.
Signals: raw, filtered, filtered + maternal subtraction. Channels: 4, 3, 2. Seeds: 42, 73, 28, 3, 7.
The windows t0 = 30 s and 165 s were used for the PSO tuning and are left out.
Every optimiser (and the random search) gets 300 fitness evaluations.

Results in final_campaign/:
- runs.csv: one row per run (fitness, F1, alike, heart rate, run time...)
- details/<condition>.pkl: W, convergence history and fetal penalties of every window
  (the outputs are not saved, they are rebuilt with Y = W @ standardise(window))

A condition whose details file already exists is skipped, so the campaign can be resumed.
"""

import os
import sys
import time
import pickle
from pathlib import Path
from random import Random
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.decomposition import FastICA

HERE = Path(__file__).parent
sys.path.append(str(HERE.parent))     # to import utils/ from the root of the repo

import utils.bioinspired as bioinspired
from utils.bioinspired import standardise, generator, fitness, run_pso, run_es, run_dea, run_ga
from utils.data import load_data
from utils.preprocessing import observation_matrices, bandpass_all, maternal_beats, subtract_mother
from utils.detection import detect_peaks, fetal_penalty, F1, alike


DATA_DIR = HERE.parent / "csv"
OUT_DIR = HERE / "final_campaign"

ABDOMINAL_CHANNELS = ["Abdomen_1", "Abdomen_2", "Abdomen_3", "Abdomen_4"]
WINDOW_DURATION = 15
TUNING_STARTS = [30, 165]
F_LOW, F_HIGH, FILTER_ORDER = 5, 40, 4

METHODS = ["identity", "fastica", "random", "pso", "es", "dea", "ga"]
SIGNAL_TYPES = ["raw", "filtered", "subtracted"]
CHANNEL_COUNTS = [4, 3, 2]
SEEDS = [42, 73, 28, 3, 7]

MAX_EVALUATIONS = 300
POP_SIZE = 10
PSO_ARGS = {"inertia": 0.55, "cognitive_rate": 1.5, "social_rate": 1.5}   # result of the PSO tuning

N_JOBS = max(1, (os.cpu_count() or 2) - 1)


def load_windows():
    signals, qrs, channels, fs = load_data(DATA_DIR)
    records, X = observation_matrices(signals, ABDOMINAL_CHANNELS)
    _, X_f = bandpass_all(X, records, fs, F_LOW, F_HIGH, FILTER_ORDER)
    maternal_peaks = {rec: maternal_beats(X_f[rec], fs) for rec in records}
    X_res = {rec: subtract_mother(X_f[rec], maternal_peaks[rec], fs) for rec in records}
    full = {"raw": X, "filtered": X_f, "subtracted": X_res}

    n = int(WINDOW_DURATION * fs)
    n_windows = X[records[0]].shape[1] // n
    starts = [k * WINDOW_DURATION for k in range(n_windows) if k * WINDOW_DURATION not in TUNING_STARTS]

    windows = {sig: {rec: {t0: full[sig][rec][:, int(t0 * fs): int(t0 * fs) + n] for t0 in starts} for rec in records}
               for sig in SIGNAL_TYPES}
    direct, annotations = {}, {}
    for rec in records:
        d = signals[rec]["Direct_1"].to_numpy()
        q = qrs.loc[qrs["record"] == rec, "t_s"].to_numpy()
        direct[rec] = {t0: d[int(t0 * fs): int(t0 * fs) + n] for t0 in starts}
        annotations[rec] = {t0: q[(q >= t0) & (q < t0 + WINDOW_DURATION)] - t0 for t0 in starts}
    return records, starts, windows, direct, annotations, fs


def history_observer(population, num_generations, num_evaluations, args):
    # replaces best_fitness_observer, which writes statistics.csv (parallel runs would share the file)
    best = min(ind.fitness for ind in population)
    previous = args["history"][-1][1] if args["history"] else np.inf
    args["history"].append((num_evaluations, min(best, previous)))


def run_fastica(x, seed):
    ica = FastICA(n_components=x.shape[0], whiten="unit-variance", max_iter=1000, random_state=seed)
    ica.fit_transform(x.T)
    return ica.components_ @ np.diag(x.std(axis=1)), {"n_iter": ica.n_iter_}


def random_search(xs, fs, seed):
    n = xs.shape[0]
    random, args = Random(seed), {"num_vars": n * n, "pop_init_range": [-1, 1]}
    best_W, best_fit, history = None, np.inf, []
    for k in range(1, MAX_EVALUATIONS + 1):
        W = np.reshape(generator(random, args), (n, n))
        fit = fitness(W, xs, fs)
        if fit < best_fit:
            best_W, best_fit = W, fit
        if k % POP_SIZE == 0:
            history.append((k, best_fit))
    return best_W, history


def run_method(method, x, fs, seed):
    # returns W (outputs: Y = W @ standardise(x)), the convergence history and extra info
    n = x.shape[0]
    xs = standardise(x)
    common = {"pop_size": POP_SIZE, "max_evaluations": MAX_EVALUATIONS}
    if method == "identity":
        return np.eye(n), [], {}
    if method == "fastica":
        W, extra = run_fastica(x, seed)
        return W, [], extra
    if method == "random":
        W, history = random_search(xs, fs, seed)
    elif method == "pso":
        W, _, history = run_pso(Random(seed), xs, fs, num_vars=n * n, pop_init_range=[-1, 1], **PSO_ARGS, **common)
    elif method == "es":
        W, _, history = run_es(Random(seed), xs, fs, **common)
    elif method == "dea":
        W, _, history = run_dea(Random(seed), xs, fs, **common)
    elif method == "ga":
        W, _, history = run_ga(Random(seed), xs, fs, **common)
    return W, history, {}


def condition_name(method, sig, n_ch, seed):
    return f"{method}_{sig}_{n_ch}ch_seed{seed}"


def run_condition(method, sig, n_ch, seed, windows_sig, direct, annotations, fs):
    bioinspired.best_fitness_observer = history_observer
    rows, details = [], {}
    for rec in windows_sig:
        for t0, x_full in windows_sig[rec].items():
            x = x_full[:n_ch]
            start = time.perf_counter()
            W, history, extra = run_method(method, x, fs, seed)
            run_time = time.perf_counter() - start

            Y = W @ standardise(x)
            penalties = [fetal_penalty(Y[i], fs) for i in range(n_ch)]
            chosen = int(np.argmin(penalties))          # same choice as fetal_output
            y = Y[chosen]
            peaks = detect_peaks(y, fs)
            ann = annotations[rec][t0]
            p15, r15, f15 = F1(ann, peaks)
            p50, r50, f50 = F1(ann, peaks, size=0.05)
            hr = 60 / np.median(np.diff(peaks)) if len(peaks) > 1 else np.nan
            hr_ref = 60 / np.median(np.diff(ann)) if len(ann) > 1 else np.nan

            rows.append({"method": method, "signal": sig, "n_channels": n_ch, "seed": seed, "record": rec, "t0": t0,
                         "fitness": fitness(W, standardise(x), fs), "fetal_penalty": penalties[chosen],
                         "chosen_output": chosen,
                         "f1_15": f15, "precision_15": p15, "recall_15": r15,
                         "f1_50": f50, "precision_50": p50, "recall_50": r50,
                         "alike": alike(y, direct[rec][t0], ann, fs),
                         "n_detected": len(peaks), "n_annotated": len(ann),
                         "hr_detected": hr, "hr_reference": hr_ref, "hr_error": abs(hr - hr_ref),
                         "n_evaluations": history[-1][0] if history else 0,
                         "fastica_n_iter": extra.get("n_iter", np.nan),
                         "run_time": run_time})
            details[(rec, t0)] = {"W": W, "history": history, "penalties": penalties}

    with open(OUT_DIR / "details" / f"{condition_name(method, sig, n_ch, seed)}.pkl", "wb") as f:
        pickle.dump(details, f)
    return rows


def main():
    (OUT_DIR / "details").mkdir(parents=True, exist_ok=True)
    runs_file = OUT_DIR / "runs.csv"

    records, starts, windows, direct, annotations, fs = load_windows()

    conditions = [(m, sig, n_ch, seed) for sig in SIGNAL_TYPES for n_ch in CHANNEL_COUNTS for seed in SEEDS for m in METHODS
                  if not (OUT_DIR / "details" / f"{condition_name(m, sig, n_ch, seed)}.pkl").exists()]
    print(f"{len(conditions)} conditions to run on {len(records) * len(starts)} windows, {N_JOBS} parallel jobs")

    # drop the rows of a condition that was interrupted (it is run again)
    if runs_file.exists():
        prev = pd.read_csv(runs_file)
        todo = {condition_name(*c) for c in conditions}
        names = [condition_name(*c) for c in zip(prev["method"], prev["signal"], prev["n_channels"], prev["seed"])]
        prev[[name not in todo for name in names]].to_csv(runs_file, index=False)

    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=N_JOBS) as pool:
        futures = {pool.submit(run_condition, m, sig, n_ch, seed, windows[sig], direct, annotations, fs): (m, sig, n_ch, seed)
                   for m, sig, n_ch, seed in conditions}
        for k, future in enumerate(as_completed(futures), 1):
            rows = pd.DataFrame(future.result())
            rows.to_csv(runs_file, mode="a", header=not runs_file.exists(), index=False)
            elapsed = (time.perf_counter() - start) / 60
            print(f"[{k}/{len(conditions)}] {condition_name(*futures[future])}: F1 = {rows['f1_50'].mean():.3f}, "
                  f"{elapsed:.1f} min")


if __name__ == "__main__":       # needed on Windows for the process pool
    main()
