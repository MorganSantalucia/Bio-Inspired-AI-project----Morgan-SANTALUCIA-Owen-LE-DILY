from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch, butter, sosfiltfilt, sosfreqz
from sklearn.decomposition import FastICA
from scipy.signal import find_peaks
import random
from pylab import *
import sys
import inspyred.ec.analysis
from inspyred import ec, benchmarks
from inspyred.ec import EvolutionaryComputation
from inspyred.ec import selectors, replacers, terminators
from inspyred import benchmarks
from pylab import *
from functools import reduce
from inspyred.ec.observers import *
from sklearn.metrics import mutual_info_score
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from feature_engine.encoding import RareLabelEncoder, OrdinalEncoder
from random import Random
import sklearn
from sklearn.utils.parallel import Parallel, delayed
import pickle
from IPython.display import display

# with open("windows_f.pkl", "rb") as f:
#     windows_f = pickle.load(f)

# with open("qrs_windows_all.pkl", "rb") as f:
#     qrs_windows_all = pickle.load(f)

# rec_es = "r07"
# t0_es = 0
# x_es = windows_f[rec_es][t0_es]
# annotations_es = qrs_windows_all[rec_es][t0_es]

def run_evolution_strategies(x_es, t0_es, rec_es, annotations_es,  pop_size=10, max_evaluations=2000, mutation_rate=0.5, show_plot=True, window_duration=15, fs=1000, seed=100):

    #### USEFUL FUNCTIONS 

    ### 1. Fitness function
    def mutual_information_objective(Y, k=5):
        Y = np.asarray(Y)
        # Parallelisation of the computations : all 6 pairwise mutual information computation are parallelized
        pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]

        def compute_mi(i, j):
            return mutual_info_regression(
                Y[i].reshape(-1, 1), 
                Y[j],
                n_neighbors=k,
                random_state=100
            )[0]

        results = sklearn.utils.parallel.Parallel(n_jobs=6, prefer="threads")(
            sklearn.utils.parallel.delayed(compute_mi)(i, j) for i, j in pairs
        )
        return sum(results)

    ### 2. Evaluation function
    def evaluate(W_list, args):
        X = args.get('X')
        W_array = np.asarray(W_list).reshape(-1, 4, 4)
        WX = W_array @ X
        fitness_list = [mutual_information_objective(W) for W in WX]
        return fitness_list

    ### 3. Random generator 
    def generate(random, args):
        return [random.uniform(-1, 1) for _ in range(16)] 
        # We use a list as the genotype of an individual. We convert it to a matrix only later in the evaluation.

    ### 4. Quality of solution 
    def F1(annotations, detected_peaks, size=0.015):
        annotations = np.array(annotations)
        detected_peaks = np.array(detected_peaks)
        TP = 0
        for real_beat in annotations:
            for detected_beat in detected_peaks:
                if real_beat - size < detected_beat < real_beat + size:
                    TP = TP + 1
        FP = 0
        for detected_beat in detected_peaks:
            if not np.any(np.abs(annotations - detected_beat) < size):
                FP = FP + 1
        FN = 0
        for real_beat in annotations:
            if not np.any(np.abs(detected_peaks - real_beat) < size):
                FN = FN + 1
        precision = TP / (TP + FP) if TP + FP > 0 else 0.0
        recall = TP / (TP + FN) if TP + FN > 0 else 0.0
        f1 = 2 * TP / (2 * TP + FP + FN) if TP + FP + FN > 0 else 0.0
        return precision, recall, f1 


    #### OPTIMISATION

    ### 1. ES Algorithm
    rand = Random()
    rand.seed(seed)
    es = ec.ES(rand)
    es.terminator = terminators.evaluation_termination
    final_pop = es.evolve(generator=generate,
                        evaluator=evaluate,
                        pop_size=pop_size,
                        maximize=False,
                        max_evaluations=max_evaluations,
                        mutation_rate=mutation_rate,
                        X = x_es,
                        )
    final_pop.sort(reverse=True)
    best_candidate = final_pop[0].candidate[:16]
    W_best = np.array(best_candidate).reshape(4, 4)
    Y_es = W_best@x_es 


    if (show_plot==True):
        n = int(window_duration * fs) 
        t = np.arange(n) / fs 
        fig, axes = plt.subplots(4, 1, figsize=(12, 7), sharex=True)
        for i, ax in enumerate(axes):
            ax.plot(t, Y_es[i], linewidth=0.5)
            ax.vlines(annotations_es, 0, 1, transform=ax.get_xaxis_transform(),
                    color="red", linewidth=0.6, alpha=0.4)
            ax.set_ylabel(f"$y_{i + 1}$")
            ax.grid(alpha=0.3)
        axes[0].set_title(f"{rec_es}, {t0_es}–{t0_es + window_duration} s: Evolution strategies outputs (red lines: annotated fetal QRS)")
        axes[-1].set_xlabel("Time in window (s)")
        axes[-1].set_xlim(0, window_duration)
        plt.tight_layout()
        plt.show()

    rows = []
    for i in range(4):
        for sign in (1, -1):
            peaks = find_peaks(sign * Y_es[i], distance=308, prominence=3)[0]
            precision, recall, f1 = F1(annotations_es, peaks / fs)
            rows.append({"output": f"y{i + 1}", "sign": sign, "detected": len(peaks),
                        "annotated": len(annotations_es),
                        "precision": precision, "recall": recall, "F1": f1})

    results_test = pd.DataFrame(rows).sort_values("F1", ascending=False)
    best = results_test.iloc[0]
    i_best, sign_best = int(best["output"][1:]) - 1, int(best["sign"])
    peaks_best = find_peaks(sign_best * Y_es[i_best], distance=308, prominence=3)[0]

    if (show_plot==True):
        display(results_test.round(2))
        fig, ax = plt.subplots(figsize=(12, 3))
        ax.plot(t, sign_best * Y_es[i_best], linewidth=0.5)
        ax.vlines(annotations_es, 0, 1, transform=ax.get_xaxis_transform(), color="red", linewidth=0.8, alpha=0.5)
        ax.vlines(peaks_best / fs, 0, 1, transform=ax.get_xaxis_transform(), color="green", linewidth=0.8, alpha=0.5)
        ax.set_title(f"{rec_es}, {t0_es}-{t0_es + window_duration} s: best output {best['output']} "
                    f"(sign {sign_best}), F1 = {best['F1']:.2f}. Red: annotated, green: detected")
        ax.set_xlabel("Time in window (s)")
        ax.set_xlim(0, window_duration)
        plt.tight_layout()
        plt.show()

    return {"W" : W_best, "Signal" : sign_best * Y_es[i_best], "Peaks" : peaks_best, "F1" : best['F1']}