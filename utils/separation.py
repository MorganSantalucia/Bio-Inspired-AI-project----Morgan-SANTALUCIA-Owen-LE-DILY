import time

import numpy as np
from sklearn.decomposition import FastICA

from .detection import fetal_penalty


def fastica_all(windows, records, starts, seed):
    # FastICA on every segment i.e. filtered window of 15s
    Y_all = {}       # Y_all[record][t0]: 4 x n matrix of ICA outputs
    n_iter = {}      # number of FastICA iterations
    run_time = {}    # computation time of FastICA (s)

    for rec in records:
        Y_all[rec], n_iter[rec], run_time[rec] = {}, {}, {}
        for t0 in starts:
            start_time = time.perf_counter()
            ica = FastICA(n_components=4, whiten="unit-variance", max_iter=1000, random_state=seed)
            Y_all[rec][t0] = ica.fit_transform(windows[rec][t0].T).T   # (samples, channels) in, 4 x n out
            run_time[rec][t0] = time.perf_counter() - start_time
            n_iter[rec][t0] = ica.n_iter_

    return Y_all, n_iter, run_time


def fetal_output(Y, fs):
    # Output of Y with the lowest fetal penalty (same choice as for the PSO)
    return Y[int(np.argmin([fetal_penalty(Y[i], fs) for i in range(Y.shape[0])]))]