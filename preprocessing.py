import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks

def observation_matrices(signals, abdominal_channels):
    records = list(signals)                    # ['r01', 'r04', 'r07', 'r08', 'r10']

    # Observation matrices: {record: 4 x N}, X["r01"] is X01
    X = {rec: signals[rec][abdominal_channels].to_numpy().T for rec in records}

    return records, X


def bandpass_all(X, records, fs, f_low, f_high, filter_order):
    # Band-pass filtering of the whole record (before cutting into windows)
    bandpass_filter = butter(filter_order, [f_low, f_high], btype="band", fs=fs, output="sos")

    # Filter the whole record first, then cut it
    X_f = {rec: sosfiltfilt(bandpass_filter, X[rec], axis=1) for rec in records}               # filter each channel (row)

    return bandpass_filter, X_f


def maternal_beats(X, fs):
    # Maternal R peaks of one record, from the channel where the mother is the most regular
    best_peaks, best_cv = None, np.inf
    for i in range(X.shape[0]):
        envelope = np.abs(X[i])
        peaks, _ = find_peaks(envelope, distance=int(0.45 * fs), height=0.4 * np.percentile(envelope, 99.5))
        rr = np.diff(peaks) / fs
        bpm, cv = 60 / np.median(rr), rr.std() / rr.mean()
        if 55 <= bpm <= 105 and cv < best_cv:
            best_peaks, best_cv = peaks, cv
    return best_peaks


# Maternal subtraction: median template of the neighbouring maternal beats, scaled and subtracted beat by beat
def subtract_mother(X, maternal_peaks, fs, before=0.25, after=0.45, n_template=25):
    n_before, n_after = int(before * fs), int(after * fs)
    maternal_peaks = maternal_peaks[(maternal_peaks >= n_before) & (maternal_peaks + n_after < X.shape[1])]
    X_res = X.copy()
    for i in range(X.shape[0]):
        beats = np.array([X[i, p - n_before:p + n_after] for p in maternal_peaks])   # one beat per row
        for j, p in enumerate(maternal_peaks):
            neighbours = beats[max(0, j - n_template // 2): j + n_template // 2 + 1]
            template = np.median(neighbours, axis=0)
            amplitude = beats[j] @ template / (template @ template)
            X_res[i, p - n_before:p + n_after] -= amplitude * template
    return X_res


# def cut_windows(X, records, n, starts):
#     # Cut every record into consecutive windows: windows[record][t0] is a 4 x n matrix
#     windows = {
#         rec: {t0: X[rec][:, k * n : (k + 1) * n] for k, t0 in enumerate(starts)}
#         for rec in records
#     }
#     return windows

def cut_windows(X, records, n, starts, fs=1000):
    # Cut every record into windows starting at t0 (s): windows[record][t0] is a channels x n matrix (windows may overlap)
    windows = {
        rec: {t0: X[rec][:, int(round(t0 * fs)) : int(round(t0 * fs)) + n] for t0 in starts}
        for rec in records
    }
    return windows


def qrs_in_windows(qrs, records, starts, window_duration):
    # Annotated fetal QRS of each window, in seconds from the window start
    qrs_windows_all = {}
    for rec in records:
        qrs_rec = qrs.loc[qrs["record"] == rec, "t_s"].to_numpy()
        qrs_windows_all[rec] = {
            t0: qrs_rec[(qrs_rec >= t0) & (qrs_rec < t0 + window_duration)] - t0 for t0 in starts
        }
    return qrs_windows_all