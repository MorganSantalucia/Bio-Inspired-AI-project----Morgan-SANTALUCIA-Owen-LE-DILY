import numpy as np
import pandas as pd
from scipy.signal import find_peaks


def detect_peaks(y, fs_y):
    y = (y - y.mean()) / y.std()
    if abs(y.min()) > y.max():
        y = -y
    prominence = (abs(y.min()) + y.max()) / 6.5
    peaks, properties = find_peaks(y, distance=int(0.308 * fs_y), prominence=prominence)
    return peaks / fs_y


def fetal_penalty(y, fs_y):
    peak_times = detect_peaks(y, fs_y)
    if len(peak_times) < 5:
        return 10.0
    rr = np.diff(peak_times)
    bpm = 60 / np.median(rr)
    rate = max(0, 110 - bpm, bpm - 180) / 20                           # fetal rate 110-180 bpm
    regularity = rr.std() / rr.mean()                                  # regular RR
    return rate + regularity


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


def evaluate_outputs(fetal_signals, qrs_windows_all, records, starts, fs):
    # F1 (15 ms and 50 ms) of the fetal signal chosen in every window: one row per record, one column per window
    f1_15, f1_50 = {}, {}
    for rec in records:
        f1_15[rec], f1_50[rec] = {}, {}
        for t0 in starts:
            peaks = detect_peaks(fetal_signals[rec][t0], fs)
            f1_15[rec][t0] = F1(qrs_windows_all[rec][t0], peaks)[2]
            f1_50[rec][t0] = F1(qrs_windows_all[rec][t0], peaks, size=0.05)[2]
    return pd.DataFrame(f1_15).T, pd.DataFrame(f1_50).T