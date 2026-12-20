import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch


def plot_raw_channels(signals, qrs, record, t_start, duration):
    # Raw channels of one record, with the reference fetal QRS annotations
    df = signals[record]
    window = df[(df["t_s"] >= t_start) & (df["t_s"] < t_start + duration)]
    qrs_window = qrs[
        (qrs["record"] == record)
        & (qrs["t_s"] >= t_start)
        & (qrs["t_s"] < t_start + duration)
    ]

    channel_names = list(df.columns[1:])   # Direct_1 + the 4 abdominal channels (t_s excluded)

    fig, axes = plt.subplots(len(channel_names), 1, figsize=(12, 9), sharex=True)
    for ax, ch in zip(axes, channel_names):
        ax.plot(window["t_s"], window[ch], linewidth=0.7)
        # Fetal QRS annotated by experts on Direct_1, drawn on every channel for comparison.
        ax.vlines(qrs_window["t_s"], 0, 1, transform=ax.get_xaxis_transform(),
                  color="red", linewidth=0.8, alpha=0.5)
        ax.set_ylabel(f"{ch}\n(µV)")

    axes[0].set_title(f"{record}, {t_start}–{t_start + duration} s (red lines: annotated fetal QRS)")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.show()


def plot_psd(X, qrs, record, t0_psd, window_duration, segment_duration, fs, abdominal_channels):
    # Power spectral density (PSD) of one 15 s window, channel by channel
    n = int(window_duration * fs)              # samples per window (fs is a float)
    k0 = int(t0_psd * fs)
    x_win = X[record][:, k0 : k0 + n]          # 4 x n
    nperseg = int(segment_duration * fs)

    # Fetal heart rate of this window, from the annotations: f_fetal = 1 / median RR interval
    qrs_rec = qrs[qrs["record"] == record]["t_s"].to_numpy()
    qrs_win = qrs_rec[(qrs_rec >= t0_psd) & (qrs_rec < t0_psd + window_duration)]
    f_fetal = 1 / np.median(np.diff(qrs_win))

    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(14, 4))

    for i, ch in enumerate(abdominal_channels):
        f, psd = welch(x_win[i], fs=fs, nperseg=nperseg)
        ax_full.semilogy(f, psd, linewidth=0.8, label=ch)
        ax_zoom.semilogy(f, psd, linewidth=0.8, label=ch)

    # Fetal fundamental and harmonics (a periodic heartbeat gives lines at k * f_fetal)
    for k in range(1, 3):
        ax_zoom.axvline(k * f_fetal, color="red", linestyle="--", linewidth=0.8,
                        label="fetal HR (annotations) and harmonic" if k == 1 else None)

    ax_full.set_xlim(0, 100)
    ax_full.set_title(f"{record}, {t0_psd}–{t0_psd + window_duration} s: 0–100 Hz")
    ax_zoom.set_xlim(0, 5)
    ax_zoom.set_title(f"Zoom 0–5 Hz (resolution {fs / nperseg:.2f} Hz)")
    for ax in (ax_full, ax_zoom):
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (µV²/Hz)")
        ax.grid(alpha=0.3)
    ax_zoom.legend(fontsize=8)
    plt.tight_layout()
    plt.show()

    print(f"Fetal heart rate in this window: {f_fetal:.2f} Hz = {60 * f_fetal:.0f} bpm")


def plot_filtered_channels(X, X_f, signals, qrs, record, t_start, duration, fs,
                           abdominal_channels, f_low, f_high):
    # Raw and filtered abdominal channels of one record, with the reference fetal QRS annotations
    k0, k1 = int(t_start * fs), int((t_start + duration) * fs)
    t = signals[record]["t_s"].to_numpy()[k0:k1]
    qrs_window = qrs[(qrs["record"] == record) & (qrs["t_s"] >= t_start) & (qrs["t_s"] < t_start + duration)]

    fig, axes = plt.subplots(len(abdominal_channels), 1, figsize=(12, 8), sharex=True)
    for i, (ax, ch) in enumerate(zip(axes, abdominal_channels)):
        ax.plot(t, X[record][i, k0:k1], linewidth=0.5, color="lightgray", label="raw")
        ax.plot(t, X_f[record][i, k0:k1], linewidth=0.7, color="tab:blue", label=f"filtered [{f_low}, {f_high}] Hz")
        ax.vlines(qrs_window["t_s"], 0, 1, transform=ax.get_xaxis_transform(),
                  color="red", linewidth=0.8, alpha=0.5)
        ax.set_ylabel(f"{ch}\n(µV)")

    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title(f"{record}, {t_start}–{t_start + duration} s: raw and filtered (red lines: annotated fetal QRS)")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.show()


def plot_maternal_subtraction(X_f, X_res, maternal_peaks, qrs, record, t_start, duration, fs, abdominal_channels):
    # Filtered abdominal channels before and after the maternal subtraction, for one record
    k0, k1 = int(t_start * fs), int((t_start + duration) * fs)
    t = np.arange(k0, k1) / fs
    mother = maternal_peaks[record][(maternal_peaks[record] >= k0) & (maternal_peaks[record] < k1)] / fs
    qrs_window = qrs[(qrs["record"] == record) & (qrs["t_s"] >= t_start) & (qrs["t_s"] < t_start + duration)]

    fig, axes = plt.subplots(len(abdominal_channels), 1, figsize=(12, 8), sharex=True)
    for i, (ax, ch) in enumerate(zip(axes, abdominal_channels)):
        ax.plot(t, X_f[record][i, k0:k1], linewidth=0.5, color="lightgray", label="filtered")
        ax.plot(t, X_res[record][i, k0:k1], linewidth=0.7, color="tab:blue", label="after maternal subtraction")
        ax.vlines(mother, 0, 1, transform=ax.get_xaxis_transform(),
                  color="green", linewidth=0.8, alpha=0.5, linestyle="--")
        ax.vlines(qrs_window["t_s"], 0, 1, transform=ax.get_xaxis_transform(),
                  color="red", linewidth=0.8, alpha=0.5)
        ax.set_ylabel(f"{ch}\n(µV)")

    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title(f"{record}, {t_start}–{t_start + duration} s: maternal subtraction "
                      "(green dashed: detected maternal beats, red: annotated fetal QRS)")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.show()


def plot_window_grid(windows_f, windows_res, qrs_windows_all, record, plot_starts, fs, window_duration, abdominal_channels):
    # Grid of windows of one record: one column per window, one row per abdominal channel
    n = int(window_duration * fs)
    t = np.arange(n) / fs                                  # local time in each window, from 0 to 15 s

    fig, axes = plt.subplots(len(abdominal_channels), len(plot_starts), figsize=(20, 9),
                             sharex=True, sharey="row", squeeze=False)

    for j, t0 in enumerate(plot_starts):
        for i, ch in enumerate(abdominal_channels):
            ax = axes[i, j]
            ax.plot(t, windows_f[record][t0][i], linewidth=0.5, color="lightgray", label="filtered")
            ax.plot(t, windows_res[record][t0][i], linewidth=0.5, color="tab:blue", label="after maternal subtraction")
            ax.vlines(qrs_windows_all[record][t0], 0, 1, transform=ax.get_xaxis_transform(),
                      color="red", linewidth=0.6, alpha=0.4)
            ax.grid(alpha=0.3)

            if i == 0:
                ax.set_title(f"{t0}–{t0 + window_duration} s")
            if j == 0:
                ax.set_ylabel(f"{ch}\n(µV)")
            if i == len(abdominal_channels) - 1:
                ax.set_xlabel("Time in window (s)")

    axes[0, -1].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{record}: 15 s windows (red lines: annotated fetal QRS)", fontsize=14)
    plt.tight_layout()
    plt.show()


def plot_detection(y, peak_times, annotations, fs, title):
    # One signal of a window: annotated fetal QRS (top) and detected peaks (bottom)
    t = np.arange(len(y)) / fs

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(t, y, linewidth=0.5)
    axes[0].vlines(annotations, 0, 1, transform=axes[0].get_xaxis_transform(), color="red", linewidth=0.8, alpha=0.5)
    axes[0].set_title(title + ": annotations")

    axes[1].plot(t, y, linewidth=0.5)
    axes[1].vlines(peak_times, 0, 1, transform=axes[1].get_xaxis_transform(), color="green", linewidth=0.8, alpha=0.5)
    axes[1].set_title(title + ": detected peaks")

    axes[-1].set_xlabel("Time in window (s)")
    axes[-1].set_xlim(0, len(y) / fs)
    plt.tight_layout()
    plt.show()