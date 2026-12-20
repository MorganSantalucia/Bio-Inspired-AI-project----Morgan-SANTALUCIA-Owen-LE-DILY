from pathlib import Path

import pandas as pd


def load_data(data_dir):
    # All data are in the csv/ folder:
    # - rXX.csv: one file per record (XX = patient number), sampled at fs.
    #   Columns: t_s, Direct_1 (direct fetal scalp electrode), Abdomen_1 ... Abdomen_4
    # - qrs.csv: reference fetal QRS annotations of all records.
    #   Columns: record, sample, t_s
    # - channels.csv: metadata of each channel.
    #   Columns: record, channel, unit, fs, sensor_type, prefiltering,
    #            physical_min, physical_max, digital_min, digital_max
    data_dir = Path(data_dir)

    signals = {f.stem: pd.read_csv(f) for f in sorted(data_dir.glob("r*.csv"))}
    qrs = pd.read_csv(data_dir / "qrs.csv")
    channels = pd.read_csv(data_dir / "channels.csv")

    # Same sampling frequency (1 kHz) for every channel of every record
    fs = channels["fs"].iloc[0]

    return signals, qrs, channels, fs