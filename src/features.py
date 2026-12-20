"""Shared feature engineering for PharmaPredict.

A feature row for week t only uses sales from weeks BEFORE t, so there is no
temporal leakage, and the same function is used for training and for the
recursive multi-week forecast in the app.
"""
import numpy as np
import pandas as pd

LAGS = [1, 2, 3, 4]
FEATURES = (
    [f"lag{l}" for l in LAGS]
    + ["roll4", "roll8", "trend4", "woy_sin", "woy_cos", "month_sin", "month_cos"]
)


def make_row(history, week_start):
    """history: sequence of weekly sales BEFORE week_start (oldest -> newest)."""
    h = np.asarray(history, dtype=float)
    row = {f"lag{l}": h[-l] for l in LAGS}
    row["roll4"] = h[-4:].mean()
    row["roll8"] = h[-8:].mean()
    row["trend4"] = h[-4:].mean() - h[-8:-4].mean()
    woy = pd.Timestamp(week_start).isocalendar()[1]
    m = pd.Timestamp(week_start).month
    row["woy_sin"] = np.sin(2 * np.pi * woy / 52)
    row["woy_cos"] = np.cos(2 * np.pi * woy / 52)
    row["month_sin"] = np.sin(2 * np.pi * m / 12)
    row["month_cos"] = np.cos(2 * np.pi * m / 12)
    return row


def build_table(series):
    """series: pd.Series indexed by week start. Returns X, y (aligned)."""
    rows, idx = [], []
    vals = series.values
    for i in range(8, len(series)):
        rows.append(make_row(vals[:i], series.index[i]))
        idx.append(series.index[i])
    X = pd.DataFrame(rows, index=idx)[FEATURES]
    y = series.iloc[8:]
    return X, y
