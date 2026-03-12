"""
features.py — sliding-window feature engineering for incident prediction.

Labeling (direct multi-step strategy, t = last observed step):
    y[t] = 1  if any anomaly occurs in (t, t+H]
    y[t] = 0  otherwise

Feature groups computed over the W-length window for each series:
    lag values    : crash_rate__lag_{1,2,3,6,12,24}
    rolling 6h    : mean, std, min, max
    rolling 24h   : mean, std, min, max
    rate of change: diff_1, pct_change_1 (percentage change at lag 1)
    z-score       : (current − 24h mean) / 24h std
    spike count   : values in last 24h exceeding window 90th percentile
    trend         : linear slope over last 6h
"""

import numpy as np
import pandas as pd


LAG_POSITIONS = [1, 2, 3, 6, 12, 24]


def _per_series_features(series: np.ndarray, col_name: str) -> dict:
    features = {}
    W = len(series)

    for lag in LAG_POSITIONS:
        if lag <= W:
            features[f"{col_name}__lag_{lag}"] = series[-lag]

    w6 = min(6, W)
    window6 = series[-w6:]
    features[f"{col_name}__mean_6h"] = window6.mean()
    features[f"{col_name}__std_6h"]  = window6.std() if len(window6) > 1 else 0.0
    features[f"{col_name}__min_6h"]  = window6.min()
    features[f"{col_name}__max_6h"]  = window6.max()

    w24 = min(24, W)
    window24 = series[-w24:]
    features[f"{col_name}__mean_24h"] = window24.mean()
    features[f"{col_name}__std_24h"]  = window24.std() if len(window24) > 1 else 0.0
    features[f"{col_name}__min_24h"]  = window24.min()
    features[f"{col_name}__max_24h"]  = window24.max()

    features[f"{col_name}__diff_1"] = series[-1] - series[-2] if W >= 2 else 0.0
    if W >= 2 and series[-2] != 0:
        features[f"{col_name}__pct_change_1"] = (series[-1] - series[-2]) / abs(series[-2])
    else:
        features[f"{col_name}__pct_change_1"] = 0.0

    # z-score: how far the current value sits from the 24h baseline
    mean24 = features[f"{col_name}__mean_24h"]
    std24  = features[f"{col_name}__std_24h"]
    features[f"{col_name}__zscore"] = (series[-1] - mean24) / (std24 + 1e-8)

    # spike count: number of values in the last 24h above the window's 90th percentile
    p90 = np.percentile(series, 90)
    features[f"{col_name}__spike_count_24h"] = int((window24 > p90).sum()) if p90 > series.min() else 0

    # positive slope = rising crash rate over the last 6h
    features[f"{col_name}__trend_6h"] = np.polyfit(np.arange(w6), window6, 1)[0] if w6 >= 2 else 0.0

    return features


def build_windows(
    features_df: pd.DataFrame,
    labels: pd.Series,
    W: int = 24,
    H: int = 6,
) -> tuple[pd.DataFrame, np.ndarray, pd.DatetimeIndex]:
    """Build the sliding-window dataset for a single series.

    Returns X (n_windows, n_features), y (n_windows,), timestamps (n_windows,)
    """
    values    = features_df.values
    label_arr = labels.values
    col_names = features_df.columns.tolist()
    T = len(values)

    rows, ys, ts = [], [], []
    for t in range(W - 1, T - H - 1):
        window = values[t - W + 1 : t + 1]
        features = {}
        z_scores = []
        for i, col in enumerate(col_names):
            s_feats = _per_series_features(window[:, i], col)
            features.update(s_feats)
            z_scores.append(s_feats[f"{col}__zscore"])

        # cross-series: simultaneous rise across apps signals a platform issue
        z_arr = np.array(z_scores)
        features["cross__n_elevated_z2"] = (z_arr > 2.0).sum()
        features["cross__n_elevated_z3"] = (z_arr > 3.0).sum()
        features["cross__mean_zscore"]   = z_arr.mean()
        features["cross__max_zscore"]    = z_arr.max()

        rows.append(features)
        ys.append(int(label_arr[t + 1 : t + H + 1].sum() > 0))
        ts.append(features_df.index[t])  # last observed timestamp

    X          = pd.DataFrame(rows)
    y          = np.array(ys)
    timestamps = pd.DatetimeIndex(ts)

    print(f"[features] W={W}, H={H} — {len(y)} windows, "
          f"{y.sum()} pos ({y.mean():.2%}), {X.shape[1]} features")

    return X, y, timestamps


def build_pooled_windows(
    series_list: list,
    W: int = 24,
    H: int = 6,
) -> tuple[pd.DataFrame, np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """Build windows for each series independently, pool and sort by timestamp.
    Sorting ensures walk-forward CV splits respect chronological order across all apps.
    Returns X, y, timestamps, series_ids, where latter labels each window with
    its source series name (e.g. "app1_04"), needed for per-app timeline plots.
    """
    all_X, all_y, all_ts, all_ids = [], [], [], []

    for features_df, labels in series_list:
        series_name = features_df.columns[0]
        features_df = features_df.rename(columns={series_name: "crash_rate"})
        X_s, y_s, ts_s = build_windows(features_df, labels, W=W, H=H)
        if len(y_s) > 0:
            all_X.append(X_s)
            all_y.append(y_s)
            all_ts.append(ts_s)
            all_ids.extend([series_name] * len(y_s))

    X = pd.concat(all_X, ignore_index=True)
    y = np.concatenate(all_y)
    timestamps = pd.DatetimeIndex(np.concatenate([t.values for t in all_ts]))
    series_ids = np.array(all_ids)
    order = np.argsort(timestamps, kind="stable")
    X = X.iloc[order].reset_index(drop=True)
    y = y[order]
    timestamps = timestamps[order]
    series_ids = series_ids[order]
    print(f"[features] Pooled {len(series_list)} series -> "
          f"{len(y)} windows, {y.sum()} pos ({y.mean():.2%}), "
          f"{X.shape[1]} features")
    return X, y, timestamps, series_ids
