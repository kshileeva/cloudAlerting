"""
data_loader.py — load labeled crash-rate CSVs into per-series (features_df, labels) pairs.

Each CSV is kept as a separate entry (not merged) because the 9 applications are
independent: pooling them into one DataFrame would create false temporal dependencies
across series boundaries.
"""

import os
import glob
import pandas as pd


def load_crash_series(data_dirs: str | list[str]) -> list[tuple]:
    """Returns one (features_df, labels) pair per CSV file found in data_dirs."""
    if isinstance(data_dirs, str):
        data_dirs = [data_dirs]

    result = []
    for data_dir in data_dirs:
        for fpath in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
            df = pd.read_csv(fpath, parse_dates=["TimeStamp"])
            df = df.set_index("TimeStamp").sort_index()
            df.index = df.index.tz_localize(None)  # strip tz as CSVs are not timezone-aware

            assert "Value" in df.columns and "Label" in df.columns, \
                f"Missing Value/Label columns in {fpath}"

            col = os.path.basename(fpath).replace(".csv", "").replace("-", "_")
            features_df = df[["Value"]].rename(columns={"Value": col}).astype(float)
            features_df = features_df.ffill().bfill()
            labels = df["Label"].astype(int)
            result.append((features_df, labels))

    n_tot = sum(len(lbl) for _, lbl in result)
    n_pos = sum(lbl.sum() for _, lbl in result)
    print(f"[data_loader] {len(result)} series loaded — "
          f"{n_tot} timesteps, {n_pos/n_tot:.2%} raw anomaly rate")
    return result


def describe_series(series_list: list) -> pd.DataFrame:
    """Per-series EDA summary."""
    stats = []
    for features_df, labels in series_list:
        col = features_df.columns[0]
        s = features_df[col]
        stats.append({
            "series": col,
            "size": len(s),
            "pos_count": int(labels.sum()),
            "pos_mean": f"{labels.mean():.1%}",
            "mean": round(s.mean(), 1),
            "std": round(s.std(), 1),
            "min": round(s.min(), 1),
            "max": round(s.max(), 1),
        })
    return pd.DataFrame(stats).set_index("series")
