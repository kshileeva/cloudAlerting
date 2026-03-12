"""
main.py — end-to-end pipeline for crash-rate incident prediction.

Dataset : application-crash-rate-1  (9 univariate hourly crash-rate series)
Problem : Given the last W hours of an application's crash-rate metric,
          predict whether the crash rate will be anomalously elevated in
          the next H hours.
W = 24h : one full day of lookback
H =  6h : 6-hour horizon is operationally meaningful lead time for an SRE to
          investigate before an incident fully develops
Model   : RandomForestClassifier + Platt calibration

Pipeline:
  1. Load + EDA
  2. Build sliding windows (defauW=24, H=6)
  3. Primary evaluation — 5-fold walk-forward CV with RF + Platt
  4. Plots              — CV PR curves, threshold sweep, alert timeline
  5. Train final RF     — plain RF on full data, for SHAP only
  6. SHAP               — global + per-prediction explainability
  7. Save metrics JSON

Usage:
    python main.py
    python main.py --W 24 --H 6
    python main.py --horizon_sweep
"""

import argparse
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from src.data_loader import load_crash_series, describe_series
from src.features import build_pooled_windows
from src.train import train_final_model, walk_forward_cv, get_default_params
from src.evaluate import (
    find_optimal_threshold,
    plot_cv_precision_recall_curves,
    plot_threshold_sweep,
    plot_horizon_sweep,
    plot_alert_timeline,
)
from src.explain import (
    compute_shap_values,
    plot_shap_summary,
    plot_shap_bar,
    top_features_by_series,
    explain_top_prediction,
)

RESULTS_DIR = "results"

DEFAULT_DATA_DIRS = [
    "cloud-monitoring-dataset/data/application-crash-rate-1",
]


def run_single(data_dirs: list, W: int, H: int):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\n══════════════════════════════════════════════════════")
    print(f"  Crash-Rate Incident Prediction  |  W={W}h  H={H}h")
    print("══════════════════════════════════════════════════════\n")

    series_list = load_crash_series(data_dirs)

    print("\n[EDA] Per-series statistics:")
    print(describe_series(series_list).to_string())

    X, y, timestamps, series_ids = build_pooled_windows(series_list, W=W, H=H)
    print(f"\n[windows] {len(y)} windows  "
          f"({y.sum()} positive = {y.mean():.1%},  "
          f"{(y == 0).sum()} negative = {(1-y).mean():.1%})")
    print(f"[windows] Period : {timestamps[0].date()} -> {timestamps[-1].date()}")
    print(f"[windows] Random baseline PR-AUC ≈ {y.mean():.3f}  "
          f"(precision of a random classifier)")

    print("[cv] Primary evaluation — 5-fold walk-forward CV (RF + Platt calibration):")
    params = get_default_params()
    cv_results = walk_forward_cv(X, y, n_folds=5, params=params, timestamps=timestamps, series_ids=series_ids)
    n_used = cv_results["n_folds_used"]

    print(f"\n[cv] ══ Primary Results ({n_used}/{5} folds) ═══════════════════")
    print(f"[cv]   PR-AUC : {cv_results['pr_auc_mean']:.4f} ± {cv_results['pr_auc_std']:.4f}")
    print(f"[cv]   F1     : {cv_results['f1_mean']:.4f} ± {cv_results['f1_std']:.4f}")
    print(f"[cv]   Random baseline : {y.mean():.4f}")
    print(f"[cv]   Lift over random: {cv_results['pr_auc_mean'] / y.mean():.2f}x")
    print("[cv] ═══════════════════════════════════════════════════════════\n")

    fold_curves = cv_results["fold_curves"]

    print("[plots] Generating evaluation plots...")
    plot_cv_precision_recall_curves(
        fold_curves,
        title=f"CV Precision-Recall Curves  (W={W}h, H={H}h,  {n_used} folds)",
        save_path=f"{RESULTS_DIR}/pr_curve_H{H}.png",
    )
    plt.close("all")

    last_fold = fold_curves[-1]
    # average optimal threshold across folds, more stable than single-fold estimate
    opt_threshold = float(np.mean([
        find_optimal_threshold(fc["y_val"], fc["y_prob"]) for fc in fold_curves
    ]))
    print(f"[plots] Optimal threshold (mean across {n_used} folds): {opt_threshold:.3f}")
    plot_threshold_sweep(
        last_fold["y_val"], last_fold["y_prob"],
        title=f"Alert Threshold Sweep — Last CV Fold (H={H}h)",
        save_path=f"{RESULTS_DIR}/threshold_sweep_H{H}.png",
    )
    plt.close("all")

    if last_fold["timestamps"] is not None and last_fold["series_ids"] is not None:
        plot_alert_timeline(
            last_fold["y_val"], last_fold["y_prob"], last_fold["timestamps"],
            last_fold["series_ids"], threshold=opt_threshold, H=H,
            save_path=f"{RESULTS_DIR}/alert_timeline_H{H}.png",
        )
        plt.close("all")

    print("[train] Training final RF on full dataset (plain, for SHAP only)...")
    model = train_final_model(X, y, params=params)

    print("[explain] Computing SHAP values...")
    explainer, shap_values = compute_shap_values(model, X)

    plot_shap_summary(
        shap_values, X, max_display=20,
        save_path=f"{RESULTS_DIR}/shap_summary_H{H}.png",
    )
    plt.close("all")

    _, importance_df = plot_shap_bar(
        shap_values, X, max_display=20,
        save_path=f"{RESULTS_DIR}/shap_bar_H{H}.png",
    )
    plt.close("all")

    series_importance = top_features_by_series(shap_values, X)
    print("\n[explain] Feature group importance:")
    print(series_importance.to_string(index=False))

    explain_top_prediction(
        explainer, X, model.predict_proba(X)[:, 1],
        save_path=f"{RESULTS_DIR}/shap_waterfall_H{H}.png",
    )
    plt.close("all")

    result = {
        "H": H, "W": W,
        "model":           "RandomForest + Platt calibration",
        "pr_auc":          cv_results["pr_auc_mean"],
        "pr_auc_std":      cv_results["pr_auc_std"],
        "f1":              cv_results["f1_mean"],
        "f1_std":          cv_results["f1_std"],
        "n_folds_used":    n_used,
        "random_baseline": float(y.mean()),
        "lift":            round(cv_results["pr_auc_mean"] / y.mean(), 3),
        "feature_importance": series_importance.to_dict(orient="records"),
    }

    metrics_path = f"{RESULTS_DIR}/metrics_H{H}.json"
    with open(metrics_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\n[results] Saved -> {metrics_path}")

    return result, model, X, y, timestamps


def run_horizon_sweep(data_dirs: list, W: int, horizons: list):
    """Run the full pipeline for multiple H values and plot PR-AUC vs H."""
    horizon_results = {}
    for H in horizons:
        result, *_ = run_single(data_dirs, W=W, H=H)
        horizon_results[H] = result

    plot_horizon_sweep(
        horizon_results,
        save_path=f"{RESULTS_DIR}/horizon_sweep.png",
    )
    plt.close("all")

    print("\n══ Horizon Sweep Summary ══════════════")
    for H, r in sorted(horizon_results.items()):
        print(f"H={H:2d}h -> PR-AUC={r['pr_auc']:.4f}  F1={r['f1']:.4f}  "
              f"lift={r['lift']:.2f}×")
    print("════════════════════════════════════════\n")

    return horizon_results


def main():
    parser = argparse.ArgumentParser(description="Crash-Rate Incident Prediction Pipeline")
    parser.add_argument(
        "--data_dirs", nargs="+", default=DEFAULT_DATA_DIRS,
        help="One or more directories containing labeled CSV files",
    )
    parser.add_argument("--W", type=int, default=24,
                        help="Lookback window size in hours (default: 24)")
    parser.add_argument("--H", type=int, default=6,
                        help="Prediction horizon in hours (default: 6)")
    parser.add_argument("--horizon_sweep", action="store_true",
                        help="Sweep H over {3, 6, 12, 24}")
    args = parser.parse_args()

    if args.horizon_sweep:
        run_horizon_sweep(args.data_dirs, W=args.W, horizons=[3, 6, 12, 24])
    else:
        run_single(args.data_dirs, W=args.W, H=args.H)


if __name__ == "__main__":
    main()
