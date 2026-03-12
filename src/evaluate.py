"""
evaluate.py — evaluation utilities.
  - PR-AUC, F1, Precision, Recall at optimal threshold
  - Precision-Recall curve plot
  - Threshold sweep
  - Horizon sweep
  - Alert timeline visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find threshold that maximizes F1 on the given set."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1s = 2 * precisions * recalls / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1s[:-1])  # last element has no threshold
    return float(thresholds[best_idx])


def evaluate(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = None,
    label: str = "",
) -> dict:
    """
    Compute full evaluation metrics.
    If threshold is None, finds the optimal threshold by F1.
    """
    if threshold is None:
        threshold = find_optimal_threshold(y_true, y_prob)

    y_pred = (y_prob >= threshold).astype(int)

    pr_auc = average_precision_score(y_true, y_prob)
    try:
        roc_auc = roc_auc_score(y_true, y_prob)
    except Exception:
        roc_auc = float("nan")

    f1 = f1_score(y_true, y_pred, zero_division=0)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)

    metrics = {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "threshold": threshold,
        "n_positive": int(y_true.sum()),
        "n_total": int(len(y_true)),
        "n_alerts_fired": int(y_pred.sum()),
    }

    tag = f"[{label}] " if label else ""
    print(f"\n{tag}─ Evaluation Results ──────────────────")
    print(f"  PR-AUC    : {pr_auc:.4f}   (primary metric)")
    print(f"  ROC-AUC   : {roc_auc:.4f}")
    print(f"  F1        : {f1:.4f}   @ threshold={threshold:.3f}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  Alerts fired   : {y_pred.sum()} / {len(y_pred)}")
    print(f"  True incidents : {y_true.sum()} / {len(y_true)}")
    print("─────────────────────────────────────────\n")

    return metrics



def plot_cv_precision_recall_curves(
    fold_curves: list,
    title: str = "CV Precision-Recall Curves",
    save_path: str = None,
):
    """
    Plot per-fold PR curves overlaid on one chart, plus the interpolated mean.

    fold_curves: list of dicts, each with keys 'y_val' and 'y_prob'.
    The mean curve is computed by interpolating each fold's precision onto a
    shared recall grid and averaging.
    """
    recall_grid = np.linspace(0, 1, 300)
    interp_precisions = []
    pr_aucs = []

    fold_colors = plt.cm.tab10(np.linspace(0, 0.9, len(fold_curves)))

    fig, ax = plt.subplots(figsize=(7, 5))

    for i, fc in enumerate(fold_curves):
        prec, rec, _ = precision_recall_curve(fc["y_val"], fc["y_prob"])
        auc_val = average_precision_score(fc["y_val"], fc["y_prob"])
        pr_aucs.append(auc_val)

        # precision_recall_curve returns decreasing recall; reverse for interp
        interp_prec = np.interp(recall_grid, rec[::-1], prec[::-1])
        interp_precisions.append(interp_prec)

        ax.plot(rec, prec, lw=1.2, alpha=0.55, color=fold_colors[i],
                label=f"Fold {i + 1} (PR-AUC = {auc_val:.3f})")

    mean_precision = np.mean(interp_precisions, axis=0)
    std_precision = np.std(interp_precisions, axis=0)
    mean_auc = np.mean(pr_aucs)
    std_auc = np.std(pr_aucs)

    ax.plot(recall_grid, mean_precision, lw=2.5, color="midnightblue",
            label=f"Mean (PR-AUC = {mean_auc:.3f} ± {std_auc:.3f})")
    ax.fill_between(recall_grid,
                    np.clip(mean_precision - std_precision, 0, 1),
                    np.clip(mean_precision + std_precision, 0, 1),
                    alpha=0.15, color="midnightblue", label="±1 std")

    # Random baseline: mean positive rate across folds
    baseline = np.mean([fc["y_val"].mean() for fc in fold_curves])
    ax.axhline(baseline, linestyle="--", color="firebrick", alpha=0.7,
               label=f"Random baseline ({baseline:.3f})")

    ax.set_xlabel("Recall (Fraction of incidents caught)", fontsize=12)
    ax.set_ylabel("Precision (Fraction of alerts that are real)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.set_xlim([0, 1.02])
    ax.set_ylim([0, 1.05])
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[plot] Saved CV PR curve -> {save_path}")
    return fig


def plot_threshold_sweep(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    title: str = "Alert Threshold Sweep",
    save_path: str = None,
):
    """
    Shows how precision, recall and F1 change as the alert threshold moves.
    """
    thresholds = np.linspace(0.01, 0.99, 200)
    precisions, recalls, f1s = [], [], []

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        precisions.append(precision_score(y_true, y_pred, zero_division=0))
        recalls.append(recall_score(y_true, y_pred, zero_division=0))
        f1s.append(f1_score(y_true, y_pred, zero_division=0))

    opt_thresh = find_optimal_threshold(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, precisions, color="steelblue", lw=2, label="Precision")
    ax.plot(thresholds, recalls, color="firebrick", lw=2, label="Recall")
    ax.plot(thresholds, f1s, color="forestgreen", lw=2, label="F1")
    ax.axvline(opt_thresh, linestyle="--", color="mediumpurple", alpha=0.8,
               label=f"Optimal F1 threshold ({opt_thresh:.2f})")
    ax.set_xlabel("Alert Threshold", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[plot] Saved threshold sweep -> {save_path}")
    return fig


def plot_horizon_sweep(
    horizon_results: dict,
    save_path: str = None,
):
    """
    Plot PR-AUC vs prediction horizon H.
    horizon_results: {H: {"pr_auc": float, "f1": float, ...}}
    """
    hs = sorted(horizon_results.keys())
    pr_aucs = [horizon_results[h]["pr_auc"] for h in hs]
    f1s = [horizon_results[h]["f1"] for h in hs]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hs, pr_aucs, "o-", color="steelblue", lw=2, ms=8, label="PR-AUC")
    ax.plot(hs, f1s, "s--", color="firebrick", lw=2, ms=8, label="F1 @ opt threshold")
    ax.set_xlabel("Prediction Horizon H (hours ahead)", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance vs Prediction Horizon", fontsize=13, fontweight="bold")
    ax.set_xticks(hs)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[plot] Saved horizon sweep -> {save_path}")
    return fig


def plot_alert_timeline(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    timestamps: pd.DatetimeIndex,
    series_ids: np.ndarray,
    threshold: float,
    H: int,
    save_path: str = None,
):
    """
    Per-app alert timeline for the validation fold.
    Selects the single app with the most positive labels so the plot shows a
    coherent signal for one service rather than noisy pooled data.
    """
    app = max(np.unique(series_ids), key=lambda s: y_true[series_ids == s].sum())
    mask = series_ids == app
    ts = timestamps[mask]
    prob = y_prob[mask]
    truth = y_true[mask]
    fired = (prob >= threshold)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    axes[0].fill_between(ts, 0, 1, where=fired, step="post",
                         alpha=0.15, color="mediumpurple", label="Alert fired")
    axes[0].plot(ts, prob, color="steelblue", lw=1.5, alpha=0.9, label="Alert probability")
    axes[0].axhline(threshold, color="mediumpurple", linestyle="--", lw=1.5,
                    label=f"Threshold ({threshold:.2f})")

    if fired.any():
        t0 = ts[fired][0]
        t1 = t0 + pd.Timedelta(hours=H)
        axes[0].annotate(
            "", xy=(t1, 0.90), xytext=(t0, 0.90),
            xycoords=("data", "axes fraction"),
            arrowprops=dict(arrowstyle="<->", color="dimgray", lw=1.2),
        )
        axes[0].text(
            t0 + pd.Timedelta(hours=H / 2), 0.93, f"H={H}h",
            transform=axes[0].get_xaxis_transform(),
            ha="center", va="bottom", fontsize=9, color="dimgray",
        )

    axes[0].set_ylabel("P(incident in next H hours)", fontsize=10)
    axes[0].set_ylim([0, 1.05])
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles[1:] + handles[:1], labels[1:] + labels[:1],
                   fontsize=9, loc="upper left")
    axes[0].set_title(f"Alert Timeline — {app}  (H={H}h)", fontsize=12, fontweight="bold")
    axes[0].grid(alpha=0.3)

    axes[1].fill_between(ts, truth, step="post",
                         color="firebrick", alpha=0.5, label="True incident window")
    axes[1].set_ylabel("True Label", fontsize=10)
    axes[1].set_ylim([-0.1, 1.3])
    axes[1].set_yticks([0, 1])
    axes[1].legend(fontsize=9, loc="upper left")
    axes[1].grid(alpha=0.3)
    axes[1].xaxis.set_major_locator(mdates.DayLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[plot] Saved alert timeline -> {save_path}")
    return fig
