"""
explain.py - SHAP-based model explainability.
  - Global feature importance (beeswarm + bar)
  - Top-K features summary
  - Per-incident explanation (waterfall for highest-probability prediction)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap


def compute_shap_values(model, X: pd.DataFrame):
    """
    Compute SHAP values using TreeExplainer.
    Returns (explainer, shap_values) where shap_values has shape
    (n_samples, n_features) for the positive class (class index 1).

    RF's TreeExplainer returns either a list of per-class 2D arrays or a
    3D ndarray (n_samples, n_features, n_classes) depending on the sklearn
    version; both are normalised here so downstream code is uniform.
    """
    explainer = shap.TreeExplainer(model)
    raw = explainer.shap_values(X)
    if isinstance(raw, list):
        shap_values = raw[1]
    elif isinstance(raw, np.ndarray) and raw.ndim == 3:
        shap_values = raw[..., 1]
    else:
        shap_values = raw
    return explainer, shap_values


def plot_shap_summary(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    max_display: int = 20,
    save_path: str = None,
):
    """Beeswarm summary plot, shows which features drive high alert probability."""
    shap.summary_plot(
        shap_values, X,
        max_display=max_display,
        show=False,
        plot_size=None,
    )
    fig = plt.gcf()
    plt.title("SHAP Feature Impact on Incident Prediction", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[explain] Saved SHAP summary to {save_path}")
    return fig


def plot_shap_bar(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    max_display: int = 20,
    save_path: str = None,
):
    mean_abs = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": X.columns,
        "mean_abs_shap": mean_abs
    }).sort_values("mean_abs_shap", ascending=False).head(max_display)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(
        importance_df["feature"][::-1],
        importance_df["mean_abs_shap"][::-1],
        color="steelblue",
        alpha=0.85,
    )
    ax.set_xlabel("Mean |SHAP value|", fontsize=11)
    ax.set_title(f"Top {max_display} Features by SHAP Importance", fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[explain] Saved SHAP bar to {save_path}")
    return fig, importance_df


def top_features_by_series(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Aggregate SHAP importance by dependency series.
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    df = pd.DataFrame({"feature": X.columns, "mean_abs_shap": mean_abs})

    # Extract series name (everything before __)
    df["series"] = df["feature"].str.split("__").str[0]
    series_importance = (
        df.groupby("series")["mean_abs_shap"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    series_importance.columns = ["series", "total_shap_importance"]
    return series_importance.head(top_n)


def explain_top_prediction(
    explainer,
    X_test: pd.DataFrame,
    y_prob: np.ndarray,
    save_path: str = None,
):
    """
    Waterfall plot for the sample with the highest predicted probability.
    """
    top_idx = np.argmax(y_prob)
    sample = X_test.iloc[[top_idx]]

    explanation = explainer(sample)
    # RF returns shape (1, n_features, 2); take positive class (index 1).
    if explanation.values.ndim == 3:
        explanation = explanation[..., 1]

    shap.plots.waterfall(explanation[0], max_display=15, show=False)
    fig = plt.gcf()
    plt.title(f"SHAP Explanation — Highest Alert (p={y_prob[top_idx]:.3f})",
              fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[explain] Saved waterfall to {save_path}")
    return fig
