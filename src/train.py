"""
train.py — model training for crash-rate incident prediction.

Primary model: RandomForestClassifier + Platt calibration.
  - Platt scaling produces well-calibrated probabilities — relevant for setting
    meaningful alert thresholds in a production system.
  - A plain RF (no wrapper) is trained separately for SHAP: TreeExplainer
    cannot look through a CalibratedClassifierCV.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, f1_score


def _fold_splits(n: int, n_folds: int):
    """Yield (train_end, val_end) index pairs for expanding-window CV."""
    fold_size = n // (n_folds + 1)
    for fold in range(1, n_folds + 1):
        yield fold * fold_size, (fold + 1) * fold_size


def get_default_params() -> dict:
    """RF params shared by both the eval model (+ Platt) and the SHAP model."""
    return {
        "n_estimators": 200,
        "max_features": "sqrt",
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs":       -1,
    }


def _build_eval_model(params: dict) -> CalibratedClassifierCV:
    """RF + Platt scaling used for walk-forward CV and deployment."""
    return CalibratedClassifierCV(
        RandomForestClassifier(**params), method="sigmoid", cv=3
    )


def _build_shap_model(params: dict) -> RandomForestClassifier:
    """Plain RF required by shap.TreeExplainer (no wrapper allowed)."""
    return RandomForestClassifier(**params)


def walk_forward_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    n_folds: int = 5,
    params: dict = None,
    timestamps: pd.DatetimeIndex = None,
    series_ids: np.ndarray = None,
) -> dict:
    """
    Expanding-window walk-forward CV with RF + Platt calibration.

    A fresh model is initialized per fold so no information leaks across
    fold boundaries. Returns mean/std metrics and per-fold predictions for
    PR curve and threshold sweep plots.
    """
    if params is None:
        params = get_default_params()

    n = len(y)
    pr_aucs, f1s, fold_curves = [], [], []

    for fold, (train_end, val_end) in enumerate(_fold_splits(n, n_folds), 1):
        X_tr, y_tr = X.iloc[:train_end], y[:train_end]
        X_val, y_val = X.iloc[train_end:val_end], y[train_end:val_end]
        ts_val  = timestamps[train_end:val_end]  if timestamps  is not None else None
        ids_val = series_ids[train_end:val_end] if series_ids is not None else None

        if y_tr.sum() == 0 or y_val.sum() == 0:
            print(f"  [cv] Fold {fold}: skipped (no positives in train or val)")
            continue

        model = _build_eval_model(params)
        model.fit(X_tr, y_tr)

        proba = model.predict_proba(X_val)[:, 1]
        pr_auc = average_precision_score(y_val, proba)
        f1 = f1_score(y_val, (proba >= 0.5).astype(int), zero_division=0)

        pr_aucs.append(pr_auc)
        f1s.append(f1)
        fold_curves.append({"y_val": y_val, "y_prob": proba, "timestamps": ts_val, "series_ids": ids_val})
        print(f"  [cv] Fold {fold}: PR-AUC={pr_auc:.4f}, F1={f1:.4f} "
              f"({int(y_val.sum())} pos / {len(y_val)} windows)")

    return {
        "pr_auc_mean":  np.mean(pr_aucs) if pr_aucs else 0.0,
        "pr_auc_std":   np.std(pr_aucs)  if pr_aucs else 0.0,
        "f1_mean":      np.mean(f1s)     if f1s else 0.0,
        "f1_std":       np.std(f1s)      if f1s else 0.0,
        "n_folds_used": len(pr_aucs),
        "fold_curves":  fold_curves,
    }


def train_final_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    params: dict = None,
) -> RandomForestClassifier:
    """
    Train a plain RF on the full dataset.
    Used only for SHAP explainability.
    Evaluation metrics come from walk_forward_cv (RF + Platt), not this model.
    """
    if params is None:
        params = get_default_params()

    n_neg, n_pos = (y_train == 0).sum(), (y_train == 1).sum()
    print(f"[train] {n_neg} neg / {n_pos} pos  "
          f"(imbalance ratio {n_neg/max(n_pos,1):.1f}:1)")

    model = _build_shap_model(params)
    model.fit(X_train, y_train)
    print(f"[train] Trained on {len(y_train)} samples, {X_train.shape[1]} features")
    return model
