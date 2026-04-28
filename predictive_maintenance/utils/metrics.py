"""Metrics helpers for regression and classification tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

CONFIG: Dict[str, Any] = {
    "project_root": Path(__file__).resolve().parents[1],
}


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and R2 for regression outputs.

    Args:
        y_true: Ground truth values.
        y_pred: Predicted values.

    Returns:
        Dictionary with MAE, RMSE, and R2.
    """
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute standard binary classification quality metrics.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Dictionary with accuracy, precision, recall, F1, and confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
    }


def health_index(rul_value: float, max_rul: float) -> float:
    """Convert RUL estimate into a normalized health index percentage.

    Args:
        rul_value: Predicted Remaining Useful Life.
        max_rul: Maximum clipping value for RUL normalization.

    Returns:
        Health index between 0 and 100.
    """
    if max_rul <= 0:
        return 0.0
    return float(np.clip(rul_value / max_rul, 0.0, 1.0) * 100.0)
