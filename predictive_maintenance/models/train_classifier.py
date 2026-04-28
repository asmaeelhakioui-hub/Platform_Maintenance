"""Training script for binary health state classifiers (RF and SVM)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Dict

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from data.preprocess import prepare_datasets
from utils.metrics import classification_metrics

CONFIG: Dict[str, Any] = {
    "saved_dir": PROJECT_ROOT / "models" / "saved",
    "rf_model_path": PROJECT_ROOT / "models" / "saved" / "clf_rf.pkl",
    "svm_model_path": PROJECT_ROOT / "models" / "saved" / "clf_svm.pkl",
    "metrics_path": PROJECT_ROOT / "models" / "saved" / "classifier_metrics.json",
    "health_threshold_rul": 30,
    "random_state": 42,
}


def _labels_from_rul(y_rul: np.ndarray, threshold: int) -> np.ndarray:
    """Convert RUL values to healthy/failing class labels.

    Args:
        y_rul: Continuous RUL labels.
        threshold: Failing cutoff.

    Returns:
        Binary labels (1 healthy, 0 failing).
    """
    return np.where(y_rul > threshold, 1, 0)


def train_classifiers(force: bool = False) -> Dict[str, Any]:
    """Train and evaluate RF + SVM diagnostic classifiers.

    Args:
        force: Whether to retrain even if artifacts exist.

    Returns:
        Dictionary with evaluation metrics.
    """
    CONFIG["saved_dir"].mkdir(parents=True, exist_ok=True)

    if (
        CONFIG["rf_model_path"].exists()
        and CONFIG["svm_model_path"].exists()
        and CONFIG["metrics_path"].exists()
        and not force
    ):
        print("Classifier artifacts already exist. Use --force to retrain.")
        with CONFIG["metrics_path"].open("r", encoding="utf-8") as f:
            return json.load(f)

    data = prepare_datasets(force_rebuild=force)

    y_train_cls = _labels_from_rul(data["y_train"], threshold=CONFIG["health_threshold_rul"])
    y_test_cls = _labels_from_rul(data["y_test"], threshold=CONFIG["health_threshold_rul"])

    models: Dict[str, Any] = {
        "rf": RandomForestClassifier(
            n_estimators=220,
            random_state=CONFIG["random_state"],
            n_jobs=-1,
            class_weight="balanced_subsample",
        ),
        "svm": SVC(kernel="rbf", probability=False, C=5.0, gamma="scale"),
    }

    outputs: Dict[str, Any] = {}

    for name, model in models.items():
        start = perf_counter()
        x_train = data["X_train_raw"] if name == "rf" else data["X_train_scaled"]
        x_test = data["X_test_raw"] if name == "rf" else data["X_test_scaled"]

        model.fit(x_train, y_train_cls)
        train_seconds = perf_counter() - start

        pred = model.predict(x_test)
        m = classification_metrics(y_test_cls, pred)
        m["training_time_sec"] = round(train_seconds, 4)
        outputs[name] = m

        model_path = CONFIG["rf_model_path"] if name == "rf" else CONFIG["svm_model_path"]
        try:
            joblib.dump(model, model_path)
        except Exception as exc:
            raise RuntimeError(f"Failed to save classifier model {name}: {exc}") from exc

    try:
        with CONFIG["metrics_path"].open("w", encoding="utf-8") as f:
            json.dump(outputs, f, indent=2)
    except Exception as exc:
        raise RuntimeError(f"Failed to write classifier metrics: {exc}") from exc

    return outputs


def _parse_args() -> argparse.Namespace:
    """Parse command-line args.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(description="Train predictive maintenance classifiers")
    parser.add_argument("--force", action="store_true", help="Force retraining even if models exist")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    results = train_classifiers(force=args.force)
    print("Classifier training summary:")
    print(json.dumps(results, indent=2))
