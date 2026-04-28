"""Training script for RUL regression benchmark models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor

try:
    from xgboost import XGBRegressor
except Exception as exc:
    raise RuntimeError(
        "Failed to import xgboost. Install dependencies from requirements.txt first."
    ) from exc

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from data.preprocess import prepare_datasets
from utils.metrics import regression_metrics

CONFIG: Dict[str, Any] = {
    "saved_dir": PROJECT_ROOT / "models" / "saved",
    "benchmark_path": PROJECT_ROOT / "models" / "saved" / "benchmark.json",
    "predictions_path": PROJECT_ROOT / "models" / "saved" / "regression_predictions.npz",
    "random_state": 42,
}


def _build_models() -> Dict[str, Tuple[Any, bool]]:
    """Construct benchmark regressors with scale requirements.

    Returns:
        Mapping model name -> (estimator, needs_scaled_input).
    """
    return {
        "huber": (
            HuberRegressor(alpha=0.001, epsilon=1.35, max_iter=500),
            True,
        ),
        "decision_tree": (
            DecisionTreeRegressor(max_depth=8, random_state=CONFIG["random_state"]),
            False,
        ),
        "mlp": (
            MLPRegressor(
                hidden_layer_sizes=(128, 64, 32),
                max_iter=500,
                random_state=CONFIG["random_state"],
                early_stopping=True,
            ),
            True,
        ),
        "random_forest": (
            RandomForestRegressor(
                n_estimators=200,
                n_jobs=-1,
                random_state=CONFIG["random_state"],
            ),
            False,
        ),
        "xgb": (
            XGBRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="reg:squarederror",
                random_state=CONFIG["random_state"],
                n_jobs=-1,
            ),
            False,
        ),
    }


def train_regressors(force: bool = False) -> Dict[str, Any]:
    """Train all requested RUL regression models and save benchmark.

    Args:
        force: Whether to retrain even if artifacts already exist.

    Returns:
        Benchmark dictionary.
    """
    CONFIG["saved_dir"].mkdir(parents=True, exist_ok=True)

    model_paths = {
        name: CONFIG["saved_dir"] / f"reg_{name}.pkl" for name in _build_models().keys()
    }
    if all(path.exists() for path in model_paths.values()) and CONFIG["benchmark_path"].exists() and not force:
        print("Regressor artifacts already exist. Use --force to retrain.")
        with CONFIG["benchmark_path"].open("r", encoding="utf-8") as f:
            return json.load(f)

    data = prepare_datasets(force_rebuild=force)
    y_train = data["y_train"]
    y_test = data["y_test"]

    models = _build_models()
    results: Dict[str, Any] = {}
    predictions_for_dashboard: Dict[str, np.ndarray] = {"y_true": y_test}

    for name, (model, use_scaled) in models.items():
        x_train = data["X_train_scaled"] if use_scaled else data["X_train_raw"]
        x_test = data["X_test_scaled"] if use_scaled else data["X_test_raw"]

        start = perf_counter()
        model.fit(x_train, y_train)
        train_seconds = perf_counter() - start

        pred = model.predict(x_test)
        pred = np.clip(pred, 0, data["max_rul"])

        metrics = regression_metrics(y_test, pred)
        metrics["training_time_sec"] = round(train_seconds, 4)
        metrics["requires_scaler"] = use_scaled
        results[name] = metrics
        predictions_for_dashboard[name] = pred

        try:
            joblib.dump(model, model_paths[name])
        except Exception as exc:
            raise RuntimeError(f"Failed to save regressor model {name}: {exc}") from exc

    best_model = min(results.items(), key=lambda item: item[1]["RMSE"])[0]

    benchmark = {
        "results": results,
        "best_model": best_model,
        "default_model": best_model,
        "max_rul": data["max_rul"],
        "feature_columns": data["feature_columns"],
    }

    try:
        with CONFIG["benchmark_path"].open("w", encoding="utf-8") as f:
            json.dump(benchmark, f, indent=2)
    except Exception as exc:
        raise RuntimeError(f"Failed to write benchmark.json: {exc}") from exc

    try:
        np.savez(CONFIG["predictions_path"], **predictions_for_dashboard)
    except Exception as exc:
        raise RuntimeError(f"Failed to save prediction cache: {exc}") from exc

    return benchmark


def _parse_args() -> argparse.Namespace:
    """Parse command-line args.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(description="Train predictive maintenance regressors")
    parser.add_argument("--force", action="store_true", help="Force retraining even if models exist")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    output = train_regressors(force=args.force)
    print("Regression benchmark summary:")
    print(json.dumps(output, indent=2))
