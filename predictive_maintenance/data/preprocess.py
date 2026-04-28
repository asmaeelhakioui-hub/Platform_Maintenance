"""Data loading and feature engineering utilities for predictive maintenance."""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import kurtosis
from sklearn.preprocessing import StandardScaler

CONFIG: Dict[str, Any] = {
    "max_rul": 125,
    "window_size": 20,
    "fft_bins": 10,
    "data_dir": Path(__file__).resolve().parent,
    "saved_models_dir": Path(__file__).resolve().parents[1] / "models" / "saved",
    "download_mirrors": {
        "train": [
            "https://raw.githubusercontent.com/jiaxiang-cheng/PyCMAPSS/master/data/train_FD001.txt",
            "https://raw.githubusercontent.com/simonsanvil/CMAPSS/master/train_FD001.txt",
        ],
        "test": [
            "https://raw.githubusercontent.com/jiaxiang-cheng/PyCMAPSS/master/data/test_FD001.txt",
            "https://raw.githubusercontent.com/simonsanvil/CMAPSS/master/test_FD001.txt",
        ],
        "rul": [
            "https://raw.githubusercontent.com/jiaxiang-cheng/PyCMAPSS/master/data/RUL_FD001.txt",
            "https://raw.githubusercontent.com/simonsanvil/CMAPSS/master/RUL_FD001.txt",
        ],
    },
}

CMAPSS_COLUMNS = [
    "unit_id",
    "cycle",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
    *[f"sensor_{i}" for i in range(1, 22)],
]


def _safe_read_whitespace_table(file_path: Path) -> pd.DataFrame:
    """Read CMAPSS-style whitespace-delimited files safely.

    Args:
        file_path: Path to text file.

    Returns:
        Parsed DataFrame.

    Raises:
        RuntimeError: If file cannot be read.
    """
    try:
        df = pd.read_csv(file_path, sep=r"\s+", header=None, engine="python")
        # Some mirrors include trailing empty columns, drop extras if present.
        if df.shape[1] > len(CMAPSS_COLUMNS):
            df = df.iloc[:, : len(CMAPSS_COLUMNS)]
        df.columns = CMAPSS_COLUMNS
        return df
    except Exception as exc:
        raise RuntimeError(f"Failed to read dataset file {file_path}: {exc}") from exc


def _download_text_file(urls: Iterable[str], output_path: Path) -> bool:
    """Try downloading a text file from a list of mirrors.

    Args:
        urls: Candidate URLs.
        output_path: Local destination path.

    Returns:
        True on successful download, False otherwise.
    """
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                payload = response.read()
            text = payload.decode("utf-8", errors="ignore")
            output_path.write_text(text, encoding="utf-8")
            return True
        except Exception:
            continue
    return False


def _generate_synthetic_cmapss() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate synthetic CMAPSS-like data with realistic degradation trends.

    Returns:
        Tuple containing synthetic train, test and RUL DataFrames.
    """
    rng = np.random.default_rng(42)

    def _make_unit(unit_id: int, total_cycles: int, observed_cycles: int) -> pd.DataFrame:
        rows: list[dict[str, float]] = []
        for cycle in range(1, observed_cycles + 1):
            health = 1.0 - (cycle / total_cycles)
            trend = (1.0 - health)
            row: dict[str, float] = {
                "unit_id": float(unit_id),
                "cycle": float(cycle),
                "op_setting_1": float(rng.normal(0.0, 0.08)),
                "op_setting_2": float(rng.normal(0.0, 0.06)),
                "op_setting_3": float(rng.normal(1.0, 0.03)),
            }
            for sensor_id in range(1, 22):
                slope = (sensor_id % 5 + 1) * 0.12
                noise = rng.normal(0.0, 0.15)
                periodic = 0.6 * np.sin(cycle / (sensor_id + 2))
                base = 8.0 + sensor_id * 0.45
                row[f"sensor_{sensor_id}"] = float(base + slope * trend * 18.0 + periodic + noise)
            rows.append(row)
        return pd.DataFrame(rows)

    train_frames: list[pd.DataFrame] = []
    test_frames: list[pd.DataFrame] = []
    test_rul: list[dict[str, int]] = []

    n_train, n_test = 80, 20
    for unit_id in range(1, n_train + n_test + 1):
        total_cycles = int(rng.integers(170, 300))
        observed_cycles = total_cycles if unit_id <= n_train else int(rng.integers(90, total_cycles - 10))
        unit_df = _make_unit(unit_id, total_cycles, observed_cycles)
        if unit_id <= n_train:
            train_frames.append(unit_df)
        else:
            test_frames.append(unit_df.assign(unit_id=unit_id - n_train))
            test_rul.append({"RUL": total_cycles - observed_cycles})

    train_df = pd.concat(train_frames, ignore_index=True)
    test_df = pd.concat(test_frames, ignore_index=True)
    rul_df = pd.DataFrame(test_rul)
    return train_df, test_df, rul_df


def load_or_create_fd001() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Load CMAPSS FD001 dataset or fallback to synthetic generation.

    Returns:
        Train, test, RUL DataFrames and source mode string.
    """
    data_dir = Path(CONFIG["data_dir"])
    train_path = data_dir / "train_FD001.txt"
    test_path = data_dir / "test_FD001.txt"
    rul_path = data_dir / "RUL_FD001.txt"

    if train_path.exists() and test_path.exists() and rul_path.exists():
        return (
            _safe_read_whitespace_table(train_path),
            _safe_read_whitespace_table(test_path),
            pd.read_csv(rul_path, sep=r"\s+", header=None, names=["RUL"]).iloc[:, :1],
            "local",
        )

    downloaded_train = _download_text_file(CONFIG["download_mirrors"]["train"], train_path)
    downloaded_test = _download_text_file(CONFIG["download_mirrors"]["test"], test_path)
    downloaded_rul = _download_text_file(CONFIG["download_mirrors"]["rul"], rul_path)

    if downloaded_train and downloaded_test and downloaded_rul:
        return (
            _safe_read_whitespace_table(train_path),
            _safe_read_whitespace_table(test_path),
            pd.read_csv(rul_path, sep=r"\s+", header=None, names=["RUL"]).iloc[:, :1],
            "downloaded",
        )

    train_df, test_df, rul_df = _generate_synthetic_cmapss()
    return train_df, test_df, rul_df, "synthetic"


def add_piecewise_rul(df: pd.DataFrame, max_rul: int) -> pd.DataFrame:
    """Create clipped piecewise-linear RUL targets for each unit.

    Args:
        df: Engine lifecycle DataFrame.
        max_rul: RUL clipping threshold.

    Returns:
        DataFrame with added `RUL` column.
    """
    max_cycle = df.groupby("unit_id")["cycle"].transform("max")
    rul = max_cycle - df["cycle"]
    out = df.copy()
    out["RUL"] = np.clip(rul, 0, max_rul)
    return out


def add_test_rul(df_test: pd.DataFrame, rul_file: pd.DataFrame, max_rul: int) -> pd.DataFrame:
    """Compute true test RUL from final RUL labels and observed cycles.

    Args:
        df_test: Raw test cycles.
        rul_file: Official remaining life at last observed cycle per unit.
        max_rul: RUL clipping threshold.

    Returns:
        Test DataFrame with `RUL` target.
    """
    out = df_test.copy()
    final_cycle = out.groupby("unit_id")["cycle"].transform("max")
    unit_index = out["unit_id"].astype(int) - 1
    last_rul = rul_file.iloc[unit_index, 0].to_numpy()
    out["RUL"] = np.clip(last_rul + (final_cycle - out["cycle"]), 0, max_rul)
    return out


def _window_stats(values: np.ndarray) -> dict[str, float]:
    """Compute statistics for one sensor window.

    Args:
        values: Sensor values in a rolling window.

    Returns:
        Dictionary of statistics.
    """
    kurt = float(kurtosis(values, fisher=True, bias=False, nan_policy="omit"))
    if np.isnan(kurt):
        kurt = 0.0
    return {
        "rms": float(np.sqrt(np.mean(np.square(values)))),
        "kurtosis": kurt,
        "p2p": float(np.ptp(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
    }


def _extract_fft_features(values: np.ndarray, fft_bins: int) -> dict[str, float]:
    """Extract FFT magnitude bins from one signal window.

    Args:
        values: Input time-domain window.
        fft_bins: Number of bins to keep.

    Returns:
        Mapping from bin key to magnitude value.
    """
    centered = values - np.mean(values)
    spectrum = np.abs(np.fft.rfft(centered))
    useful = spectrum[1 : fft_bins + 1]
    feats = {f"fft_bin_{idx + 1}": float(mag) for idx, mag in enumerate(useful)}
    while len(feats) < fft_bins:
        feats[f"fft_bin_{len(feats) + 1}"] = 0.0
    return feats


def extract_window_features(df: pd.DataFrame, window_size: int, fft_bins: int) -> pd.DataFrame:
    """Build per-cycle windowed features from sensor streams.

    Args:
        df: DataFrame with raw cycles and RUL.
        window_size: Number of points per rolling window.
        fft_bins: Number of FFT bins for selected sensors.

    Returns:
        Feature DataFrame containing one row per valid cycle.
    """
    sensor_cols = [f"sensor_{i}" for i in range(1, 22)]
    fft_sensors = ["sensor_2", "sensor_3", "sensor_4"]
    rows: list[dict[str, float]] = []

    for unit_id, unit_df in df.groupby("unit_id"):
        unit_df = unit_df.sort_values("cycle").reset_index(drop=True)
        if len(unit_df) < window_size:
            continue

        for end_idx in range(window_size - 1, len(unit_df)):
            window = unit_df.iloc[end_idx - window_size + 1 : end_idx + 1]
            feature_row: dict[str, float] = {
                "unit_id": float(unit_id),
                "cycle": float(unit_df.loc[end_idx, "cycle"]),
                "RUL": float(unit_df.loc[end_idx, "RUL"]),
            }

            for sensor in sensor_cols:
                stats_map = _window_stats(window[sensor].to_numpy())
                for stat_name, value in stats_map.items():
                    feature_row[f"{sensor}_{stat_name}"] = value

            for sensor in fft_sensors:
                fft_map = _extract_fft_features(window[sensor].to_numpy(), fft_bins=fft_bins)
                for bin_name, value in fft_map.items():
                    feature_row[f"{sensor}_{bin_name}"] = value

            rows.append(feature_row)

    return pd.DataFrame(rows)


def prepare_datasets(force_rebuild: bool = False) -> dict[str, Any]:
    """Load data, engineer features, and fit scaler artifacts.

    Args:
        force_rebuild: Recompute features even if cached files exist.

    Returns:
        Dictionary with train/test features and metadata.
    """
    data_dir = Path(CONFIG["data_dir"])
    saved_dir = Path(CONFIG["saved_models_dir"])
    saved_dir.mkdir(parents=True, exist_ok=True)

    train_features_path = data_dir / "processed_train_features.csv"
    test_features_path = data_dir / "processed_test_features.csv"
    scaler_path = saved_dir / "scaler.pkl"

    if train_features_path.exists() and test_features_path.exists() and not force_rebuild:
        train_features = pd.read_csv(train_features_path)
        test_features = pd.read_csv(test_features_path)
    else:
        train_raw, test_raw, test_rul, source_mode = load_or_create_fd001()
        train_labeled = add_piecewise_rul(train_raw, max_rul=CONFIG["max_rul"])
        test_labeled = add_test_rul(test_raw, test_rul, max_rul=CONFIG["max_rul"])

        train_features = extract_window_features(
            train_labeled,
            window_size=CONFIG["window_size"],
            fft_bins=CONFIG["fft_bins"],
        )
        test_features = extract_window_features(
            test_labeled,
            window_size=CONFIG["window_size"],
            fft_bins=CONFIG["fft_bins"],
        )

        train_features["data_source"] = source_mode
        test_features["data_source"] = source_mode
        try:
            train_features.to_csv(train_features_path, index=False)
            test_features.to_csv(test_features_path, index=False)
        except Exception as exc:
            raise RuntimeError(f"Failed to persist processed features: {exc}") from exc

    drop_cols = ["unit_id", "cycle", "RUL", "data_source"]
    available_drop_cols = [col for col in drop_cols if col in train_features.columns]
    feature_cols = [col for col in train_features.columns if col not in available_drop_cols]

    x_train = train_features[feature_cols].to_numpy(dtype=float)
    y_train = train_features["RUL"].to_numpy(dtype=float)
    x_test = test_features[feature_cols].to_numpy(dtype=float)
    y_test = test_features["RUL"].to_numpy(dtype=float)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    try:
        joblib.dump(scaler, scaler_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to save scaler at {scaler_path}: {exc}") from exc

    return {
        "train_features": train_features,
        "test_features": test_features,
        "feature_columns": feature_cols,
        "X_train_raw": x_train,
        "X_test_raw": x_test,
        "X_train_scaled": x_train_scaled,
        "X_test_scaled": x_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "scaler_path": scaler_path,
        "max_rul": CONFIG["max_rul"],
    }


def load_processed_raw_for_dashboard() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load labeled raw train/test data for Streamlit visual pages.

    Returns:
        Tuple with labeled train and labeled test DataFrames.
    """
    train_raw, test_raw, test_rul, _ = load_or_create_fd001()
    train_labeled = add_piecewise_rul(train_raw, max_rul=CONFIG["max_rul"])
    test_labeled = add_test_rul(test_raw, test_rul, max_rul=CONFIG["max_rul"])
    return train_labeled, test_labeled


if __name__ == "__main__":
    artifact = prepare_datasets(force_rebuild=False)
    print(
        f"Prepared datasets with {len(artifact['train_features'])} train windows and "
        f"{len(artifact['test_features'])} test windows."
    )
