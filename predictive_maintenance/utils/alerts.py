"""Alerting rules for anomaly and RUL-based maintenance events."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

CONFIG: Dict[str, Any] = {
    "fft_anomaly_threshold": 45.0,
    "rul_warning": 80,
    "rul_critical": 40,
    "project_root": Path(__file__).resolve().parents[1],
}


def prescription_from_rul(rul_value: float) -> str:
    """Generate maintenance recommendation text from RUL estimate.

    Args:
        rul_value: Predicted remaining cycles.

    Returns:
        Human-readable recommendation.
    """
    if rul_value > 80:
        return "No action required. Schedule routine inspection."
    if 40 < rul_value <= 80:
        return "Warning: plan preventive maintenance within next 20 cycles."
    return "CRITICAL: Immediate intervention required. Order spare parts."


def rul_severity(rul_value: float) -> str:
    """Map RUL estimate into severity classes.

    Args:
        rul_value: Predicted remaining cycles.

    Returns:
        Severity label.
    """
    if rul_value <= CONFIG["rul_critical"]:
        return "critical"
    if rul_value <= CONFIG["rul_warning"]:
        return "warning"
    return "info"


def fft_anomaly_detected(fft_values: np.ndarray, threshold: float | None = None) -> bool:
    """Determine whether FFT spectrum indicates anomalous energy peaks.

    Args:
        fft_values: Spectrum magnitude array.
        threshold: Optional override threshold.

    Returns:
        True when any frequency bin exceeds threshold.
    """
    active_threshold = threshold if threshold is not None else CONFIG["fft_anomaly_threshold"]
    return bool(np.any(np.asarray(fft_values) > active_threshold))


def make_event_entry(
    unit_id: int,
    event_type: str,
    severity: str,
    recommended_action: str,
    status: str = "open",
) -> Dict[str, Any]:
    """Create a standardized event log entry.

    Args:
        unit_id: Machine identifier.
        event_type: Type of event.
        severity: Severity label.
        recommended_action: Suggested action.
        status: Current event status.

    Returns:
        Event dictionary with timestamp.
    """
    return {
        "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "unit_id": int(unit_id),
        "event_type": event_type,
        "severity": severity,
        "recommended_action": recommended_action,
        "status": status,
    }


def evaluate_alerts(rul_value: float, fft_values: np.ndarray, fft_threshold: float) -> Tuple[bool, bool]:
    """Evaluate RUL and FFT thresholds in one place.

    Args:
        rul_value: Predicted remaining useful life.
        fft_values: Current spectrum magnitude values.
        fft_threshold: Threshold for FFT anomaly detection.

    Returns:
        Tuple of (rul_alert_triggered, fft_anomaly_triggered).
    """
    rul_trigger = rul_value <= CONFIG["rul_warning"]
    fft_trigger = fft_anomaly_detected(fft_values, threshold=fft_threshold)
    return rul_trigger, fft_trigger
