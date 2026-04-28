"""Monitoring page: live signals, statistics, and FFT anomaly view."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import kurtosis

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from app.theme import COLORS, apply_plotly_style, inject_premium_css
from data.preprocess import load_processed_raw_for_dashboard
from data.simulate_stream import get_next_stream_row, get_stream_snapshot, initialize_stream_state
from utils.alerts import evaluate_alerts, make_event_entry, prescription_from_rul, rul_severity

inject_premium_css()

CONFIG: Dict[str, Any] = {
    "signals": ["sensor_2", "sensor_3", "sensor_4"],
    "signal_labels": {"sensor_2": "Temp Proxy (S2)", "sensor_3": "Vibration (S3)", "sensor_4": "Pressure (S4)"},
    "signal_colors": {"sensor_2": COLORS["chart_5"], "sensor_3": COLORS["chart_1"], "sensor_4": COLORS["chart_3"]},
    "default_fft_threshold": 45.0,
    "stream_state_key": "stream_state",
    "event_log_key": "event_log",
    "dedup_key": "monitoring_last_event_cycle",
    "fragment_interval": "800ms",
}


@st.cache_data(show_spinner=False)
def _load_data() -> pd.DataFrame:
    """Load labeled test data used for stream visualization.

    Returns:
        Test DataFrame.
    """
    _, test_df = load_processed_raw_for_dashboard()
    return test_df


def _compute_live_stats(values: np.ndarray) -> dict[str, float]:
    """Compute basic online features for a selected stream window.

    Args:
        values: Signal values.

    Returns:
        RMS, Kurtosis and Peak-to-Peak values.
    """
    if values.size == 0:
        return {"rms": 0.0, "kurtosis": 0.0, "p2p": 0.0}
    k = float(kurtosis(values, fisher=True, bias=False, nan_policy="omit"))
    if np.isnan(k):
        k = 0.0
    return {
        "rms": float(np.sqrt(np.mean(np.square(values)))),
        "kurtosis": k,
        "p2p": float(np.ptp(values)),
    }


def _build_fft(sensor_values: np.ndarray, bins: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Build FFT magnitude bins for visualization.

    Args:
        sensor_values: Time-domain signal values.
        bins: Number of bins to retain.

    Returns:
        Frequency indices and magnitudes.
    """
    if sensor_values.size < 2:
        return np.arange(bins), np.zeros(bins)
    centered = sensor_values - np.mean(sensor_values)
    mag = np.abs(np.fft.rfft(centered))[1 : bins + 1]
    if mag.size < bins:
        mag = np.pad(mag, (0, bins - mag.size))
    return np.arange(1, bins + 1), mag


def _append_monitoring_events(
    unit_id: int,
    snapshot: pd.DataFrame,
    fft_mag: np.ndarray,
    fft_threshold: float,
) -> None:
    """Append log entries when RUL/FFT thresholds are crossed.

    Args:
        unit_id: Active unit identifier.
        snapshot: Current streamed snapshot.
        fft_mag: FFT magnitudes.
        fft_threshold: Active FFT threshold.
    """
    latest_rul = float(snapshot["RUL"].iloc[-1]) if "RUL" in snapshot.columns else 0.0
    rul_trigger, fft_trigger = evaluate_alerts(latest_rul, fft_mag, fft_threshold)
    event_cycle = int(snapshot["cycle"].iloc[-1])
    dedup = st.session_state[CONFIG["dedup_key"]]

    if fft_trigger and dedup.get("anomaly") != event_cycle:
        st.session_state[CONFIG["event_log_key"]].append(
            make_event_entry(
                unit_id=unit_id,
                event_type="Anomaly Detected",
                severity="warning",
                recommended_action="Inspect vibration harmonics and rotating components.",
            )
        )
        dedup["anomaly"] = event_cycle

    if rul_trigger and dedup.get("rul_alert") != event_cycle:
        st.session_state[CONFIG["event_log_key"]].append(
            make_event_entry(
                unit_id=unit_id,
                event_type="RUL Alert",
                severity=rul_severity(latest_rul),
                recommended_action=prescription_from_rul(latest_rul),
            )
        )
        dedup["rul_alert"] = event_cycle


# ── Page Content ─────────────────────────────────────────────────────
st.title("Monitoring — Real-Time")

test_df = _load_data()
unit_options = sorted(test_df["unit_id"].dropna().astype(int).unique().tolist())
default_unit = int(st.session_state.get("selected_unit_id") or unit_options[0])
if default_unit not in unit_options:
    default_unit = unit_options[0]

selected_unit = st.selectbox(
    "Unit for live stream",
    options=unit_options,
    index=unit_options.index(default_unit),
)

if CONFIG["stream_state_key"] not in st.session_state:
    initialize_stream_state(st.session_state, unit_id=int(selected_unit), delay_ms=500)
    st.session_state["selected_unit_id"] = int(selected_unit)

stream_state = st.session_state[CONFIG["stream_state_key"]]
if int(stream_state.get("unit_id", selected_unit)) != int(selected_unit):
    initialize_stream_state(st.session_state, unit_id=int(selected_unit), delay_ms=500)
    st.session_state["selected_unit_id"] = int(selected_unit)

if CONFIG["event_log_key"] not in st.session_state:
    st.session_state[CONFIG["event_log_key"]] = []
if CONFIG["dedup_key"] not in st.session_state:
    st.session_state[CONFIG["dedup_key"]] = {}

state = st.session_state[CONFIG["stream_state_key"]]
unit_id = int(state.get("unit_id", selected_unit))
fft_threshold = st.sidebar.slider(
    "FFT anomaly threshold",
    min_value=5.0,
    max_value=120.0,
    value=CONFIG["default_fft_threshold"],
    step=1.0,
)
run_stream = st.sidebar.toggle("Run stream", value=bool(state.get("is_running", True)))
state["is_running"] = run_stream

# ── Control Bar ──────────────────────────────────────────────────────
ctrl_1, ctrl_2, ctrl_3 = st.columns([3, 1, 1])
with ctrl_1:
    st.markdown(
        f'<div class="stat-card" style="min-height:auto;padding:0.6rem 1rem">'
        f'<span style="color:{COLORS["text_secondary"]};font-size:0.85rem">'
        f'Live channels: <b style="color:{COLORS["chart_5"]}">S2</b> temperature · '
        f'<b style="color:{COLORS["chart_1"]}">S3</b> vibration · '
        f'<b style="color:{COLORS["chart_3"]}">S4</b> pressure'
        f'</span></div>',
        unsafe_allow_html=True,
    )
with ctrl_2:
    if st.button("⟲ Reset", use_container_width=True):
        initialize_stream_state(st.session_state, unit_id=unit_id, delay_ms=int(state.get("delay_ms", 500)))
with ctrl_3:
    if st.button("⏭ +1 Cycle", use_container_width=True):
        get_next_stream_row(st.session_state)


@st.fragment(run_every=CONFIG["fragment_interval"])
def _live_monitoring_fragment() -> None:
    """Render and update only the monitoring area.

    This avoids full-page reruns and reduces visual flicker.
    """
    local_state = st.session_state[CONFIG["stream_state_key"]]
    local_unit_id = int(local_state.get("unit_id", selected_unit))

    if local_state.get("is_running", False):
        next_row = get_next_stream_row(st.session_state)
        if next_row is None:
            local_state["is_running"] = False

    snapshot = get_stream_snapshot(st.session_state)
    if snapshot.empty:
        st.info("No streamed samples yet. Use Reset or +1 Cycle to begin.")
        return

    # ── Signal Chart ─────────────────────────────────────────────────
    plot_df = snapshot[["cycle", *CONFIG["signals"]]].copy()
    line_fig = go.Figure()
    for sensor in CONFIG["signals"]:
        line_fig.add_trace(go.Scatter(
            x=plot_df["cycle"],
            y=plot_df[sensor],
            mode="lines",
            name=CONFIG["signal_labels"][sensor],
            line=dict(color=CONFIG["signal_colors"][sensor], width=2),
            hovertemplate=f"{CONFIG['signal_labels'][sensor]}<br>Cycle: %{{x}}<br>Value: %{{y:.3f}}<extra></extra>",
        ))
    line_fig.update_layout(title=f"Live Sensor Stream — Unit {local_unit_id}")
    apply_plotly_style(line_fig, height=400)
    st.plotly_chart(line_fig, use_container_width=True, key=f"monitor_line_{local_unit_id}")

    # ── Live Stats ───────────────────────────────────────────────────
    window = snapshot.tail(min(len(snapshot), 30))
    stats_vals = _compute_live_stats(window["sensor_3"].to_numpy(dtype=float))
    s1, s2, s3 = st.columns(3)
    s1.metric("RMS (S3)", f"{stats_vals['rms']:.3f}")
    s2.metric("Kurtosis (S3)", f"{stats_vals['kurtosis']:.3f}")
    s3.metric("Peak-to-Peak (S3)", f"{stats_vals['p2p']:.3f}")

    # ── FFT Spectrum ─────────────────────────────────────────────────
    freq_bins, fft_mag = _build_fft(window["sensor_3"].to_numpy(dtype=float))
    anomaly = bool(np.any(fft_mag > fft_threshold))
    bar_color = COLORS["danger"] if anomaly else COLORS["chart_1"]

    fft_fig = go.Figure(go.Bar(
        x=freq_bins,
        y=fft_mag,
        marker_color=bar_color,
        marker_line=dict(width=0),
        hovertemplate="Bin %{x}<br>Magnitude: %{y:.2f}<extra></extra>",
    ))
    fft_fig.add_hline(
        y=fft_threshold,
        line_dash="dash",
        line_color=COLORS["warning"],
        annotation_text=f"Threshold ({fft_threshold:.0f})",
        annotation_font=dict(color=COLORS["warning"], size=11),
    )
    fft_fig.update_layout(title=f"FFT Spectrum — Unit {local_unit_id}")
    apply_plotly_style(fft_fig, height=350)
    st.plotly_chart(fft_fig, use_container_width=True, key=f"monitor_fft_{local_unit_id}")

    _append_monitoring_events(local_unit_id, snapshot=snapshot, fft_mag=fft_mag, fft_threshold=fft_threshold)

    if anomaly:
        st.error("⚠ FFT anomaly detected — one or more frequency bins exceed threshold.")
    else:
        st.success("✓ Spectrum within nominal threshold.")


_live_monitoring_fragment()
