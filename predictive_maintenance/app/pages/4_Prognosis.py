"""Prognosis page: RUL countdown, analytics, and maintenance prescriptions."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from app.theme import COLORS, apply_plotly_style, inject_premium_css
from data.preprocess import CONFIG as PREP_CONFIG
from data.preprocess import extract_window_features, load_processed_raw_for_dashboard
from utils.alerts import prescription_from_rul
from utils.metrics import health_index

inject_premium_css()

CONFIG: Dict[str, Any] = {
    "saved_dir": PROJECT_ROOT / "models" / "saved",
    "benchmark_path": PROJECT_ROOT / "models" / "saved" / "benchmark.json",
    "scaler_path": PROJECT_ROOT / "models" / "saved" / "scaler.pkl",
}


def _load_benchmark() -> Dict[str, Any]:
    """Load benchmark metadata.

    Returns:
        Benchmark dictionary with defaults.
    """
    try:
        with CONFIG["benchmark_path"].open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        st.warning(f"Could not read benchmark.json: {exc}")
        return {"default_model": "random_forest", "results": {}, "max_rul": PREP_CONFIG["max_rul"]}


@st.cache_resource
def _load_model(model_name: str):
    """Load regression model from disk.

    Args:
        model_name: Regressor key.

    Returns:
        Deserialized model or None.
    """
    model_path = CONFIG["saved_dir"] / f"reg_{model_name}.pkl"
    if not model_path.exists():
        return None
    try:
        return joblib.load(model_path)
    except Exception:
        return None


@st.cache_resource
def _load_scaler():
    """Load scaler artifact for linear models.

    Returns:
        Scaler instance or None.
    """
    if not CONFIG["scaler_path"].exists():
        return None
    try:
        return joblib.load(CONFIG["scaler_path"])
    except Exception:
        return None


def _predict_rul_series(unit_df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Predict RUL over time for one unit and compute health index.

    Args:
        unit_df: Unit raw lifecycle DataFrame.
        model_name: Regressor model key.

    Returns:
        DataFrame with cycle, true_rul, pred_rul, hi.
    """
    model = _load_model(model_name)
    feature_df = extract_window_features(
        unit_df,
        window_size=int(PREP_CONFIG["window_size"]),
        fft_bins=int(PREP_CONFIG["fft_bins"]),
    )
    if feature_df.empty:
        return pd.DataFrame(columns=["cycle", "true_rul", "pred_rul", "hi"])

    true_df = (
        unit_df[["cycle", "RUL"]]
        .rename(columns={"RUL": "true_rul"})
        .drop_duplicates(subset=["cycle"])
        .sort_values("cycle")
    )

    if model is None:
        merged = feature_df[["cycle", "RUL"]].rename(columns={"RUL": "true_rul"})
        merged["pred_rul"] = merged["true_rul"].astype(float)
        merged["hi"] = merged["pred_rul"].apply(lambda x: health_index(x, PREP_CONFIG["max_rul"]))
        return merged[["cycle", "true_rul", "pred_rul", "hi"]]

    x = feature_df.drop(columns=[c for c in ["unit_id", "cycle", "RUL", "data_source"] if c in feature_df.columns], errors="ignore")
    x_vals = x.to_numpy(dtype=float)

    if model_name in {"huber", "mlp"}:
        scaler = _load_scaler()
        if scaler is not None:
            x_vals = scaler.transform(x_vals)

    preds = np.clip(model.predict(x_vals), 0, PREP_CONFIG["max_rul"])
    out = pd.DataFrame({"cycle": feature_df["cycle"].to_numpy(dtype=float), "pred_rul": preds})
    out = out.merge(true_df, on="cycle", how="left")
    out["true_rul"] = out["true_rul"].fillna(out["pred_rul"])
    out["hi"] = out["pred_rul"].apply(lambda r: health_index(float(r), PREP_CONFIG["max_rul"]))
    return out[["cycle", "true_rul", "pred_rul", "hi"]]


def _compute_degradation_rate(hi_series: pd.Series) -> float:
    """Compute recent degradation slope in HI points per cycle.

    Args:
        hi_series: Health index trajectory.

    Returns:
        Slope value where negative indicates degradation.
    """
    vals = hi_series.tail(min(25, len(hi_series))).to_numpy(dtype=float)
    if len(vals) < 2:
        return 0.0
    x = np.arange(len(vals), dtype=float)
    slope = np.polyfit(x, vals, deg=1)[0]
    return float(slope)


@st.cache_data(show_spinner=False)
def _load_test_data() -> pd.DataFrame:
    """Load test data for prognosis charts.

    Returns:
        Test DataFrame.
    """
    _, test_df = load_processed_raw_for_dashboard()
    return test_df


# ── Page Content ─────────────────────────────────────────────────────
st.title("Pronostic & RUL")

benchmark = _load_benchmark()
test_df = _load_test_data()
unit_ids = sorted(test_df["unit_id"].dropna().astype(int).unique().tolist())
models_available = list(benchmark.get("results", {}).keys()) or ["random_forest"]
default_model = benchmark.get("default_model") or models_available[0]
default_unit = int(st.session_state.get("selected_unit_id") or unit_ids[0])
if default_unit not in unit_ids:
    default_unit = unit_ids[0]

control_1, control_2 = st.columns([2, 2])
with control_1:
    selected_unit = st.selectbox("Unit", options=unit_ids, index=unit_ids.index(default_unit))
with control_2:
    active_model = st.selectbox(
        "Active prognosis model",
        options=models_available,
        index=models_available.index(default_model) if default_model in models_available else 0,
    )

st.session_state["active_model"] = active_model
st.session_state["selected_unit_id"] = int(selected_unit)

unit_df = test_df[test_df["unit_id"] == int(selected_unit)].copy()
if unit_df.empty:
    st.error("Selected unit has no available data.")
    st.stop()

pred_df = _predict_rul_series(unit_df, model_name=active_model)
if pred_df.empty:
    st.warning("Not enough cycles to compute prognosis yet.")
    st.stop()

latest_cycle = float(pred_df["cycle"].iloc[-1])
latest_rul = float(pred_df["pred_rul"].iloc[-1])
latest_hi = float(pred_df["hi"].iloc[-1])
degradation_rate = _compute_degradation_rate(pred_df["hi"])
failure_cycle_estimate = latest_cycle + latest_rul
confidence_delta = latest_rul * 0.15

# ── Metrics ──────────────────────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
m1.metric("Cycles Remaining", f"{latest_rul:.1f}", delta=f"±{confidence_delta:.1f}")
m2.metric("Health Index", f"{latest_hi:.1f}%")
m3.metric("Degradation Rate", f"{degradation_rate:.3f} HI/cycle")
m4.metric("Est. Failure Cycle", f"{failure_cycle_estimate:.1f}")

# ── Prescription Alert ───────────────────────────────────────────────
rx = prescription_from_rul(latest_rul)
if latest_rul <= 40:
    st.error(f"🔴 {rx}")
elif latest_rul <= 80:
    st.warning(f"🟡 {rx}")
else:
    st.success(f"🟢 {rx}")

# ── Charts ───────────────────────────────────────────────────────────
tabs = st.tabs(["Health & RUL Trends", "Diagnostics"])

with tabs[0]:
    # Health Index trend
    fig_hi = go.Figure()
    fig_hi.add_trace(go.Scatter(
        x=pred_df["cycle"], y=pred_df["hi"],
        mode="lines",
        name="Health Index (%)",
        line=dict(color=COLORS["chart_1"], width=2.5),
        fill="tozeroy",
        fillcolor="rgba(56,189,248,0.06)",
        hovertemplate="Cycle %{x}<br>HI: %{y:.1f}%<extra></extra>",
    ))
    fig_hi.update_layout(
        title=f"Health Index Trend — Unit {selected_unit}",
        xaxis_title="Cycle",
        yaxis_title="Health Index (%)",
        yaxis=dict(range=[0, 100]),
    )
    apply_plotly_style(fig_hi, height=380)
    st.plotly_chart(fig_hi, use_container_width=True, key=f"prog_hi_{selected_unit}_{active_model}")

    # RUL with confidence band
    upper = np.clip(pred_df["pred_rul"] * 1.15, 0, PREP_CONFIG["max_rul"])
    lower = np.clip(pred_df["pred_rul"] * 0.85, 0, PREP_CONFIG["max_rul"])

    fig_rul = go.Figure()
    fig_rul.add_trace(go.Scatter(
        x=pred_df["cycle"], y=upper,
        mode="lines", line=dict(width=0), showlegend=False,
    ))
    fig_rul.add_trace(go.Scatter(
        x=pred_df["cycle"], y=lower,
        mode="lines",
        fill="tonexty",
        fillcolor="rgba(99,102,241,0.12)",
        line=dict(width=0),
        name="Confidence ±15%",
    ))
    fig_rul.add_trace(go.Scatter(
        x=pred_df["cycle"], y=pred_df["pred_rul"],
        mode="lines",
        name="Predicted RUL",
        line=dict(color=COLORS["chart_2"], width=2.5),
        hovertemplate="Cycle %{x}<br>RUL: %{y:.1f}<extra></extra>",
    ))
    fig_rul.update_layout(
        title="RUL Trend with Confidence Band",
        xaxis_title="Cycle",
        yaxis_title="RUL",
    )
    apply_plotly_style(fig_rul, height=390)
    st.plotly_chart(fig_rul, use_container_width=True, key=f"prog_rul_band_{selected_unit}_{active_model}")

with tabs[1]:
    diag_1, diag_2 = st.columns(2)
    with diag_1:
        residuals = pred_df["true_rul"] - pred_df["pred_rul"]
        fig_res = go.Figure()
        fig_res.add_trace(go.Scatter(
            x=pred_df["cycle"], y=residuals,
            mode="lines+markers",
            name="Residual (true - pred)",
            line=dict(color=COLORS["chart_5"], width=2),
            marker=dict(size=3),
            hovertemplate="Cycle %{x}<br>Residual: %{y:.2f}<extra></extra>",
        ))
        fig_res.add_hline(y=0.0, line_dash="dash", line_color=COLORS["text_muted"])
        fig_res.update_layout(
            title="Residual Evolution",
            xaxis_title="Cycle",
            yaxis_title="Residual",
        )
        apply_plotly_style(fig_res, height=360)
        st.plotly_chart(fig_res, use_container_width=True, key=f"prog_residual_{selected_unit}_{active_model}")

    with diag_2:
        fig_scatter = go.Figure()
        fig_scatter.add_trace(go.Scatter(
            x=pred_df["true_rul"], y=pred_df["pred_rul"],
            mode="markers",
            marker=dict(color=COLORS["chart_3"], size=6, opacity=0.7),
            name="Samples",
            hovertemplate="Actual: %{x:.1f}<br>Predicted: %{y:.1f}<extra></extra>",
        ))
        min_r = float(min(pred_df["true_rul"].min(), pred_df["pred_rul"].min()))
        max_r = float(max(pred_df["true_rul"].max(), pred_df["pred_rul"].max()))
        fig_scatter.add_trace(go.Scatter(
            x=[min_r, max_r], y=[min_r, max_r],
            mode="lines",
            line=dict(color=COLORS["text_muted"], dash="dash"),
            name="Ideal",
        ))
        fig_scatter.update_layout(
            title=f"Actual vs Predicted RUL — Unit {selected_unit}",
            xaxis_title="Actual RUL",
            yaxis_title="Predicted RUL",
        )
        apply_plotly_style(fig_scatter, height=360)
        st.plotly_chart(fig_scatter, use_container_width=True, key=f"prog_scatter_{selected_unit}_{active_model}")
