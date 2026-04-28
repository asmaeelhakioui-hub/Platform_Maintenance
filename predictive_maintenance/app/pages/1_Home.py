"""Home page: global machine health overview."""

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
from data.simulate_stream import initialize_stream_state
from utils.metrics import health_index

inject_premium_css()

CONFIG: Dict[str, Any] = {
    "saved_dir": PROJECT_ROOT / "models" / "saved",
    "benchmark_path": PROJECT_ROOT / "models" / "saved" / "benchmark.json",
    "scaler_path": PROJECT_ROOT / "models" / "saved" / "scaler.pkl",
    "processed_test_path": PROJECT_ROOT / "data" / "processed_test_features.csv",
    "max_cards": 12,
}


@st.cache_data(show_spinner=False)
def _load_dashboard_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train/test raw data for dashboard pages.

    Returns:
        Tuple of train and test DataFrames.
    """
    return load_processed_raw_for_dashboard()


@st.cache_data(show_spinner=False)
def _load_latest_feature_rows() -> pd.DataFrame:
    """Load and return latest engineered feature row per unit.

    Returns:
        DataFrame with one latest feature row per unit.
    """
    try:
        if CONFIG["processed_test_path"].exists():
            feat_df = pd.read_csv(CONFIG["processed_test_path"])
        else:
            _, test_df = load_processed_raw_for_dashboard()
            feat_df = extract_window_features(
                test_df,
                window_size=int(PREP_CONFIG["window_size"]),
                fft_bins=int(PREP_CONFIG["fft_bins"]),
            )
    except Exception as exc:
        raise RuntimeError(f"Failed to load/compute test features: {exc}") from exc

    if feat_df.empty:
        return feat_df

    latest = feat_df.sort_values("cycle").groupby("unit_id", as_index=False).tail(1).copy()
    latest["unit_id"] = latest["unit_id"].astype(int)
    return latest


def _load_benchmark() -> Dict[str, Any]:
    """Load model benchmark metadata from disk.

    Returns:
        Benchmark dictionary.
    """
    try:
        with CONFIG["benchmark_path"].open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        st.warning(f"Benchmark not found yet ({exc}). Using fallback estimator until models are trained.")
        return {"default_model": None, "max_rul": PREP_CONFIG["max_rul"], "results": {}}


@st.cache_resource
def _load_regression_model(model_name: str):
    """Load a serialized regressor model with resource caching.

    Args:
        model_name: Model key.

    Returns:
        Deserialized model object or None if unavailable.
    """
    model_path = CONFIG["saved_dir"] / f"reg_{model_name}.pkl"
    if not model_path.exists():
        return None
    try:
        return joblib.load(model_path)
    except Exception:
        return None


@st.cache_resource
def _load_scaler_resource():
    """Load scaler artifact once for linear model inference.

    Returns:
        Scaler object or None.
    """
    if not CONFIG["scaler_path"].exists():
        return None
    try:
        return joblib.load(CONFIG["scaler_path"])
    except Exception:
        return None


def _predict_latest_rul_map(
    model_name: str,
    feature_columns: list[str],
    max_rul: float,
    fallback_map: dict[int, float],
) -> dict[int, float]:
    """Estimate latest RUL for all units in one vectorized pass.

    Args:
        model_name: Active model key.
        feature_columns: Optional ordered feature list.
        max_rul: Maximum RUL clamp.
        fallback_map: Baseline map used if model inference fails.

    Returns:
        Unit-to-predicted-RUL map.
    """
    model = _load_regression_model(model_name)
    if model is None:
        return fallback_map

    try:
        latest_features = _load_latest_feature_rows()
        if latest_features.empty:
            return fallback_map

        drop_cols = ["unit_id", "cycle", "RUL", "data_source"]
        x_df = latest_features.drop(columns=[c for c in drop_cols if c in latest_features.columns], errors="ignore")

        if feature_columns:
            for col in feature_columns:
                if col not in x_df.columns:
                    x_df[col] = 0.0
            x_df = x_df[feature_columns]

        x_input = x_df.to_numpy(dtype=float)
        if model_name in {"huber", "mlp"}:
            scaler = _load_scaler_resource()
            if scaler is not None:
                x_input = scaler.transform(x_input)

        preds = np.clip(model.predict(x_input), 0, max_rul)
        unit_ids = latest_features["unit_id"].astype(int).to_numpy()
        pred_map = {int(u): float(p) for u, p in zip(unit_ids, preds)}
        return {**fallback_map, **pred_map}
    except Exception as exc:
        st.warning(f"Fast prediction pipeline failed; using fallback RUL values. Details: {exc}")
        return fallback_map


def _status_from_rul(rul_value: float) -> tuple[str, str, str]:
    """Map RUL value to status text, color, and badge class.

    Args:
        rul_value: Predicted RUL.

    Returns:
        Tuple of status label, hex color, and CSS badge class.
    """
    if rul_value <= 30:
        return "Failing", COLORS["danger"], "badge-danger"
    if rul_value < 50:
        return "Warning", COLORS["warning"], "badge-warning"
    return "Healthy", COLORS["success"], "badge-success"


def _gauge_chart(hi_value: float, color: str, title: str) -> go.Figure:
    """Create plotly indicator gauge for Health Index.

    Args:
        hi_value: Health index value [0-100].
        color: Gauge bar color.
        title: Gauge title text.

    Returns:
        Plotly figure object.
    """
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=hi_value,
            title={"text": title, "font": {"size": 13, "color": COLORS["text_secondary"]}},
            number={"suffix": "%", "font": {"color": COLORS["text_primary"]}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": COLORS["text_muted"]},
                "bar": {"color": color, "thickness": 0.75},
                "bgcolor": "rgba(11,17,32,0.5)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 35], "color": "rgba(239,68,68,0.12)"},
                    {"range": [35, 70], "color": "rgba(245,158,11,0.10)"},
                    {"range": [70, 100], "color": "rgba(34,197,94,0.10)"},
                ],
            },
        )
    )
    fig.update_layout(
        height=210,
        margin=dict(l=20, r=20, t=36, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
    )
    return fig


# ── Page Content ─────────────────────────────────────────────────────
st.title("Vue Globale — Fleet Health")

_, test_df = _load_dashboard_data()
benchmark = _load_benchmark()
active_model = st.session_state.get("active_model", "auto")
default_model = benchmark.get("default_model") or "random_forest"
model_name = default_model if active_model == "auto" else active_model

latest_rows = test_df.sort_values("cycle").groupby("unit_id", as_index=False).tail(1)
all_unit_ids = latest_rows["unit_id"].astype(int).tolist()[: CONFIG["max_cards"]]

if not all_unit_ids:
    st.warning("No units available in test dataset.")
    st.stop()

true_rul_map = {
    int(row["unit_id"]): float(row["RUL"])
    for _, row in latest_rows.iterrows()
}
pred_rul_map = _predict_latest_rul_map(
    model_name=model_name,
    feature_columns=benchmark.get("feature_columns", []),
    max_rul=float(benchmark.get("max_rul", PREP_CONFIG["max_rul"])),
    fallback_map=true_rul_map,
)

latest_rul_values = [pred_rul_map.get(unit_id, true_rul_map.get(unit_id, 0.0)) for unit_id in all_unit_ids]

# ── Summary Metrics ──────────────────────────────────────────────────
summary_1, summary_2, summary_3 = st.columns(3)
summary_1.metric("Units Displayed", f"{len(all_unit_ids)}")
summary_2.metric("Average Estimated RUL", f"{np.mean(latest_rul_values):.1f} cycles")
summary_3.metric("Critical Units (RUL ≤ 40)", f"{int(np.sum(np.asarray(latest_rul_values) <= 40))}")

# ── RUL Ranking Chart ────────────────────────────────────────────────
ranking_df = pd.DataFrame({"unit_id": all_unit_ids, "pred_rul": latest_rul_values}).sort_values("pred_rul")
bar_colors = np.where(
    ranking_df["pred_rul"] <= 40, COLORS["danger"],
    np.where(ranking_df["pred_rul"] <= 80, COLORS["warning"], COLORS["success"]),
)
rank_fig = go.Figure(
    go.Bar(
        x=ranking_df["unit_id"].astype(str),
        y=ranking_df["pred_rul"],
        marker_color=bar_colors,
        marker_line=dict(width=0),
        hovertemplate="Unit %{x}<br>RUL: %{y:.1f} cycles<extra></extra>",
    )
)
rank_fig.update_layout(
    title="RUL Ranking Across Displayed Units",
    xaxis_title="Unit ID",
    yaxis_title="Predicted RUL",
)
apply_plotly_style(rank_fig, height=320)
st.plotly_chart(rank_fig, use_container_width=True, key="home_rul_ranking")

# ── Simulation Controls ──────────────────────────────────────────────
sim_col_1, sim_col_2 = st.columns([3, 1])
with sim_col_1:
    selected_start_unit = st.selectbox("Select unit for simulation", options=all_unit_ids, index=0)
with sim_col_2:
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    if st.button("▶ Start Simulation", use_container_width=True):
        initialize_stream_state(st.session_state, unit_id=int(selected_start_unit), delay_ms=500)
        st.session_state["selected_unit_id"] = int(selected_start_unit)
        st.success(f"Simulation initialized for unit {selected_start_unit}.")

# ── Machine Cards ────────────────────────────────────────────────────
st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

columns = st.columns(3)
for idx, unit_id in enumerate(all_unit_ids):
    pred_rul = pred_rul_map.get(unit_id, true_rul_map.get(unit_id, 0.0))
    hi = health_index(pred_rul, max_rul=benchmark.get("max_rul", PREP_CONFIG["max_rul"]))
    status, color, badge_cls = _status_from_rul(pred_rul)

    with columns[idx % 3]:
        st.markdown(
            f'<div class="glass-card" style="margin-bottom:1rem">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem">'
            f'<span style="font-weight:700;font-size:1.05rem;color:{COLORS["text_primary"]}">Unit {unit_id}</span>'
            f'<span class="badge {badge_cls}">{status}</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            _gauge_chart(hi, color=color, title="Health Index"),
            use_container_width=True,
            key=f"home_hi_gauge_{int(unit_id)}",
        )
        st.metric("Latest RUL Estimate", f"{pred_rul:.1f} cycles")
