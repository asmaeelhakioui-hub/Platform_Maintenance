"""IA Lab page: model benchmark, diagnostics, and confusion matrices."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from app.theme import COLORS, apply_plotly_style, inject_premium_css, plotly_template

inject_premium_css()

CONFIG: Dict[str, Any] = {
    "saved_dir": PROJECT_ROOT / "models" / "saved",
    "benchmark_path": PROJECT_ROOT / "models" / "saved" / "benchmark.json",
    "classifier_metrics_path": PROJECT_ROOT / "models" / "saved" / "classifier_metrics.json",
    "predictions_path": PROJECT_ROOT / "models" / "saved" / "regression_predictions.npz",
}


def _load_json(path: Path, fallback: Dict[str, Any]) -> Dict[str, Any]:
    """Load JSON safely with fallback.

    Args:
        path: File path.
        fallback: Fallback dict on failure.

    Returns:
        Parsed dict or fallback.
    """
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        st.warning(f"Could not load {path.name}: {exc}")
        return fallback


def _load_predictions(path: Path) -> dict[str, np.ndarray]:
    """Load prediction cache for actual-vs-predicted visuals.

    Args:
        path: NPZ path.

    Returns:
        Mapping with y_true and per-model predictions.
    """
    if not path.exists():
        st.warning("Prediction cache missing. Run regressor training first.")
        return {}
    try:
        npz = np.load(path)
        return {key: npz[key] for key in npz.files}
    except Exception as exc:
        st.error(f"Failed to load prediction cache: {exc}")
        return {}


def _confusion_heatmap(cm: list[list[int]], title: str):
    """Build annotated confusion matrix heatmap.

    Args:
        cm: 2x2 confusion matrix.
        title: Figure title.

    Returns:
        Plotly figure.
    """
    z = np.array(cm)
    fig = ff.create_annotated_heatmap(
        z=z,
        x=["Pred Failing", "Pred Healthy"],
        y=["True Failing", "True Healthy"],
        annotation_text=z.astype(str),
        colorscale=[
            [0.0, "rgb(11,17,32)"],
            [0.5, "rgb(23,80,109)"],
            [1.0, "rgb(56,189,248)"],
        ],
        showscale=True,
    )
    fig.update_layout(
        title=title,
        height=350,
        **{k: v for k, v in plotly_template().items() if k != "height"},
    )
    return fig


# ── Page Content ─────────────────────────────────────────────────────
st.title("IA Lab — Benchmark & Diagnostics")

benchmark = _load_json(CONFIG["benchmark_path"], fallback={"results": {}, "best_model": None})
classifier_metrics = _load_json(CONFIG["classifier_metrics_path"], fallback={})
pred_cache = _load_predictions(CONFIG["predictions_path"])

rows = []
for model_name, metrics in benchmark["results"].items():
    rows.append(
        {
            "Model": model_name,
            "MAE": metrics.get("MAE", np.nan),
            "RMSE": metrics.get("RMSE", np.nan),
            "R²": metrics.get("R2", np.nan),
            "Training Time (s)": metrics.get("training_time_sec", np.nan),
        }
    )

df_bench = pd.DataFrame(rows).sort_values("RMSE", ascending=True)
best_model = benchmark.get("best_model")

st.markdown("### RUL Model Comparison")


def _highlight_best(row: pd.Series) -> list[str]:
    """Highlight best row in table style.

    Args:
        row: Input row.

    Returns:
        CSS styles.
    """
    is_best = row.get("Model", "") == best_model
    style = (
        f"background-color: rgba(34,197,94,0.12); color: {COLORS['text_primary']}; font-weight: 600"
        if is_best
        else ""
    )
    return [style] * len(row)

if df_bench.empty:
    placeholder = pd.DataFrame(
        {
            "Model": ["huber", "decision_tree", "mlp", "random_forest", "xgb"],
            "MAE": [np.nan] * 5,
            "RMSE": [np.nan] * 5,
            "R²": [np.nan] * 5,
            "Training Time (s)": [np.nan] * 5,
        }
    )
    st.dataframe(placeholder, use_container_width=True)
    st.info("Benchmark artifacts are not available yet. Run training scripts to populate this table.")
else:
    st.dataframe(df_bench.style.apply(_highlight_best, axis=1), use_container_width=True)

    if best_model:
        best_metrics = benchmark["results"].get(best_model, {})
        m1, m2, m3 = st.columns(3)
        m1.metric("Best Model", best_model.replace("_", " ").title())
        m2.metric("Best RMSE", f"{best_metrics.get('RMSE', 0):.3f}")
        m3.metric("Best R²", f"{best_metrics.get('R2', 0):.4f}")

# ── Prediction Analytics ─────────────────────────────────────────────
if pred_cache:
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    st.markdown("### Prediction Analytics")

    selectable_models = [col for col in pred_cache.keys() if col != "y_true"]
    selected_model = st.selectbox("Select model for prediction analysis", selectable_models)
    y_true = pred_cache["y_true"]
    y_pred = pred_cache[selected_model]

    col1, col2 = st.columns(2)
    with col1:
        scatter = go.Figure()
        scatter.add_trace(go.Scatter(
            x=y_true,
            y=y_pred,
            mode="markers",
            marker=dict(color=COLORS["chart_1"], size=5, opacity=0.6),
            name="Samples",
            hovertemplate="Actual: %{x:.1f}<br>Predicted: %{y:.1f}<extra></extra>",
        ))
        scatter.add_shape(
            type="line",
            x0=y_true.min(), y0=y_true.min(),
            x1=y_true.max(), y1=y_true.max(),
            line=dict(color=COLORS["danger"], dash="dash", width=1.5),
        )
        scatter.update_layout(
            title=f"Actual vs Predicted — {selected_model}",
            xaxis_title="Actual RUL",
            yaxis_title="Predicted RUL",
        )
        apply_plotly_style(scatter, height=420)
        st.plotly_chart(scatter, use_container_width=True)

    with col2:
        residuals = y_true - y_pred
        hist = go.Figure(go.Histogram(
            x=residuals,
            nbinsx=40,
            marker_color=COLORS["chart_2"],
            marker_line=dict(width=0),
            hovertemplate="Residual: %{x:.1f}<br>Count: %{y}<extra></extra>",
        ))
        hist.add_vline(x=0, line_dash="dash", line_color=COLORS["text_muted"])
        hist.update_layout(
            title=f"Residual Distribution — {selected_model}",
            xaxis_title="Residual (Actual - Predicted)",
            yaxis_title="Count",
        )
        apply_plotly_style(hist, height=420)
        st.plotly_chart(hist, use_container_width=True)
else:
    st.info("Prediction plots will appear here after regression training generates regression_predictions.npz.")

# ── Classifier Confusion Matrices ────────────────────────────────────
st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
st.markdown("### Classifier Confusion Matrices")

cm_cols = st.columns(2)
for idx, clf_name in enumerate(["rf", "svm"]):
    clf_data = classifier_metrics.get(clf_name)
    with cm_cols[idx]:
        if not clf_data:
            st.info(f"No metrics found for classifier: {clf_name}")
            continue
        st.plotly_chart(
            _confusion_heatmap(clf_data["confusion_matrix"], title=f"{clf_name.upper()} Confusion Matrix"),
            use_container_width=True,
        )
        st.markdown(
            f'<div class="stat-card" style="min-height:auto;padding:0.6rem 0.9rem;font-size:0.82rem">'
            f'<span style="color:{COLORS["text_secondary"]}">'
            f'Accuracy=<b style="color:{COLORS["text_primary"]}">{clf_data["accuracy"]:.3f}</b> · '
            f'Precision=<b style="color:{COLORS["text_primary"]}">{clf_data["precision"]:.3f}</b> · '
            f'Recall=<b style="color:{COLORS["text_primary"]}">{clf_data["recall"]:.3f}</b> · '
            f'F1=<b style="color:{COLORS["text_primary"]}">{clf_data["f1"]:.3f}</b>'
            f'</span></div>',
            unsafe_allow_html=True,
        )
