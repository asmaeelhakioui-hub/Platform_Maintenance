"""Streamlit main entry point for Predictive Maintenance Platform."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from app.theme import COLORS, apply_plotly_style, inject_premium_css

CONFIG: Dict[str, Any] = {
    "app_title": "Predictive Maintenance Platform",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
    "page_icon": "\U0001f6e0\ufe0f",
    "benchmark_path": PROJECT_ROOT / "models" / "saved" / "benchmark.json",
}

st.set_page_config(
    page_title=CONFIG["app_title"],
    page_icon=CONFIG["page_icon"],
    layout=CONFIG["layout"],
    initial_sidebar_state=CONFIG["initial_sidebar_state"],
)

inject_premium_css()


@st.cache_data(show_spinner=False)
def _load_benchmark() -> dict[str, Any]:
    """Load benchmark metadata for main page documentation.

    Returns:
        Parsed benchmark dictionary or fallback empty structure.
    """
    try:
        with CONFIG["benchmark_path"].open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"results": {}, "best_model": "n/a", "default_model": "n/a"}


def _architecture_figure() -> go.Figure:
    """Create an architecture overview diagram for the project.

    Returns:
        Plotly Sankey figure.
    """
    labels = [
        "CMAPSS FD001",
        "Preprocessing",
        "Feature Engineering",
        "Classifier (RF/SVM)",
        "Regressors (5)",
        "Monitoring",
        "IA Lab",
        "Prognosis",
        "Maintenance Log",
    ]
    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="snap",
                node=dict(
                    label=labels,
                    pad=15,
                    thickness=18,
                    color=[
                        COLORS["chart_1"], COLORS["chart_2"], COLORS["accent_blue"],
                        COLORS["chart_3"], COLORS["chart_4"], COLORS["chart_6"],
                        COLORS["chart_5"], COLORS["chart_1"], COLORS["chart_3"],
                    ],
                ),
                link=dict(
                    source=[0, 1, 2, 2, 4, 4, 4, 5],
                    target=[1, 2, 3, 4, 5, 6, 7, 8],
                    value=[10, 10, 5, 8, 5, 4, 5, 4],
                    color="rgba(56, 189, 248, 0.12)",
                ),
            )
        ]
    )
    return apply_plotly_style(fig, height=420)


def _execution_figure() -> go.Figure:
    """Create an execution flow picture for training and deployment.

    Returns:
        Plotly funnel figure.
    """
    fig = go.Figure(
        go.Funnel(
            y=[
                "Data Loading",
                "Feature Extraction",
                "Classifier Training",
                "Regressor Benchmark",
                "Artifact Saving",
                "Dashboard Runtime",
            ],
            x=[100, 92, 88, 85, 84, 82],
            textinfo="value+percent initial",
            marker=dict(color=[
                COLORS["chart_1"], COLORS["accent_blue"], COLORS["chart_3"],
                COLORS["chart_4"], COLORS["chart_2"], COLORS["chart_5"],
            ]),
        )
    )
    return apply_plotly_style(fig, height=420)


if "event_log" not in st.session_state:
    st.session_state["event_log"] = []
if "active_model" not in st.session_state:
    st.session_state["active_model"] = "auto"
if "selected_unit_id" not in st.session_state:
    st.session_state["selected_unit_id"] = None

# ── Hero Banner ──────────────────────────────────────────────────────
st.markdown(
    '<div class="hero-banner animate-in">'
    '<div class="hero-title">Predictive Maintenance Platform</div>'
    '<div class="hero-sub">'
    "Real-time monitoring, diagnosis, and RUL prognosis for CMAPSS turbofan engines.<br/>"
    "ENSAM Meknes — 4th Year AI | Course Project (Prof. ZAKI Smail)"
    "</div>"
    "</div>",
    unsafe_allow_html=True,
)

# ── Status Cards ─────────────────────────────────────────────────────
col_a, col_b, col_c = st.columns(3, gap="large")
with col_a:
    st.markdown(
        '<div class="stat-card animate-in animate-in-delay-1">'
        '<div class="stat-label">Data Source</div>'
        '<div class="stat-value stat-accent">NASA CMAPSS FD001</div>'
        "</div>",
        unsafe_allow_html=True,
    )
with col_b:
    st.markdown(
        '<div class="stat-card animate-in animate-in-delay-2">'
        '<div class="stat-label">Pipeline</div>'
        '<div class="stat-value">Live Monitoring + AI Prognosis</div>'
        "</div>",
        unsafe_allow_html=True,
    )
with col_c:
    st.markdown(
        '<div class="stat-card animate-in animate-in-delay-3">'
        '<div class="stat-label">Runtime</div>'
        '<div class="stat-value">CPU-Only, Streamlit Multipage</div>'
        "</div>",
        unsafe_allow_html=True,
    )

st.info(
    "Navigate from the sidebar to Home, Monitoring, IA Lab, Prognosis, Log, and Assistant. "
    "The app will still display fallback insights if a model artifact is missing."
)

# ── Documentation Tabs ───────────────────────────────────────────────
st.markdown("### Project Documentation")
benchmark = _load_benchmark()

doc_1, doc_2, doc_3 = st.tabs(["Architecture", "Execution Flow", "Project Notes"])

with doc_1:
    st.plotly_chart(_architecture_figure(), use_container_width=True, key="main_architecture_picture")

with doc_2:
    st.plotly_chart(_execution_figure(), use_container_width=True, key="main_execution_picture")

with doc_3:
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown(
            '<div class="doc-card">'
            "<b>Training Pipeline</b><br/>"
            "1) <code>preprocess.py</code> builds RMS / Kurtosis / P2P / FFT features<br/>"
            "2) <code>train_classifier.py</code> produces RF / SVM diagnostics<br/>"
            "3) <code>train_regressor.py</code> benchmarks 5 RUL models and selects best by RMSE"
            "</div>",
            unsafe_allow_html=True,
        )
    with col_r:
        st.markdown(
            '<div class="doc-card">'
            "<b>Dashboard Pages</b><br/>"
            "• Home — fleet health cards and simulation entry<br/>"
            "• Monitoring — live S2/S3/S4 streams + FFT anomalies<br/>"
            "• IA Lab — benchmark tables and confusion matrices<br/>"
            "• Prognosis — RUL analytics and prescriptions<br/>"
            "• Log — maintenance events and resolution workflow<br/>"
            "• Assistant — AI-powered expert chatbot"
            "</div>",
            unsafe_allow_html=True,
        )

    st.caption(
        f"Best model: {benchmark.get('best_model', 'n/a')} | "
        f"Default model: {benchmark.get('default_model', 'n/a')}"
    )
