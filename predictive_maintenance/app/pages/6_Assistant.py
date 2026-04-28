"""AI Assistant page: intelligent expert chatbot for predictive maintenance."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from app.theme import COLORS, inject_premium_css

inject_premium_css()

CONFIG: Dict[str, Any] = {
    "benchmark_path": PROJECT_ROOT / "models" / "saved" / "benchmark.json",
    "classifier_metrics_path": PROJECT_ROOT / "models" / "saved" / "classifier_metrics.json",
    "max_history": 50,
    "default_model": "llama-3.3-70b-versatile",
}

GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
]

# ── Extra CSS for chat-specific elements ─────────────────────────────
st.markdown(
    """
    <style>
        .assistant-header {
            display: flex;
            align-items: center;
            gap: 0.9rem;
            padding: 1.2rem 1.5rem;
            border: 1px solid var(--border-accent);
            border-radius: var(--radius-xl);
            background:
                radial-gradient(ellipse at 85% 20%, rgba(56, 189, 248, 0.10), transparent 50%),
                radial-gradient(ellipse at 15% 80%, rgba(99, 102, 241, 0.06), transparent 50%),
                linear-gradient(160deg, rgba(17, 26, 46, 0.95), rgba(6, 10, 19, 0.92));
            backdrop-filter: blur(20px);
            box-shadow:
                0 0 50px -18px rgba(56, 189, 248, 0.15),
                inset 0 1px 0 rgba(255, 255, 255, 0.03);
            margin-bottom: 1.2rem;
            animation: fade-in 0.5s cubic-bezier(0.4, 0, 0.2, 1) both;
        }
        .assistant-avatar {
            width: 56px;
            height: 56px;
            border-radius: 16px;
            background: linear-gradient(135deg, #38bdf8 0%, #6366f1 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.6rem;
            flex-shrink: 0;
            box-shadow: 0 0 24px -6px rgba(56, 189, 248, 0.35);
        }
        .assistant-info h3 {
            margin: 0;
            font-size: 1.2rem;
            font-weight: 750;
            background: linear-gradient(135deg, #f0f6fc, #38bdf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            line-height: 1.3;
        }
        .assistant-info p {
            margin: 0.2rem 0 0 0;
            font-size: 0.82rem;
            color: var(--text-2);
        }
        .status-dot {
            display: inline-block;
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #22c55e;
            margin-right: 5px;
            box-shadow: 0 0 8px rgba(34, 197, 94, 0.5);
            animation: pulse-badge 2s ease-in-out infinite;
        }
        .qa-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.6rem;
            margin-bottom: 1.2rem;
        }
        @media (max-width: 768px) {
            .qa-grid { grid-template-columns: 1fr; }
        }
        .qa-card {
            background: linear-gradient(145deg, var(--bg-surface), var(--bg-elevated));
            border: 1px solid var(--border-default);
            border-radius: var(--radius-md);
            padding: 0.85rem 1rem;
            cursor: default;
            transition: var(--transition);
        }
        .qa-card:hover {
            border-color: var(--border-accent);
            transform: translateY(-2px);
            box-shadow: var(--shadow-glow);
        }
        .qa-icon { font-size: 1.3rem; margin-bottom: 0.3rem; }
        .qa-label {
            font-weight: 600;
            font-size: 0.82rem;
            color: var(--text-1);
        }
        .qa-desc {
            font-size: 0.72rem;
            color: var(--text-3);
            margin-top: 0.15rem;
        }
        .ctx-card {
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-sm);
            padding: 0.55rem 0.75rem;
            background: var(--bg-surface);
            margin-bottom: 0.4rem;
        }
        .ctx-label {
            color: var(--text-3);
            font-size: 0.65rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 600;
        }
        .ctx-value {
            color: var(--text-1);
            font-weight: 650;
            font-size: 0.88rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=30)
def _load_benchmark() -> Dict[str, Any]:
    """Load benchmark metadata for context injection."""
    try:
        with CONFIG["benchmark_path"].open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"results": {}, "best_model": "n/a", "default_model": "n/a"}


@st.cache_data(show_spinner=False, ttl=30)
def _load_classifier_metrics() -> Dict[str, Any]:
    """Load classifier metrics for context."""
    try:
        with CONFIG["classifier_metrics_path"].open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _build_platform_context() -> str:
    """Assemble live platform context from session state and artifacts."""
    sections: List[str] = []

    active_model = st.session_state.get("active_model", "auto")
    selected_unit = st.session_state.get("selected_unit_id", "None")
    sections.append(f"Active prognosis model: {active_model}")
    sections.append(f"Currently selected unit: {selected_unit}")

    benchmark = _load_benchmark()
    if benchmark.get("results"):
        best = benchmark.get("best_model", "n/a")
        default = benchmark.get("default_model", "n/a")
        sections.append(f"Best benchmark model: {best}")
        sections.append(f"Default model: {default}")
        model_lines = []
        for name, metrics in benchmark["results"].items():
            mae = metrics.get("MAE", "n/a")
            rmse = metrics.get("RMSE", "n/a")
            r2 = metrics.get("R2", "n/a")
            model_lines.append(f"  - {name}: MAE={mae}, RMSE={rmse}, R²={r2}")
        sections.append("Benchmark results:\n" + "\n".join(model_lines))

    clf_metrics = _load_classifier_metrics()
    if clf_metrics:
        clf_lines = []
        for clf_name, data in clf_metrics.items():
            acc = data.get("accuracy", "n/a")
            f1 = data.get("f1", "n/a")
            clf_lines.append(f"  - {clf_name.upper()}: Accuracy={acc}, F1={f1}")
        sections.append("Classifier performance:\n" + "\n".join(clf_lines))

    event_log = st.session_state.get("event_log", [])
    if event_log:
        total = len(event_log)
        open_count = sum(1 for e in event_log if e.get("status", "open") != "resolved")
        critical = sum(1 for e in event_log if e.get("severity") == "critical")
        sections.append(f"Event log: {total} total, {open_count} open, {critical} critical")

    stream_state = st.session_state.get("stream_state")
    if stream_state:
        idx = stream_state.get("index", 0)
        data = stream_state.get("data")
        total_rows = len(data) if data is not None else 0
        running = stream_state.get("is_running", False)
        sections.append(
            f"Live stream: {'running' if running else 'paused'}, "
            f"cycle {idx}/{total_rows} for unit {stream_state.get('unit_id', '?')}"
        )

    return "\n".join(sections) if sections else "No live platform data available."


def _system_prompt() -> str:
    """Build the system prompt with domain expertise and live context."""
    platform_context = _build_platform_context()

    return f"""You are **MaintenanceGPT**, an elite AI expert assistant embedded inside a Predictive Maintenance Platform built for ENSAM Meknes (4th-year AI course, Prof. ZAKI Smail).

## Your Expertise
You are a world-class expert in:
- **Predictive Maintenance**: CBM, time-based maintenance, condition monitoring, failure mode analysis, FMEA, RCM
- **Turbofan Engine Degradation**: NASA CMAPSS FD001 dataset, engine health indicators, operational regimes
- **Machine Learning for Prognosis**: RUL (Remaining Useful Life) estimation, classification (healthy vs failing), regression models
- **Signal Processing**: FFT analysis, vibration analysis, RMS, kurtosis, peak-to-peak, statistical features
- **Models in this platform**: Random Forest, XGBoost, Decision Tree, Huber Regressor, MLP, SVM classifiers
- **Data Engineering**: Feature engineering (rolling windows, statistical aggregates, FFT bins), StandardScaler normalization
- **Streamlit Development**: Multipage apps, session state, caching, fragments, Plotly visualizations
- **Industrial IoT**: Sensor data streams, real-time monitoring, threshold-based alerting

## Platform Architecture
This platform has 6 pages:
1. **Home**: Fleet health overview with RUL-based status badges, health index gauges, unit ranking
2. **Monitoring**: Real-time sensor streams (S2/S3/S4), live statistics, FFT spectrum with anomaly detection
3. **IA Lab**: Benchmark table for 5 RUL models, actual-vs-predicted scatter, residual histograms, confusion matrices
4. **Prognosis**: Health Index trajectory, RUL countdown with ±15% confidence band, prescription panel
5. **Log**: Persistent event log, color-coded severity table, CSV export, resolve workflow
6. **Assistant (You)**: This intelligent assistant page

## Technical Stack
- Python 3.10+, Streamlit ≥1.32, Plotly ≥5.20, scikit-learn ≥1.4, XGBoost ≥2.0, pandas, numpy, scipy, joblib
- Data: NASA CMAPSS FD001 with synthetic fallback
- Features: 21 sensors × 5 window stats + 3 sensors × 10 FFT bins = 135 features per cycle
- RUL clipped at max_rul=125 cycles

## Live Platform Context
{platform_context}

## Response Guidelines
- Be precise, technical, and helpful. Use concrete numbers from the platform context when relevant.
- Format responses with markdown: headers, bullet points, code blocks, bold/italic.
- For maintenance advice, use thresholds: RUL ≤ 40 = critical, 40 < RUL ≤ 80 = warning, RUL > 80 = healthy.
- Keep responses focused and actionable.
- Answer in the same language the user writes in (French or English).
"""


# ---------------------------------------------------------------------------
# Groq integration
# ---------------------------------------------------------------------------
def _get_groq_client():
    """Initialize and return the Groq client."""
    api_key = st.session_state.get("groq_api_key", "")
    if not api_key:
        return None
    try:
        from groq import Groq
        return Groq(api_key=api_key)
    except Exception as exc:
        st.error(f"Failed to initialize Groq client: {exc}")
        return None


def _generate_response(user_message: str) -> str:
    """Send user message with history to Groq and get response."""
    client = _get_groq_client()
    if client is None:
        return "⚠️ Please enter a valid Groq API key in the sidebar to enable the assistant."

    messages = [{"role": "system", "content": _system_prompt()}]
    history = st.session_state.get("chat_history", [])
    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})

    try:
        model_name = st.session_state.get("groq_model", CONFIG["default_model"])
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.7,
            max_tokens=4096,
            top_p=0.9,
        )
        return response.choices[0].message.content
    except Exception as exc:
        return f"❌ Error generating response: {exc}"


# ---------------------------------------------------------------------------
# Quick actions
# ---------------------------------------------------------------------------
QUICK_ACTIONS = [
    ("🔍", "Analyze Fleet", "What's happening with the fleet", "Analyze the current fleet health status. Which units are critical and need immediate attention?"),
    ("📊", "Compare Models", "Benchmark insights", "Compare all RUL prediction models. Which one performs best and why? What are the trade-offs?"),
    ("⚙️", "Feature Pipeline", "How features are built", "Explain the feature engineering pipeline: what features are extracted, why, and how they help predict RUL."),
    ("🔧", "Maintenance Plan", "Priority actions", "Based on the current platform data, suggest a prioritized maintenance plan for the fleet."),
    ("📈", "Sensor Analysis", "S2, S3, S4 deep-dive", "Explain the key sensors (S2, S3, S4) and what their FFT spectrum tells us about engine health."),
    ("🧠", "Architecture", "Full system overview", "Explain the full platform architecture: data flow, model pipeline, dashboard structure."),
]


# ---------------------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------------------
st.title("🤖 AI Assistant")

# Header
st.markdown(
    '<div class="assistant-header">'
    '<div class="assistant-avatar">🧠</div>'
    '<div class="assistant-info">'
    "<h3>MaintenanceGPT</h3>"
    "<p><span class='status-dot'></span>Expert in Predictive Maintenance, ML & Platform Analytics</p>"
    "</div>"
    "</div>",
    unsafe_allow_html=True,
)

# Sidebar
with st.sidebar:
    st.markdown("### 🔑 Configuration")
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        value=st.session_state.get("groq_api_key", ""),
        help="Get a free key at https://console.groq.com/keys",
        key="groq_key_input",
    )
    if api_key:
        st.session_state["groq_api_key"] = api_key

    st.markdown("---")
    selected_model = st.selectbox(
        "Model",
        options=GROQ_MODELS,
        index=0,
        help="Select the LLM for Groq inference.",
    )
    st.session_state["groq_model"] = selected_model

    st.markdown("---")
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state["chat_history"] = []
        st.rerun()

    # Live context
    st.markdown("### 📡 Live Context")
    active_model = st.session_state.get("active_model", "auto")
    selected_unit = st.session_state.get("selected_unit_id", "—")
    event_log = st.session_state.get("event_log", [])
    open_events = sum(1 for e in event_log if e.get("status", "open") != "resolved")

    for label, value in [
        ("Active Model", active_model),
        ("Selected Unit", selected_unit),
        ("Open Events", open_events),
    ]:
        st.markdown(
            f'<div class="ctx-card">'
            f'<div class="ctx-label">{label}</div>'
            f'<div class="ctx-value">{value}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

# Chat history
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# Quick actions (empty state)
if not st.session_state["chat_history"]:
    qa_cols = st.columns(3)
    for idx, (icon, label, desc, prompt) in enumerate(QUICK_ACTIONS):
        with qa_cols[idx % 3]:
            if st.button(f"{icon} {label}", key=f"qa_{idx}", use_container_width=True, help=desc):
                st.session_state["chat_history"].append({"role": "user", "content": prompt})
                with st.spinner("Thinking..."):
                    response = _generate_response(prompt)
                st.session_state["chat_history"].append({"role": "assistant", "content": response})
                st.rerun()

# Display history
for msg in st.session_state["chat_history"]:
    avatar = "👤" if msg["role"] == "user" else "🧠"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# Chat input
if user_input := st.chat_input("Ask about maintenance, models, sensors, architecture..."):
    st.session_state["chat_history"].append({"role": "user", "content": user_input})

    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar="🧠"):
        with st.spinner("Analyzing..."):
            response = _generate_response(user_input)
        st.markdown(response)

    st.session_state["chat_history"].append({"role": "assistant", "content": response})

# Trim history
if len(st.session_state["chat_history"]) > CONFIG["max_history"] * 2:
    st.session_state["chat_history"] = st.session_state["chat_history"][-CONFIG["max_history"] * 2:]
