"""Shared premium design system for Predictive Maintenance Platform.

Import `inject_premium_css()` at the top of every page to apply the
unified visual theme. Use `plotly_template()` for consistent chart styling.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ── Color tokens ──────────────────────────────────────────────────────────
COLORS = {
    "bg_deep": "#060a13",
    "bg_base": "#0b1120",
    "bg_surface": "#111a2e",
    "bg_elevated": "#162032",
    "border_subtle": "rgba(56, 189, 248, 0.10)",
    "border_default": "rgba(56, 189, 248, 0.18)",
    "border_accent": "rgba(56, 189, 248, 0.35)",
    "accent_cyan": "#38bdf8",
    "accent_blue": "#3b82f6",
    "accent_indigo": "#6366f1",
    "accent_violet": "#8b5cf6",
    "text_primary": "#f0f6fc",
    "text_secondary": "#8b9ec2",
    "text_muted": "#4e5d78",
    "success": "#22c55e",
    "warning": "#f59e0b",
    "danger": "#ef4444",
    "info": "#38bdf8",
    "chart_1": "#38bdf8",
    "chart_2": "#6366f1",
    "chart_3": "#22c55e",
    "chart_4": "#f59e0b",
    "chart_5": "#ef4444",
    "chart_6": "#8b5cf6",
    "chart_7": "#ec4899",
    "chart_sequence": [
        "#38bdf8", "#6366f1", "#22c55e", "#f59e0b", "#ef4444",
        "#8b5cf6", "#ec4899", "#14b8a6", "#f97316", "#a78bfa",
    ],
}


def inject_premium_css() -> None:
    """Inject the full premium CSS design system into the Streamlit page."""
    st.markdown(_CSS, unsafe_allow_html=True)


_CSS = """
<style>
/* ══════════════════════════════════════════════════════════════════
   PREMIUM DESIGN SYSTEM — Predictive Maintenance Platform
   ══════════════════════════════════════════════════════════════════ */

/* ── Google Fonts ────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── CSS Custom Properties ───────────────────────────────────────── */
:root {
    --bg-deep:     #060a13;
    --bg-base:     #0b1120;
    --bg-surface:  #111a2e;
    --bg-elevated: #162032;
    --border-subtle:  rgba(56, 189, 248, 0.10);
    --border-default: rgba(56, 189, 248, 0.18);
    --border-accent:  rgba(56, 189, 248, 0.35);
    --accent:      #38bdf8;
    --accent-blue: #3b82f6;
    --accent-indigo: #6366f1;
    --text-1:      #f0f6fc;
    --text-2:      #8b9ec2;
    --text-3:      #4e5d78;
    --success:     #22c55e;
    --warning:     #f59e0b;
    --danger:      #ef4444;
    --radius-sm:   8px;
    --radius-md:   14px;
    --radius-lg:   20px;
    --radius-xl:   28px;
    --shadow-glow: 0 0 40px -12px rgba(56, 189, 248, 0.25);
    --shadow-card: 0 4px 24px -4px rgba(0, 0, 0, 0.5), 0 0 0 1px var(--border-subtle);
    --transition:  all 0.28s cubic-bezier(0.4, 0, 0.2, 1);
    --font:        'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* ── Global Resets ───────────────────────────────────────────────── */
.stApp, .stApp * {
    font-family: var(--font);
}
/* Preserve material icons for Streamlit UI buttons (like the close sidebar button) */
.material-icons, span[class^="st-icon"], i {
    font-family: 'Material Icons', 'Material Symbols Rounded', sans-serif !important;
}

.stApp {
    background:
        radial-gradient(ellipse at 15% 10%, rgba(56, 189, 248, 0.06) 0%, transparent 50%),
        radial-gradient(ellipse at 85% 80%, rgba(99, 102, 241, 0.05) 0%, transparent 50%),
        radial-gradient(ellipse at 50% 50%, var(--bg-base) 0%, var(--bg-deep) 100%);
    color: var(--text-1);
}

.block-container {
    padding-top: clamp(2.8rem, 6vh, 4.5rem) !important;
    padding-bottom: 1rem !important;
    max-width: 1400px !important;
}

/* ── Scrollbar ───────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(56, 189, 248, 0.18); border-radius: 99px; }
::-webkit-scrollbar-thumb:hover { background: rgba(56, 189, 248, 0.35); }

/* ── Sidebar ─────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #080e1c 0%, #060a14 100%) !important;
    border-right: 1px solid var(--border-subtle) !important;
}
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] .stMarkdown li {
    color: var(--text-2);
    font-size: 0.88rem;
}
[data-testid="stSidebar"] [data-testid="stSidebarNav"] a {
    color: var(--text-2) !important;
    border-radius: var(--radius-sm);
    transition: var(--transition);
    padding: 0.45rem 0.7rem;
    font-weight: 500;
}
[data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover {
    color: var(--accent) !important;
    background: rgba(56, 189, 248, 0.06);
}
[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-selected="true"] {
    color: var(--accent) !important;
    background: rgba(56, 189, 248, 0.10);
    font-weight: 600;
}

/* ── Typography ──────────────────────────────────────────────────── */
h1 {
    font-weight: 800 !important;
    letter-spacing: -0.03em !important;
    background: linear-gradient(135deg, var(--accent) 0%, var(--accent-indigo) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: clamp(1.6rem, 3.5vw, 2.4rem) !important;
}
h2 {
    color: var(--text-1) !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
    font-size: clamp(1.15rem, 2.2vw, 1.5rem) !important;
}
h3 {
    color: var(--text-2) !important;
    font-weight: 600 !important;
    font-size: clamp(0.95rem, 1.8vw, 1.15rem) !important;
    text-transform: uppercase;
    letter-spacing: 0.06em !important;
}

/* ── Metrics ─────────────────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, var(--bg-surface), var(--bg-elevated));
    border: 1px solid var(--border-default);
    border-radius: var(--radius-md);
    padding: 1rem 1.1rem;
    box-shadow: var(--shadow-card);
    transition: var(--transition);
}
[data-testid="stMetric"]:hover {
    border-color: var(--border-accent);
    box-shadow: var(--shadow-glow);
    transform: translateY(-2px);
}
[data-testid="stMetric"] label {
    color: var(--text-3) !important;
    font-size: 0.72rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 600 !important;
}
[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: var(--text-1) !important;
    font-weight: 700 !important;
    font-size: 1.35rem !important;
}
[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    font-weight: 500 !important;
}

/* ── Tabs ────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    background: var(--bg-surface);
    border-radius: var(--radius-md);
    border: 1px solid var(--border-subtle);
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: var(--radius-sm);
    color: var(--text-2);
    font-weight: 500;
    font-size: 0.85rem;
    padding: 0.55rem 1.2rem;
    transition: var(--transition);
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--text-1);
    background: rgba(56, 189, 248, 0.06);
}
.stTabs [aria-selected="true"] {
    background: rgba(56, 189, 248, 0.12) !important;
    color: var(--accent) !important;
    font-weight: 600;
}
.stTabs [data-baseweb="tab-highlight"] { display: none; }
.stTabs [data-baseweb="tab-border"] { display: none; }

/* ── Buttons ─────────────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.12), rgba(99, 102, 241, 0.10)) !important;
    border: 1px solid var(--border-accent) !important;
    color: var(--accent) !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 0.5rem 1.2rem !important;
    transition: var(--transition) !important;
    letter-spacing: 0.02em;
}
.stButton > button:hover {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.22), rgba(99, 102, 241, 0.18)) !important;
    border-color: var(--accent) !important;
    box-shadow: 0 0 20px -6px rgba(56, 189, 248, 0.3) !important;
    transform: translateY(-1px);
}
.stButton > button:active {
    transform: translateY(0px);
}

/* ── Selectbox / Inputs ──────────────────────────────────────────── */
[data-baseweb="select"] > div,
.stTextInput > div > div > input,
.stNumberInput > div > div > input {
    background: var(--bg-surface) !important;
    border-color: var(--border-default) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-1) !important;
    transition: var(--transition);
}
[data-baseweb="select"] > div:hover,
.stTextInput > div > div > input:hover {
    border-color: var(--border-accent) !important;
}
[data-baseweb="select"] > div:focus-within,
.stTextInput > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.15) !important;
}

/* ── Dataframe ───────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border-default);
    border-radius: var(--radius-md);
    overflow: hidden;
}

/* ── Expander ────────────────────────────────────────────────────── */
.streamlit-expanderHeader {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-default) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-1) !important;
    font-weight: 600 !important;
    transition: var(--transition);
}
.streamlit-expanderHeader:hover {
    border-color: var(--border-accent) !important;
    background: var(--bg-elevated) !important;
}

/* ── Alerts (st.info, st.warning, etc.) ──────────────────────────── */
.stAlert {
    border-radius: var(--radius-md) !important;
    border: 1px solid var(--border-default) !important;
    background: var(--bg-surface) !important;
    backdrop-filter: blur(12px);
}

/* ── Toggle ──────────────────────────────────────────────────────── */
[data-testid="stToggle"] label span {
    color: var(--text-2) !important;
}

/* ── Download Button ─────────────────────────────────────────────── */
.stDownloadButton > button {
    background: linear-gradient(135deg, rgba(34, 197, 94, 0.12), rgba(34, 197, 94, 0.06)) !important;
    border: 1px solid rgba(34, 197, 94, 0.35) !important;
    color: var(--success) !important;
}
.stDownloadButton > button:hover {
    background: linear-gradient(135deg, rgba(34, 197, 94, 0.22), rgba(34, 197, 94, 0.12)) !important;
    box-shadow: 0 0 20px -6px rgba(34, 197, 94, 0.3) !important;
}

/* ══════════════════════════════════════════════════════════════════
   REUSABLE COMPONENT CLASSES
   ══════════════════════════════════════════════════════════════════ */

/* ── Glass Card ──────────────────────────────────────────────────── */
.glass-card {
    background: linear-gradient(145deg,
        rgba(17, 26, 46, 0.85),
        rgba(11, 17, 32, 0.75));
    border: 1px solid var(--border-default);
    border-radius: var(--radius-lg);
    padding: 1.2rem 1.4rem;
    backdrop-filter: blur(16px);
    box-shadow: var(--shadow-card);
    transition: var(--transition);
}
.glass-card:hover {
    border-color: var(--border-accent);
    box-shadow: var(--shadow-glow);
    transform: translateY(-2px);
}

/* ── Hero Banner ─────────────────────────────────────────────────── */
.hero-banner {
    position: relative;
    border: 1px solid var(--border-accent);
    border-radius: var(--radius-xl);
    padding: 1.6rem 1.8rem;
    background:
        radial-gradient(ellipse at 90% 20%, rgba(56, 189, 248, 0.12), transparent 50%),
        radial-gradient(ellipse at 10% 80%, rgba(99, 102, 241, 0.08), transparent 50%),
        linear-gradient(160deg, rgba(17, 26, 46, 0.95), rgba(6, 10, 19, 0.92));
    backdrop-filter: blur(20px);
    box-shadow:
        0 0 60px -20px rgba(56, 189, 248, 0.15),
        inset 0 1px 0 rgba(255, 255, 255, 0.04);
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -1px; left: -1px; right: -1px; bottom: -1px;
    border-radius: inherit;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.15), transparent 40%, transparent 60%, rgba(99, 102, 241, 0.12));
    z-index: 0;
    pointer-events: none;
}
.hero-banner > * { position: relative; z-index: 1; }
.hero-title {
    font-size: clamp(1.3rem, 2.8vw, 1.85rem);
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.2;
    background: linear-gradient(135deg, #f0f6fc 0%, #38bdf8 50%, #6366f1 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero-sub {
    margin-top: 0.45rem;
    color: var(--text-2);
    font-size: 0.92rem;
    line-height: 1.5;
    font-weight: 400;
}

/* ── Stat Card ───────────────────────────────────────────────────── */
.stat-card {
    background: linear-gradient(145deg, var(--bg-surface), var(--bg-elevated));
    border: 1px solid var(--border-default);
    border-radius: var(--radius-md);
    padding: 1rem 1.1rem;
    box-shadow: var(--shadow-card);
    transition: var(--transition);
    min-height: 88px;
}
.stat-card:hover {
    border-color: var(--border-accent);
    transform: translateY(-2px);
    box-shadow: var(--shadow-glow);
}
.stat-label {
    color: var(--text-3);
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.3rem;
}
.stat-value {
    color: var(--text-1);
    font-size: 1.2rem;
    font-weight: 700;
    line-height: 1.2;
}
.stat-accent { color: var(--accent); }
.stat-success { color: var(--success); }
.stat-warning { color: var(--warning); }
.stat-danger { color: var(--danger); }

/* ── Badge ───────────────────────────────────────────────────────── */
.badge {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 650;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}
.badge-success {
    background: rgba(34, 197, 94, 0.14);
    border: 1px solid rgba(34, 197, 94, 0.35);
    color: #22c55e;
}
.badge-warning {
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.35);
    color: #f59e0b;
}
.badge-danger {
    background: rgba(239, 68, 68, 0.14);
    border: 1px solid rgba(239, 68, 68, 0.35);
    color: #ef4444;
    animation: pulse-badge 2s ease-in-out infinite;
}
.badge-info {
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: #38bdf8;
}

/* ── Doc Card ────────────────────────────────────────────────────── */
.doc-card {
    background: linear-gradient(145deg, var(--bg-surface), rgba(11, 17, 32, 0.8));
    border: 1px solid var(--border-default);
    border-radius: var(--radius-md);
    padding: 1.1rem 1.2rem;
    min-height: 120px;
    transition: var(--transition);
    line-height: 1.65;
    color: var(--text-2);
    font-size: 0.88rem;
}
.doc-card:hover {
    border-color: var(--border-accent);
    transform: translateY(-2px);
    box-shadow: var(--shadow-glow);
}
.doc-card b, .doc-card strong {
    color: var(--text-1);
    font-weight: 650;
}

/* ── Section Divider ─────────────────────────────────────────────── */
.section-divider {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border-default), transparent);
    margin: 1.5rem 0;
}

/* ══════════════════════════════════════════════════════════════════
   ANIMATIONS
   ══════════════════════════════════════════════════════════════════ */
@keyframes fade-in {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes pulse-badge {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.6; }
}
@keyframes shimmer {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}
@keyframes glow-border {
    0%, 100% { border-color: var(--border-default); }
    50% { border-color: var(--border-accent); }
}
.animate-in {
    animation: fade-in 0.5s cubic-bezier(0.4, 0, 0.2, 1) both;
}
.animate-in-delay-1 { animation-delay: 0.08s; }
.animate-in-delay-2 { animation-delay: 0.16s; }
.animate-in-delay-3 { animation-delay: 0.24s; }

/* ── Chat styling (Assistant page) ───────────────────────────────── */
div[data-testid="stChatMessage"] {
    border-radius: var(--radius-md) !important;
    border: 1px solid var(--border-subtle);
    background: var(--bg-surface) !important;
    transition: var(--transition);
}
div[data-testid="stChatMessage"]:hover {
    border-color: var(--border-default);
}
.stChatInput > div {
    border-color: var(--border-default) !important;
    border-radius: var(--radius-md) !important;
    background: var(--bg-surface) !important;
}
.stChatInput > div:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.12) !important;
}

/* ── Caption ─────────────────────────────────────────────────────── */
.stCaption, [data-testid="stCaption"] {
    color: var(--text-3) !important;
}
</style>
"""


def plotly_template() -> dict:
    """Return a premium Plotly layout template dict.

    Returns:
        Dictionary suitable for `fig.update_layout(**template)`.
    """
    return dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11,17,32,0.4)",
        font=dict(family="Inter, sans-serif", color="#8b9ec2", size=12),
        title_font=dict(color="#f0f6fc", size=15, family="Inter, sans-serif"),
        margin=dict(l=16, r=16, t=42, b=14),
        xaxis=dict(
            gridcolor="rgba(56, 189, 248, 0.06)",
            zerolinecolor="rgba(56, 189, 248, 0.08)",
            title_font=dict(color="#8b9ec2"),
            tickfont=dict(color="#4e5d78"),
        ),
        yaxis=dict(
            gridcolor="rgba(56, 189, 248, 0.06)",
            zerolinecolor="rgba(56, 189, 248, 0.08)",
            title_font=dict(color="#8b9ec2"),
            tickfont=dict(color="#4e5d78"),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#8b9ec2", size=11),
            borderwidth=0,
        ),
        colorway=COLORS["chart_sequence"],
        hoverlabel=dict(
            bgcolor="#162032",
            bordercolor="rgba(56, 189, 248, 0.3)",
            font=dict(color="#f0f6fc", family="Inter, sans-serif"),
        ),
    )


def apply_plotly_style(fig: go.Figure, height: int = 400) -> go.Figure:
    """Apply premium styling to a Plotly figure.

    Args:
        fig: Plotly figure to style.
        height: Chart height in pixels.

    Returns:
        Styled figure.
    """
    fig.update_layout(**plotly_template(), height=height)
    return fig
