"""Log page: persistent event log and maintenance history management."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from app.theme import COLORS, inject_premium_css
from data.preprocess import load_processed_raw_for_dashboard
from data.simulate_stream import get_stream_snapshot
from utils.alerts import make_event_entry

inject_premium_css()

CONFIG: Dict[str, Any] = {
    "event_log_key": "event_log",
    "stream_state_key": "stream_state",
    "dedup_key": "last_logged_cycle_by_type",
    "next_id_key": "event_next_id",
}


def _ensure_state() -> None:
    """Ensure required session state structures exist."""
    if CONFIG["event_log_key"] not in st.session_state:
        st.session_state[CONFIG["event_log_key"]] = []
    if CONFIG["dedup_key"] not in st.session_state:
        st.session_state[CONFIG["dedup_key"]] = {}
    if CONFIG["next_id_key"] not in st.session_state:
        st.session_state[CONFIG["next_id_key"]] = 1


def _ensure_event_ids() -> None:
    """Assign stable IDs to existing log entries if missing."""
    next_id = int(st.session_state.get(CONFIG["next_id_key"], 1))
    patched: list[dict[str, Any]] = []
    for item in st.session_state[CONFIG["event_log_key"]]:
        new_item = dict(item)
        if "event_id" not in new_item:
            new_item["event_id"] = next_id
            next_id += 1
        patched.append(new_item)
    st.session_state[CONFIG["event_log_key"]] = patched
    st.session_state[CONFIG["next_id_key"]] = next_id


def _append_event(entry: Dict[str, Any]) -> None:
    """Append one event with a stable auto-increment ID.

    Args:
        entry: Event payload.
    """
    next_id = int(st.session_state.get(CONFIG["next_id_key"], 1))
    payload = dict(entry)
    payload["event_id"] = next_id
    st.session_state[CONFIG["event_log_key"]].append(payload)
    st.session_state[CONFIG["next_id_key"]] = next_id + 1


def _bootstrap_events_from_dataset() -> None:
    """Create initial log entries from latest dataset health states.

    This ensures the log page is informative even before live simulation runs.
    """
    if st.session_state[CONFIG["event_log_key"]]:
        return

    try:
        _, test_df = load_processed_raw_for_dashboard()
    except Exception:
        return

    if test_df.empty:
        return

    latest = test_df.sort_values("cycle").groupby("unit_id", as_index=False).tail(1)
    latest = latest.sort_values("RUL").head(16)

    for _, row in latest.iterrows():
        unit_id = int(row["unit_id"])
        rul = float(row["RUL"])
        if rul <= 40:
            _append_event(
                make_event_entry(
                    unit_id=unit_id,
                    event_type="RUL Alert",
                    severity="critical",
                    recommended_action="CRITICAL: Immediate intervention required. Order spare parts.",
                )
            )
        elif rul <= 80:
            _append_event(
                make_event_entry(
                    unit_id=unit_id,
                    event_type="RUL Alert",
                    severity="warning",
                    recommended_action="Warning: plan preventive maintenance within next 20 cycles.",
                )
            )
        else:
            _append_event(
                make_event_entry(
                    unit_id=unit_id,
                    event_type="Maintenance Done",
                    severity="info",
                    recommended_action="No action required. Schedule routine inspection.",
                    status="resolved",
                )
            )


def _append_demo_events_if_needed() -> None:
    """Auto-append threshold-crossing events based on current stream snapshot.

    This page computes events from latest streamed values to satisfy persistent
    logging even when users do not visit every page in sequence.
    """
    if CONFIG["stream_state_key"] not in st.session_state:
        return

    stream_state = st.session_state[CONFIG["stream_state_key"]]
    unit_id = int(stream_state.get("unit_id", 0))
    snap = get_stream_snapshot(st.session_state)
    if snap.empty:
        return

    latest = snap.iloc[-1]
    cycle = int(latest.get("cycle", 0))
    p2p_vibration = float(np.ptp(snap.tail(30)["sensor_3"].to_numpy(dtype=float))) if "sensor_3" in snap.columns else 0.0
    estimated_rul = float(latest.get("RUL", 0.0))

    dedup_state: Dict[str, int] = st.session_state[CONFIG["dedup_key"]]

    if p2p_vibration > 6.0 and dedup_state.get("anomaly", -1) != cycle:
        _append_event(
            make_event_entry(
                unit_id=unit_id,
                event_type="Anomaly Detected",
                severity="warning",
                recommended_action="Inspect vibration channel and bearing assembly.",
            )
        )
        dedup_state["anomaly"] = cycle

    if estimated_rul <= 80 and dedup_state.get("rul_alert", -1) != cycle:
        sev = "critical" if estimated_rul <= 40 else "warning"
        action = (
            "CRITICAL: Immediate intervention required. Order spare parts."
            if estimated_rul <= 40
            else "Warning: plan preventive maintenance within next 20 cycles."
        )
        _append_event(
            make_event_entry(
                unit_id=unit_id,
                event_type="RUL Alert",
                severity=sev,
                recommended_action=action,
            )
        )
        dedup_state["rul_alert"] = cycle


def _style_log(df: pd.DataFrame) -> pd.io.formats.style.Styler:
    """Apply severity/status color styling to the event log table.

    Args:
        df: Event DataFrame.

    Returns:
        Styled DataFrame.
    """
    def _row_style(row: pd.Series) -> List[str]:
        severity = str(row.get("severity", "")).lower()
        status = str(row.get("status", "")).lower()
        if status == "resolved":
            return ["background-color: rgba(56,189,248,0.06); color: #8b9ec2"] * len(row)
        if severity == "critical":
            return ["background-color: rgba(239,68,68,0.10); color: #f0f6fc"] * len(row)
        if severity == "warning":
            return ["background-color: rgba(245,158,11,0.08); color: #f0f6fc"] * len(row)
        return ["background-color: rgba(34,197,94,0.06); color: #f0f6fc"] * len(row)

    return df.style.apply(_row_style, axis=1)


# ── Page Content ─────────────────────────────────────────────────────
st.title("Log & Maintenance")

_ensure_state()
_ensure_event_ids()
_bootstrap_events_from_dataset()
_append_demo_events_if_needed()

log_entries = st.session_state[CONFIG["event_log_key"]]
if not log_entries:
    st.info("No events available yet. Start simulation from Home and Monitoring pages.")

log_df = pd.DataFrame(log_entries)
if log_df.empty:
    log_df = pd.DataFrame(
        columns=["event_id", "timestamp", "unit_id", "event_type", "severity", "recommended_action", "status"]
    )
if "status" not in log_df.columns:
    log_df["status"] = "open"
if "severity" not in log_df.columns:
    log_df["severity"] = "info"

# ── Summary Metrics ──────────────────────────────────────────────────
total_events = len(log_df)
open_events = int((log_df["status"].str.lower() != "resolved").sum()) if not log_df.empty else 0
critical_events = int((log_df["severity"].str.lower() == "critical").sum()) if not log_df.empty else 0

top_1, top_2, top_3 = st.columns(3)
top_1.metric("Total Events", f"{total_events}")
top_2.metric("Open Events", f"{open_events}")
top_3.metric("Critical Events", f"{critical_events}")

# ── Manual Entry ─────────────────────────────────────────────────────
with st.expander("➕ Add manual log entry"):
    add_col_1, add_col_2, add_col_3 = st.columns(3)
    with add_col_1:
        unit_manual = int(st.number_input("Unit ID", min_value=1, step=1, value=1))
    with add_col_2:
        event_manual = st.selectbox(
            "Event Type",
            options=["Anomaly Detected", "RUL Alert", "Maintenance Done"],
            index=0,
            key="log_manual_event_type",
        )
    with add_col_3:
        sev_manual = st.selectbox(
            "Severity",
            options=["info", "warning", "critical"],
            index=1,
            key="log_manual_severity",
        )

    action_manual = st.text_input(
        "Recommended Action",
        value="Inspect subsystem and update maintenance ticket.",
        key="log_manual_action",
    )

    if st.button("Add Log Entry", use_container_width=True):
        _append_event(
            make_event_entry(
                unit_id=unit_manual,
                event_type=event_manual,
                severity=sev_manual,
                recommended_action=action_manual,
                status="open",
            )
        )
        st.success("Log entry added.")
        st.rerun()

# ── Log Table ────────────────────────────────────────────────────────
sort_by = st.selectbox("Sort log by", options=["timestamp", "severity", "event_type", "unit_id", "status"], index=0)
ascending = st.toggle("Ascending sort", value=False)
log_df = log_df.sort_values(by=sort_by, ascending=ascending)

st.dataframe(_style_log(log_df), use_container_width=True)

# ── Export ───────────────────────────────────────────────────────────
csv_buffer = io.StringIO()
log_df.to_csv(csv_buffer, index=False)
st.download_button(
    label="📥 Export CSV",
    data=csv_buffer.getvalue(),
    file_name="maintenance_log.csv",
    mime="text/csv",
    use_container_width=True,
)

# ── Resolve Workflow ─────────────────────────────────────────────────
if not log_df.empty:
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    st.markdown("### Resolve Events")
    entry_options = [
        f"{int(row['event_id'])} | {row['timestamp']} | Unit {row['unit_id']} | {row['event_type']}"
        for _, row in log_df.reset_index(drop=True).iterrows()
    ]
    selected_entry = st.selectbox("Select entry to resolve", options=entry_options, index=0)
    if st.button("✓ Mark as Resolved", use_container_width=True):
        selected_event_id = int(selected_entry.split("|")[0].strip())
        base_df = pd.DataFrame(st.session_state[CONFIG["event_log_key"]])
        target = base_df["event_id"] == selected_event_id
        if target.any():
            base_df.loc[target, "status"] = "resolved"
            base_df.loc[target, "event_type"] = "Maintenance Done"
            st.session_state[CONFIG["event_log_key"]] = base_df.to_dict(orient="records")
            st.success("Selected event marked as resolved.")
            st.rerun()
else:
    st.caption("No entries to resolve yet.")
