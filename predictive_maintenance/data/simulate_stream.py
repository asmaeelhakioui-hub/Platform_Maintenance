"""Real-time style stream simulator utilities for Streamlit pages."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Generator

import pandas as pd

from data.preprocess import load_processed_raw_for_dashboard

CONFIG: Dict[str, Any] = {
    "default_delay_ms": 500,
    "state_key": "stream_state",
    "project_root": Path(__file__).resolve().parents[1],
}


def stream_data(unit_id: int, delay_ms: int = 500) -> Generator[pd.Series, None, None]:
    """Yield one cycle row at a time for a selected unit id.

    Args:
        unit_id: Selected machine identifier.
        delay_ms: Delay between yielded rows in milliseconds.

    Yields:
        One cycle row as a Pandas Series.
    """
    _, test_df = load_processed_raw_for_dashboard()
    unit_df = test_df[test_df["unit_id"] == int(unit_id)].sort_values("cycle")
    for _, row in unit_df.iterrows():
        time.sleep(max(0, delay_ms) / 1000.0)
        yield row


def initialize_stream_state(session_state: Any, unit_id: int, delay_ms: int = 500) -> None:
    """Initialize stream state in Streamlit session state.

    Args:
        session_state: Streamlit session_state object.
        unit_id: Selected machine identifier.
        delay_ms: Delay used by stream generator.
    """
    _, test_df = load_processed_raw_for_dashboard()
    unit_df = test_df[test_df["unit_id"] == int(unit_id)].copy()
    state_key = CONFIG["state_key"]
    session_state[state_key] = {
        "unit_id": unit_id,
        "data": unit_df.sort_values("cycle").reset_index(drop=True),
        "index": 0,
        "delay_ms": delay_ms,
        "is_running": True,
    }


def get_next_stream_row(session_state: Any) -> pd.Series | None:
    """Get next cycle from stream state and advance the pointer.

    Args:
        session_state: Streamlit session_state object.

    Returns:
        Next row, or None if stream is missing or exhausted.
    """
    state_key = CONFIG["state_key"]
    if state_key not in session_state:
        return None

    state = session_state[state_key]
    data = state.get("data")
    index = int(state.get("index", 0))

    if data is None or index >= len(data):
        state["is_running"] = False
        return None

    row = data.iloc[index]
    state["index"] = index + 1
    return row


def get_stream_snapshot(session_state: Any) -> pd.DataFrame:
    """Return streamed rows accumulated so far for charting.

    Args:
        session_state: Streamlit session_state object.

    Returns:
        DataFrame with emitted rows, or empty DataFrame.
    """
    state_key = CONFIG["state_key"]
    if state_key not in session_state:
        return pd.DataFrame()

    state = session_state[state_key]
    data = state.get("data")
    index = int(state.get("index", 0))
    if data is None:
        return pd.DataFrame()
    return data.iloc[:index].copy()
