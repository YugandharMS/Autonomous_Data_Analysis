"""Pure helpers for the Streamlit Agent 1 interface."""

from __future__ import annotations


def streamlit_status_for_stage(state: str) -> str:
    """Map workflow callback states to Streamlit status states."""
    return {
        "running": "running",
        "completed": "complete",
        "failed": "error",
    }.get(state, "error")


def streamlit_status_for_workflow(status: str) -> str:
    """Map terminal workflow outcomes to Streamlit status states."""
    return {
        "completed": "complete",
        "partial_success": "complete",
        "failed": "error",
    }.get(status, "error")
