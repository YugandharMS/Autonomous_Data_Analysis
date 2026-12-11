from __future__ import annotations

import pytest

from app_helpers import (
    streamlit_status_for_stage,
    streamlit_status_for_workflow,
)


@pytest.mark.parametrize(
    ("stage_state", "streamlit_state"),
    [
        ("running", "running"),
        ("completed", "complete"),
        ("failed", "error"),
        ("unexpected", "error"),
    ],
)
def test_streamlit_stage_state_mapping(
    stage_state: str,
    streamlit_state: str,
) -> None:
    assert streamlit_status_for_stage(stage_state) == streamlit_state


@pytest.mark.parametrize(
    ("workflow_status", "streamlit_state"),
    [
        ("completed", "complete"),
        ("partial_success", "complete"),
        ("failed", "error"),
        ("unexpected", "error"),
    ],
)
def test_streamlit_terminal_workflow_state_mapping(
    workflow_status: str,
    streamlit_state: str,
) -> None:
    assert streamlit_status_for_workflow(workflow_status) == streamlit_state
