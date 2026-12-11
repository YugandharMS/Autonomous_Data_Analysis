from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from schemas.interpretation_schema import (
    InterpretationArtifact,
    InterpretationContent,
    InterpretationOutput,
)


def _payload() -> dict:
    return {
        "metadata": {
            "interpretation_version": "1.0",
            "status": "completed",
            "provider": "mock",
            "model": "mock-model-v1",
            "context_version": "1.0",
        },
        "executive_summary": "The context contains one table.",
        "dataset_overview": {
            "table_count": 1,
            "total_rows": 10,
            "total_columns": 2,
            "source_formats": [{"format": "csv", "sheet_name": None}],
            "structural_observations": [],
        },
        "data_quality_assessment": [],
        "column_insights": [],
        "relationship_and_key_insights": {
            "relationships": [],
            "candidate_keys": [],
        },
        "priority_recommendations": [],
        "limitations": [],
        "next_steps": ["Review the profiling report."],
    }


def test_valid_interpretation_serializes_stably() -> None:
    output = InterpretationOutput.model_validate(_payload())
    assert json.loads(output.model_dump_json())["metadata"]["provider"] == "mock"


def test_missing_required_field_is_rejected() -> None:
    payload = _payload()
    payload.pop("executive_summary")
    with pytest.raises(ValidationError):
        InterpretationOutput.model_validate(payload)


def test_invalid_severity_is_rejected() -> None:
    payload = _payload()
    payload["data_quality_assessment"] = [{
        "severity": "catastrophic",
        "explanation": "Bad",
        "potential_impact": "Unknown",
        "recommended_action": "Review",
    }]
    with pytest.raises(ValidationError):
        InterpretationOutput.model_validate(payload)


def test_invalid_priority_is_rejected() -> None:
    payload = _payload()
    payload["priority_recommendations"] = [{
        "priority": "urgent",
        "title": "Review",
        "explanation": "Evidence exists",
        "reason": "The report shows it",
    }]
    with pytest.raises(ValidationError):
        InterpretationOutput.model_validate(payload)


def test_invalid_confidence_is_rejected() -> None:
    payload = _payload()
    payload["relationship_and_key_insights"]["relationships"] = [{
        "parent_table_id": "orders",
        "parent_column_ids": ["orders::column::0"],
        "child_table_id": "customers",
        "child_column_ids": ["customers::column::0"],
        "relationship_type": "one_to_many",
        "confidence": 1.5,
        "practical_interpretation": "Test",
    }]
    with pytest.raises(ValidationError):
        InterpretationOutput.model_validate(payload)


def test_unexpected_field_is_rejected() -> None:
    payload = _payload()
    payload["unexpected"] = "value"
    with pytest.raises(ValidationError):
        InterpretationOutput.model_validate(payload)


def test_model_content_schema_excludes_application_metadata() -> None:
    schema = InterpretationContent.model_json_schema()

    assert "metadata" not in schema["properties"]
    assert "metadata" not in schema["required"]


def test_simple_interpretation_artifact_preserves_markdown_and_defaults_optional_lists() -> None:
    markdown = "## Executive Summary\nA readable explanation with **Markdown**."
    artifact = InterpretationArtifact.model_validate({
        "metadata": {
            "provider": "gemini",
            "model": "configured-model",
            "status": "completed",
            "created_at": "2026-12-11T00:00:00Z",
            "context_version": "1.0",
        },
        "interpretation": {"executive_summary": markdown},
    })

    assert artifact.interpretation.executive_summary == markdown
    assert artifact.interpretation.key_observations == []
    assert artifact.interpretation.recommendations == []
    assert artifact.interpretation.limitations == []


def test_simple_interpretation_artifact_rejects_missing_or_blank_text() -> None:
    metadata = {
        "provider": "gemini",
        "model": "configured-model",
        "status": "completed",
        "created_at": "2026-12-11T00:00:00Z",
        "context_version": "1.0",
    }
    with pytest.raises(ValidationError):
        InterpretationArtifact.model_validate({
            "metadata": metadata,
            "interpretation": {},
        })
    with pytest.raises(ValidationError):
        InterpretationArtifact.model_validate({
            "metadata": metadata,
            "interpretation": {"executive_summary": " \n "},
        })
