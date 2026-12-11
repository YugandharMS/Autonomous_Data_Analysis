from __future__ import annotations

import pytest

from llm.contracts import LLMResponse
from llm.exceptions import (
    InvalidInterpretationResponseError,
    InterpretationSchemaValidationError,
    UnsupportedEvidenceReferenceError,
)
from llm.response_validator import (
    MAX_INTERPRETATION_TEXT_LENGTH,
    validate_interpretation_payload,
    validate_text_response,
)


def _context() -> dict:
    return {
        "context_version": "1.0",
        "dataset": {"table_count": 1, "total_rows": 2, "total_columns": 1},
        "tables": [{
            "table_id": "orders",
            "table_name": "orders",
            "row_count": 2,
            "column_count": 1,
            "columns": [{"column_id": "orders::column::0", "column_name": "id"}],
            "candidate_keys": [],
        }],
        "quality": {"finding_count": 0, "severity_counts": {}, "findings": []},
        "relationships": [],
        "preprocessing": {"recommendations": []},
    }


def _payload() -> dict:
    return {
        "metadata": {
            "interpretation_version": "1.0",
            "status": "completed",
            "provider": "mock",
            "model": "mock-model-v1",
            "context_version": "1.0",
        },
        "executive_summary": "One table contains 2 rows.",
        "dataset_overview": {
            "table_count": 1,
            "total_rows": 2,
            "total_columns": 1,
        },
        "data_quality_assessment": [],
        "column_insights": [],
        "relationship_and_key_insights": {
            "relationships": [],
            "candidate_keys": [],
        },
        "priority_recommendations": [],
        "limitations": [],
        "next_steps": [],
    }


def test_valid_json_payload() -> None:
    output = validate_interpretation_payload(_payload(), _context())
    assert output.metadata.provider == "mock"


def test_invalid_json_is_typed_error() -> None:
    with pytest.raises(InvalidInterpretationResponseError):
        validate_interpretation_payload("{bad", _context())


def test_missing_field_is_schema_error() -> None:
    payload = _payload()
    payload.pop("executive_summary")
    with pytest.raises(InterpretationSchemaValidationError):
        validate_interpretation_payload(payload, _context())


def test_unknown_table_reference_is_rejected() -> None:
    payload = _payload()
    payload["column_insights"] = [{
        "table_id": "missing",
        "column_id": "orders::column::0",
        "interpretation": "Test",
        "why_it_matters": "Test",
    }]
    with pytest.raises(UnsupportedEvidenceReferenceError):
        validate_interpretation_payload(payload, _context())


def test_markdown_text_is_wrapped_with_application_owned_metadata() -> None:
    markdown = (
        "## Executive Summary\nThe context reports one table.\n\n"
        "## Limitations and Next Steps\nNo business rules were supplied."
    )
    response = LLMResponse(
        text=markdown,
        provider_identifier="gemini",
        model_identifier="configured-model",
        metadata={"request_id": "request-1"},
    )

    artifact = validate_text_response(response, _context())
    serialized = artifact.model_dump(mode="json")

    assert serialized["schema_version"] == "1.0"
    assert serialized["metadata"]["provider"] == "gemini"
    assert serialized["metadata"]["model"] == "configured-model"
    assert serialized["metadata"]["status"] == "completed"
    assert serialized["metadata"]["context_version"] == "1.0"
    assert serialized["metadata"]["request_id"] == "request-1"
    assert serialized["interpretation"]["executive_summary"] == markdown
    assert serialized["interpretation"]["recommendations"] == []


@pytest.mark.parametrize("text", ["", " \n\t"])
def test_empty_markdown_response_is_rejected(text: str) -> None:
    with pytest.raises(InvalidInterpretationResponseError, match="empty"):
        validate_text_response(
            LLMResponse(
                text=text,
                provider_identifier="gemini",
                model_identifier="configured-model",
            ),
            _context(),
        )


def test_markdown_response_over_limit_is_rejected() -> None:
    with pytest.raises(InterpretationSchemaValidationError, match="maximum"):
        validate_text_response(
            LLMResponse(
                text="x" * (MAX_INTERPRETATION_TEXT_LENGTH + 1),
                provider_identifier="gemini",
                model_identifier="configured-model",
            ),
            _context(),
        )
