from __future__ import annotations

import pytest

from llm.contracts import LLMResponse
from llm.exceptions import (
    InterpretationServiceError,
    InvalidInterpretationResponseError,
)
from llm.providers.mock import MockLLMProvider
from llm.interpretation_service import InterpretationService
from schemas.profiling_schema import ProfilingReport


def _minimal_report() -> ProfilingReport:
    return ProfilingReport.model_validate({
        "schema_version": "1.0",
        "run_id": "run_test",
        "agent": {"agent_name": "ProfilingAgent", "agent_version": "0.1.0"},
        "input": {"source_count": 0, "sources": [], "failed_sources": []},
        "dataset": {"table_count": 0, "total_rows": 0, "total_columns": 0, "relationship_count": 0},
        "tables": [],
        "relationships": [],
        "cross_table_findings": [],
        "preprocessing": None,
        "provenance": {
            "created_at": "2026-01-01T00:00:00Z",
            "tool_versions": {"pandas": "3.0"},
        },
    })


def test_mock_provider_returns_validated_interpretation() -> None:
    result = InterpretationService(provider=MockLLMProvider()).interpret(_minimal_report())
    assert result.provider == "mock"
    assert result.interpretation.metadata.provider == "mock"
    assert result.interpretation.metadata.model == "mock-model-v1"
    assert "0 table(s)" in result.interpretation.interpretation.executive_summary
    assert "## Important Findings" in result.interpretation.interpretation.executive_summary


def test_gemini_text_is_preserved_and_metadata_is_application_generated() -> None:
    markdown = (
        "## Executive Summary\nA concise explanation.\n\n"
        "## Recommendations\n- Review the supplied evidence."
    )

    class TextProvider:
        provider_identifier = "gemini"
        model_identifier = "configured-gemini-model"

        def execute(self, request):
            del request
            return LLMResponse(
                text=markdown,
                provider_identifier=self.provider_identifier,
                model_identifier=self.model_identifier,
                metadata={"request_id": "request-123"},
            )

    result = InterpretationService(provider=TextProvider()).interpret(_minimal_report())
    artifact = result.interpretation

    assert artifact.interpretation.executive_summary == markdown
    assert artifact.interpretation.key_observations == []
    assert artifact.interpretation.recommendations == []
    assert artifact.interpretation.limitations == []
    assert artifact.metadata.provider == "gemini"
    assert artifact.metadata.model == "configured-gemini-model"
    assert artifact.metadata.context_version == "1.0"
    assert artifact.metadata.status == "completed"
    assert artifact.metadata.request_id == "request-123"
    assert artifact.metadata.created_at.tzinfo is not None


def test_provider_success_diagnostics_survive_response_validation_failure() -> None:
    diagnostics = {
        "provider": "test-provider",
        "status": "completed",
        "elapsed_seconds": 1.25,
    }

    class InvalidResponseProvider:
        def execute(self, _request):
            del _request
            return LLMResponse(
                text="x" * 20_001,
                provider_identifier="test-provider",
                model_identifier="test-model",
                metadata={"request_diagnostics": diagnostics},
            )

    with pytest.raises(InvalidInterpretationResponseError) as caught:
        InterpretationService(provider=InvalidResponseProvider()).interpret_context({
            "context_version": "1.0",
            "dataset": {"table_count": 0, "total_rows": 0, "total_columns": 0},
            "tables": [],
            "quality": {"findings": []},
            "relationships": [],
            "preprocessing": {"recommendations": []},
        })

    assert caught.value.request_diagnostics == diagnostics


def test_invalid_normalized_provider_response_marks_validation_failed() -> None:
    class InvalidProvider:
        def execute(self, request):
            del request
            return object()

    stages: list[tuple[str, str]] = []
    with pytest.raises(InterpretationServiceError):
        InterpretationService(provider=InvalidProvider()).interpret_context(
            {
                "context_version": "1.0",
                "dataset": {"table_count": 0, "total_rows": 0, "total_columns": 0},
                "tables": [],
                "quality": {"findings": []},
                "relationships": [],
                "preprocessing": {"recommendations": []},
            },
            stage_callback=lambda stage, state: stages.append((stage, state)),
        )

    assert ("Interpretation response validation", "failed") in stages


def test_retry_stage_reports_retry_delay_separately_from_elapsed_time() -> None:
    delegate = MockLLMProvider()

    class EventProvider:
        provider_identifier = "mock"
        model_identifier = "mock-model-v1"

        def execute(self, request):
            return delegate.execute(request)

        def execute_with_events(self, request, event_callback):
            event_callback({
                "event": "retry_scheduled",
                "next_attempt": 2,
                "maximum_attempts": 3,
                "elapsed_seconds": 4.2,
                "retry_delay_seconds": 1.5,
            })
            return self.execute(request)

    stages: list[tuple[str, str]] = []
    InterpretationService(provider=EventProvider()).interpret_context(
        {
            "context_version": "1.0",
            "dataset": {"table_count": 0, "total_rows": 0, "total_columns": 0},
            "tables": [],
            "quality": {"findings": []},
            "relationships": [],
            "preprocessing": {"recommendations": []},
        },
        stage_callback=lambda stage, state: stages.append((stage, state)),
    )

    assert (
        "Gemini request failed temporarily; retrying attempt 2 of 3 after 1.5s "
        "(4.2s elapsed)",
        "running",
    ) in stages
