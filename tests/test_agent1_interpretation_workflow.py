from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm.exceptions import ProviderRateLimitError
from orchestration.agent1_workflow import Agent1InterpretationWorkflow
from llm.providers.mock import MockLLMProvider


def test_workflow_reports_success_with_mock_provider(tmp_path: Path) -> None:
    input_file = tmp_path / "input.csv"
    input_file.write_text("id,value\n1,10\n2,20\n", encoding="utf-8")
    stage_events: list[tuple[str, str]] = []

    result = Agent1InterpretationWorkflow(
        output_root=tmp_path / "output",
        provider=MockLLMProvider(),
    ).run(
        input_file,
        stage_callback=lambda stage, state: stage_events.append((stage, state)),
    )

    assert result["profiling_status"] == "completed"
    assert result["interpretation_status"] == "completed"
    assert result["status"] == "completed"
    assert result["report"] is not None
    assert result["interpretation"] is not None
    assert "profiling_report" in result["artifacts"]
    assert "profiling_metadata" in result["artifacts"]
    assert "interpretation_context" in result["artifacts"]
    assert "interpretation" in result["artifacts"]
    assert "workflow_metadata" in result["artifacts"]
    interpretation_json = json.loads(
        Path(result["artifacts"]["interpretation"]).read_text(encoding="utf-8")
    )
    assert interpretation_json["metadata"]["provider"] == "mock"
    assert interpretation_json["metadata"]["status"] == "completed"
    assert interpretation_json["interpretation"]["executive_summary"].startswith(
        "## Executive Summary"
    )
    assert ("Data profiling", "running") in stage_events
    assert ("LLM provider request", "completed") in stage_events
    assert ("Interpretation response validation", "completed") in stage_events


def test_workflow_keeps_profiling_report_when_interpretation_fails(tmp_path: Path) -> None:
    input_file = tmp_path / "input.csv"
    input_file.write_text("id,value\n1,10\n", encoding="utf-8")
    stage_events: list[tuple[str, str]] = []

    class FailingProvider:
        provider_identifier = "test"
        model_identifier = "test-model"

        def execute(self, _request):
            del _request
            context_files = list((tmp_path / "output").glob("run_*/interpretation_context.json"))
            assert len(context_files) == 1
            metadata_file = context_files[0].with_name("workflow_metadata.json")
            assert json.loads(metadata_file.read_text(encoding="utf-8"))["status"] == "running"
            raise RuntimeError("safe test failure")

    result = Agent1InterpretationWorkflow(
        output_root=tmp_path / "output",
        provider=FailingProvider(),
    ).run(
        input_file,
        stage_callback=lambda stage, state: stage_events.append((stage, state)),
    )

    assert result["profiling_status"] == "completed"
    assert result["interpretation_status"] == "failed"
    assert result["status"] == "partial_success"
    assert result["report"] is not None
    assert result["interpretation"] is None
    assert "profiling_report" in result["artifacts"]
    assert "profiling_metadata" in result["artifacts"]
    run_directory = Path(result["artifacts"]["profiling_metadata"]).parent
    metadata = json.loads(
        (run_directory / "workflow_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["status"] == "partial_success"
    assert metadata["interpretation_status"] == "failed"
    assert (run_directory / "interpretation_context.json").is_file()
    assert not (run_directory / "interpretation.json").exists()
    assert ("LLM provider request", "failed") in stage_events


def test_unexpected_post_profile_error_persists_terminal_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_file = tmp_path / "input.csv"
    input_file.write_text("id,value\n1,10\n", encoding="utf-8")
    output_root = tmp_path / "output"
    workflow = Agent1InterpretationWorkflow(output_root=output_root)

    def fail_provider_configuration() -> tuple[str | None, str | None]:
        raise RuntimeError("sanitized by workflow")

    monkeypatch.setattr(
        workflow,
        "_configured_provider",
        fail_provider_configuration,
    )

    with pytest.raises(RuntimeError, match="sanitized by workflow"):
        workflow.run(input_file, run_id="unexpected-post-profile")

    run_directory = output_root / "unexpected-post-profile"
    metadata = json.loads(
        (run_directory / "workflow_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["status"] == "partial_success"
    assert metadata["profiling_status"] == "completed"
    assert metadata["interpretation_status"] == "failed"
    assert (run_directory / "profiling_metadata.json").is_file()
    assert metadata["error"]["message"] == (
        "The interpretation stage failed; sensitive provider details were omitted."
    )


def test_profiling_failure_does_not_start_interpretation(tmp_path: Path) -> None:
    empty_directory = tmp_path / "empty"
    empty_directory.mkdir()
    result = Agent1InterpretationWorkflow(
        output_root=tmp_path / "output",
    ).run(empty_directory)

    metadata = json.loads(
        Path(result["artifacts"]["workflow_metadata"]).read_text(encoding="utf-8")
    )
    assert result["status"] == "failed"
    assert result["profiling_status"] == "failed"
    assert result["interpretation_status"] == "not_started"
    assert result["interpretation"] is None
    assert metadata["status"] == "failed"
    assert metadata["interpretation_status"] == "not_started"


def test_provider_failure_diagnostics_are_persisted(tmp_path: Path) -> None:
    input_file = tmp_path / "input.csv"
    input_file.write_text("id,value\n1,10\n", encoding="utf-8")
    diagnostics = {
        "provider": "gemini",
        "model": "configured-model",
        "status": "rate_limited",
        "attempt_number": 2,
        "maximum_attempts": 3,
        "retry_occurred": True,
    }

    class RateLimitedProvider:
        provider_identifier = "gemini"
        model_identifier = "configured-model"

        def execute(self, _request):
            del _request
            raise ProviderRateLimitError(
                "safe rate limit",
                diagnostics=diagnostics,
            )

    result = Agent1InterpretationWorkflow(
        output_root=tmp_path / "output",
        provider=RateLimitedProvider(),
    ).run(input_file)
    metadata = json.loads(
        Path(result["artifacts"]["workflow_metadata"]).read_text(encoding="utf-8")
    )

    assert result["status"] == "partial_success"
    assert metadata["request_diagnostics"] == diagnostics
    assert metadata["error"]["stage"] == "provider_request"
