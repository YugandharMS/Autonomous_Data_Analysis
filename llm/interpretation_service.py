"""Coordinate context construction, prompt execution, and interpretation validation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from collections.abc import Callable, Mapping
from typing import Any

from config.llm_settings import LLMSettings
from llm.context_builder import InterpretationContextOptions, build_interpretation_context
from llm.contracts import LLMResponse
from llm.exceptions import InvalidContextInputError, InterpretationServiceError
from llm.factory import create_llm_provider
from llm.prompt_builder import build_interpretation_request
from llm.providers.base import LLMProvider
from llm.response_validator import validate_text_response
from schemas.interpretation_schema import InterpretationArtifact
from schemas.profiling_schema import ProfilingReport


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InterpretationExecutionResult:
    interpretation: InterpretationArtifact
    response: LLMResponse

    @property
    def provider(self) -> str:
        return self.response.provider_identifier

    @property
    def model(self) -> str:
        return self.response.model_identifier


class InterpretationService:
    def __init__(
        self,
        *,
        settings: LLMSettings | None = None,
        provider: LLMProvider | None = None,
        context_options: InterpretationContextOptions | Mapping[str, Any] | None = None,
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.context_options = context_options

    def interpret(self, profiling_report: ProfilingReport) -> InterpretationExecutionResult:
        if not isinstance(profiling_report, ProfilingReport):
            raise InvalidContextInputError(
                "profiling_report must be a validated ProfilingReport."
            )
        context = build_interpretation_context(
            profiling_report,
            options=self.context_options,
        )
        return self.interpret_context(context)

    def interpret_context(
        self,
        context: Mapping[str, Any],
        *,
        stage_callback: Callable[[str, str], None] | None = None,
    ) -> InterpretationExecutionResult:
        if not isinstance(context, Mapping):
            raise InvalidContextInputError(
                "interpretation context must be a mapping."
            )

        def report_stage(stage: str, state: str) -> None:
            if stage_callback is None:
                return
            try:
                stage_callback(stage, state)
            except Exception as exc:
                logger.warning(
                    "Interpretation stage callback failed",
                    extra={
                        "stage": stage,
                        "state": state,
                        "callback_error_type": type(exc).__name__,
                    },
                )

        def report_provider_event(event: Mapping[str, Any]) -> None:
            event_type = event.get("event")
            attempt = (
                event.get("next_attempt")
                if event_type == "retry_scheduled"
                else event.get("attempt_number")
            )
            if event_type not in {"attempt_started", "retry_scheduled"}:
                return
            maximum = event.get("maximum_attempts")
            elapsed = event.get("elapsed_seconds")
            if event_type == "retry_scheduled":
                retry_delay = event.get("retry_delay_seconds")
                label = (
                    f"Gemini request failed temporarily; retrying attempt "
                    f"{attempt} of {maximum} after {retry_delay}s "
                    f"({elapsed}s elapsed)"
                )
            else:
                label = (
                    f"Gemini request waiting for provider response, attempt "
                    f"{attempt} of {maximum} ({elapsed}s elapsed)"
                )
            report_stage(label, "running")

        if stage_callback is not None:
            report_stage("Interpretation request construction", "running")
        try:
            request = build_interpretation_request(context)
        except Exception:
            report_stage("Interpretation request construction", "failed")
            raise
        report_stage("Interpretation request construction", "completed")

        report_stage("LLM provider request", "running")
        try:
            provider = (
                self.provider
                if self.provider is not None
                else create_llm_provider(self.settings)
            )
            execute_with_events = getattr(provider, "execute_with_events", None)
            if callable(execute_with_events):
                response = execute_with_events(
                    request,
                    event_callback=report_provider_event,
                )
            else:
                response = provider.execute(request)
        except Exception:
            report_stage("LLM provider request", "failed")
            raise
        report_stage("LLM provider request", "completed")
        if not isinstance(response, LLMResponse):
            report_stage("Interpretation response validation", "failed")
            raise InterpretationServiceError(
                "Interpretation provider returned an invalid normalized response."
            )
        report_stage("Interpretation response validation", "running")
        try:
            interpretation = validate_text_response(response, context)
        except Exception as exc:
            request_diagnostics = response.metadata.get("request_diagnostics")
            if isinstance(request_diagnostics, dict):
                setattr(exc, "request_diagnostics", request_diagnostics)
            report_stage("Interpretation response validation", "failed")
            raise
        report_stage("Interpretation response validation", "completed")
        return InterpretationExecutionResult(
            interpretation=interpretation,
            response=response,
        )


def interpret_report(
    profiling_report: ProfilingReport,
    *,
    settings: LLMSettings | None = None,
    provider: LLMProvider | None = None,
    context_options: InterpretationContextOptions | Mapping[str, Any] | None = None,
) -> InterpretationExecutionResult:
    return InterpretationService(
        settings=settings,
        provider=provider,
        context_options=context_options,
    ).interpret(profiling_report)