"""End-to-end Agent 1 profiling and LLM interpretation demonstration workflow."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from agents.profiling_agent import ProfilingAgent
from config.llm_settings import LLMSettings, load_llm_settings
from llm.context_builder import InterpretationContextOptions, build_interpretation_context
from llm.exceptions import (
    InterpretationError,
    InvalidInterpretationResponseError,
    InvalidProviderResponseError,
    InterpretationSchemaValidationError,
    InvalidProviderRequestError,
    LLMConfigurationError,
    ProviderAuthenticationError,
    ProviderExecutionError,
    ProviderNetworkError,
    ProviderRateLimitError,
    ProviderTemporaryError,
    ProviderTimeoutError,
    UnsupportedEvidenceReferenceError,
    UnsupportedModelError,
    UnsupportedProviderError,
)
from llm.interpretation_service import InterpretationExecutionResult, InterpretationService
from llm.providers.base import LLMProvider
from schemas.profiling_schema import ProfilingReport
from tools.artifact_writer import write_llm_interpretation_artifacts
from tools.cleaner import CleaningConfig, PreparedDataConfig


logger = logging.getLogger(__name__)


class Agent1InterpretationWorkflow:
    def __init__(
        self,
        *,
        output_root: str | Path | None = None,
        settings: LLMSettings | None = None,
        provider: LLMProvider | None = None,
        context_options: InterpretationContextOptions | None = None,
    ) -> None:
        self.output_root = output_root
        self.settings = settings
        self.provider = provider
        self.context_options = context_options

    @staticmethod
    def _timestamp() -> str:
        return (
            datetime.now(timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z")
        )

    def _configured_provider(self) -> tuple[str | None, str | None]:
        try:
            settings = self.settings or load_llm_settings()
        except LLMConfigurationError:
            return None, None
        return settings.provider, settings.active_model or None

    @staticmethod
    def _safe_error_message(
        error: Exception,
        *,
        stage: str = "interpretation",
    ) -> str:
        if isinstance(error, ProviderRateLimitError):
            return "The configured LLM provider rate or quota limit was reached."
        if isinstance(error, ProviderAuthenticationError):
            return "LLM provider authentication failed; check the local provider configuration."
        if isinstance(error, ProviderTimeoutError):
            return "The LLM provider request exceeded its total time budget."
        if isinstance(error, ProviderTemporaryError):
            return "The LLM provider returned a temporary server error."
        if isinstance(error, ProviderNetworkError):
            return "The LLM provider request failed due to a network problem."
        if isinstance(error, UnsupportedModelError):
            return "The configured LLM model is unavailable."
        if isinstance(error, InvalidProviderResponseError):
            return "The provider returned an empty or unusable response."
        if isinstance(error, InvalidProviderRequestError):
            return "Gemini rejected the request as invalid; check its configured model and response format."
        if isinstance(error, UnsupportedEvidenceReferenceError):
            return "The interpretation cited evidence that is absent from the profiling context."
        if isinstance(error, InterpretationSchemaValidationError):
            return "The provider returned JSON that did not match the interpretation schema."
        if isinstance(error, InvalidInterpretationResponseError):
            return "The provider response could not be parsed as interpretation JSON."
        if isinstance(error, ProviderExecutionError):
            return "The LLM provider could not complete the request."
        if isinstance(error, (LLMConfigurationError, UnsupportedProviderError)):
            return "The LLM provider configuration is invalid or unsupported."
        if isinstance(error, InterpretationError):
            return "The interpretation stage could not be completed."
        if stage == "profiling":
            return "Profiling failed; sensitive diagnostic details were omitted."
        return "The interpretation stage failed; sensitive provider details were omitted."

    @staticmethod
    def _error_stage(error: Exception) -> str:
        if isinstance(error, UnsupportedEvidenceReferenceError):
            return "evidence_validation"
        if isinstance(error, InterpretationSchemaValidationError):
            return "schema_validation"
        if isinstance(error, InvalidInterpretationResponseError):
            return "response_parsing"
        if isinstance(error, InvalidProviderResponseError):
            return "provider_response"
        if isinstance(error, ProviderExecutionError):
            return "provider_request"
        return "interpretation"

    def run(
        self,
        input_path: str | Path,
        *,
        run_id: str | None = None,
        cleaning_config: CleaningConfig | None = None,
        preparation_config: PreparedDataConfig | None = None,
        stage_callback: Callable[[str, str], None] | None = None,
    ) -> dict[str, Any]:
        active_run_id = run_id or f"run_{uuid4().hex}"
        try:
            return self._run_impl(
                input_path,
                run_id=active_run_id,
                cleaning_config=cleaning_config,
                preparation_config=preparation_config,
                stage_callback=stage_callback,
            )
        except Exception as exc:
            self._persist_unexpected_failure(active_run_id, exc)
            raise

    def _persist_unexpected_failure(
        self,
        run_id: str,
        error: Exception,
    ) -> None:
        try:
            profiling_agent = ProfilingAgent(output_root=self.output_root)
            file_manager = profiling_agent.file_manager
            run_directory = file_manager.output_root / run_id
            root = file_manager.output_root.resolve(strict=True)
            if run_directory.is_symlink():
                raise ValueError("Run directory must not be a symlink.")
            if run_directory.exists():
                run_directory = run_directory.resolve(strict=True)
                if not run_directory.is_dir() or run_directory.parent != root:
                    raise ValueError("Run directory must be a direct child of output root.")
            else:
                run_directory = file_manager.create_run_directory(run_id)
            metadata_path = run_directory / "workflow_metadata.json"
            metadata: dict[str, Any] = {}
            if metadata_path.is_file():
                try:
                    loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    loaded = {}
                if isinstance(loaded, dict):
                    metadata.update(loaded)

            profiling_completed = (
                (run_directory / "profiling_report.json").is_file()
                or (run_directory / "profiling_metadata.json").is_file()
            )
            metadata.update({
                "workflow_version": metadata.get("workflow_version", "1.0"),
                "run_id": run_id,
                "status": "partial_success" if profiling_completed else "failed",
                "profiling_status": (
                    "completed" if profiling_completed else "failed"
                ),
                "interpretation_status": (
                    "failed" if profiling_completed else "not_started"
                ),
                "created_at": metadata.get("created_at", self._timestamp()),
                "error": {
                    "stage": (
                        self._error_stage(error)
                        if profiling_completed
                        else "profiling"
                    ),
                    "type": type(error).__name__,
                    "message": self._safe_error_message(
                        error,
                        stage=(
                            "interpretation" if profiling_completed else "profiling"
                        ),
                    ),
                },
            })
            diagnostics = getattr(error, "diagnostics", None)
            if isinstance(diagnostics, dict):
                metadata["request_diagnostics"] = diagnostics
            file_manager.write_json(
                run_directory,
                "workflow_metadata.json",
                metadata,
                overwrite=True,
            )
        except Exception as persistence_error:
            logger.error(
                "Unexpected workflow failure status could not be persisted",
                extra={
                    "run_id": run_id,
                    "workflow_error_type": type(error).__name__,
                    "persistence_error_type": type(persistence_error).__name__,
                },
            )

    def _run_impl(
        self,
        input_path: str | Path,
        *,
        run_id: str | None = None,
        cleaning_config: CleaningConfig | None = None,
        preparation_config: PreparedDataConfig | None = None,
        stage_callback: Callable[[str, str], None] | None = None,
    ) -> dict[str, Any]:
        active_run_id = run_id or f"run_{uuid4().hex}"
        profiling_agent = ProfilingAgent(output_root=self.output_root)
        workflow_status = "running"
        profiling_status = "pending"
        interpretation_status = "pending"
        error: dict[str, str] | None = None
        report: ProfilingReport | None = None
        context: dict[str, Any] | None = None
        execution: InterpretationExecutionResult | None = None
        request_diagnostics: dict[str, Any] | None = None

        def notify_stage(stage: str, state: str) -> None:
            if stage_callback is None:
                return
            try:
                stage_callback(stage, state)
            except Exception as exc:
                logger.warning(
                    "Agent 1 stage callback failed",
                    extra={
                        "stage_name": stage,
                        "stage_state": state,
                        "callback_error_type": type(exc).__name__,
                    },
                )

        try:
            profiling_result = profiling_agent.run(
                input_path,
                run_id=active_run_id,
                cleaning_config=cleaning_config,
                preparation_config=preparation_config,
                stage_callback=notify_stage,
            )
            report = profiling_result["report"]
            profiling_status = "completed"
        except Exception as exc:
            notify_stage("Profiling workflow", "failed")
            workflow_status = "failed"
            profiling_status = "failed"
            error = {
                "stage": "profiling",
                "type": type(exc).__name__,
                "message": self._safe_error_message(exc, stage="profiling"),
            }
            failure_artifacts: dict[str, Any] = {}
            try:
                run_directory = profiling_agent.file_manager.create_run_directory(active_run_id)
                metadata = {
                    "workflow_version": "1.0",
                    "run_id": active_run_id,
                    "status": "failed",
                    "profiling_status": "failed",
                    "interpretation_status": "not_started",
                    "provider": None,
                    "model": None,
                    "created_at": self._timestamp(),
                    "error": error,
                }
                metadata_path = profiling_agent.file_manager.write_json(
                    run_directory,
                    "workflow_metadata.json",
                    metadata,
                    overwrite=False,
                )
                failure_artifacts["workflow_metadata"] = str(metadata_path)
            except Exception as persistence_error:
                error["workflow_metadata_persistence"] = (
                    "Failure metadata could not be persisted "
                    f"({type(persistence_error).__name__})."
                )
            return {
                "run_id": active_run_id,
                "status": workflow_status,
                "profiling_status": profiling_status,
                "interpretation_status": "not_started",
                "report": None,
                "interpretation": None,
                "context": None,
                "artifacts": failure_artifacts,
                "error": error,
                "provider": None,
                "model": None,
                "request_diagnostics": None,
                "created_at": self._timestamp(),
            }

        artifacts = dict(profiling_result["artifacts"])
        run_directory = Path(profiling_result["run_directory"])
        provider_name, model_name = self._configured_provider()
        created_at = self._timestamp()
        metadata = {
            "workflow_version": "1.0",
            "run_id": active_run_id,
            "status": "running",
            "profiling_status": profiling_status,
            "interpretation_status": "running",
            "provider": provider_name,
            "model": model_name,
            "created_at": created_at,
            "error": None,
        }
        context_artifacts: dict[str, Any] = {}
        context_stage_error = False
        try:
            notify_stage("Interpretation context construction", "running")
            context = build_interpretation_context(
                report,
                options=self.context_options,
            )
            notify_stage("Interpretation context construction", "completed")
        except Exception as exc:
            context_stage_error = True
            interpretation_status = "failed"
            workflow_status = "partial_success"
            error = {
                "stage": "interpretation_context",
                "type": type(exc).__name__,
                "message": self._safe_error_message(exc),
            }

        if context is not None:
            try:
                notify_stage("Initial interpretation artifact persistence", "running")
                context_artifacts = write_llm_interpretation_artifacts(
                    run_directory=run_directory,
                    file_manager=profiling_agent.file_manager,
                    interpretation_context=context,
                    interpretation=None,
                    workflow_metadata=metadata,
                )
                artifacts.update(context_artifacts)
                notify_stage("Initial interpretation artifact persistence", "completed")
            except Exception as exc:
                notify_stage("Initial interpretation artifact persistence", "failed")
                workflow_status = "partial_success"
                if error is None:
                    error = {
                        "stage": "persistence",
                        "type": type(exc).__name__,
                        "message": "Interpretation context and running status could not be persisted.",
                    }

        if not context_stage_error:
            try:
                service = InterpretationService(
                    settings=self.settings,
                    provider=self.provider,
                    context_options=self.context_options,
                )
                if context is None:
                    raise RuntimeError("Interpretation context is unavailable.")
                execution = service.interpret_context(
                    context,
                    stage_callback=notify_stage,
                )
                interpretation_status = "completed"
                if error is None:
                    workflow_status = "completed"
            except Exception as exc:
                notify_stage("Interpretation workflow", "failed")
                interpretation_status = "failed"
                workflow_status = "partial_success"
                raw_diagnostics = getattr(
                    exc,
                    "diagnostics",
                    getattr(exc, "request_diagnostics", None),
                )
                if isinstance(raw_diagnostics, dict):
                    request_diagnostics = raw_diagnostics
                if error is None:
                    error = {
                        "stage": self._error_stage(exc),
                        "type": type(exc).__name__,
                        "message": self._safe_error_message(exc),
                    }

        metadata.update({
            "status": workflow_status,
            "interpretation_status": interpretation_status,
            "provider": (
                execution.response.provider_identifier
                if execution is not None
                else provider_name
            ),
            "model": (
                execution.response.model_identifier
                if execution is not None
                else model_name
            ),
            "error": error,
        })
        if execution is not None:
            response_diagnostics = execution.response.metadata.get(
                "request_diagnostics"
            )
            if isinstance(response_diagnostics, dict):
                request_diagnostics = response_diagnostics
        if request_diagnostics is not None:
            metadata["request_diagnostics"] = request_diagnostics
        try:
            if context is not None:
                notify_stage("Final interpretation artifact persistence", "running")
                added = write_llm_interpretation_artifacts(
                    run_directory=run_directory,
                    file_manager=profiling_agent.file_manager,
                    interpretation_context=context,
                    interpretation=(
                        execution.interpretation.model_dump(mode="json")
                        if execution is not None
                        else None
                    ),
                    workflow_metadata=metadata,
                    overwrite_existing=True,
                )
                artifacts.update(added)
                notify_stage("Final interpretation artifact persistence", "completed")
            elif context is None:
                metadata_path = profiling_agent.file_manager.write_json(
                    run_directory,
                    "workflow_metadata.json",
                    metadata,
                    overwrite=False,
                )
                artifacts["workflow_metadata"] = str(metadata_path)
        except Exception as exc:
            notify_stage("Final interpretation artifact persistence", "failed")
            workflow_status = "partial_success"
            if error is None:
                error = {
                    "stage": "persistence",
                    "type": type(exc).__name__,
                    "message": f"{type(exc).__name__}: interpretation artifacts could not be persisted.",
                }
                metadata["error"] = error
            else:
                metadata["artifact_persistence_error"] = {
                    "stage": "persistence",
                    "type": type(exc).__name__,
                    "message": "Interpretation artifact persistence failed.",
                }
            metadata["status"] = workflow_status
            try:
                profiling_agent.file_manager.write_json(
                    run_directory,
                    "workflow_metadata.json",
                    metadata,
                    overwrite=True,
                )
            except Exception:
                metadata["workflow_metadata_persistence_error"] = (
                    "Final workflow status could not be persisted."
                )

        notify_stage(
            "Workflow completion",
            "completed" if workflow_status == "completed" else "failed",
        )
        return {
            "run_id": active_run_id,
            "status": workflow_status,
            "run_directory": str(run_directory),
            "profiling_status": profiling_status,
            "interpretation_status": interpretation_status,
            "report": report,
            "interpretation": (
                execution.interpretation if execution is not None else None
            ),
            "context": context,
            "artifacts": artifacts,
            "error": error,
            "request_diagnostics": request_diagnostics,
            "provider": metadata["provider"],
            "model": metadata["model"],
            "created_at": metadata["created_at"],
        }


run_agent1_workflow = Agent1InterpretationWorkflow().run
