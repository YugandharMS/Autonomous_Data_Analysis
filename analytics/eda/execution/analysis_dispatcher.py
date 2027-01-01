"""Lightweight routing registry for Phase 3.1+ EDA analysis families.

Phase 3.1 intentionally registers zero statistical analysis handlers by default.
Unsupported tasks are routed safely to a ``skipped`` execution record rather than
returning placeholder or fabricated results.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from schemas.eda_schema import EDAErrorInfo, EDAExecutionMode, EDAExecutionRecord, EDATaskSpec

from .execution_context import EDAExecutionContext
from .execution_status import build_execution_record, sanitize_error_message


SUPPORTED_FUTURE_FAMILIES: tuple[str, ...] = (
    "numerical_distribution",
    "categorical_frequency",
    "missingness_analysis",
    "outlier_detection",
    "temporal_trend",
    "correlation",
    "categorical_association",
    "grouped_measure_comparison",
    "ranking_candidate",
    "anomaly_candidate",
    "text_exploration",
    "geographic_analysis",
    "kpi_discovery_candidate",
)


@dataclass(frozen=True)
class HandlerResult:
    """Structured return contract for future Phase 3.2+ analysis handlers."""

    result_payload: dict[str, object] | None = None
    execution_mode: EDAExecutionMode = "exact"
    algorithm_id: str | None = None
    algorithm_version: str | None = None
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


AnalysisHandler = Callable[[EDATaskSpec, EDAExecutionContext], HandlerResult]


@dataclass(frozen=True)
class _RegisteredHandler:
    handler: AnalysisHandler
    algorithm_id: str
    algorithm_version: str


class AnalysisDispatcher:
    """Register and dispatch EDA tasks cleanly without executing unimplemented logic."""

    def __init__(self) -> None:
        self._handlers: dict[str, _RegisteredHandler] = {}

    def register(
        self,
        analysis_family: str,
        handler: AnalysisHandler,
        *,
        algorithm_id: str,
        algorithm_version: str,
    ) -> None:
        """Register one handler for an analysis family."""
        if not isinstance(analysis_family, str) or not analysis_family.strip():
            raise ValueError("analysis_family must be a non-empty string")
        if not callable(handler):
            raise TypeError("handler must be callable")
        if not isinstance(algorithm_id, str) or not algorithm_id.strip():
            raise ValueError("algorithm_id must be a non-empty string")
        if not isinstance(algorithm_version, str) or not algorithm_version.strip():
            raise ValueError("algorithm_version must be a non-empty string")
        if analysis_family in self._handlers:
            raise ValueError(f"Handler already registered for analysis family '{analysis_family}'")
        self._handlers[analysis_family] = _RegisteredHandler(
            handler=handler,
            algorithm_id=algorithm_id,
            algorithm_version=algorithm_version,
        )

    def is_supported(self, analysis_family: str) -> bool:
        return analysis_family in self._handlers

    def supported_families(self) -> list[str]:
        return sorted(self._handlers.keys())

    def dispatch(
        self,
        task: EDATaskSpec,
        context: EDAExecutionContext,
    ) -> EDAExecutionRecord:
        """Validate references, route ``task``, and return a validated execution record."""
        file_refs = context.prepared_file_references(task.table_scope)
        manifest_ref = context.source_artifacts.prepared_data_manifest

        ref_errors = context.validate_references(
            table_scope=task.table_scope,
            required_columns=task.required_columns,
        )
        if ref_errors:
            return build_execution_record(
                task=task,
                status="failed",
                run_id=context.run_id,
                prepared_data_manifest_ref=manifest_ref,
                prepared_file_references=file_refs,
                error=EDAErrorInfo(
                    error_type="ReferenceValidationError",
                    message="; ".join(ref_errors),
                    stage="Task reference validation",
                ),
                execution_mode="not_executed",
            )

        registered = self._handlers.get(task.analysis_family)
        if registered is None:
            return build_execution_record(
                task=task,
                status="skipped",
                run_id=context.run_id,
                prepared_data_manifest_ref=manifest_ref,
                prepared_file_references=file_refs,
                skip_reason=(
                    f"Analysis family '{task.analysis_family}' has no registered implementation "
                    "in Phase 3.1 (EDA execution foundation)."
                ),
                execution_mode="not_executed",
            )

        started = time.perf_counter()
        try:
            outcome = registered.handler(task, context)
            if not isinstance(outcome, HandlerResult):
                raise TypeError("Analysis handler must return a HandlerResult instance")
        except Exception as exc:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return build_execution_record(
                task=task,
                status="failed",
                run_id=context.run_id,
                prepared_data_manifest_ref=manifest_ref,
                prepared_file_references=file_refs,
                error=EDAErrorInfo(
                    error_type=type(exc).__name__,
                    message=sanitize_error_message(exc),
                    stage="Task execution",
                ),
                duration_ms=duration_ms,
                execution_mode="not_executed",
                algorithm_id=registered.algorithm_id,
                algorithm_version=registered.algorithm_version,
            )

        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return build_execution_record(
            task=task,
            status="success",
            run_id=context.run_id,
            prepared_data_manifest_ref=manifest_ref,
            prepared_file_references=file_refs,
            result_payload=outcome.result_payload,
            warnings=outcome.warnings,
            limitations=outcome.limitations,
            duration_ms=duration_ms,
            execution_mode=outcome.execution_mode,
            algorithm_id=outcome.algorithm_id or registered.algorithm_id,
            algorithm_version=outcome.algorithm_version or registered.algorithm_version,
        )
