"""Coordinator for EDA task validation, dispatch, and result persistence."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from schemas.analysis_plan_schema import (
    ANALYSIS_PLAN_SCHEMA_VERSION,
    AnalysisPlanReport,
)
from schemas.analytics_schema import ANALYTICS_SCHEMA_VERSION, AnalyticsPreflightReport
from schemas.eda_schema import (
    EDAArtifactReferences,
    EDAErrorInfo,
    EDAExecutionRecord,
    EDAExecutionSummary,
    EDAManifest,
    EDAOutputReferences,
    EDARecordsArtifact,
    EDARunStatus,
    EDATaskSpec,
    EDA_PHASE_ID,
    EDA_SCHEMA_VERSION,
)
from tools.analytics_artifact_writer import AnalyticsArtifactWriterError, write_eda_artifacts
from tools.file_manager import FileManager
from tools.prepared_data_reader import PreparedDataReader, PreparedDataReaderError

from .analysis_dispatcher import AnalysisDispatcher
from .execution_context import EDAExecutionContext
from .execution_status import (
    EDAExecutionConfig,
    EDAFailureError,
    build_execution_record,
    build_task_id,
    sanitize_error_message,
)
from analytics.eda.descriptive.handlers import register_descriptive_handlers


logger = logging.getLogger(__name__)
_PRIORITY_RANK: dict[str, int] = {"high": 0, "medium": 1, "low": 2}
_FAMILY_RANK = {
    "numerical_descriptive": 0,
    "distribution": 1,
    "categorical_descriptive": 2,
    "missingness": 3,
}


class EDAExecutor:
    """Coordinate validation, controlled task dispatch, and artifact persistence."""

    def __init__(
        self,
        *,
        output_root: str | Path | None = None,
        agent_name: str = "AnalyticsAgent",
        agent_version: str = "1.0",
        config: EDAExecutionConfig | None = None,
        dispatcher: AnalysisDispatcher | None = None,
    ) -> None:
        if not isinstance(agent_name, str) or not agent_name.strip():
            raise ValueError("agent_name must be a non-empty string")
        if not isinstance(agent_version, str) or not agent_version.strip():
            raise ValueError("agent_version must be a non-empty string")
        if config is not None and not isinstance(config, EDAExecutionConfig):
            raise TypeError("config must be an EDAExecutionConfig or None")
        if dispatcher is not None and not isinstance(dispatcher, AnalysisDispatcher):
            raise TypeError("dispatcher must be an AnalysisDispatcher or None")

        project_root = Path(__file__).resolve().parents[3]
        resolved_output_root = project_root / "output" if output_root is None else output_root
        self.file_manager = FileManager(resolved_output_root)
        self.agent_name = agent_name
        self.agent_version = agent_version
        self.config = config or EDAExecutionConfig()
        self.dispatcher = dispatcher or AnalysisDispatcher()
        self._descriptive_enabled = dispatcher is None
        if self._descriptive_enabled:
            register_descriptive_handlers(self.dispatcher)

    def _notify(
        self,
        stage_callback: Callable[[str, str], None] | None,
        stage: str,
        state: str,
    ) -> None:
        if stage_callback is None:
            return
        try:
            stage_callback(stage, state)
        except Exception as exc:
            logger.warning(
                "EDA stage callback failed",
                extra={"stage_name": stage, "stage_state": state, "error_type": type(exc).__name__},
            )

    def _load_analysis_plan(self, reader: PreparedDataReader) -> AnalysisPlanReport:
        try:
            plan_path = self.file_manager.resolve_run_path(
                reader.run_directory,
                "agent_2/analysis_plan.json",
            )
        except Exception as exc:
            raise EDAFailureError(
                "Analysis plan validation",
                "unsafe path for agent_2/analysis_plan.json",
                cause=exc,
            ) from exc
        if not plan_path.is_file():
            raise EDAFailureError(
                "Analysis plan validation",
                "required artifact is missing: 'agent_2/analysis_plan.json'",
            )
        try:
            payload = json.loads(plan_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise EDAFailureError(
                "Analysis plan validation",
                "invalid JSON in 'agent_2/analysis_plan.json'",
                cause=exc,
            ) from exc
        except OSError as exc:
            raise EDAFailureError(
                "Analysis plan validation",
                "could not read 'agent_2/analysis_plan.json'",
                cause=exc,
            ) from exc
        if not isinstance(payload, dict):
            raise EDAFailureError(
                "Analysis plan validation",
                "agent_2/analysis_plan.json must contain a JSON object",
            )
        if payload.get("schema_version") != ANALYSIS_PLAN_SCHEMA_VERSION:
            raise EDAFailureError(
                "Analysis plan validation",
                f"unsupported analysis_plan schema_version '{payload.get('schema_version')}'",
            )
        try:
            plan = AnalysisPlanReport.model_validate(payload)
        except ValidationError as exc:
            raise EDAFailureError(
                "Analysis plan validation",
                f"analysis_plan.json failed schema validation: {sanitize_error_message(exc)}",
                cause=exc,
            ) from exc
        if plan.run_id != reader.run_id:
            raise EDAFailureError(
                "Run ID validation",
                "analysis_plan.json run_id does not match the prepared-data run_id",
            )
        return plan

    def _load_optional_preflight(
        self,
        reader: PreparedDataReader,
    ) -> tuple[AnalyticsPreflightReport | None, str | None]:
        try:
            preflight_path = self.file_manager.resolve_run_path(
                reader.run_directory,
                "agent_2/analytics_preflight.json",
            )
        except Exception as exc:
            raise EDAFailureError(
                "Analytics preflight validation",
                "unsafe path for agent_2/analytics_preflight.json",
                cause=exc,
            ) from exc
        if not preflight_path.is_file():
            return None, None
        try:
            payload = json.loads(preflight_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise EDAFailureError(
                "Analytics preflight validation",
                f"could not parse 'agent_2/analytics_preflight.json': {sanitize_error_message(exc)}",
                cause=exc,
            ) from exc
        if not isinstance(payload, dict):
            raise EDAFailureError(
                "Analytics preflight validation",
                "agent_2/analytics_preflight.json must contain a JSON object",
            )
        if payload.get("schema_version") != ANALYTICS_SCHEMA_VERSION:
            raise EDAFailureError(
                "Analytics preflight validation",
                f"unsupported analytics_preflight schema_version '{payload.get('schema_version')}'",
            )
        try:
            preflight = AnalyticsPreflightReport.model_validate(payload)
        except ValidationError as exc:
            raise EDAFailureError(
                "Analytics preflight validation",
                f"analytics_preflight.json failed schema validation: {sanitize_error_message(exc)}",
                cause=exc,
            ) from exc
        if preflight.run_id != reader.run_id:
            raise EDAFailureError(
                "Run ID validation",
                "analytics_preflight.json run_id does not match the prepared-data run_id",
            )
        return preflight, "agent_2/analytics_preflight.json"

    @staticmethod
    def _validate_plan_against_reader(
        plan: AnalysisPlanReport,
        reader: PreparedDataReader,
    ) -> dict[str, Any]:
        available_tables = set(reader.list_tables())
        return {
            name: reader.get_table_metadata(name)
            for name in sorted(plan.planning_scope.planned_tables)
            if name in available_tables
        }

    @staticmethod
    def _build_tasks(
        plan: AnalysisPlanReport,
        *,
        selected_tables: Sequence[str] | None,
        table_metadata: dict[str, Any],
        selected_columns: dict[str, list[str]] | None = None,
        descriptive_enabled: bool = False,
    ) -> tuple[list[EDATaskSpec], dict[str, list[str]]]:
        """Build deterministically ordered execution tasks from Phase 2 candidates."""
        selected_set: set[str] | None = None
        if selected_tables is not None:
            if isinstance(selected_tables, (str, bytes)) or not isinstance(selected_tables, Sequence):
                raise EDAFailureError(
                    "Table selection",
                    "selected_tables must be a sequence of table names or None",
                )
            names = list(selected_tables)
            if not names:
                raise EDAFailureError(
                    "Table selection",
                    "selected_tables must not be empty when explicitly supplied",
                )
            if any(not isinstance(name, str) or not name.strip() for name in names):
                raise EDAFailureError(
                    "Table selection",
                    "selected table names must be non-empty strings",
                )
            if len(names) != len(set(names)):
                raise EDAFailureError(
                    "Table selection",
                    "selected_tables must not contain duplicate names",
                )
            planned_set = set(plan.planning_scope.planned_tables)
            unknown = [name for name in names if name not in planned_set]
            if unknown:
                raise EDAFailureError(
                    "Table selection",
                    f"requested table '{unknown[0]}' is not present in analysis_plan planned_tables",
                )
            selected_set = set(names)

        invalidation_by_candidate: dict[str, list[str]] = {}
        tasks: list[EDATaskSpec] = []
        def append_task(
            *,
            source_candidate_id: str,
            analysis_family: str,
            table_scope: Sequence[str],
            required_columns: dict[str, list[str]],
            eligibility_status: str,
            execution_owner: str,
            execution_priority: str,
            parameters: dict[str, object] | None = None,
        ) -> None:
            normalized_params = dict(parameters or {})
            if selected_set is not None and not set(table_scope).issubset(selected_set):
                normalized_params["selection_excluded"] = True
                normalized_params["selection_reason"] = "Task is outside selected_tables."
            if selected_columns is not None and any(
                column not in selected_columns.get(table, [])
                for table, cols in required_columns.items()
                for column in cols
            ):
                normalized_params["selection_excluded"] = True
                normalized_params["selection_reason"] = "Task column is outside selected_columns."
            if (
                selected_columns is not None
                and analysis_family == "missingness"
                and not required_columns.get(next(iter(table_scope)), [])
            ):
                normalized_params["selection_excluded"] = True
                normalized_params["selection_reason"] = "No columns are included in selected_columns for this table."
            task_id = build_task_id(
                run_id=plan.run_id,
                source_candidate_id=source_candidate_id,
                analysis_family=analysis_family,
                table_scope=table_scope,
                required_columns=required_columns,
            )
            tasks.append(
                EDATaskSpec(
                    task_id=task_id,
                    source_candidate_id=source_candidate_id,
                    analysis_family=analysis_family,
                    table_scope=sorted(table_scope),
                    required_columns={
                        table: sorted(cols)
                        for table, cols in sorted(required_columns.items())
                    },
                    eligibility_status=eligibility_status,
                    execution_owner=execution_owner,
                    execution_priority=execution_priority,
                    parameters=normalized_params,
                )
            )

        for candidate in plan.analysis_plan.candidates:
            base_params: dict[str, object] = {}
            if candidate.geographic_mode is not None:
                base_params["geographic_mode"] = candidate.geographic_mode
            if descriptive_enabled and candidate.eligibility_status != "ineligible":
                if candidate.analysis_family == "numerical_distribution":
                    has_columns = False
                    for table in candidate.table_scope:
                        for column in candidate.required_columns.get(table, []):
                            has_columns = True
                            for family in ("numerical_descriptive", "distribution"):
                                append_task(
                                    source_candidate_id=candidate.candidate_id,
                                    analysis_family=family,
                                    table_scope=[table],
                                    required_columns={table: [column]},
                                    eligibility_status=candidate.eligibility_status,
                                    execution_owner=candidate.execution_owner,
                                    execution_priority=candidate.execution_priority,
                                    parameters=base_params,
                                )
                    if has_columns:
                        if candidate.invalidation_reasons:
                            invalidation_by_candidate[candidate.candidate_id] = list(candidate.invalidation_reasons)
                        continue
                elif candidate.analysis_family == "categorical_frequency":
                    has_columns = False
                    for table in candidate.table_scope:
                        for column in candidate.required_columns.get(table, []):
                            has_columns = True
                            append_task(
                                source_candidate_id=candidate.candidate_id,
                                analysis_family="categorical_descriptive",
                                table_scope=[table],
                                required_columns={table: [column]},
                                eligibility_status=candidate.eligibility_status,
                                execution_owner=candidate.execution_owner,
                                execution_priority=candidate.execution_priority,
                                parameters=base_params,
                            )
                    if has_columns:
                        if candidate.invalidation_reasons:
                            invalidation_by_candidate[candidate.candidate_id] = list(candidate.invalidation_reasons)
                        continue
            append_task(
                source_candidate_id=candidate.candidate_id,
                analysis_family=candidate.analysis_family,
                table_scope=candidate.table_scope,
                required_columns=candidate.required_columns,
                eligibility_status=candidate.eligibility_status,
                execution_owner=candidate.execution_owner,
                execution_priority=candidate.execution_priority,
                parameters=base_params,
            )
            if candidate.invalidation_reasons:
                invalidation_by_candidate[candidate.candidate_id] = list(candidate.invalidation_reasons)

        if descriptive_enabled:
            for table_name in plan.planning_scope.planned_tables:
                metadata = table_metadata.get(table_name)
                columns = (
                    [column.name for column in metadata.column_schema]
                    if metadata is not None
                    else []
                )
                if selected_columns is not None:
                    columns = [column for column in columns if column in selected_columns.get(table_name, [])]
                append_task(
                    source_candidate_id=f"derived_missingness::{table_name}",
                    analysis_family="missingness",
                    table_scope=[table_name],
                    required_columns={table_name: columns},
                    eligibility_status="eligible",
                    execution_owner="phase_3",
                    execution_priority="low",
                )

        tasks.sort(
            key=lambda task: (
                tuple(task.table_scope),
                _PRIORITY_RANK.get(task.execution_priority, 99),
                _FAMILY_RANK.get(task.analysis_family, 10),
                task.analysis_family,
                task.source_candidate_id,
                task.task_id,
            )
        )
        return tasks, invalidation_by_candidate

    @staticmethod
    def _build_summary(
        *,
        run_id: str,
        tasks: Sequence[EDATaskSpec],
        records: Sequence[EDAExecutionRecord],
        warnings: Sequence[str],
        limitations: Sequence[str],
        duration_ms: float,
        config: EDAExecutionConfig,
        selected_task_count: int,
    ) -> EDAExecutionSummary:
        counts = {"success": 0, "skipped": 0, "failed": 0}
        counts_by_family: dict[str, dict[str, int]] = {}
        for record in records:
            counts[record.status] += 1
            bucket = counts_by_family.setdefault(
                record.analysis_family,
                {"success": 0, "skipped": 0, "failed": 0},
            )
            bucket[record.status] += 1

        total_planned = len(tasks)
        total_eligible = sum(1 for task in tasks if task.eligibility_status == "eligible")
        total_conditional = sum(1 for task in tasks if task.eligibility_status == "conditional")

        if not config.enabled:
            overall: EDARunStatus = "skipped"
        elif total_planned == 0:
            overall = "skipped"
        elif counts["failed"] > 0 and counts["success"] == 0 and counts["skipped"] == 0:
            overall = "failed"
        elif counts["failed"] > 0 and not config.continue_on_task_error:
            overall = "failed"
        elif counts["failed"] > 0:
            overall = "completed_with_failures"
        elif warnings or (counts["success"] == 0 and counts["skipped"] > 0):
            overall = "completed_with_warnings"
        else:
            overall = "completed"

        return EDAExecutionSummary(
            schema_version=EDA_SCHEMA_VERSION,
            run_id=run_id,
            phase=EDA_PHASE_ID,
            overall_status=overall,
            total_planned_tasks=total_planned,
            total_eligible_tasks=total_eligible,
            total_conditional_tasks=total_conditional,
            total_selected_tasks=selected_task_count,
            total_successful_tasks=counts["success"],
            total_skipped_tasks=counts["skipped"],
            total_failed_tasks=counts["failed"],
            successful_tasks=counts["success"],
            skipped_tasks=counts["skipped"],
            failed_tasks=counts["failed"],
            counts_by_family=dict(sorted(counts_by_family.items())),
            warnings=list(dict.fromkeys(warnings)),
            limitations=list(dict.fromkeys(limitations)),
            duration_ms=duration_ms,
            config=asdict(config),
        )

    def execute(
        self,
        *,
        run_directory: str | Path,
        expected_run_id: str | None = None,
        selected_tables: Sequence[str] | None = None,
        selected_columns: dict[str, Sequence[str]] | None = None,
        stage_callback: Callable[[str, str], None] | None = None,
    ) -> dict[str, Any]:
        """Run validated Phase 3 EDA dispatch and artifact persistence."""
        started_wall = datetime.now(timezone.utc)
        started_perf = time.perf_counter()

        if not isinstance(run_directory, (str, Path)):
            raise EDAFailureError("EDA input validation", "run_directory must be a string or Path")
        if expected_run_id is not None and (
            not isinstance(expected_run_id, str) or not expected_run_id.strip()
        ):
            raise EDAFailureError("Run ID validation", "expected_run_id must be a non-empty string or None")

        self._notify(stage_callback, "EDA input validation", "running")
        try:
            reader = PreparedDataReader(
                run_directory,
                output_root=self.file_manager.output_root,
                verify_checksum=self.config.verify_checksum,
                expected_run_id=expected_run_id,
            )
        except Exception as exc:
            self._notify(stage_callback, "EDA input validation", "failed")
            if isinstance(exc, PreparedDataReaderError):
                raise EDAFailureError(
                    exc.stage,
                    str(exc).split(" failed: ", 1)[-1],
                    cause=exc,
                ) from exc
            raise EDAFailureError("EDA input validation", sanitize_error_message(exc), cause=exc) from exc

        plan = self._load_analysis_plan(reader)
        preflight, preflight_ref = self._load_optional_preflight(reader)
        table_metadata = self._validate_plan_against_reader(plan, reader)
        self._notify(stage_callback, "EDA input validation", "completed")

        source_artifacts = EDAArtifactReferences(
            analysis_plan="agent_2/analysis_plan.json",
            analytics_preflight=preflight_ref,
            prepared_data_manifest="prepared_data_manifest.json",
            prepared_profile="prepared_profile.json",
            run_manifest="run_manifest.json",
        )
        column_metadata = {
            table.table_name: {col.column_name: col for col in table.column_roles}
            for table in plan.tables
        }
        provenance_meta: dict[str, Any] = {
            "phase": EDA_PHASE_ID,
            "analysis_plan_schema_version": plan.schema_version,
            "registered_handlers": self.dispatcher.supported_families(),
            "preflight_validated": preflight is not None,
        }

        context = EDAExecutionContext(
            run_id=reader.run_id,
            run_directory=reader.run_directory,
            reader=reader,
            analysis_plan=plan,
            preflight=preflight,
            source_artifacts=source_artifacts,
            table_metadata=table_metadata,
            column_metadata=column_metadata,
            config=self.config,
            started_at=started_wall,
            provenance=provenance_meta,
        )
        normalized_selected_columns: dict[str, list[str]] | None = None
        if selected_columns is not None:
            if not isinstance(selected_columns, dict) or not selected_columns:
                raise EDAFailureError(
                    "Column selection",
                    "selected_columns must be a non-empty table-to-columns mapping or None",
                )
            normalized_selected_columns = {}
            for table_name, columns in selected_columns.items():
                if table_name not in plan.planning_scope.planned_tables:
                    raise EDAFailureError(
                        "Column selection",
                        f"table '{table_name}' is not present in analysis_plan planned_tables",
                    )
                if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
                    raise EDAFailureError(
                        "Column selection",
                        f"selected columns for table '{table_name}' must be a sequence",
                    )
                names = list(columns)
                if any(not isinstance(name, str) or not name.strip() for name in names):
                    raise EDAFailureError(
                        "Column selection",
                        f"selected columns for table '{table_name}' must be non-empty strings",
                    )
                if len(names) != len(set(names)):
                    raise EDAFailureError(
                        "Column selection",
                        f"selected columns for table '{table_name}' must not contain duplicates",
                    )
                metadata = table_metadata.get(table_name)
                known_columns = {column.name for column in metadata.column_schema} if metadata else set()
                unknown = [name for name in names if name not in known_columns]
                if unknown:
                    raise EDAFailureError(
                        "Column selection",
                        f"selected column '{unknown[0]}' is not present in prepared metadata for table '{table_name}'",
                    )
                normalized_selected_columns[table_name] = names

        warnings: list[str] = []
        limitations: list[str] = list(plan.limitations)
        if not self.config.verify_checksum:
            warnings.append("SHA-256 verification is disabled for EDA prepared-table loading.")
        if preflight is None:
            warnings.append("agent_2/analytics_preflight.json was not present; upstream validation used PreparedDataReader.")

        tasks, invalidation_by_candidate = self._build_tasks(
            plan,
            selected_tables=selected_tables,
            table_metadata=table_metadata,
            selected_columns=normalized_selected_columns,
            descriptive_enabled=self._descriptive_enabled,
        )
        if not self.dispatcher.supported_families():
            warnings.append(
                "No statistical analysis handlers are registered; eligible tasks cannot produce analytical results."
            )

        logger.info(
            "Starting EDA execution",
            extra={
                "run_id": reader.run_id,
                "planned_task_count": len(tasks),
                "registered_handler_count": len(self.dispatcher.supported_families()),
                "enabled": self.config.enabled,
            },
        )

        records: list[EDAExecutionRecord] = []
        selected_task_count = sum(
            1
            for task in tasks
            if self.config.enabled
            and task.parameters.get("selection_excluded") is not True
            and (
                task.eligibility_status == "eligible"
                or (
                    task.eligibility_status == "conditional"
                    and self.config.include_conditional_candidates
                )
            )
        )
        reference_errors_by_task = {
            task.task_id: context.validate_references(
                table_scope=task.table_scope,
                required_columns=task.required_columns,
            )
            for task in tasks
        }
        self._notify(stage_callback, "EDA task dispatch", "running")
        try:
            for task in tasks:
                file_refs = context.prepared_file_references(task.table_scope)
                ref_errors = reference_errors_by_task[task.task_id]
                if ref_errors:
                    record = build_execution_record(
                        task=task,
                        status="failed",
                        run_id=reader.run_id,
                        prepared_data_manifest_ref=source_artifacts.prepared_data_manifest,
                        prepared_file_references=file_refs,
                        error=EDAErrorInfo(
                            error_type="ReferenceValidationError",
                            message="; ".join(ref_errors),
                            stage="Task reference validation",
                        ),
                        execution_mode="not_executed",
                    )
                elif task.parameters.get("selection_excluded") is True:
                    record = build_execution_record(
                        task=task,
                        status="skipped",
                        run_id=reader.run_id,
                        prepared_data_manifest_ref=source_artifacts.prepared_data_manifest,
                        prepared_file_references=file_refs,
                        skip_reason=str(
                            task.parameters.get("selection_reason", "Task excluded by execution selection.")
                        ),
                        execution_mode="not_executed",
                    )
                elif not self.config.enabled:
                    record = build_execution_record(
                        task=task,
                        status="skipped",
                        run_id=reader.run_id,
                        prepared_data_manifest_ref=source_artifacts.prepared_data_manifest,
                        prepared_file_references=file_refs,
                        skip_reason="EDA execution is disabled by configuration.",
                        execution_mode="not_executed",
                    )
                elif task.eligibility_status == "ineligible":
                    reasons = invalidation_by_candidate.get(
                        task.source_candidate_id,
                        ["Task was marked ineligible by Phase 2 analysis planning."],
                    )
                    record = build_execution_record(
                        task=task,
                        status="skipped",
                        run_id=reader.run_id,
                        prepared_data_manifest_ref=source_artifacts.prepared_data_manifest,
                        prepared_file_references=file_refs,
                        skip_reason="; ".join(reasons),
                        execution_mode="not_executed",
                    )
                elif task.eligibility_status == "conditional" and not self.config.include_conditional_candidates:
                    record = build_execution_record(
                        task=task,
                        status="skipped",
                        run_id=reader.run_id,
                        prepared_data_manifest_ref=source_artifacts.prepared_data_manifest,
                        prepared_file_references=file_refs,
                        skip_reason="Conditional candidates are disabled by EDA execution configuration.",
                        execution_mode="not_executed",
                    )
                else:
                    if not self.dispatcher.is_supported(task.analysis_family) and not self.config.record_unsupported_as_skipped:
                        record = build_execution_record(
                            task=task,
                            status="failed",
                            run_id=reader.run_id,
                            prepared_data_manifest_ref=source_artifacts.prepared_data_manifest,
                            prepared_file_references=file_refs,
                            error=EDAErrorInfo(
                                error_type="UnsupportedAnalysisFamilyError",
                                message=f"No handler registered for analysis family '{task.analysis_family}'.",
                                stage="Task dispatch",
                            ),
                            execution_mode="not_executed",
                        )
                    else:
                        record = self.dispatcher.dispatch(
                            task,
                            context,
                            references_validated=True,
                        )
                records.append(record)
                if record.status == "failed" and not self.config.continue_on_task_error:
                    warnings.append(
                        f"Execution halted after task '{task.task_id}' failed (continue_on_task_error=False)."
                    )
                    break

            load_diagnostics = context.load_counts
            family_results = context.family_results()
        finally:
            context.release_all()

        # If halted early due to continue_on_task_error=False, record remaining tasks as skipped
        # so summary totals always reconcile strictly with total_planned_tasks.
        if len(records) < len(tasks):
            executed_ids = {record.task_id for record in records}
            for task in tasks:
                if task.task_id in executed_ids:
                    continue
                records.append(
                    build_execution_record(
                        task=task,
                        status="failed" if reference_errors_by_task[task.task_id] else "skipped",
                        run_id=reader.run_id,
                        prepared_data_manifest_ref=source_artifacts.prepared_data_manifest,
                        prepared_file_references=context.prepared_file_references(task.table_scope),
                        error=(
                            EDAErrorInfo(
                                error_type="ReferenceValidationError",
                                message="; ".join(reference_errors_by_task[task.task_id]),
                                stage="Task reference validation",
                            )
                            if reference_errors_by_task[task.task_id]
                            else None
                        ),
                        skip_reason=(
                            None
                            if reference_errors_by_task[task.task_id]
                            else "Skipped because execution stopped after an earlier task failure."
                        ),
                        execution_mode="not_executed",
                    )
                )

        self._notify(stage_callback, "EDA task dispatch", "completed")

        duration_ms = round((time.perf_counter() - started_perf) * 1000.0, 3)
        if self.config.persist_diagnostics:
            provenance_meta["table_load_counts"] = load_diagnostics
        summary = self._build_summary(
            run_id=reader.run_id,
            tasks=tasks,
            records=records,
            warnings=warnings,
            limitations=limitations,
            duration_ms=duration_ms,
            config=self.config,
            selected_task_count=selected_task_count,
        )
        records_artifact = EDARecordsArtifact(
            schema_version=EDA_SCHEMA_VERSION,
            run_id=reader.run_id,
            phase=EDA_PHASE_ID,
            record_count=len(records),
            records=records,
        )
        eda_manifest = EDAManifest(
            schema_version=EDA_SCHEMA_VERSION,
            run_id=reader.run_id,
            phase=EDA_PHASE_ID,
            execution_status=summary.overall_status,
            created_at=started_wall,
            agent_name=self.agent_name,
            agent_version=self.agent_version,
            source_artifacts=source_artifacts,
            output_artifacts=EDAOutputReferences(),
            summary_counts={
                "total_planned_tasks": summary.total_planned_tasks,
                "total_eligible_tasks": summary.total_eligible_tasks,
                "total_conditional_tasks": summary.total_conditional_tasks,
                "total_selected_tasks": summary.total_selected_tasks,
                "total_successful_tasks": summary.total_successful_tasks,
                "total_skipped_tasks": summary.total_skipped_tasks,
                "total_failed_tasks": summary.total_failed_tasks,
                "successful_tasks": summary.successful_tasks,
                "skipped_tasks": summary.skipped_tasks,
                "failed_tasks": summary.failed_tasks,
            },
            config=asdict(self.config),
            provenance=provenance_meta if self.config.record_execution_metadata else {},
        )

        self._notify(stage_callback, "EDA artifact persistence", "running")
        try:
            artifact_paths = write_eda_artifacts(
                run_directory=reader.run_directory,
                file_manager=self.file_manager,
                eda_manifest=eda_manifest,
                execution_summary=summary,
                execution_records=records_artifact,
                family_results=family_results,
            )
        except AnalyticsArtifactWriterError as exc:
            self._notify(stage_callback, "EDA artifact persistence", "failed")
            raise EDAFailureError("EDA artifact persistence", sanitize_error_message(exc), cause=exc) from exc
        self._notify(stage_callback, "EDA artifact persistence", "completed")

        logger.info(
            "Completed EDA execution",
            extra={
                "run_id": reader.run_id,
                "overall_status": summary.overall_status,
                "planned_tasks": summary.total_planned_tasks,
                "successful_tasks": summary.successful_tasks,
                "skipped_tasks": summary.skipped_tasks,
                "failed_tasks": summary.failed_tasks,
            },
        )
        return {
            "run_id": reader.run_id,
            "status": summary.overall_status,
            "eda_manifest": eda_manifest,
            "execution_summary": summary,
            "execution_records": records_artifact,
            "artifacts": artifact_paths,
        }
