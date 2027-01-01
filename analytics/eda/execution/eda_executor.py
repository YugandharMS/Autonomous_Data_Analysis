"""Coordinator for Phase 3.1 EDA execution foundation."""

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


logger = logging.getLogger(__name__)
_PRIORITY_RANK: dict[str, int] = {"high": 0, "medium": 1, "low": 2}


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
        for table_name in plan.planning_scope.planned_tables:
            if table_name not in available_tables:
                raise EDAFailureError(
                    "Plan consistency validation",
                    f"analysis_plan references table '{table_name}' missing from prepared_data_manifest.json",
                )
        for table_plan in plan.tables:
            meta = reader.get_table_metadata(table_plan.table_name)
            manifest_cols = {col.name for col in meta.column_schema}
            for col_name in table_plan.understanding.ordered_columns:
                if col_name not in manifest_cols:
                    raise EDAFailureError(
                        "Plan consistency validation",
                        f"analysis_plan references column '{col_name}' missing from prepared schema of '{table_plan.table_name}'",
                    )
        return {
            name: reader.get_table_metadata(name)
            for name in sorted(plan.planning_scope.planned_tables)
        }

    @staticmethod
    def _build_tasks(
        plan: AnalysisPlanReport,
        *,
        selected_tables: Sequence[str] | None,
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
        for candidate in plan.analysis_plan.candidates:
            if selected_set is not None and not set(candidate.table_scope).issubset(selected_set):
                continue
            parameters: dict[str, object] = {}
            if candidate.geographic_mode is not None:
                parameters["geographic_mode"] = candidate.geographic_mode
            task_id = build_task_id(
                run_id=plan.run_id,
                source_candidate_id=candidate.candidate_id,
                analysis_family=candidate.analysis_family,
                table_scope=candidate.table_scope,
                required_columns=candidate.required_columns,
            )
            tasks.append(
                EDATaskSpec(
                    task_id=task_id,
                    source_candidate_id=candidate.candidate_id,
                    analysis_family=candidate.analysis_family,
                    table_scope=sorted(candidate.table_scope),
                    required_columns={
                        table: sorted(cols)
                        for table, cols in sorted(candidate.required_columns.items())
                    },
                    eligibility_status=candidate.eligibility_status,
                    execution_owner=candidate.execution_owner,
                    execution_priority=candidate.execution_priority,
                    parameters=parameters,
                )
            )
            if candidate.invalidation_reasons:
                invalidation_by_candidate[candidate.candidate_id] = list(candidate.invalidation_reasons)

        tasks.sort(
            key=lambda task: (
                _PRIORITY_RANK.get(task.execution_priority, 99),
                task.analysis_family,
                tuple(task.table_scope),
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
        stage_callback: Callable[[str, str], None] | None = None,
    ) -> dict[str, Any]:
        """Run Phase 3.1 validation, task dispatch, and artifact persistence."""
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

        warnings: list[str] = []
        limitations: list[str] = list(plan.limitations)
        if not self.config.verify_checksum:
            warnings.append("SHA-256 verification is disabled for EDA prepared-table loading.")
        if preflight is None:
            warnings.append("agent_2/analytics_preflight.json was not present; upstream validation used PreparedDataReader.")

        tasks, invalidation_by_candidate = self._build_tasks(plan, selected_tables=selected_tables)
        if not self.dispatcher.supported_families():
            warnings.append(
                "No statistical analysis handlers are registered in Phase 3.1; unsupported tasks are recorded as skipped."
            )

        logger.info(
            "Starting Phase 3.1 EDA execution foundation",
            extra={
                "run_id": reader.run_id,
                "planned_task_count": len(tasks),
                "registered_handler_count": len(self.dispatcher.supported_families()),
                "enabled": self.config.enabled,
            },
        )

        records: list[EDAExecutionRecord] = []
        self._notify(stage_callback, "EDA task dispatch", "running")
        try:
            for task in tasks:
                file_refs = context.prepared_file_references(task.table_scope)
                if not self.config.enabled:
                    records.append(
                        build_execution_record(
                            task=task,
                            status="skipped",
                            run_id=reader.run_id,
                            prepared_data_manifest_ref=source_artifacts.prepared_data_manifest,
                            prepared_file_references=file_refs,
                            skip_reason="EDA execution is disabled by configuration.",
                            execution_mode="not_executed",
                        )
                    )
                    continue

                if task.eligibility_status == "ineligible":
                    reasons = invalidation_by_candidate.get(
                        task.source_candidate_id,
                        ["Task was marked ineligible by Phase 2 analysis planning."],
                    )
                    records.append(
                        build_execution_record(
                            task=task,
                            status="skipped",
                            run_id=reader.run_id,
                            prepared_data_manifest_ref=source_artifacts.prepared_data_manifest,
                            prepared_file_references=file_refs,
                            skip_reason="; ".join(reasons),
                            execution_mode="not_executed",
                        )
                    )
                    continue

                if (
                    task.eligibility_status == "conditional"
                    and not self.config.include_conditional_candidates
                ):
                    records.append(
                        build_execution_record(
                            task=task,
                            status="skipped",
                            run_id=reader.run_id,
                            prepared_data_manifest_ref=source_artifacts.prepared_data_manifest,
                            prepared_file_references=file_refs,
                            skip_reason="Conditional candidates are disabled by EDA execution configuration.",
                            execution_mode="not_executed",
                        )
                    )
                    continue

                # Skip unsupported families without loading prepared Parquet files.
                if not self.dispatcher.is_supported(task.analysis_family):
                    if not self.config.record_unsupported_as_skipped:
                        records.append(
                            build_execution_record(
                                task=task,
                                status="failed",
                                run_id=reader.run_id,
                                prepared_data_manifest_ref=source_artifacts.prepared_data_manifest,
                                prepared_file_references=file_refs,
                                error=EDAErrorInfo(
                                    error_type="UnsupportedAnalysisFamilyError",
                                    message=(
                                        f"No handler registered for analysis family '{task.analysis_family}'."
                                    ),
                                    stage="Task dispatch",
                                ),
                                execution_mode="not_executed",
                            )
                        )
                    else:
                        records.append(self.dispatcher.dispatch(task, context))
                else:
                    # Ensure required tables are validated/loadable via PreparedDataReader before dispatch.
                    load_error: Exception | None = None
                    for table_name in task.table_scope:
                        if table_name not in table_metadata:
                            continue
                        try:
                            context.get_table(table_name)
                        except Exception as exc:
                            load_error = exc
                            break
                    if load_error is not None:
                        record = build_execution_record(
                            task=task,
                            status="failed",
                            run_id=reader.run_id,
                            prepared_data_manifest_ref=source_artifacts.prepared_data_manifest,
                            prepared_file_references=file_refs,
                            error=EDAErrorInfo(
                                error_type=type(load_error).__name__,
                                message=sanitize_error_message(load_error),
                                stage="Prepared table loading",
                            ),
                            execution_mode="not_executed",
                        )
                        records.append(record)
                    else:
                        records.append(self.dispatcher.dispatch(task, context))

                if records[-1].status == "failed" and not self.config.continue_on_task_error:
                    warnings.append(
                        f"Execution halted after task '{task.task_id}' failed (continue_on_task_error=False)."
                    )
                    break

            load_diagnostics = context.load_counts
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
                        status="skipped",
                        run_id=reader.run_id,
                        prepared_data_manifest_ref=source_artifacts.prepared_data_manifest,
                        prepared_file_references=context.prepared_file_references(task.table_scope),
                        skip_reason="Skipped because execution stopped after an earlier task failure.",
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
            )
        except AnalyticsArtifactWriterError as exc:
            self._notify(stage_callback, "EDA artifact persistence", "failed")
            raise EDAFailureError("EDA artifact persistence", sanitize_error_message(exc), cause=exc) from exc
        self._notify(stage_callback, "EDA artifact persistence", "completed")

        logger.info(
            "Completed Phase 3.1 EDA execution foundation",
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
