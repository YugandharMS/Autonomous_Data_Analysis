"""Standalone foundation agent for validating Agent 1 prepared-data runs."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from analytics.analysis_eligibility import AnalysisEligibilityConfig
from analytics.analysis_planner import build_analysis_plan
from analytics.eda.execution import (
    AnalysisDispatcher,
    EDAExecutionConfig,
    EDAExecutor,
    EDAFailureError,
)
from schemas.analysis_plan_schema import AnalysisPlanReport
from schemas.analytics_schema import (
    AnalyticsInputReferences,
    AnalyticsPreflightReport,
    AnalyticsTableReference,
)
from tools.analytics_artifact_writer import write_analysis_plan, write_analytics_preflight
from tools.file_manager import FileManager
from tools.prepared_data_reader import PreparedDataReader, PreparedDataReaderError


ANALYTICS_AGENT_VERSION = "1.0"
logger = logging.getLogger(__name__)


class AnalyticsAgentError(RuntimeError):
    """Raised when AnalyticsAgent preflight validation or persistence fails."""

    def __init__(self, stage: str, message: str, *, cause: Exception | None = None) -> None:
        super().__init__(f"{stage} failed: {message}")
        self.stage = stage
        if cause is not None:
            self.__cause__ = cause


class AnalyticsAgent:
    """Create a safe Phase 1 input preflight without performing analytics."""

    def __init__(
        self,
        *,
        output_root: str | Path | None = None,
        agent_name: str = "AnalyticsAgent",
        agent_version: str = ANALYTICS_AGENT_VERSION,
        verify_checksum: bool = True,
    ) -> None:
        if not isinstance(agent_name, str) or not agent_name.strip():
            raise ValueError("agent_name must be a non-empty string")
        if not isinstance(agent_version, str) or not agent_version.strip():
            raise ValueError("agent_version must be a non-empty string")
        if not isinstance(verify_checksum, bool):
            raise ValueError("verify_checksum must be a boolean")
        project_root = Path(__file__).resolve().parents[1]
        resolved_output_root = project_root / "output" if output_root is None else output_root
        self.file_manager = FileManager(resolved_output_root)
        self.agent_name = agent_name
        self.agent_version = agent_version
        self.verify_checksum = verify_checksum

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
                "Analytics stage callback failed",
                extra={
                    "stage_name": stage,
                    "stage_state": state,
                    "callback_error_type": type(exc).__name__,
                },
            )

    def _run_stage(
        self,
        stage: str,
        operation: Callable[..., Any],
        *args: Any,
        stage_callback: Callable[[str, str], None] | None = None,
        **kwargs: Any,
    ) -> Any:
        self._notify(stage_callback, stage, "running")
        try:
            result = operation(*args, **kwargs)
        except Exception as exc:
            self._notify(stage_callback, stage, "failed")
            if isinstance(exc, AnalyticsAgentError):
                raise
            raise AnalyticsAgentError(stage, str(exc) or type(exc).__name__, cause=exc) from exc
        self._notify(stage_callback, stage, "completed")
        return result

    def run(
        self,
        *,
        run_directory: str | Path,
        required_tables: Sequence[str] | None = None,
        expected_run_id: str | None = None,
        stage_callback: Callable[[str, str], None] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(run_directory, (str, Path)):
            raise AnalyticsAgentError(
                "Analytics input validation",
                "run_directory must be a string or Path",
            )
        if expected_run_id is not None:
            if not isinstance(expected_run_id, str) or not expected_run_id.strip():
                raise AnalyticsAgentError(
                    "Run ID validation",
                    "expected_run_id must be a non-empty string or None",
                )

        if required_tables is not None:
            if isinstance(required_tables, (str, bytes)) or not isinstance(required_tables, Sequence):
                raise AnalyticsAgentError(
                    "Table selection",
                    "required_tables must be an explicit sequence of names",
                )
            selection = list(required_tables)
            if any(not isinstance(name, str) or not name.strip() for name in selection):
                raise AnalyticsAgentError(
                    "Table selection",
                    "required table names must be non-empty strings",
                )
            if len(selection) != len(set(selection)):
                raise AnalyticsAgentError(
                    "Table selection",
                    "required_tables must not contain duplicate names",
                )
        else:
            selection = []

        try:
            reader = PreparedDataReader(
                run_directory,
                output_root=self.file_manager.output_root,
                verify_checksum=self.verify_checksum,
                expected_run_id=expected_run_id,
            )
        except Exception as exc:
            self._notify(stage_callback, "Analytics input validation", "failed")
            if isinstance(exc, PreparedDataReaderError):
                raise AnalyticsAgentError(
                    exc.stage,
                    str(exc).split(" failed: ", 1)[-1],
                    cause=exc,
                ) from exc
            if isinstance(exc, AnalyticsAgentError):
                raise
            raise AnalyticsAgentError(
                "Analytics input validation",
                str(exc) or type(exc).__name__,
                cause=exc,
            ) from exc
        self._notify(stage_callback, "Analytics input validation", "completed")

        loaded_tables: dict[str, pd.DataFrame] = {}
        if selection:
            loaded_tables = self._run_stage(
                "Selected table loading",
                reader.load_tables,
                selection,
                stage_callback=stage_callback,
            )

        available_tables: list[AnalyticsTableReference] = []
        for name in reader.list_tables():
            table = reader.get_table_metadata(name)
            available_tables.append(
                AnalyticsTableReference(
                    logical_table_name=name,
                    path=table.path,
                    storage_format="parquet",
                    row_count=table.row_count,
                    column_count=table.column_count,
                    file_size_bytes=table.file_size_bytes,
                    validation_status="validated",
                    sha256_verified=(name in loaded_tables and self.verify_checksum),
                    checksum=(
                        table.sha256
                        if name in loaded_tables and self.verify_checksum
                        else None
                    ),
                )
            )

        warnings: list[str] = []
        if not self.verify_checksum:
            warnings.append(
                "SHA-256 verification is disabled; file-size and PyArrow metadata validation remain enabled."
            )

        preflight = self._run_stage(
            "Analytics preflight construction",
            AnalyticsPreflightReport,
            run_id=reader.run_id,
            agent_name=self.agent_name,
            agent_version=self.agent_version,
            status="ready",
            created_at=datetime.now(timezone.utc),
            input_artifacts=AnalyticsInputReferences(
                profiling_report=reader.get_source_profile_reference(),
                prepared_profile="prepared_profile.json",
                prepared_data_manifest="prepared_data_manifest.json",
                run_manifest="run_manifest.json",
            ),
            available_tables=available_tables,
            requested_tables=selection,
            loaded_tables=list(loaded_tables),
            total_available_tables=len(available_tables),
            total_rows=sum(table.row_count for table in available_tables),
            total_columns=sum(table.column_count for table in available_tables),
            warnings=warnings,
            validation_summary={
                "manifest_status": "completed",
                "profiling_report_validated": True,
                "prepared_profile_validated": True,
                "run_manifest_validated": True,
                "selected_table_count": len(loaded_tables),
                "checksum_verification": "enabled" if self.verify_checksum else "disabled",
            },
            stage_callback=stage_callback,
        )

        artifacts = self._run_stage(
            "Analytics preflight persistence",
            write_analytics_preflight,
            run_directory=reader.run_directory,
            file_manager=self.file_manager,
            preflight=preflight,
            stage_callback=stage_callback,
        )
        self._notify(stage_callback, "Workflow completion", "completed")
        return {
            "run_id": reader.run_id,
            "status": "ready",
            "preflight": preflight,
            "loaded_tables": loaded_tables,
            "artifacts": artifacts,
        }

    def _load_existing_preflight(
        self,
        reader: PreparedDataReader,
    ) -> AnalyticsPreflightReport | None:
        """Read and validate an existing Phase 1 preflight artifact if present."""
        try:
            preflight_path = self.file_manager.resolve_run_path(
                reader.run_directory,
                "agent_2/analytics_preflight.json",
            )
            if not preflight_path.is_file():
                return None
            payload = json.loads(preflight_path.read_text(encoding="utf-8"))
            report = AnalyticsPreflightReport.model_validate(payload)
            if report.run_id != reader.run_id:
                logger.warning(
                    "Existing analytics_preflight.json run_id mismatch; ignoring for planning reuse",
                    extra={"expected_run_id": reader.run_id},
                )
                return None
            return report
        except Exception as exc:
            logger.warning(
                "Existing analytics_preflight.json could not be reused",
                extra={"error_type": type(exc).__name__},
            )
            return None

    def _collect_bounded_samples(
        self,
        *,
        reader: PreparedDataReader,
        planned_tables: Sequence[str],
        prepared_profile: dict[str, Any],
        sample_size: int,
    ) -> dict[str, dict[str, list[Any]]]:
        """Collect bounded deterministic samples one table at a time when opted in."""
        prepared_tables_by_name = {
            entry["table_name"]: entry
            for entry in prepared_profile.get("tables", [])
            if isinstance(entry, dict) and isinstance(entry.get("table_name"), str)
        }
        samples: dict[str, dict[str, list[Any]]] = {}
        for table_name in planned_tables:
            meta = reader.get_table_metadata(table_name)
            prepared_table = prepared_tables_by_name.get(table_name, {})
            raw_cols = prepared_table.get("columns", [])
            pos_to_col = {
                col["position"]: col
                for col in raw_cols
                if isinstance(col, dict) and isinstance(col.get("position"), int)
            }
            candidate_cols = [
                col.name
                for col in meta.column_schema
                if (
                    col.null_count < meta.row_count
                    and (
                        "str" in col.pandas_dtype.lower()
                        or "object" in col.pandas_dtype.lower()
                        or "string" in col.arrow_type.lower()
                        or "utf8" in col.arrow_type.lower()
                    )
                    and pos_to_col.get(col.position, {}).get("logical_type") in {None, "unknown", "categorical"}
                )
            ]
            if not candidate_cols:
                continue
            dataframe = reader.load_table(table_name)
            try:
                table_samples: dict[str, list[Any]] = {}
                for column_name in candidate_cols:
                    table_samples[column_name] = (
                        dataframe[column_name].dropna().head(sample_size).tolist()
                    )
                if table_samples:
                    samples[table_name] = table_samples
            finally:
                del dataframe
        return samples

    def create_analysis_plan(
        self,
        *,
        run_directory: str | Path,
        selected_tables: Sequence[str] | None = None,
        expected_run_id: str | None = None,
        eligibility_config: AnalysisEligibilityConfig | None = None,
        enable_bounded_value_inspection: bool = False,
        bounded_sample_size: int = 200,
        stage_callback: Callable[[str, str], None] | None = None,
    ) -> dict[str, Any]:
        """Execute Phase 2 analytical planning and persist ``agent_2/analysis_plan.json``."""
        if not isinstance(run_directory, (str, Path)):
            raise AnalyticsAgentError(
                "Analysis planning input validation",
                "run_directory must be a string or Path",
            )
        if expected_run_id is not None:
            if not isinstance(expected_run_id, str) or not expected_run_id.strip():
                raise AnalyticsAgentError(
                    "Run ID validation",
                    "expected_run_id must be a non-empty string or None",
                )
        if not isinstance(enable_bounded_value_inspection, bool):
            raise AnalyticsAgentError(
                "Analysis planning configuration",
                "enable_bounded_value_inspection must be a boolean",
            )
        if isinstance(bounded_sample_size, bool) or not isinstance(bounded_sample_size, int) or bounded_sample_size < 1:
            raise AnalyticsAgentError(
                "Analysis planning configuration",
                "bounded_sample_size must be a positive integer",
            )
        if eligibility_config is not None and not isinstance(eligibility_config, AnalysisEligibilityConfig):
            raise AnalyticsAgentError(
                "Analysis planning configuration",
                "eligibility_config must be an AnalysisEligibilityConfig or None",
            )

        try:
            reader = PreparedDataReader(
                run_directory,
                output_root=self.file_manager.output_root,
                verify_checksum=self.verify_checksum,
                expected_run_id=expected_run_id,
            )
        except Exception as exc:
            self._notify(stage_callback, "Analysis planning input validation", "failed")
            if isinstance(exc, PreparedDataReaderError):
                raise AnalyticsAgentError(
                    exc.stage,
                    str(exc).split(" failed: ", 1)[-1],
                    cause=exc,
                ) from exc
            if isinstance(exc, AnalyticsAgentError):
                raise
            raise AnalyticsAgentError(
                "Analysis planning input validation",
                str(exc) or type(exc).__name__,
                cause=exc,
            ) from exc
        self._notify(stage_callback, "Analysis planning input validation", "completed")

        available_names = sorted(reader.list_tables())
        if selected_tables is not None:
            if isinstance(selected_tables, (str, bytes)) or not isinstance(selected_tables, Sequence):
                raise AnalyticsAgentError(
                    "Table selection",
                    "selected_tables must be an explicit sequence of names or None",
                )
            selection = list(selected_tables)
            if not selection:
                raise AnalyticsAgentError(
                    "Table selection",
                    "selected_tables must not be empty when explicitly supplied",
                )
            if any(not isinstance(name, str) or not name.strip() for name in selection):
                raise AnalyticsAgentError(
                    "Table selection",
                    "selected table names must be non-empty strings",
                )
            if len(selection) != len(set(selection)):
                raise AnalyticsAgentError(
                    "Table selection",
                    "selected_tables must not contain duplicate names",
                )
            unknown = [name for name in selection if name not in available_names]
            if unknown:
                raise AnalyticsAgentError(
                    "Table selection",
                    f"unknown logical table '{unknown[0]}'",
                )
            planned_names = sorted(selection)
        else:
            planned_names = available_names

        logger.info(
            "Starting Phase 2 analytical planning",
            extra={
                "run_id": reader.run_id,
                "available_table_count": len(available_names),
                "planned_table_count": len(planned_names),
                "bounded_inspection": enable_bounded_value_inspection,
            },
        )

        existing_preflight = self._load_existing_preflight(reader)
        prepared_profile = reader.get_prepared_profile()
        profiling_report = reader.get_profiling_report()
        table_manifests = {
            name: reader.get_table_metadata(name)
            for name in available_names
        }
        input_artifacts = AnalyticsInputReferences(
            profiling_report=reader.get_source_profile_reference(),
            prepared_profile="prepared_profile.json",
            prepared_data_manifest="prepared_data_manifest.json",
            run_manifest="run_manifest.json",
        )

        bounded_samples: dict[str, dict[str, list[Any]]] | None = None
        data_loading_mode = "metadata_only"
        if enable_bounded_value_inspection:
            bounded_samples = self._run_stage(
                "Bounded value inspection",
                self._collect_bounded_samples,
                reader=reader,
                planned_tables=planned_names,
                prepared_profile=prepared_profile,
                sample_size=bounded_sample_size,
                stage_callback=stage_callback,
            )
            data_loading_mode = "bounded_sample_inspection"

        plan: AnalysisPlanReport = self._run_stage(
            "Analytical planning",
            build_analysis_plan,
            run_id=reader.run_id,
            agent_name=self.agent_name,
            agent_version=self.agent_version,
            input_artifacts=input_artifacts,
            table_manifests=table_manifests,
            prepared_profile=prepared_profile,
            profiling_report=profiling_report,
            selected_tables=selected_tables,
            eligibility_config=eligibility_config,
            bounded_samples=bounded_samples,
            data_loading_mode=data_loading_mode,
            stage_callback=stage_callback,
        )

        artifacts = self._run_stage(
            "Analysis plan persistence",
            write_analysis_plan,
            run_directory=reader.run_directory,
            file_manager=self.file_manager,
            analysis_plan=plan,
            stage_callback=stage_callback,
        )

        total_columns_assessed = sum(len(table.column_roles) for table in plan.tables)
        logger.info(
            "Completed Phase 2 analytical planning",
            extra={
                "run_id": reader.run_id,
                "planning_status": plan.planning_status,
                "tables_planned": len(plan.tables),
                "columns_assessed": total_columns_assessed,
                "relationships_evaluated": plan.relationship_plan.total_evaluated,
                "candidates_generated": plan.analysis_plan.total_candidates,
                "artifact_path": artifacts["analysis_plan"],
            },
        )
        self._notify(stage_callback, "Workflow completion", "completed")
        return {
            "run_id": reader.run_id,
            "status": plan.planning_status,
            "analysis_plan": plan,
            "preflight": existing_preflight,
            "preflight_reused": existing_preflight is not None,
            "artifacts": artifacts,
        }

    def run_eda(
        self,
        *,
        run_directory: str | Path,
        expected_run_id: str | None = None,
        eda_config: EDAExecutionConfig | None = None,
        dispatcher: AnalysisDispatcher | None = None,
        selected_tables: Sequence[str] | None = None,
        selected_columns: dict[str, Sequence[str]] | None = None,
        stage_callback: Callable[[str, str], None] | None = None,
    ) -> dict[str, Any]:
        """Execute descriptive EDA over a Phase 2 planned prepared-data run."""
        active_config = (
            eda_config
            if eda_config is not None
            else EDAExecutionConfig(verify_checksum=self.verify_checksum)
        )
        if not isinstance(active_config, EDAExecutionConfig):
            raise AnalyticsAgentError(
                "EDA configuration",
                "eda_config must be an EDAExecutionConfig or None",
            )
        executor = EDAExecutor(
            output_root=self.file_manager.output_root,
            agent_name=self.agent_name,
            agent_version=self.agent_version,
            config=active_config,
            dispatcher=dispatcher,
        )
        try:
            result = executor.execute(
                run_directory=run_directory,
                expected_run_id=expected_run_id,
                selected_tables=selected_tables,
                selected_columns=selected_columns,
                stage_callback=stage_callback,
            )
        except EDAFailureError as exc:
            raise AnalyticsAgentError(
                exc.stage,
                str(exc).split(" failed: ", 1)[-1],
                cause=exc,
            ) from exc
        except Exception as exc:
            raise AnalyticsAgentError(
                "EDA execution",
                str(exc) or type(exc).__name__,
                cause=exc,
            ) from exc
        self._notify(stage_callback, "Workflow completion", "completed")
        return result