"""Standalone foundation agent for validating Agent 1 prepared-data runs."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from schemas.analytics_schema import (
    AnalyticsInputReferences,
    AnalyticsPreflightReport,
    AnalyticsTableReference,
)
from tools.analytics_artifact_writer import write_analytics_preflight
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