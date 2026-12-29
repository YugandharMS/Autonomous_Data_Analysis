"""Deterministic orchestration entry point for Agent 1 profiling."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

from schemas.profiling_schema import ProfilingReport
from tools.artifact_writer import ARTIFACT_WRITER_VERSION, write_profiling_artifacts
from tools.cleaner import CleaningConfig, PreparedDataConfig, clean_tables
from tools.data_loader import discover_sources, load_source
from tools.file_manager import FileManager
from tools.profiler import profile_tables
from tools.quality_engine import QualityConfig, evaluate
from tools.relationship_engine import RelationshipConfig, infer_relationships
from tools.report_builder import REPORT_BUILDER_VERSION, build_profiling_report


PROFILING_AGENT_VERSION = "0.1.0"
logger = logging.getLogger(__name__)


class ProfilingAgentError(RuntimeError):
    """Raised when an Agent 1 pipeline stage fails."""


class ProfilingAgent:
    """Coordinate the existing deterministic tools into one profiling run.

    The default output root is the repository-level ``output/`` directory.
    Prepared Parquet output is always created. The default policy applies
    conservative whitespace, missing-value, and strict datetime transformations.
    """

    def __init__(
        self,
        *,
        output_root: str | Path | None = None,
        agent_name: str = "ProfilingAgent",
        agent_version: str = PROFILING_AGENT_VERSION,
    ) -> None:
        if not isinstance(agent_name, str) or not agent_name.strip():
            raise ValueError("agent_name must be a non-empty string")
        if not isinstance(agent_version, str) or not agent_version.strip():
            raise ValueError("agent_version must be a non-empty string")
        project_root = Path(__file__).resolve().parents[1]
        resolved_output_root = project_root / "output" if output_root is None else output_root
        self.file_manager = FileManager(resolved_output_root)
        self.agent_name = agent_name
        self.agent_version = agent_version

    @staticmethod
    def _stage(stage_name: str, operation: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return operation(*args, **kwargs)
        except Exception as exc:
            raise ProfilingAgentError(f"{stage_name} failed: {exc}") from exc

    @classmethod
    def _run_stage(
        cls,
        stage_name: str,
        operation: Any,
        *args: Any,
        stage_callback: Callable[[str, str], None] | None = None,
        **kwargs: Any,
    ) -> Any:
        def notify(state: str) -> None:
            if stage_callback is None:
                return
            try:
                stage_callback(stage_name, state)
            except Exception as exc:
                logger.warning(
                    "Profiling stage callback failed",
                    extra={
                        "stage_name": stage_name,
                        "stage_state": state,
                        "callback_error_type": type(exc).__name__,
                    },
                )

        notify("running")
        try:
            result = cls._stage(stage_name, operation, *args, **kwargs)
        except Exception:
            notify("failed")
            raise
        notify("completed")
        return result

    @staticmethod
    def _new_run_id() -> str:
        return f"run_{uuid4().hex}"

    @staticmethod
    def _validate_preparation_config(
        preparation_config: PreparedDataConfig | None,
        cleaning_config: CleaningConfig | None,
    ) -> tuple[CleaningConfig | PreparedDataConfig, PreparedDataConfig | CleaningConfig]:
        if preparation_config is not None and cleaning_config is not None:
            raise ValueError(
                "preparation_config and cleaning_config cannot both be provided; "
                "use preparation_config for the Phase 0 policy"
            )
        if preparation_config is not None:
            if not isinstance(preparation_config, PreparedDataConfig):
                raise TypeError("preparation_config must be a PreparedDataConfig or None")
            return preparation_config, preparation_config
        if cleaning_config is not None:
            if not isinstance(cleaning_config, CleaningConfig):
                raise TypeError("cleaning_config must be a CleaningConfig or None")
            return cleaning_config, PreparedDataConfig(
                trim_string_whitespace=cleaning_config.trim_string_whitespace,
                convert_empty_strings_to_missing=cleaning_config.convert_empty_strings_to_missing,
                parse_datetime_columns=cleaning_config.parse_datetime_columns,
                normalize_column_names=cleaning_config.normalize_column_names,
                drop_exact_duplicate_rows=cleaning_config.drop_exact_duplicate_rows,
            )
        default = PreparedDataConfig()
        return default, default

    @staticmethod
    def _load_tables(
        input_path: str | Path,
    ) -> tuple[dict[str, pd.DataFrame], list[dict[str, Any]], list[dict[str, str]]]:
        sources = discover_sources(input_path)
        if not sources:
            raise ValueError(f"No supported input sources were discovered at '{input_path}'")

        tables: dict[str, pd.DataFrame] = {}
        loaded_source_metadata: list[dict[str, Any]] = []
        failed_sources: list[dict[str, str]] = []
        for source in sources:
            try:
                loaded = load_source(source)
            except (OSError, ValueError, ImportError) as exc:
                failed_sources.append({
                    "filename": str(source.get("filename", "unknown")),
                    "reason": str(exc) or type(exc).__name__,
                })
                continue
            if not isinstance(loaded, Mapping):
                raise TypeError(f"load_source returned a non-mapping for '{source.get('filename', 'unknown')}'")
            metadata = loaded.get("source")
            source_tables = loaded.get("tables")
            if not isinstance(metadata, Mapping) or not isinstance(source_tables, Mapping):
                raise ValueError(f"load_source returned an invalid source record for '{source.get('filename', 'unknown')}'")
            loaded_source_metadata.append(dict(metadata))
            for table_name, dataframe in source_tables.items():
                if not isinstance(table_name, str) or not table_name:
                    raise ValueError(f"Loaded table names must be non-empty strings; got {table_name!r}")
                if not isinstance(dataframe, pd.DataFrame):
                    raise TypeError(f"Loaded table '{table_name}' is not a pandas DataFrame")
                if table_name in tables:
                    raise ValueError(f"Multiple input sources produced duplicate table name '{table_name}'")
                tables[table_name] = dataframe

        if not tables:
            details = "; ".join(f"{item['filename']}: {item['reason']}" for item in failed_sources)
            suffix = f" Load failures: {details}" if details else ""
            raise ValueError(f"No input sources could be loaded.{suffix}")
        return tables, loaded_source_metadata, failed_sources

    def run(
        self,
        input_path: str | Path,
        *,
        run_id: str | None = None,
        cleaning_config: CleaningConfig | None = None,
        preparation_config: PreparedDataConfig | None = None,
        relationship_config: RelationshipConfig | Mapping[str, Any] | None = None,
        quality_config: QualityConfig | None = None,
        stage_callback: Callable[[str, str], None] | None = None,
    ) -> dict[str, Any]:
        """Load, profile, assess, optionally clean, validate and persist one run."""
        if not isinstance(input_path, (str, Path)):
            raise TypeError("input_path must be a string or Path")
        if isinstance(input_path, str) and not input_path.strip():
            raise ValueError("input_path must not be empty or whitespace")
        if run_id is not None and not isinstance(run_id, str):
            raise TypeError("run_id must be a string or None")
        if run_id is not None and not run_id.strip():
            raise ValueError("run_id must not be empty or whitespace")
        if relationship_config is not None and not isinstance(relationship_config, (RelationshipConfig, Mapping)):
            raise TypeError("relationship_config must be a RelationshipConfig, mapping, or None")
        if quality_config is not None and not isinstance(quality_config, QualityConfig):
            raise TypeError("quality_config must be a QualityConfig or None")
        active_cleaning_config, active_preparation_config = (
            self._validate_preparation_config(preparation_config, cleaning_config)
        )
        active_run_id = run_id if run_id is not None else self._new_run_id()

        tables, source_metadata, failed_sources = self._run_stage(
            "Dataset validation and ingestion",
            self._load_tables,
            input_path,
            stage_callback=stage_callback,
        )
        profiles = self._run_stage(
            "Data profiling",
            profile_tables,
            tables,
            stage_callback=stage_callback,
        )
        active_relationship_config = (
            RelationshipConfig(enable_identifier_like_text_relationships=True)
            if relationship_config is None
            else relationship_config
        )
        relationships = self._run_stage(
            "Relationship detection",
            infer_relationships,
            tables,
            profiles,
            config=active_relationship_config,
            stage_callback=stage_callback,
        )
        quality = self._run_stage(
            "Data quality analysis",
            evaluate,
            profiles,
            relationships.get("relationships", []),
            config=quality_config,
            stage_callback=stage_callback,
        )

        cleaning_result = self._run_stage(
            "Data preparation",
            clean_tables,
            tables,
            active_cleaning_config,
            semantic_profiles=profiles,
            stage_callback=stage_callback,
        )
        prepared_tables = cleaning_result["cleaned_tables"]
        prepared_profiles = self._run_stage(
            "Prepared data profiling",
            profile_tables,
            prepared_tables,
            stage_callback=stage_callback,
        )
        prepared_relationships = self._run_stage(
            "Prepared relationship reconciliation",
            infer_relationships,
            prepared_tables,
            prepared_profiles,
            config=active_relationship_config,
            stage_callback=stage_callback,
        )
        prepared_profile = {
            "profile_version": "1.0",
            "run_id": active_run_id,
            "source_profile_reference": "profiling_report.json",
            "prepared_relationship_refresh": True,
            "table_count": prepared_profiles["table_count"],
            "tables": prepared_profiles["tables"],
            "relationships": prepared_relationships.get("relationships", []),
            "relationship_summary": prepared_relationships.get("summary", {}),
        }

        manifest = {
            "source_count": len(source_metadata) + len(failed_sources),
            "sources": source_metadata,
            "failed_sources": failed_sources,
        }
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        provenance = {
            "created_at": created_at,
            "tool_versions": {
                "pandas": pd.__version__,
                "report_builder": REPORT_BUILDER_VERSION,
                "artifact_writer": ARTIFACT_WRITER_VERSION,
            },
        }
        report = self._run_stage(
            "Profiling report construction and validation",
            build_profiling_report,
            run_id=active_run_id,
            agent_metadata={"agent_name": self.agent_name, "agent_version": self.agent_version},
            input_manifest=manifest,
            profile_result=profiles,
            relationship_result=relationships,
            quality_result=quality,
            provenance=provenance,
            cleaning_result=cleaning_result,
            stage_callback=stage_callback,
        )
        if not isinstance(report, ProfilingReport):
            raise ProfilingAgentError("report construction returned an invalid report type")

        artifact_args: dict[str, Any] = {}
        artifact_args["cleaning_result"] = {
            "transformation_log": cleaning_result["transformation_log"],
            "summary": cleaning_result["summary"],
            "config": cleaning_result["config"],
            "cleaning_rule_version": cleaning_result["cleaning_rule_version"],
        }
        artifact_args["prepared_tables"] = prepared_tables
        artifact_args["prepared_profile"] = prepared_profile
        artifact_args["preparation_config"] = (
            {
                "trim_string_whitespace": active_preparation_config.trim_string_whitespace,
                "convert_empty_strings_to_missing": active_preparation_config.convert_empty_strings_to_missing,
                "parse_datetime_columns": active_preparation_config.parse_datetime_columns,
                "normalize_column_names": active_preparation_config.normalize_column_names,
                "drop_exact_duplicate_rows": active_preparation_config.drop_exact_duplicate_rows,
                "export_prepared_csv": active_preparation_config.export_prepared_csv,
            }
            if isinstance(active_preparation_config, PreparedDataConfig)
            else {
                "trim_string_whitespace": active_cleaning_config.trim_string_whitespace,
                "convert_empty_strings_to_missing": active_cleaning_config.convert_empty_strings_to_missing,
                "parse_datetime_columns": active_cleaning_config.parse_datetime_columns,
                "normalize_column_names": active_cleaning_config.normalize_column_names,
                "drop_exact_duplicate_rows": active_cleaning_config.drop_exact_duplicate_rows,
                "export_prepared_csv": False,
            }
        )
        artifact_result = self._run_stage(
            "Profiling artifact persistence",
            write_profiling_artifacts,
            report,
            run_id=active_run_id,
            file_manager=self.file_manager,
            **artifact_args,
            stage_callback=stage_callback,
        )
        return {
            "run_id": active_run_id,
            "status": artifact_result["status"],
            "run_directory": artifact_result["run_directory"],
            "report": report,
            "artifacts": artifact_result["artifacts"],
        }
