"""Persistence coordination for Agent 1 profiling artifacts."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from schemas.profiling_schema import CleaningResult, ProfilingReport
from tools.file_manager import FileManager


ARTIFACT_WRITER_VERSION = "0.1.0"
MANIFEST_VERSION = "1.0"


class ArtifactWriterError(RuntimeError):
    """Raised when an Agent 1 artifact run cannot be completed."""


def serialize_profiling_report(report: ProfilingReport) -> dict[str, Any]:
    """Return the full report as JSON-compatible data without writing files."""
    if not isinstance(report, ProfilingReport):
        raise TypeError("report must be a validated ProfilingReport instance")
    try:
        return report.model_dump(mode="json")
    except Exception as exc:
        raise ValueError("Unable to serialize ProfilingReport in JSON mode") from exc


def _validate_cleaned_tables(value: Any, label: str) -> dict[str, pd.DataFrame] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping of table names to DataFrames")
    normalized: dict[str, pd.DataFrame] = {}
    for name, frame in value.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{label} table names must be non-empty strings")
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{label}['{name}'] must be a pandas DataFrame")
        normalized[name] = frame
    return normalized


def _cleaning_payload(value: Mapping[str, Any]) -> tuple[CleaningResult, dict[str, Any]]:
    fields = ("transformation_log", "summary", "config", "cleaning_rule_version")
    allowed = {*fields, "cleaned_tables"}
    unexpected = sorted((key for key in value if key not in allowed), key=repr)
    if unexpected:
        raise ValueError(f"cleaning_result contains unexpected top-level keys: {unexpected}")
    payload = {key: value[key] for key in fields if key in value}
    model = CleaningResult.model_validate(payload)
    missing = [key for key in fields if key not in value]
    if missing:
        raise ValueError(f"cleaning_result is missing required metadata fields: {missing}")
    return model, model.model_dump(mode="json")


def _embedded_cleaning(report: ProfilingReport) -> CleaningResult | None:
    if report.preprocessing is None or report.preprocessing.applied_cleaning is None:
        return None
    return report.preprocessing.applied_cleaning


def _same_tables(left: Mapping[str, pd.DataFrame], right: Mapping[str, pd.DataFrame]) -> bool:
    return left.keys() == right.keys() and all(left[name] is right[name] for name in left)


def _write_failure(
    operation: str,
    run_id: str,
    run_directory: Path | None,
    written: list[str],
    exc: Exception,
) -> ArtifactWriterError:
    location = f" in run directory '{run_directory}'" if run_directory is not None else " before a run directory was created"
    completed = "; successfully written artifacts: " + ", ".join(written) if written else "; no artifacts were written"
    return ArtifactWriterError(f"Failed to {operation} for run_id '{run_id}'{location}{completed}: {exc}")


def write_profiling_artifacts(
    report: ProfilingReport,
    *,
    run_id: str,
    file_manager: Any,
    cleaned_tables: Mapping[str, Any] | None = None,
    cleaning_result: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a report run, optional cleaning outputs, then its completion manifest."""
    if not isinstance(report, ProfilingReport):
        raise TypeError("report must be a validated ProfilingReport instance")
    if not isinstance(run_id, str):
        raise TypeError("run_id must be a string")
    if not run_id.strip():
        raise ValueError("run_id must not be empty or whitespace")
    if run_id != report.run_id:
        raise ValueError(f"run_id '{run_id}' does not match report.run_id '{report.run_id}'")
    if not isinstance(file_manager, FileManager):
        raise TypeError("file_manager must be a FileManager instance")
    for method in ("create_run_directory", "write_json", "write_dataframe_csv"):
        if not callable(getattr(file_manager, method, None)):
            raise TypeError(f"file_manager must provide callable '{method}'")

    # Prepare and validate every caller-controlled payload before filesystem writes.
    report_payload = serialize_profiling_report(report)
    if cleaning_result is not None and not isinstance(cleaning_result, Mapping):
        raise TypeError("cleaning_result must be a mapping or None")

    nested_tables: dict[str, pd.DataFrame] | None = None
    separate_cleaning: CleaningResult | None = None
    separate_cleaning_payload: dict[str, Any] | None = None
    if cleaning_result is not None:
        separate_cleaning, separate_cleaning_payload = _cleaning_payload(cleaning_result)
        if "cleaned_tables" in cleaning_result:
            nested_tables = _validate_cleaned_tables(cleaning_result["cleaned_tables"], "cleaning_result.cleaned_tables")

    explicit_tables = _validate_cleaned_tables(cleaned_tables, "cleaned_tables")
    if explicit_tables is not None and nested_tables is not None:
        if not _same_tables(explicit_tables, nested_tables):
            raise ValueError("cleaned_tables conflicts with cleaning_result.cleaned_tables; supply the same DataFrame objects only once")
        selected_tables = explicit_tables
    elif explicit_tables is not None:
        selected_tables = explicit_tables
    else:
        selected_tables = nested_tables or {}

    embedded_model = _embedded_cleaning(report)
    embedded_payload = embedded_model.model_dump(mode="json") if embedded_model is not None else None
    if separate_cleaning is not None and embedded_model is not None:
        if separate_cleaning.model_dump(mode="json") != embedded_payload:
            raise ValueError("cleaning_result conflicts with report.preprocessing.applied_cleaning")
    final_cleaning_payload = separate_cleaning_payload if separate_cleaning is not None else embedded_payload

    sorted_names = sorted(selected_tables, key=lambda name: (name.casefold(), name))
    table_paths = {
        name: f"cleaned_data/table_{index:04d}.csv"
        for index, name in enumerate(sorted_names, start=1)
    }
    # The persisted artifact names are fixed and disjoint; validate relative
    # layouts before creating the run directory using the collaborator contract.
    intended_paths = [
        "profiling_report.json",
        "profiling_metadata.json",
        "run_manifest.json",
    ]
    if final_cleaning_payload is not None:
        intended_paths.append("cleaning_log.json")
    intended_paths.extend(table_paths.values())
    if len(intended_paths) != len(set(intended_paths)):
        raise ValueError("planned artifact paths contain a collision")

    try:
        run_directory = file_manager.create_run_directory(run_id)
    except ValueError:
        # Unsafe run IDs are caller validation errors owned by FileManager.
        raise
    except Exception as exc:
        raise _write_failure("create run directory", run_id, None, [], exc) from exc

    written: list[str] = []
    returned_paths: dict[str, Any] = {"cleaned_tables": {}}
    operation = "write profiling report"
    try:
        report_path = file_manager.write_json(
            run_directory,
            "profiling_report.json",
            report_payload,
            overwrite=False,
        )
        returned_paths["profiling_report"] = str(report_path)
        written.append(str(report_path))

        operation = "write profiling metadata"
        report_path = file_manager.write_json(run_directory, "profiling_metadata.json", report_payload, overwrite=False)
        returned_paths["profiling_metadata"] = str(report_path)
        written.append(str(report_path))

        cleaning_path: Path | None = None
        if final_cleaning_payload is not None:
            operation = "write cleaning log"
            cleaning_path = file_manager.write_json(run_directory, "cleaning_log.json", final_cleaning_payload, overwrite=False)
            returned_paths["cleaning_log"] = str(cleaning_path)
            written.append(str(cleaning_path))

        manifest_artifacts: dict[str, Any] = {
            "profiling_report": {"path": "profiling_report.json", "format": "json"},
            "profiling_metadata": {"path": "profiling_metadata.json", "format": "json"},
        }
        if cleaning_path is not None:
            manifest_artifacts["cleaning_log"] = {"path": "cleaning_log.json", "format": "json"}

        cleaned_manifest: dict[str, Any] = {}
        for name in sorted_names:
            relative_path = table_paths[name]
            operation = f"write cleaned table '{name}'"
            csv_path = file_manager.write_dataframe_csv(
                run_directory, relative_path, selected_tables[name], overwrite=False,
            )
            returned_paths["cleaned_tables"][name] = str(csv_path)
            written.append(str(csv_path))
            cleaned_manifest[name] = {"path": relative_path, "format": "csv"}
        if cleaned_manifest:
            manifest_artifacts["cleaned_tables"] = cleaned_manifest

        manifest = {
            "manifest_version": MANIFEST_VERSION,
            "run_id": report.run_id,
            "status": "completed",
            "artifact_writer_version": ARTIFACT_WRITER_VERSION,
            "profiling_schema_version": report.schema_version,
            "created_at": report.provenance.created_at,
            "artifacts": manifest_artifacts,
        }
        operation = "write run manifest"
        manifest_path = file_manager.write_json(run_directory, "run_manifest.json", manifest, overwrite=False)
        returned_paths["run_manifest"] = str(manifest_path)
        written.append(str(manifest_path))
    except Exception as exc:
        raise _write_failure(operation, run_id, Path(run_directory), written, exc) from exc

    return {
        "run_id": run_id,
        "status": "completed",
        "run_directory": str(run_directory),
        "artifacts": returned_paths,
    }


def write_llm_interpretation_artifacts(
    *,
    run_directory: str | Path,
    file_manager: Any,
    interpretation_context: Mapping[str, Any],
    interpretation: Mapping[str, Any] | None,
    workflow_metadata: Mapping[str, Any],
    overwrite_existing: bool = False,
) -> dict[str, Any]:
    """Persist interpretation transparency and status artifacts for a run."""
    if not isinstance(file_manager, FileManager):
        raise TypeError("file_manager must be a FileManager instance")
    if not isinstance(interpretation_context, Mapping):
        raise TypeError("interpretation_context must be a mapping")
    if interpretation is not None and not isinstance(interpretation, Mapping):
        raise TypeError("interpretation must be a mapping or None")
    if not isinstance(workflow_metadata, Mapping):
        raise TypeError("workflow_metadata must be a mapping")

    context_payload = dict(interpretation_context)
    metadata_payload = dict(workflow_metadata)
    try:
        json_context = json.dumps(context_payload, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ArtifactWriterError(
            "Interpretation context cannot be serialized as JSON."
        ) from exc
    try:
        json_metadata = json.dumps(metadata_payload, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ArtifactWriterError(
            "Workflow metadata cannot be serialized as JSON."
        ) from exc

    artifacts: dict[str, Any] = {}
    try:
        context_path = file_manager.write_json(
            run_directory,
            "interpretation_context.json",
            json.loads(json_context),
            overwrite=overwrite_existing,
        )
        artifacts["interpretation_context"] = str(context_path)
        if interpretation is not None:
            interpretation_path = file_manager.write_json(
                run_directory,
                "interpretation.json",
                dict(interpretation),
                overwrite=overwrite_existing,
            )
            artifacts["interpretation"] = str(interpretation_path)
        metadata_path = file_manager.write_json(
            run_directory,
            "workflow_metadata.json",
            json.loads(json_metadata),
            overwrite=overwrite_existing,
        )
        artifacts["workflow_metadata"] = str(metadata_path)
    except Exception as exc:
        raise ArtifactWriterError(
            f"Failed to persist LLM interpretation artifacts: {type(exc).__name__}"
        ) from exc
    return artifacts
