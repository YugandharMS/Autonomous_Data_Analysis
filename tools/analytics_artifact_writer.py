"""Persist and register Agent 2 preflight and analytical planning artifacts."""

from __future__ import annotations

from pathlib import Path
import json

from pydantic import ValidationError

from schemas.analysis_plan_schema import AnalysisPlanReport
from schemas.analytics_schema import AnalyticsPreflightReport
from schemas.eda_schema import (
    CategoricalResultsArtifact,
    DistributionResultsArtifact,
    EDAExecutionSummary,
    EDAManifest,
    EDARecordsArtifact,
    MissingnessResultsArtifact,
    NumericalResultsArtifact,
)
from tools.file_manager import FileManager


class AnalyticsArtifactWriterError(RuntimeError):
    """Raised when analytics artifact persistence or registration fails."""


def _load_registration_manifest(
    *,
    run_directory: str | Path,
    file_manager: FileManager,
    expected_run_id: str,
    artifact_label: str,
) -> tuple[Path, dict[str, object], dict[str, object]]:
    try:
        run_dir = file_manager._validated_run_directory(run_directory)
    except Exception as exc:
        raise AnalyticsArtifactWriterError(
            f"{artifact_label} run directory is invalid: {type(exc).__name__}"
        ) from exc

    try:
        run_manifest_path = file_manager.resolve_run_path(run_dir, "run_manifest.json")
        if not run_manifest_path.is_file():
            raise ValueError("run_manifest.json is missing")
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AnalyticsArtifactWriterError(
            f"{artifact_label} registration context could not be read: {type(exc).__name__}"
        ) from exc
    if not isinstance(run_manifest, dict):
        raise AnalyticsArtifactWriterError("run_manifest.json must contain a JSON object")
    if run_manifest.get("status") != "completed":
        raise AnalyticsArtifactWriterError("run_manifest.json status must be completed")
    if run_manifest.get("run_id") != expected_run_id:
        raise AnalyticsArtifactWriterError(f"{artifact_label} run ID does not match run_manifest.json")
    existing_artifacts = run_manifest.get("artifacts")
    if not isinstance(existing_artifacts, dict):
        raise AnalyticsArtifactWriterError("run_manifest.json artifacts must be a JSON object")
    return run_dir, run_manifest, existing_artifacts


def write_analytics_preflight(
    *,
    run_directory: str | Path,
    file_manager: FileManager,
    preflight: AnalyticsPreflightReport,
) -> dict[str, str]:
    if not isinstance(file_manager, FileManager):
        raise TypeError("file_manager must be a FileManager instance")
    if not isinstance(preflight, AnalyticsPreflightReport):
        raise TypeError("preflight must be an AnalyticsPreflightReport")

    run_dir, run_manifest, existing_artifacts = _load_registration_manifest(
        run_directory=run_directory,
        file_manager=file_manager,
        expected_run_id=preflight.run_id,
        artifact_label="Analytics preflight",
    )

    try:
        preflight_path = file_manager.write_json(
            run_dir,
            "agent_2/analytics_preflight.json",
            preflight.model_dump(mode="json", by_alias=True),
            overwrite=True,
        )
    except Exception as exc:
        raise AnalyticsArtifactWriterError(
            f"Analytics preflight artifact could not be persisted: {type(exc).__name__}"
        ) from exc

    updated = dict(run_manifest)
    updated_artifacts = dict(existing_artifacts)
    updated_artifacts["analytics_preflight"] = {
        "path": "agent_2/analytics_preflight.json",
        "format": "json",
    }
    updated["artifacts"] = updated_artifacts
    try:
        registered_path = file_manager.write_json(
            run_dir,
            "run_manifest.json",
            updated,
            overwrite=True,
        )
    except Exception as exc:
        raise AnalyticsArtifactWriterError(
            "Analytics preflight was written but run_manifest.json registration failed"
        ) from exc
    return {
        "analytics_preflight": str(preflight_path),
        "run_manifest": str(registered_path),
    }


def write_analysis_plan(
    *,
    run_directory: str | Path,
    file_manager: FileManager,
    analysis_plan: AnalysisPlanReport,
) -> dict[str, str]:
    """Validate, atomically persist, and register ``agent_2/analysis_plan.json``."""
    if not isinstance(file_manager, FileManager):
        raise TypeError("file_manager must be a FileManager instance")
    if not isinstance(analysis_plan, AnalysisPlanReport):
        raise TypeError("analysis_plan must be an AnalysisPlanReport")

    try:
        validated = AnalysisPlanReport.model_validate(analysis_plan.model_dump(mode="json"))
    except ValidationError as exc:
        raise AnalyticsArtifactWriterError(
            f"Analysis plan failed schema validation prior to persistence: {exc}"
        ) from exc

    run_dir, run_manifest, existing_artifacts = _load_registration_manifest(
        run_directory=run_directory,
        file_manager=file_manager,
        expected_run_id=validated.run_id,
        artifact_label="Analysis plan",
    )

    try:
        plan_path = file_manager.write_json(
            run_dir,
            "agent_2/analysis_plan.json",
            validated.model_dump(mode="json"),
            overwrite=True,
        )
    except Exception as exc:
        raise AnalyticsArtifactWriterError(
            f"Analysis plan artifact could not be persisted: {type(exc).__name__}"
        ) from exc

    updated = dict(run_manifest)
    updated_artifacts = dict(existing_artifacts)
    updated_artifacts["analysis_plan"] = {
        "path": "agent_2/analysis_plan.json",
        "format": "json",
    }
    updated["artifacts"] = updated_artifacts
    try:
        registered_path = file_manager.write_json(
            run_dir,
            "run_manifest.json",
            updated,
            overwrite=True,
        )
    except Exception as exc:
        raise AnalyticsArtifactWriterError(
            "Analysis plan was written but run_manifest.json registration failed"
        ) from exc
    return {
        "analysis_plan": str(plan_path),
        "run_manifest": str(registered_path),
    }


def write_eda_artifacts(
    *,
    run_directory: str | Path,
    file_manager: FileManager,
    eda_manifest: EDAManifest,
    execution_summary: EDAExecutionSummary,
    execution_records: EDARecordsArtifact,
    family_results: dict[str, list[dict[str, object]]] | None = None,
) -> dict[str, str]:
    """Validate, atomically persist, and register Phase 3 EDA artifacts."""
    if not isinstance(file_manager, FileManager):
        raise TypeError("file_manager must be a FileManager instance")
    if not isinstance(eda_manifest, EDAManifest):
        raise TypeError("eda_manifest must be an EDAManifest")
    if not isinstance(execution_summary, EDAExecutionSummary):
        raise TypeError("execution_summary must be an EDAExecutionSummary")
    if not isinstance(execution_records, EDARecordsArtifact):
        raise TypeError("execution_records must be an EDARecordsArtifact")

    try:
        validated_manifest = EDAManifest.model_validate(eda_manifest.model_dump(mode="json"))
        validated_summary = EDAExecutionSummary.model_validate(execution_summary.model_dump(mode="json"))
        validated_records = EDARecordsArtifact.model_validate(execution_records.model_dump(mode="json"))
        raw_results = family_results or {}
        supported_families = {
            "numerical_descriptive",
            "categorical_descriptive",
            "missingness",
            "distribution",
        }
        unknown_families = set(raw_results) - supported_families
        if unknown_families:
            raise ValueError(f"Unknown EDA result family '{sorted(unknown_families)[0]}'")
        validated_results = {
            "numerical_results": NumericalResultsArtifact(
                run_id=validated_manifest.run_id,
                results=raw_results.get("numerical_descriptive", []),
            ),
            "categorical_results": CategoricalResultsArtifact(
                run_id=validated_manifest.run_id,
                results=raw_results.get("categorical_descriptive", []),
            ),
            "missingness_results": MissingnessResultsArtifact(
                run_id=validated_manifest.run_id,
                results=raw_results.get("missingness", []),
            ),
            "distribution_results": DistributionResultsArtifact(
                run_id=validated_manifest.run_id,
                results=raw_results.get("distribution", []),
            ),
        }
    except (ValidationError, TypeError, ValueError) as exc:
        raise AnalyticsArtifactWriterError(
            f"EDA artifacts failed schema validation prior to persistence: {exc}"
        ) from exc

    if not (validated_manifest.run_id == validated_summary.run_id == validated_records.run_id):
        raise AnalyticsArtifactWriterError("EDA artifact run IDs must all match")
    records_by_id = {record.task_id: record for record in validated_records.records}
    seen_result_ids: set[str] = set()
    for family, artifact in (
        ("numerical_descriptive", validated_results["numerical_results"]),
        ("categorical_descriptive", validated_results["categorical_results"]),
        ("missingness", validated_results["missingness_results"]),
        ("distribution", validated_results["distribution_results"]),
    ):
        for result_record in artifact.results:
            execution_record = records_by_id.get(result_record.task_id)
            if result_record.run_id != validated_manifest.run_id:
                raise AnalyticsArtifactWriterError("EDA result run IDs must match the manifest")
            if result_record.result_id in seen_result_ids:
                raise AnalyticsArtifactWriterError("EDA result IDs must be unique")
            seen_result_ids.add(result_record.result_id)
            if (
                execution_record is None
                or execution_record.status != "success"
                or execution_record.analysis_family != family
                or result_record.table not in execution_record.target_tables
            ):
                raise AnalyticsArtifactWriterError(
                    f"EDA result '{result_record.result_id}' does not reference a successful matching task and table"
                )
            artifact_key = {
                "numerical_descriptive": "numerical_results",
                "categorical_descriptive": "categorical_results",
                "missingness": "missingness_results",
                "distribution": "distribution_results",
            }[family]
            expected_artifact = getattr(validated_manifest.output_artifacts, artifact_key)
            if (
                execution_record.result_payload is None
                or execution_record.result_payload.get("result_id") != result_record.result_id
                or execution_record.result_payload.get("artifact") != expected_artifact
            ):
                raise AnalyticsArtifactWriterError(
                    f"EDA result '{result_record.result_id}' does not match its execution-record reference"
                )
            if result_record.column is not None and result_record.column not in execution_record.target_columns.get(
                result_record.table, []
            ):
                raise AnalyticsArtifactWriterError(
                    f"EDA result '{result_record.result_id}' references a column outside its execution task"
                )
    results_by_task = {
        result_record.task_id: result_record
        for artifact in validated_results.values()
        for result_record in artifact.results
    }
    for record in validated_records.records:
        if record.status == "success" and record.analysis_family in supported_families:
            result_record = results_by_task.get(record.task_id)
            if (
                result_record is None
                or record.result_payload is None
                or record.result_payload.get("result_id") != result_record.result_id
            ):
                raise AnalyticsArtifactWriterError(
                    f"Successful descriptive task '{record.task_id}' has no matching family result"
                )

    run_dir, run_manifest, existing_artifacts = _load_registration_manifest(
        run_directory=run_directory,
        file_manager=file_manager,
        expected_run_id=validated_manifest.run_id,
        artifact_label="EDA execution",
    )

    outputs = validated_manifest.output_artifacts
    try:
        summary_path = file_manager.write_json(
            run_dir,
            outputs.eda_execution_summary,
            validated_summary.model_dump(mode="json"),
            overwrite=True,
        )
        records_path = file_manager.write_json(
            run_dir,
            outputs.analysis_execution_records,
            validated_records.model_dump(mode="json"),
            overwrite=True,
        )
        result_paths: dict[str, Path] = {}
        for result_name, artifact in validated_results.items():
            relative_path = getattr(outputs, result_name)
            result_paths[result_name] = file_manager.write_json(
                run_dir,
                relative_path,
                artifact.model_dump(mode="json"),
                overwrite=True,
            )
        manifest_path = file_manager.write_json(
            run_dir,
            outputs.eda_manifest,
            validated_manifest.model_dump(mode="json"),
            overwrite=True,
        )
    except Exception as exc:
        raise AnalyticsArtifactWriterError(
            f"EDA artifacts could not be persisted: {type(exc).__name__}"
        ) from exc

    updated = dict(run_manifest)
    updated_artifacts = dict(existing_artifacts)
    updated_artifacts["eda_manifest"] = {
        "path": outputs.eda_manifest,
        "format": "json",
    }
    updated_artifacts["eda_execution_summary"] = {
        "path": outputs.eda_execution_summary,
        "format": "json",
    }
    updated_artifacts["analysis_execution_records"] = {
        "path": outputs.analysis_execution_records,
        "format": "json",
    }
    for result_name in validated_results:
        updated_artifacts[result_name] = {
            "path": getattr(outputs, result_name),
            "format": "json",
        }
    updated["artifacts"] = updated_artifacts
    try:
        registered_path = file_manager.write_json(
            run_dir,
            "run_manifest.json",
            updated,
            overwrite=True,
        )
    except Exception as exc:
        raise AnalyticsArtifactWriterError(
            "EDA artifacts were written but run_manifest.json registration failed"
        ) from exc

    result = {
        "eda_manifest": str(manifest_path),
        "eda_execution_summary": str(summary_path),
        "analysis_execution_records": str(records_path),
        "run_manifest": str(registered_path),
    }
    result.update({name: str(path) for name, path in result_paths.items()})
    return result
