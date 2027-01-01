"""Persist and register Agent 2 preflight and analytical planning artifacts."""

from __future__ import annotations

from pathlib import Path
import json

from pydantic import ValidationError

from schemas.analysis_plan_schema import AnalysisPlanReport
from schemas.analytics_schema import AnalyticsPreflightReport
from schemas.eda_schema import EDAExecutionSummary, EDAManifest, EDARecordsArtifact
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
) -> dict[str, str]:
    """Validate, atomically persist, and register Phase 3.1 EDA artifacts."""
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
    except ValidationError as exc:
        raise AnalyticsArtifactWriterError(
            f"EDA artifacts failed schema validation prior to persistence: {exc}"
        ) from exc

    if not (validated_manifest.run_id == validated_summary.run_id == validated_records.run_id):
        raise AnalyticsArtifactWriterError("EDA artifact run IDs must all match")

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

    return {
        "eda_manifest": str(manifest_path),
        "eda_execution_summary": str(summary_path),
        "analysis_execution_records": str(records_path),
        "run_manifest": str(registered_path),
    }
