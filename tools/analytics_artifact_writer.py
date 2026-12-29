"""Persist and register the Phase 1 AnalyticsAgent preflight artifact."""

from __future__ import annotations

from pathlib import Path
import json

from schemas.analytics_schema import AnalyticsPreflightReport
from tools.file_manager import FileManager


class AnalyticsArtifactWriterError(RuntimeError):
    """Raised when analytics preflight persistence or registration fails."""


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

    try:
        run_dir = file_manager._validated_run_directory(run_directory)
    except Exception as exc:
        raise AnalyticsArtifactWriterError(
            f"Analytics preflight run directory is invalid: {type(exc).__name__}"
        ) from exc

    try:
        run_manifest_path = file_manager.resolve_run_path(run_dir, "run_manifest.json")
        if not run_manifest_path.is_file():
            raise ValueError("run_manifest.json is missing")
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AnalyticsArtifactWriterError(
            f"Analytics preflight registration context could not be read: {type(exc).__name__}"
        ) from exc
    if not isinstance(run_manifest, dict):
        raise AnalyticsArtifactWriterError("run_manifest.json must contain a JSON object")
    if run_manifest.get("status") != "completed":
        raise AnalyticsArtifactWriterError("run_manifest.json status must be completed")
    if run_manifest.get("run_id") != preflight.run_id:
        raise AnalyticsArtifactWriterError("Analytics preflight run ID does not match run_manifest.json")
    existing_artifacts = run_manifest.get("artifacts")
    if not isinstance(existing_artifacts, dict):
        raise AnalyticsArtifactWriterError("run_manifest.json artifacts must be a JSON object")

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
