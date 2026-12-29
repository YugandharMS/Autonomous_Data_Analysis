"""Synthetic repeatability tests for the Analytics preflight writer."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from schemas.analytics_schema import (
    AnalyticsInputReferences,
    AnalyticsPreflightReport,
    AnalyticsTableReference,
)
from tools.analytics_artifact_writer import (
    AnalyticsArtifactWriterError,
    write_analytics_preflight,
)
from tools.file_manager import FileManager


def _report(run_id="run_synthetic", requested=None, loaded=None):
    available = [
        AnalyticsTableReference(
            logical_table_name="records",
            path="prepared_data/table_0001.parquet",
            storage_format="parquet",
            row_count=2,
            column_count=2,
            file_size_bytes=100,
            validation_status="validated",
            sha256_verified=False,
            checksum=None,
        )
    ]
    requested_tables = requested or []
    loaded_tables = loaded or []
    return AnalyticsPreflightReport(
        schema_version="1.0",
        run_id=run_id,
        agent_name="AnalyticsAgent",
        agent_version="1.0",
        status="ready",
        created_at=datetime.now(timezone.utc),
        input_artifacts=AnalyticsInputReferences(
            profiling_report="profiling_report.json",
            prepared_profile="prepared_profile.json",
            prepared_data_manifest="prepared_data_manifest.json",
            run_manifest="run_manifest.json",
        ),
        available_tables=available,
        requested_tables=requested_tables,
        loaded_tables=loaded_tables,
        total_available_tables=1,
        total_rows=2,
        total_columns=2,
        warnings=[],
        validation_summary={"manifest_status": "completed"},
    )


def _run(tmp_path):
    manager = FileManager(tmp_path / "output")
    run = manager.create_run_directory("run_synthetic")
    marker = run / "unrelated.txt"
    marker.write_text("keep", encoding="utf-8")
    run_manifest = {
        "manifest_version": "1.0",
        "run_id": "run_synthetic",
        "status": "completed",
        "artifacts": {
            "profiling_report": {"path": "profiling_report.json", "format": "json"},
            "profiling_metadata": {"path": "profiling_metadata.json", "format": "json"},
            "prepared_profile": {"path": "prepared_profile.json", "format": "json"},
            "prepared_data": {"path": "prepared_data_manifest.json", "format": "json"},
        },
    }
    manager.write_json(run, "run_manifest.json", run_manifest)
    return manager, run, marker


def test_first_and_second_preflight_are_repeatable_and_preserve_refs(tmp_path):
    manager, run, marker = _run(tmp_path)
    first = write_analytics_preflight(
        run_directory=run,
        file_manager=manager,
        preflight=_report(),
    )
    second = write_analytics_preflight(
        run_directory=run,
        file_manager=manager,
        preflight=_report(requested=["records"], loaded=["records"]),
    )

    preflight_path = run / "agent_2" / "analytics_preflight.json"
    assert Path(first["analytics_preflight"]) == preflight_path
    assert Path(second["analytics_preflight"]) == preflight_path
    assert marker.read_text(encoding="utf-8") == "keep"
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["artifacts"]["profiling_report"]["path"] == "profiling_report.json"
    assert manifest["artifacts"]["profiling_metadata"]["path"] == "profiling_metadata.json"
    assert manifest["artifacts"]["prepared_profile"]["path"] == "prepared_profile.json"
    assert manifest["artifacts"]["prepared_data"]["path"] == "prepared_data_manifest.json"
    assert manifest["artifacts"]["analytics_preflight"]["path"] == "agent_2/analytics_preflight.json"

    latest = json.loads(preflight_path.read_text(encoding="utf-8"))
    assert latest["requested_tables"] == ["records"]
    assert latest["loaded_tables"] == ["records"]


def test_run_id_mismatch_is_rejected(tmp_path):
    manager, run, _ = _run(tmp_path)
    with pytest.raises(AnalyticsArtifactWriterError, match="run ID"):
        write_analytics_preflight(
            run_directory=run,
            file_manager=manager,
            preflight=_report(run_id="different_run"),
        )


def test_retry_recovers_after_manifest_registration_failure(tmp_path, monkeypatch):
    manager, run, marker = _run(tmp_path)
    original_write_json = manager.write_json

    def fail_registration(run_dir, path, data, **kwargs):
        if path == "run_manifest.json":
            raise OSError("simulated registration failure")
        return original_write_json(run_dir, path, data, **kwargs)

    monkeypatch.setattr(manager, "write_json", fail_registration)
    with pytest.raises(AnalyticsArtifactWriterError, match="registration failed"):
        write_analytics_preflight(
            run_directory=run,
            file_manager=manager,
            preflight=_report(requested=["records"], loaded=["records"]),
        )

    monkeypatch.setattr(manager, "write_json", original_write_json)
    result = write_analytics_preflight(
        run_directory=run,
        file_manager=manager,
        preflight=_report(requested=["records"], loaded=["records"]),
    )
    assert Path(result["analytics_preflight"]).is_file()
    assert json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))["run_id"] == "run_synthetic"
    assert marker.read_text(encoding="utf-8") == "keep"
