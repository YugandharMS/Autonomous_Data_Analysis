"""Synthetic validation tests for the Phase 1 analytics schemas."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from schemas.analytics_schema import (
    AnalyticsInputReferences,
    AnalyticsPreflightReport,
    AnalyticsTableReference,
)


def test_analytics_preflight_round_trip():
    table = AnalyticsTableReference(
        logical_table_name="records",
        path="prepared_data/table_0001.parquet",
        storage_format="parquet",
        row_count=2,
        column_count=2,
        file_size_bytes=100,
        validation_status="validated",
    )
    report = AnalyticsPreflightReport(
        schema_version="1.0",
        run_id="run_synthetic",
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
        available_tables=[table],
        requested_tables=[],
        loaded_tables=[],
        total_available_tables=1,
        total_rows=2,
        total_columns=2,
        warnings=[],
        validation_summary={"manifest_status": "completed"},
    )
    payload = report.model_dump(mode="json")
    restored = AnalyticsPreflightReport.model_validate(payload)
    assert restored.run_id == "run_synthetic"
    assert restored.available_tables[0].logical_table_name == "records"


@pytest.mark.parametrize("path", ["../x", "/x", r"C:\x", r"folder\x"])
def test_analytics_table_paths_must_be_relative_posix(path):
    with pytest.raises(ValidationError):
        AnalyticsTableReference(
            logical_table_name="records",
            path=path,
            row_count=0,
            column_count=0,
            file_size_bytes=0,
        )


def test_verified_checksum_requires_checksum():
    with pytest.raises(ValidationError, match="requires a valid checksum"):
        AnalyticsTableReference(
            logical_table_name="records",
            path="prepared_data/table_0001.parquet",
            row_count=2,
            column_count=2,
            file_size_bytes=100,
            sha256_verified=True,
        )


def test_unverified_checksum_must_not_be_claimed():
    with pytest.raises(ValidationError, match="was not verified"):
        AnalyticsTableReference(
            logical_table_name="records",
            path="prepared_data/table_0001.parquet",
            row_count=2,
            column_count=2,
            file_size_bytes=100,
            sha256_verified=False,
            checksum="0" * 64,
        )


def _table(name, row_count=2, column_count=2, status="validated"):
    return AnalyticsTableReference(
        logical_table_name=name,
        path=f"prepared_data/table_{name}.parquet",
        row_count=row_count,
        column_count=column_count,
        file_size_bytes=100,
        validation_status=status,
    )


def _report(**overrides):
    payload = {
        "schema_version": "1.0",
        "run_id": "run_synthetic",
        "agent_name": "AnalyticsAgent",
        "agent_version": "1.0",
        "status": "ready",
        "created_at": datetime.now(timezone.utc),
        "input_artifacts": {
            "profiling_report": "profiling_report.json",
            "prepared_profile": "prepared_profile.json",
            "prepared_data_manifest": "prepared_data_manifest.json",
            "run_manifest": "run_manifest.json",
        },
        "available_tables": [_table("a"), _table("b", row_count=3, column_count=1)],
        "requested_tables": ["a", "b"],
        "loaded_tables": ["a", "b"],
        "total_available_tables": 2,
        "total_rows": 5,
        "total_columns": 3,
        "warnings": [],
        "validation_summary": {},
    }
    payload.update(overrides)
    return AnalyticsPreflightReport.model_validate(payload)


@pytest.mark.parametrize("overrides,match", [
    ({"requested_tables": ["missing"], "loaded_tables": []}, "unknown requested table"),
    ({"loaded_tables": ["b", "a"], "requested_tables": ["a", "b"]}, "same order"),
    ({"loaded_tables": ["a"]}, "same order"),
    (
        {
            "available_tables": [_table("a", status="failed"), _table("b", row_count=2, column_count=2)],
            "total_available_tables": 2,
            "total_rows": 4,
            "total_columns": 4,
        },
        "failed or unvalidated",
    ),
    ({"total_available_tables": 99}, "total_available_tables"),
    ({"total_rows": 99}, "total_rows"),
    ({"total_columns": 99}, "total_columns"),
    ({"requested_tables": ["a", "a"], "loaded_tables": ["a", "a"]}, "requested_tables"),
    ({"loaded_tables": ["a", "a"], "requested_tables": ["a", "a"]}, "requested_tables"),
    ({"available_tables": [_table("a"), _table("a")]}, "unique logical table"),
])
def test_ready_preflight_cross_field_validation(overrides, match):
    with pytest.raises(ValidationError, match=match):
        _report(**overrides)


def test_catalog_only_ready_preflight_is_valid():
    report = _report(
        requested_tables=[],
        loaded_tables=[],
        available_tables=[_table("a"), _table("b", row_count=3, column_count=1)],
        total_available_tables=2,
        total_rows=5,
        total_columns=3,
    )
    assert report.status == "ready"
