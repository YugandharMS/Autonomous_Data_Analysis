"""Prepared-data manifest schema validation tests."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from schemas.prepared_data_schema import PreparedDataManifest, PreparedTableManifest


SHA256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"


def table_payload(**overrides):
    payload = {
        "logical_table_name": "orders",
        "path": "prepared_data/table_0001.parquet",
        "format": "parquet",
        "row_count": 2,
        "column_count": 1,
        "file_size_bytes": 123,
        "sha256": SHA256,
        "schema": [
            {
                "position": 0,
                "name": "order_id",
                "original_name": "order_id",
                "pandas_dtype": "string",
                "arrow_type": "string",
                "null_count": 0,
                "has_nulls": False,
                "semantic_type": "identifier",
                "source_column_id": "orders::column::0",
                "conversion_applied": None,
                "transformation_event_ids": ["cleaning_0001"],
                "transformations_applied": [
                    {
                        "event_id": "cleaning_0001",
                        "operation": "trim_string_whitespace",
                        "status": "applied",
                    }
                ],
            }
        ],
    }
    payload.update(overrides)
    return payload


def manifest_payload():
    return {
        "manifest_version": "1.0",
        "run_id": "run_test",
        "status": "completed",
        "created_at": "2026-12-29T00:00:00Z",
        "storage_format": "parquet",
        "compression": "snappy",
        "source_profile_reference": "profiling_report.json",
        "preparation_rule_version": "prepared_data_rules_1.0",
        "preparation_config": {},
        "preparation_summary": {
            "table_count": 1,
            "cleaning_log": {"path": "cleaning_log.json", "format": "json"},
        },
        "tables": {"orders": table_payload()},
    }


def test_external_schema_alias_round_trip_without_shadowing_attribute():
    manifest = PreparedDataManifest.model_validate(manifest_payload())
    table = manifest.tables["orders"]

    assert table.column_schema[0].name == "order_id"
    serialized = manifest.model_dump(mode="json", by_alias=True)
    assert "schema" in serialized["tables"]["orders"]
    assert "column_schema" not in serialized["tables"]["orders"]


@pytest.mark.parametrize("sha256", [
    "z" * 64,
    "0" * 63,
    "0" * 64 + "0",
])
def test_sha256_must_be_exactly_hexadecimal(sha256):
    with pytest.raises(ValidationError):
        PreparedTableManifest.model_validate(table_payload(sha256=sha256))


@pytest.mark.parametrize("null_count,has_nulls", [
    (1, False),
    (0, True),
    (3, True),
])
def test_null_consistency_is_validated(null_count, has_nulls):
    payload = table_payload()
    payload["schema"][0]["null_count"] = null_count
    payload["schema"][0]["has_nulls"] = has_nulls
    with pytest.raises(ValidationError):
        PreparedTableManifest.model_validate(payload)


@pytest.mark.parametrize("path", [
    "../outside.parquet",
    "./outside.parquet",
    "folder//outside.parquet",
    r"folder\outside.parquet",
    "/absolute.parquet",
    r"C:\outside.parquet",
    r"\\server\share\outside.parquet",
    "folder/NUL.parquet",
    "folder/hidden.",
    "folder/hidden ",
])
def test_relative_artifact_paths_are_restricted(path):
    payload = table_payload(path=path)
    with pytest.raises(ValidationError):
        PreparedTableManifest.model_validate(payload)


def test_table_mapping_key_must_match_logical_name():
    payload = manifest_payload()
    payload["tables"] = {"customers": table_payload()}
    with pytest.raises(ValidationError):
        PreparedDataManifest.model_validate(payload)
