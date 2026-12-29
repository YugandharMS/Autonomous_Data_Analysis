"""Focused synthetic tests for the Phase 1 prepared-data reader."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from schemas.profiling_schema import (
    AgentMetadata,
    CategoricalStatistics,
    ColumnProfile,
    DatasetSummary,
    InputManifest,
    InputSourceMetadata,
    NullStatistics,
    NumericStatistics,
    ProfilingReport,
    Provenance,
    SCHEMA_VERSION,
    TableProfile,
    UniquenessStatistics,
)
from tools.file_manager import FileManager
from tools.prepared_data_reader import PreparedDataReader, PreparedDataReaderError


def _write_valid_run(tmp_path: Path) -> tuple[FileManager, Path, dict]:
    output_root = tmp_path / "output"
    manager = FileManager(output_root)
    run_id = "run_synthetic"
    run = manager.create_run_directory(run_id)
    frame = pd.DataFrame({
        "record_id": ["001", "002"],
        "value": pd.Series([10, 20], dtype="Int64"),
    })
    frame_path = manager.write_dataframe_parquet(
        run,
        "prepared_data/table_0001.parquet",
        frame,
        compression="snappy",
    )
    payload = frame_path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()

    manifest = {
        "manifest_version": "1.0",
        "run_id": run_id,
        "status": "completed",
        "created_at": "2026-12-29T00:00:00Z",
        "storage_format": "parquet",
        "compression": "snappy",
        "source_profile_reference": "profiling_report.json",
        "preparation_rule_version": "prepared_data_rules_1.0",
        "preparation_config": {},
        "preparation_summary": {"table_count": 1},
        "tables": {
            "records": {
                "logical_table_name": "records",
                "path": "prepared_data/table_0001.parquet",
                "format": "parquet",
                "row_count": 2,
                "column_count": 2,
                "file_size_bytes": len(payload),
                "sha256": digest,
                "source_reference": "records.csv",
                "csv_path": None,
                "schema": [
                    {
                        "position": 0,
                        "name": "record_id",
                        "original_name": "record_id",
                        "pandas_dtype": "str",
                        "arrow_type": "large_string",
                        "null_count": 0,
                        "has_nulls": False,
                        "semantic_type": "identifier",
                        "source_column_id": "records::column::0",
                        "conversion_applied": None,
                        "transformation_event_ids": [],
                        "transformations_applied": [],
                    },
                    {
                        "position": 1,
                        "name": "value",
                        "original_name": "value",
                        "pandas_dtype": "Int64",
                        "arrow_type": "int64",
                        "null_count": 0,
                        "has_nulls": False,
                        "semantic_type": "numerical_measure",
                        "source_column_id": "records::column::1",
                        "conversion_applied": None,
                        "transformation_event_ids": [],
                        "transformations_applied": [],
                    },
                ],
            }
        },
    }
    manager.write_json(run, "prepared_data_manifest.json", manifest)

    record_id_profile = ColumnProfile(
        column_id="records::column::0",
        source_name="record_id",
        position=0,
        physical_type="str",
        semantic_type="identifier",
        semantic_confidence=1.0,
        nulls=NullStatistics(missing_count=0, missing_percentage=0.0),
        uniqueness=UniquenessStatistics(
            unique_count=2,
            uniqueness_ratio=1.0,
            duplicated_non_null_count=0,
        ),
        categorical=CategoricalStatistics(
            count=2,
            missing_count=0,
            unique_count=2,
            distinct_non_null_count=2,
            cardinality=2,
            top_values=[],
        ),
    )
    value_profile = ColumnProfile(
        column_id="records::column::1",
        source_name="value",
        position=1,
        physical_type="Int64",
        semantic_type="numerical_measure",
        semantic_confidence=1.0,
        nulls=NullStatistics(missing_count=0, missing_percentage=0.0),
        uniqueness=UniquenessStatistics(
            unique_count=2,
            uniqueness_ratio=1.0,
            duplicated_non_null_count=0,
        ),
        numeric=NumericStatistics(
            count=2,
            missing_count=0,
            finite_count=2,
            infinite_count=0,
            minimum=10.0,
            maximum=20.0,
            mean=15.0,
            median=15.0,
        ),
    )
    profiling_report = ProfilingReport(
        schema_version=SCHEMA_VERSION,
        run_id=run_id,
        agent=AgentMetadata(agent_name="Agent 1", agent_version="0.1.0"),
        input=InputManifest(
            source_count=1,
            sources=[
                InputSourceMetadata(
                    filename="records.csv",
                    extension=".csv",
                    source_format="csv",
                    file_size_bytes=len(b"record_id,value\n001,10\n002,20\n"),
                )
            ],
            failed_sources=[],
        ),
        dataset=DatasetSummary(
            table_count=1,
            total_rows=2,
            total_columns=2,
            relationship_count=0,
        ),
        tables=[
            TableProfile(
                table_id="records",
                source_name="records",
                row_count=2,
                column_count=2,
                columns=[record_id_profile, value_profile],
            )
        ],
        relationships=[],
        cross_table_findings=[],
        preprocessing=None,
        provenance=Provenance(
            created_at="2026-12-29T00:00:00Z",
            tool_versions={"report_builder": "0.1.0"},
        ),
    )
    manager.write_json(
        run,
        "profiling_report.json",
        profiling_report.model_dump(mode="json"),
    )
    prepared_profile = {
        "profile_version": "1.0",
        "run_id": run_id,
        "source_profile_reference": "profiling_report.json",
        "prepared_relationship_refresh": True,
        "table_count": 1,
        "tables": [
            {
                "table_name": "records",
                "row_count": 2,
                "column_count": 2,
                "columns": [
                    {"name": "record_id", "position": 0},
                    {"name": "value", "position": 1},
                ],
            }
        ],
        "relationships": [],
        "relationship_summary": {},
    }
    manager.write_json(run, "prepared_profile.json", prepared_profile)
    run_manifest = {
        "manifest_version": "1.0",
        "run_id": run_id,
        "status": "completed",
        "artifacts": {
            "profiling_report": {"path": "profiling_report.json", "format": "json"},
            "prepared_profile": {"path": "prepared_profile.json", "format": "json"},
            "prepared_data": {"path": "prepared_data_manifest.json", "format": "json"},
        },
    }
    manager.write_json(run, "run_manifest.json", run_manifest)
    return manager, run, manifest


def test_reader_lists_exact_table_and_loads_selected_data(tmp_path):
    manager, run, _ = _write_valid_run(tmp_path)
    reader = PreparedDataReader(run, output_root=manager.output_root)

    assert reader.list_tables() == ["records"]
    assert reader.get_table_metadata("records").path == "prepared_data/table_0001.parquet"
    loaded = reader.load_table("records")

    assert isinstance(loaded, pd.DataFrame)
    assert loaded.columns.tolist() == ["record_id", "value"]
    assert loaded["record_id"].tolist() == ["001", "002"]
    assert loaded["value"].dropna().tolist() == [10, 20]


def test_reader_rejects_unknown_duplicate_and_checksum_mismatch(tmp_path):
    manager, run, manifest = _write_valid_run(tmp_path)
    reader = PreparedDataReader(run, output_root=manager.output_root)

    with pytest.raises(PreparedDataReaderError, match="unknown"):
        reader.load_table("missing")
    with pytest.raises(PreparedDataReaderError, match="duplicate"):
        reader.load_tables(["records", "records"])

    manifest["tables"]["records"]["sha256"] = "0" * 64
    manager.write_json(run, "prepared_data_manifest.json", manifest, overwrite=True)
    mismatched = PreparedDataReader(run, output_root=manager.output_root)
    with pytest.raises(PreparedDataReaderError, match="SHA-256"):
        mismatched.load_table("records")


@pytest.mark.parametrize("mutation,match", [
    ("missing", "column count"),
    ("extra", "column count"),
    ("position", "position mismatch"),
    ("name", "name mismatch"),
])
def test_prepared_profile_column_validation(tmp_path, mutation, match):
    manager, run, _ = _write_valid_run(tmp_path)
    profile_path = run / "prepared_profile.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    table = profile["tables"][0]
    if mutation == "missing":
        table["columns"] = table["columns"][:1]
    elif mutation == "extra":
        table["columns"].append({"name": "extra", "position": 2})
    elif mutation == "position":
        table["columns"][1]["position"] = 99
    elif mutation == "name":
        table["columns"][1]["name"] = "different"
    manager.write_json(run, "prepared_profile.json", profile, overwrite=True)

    with pytest.raises(PreparedDataReaderError, match=match):
        PreparedDataReader(run, output_root=manager.output_root)


def test_correct_profile_and_metadata_accessors_are_independent(tmp_path):
    manager, run, _ = _write_valid_run(tmp_path)
    reader = PreparedDataReader(run, output_root=manager.output_root)

    report_copy = reader.get_profiling_report()
    report_copy.run_id = "changed"
    prepared_copy = reader.get_prepared_profile()
    prepared_copy["tables"][0]["table_name"] = "changed"

    assert reader.get_profiling_report().run_id == "run_synthetic"
    assert reader.get_prepared_profile()["tables"][0]["table_name"] == "records"
    assert reader.get_source_profile_reference() == "profiling_report.json"


@pytest.mark.parametrize("mutation,match", [
    ("status", "status is not completed"),
    ("missing_artifact", "missing required artifact"),
    ("prepared_data", "prepared-data artifact"),
    ("prepared_profile", "prepared-profile artifact"),
    ("profiling_report", "source_profile_reference"),
])
def test_run_manifest_validation(tmp_path, mutation, match):
    manager, run, manifest = _write_valid_run(tmp_path)
    run_manifest_path = run / "run_manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if mutation == "status":
        run_manifest["status"] = "failed"
    elif mutation == "missing_artifact":
        run_manifest["artifacts"].pop("prepared_profile")
    elif mutation == "prepared_data":
        run_manifest["artifacts"]["prepared_data"]["path"] = "other_manifest.json"
    elif mutation == "prepared_profile":
        run_manifest["artifacts"]["prepared_profile"]["path"] = "other_profile.json"
    elif mutation == "profiling_report":
        run_manifest["artifacts"]["profiling_report"]["path"] = "other_report.json"
    manager.write_json(run, "run_manifest.json", run_manifest, overwrite=True)

    with pytest.raises(PreparedDataReaderError, match=match):
        PreparedDataReader(run, output_root=manager.output_root)
