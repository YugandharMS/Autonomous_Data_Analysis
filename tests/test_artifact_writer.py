"""Focused Artifact Writer contract tests. These tests are not run by the authoring task."""

import json
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from schemas.profiling_schema import ProfilingReport, SCHEMA_VERSION
from tools.artifact_writer import (
    ARTIFACT_WRITER_VERSION,
    MANIFEST_VERSION,
    ArtifactWriterError,
    serialize_profiling_report,
    write_profiling_artifacts,
)
from tools.file_manager import FileManager, FileManagerError


def cleaning_payload(table_count=0):
    return {
        "transformation_log": [],
        "summary": {
            "table_count": table_count,
            "transformations_applied": 0,
            "transformations_skipped": 0,
            "values_changed": 0,
            "rows_removed": 0,
            "columns_renamed": 0,
        },
        "config": {"trim_string_whitespace": False},
        "cleaning_rule_version": "cleaning_rules_1.0",
    }


def report(run_id="run_writer_001", *, applied_cleaning=None):
    preprocessing = None
    if applied_cleaning is not None:
        preprocessing = {"recommendations": [], "applied_cleaning": applied_cleaning}
    return ProfilingReport.model_validate({
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "agent": {"agent_name": "Agent 1", "agent_version": "0.1.0"},
        "input": {"source_count": 0, "sources": [], "failed_sources": []},
        "dataset": {"table_count": 0, "total_rows": 0, "total_columns": 0, "relationship_count": 0},
        "tables": [], "relationships": [], "cross_table_findings": [],
        "preprocessing": preprocessing,
        "provenance": {"created_at": "2026-10-21T00:00:00Z", "tool_versions": {"report_builder": "0.1.0"}},
    })


@pytest.fixture
def file_manager(tmp_path):
    return FileManager(tmp_path / "isolated-output")


def test_report_serialization_preserves_json_mode_payload_without_mutation(tmp_path):
    item = report()
    before = item.model_dump(mode="python")
    payload = serialize_profiling_report(item)
    assert payload == item.model_dump(mode="json")
    assert json.loads(json.dumps(payload, ensure_ascii=False)) == payload
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["run_id"] == item.run_id
    assert "dataset" in payload and "tables" in payload and "relationships" in payload
    assert payload["provenance"]["created_at"] == item.provenance.created_at
    assert not list(tmp_path.iterdir())
    assert item.model_dump(mode="python") == before


def test_report_serialization_rejects_wrong_type():
    with pytest.raises(TypeError, match="ProfilingReport"):
        serialize_profiling_report({})


def test_basic_artifact_run_and_manifest(file_manager, tmp_path):
    item = report()
    result = write_profiling_artifacts(item, run_id=item.run_id, file_manager=file_manager)
    run = file_manager.output_root / item.run_id
    saved_report = json.loads((run / "profiling_report.json").read_text(encoding="utf-8"))
    saved = json.loads((run / "profiling_metadata.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    assert saved_report == item.model_dump(mode="json")
    assert saved == item.model_dump(mode="json")
    assert manifest == {
        "manifest_version": MANIFEST_VERSION,
        "run_id": item.run_id,
        "status": "completed",
        "artifact_writer_version": ARTIFACT_WRITER_VERSION,
        "profiling_schema_version": SCHEMA_VERSION,
        "created_at": item.provenance.created_at,
        "artifacts": {
            "profiling_report": {"path": "profiling_report.json", "format": "json"},
            "profiling_metadata": {"path": "profiling_metadata.json", "format": "json"},
        },
    }
    assert result["status"] == "completed"
    assert Path(result["run_directory"]) == run
    assert Path(result["artifacts"]["profiling_report"]).is_file()
    assert Path(result["artifacts"]["profiling_metadata"]).is_file()
    assert Path(result["artifacts"]["run_manifest"]).is_file()
    assert result["artifacts"]["cleaned_tables"] == {}
    assert manifest["artifacts"]["profiling_metadata"]["path"] == "profiling_metadata.json"
    assert all(tmp_path in path.parents or path == tmp_path for path in run.rglob("*"))


@pytest.mark.parametrize("bad_run_id", ["", "  ", None, 1])
def test_invalid_run_id_rejected_before_directory_creation(file_manager, bad_run_id):
    with pytest.raises((TypeError, ValueError)):
        write_profiling_artifacts(report(), run_id=bad_run_id, file_manager=file_manager)
    assert not file_manager.output_root.exists()


def test_report_run_id_mismatch_rejected_before_directory_creation(file_manager):
    with pytest.raises(ValueError, match="does not match"):
        write_profiling_artifacts(report("correct"), run_id="other", file_manager=file_manager)
    assert not file_manager.output_root.exists()


def test_wrong_report_and_file_manager_rejected_before_writes(file_manager):
    with pytest.raises(TypeError, match="ProfilingReport"):
        write_profiling_artifacts({}, run_id="x", file_manager=file_manager)
    with pytest.raises(TypeError, match="FileManager"):
        write_profiling_artifacts(report(), run_id=report().run_id, file_manager=object())
    assert not file_manager.output_root.exists()


@pytest.mark.parametrize("bad_tables, error", [
    ([], TypeError), ({"": pd.DataFrame()}, ValueError), ({"bad": []}, TypeError),
])
def test_invalid_cleaned_tables_rejected_before_run_creation(file_manager, bad_tables, error):
    with pytest.raises(error):
        write_profiling_artifacts(report(), run_id=report().run_id, file_manager=file_manager, cleaned_tables=bad_tables)
    assert not file_manager.output_root.exists()


def test_invalid_cleaning_metadata_rejected_before_run_creation(file_manager):
    with pytest.raises(ValidationError):
        write_profiling_artifacts(report(), run_id=report().run_id, file_manager=file_manager, cleaning_result={"summary": {}})
    assert not file_manager.output_root.exists()


def test_unexpected_cleaning_result_key_rejected_before_run_creation(file_manager):
    invalid = {**cleaning_payload(), "cleaning_rule_vesion": "typo"}
    with pytest.raises(ValueError, match="unexpected top-level keys"):
        write_profiling_artifacts(report(), run_id=report().run_id, file_manager=file_manager, cleaning_result=invalid)
    assert not file_manager.output_root.exists()


def test_misspelled_transformation_log_rejected_before_run_creation(file_manager):
    invalid = cleaning_payload()
    invalid["transformation_logs"] = invalid.pop("transformation_log")
    with pytest.raises(ValueError, match="unexpected top-level keys"):
        write_profiling_artifacts(report(), run_id=report().run_id, file_manager=file_manager, cleaning_result=invalid)
    assert not file_manager.output_root.exists()


@pytest.mark.parametrize("missing_field", [
    "transformation_log", "summary", "config", "cleaning_rule_version",
])
def test_each_cleaning_metadata_field_is_required_before_run_creation(file_manager, missing_field):
    invalid = cleaning_payload()
    del invalid[missing_field]
    with pytest.raises(ValueError, match="missing|required"):
        write_profiling_artifacts(report(), run_id=report().run_id, file_manager=file_manager, cleaning_result=invalid)
    assert not file_manager.output_root.exists()


def test_cleaning_metadata_only_and_full_result_excludes_dataframes(file_manager):
    item = report()
    metadata = cleaning_payload()
    result = write_profiling_artifacts(item, run_id=item.run_id, file_manager=file_manager, cleaning_result=metadata)
    log = json.loads(Path(result["artifacts"]["cleaning_log"]).read_text(encoding="utf-8"))
    assert log == metadata
    assert "cleaning_log" in json.loads(Path(result["artifacts"]["run_manifest"]).read_text(encoding="utf-8"))["artifacts"]

    second = report("run_full_cleaner")
    frame = pd.DataFrame({"value": [1, 2]})
    full = {**cleaning_payload(1), "cleaned_tables": {"orders": frame}}
    result2 = write_profiling_artifacts(second, run_id=second.run_id, file_manager=file_manager, cleaning_result=full)
    log2 = json.loads(Path(result2["artifacts"]["cleaning_log"]).read_text(encoding="utf-8"))
    assert "cleaned_tables" not in log2
    assert pd.read_csv(result2["artifacts"]["cleaned_tables"]["orders"]).equals(frame)


def test_embedded_cleaning_is_persisted_and_matching_separate_metadata_accepted(file_manager):
    embedded = cleaning_payload()
    item = report("embedded", applied_cleaning=embedded)
    result = write_profiling_artifacts(item, run_id=item.run_id, file_manager=file_manager)
    assert json.loads(Path(result["artifacts"]["cleaning_log"]).read_text(encoding="utf-8")) == embedded

    second = report("matching", applied_cleaning=embedded)
    result2 = write_profiling_artifacts(second, run_id=second.run_id, file_manager=file_manager, cleaning_result=embedded)
    assert Path(result2["artifacts"]["cleaning_log"]).is_file()


def test_conflicting_cleaning_metadata_rejected_before_run_creation(file_manager):
    embedded = cleaning_payload()
    item = report("conflict", applied_cleaning=embedded)
    other = {**embedded, "cleaning_rule_version": "different"}
    with pytest.raises(ValueError, match="conflicts"):
        write_profiling_artifacts(item, run_id=item.run_id, file_manager=file_manager, cleaning_result=other)
    assert not file_manager.output_root.exists()


def test_explicit_and_nested_tables_must_be_same_objects(file_manager):
    item = report()
    frame = pd.DataFrame({"v": [1]})
    cleaning = {**cleaning_payload(1), "cleaned_tables": {"t": frame}}
    result = write_profiling_artifacts(item, run_id=item.run_id, file_manager=file_manager, cleaned_tables={"t": frame}, cleaning_result=cleaning)
    assert pd.read_csv(result["artifacts"]["cleaned_tables"]["t"]).iloc[0, 0] == 1

    second = report("ambiguous")
    with pytest.raises(ValueError, match="conflicts"):
        write_profiling_artifacts(second, run_id=second.run_id, file_manager=file_manager,
                                  cleaned_tables={"t": frame.copy()}, cleaning_result=cleaning)
    assert not (file_manager.output_root / second.run_id).exists()


def test_cleaned_csv_names_are_deterministic_and_safe(file_manager):
    item = report()
    tables = {
        "../outside": pd.DataFrame({"v": [1]}),
        "Éclair table": pd.DataFrame({"v": [2]}),
        "Orders": pd.DataFrame({"v": [3]}),
        "orders": pd.DataFrame({"v": [4]}),
    }
    before = {key: value.copy(deep=True) for key, value in tables.items()}
    result = write_profiling_artifacts(item, run_id=item.run_id, file_manager=file_manager, cleaned_tables=tables)
    paths = result["artifacts"]["cleaned_tables"]
    assert list(paths) == sorted(tables, key=lambda name: (name.casefold(), name))
    assert set(Path(path).relative_to(result["run_directory"]).as_posix() for path in paths.values()) == {
        f"cleaned_data/table_{i:04d}.csv" for i in range(1, 5)
    }
    manifest = json.loads(Path(result["artifacts"]["run_manifest"]).read_text(encoding="utf-8"))
    for name, artifact in manifest["artifacts"]["cleaned_tables"].items():
        assert artifact["path"] == Path(paths[name]).relative_to(result["run_directory"]).as_posix()
        assert not Path(artifact["path"]).is_absolute()
    assert all(tables[name].equals(before[name]) for name in tables)
    assert not (Path(result["run_directory"]).parent.parent / "outside").exists()


def test_prepared_parquet_manifest_profile_and_optional_csv(file_manager):
    item = report("run_prepared")
    frame = pd.DataFrame({"order_id": ["001", "002"], "amount": [10.0, 12.5]})
    prepared_profile = {
        "profile_version": "1.0",
        "run_id": item.run_id,
        "source_profile_reference": "profiling_report.json",
        "table_count": 1,
        "tables": [],
        "relationships": [],
    }
    result = write_profiling_artifacts(
        item,
        run_id=item.run_id,
        file_manager=file_manager,
        prepared_tables={"orders": frame},
        prepared_profile=prepared_profile,
        preparation_config={
            "trim_string_whitespace": True,
            "convert_empty_strings_to_missing": True,
            "parse_datetime_columns": True,
            "normalize_column_names": False,
            "drop_exact_duplicate_rows": False,
            "export_prepared_csv": True,
        },
    )
    run = Path(result["run_directory"])
    manifest = json.loads((run / "prepared_data_manifest.json").read_text(encoding="utf-8"))
    table = manifest["tables"]["orders"]

    assert table["path"] == "prepared_data/table_0001.parquet"
    assert table["row_count"] == 2
    assert table["column_count"] == 2
    assert table["csv_path"] == "prepared_data_csv/table_0001.csv"
    assert len(table["schema"]) == 2
    assert table["sha256"]
    assert (run / table["path"]).is_file()
    assert (run / table["csv_path"]).is_file()
    assert json.loads((run / "prepared_profile.json").read_text(encoding="utf-8")) == prepared_profile
    run_manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    assert run_manifest["artifacts"]["prepared_profile"]["path"] == "prepared_profile.json"
    assert run_manifest["artifacts"]["prepared_data"]["path"] == "prepared_data_manifest.json"


def test_prepared_default_false_has_no_legacy_or_optional_csv(file_manager):
    item = report("run_prepared_default")
    frame = pd.DataFrame({"order_id": ["001", "002"]})
    cleaning = cleaning_payload(1)
    cleaning["summary"]["transformations_applied"] = 1
    cleaning["transformation_log"] = [{
        "event_id": "cleaning_0001",
        "table_name": "orders",
        "operation": "trim_string_whitespace",
        "status": "applied",
        "column_position": 0,
        "original_column_name": "order_id",
        "result_column_name": "order_id",
        "affected_cells": 0,
        "affected_rows": None,
        "rows_before": None,
        "rows_after": None,
        "reason_code": None,
        "details": {},
    }]
    result = write_profiling_artifacts(
        item,
        run_id=item.run_id,
        file_manager=file_manager,
        cleaning_result=cleaning,
        prepared_tables={"orders": frame},
        prepared_profile={"run_id": item.run_id, "table_count": 1},
        preparation_config={
            "trim_string_whitespace": True,
            "convert_empty_strings_to_missing": True,
            "parse_datetime_columns": True,
            "normalize_column_names": False,
            "drop_exact_duplicate_rows": False,
            "export_prepared_csv": False,
        },
    )
    run = Path(result["run_directory"])
    manifest = json.loads((run / "prepared_data_manifest.json").read_text(encoding="utf-8"))
    table = manifest["tables"]["orders"]
    assert table["csv_path"] is None
    assert table["schema"][0]["transformation_event_ids"] == ["cleaning_0001"]
    assert table["schema"][0]["transformations_applied"][0]["operation"] == "trim_string_whitespace"
    assert "cleaning" not in manifest["preparation_summary"]
    assert "cleaning_log" in manifest["preparation_summary"]
    assert not (run / "cleaned_data").exists()
    assert not (run / "prepared_data_csv").exists()
    run_manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    assert "cleaned_tables" not in run_manifest["artifacts"]
    assert "prepared_tables" not in run_manifest["artifacts"]
    assert (run / "cleaning_log.json").is_file()


def test_empty_cleaned_mapping_creates_no_csv_directory(file_manager):
    item = report()
    result = write_profiling_artifacts(item, run_id=item.run_id, file_manager=file_manager, cleaned_tables={})
    assert result["artifacts"]["cleaned_tables"] == {}
    assert not (Path(result["run_directory"]) / "cleaned_data").exists()
    assert "cleaned_tables" not in json.loads(Path(result["artifacts"]["run_manifest"]).read_text(encoding="utf-8"))["artifacts"]


@pytest.mark.parametrize("failure_method, cleaning, tables", [
    ("create_run_directory", None, None),
    ("write_report", None, None),
    ("write_cleaning", True, None),
    ("write_csv", None, True),
    ("write_manifest", None, None),
])
def test_failures_are_contextual_and_never_publish_completed_manifest(
    file_manager, monkeypatch, failure_method, cleaning, tables,
):
    item = report(f"failure_{failure_method}")
    kwargs = {}
    if cleaning:
        kwargs["cleaning_result"] = cleaning_payload()
    if tables:
        kwargs["cleaned_tables"] = {"a": pd.DataFrame({"x": [1]}), "b": pd.DataFrame({"x": [2]})}
    original_json = file_manager.write_json
    original_csv = file_manager.write_dataframe_csv
    error = OSError(f"injected {failure_method}")

    if failure_method == "create_run_directory":
        monkeypatch.setattr(file_manager, failure_method, lambda run_id: (_ for _ in ()).throw(error))
    elif failure_method == "write_report":
        def fail_report(run_dir, path, data, **options):
            if path == "profiling_metadata.json":
                raise error
            return original_json(run_dir, path, data, **options)
        monkeypatch.setattr(file_manager, "write_json", fail_report)
    elif failure_method == "write_cleaning":
        def fail_cleaning(run_dir, path, data, **options):
            if path == "cleaning_log.json":
                raise error
            return original_json(run_dir, path, data, **options)
        monkeypatch.setattr(file_manager, "write_json", fail_cleaning)
    elif failure_method == "write_csv":
        calls = 0
        def fail_second_csv(run_dir, path, dataframe, **options):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise error
            return original_csv(run_dir, path, dataframe, **options)
        monkeypatch.setattr(file_manager, "write_dataframe_csv", fail_second_csv)
    else:
        def fail_manifest(run_dir, path, data, **options):
            if path == "run_manifest.json":
                raise error
            return original_json(run_dir, path, data, **options)
        monkeypatch.setattr(file_manager, "write_json", fail_manifest)

    with pytest.raises(ArtifactWriterError, match=item.run_id) as caught:
        write_profiling_artifacts(item, run_id=item.run_id, file_manager=file_manager, **kwargs)
    assert caught.value.__cause__ is error
    if failure_method != "create_run_directory":
        run_dir = file_manager.output_root / item.run_id
        assert not (run_dir / "run_manifest.json").exists()
        assert "run directory" in str(caught.value)
    if failure_method == "write_csv":
        assert "successfully written artifacts" in str(caught.value)


def test_manifest_is_last_and_no_writer_requests_overwrite(file_manager, monkeypatch):
    item = report("order")
    events = []
    original_json = file_manager.write_json
    original_csv = file_manager.write_dataframe_csv

    def track_json(run_dir, path, data, **options):
        events.append(path)
        assert options.get("overwrite") is False
        return original_json(run_dir, path, data, **options)

    def track_csv(run_dir, path, dataframe, **options):
        events.append(path)
        assert options.get("overwrite") is False
        return original_csv(run_dir, path, dataframe, **options)

    monkeypatch.setattr(file_manager, "write_json", track_json)
    monkeypatch.setattr(file_manager, "write_dataframe_csv", track_csv)
    write_profiling_artifacts(item, run_id=item.run_id, file_manager=file_manager,
                              cleaning_result=cleaning_payload(), cleaned_tables={"x": pd.DataFrame({"v": [1]})})
    assert events[-1] == "run_manifest.json"
    assert events == [
        "profiling_report.json",
        "profiling_metadata.json",
        "cleaning_log.json",
        "cleaned_data/table_0001.csv",
        "run_manifest.json",
    ]


def test_manifest_is_deterministic_and_contains_no_absolute_paths(tmp_path):
    item = report("deterministic")
    contents = []
    for suffix in ("one", "two"):
        fm = FileManager(tmp_path / suffix)
        result = write_profiling_artifacts(item, run_id=item.run_id, file_manager=fm,
                                           cleaned_tables={"B": pd.DataFrame({"v": [2]}), "a": pd.DataFrame({"v": [1]})})
        contents.append(json.loads(Path(result["artifacts"]["run_manifest"]).read_text(encoding="utf-8")))
    assert contents[0] == contents[1]
    assert str(tmp_path) not in json.dumps(contents[0])


def test_file_manager_methods_are_used_and_other_runs_are_untouched(file_manager, monkeypatch):
    other = file_manager.create_run_directory("unrelated")
    marker = other / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    calls = {"create": 0, "json": 0, "csv": 0}
    create, write_json, write_csv = file_manager.create_run_directory, file_manager.write_json, file_manager.write_dataframe_csv

    def tracked_create(run_id):
        calls["create"] += 1
        return create(run_id)

    def tracked_json(*args, **kwargs):
        calls["json"] += 1
        return write_json(*args, **kwargs)

    def tracked_csv(*args, **kwargs):
        calls["csv"] += 1
        return write_csv(*args, **kwargs)

    monkeypatch.setattr(file_manager, "create_run_directory", tracked_create)
    monkeypatch.setattr(file_manager, "write_json", tracked_json)
    monkeypatch.setattr(file_manager, "write_dataframe_csv", tracked_csv)
    item = report()
    write_profiling_artifacts(item, run_id=item.run_id, file_manager=file_manager, cleaned_tables={"x": pd.DataFrame({"v": [1]})})
    assert calls == {"create": 1, "json": 3, "csv": 1}
    assert marker.read_text(encoding="utf-8") == "keep"
