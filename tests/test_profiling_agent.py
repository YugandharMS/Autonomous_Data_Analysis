"""Integration tests for the public ProfilingAgent pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agents.profiling_agent as profiling_agent_module
from agents.profiling_agent import ProfilingAgent, ProfilingAgentError


def _write_customer_order_csvs(directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    customers = directory / "customers.csv"
    orders = directory / "orders.csv"
    customers.write_text(
        "customer_id,segment\n"
        "C001,retail\nC002,retail\nC003,online\n"
        "C004,online\nC005,retail\nC006,online\n",
        encoding="utf-8",
    )
    orders.write_text(
        "customer_id,amount\n"
        "C001,10\nC001,12\nC002,8\nC002,9\n"
        "C003,13\nC003,14\nC004,7\nC004,11\n"
        "C005,15\nC005,16\nC006,5\nC006,6\n",
        encoding="utf-8",
    )
    return customers, orders


def test_successful_multi_table_run_profiles_counts_and_relationship(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    _write_customer_order_csvs(input_dir)
    agent = ProfilingAgent(output_root=tmp_path / "output")

    result = agent.run(input_dir)

    report = result["report"]
    assert result["status"] == "completed"
    assert report.dataset.table_count == 2
    assert report.dataset.total_rows == 18
    assert report.dataset.total_columns == 4
    assert report.dataset.relationship_count == len(report.relationships)
    source_sizes = {
        source.filename: source.file_size_bytes
        for source in report.input.sources
    }
    assert source_sizes == {
        "customers.csv": (input_dir / "customers.csv").stat().st_size,
        "orders.csv": (input_dir / "orders.csv").stat().st_size,
    }
    tables = {table.table_id: table for table in report.tables}
    assert set(tables) == {"customers", "orders"}
    assert (tables["customers"].row_count, tables["customers"].column_count) == (6, 2)
    assert (tables["orders"].row_count, tables["orders"].column_count) == (12, 2)

    assert any(
        relationship.parent_table == "customers"
        and relationship.child_table == "orders"
        and [
            next(column.source_name for column in tables["customers"].columns if column.column_id == column_id)
            for column_id in relationship.parent_columns
        ] == ["customer_id"]
        and [
            next(column.source_name for column in tables["orders"].columns if column.column_id == column_id)
            for column_id in relationship.child_columns
        ] == ["customer_id"]
        for relationship in report.relationships
    )


def test_agent1_explicitly_enables_text_identifier_relationships(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "customers.csv").write_text(
        "customer_id\nC001\nC002\nC003\nC004\nC005\n",
        encoding="utf-8",
    )
    (input_dir / "orders.csv").write_text(
        "customer_id\nC001\nC001\nC002\nC003\nC004\nC005\n",
        encoding="utf-8",
    )

    original_infer = profiling_agent_module.infer_relationships
    observed_configs = []

    def observe_config(tables, profiles, config=None):
        observed_configs.append(config)
        for profile in profiles["tables"]:
            for column in profile["columns"]:
                if column["name"] == "customer_id":
                    column["logical_type"] = "text"
        return original_infer(tables, profiles, config=config)

    monkeypatch.setattr(profiling_agent_module, "infer_relationships", observe_config)
    result = ProfilingAgent(output_root=tmp_path / "output").run(input_dir)

    assert observed_configs
    assert observed_configs[0].enable_identifier_like_text_relationships is True
    assert observed_configs[0].enable_numeric_text_bridging is False
    assert any(
        relationship.parent_table == "customers"
        and relationship.child_table == "orders"
        for relationship in result["report"].relationships
    )


def test_single_table_run_completes_without_relationships(tmp_path: Path) -> None:
    input_file = tmp_path / "single.csv"
    input_file.write_text("item,quantity\nbook,2\npen,3\n", encoding="utf-8")
    agent = ProfilingAgent(output_root=tmp_path / "output")

    result = agent.run(input_file)

    assert result["status"] == "completed"
    assert result["report"].dataset.table_count == 1
    assert result["report"].dataset.relationship_count == 0
    assert result["report"].relationships == []


def test_artifacts_are_valid_json_with_matching_run_ids_and_relative_paths(tmp_path: Path) -> None:
    input_file = tmp_path / "input.csv"
    input_file.write_text("name,value\na,1\nb,2\n", encoding="utf-8")
    output_root = tmp_path / "output"
    result = ProfilingAgent(output_root=output_root).run(input_file)
    run_directory = Path(result["run_directory"])

    report_payload = json.loads((run_directory / "profiling_metadata.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_directory / "run_manifest.json").read_text(encoding="utf-8"))

    assert report_payload["run_id"] == result["run_id"]
    assert manifest["run_id"] == result["run_id"]
    assert manifest["status"] == "completed"
    assert Path(result["artifacts"]["profiling_report"]).is_file()
    assert manifest["artifacts"]["profiling_report"]["path"] == "profiling_report.json"
    assert Path(result["artifacts"]["profiling_metadata"]).is_file()
    assert Path(result["artifacts"]["run_manifest"]).is_file()
    assert manifest["artifacts"]["profiling_metadata"]["path"] == "profiling_metadata.json"
    prepared_manifest = json.loads(
        (run_directory / "prepared_data_manifest.json").read_text(encoding="utf-8")
    )
    assert prepared_manifest["run_id"] == result["run_id"]
    assert prepared_manifest["status"] == "completed"
    assert set(prepared_manifest["tables"]) == {"input"}
    prepared_table = prepared_manifest["tables"]["input"]
    assert prepared_table["row_count"] == 2
    assert prepared_table["column_count"] == 2
    assert (run_directory / prepared_table["path"]).is_file()
    assert (run_directory / "prepared_profile.json").is_file()
    assert not (run_directory / "cleaned_data").exists()
    assert not (run_directory / "prepared_data_csv").exists()
    run_manifest = json.loads(
        (run_directory / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert "cleaned_tables" not in run_manifest["artifacts"]
    assert "prepared_tables" not in run_manifest["artifacts"]
    for artifact in manifest["artifacts"].values():
        entries = (artifact,) if "path" in artifact else artifact.values()
        for entry in entries:
            relative_path = Path(entry["path"])
            assert not relative_path.is_absolute()
            assert ".." not in relative_path.parts
            assert (run_directory / relative_path).is_file()


def test_input_csv_files_are_unchanged_when_cleaning_is_not_enabled(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    customers, orders = _write_customer_order_csvs(input_dir)
    original_bytes = {path: path.read_bytes() for path in (customers, orders)}

    ProfilingAgent(output_root=tmp_path / "output").run(input_dir)

    assert {path: path.read_bytes() for path in original_bytes} == original_bytes


def test_nonexistent_input_raises_stage_specific_public_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "does-not-exist.csv"
    agent = ProfilingAgent(output_root=tmp_path / "output")

    with pytest.raises(
        ProfilingAgentError,
        match="Dataset validation and ingestion failed",
    ) as exc_info:
        agent.run(missing_path)

    assert "Input path does not exist" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, FileNotFoundError)
