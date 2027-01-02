"""Synthetic tests for Phase 3.1: EDA execution foundation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agents.analytics_agent import AnalyticsAgent, AnalyticsAgentError
from analytics.eda.execution import (
    AnalysisDispatcher,
    EDAExecutionConfig,
    EDAExecutionContext,
    EDAExecutor,
    EDAFailureError,
    HandlerResult,
    build_task_id,
    make_json_safe,
)
from schemas.eda_schema import (
    EDAArtifactReferences,
    EDAManifest,
    EDARecordsArtifact,
    EDAExecutionSummary,
    EDATaskSpec,
)
from tools.analytics_artifact_writer import (
    AnalyticsArtifactWriterError,
    write_eda_artifacts,
)
from tools.prepared_data_reader import PreparedDataReader


def _prepare_planned_run(tmp_path: Path, *, include_preflight: bool = True):
    from test_prepared_data_reader import _write_valid_run

    manager, run, manifest = _write_valid_run(tmp_path)
    agent = AnalyticsAgent(output_root=manager.output_root)
    if include_preflight:
        agent.run(run_directory=run)
    plan_result = agent.create_analysis_plan(run_directory=run)
    return manager, run, manifest, agent, plan_result["analysis_plan"]


def test_valid_plan_executes_descriptive_eda_and_registers_artifacts(tmp_path):
    manager, run, _, agent, plan = _prepare_planned_run(tmp_path)
    marker = run / "unrelated_marker.txt"
    marker.write_text("keep", encoding="utf-8")
    plan_before = (run / "agent_2" / "analysis_plan.json").read_text(encoding="utf-8")
    preflight_before = (run / "agent_2" / "analytics_preflight.json").read_text(encoding="utf-8")

    result = agent.run_eda(run_directory=run)
    summary = result["execution_summary"]
    records_art = result["execution_records"]
    eda_manifest = result["eda_manifest"]

    assert result["run_id"] == "run_synthetic"
    assert summary.total_planned_tasks == len(records_art.records)
    assert summary.total_planned_tasks >= len(plan.analysis_plan.candidates)
    assert summary.successful_tasks > 0
    assert summary.total_selected_tasks > 0
    assert (
        summary.total_planned_tasks
        == summary.total_successful_tasks + summary.total_skipped_tasks + summary.total_failed_tasks
    )
    assert any(record.analysis_family == "numerical_descriptive" for record in records_art.records)
    assert any(record.analysis_family == "distribution" for record in records_art.records)
    assert any(record.analysis_family == "missingness" for record in records_art.records)
    assert any(record.result_payload is not None for record in records_art.records)
    assert eda_manifest.source_artifacts.analytics_preflight == "agent_2/analytics_preflight.json"

    eda_dir = run / "agent_2" / "eda"
    assert (eda_dir / "eda_manifest.json").is_file()
    assert (eda_dir / "eda_execution_summary.json").is_file()
    assert (eda_dir / "analysis_execution_records.json").is_file()
    assert (eda_dir / "numerical_results.json").is_file()
    assert (eda_dir / "categorical_results.json").is_file()
    assert (eda_dir / "missingness_results.json").is_file()
    assert (eda_dir / "distribution_results.json").is_file()

    run_manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    assert run_manifest["artifacts"]["eda_manifest"]["path"] == "agent_2/eda/eda_manifest.json"
    assert run_manifest["artifacts"]["eda_execution_summary"]["path"] == "agent_2/eda/eda_execution_summary.json"
    assert run_manifest["artifacts"]["analysis_execution_records"]["path"] == "agent_2/eda/analysis_execution_records.json"
    assert run_manifest["artifacts"]["numerical_results"]["path"] == "agent_2/eda/numerical_results.json"
    assert run_manifest["artifacts"]["categorical_results"]["path"] == "agent_2/eda/categorical_results.json"
    assert run_manifest["artifacts"]["missingness_results"]["path"] == "agent_2/eda/missingness_results.json"
    assert run_manifest["artifacts"]["distribution_results"]["path"] == "agent_2/eda/distribution_results.json"
    assert run_manifest["artifacts"]["profiling_report"]["path"] == "profiling_report.json"
    assert run_manifest["artifacts"]["prepared_profile"]["path"] == "prepared_profile.json"
    assert run_manifest["artifacts"]["prepared_data"]["path"] == "prepared_data_manifest.json"
    assert run_manifest["artifacts"]["analytics_preflight"]["path"] == "agent_2/analytics_preflight.json"
    assert run_manifest["artifacts"]["analysis_plan"]["path"] == "agent_2/analysis_plan.json"

    # Upstream artifacts remain untouched.
    assert marker.read_text(encoding="utf-8") == "keep"
    assert (run / "agent_2" / "analysis_plan.json").read_text(encoding="utf-8") == plan_before
    assert (run / "agent_2" / "analytics_preflight.json").read_text(encoding="utf-8") == preflight_before


def test_missing_invalid_version_and_mismatched_analysis_plan_fail_run_level(tmp_path):
    from test_prepared_data_reader import _write_valid_run

    manager, run, _ = _write_valid_run(tmp_path)
    executor = EDAExecutor(output_root=manager.output_root)

    with pytest.raises(EDAFailureError, match="missing"):
        executor.execute(run_directory=run)

    # Unsupported schema_version
    manager.write_json(run, "agent_2/analysis_plan.json", {"schema_version": "9.9", "run_id": "run_synthetic"})
    with pytest.raises(EDAFailureError, match="unsupported analysis_plan schema_version"):
        executor.execute(run_directory=run)

    # Invalid schema
    manager.write_json(
        run,
        "agent_2/analysis_plan.json",
        {"schema_version": "1.0", "run_id": "run_synthetic"},
        overwrite=True,
    )
    with pytest.raises(EDAFailureError, match="failed schema validation"):
        executor.execute(run_directory=run)


def test_run_id_mismatch_in_analysis_plan_raises_run_level_error(tmp_path):
    manager, run, _, _, plan = _prepare_planned_run(tmp_path)
    bad_plan = plan.model_copy(update={"run_id": "different_run"})
    manager.write_json(run, "agent_2/analysis_plan.json", bad_plan.model_dump(mode="json"), overwrite=True)

    executor = EDAExecutor(output_root=manager.output_root)
    with pytest.raises(EDAFailureError, match="run_id does not match"):
        executor.execute(run_directory=run)


def test_candidate_referencing_missing_prepared_table_fails_at_task_level(tmp_path):
    manager, run, _, _, plan = _prepare_planned_run(tmp_path)
    # Remove table from prepared manifest indirectly by tampering planned_tables copy in plan.
    bad_scope = plan.planning_scope.model_copy(
        update={
            "available_tables": ["ghost_table"],
            "planned_tables": ["ghost_table"],
        }
    )
    bad_table = plan.tables[0].model_copy(
        update={
            "table_name": "ghost_table",
            "understanding": plan.tables[0].understanding.model_copy(update={"table_name": "ghost_table"}),
            "column_roles": [
                col.model_copy(update={"table_name": "ghost_table"})
                for col in plan.tables[0].column_roles
            ],
        }
    )
    bad_cands = [
        cand.model_copy(
            update={
                "table_scope": ["ghost_table"],
                "required_columns": (
                    {"ghost_table": next(iter(cand.required_columns.values()))}
                    if cand.required_columns
                    else {}
                ),
            }
        )
        for cand in plan.analysis_plan.candidates
    ]
    bad_plan = plan.model_copy(
        update={
            "planning_scope": bad_scope,
            "tables": [bad_table],
            "analysis_plan": plan.analysis_plan.model_copy(update={"candidates": bad_cands}),
        }
    )
    manager.write_json(run, "agent_2/analysis_plan.json", bad_plan.model_dump(mode="json"), overwrite=True)

    executor = EDAExecutor(output_root=manager.output_root)
    result = executor.execute(run_directory=run)
    failures = [
        record for record in result["execution_records"].records
        if record.status == "failed"
    ]
    assert failures
    assert any(record.error and "ghost_table" in record.error.message for record in failures)
    assert result["execution_summary"].total_failed_tasks == len(failures)


def test_conditional_candidates_are_excluded_by_default_and_opt_in(tmp_path):
    manager, run, _, agent, plan = _prepare_planned_run(tmp_path)
    eligible_index = next(
        index
        for index, candidate in enumerate(plan.analysis_plan.candidates)
        if candidate.analysis_family == "numerical_distribution"
        and candidate.eligibility_status == "eligible"
        and candidate.required_columns
    )
    candidates = list(plan.analysis_plan.candidates)
    candidate = candidates[eligible_index].model_copy(
        update={
            "eligibility_status": "conditional",
            "limitations": ["Conditional execution test."],
        }
    )
    candidates[eligible_index] = candidate
    candidate_summary = plan.analysis_plan.model_copy(
        update={
            "candidates": candidates,
            "eligible_count": plan.analysis_plan.eligible_count - 1,
            "conditional_count": plan.analysis_plan.conditional_count + 1,
        }
    )
    conditional_plan = plan.model_copy(update={"analysis_plan": candidate_summary})
    manager.write_json(
        run,
        "agent_2/analysis_plan.json",
        conditional_plan.model_dump(mode="json"),
        overwrite=True,
    )

    default_result = agent.run_eda(run_directory=run)
    default_records = [
        record for record in default_result["execution_records"].records
        if record.source_candidate_id == candidate.candidate_id
    ]
    assert default_records
    assert all(record.status == "skipped" for record in default_records)
    assert all("Conditional candidates are disabled" in record.skip_reason for record in default_records)

    enabled_result = agent.run_eda(
        run_directory=run,
        eda_config=EDAExecutionConfig(include_conditional_candidates=True),
    )
    enabled_records = [
        record for record in enabled_result["execution_records"].records
        if record.source_candidate_id == candidate.candidate_id
    ]
    assert enabled_records
    assert enabled_result["execution_summary"].total_conditional_tasks >= len(enabled_records)
    assert enabled_result["execution_summary"].total_selected_tasks >= len(enabled_records)


def test_unregistered_statistical_handlers_keep_warning_status(tmp_path):
    manager, run, _, _, _ = _prepare_planned_run(tmp_path)
    result = EDAExecutor(
        output_root=manager.output_root,
        dispatcher=AnalysisDispatcher(),
    ).execute(run_directory=run)

    assert result["execution_summary"].successful_tasks == 0
    assert result["execution_summary"].overall_status == "completed_with_warnings"
    assert any("No statistical analysis handlers are registered" in item for item in result["execution_summary"].warnings)


def test_dispatcher_isolates_invalid_references_and_handler_failures(tmp_path):
    manager, run, _, _, plan = _prepare_planned_run(tmp_path)
    reader = PreparedDataReader(run, output_root=manager.output_root)
    context = EDAExecutionContext(
        run_id=reader.run_id,
        run_directory=reader.run_directory,
        reader=reader,
        analysis_plan=plan,
        preflight=None,
        source_artifacts=EDAArtifactReferences(),
        table_metadata={"records": reader.get_table_metadata("records")},
        column_metadata={
            table.table_name: {col.column_name: col for col in table.column_roles}
            for table in plan.tables
        },
        config=EDAExecutionConfig(max_loaded_tables=1),
        started_at=pd.Timestamp("2027-01-01T00:00:00Z").to_pydatetime(),
    )
    dispatcher = AnalysisDispatcher()

    def failing_handler(task, ctx):
        del task, ctx
        raise RuntimeError("boom\nmultiline internal detail")

    dispatcher.register(
        "numerical_distribution",
        failing_handler,
        algorithm_id="test_fail",
        algorithm_version="0.1",
    )

    bad_table_task = EDATaskSpec(
        task_id=build_task_id(
            run_id=reader.run_id,
            source_candidate_id="cand_bad_table",
            analysis_family="numerical_distribution",
            table_scope=["unknown_table"],
            required_columns={"unknown_table": ["value"]},
        ),
        source_candidate_id="cand_bad_table",
        analysis_family="numerical_distribution",
        table_scope=["unknown_table"],
        required_columns={"unknown_table": ["value"]},
        eligibility_status="eligible",
        execution_owner="phase_3",
        execution_priority="high",
    )
    bad_col_task = EDATaskSpec(
        task_id=build_task_id(
            run_id=reader.run_id,
            source_candidate_id="cand_bad_col",
            analysis_family="numerical_distribution",
            table_scope=["records"],
            required_columns={"records": ["missing_col"]},
        ),
        source_candidate_id="cand_bad_col",
        analysis_family="numerical_distribution",
        table_scope=["records"],
        required_columns={"records": ["missing_col"]},
        eligibility_status="eligible",
        execution_owner="phase_3",
        execution_priority="high",
    )
    fail_task = EDATaskSpec(
        task_id=build_task_id(
            run_id=reader.run_id,
            source_candidate_id="cand_fail",
            analysis_family="numerical_distribution",
            table_scope=["records"],
            required_columns={"records": ["value"]},
        ),
        source_candidate_id="cand_fail",
        analysis_family="numerical_distribution",
        table_scope=["records"],
        required_columns={"records": ["value"]},
        eligibility_status="eligible",
        execution_owner="phase_3",
        execution_priority="high",
    )

    rec_bad_table = dispatcher.dispatch(bad_table_task, context)
    rec_bad_col = dispatcher.dispatch(bad_col_task, context)
    bad_unsupported_task = bad_col_task.model_copy(
        update={
            "task_id": build_task_id(
                run_id=reader.run_id,
                source_candidate_id="cand_bad_unsupported",
                analysis_family="unregistered_family",
                table_scope=["records"],
                required_columns={"records": ["missing_col"]},
            ),
            "source_candidate_id": "cand_bad_unsupported",
            "analysis_family": "unregistered_family",
        }
    )
    rec_bad_unsupported = dispatcher.dispatch(bad_unsupported_task, context)
    rec_fail = dispatcher.dispatch(fail_task, context)

    assert rec_bad_table.status == "failed"
    assert rec_bad_table.error is not None
    assert "unknown_table" in rec_bad_table.error.message
    assert rec_bad_col.status == "failed"
    assert rec_bad_col.error is not None
    assert "missing_col" in rec_bad_col.error.message
    assert rec_bad_unsupported.status == "failed"
    assert rec_bad_unsupported.error is not None
    assert "missing_col" in rec_bad_unsupported.error.message
    assert rec_fail.status == "failed"
    assert rec_fail.error is not None
    assert "\n" not in rec_fail.error.message


def test_task_failure_isolation_and_controlled_reader_reuse(tmp_path):
    manager, run, _, _, _ = _prepare_planned_run(tmp_path)
    dispatcher = AnalysisDispatcher()
    original_snapshot: dict[str, list] = {}

    def ok_handler(task: EDATaskSpec, ctx: EDAExecutionContext) -> HandlerResult:
        df = ctx.get_table("records")
        # Verify caller sees original column order and values without mutation.
        original_snapshot["columns"] = df.columns.tolist()
        original_snapshot["rows"] = df["record_id"].tolist()
        return HandlerResult(
            result_payload={"observed_row_count": np.int64(len(df)), "task": task.source_candidate_id},
            execution_mode="exact",
        )

    def fail_handler(task: EDATaskSpec, ctx: EDAExecutionContext) -> HandlerResult:
        del task, ctx
        raise ValueError("isolated task failure")

    dispatcher.register("numerical_distribution", ok_handler, algorithm_id="mock_ok", algorithm_version="1.0")
    dispatcher.register("anomaly_candidate", fail_handler, algorithm_id="mock_fail", algorithm_version="1.0")

    executor = EDAExecutor(
        output_root=manager.output_root,
        config=EDAExecutionConfig(continue_on_task_error=True, persist_diagnostics=True),
        dispatcher=dispatcher,
    )
    result = executor.execute(run_directory=run)
    summary = result["execution_summary"]

    assert summary.successful_tasks >= 1
    assert summary.failed_tasks >= 1
    assert summary.overall_status == "completed_with_failures"
    assert result["eda_manifest"].provenance["table_load_counts"]["records"] == 1
    assert original_snapshot == {"columns": ["record_id", "value"], "rows": ["001", "002"]}

    # Verify loaded table cache was released after execute().
    reader = PreparedDataReader(run, output_root=manager.output_root)
    reloaded = reader.load_table("records")
    assert reloaded.columns.tolist() == ["record_id", "value"]
    assert reloaded["record_id"].tolist() == ["001", "002"]


def test_task_ids_and_ordering_are_deterministic_and_repeatable(tmp_path):
    manager, run, _, agent, _ = _prepare_planned_run(tmp_path)
    first = agent.run_eda(run_directory=run)
    second = agent.run_eda(run_directory=run)

    first_ids = [rec.task_id for rec in first["execution_records"].records]
    second_ids = [rec.task_id for rec in second["execution_records"].records]
    assert first_ids == second_ids
    assert len(first_ids) == len(set(first_ids))
    assert all(len(tid.split("__")[-1]) == 16 for tid in first_ids)

    # Confirm no duplicate manifest entries after repeated runs.
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["artifacts"]["eda_manifest"]["path"] == "agent_2/eda/eda_manifest.json"


def test_disabled_eda_execution_skips_all_tasks_without_loading_tables(tmp_path):
    manager, run, _, agent, _ = _prepare_planned_run(tmp_path)
    result = agent.run_eda(
        run_directory=run,
        eda_config=EDAExecutionConfig(enabled=False, persist_diagnostics=True),
    )
    summary = result["execution_summary"]
    assert summary.overall_status == "skipped"
    assert summary.successful_tasks == 0
    assert summary.skipped_tasks == summary.total_planned_tasks
    assert result["eda_manifest"].provenance["table_load_counts"] == {}


def test_write_eda_artifacts_recovers_after_manifest_registration_failure(tmp_path, monkeypatch):
    manager, run, _, agent, _ = _prepare_planned_run(tmp_path)
    result = agent.run_eda(run_directory=run)
    eda_manifest: EDAManifest = result["eda_manifest"]
    summary: EDAExecutionSummary = result["execution_summary"]
    records: EDARecordsArtifact = result["execution_records"]
    eda_dir = run / "agent_2" / "eda"
    family_results = {
        "numerical_descriptive": json.loads((eda_dir / "numerical_results.json").read_text(encoding="utf-8"))["results"],
        "categorical_descriptive": json.loads((eda_dir / "categorical_results.json").read_text(encoding="utf-8"))["results"],
        "missingness": json.loads((eda_dir / "missingness_results.json").read_text(encoding="utf-8"))["results"],
        "distribution": json.loads((eda_dir / "distribution_results.json").read_text(encoding="utf-8"))["results"],
    }

    original_write_json = manager.write_json

    def fail_manifest(run_dir, path, data, **kwargs):
        if path == "run_manifest.json":
            raise OSError("simulated failure")
        return original_write_json(run_dir, path, data, **kwargs)

    monkeypatch.setattr(manager, "write_json", fail_manifest)
    with pytest.raises(AnalyticsArtifactWriterError, match="registration failed"):
        write_eda_artifacts(
            run_directory=run,
            file_manager=manager,
            eda_manifest=eda_manifest,
            execution_summary=summary,
            execution_records=records,
            family_results=family_results,
        )

    monkeypatch.setattr(manager, "write_json", original_write_json)
    recovered = write_eda_artifacts(
        run_directory=run,
        file_manager=manager,
        eda_manifest=eda_manifest,
        execution_summary=summary,
        execution_records=records,
        family_results=family_results,
    )
    assert Path(recovered["eda_manifest"]).is_file()
    assert Path(recovered["eda_execution_summary"]).is_file()
    assert Path(recovered["analysis_execution_records"]).is_file()


def test_make_json_safe_and_config_validation():
    safe = make_json_safe(
        {
            "path": Path("agent_2/eda"),
            "int": np.int64(7),
            "float_nan": float("nan"),
            "float_inf": float("inf"),
            "bool": np.bool_(True),
            "arr": np.array([1, 2]),
        }
    )
    assert safe["path"] == "agent_2/eda"
    assert safe["int"] == 7
    assert safe["float_nan"] is None
    assert safe["float_inf"] is None
    assert safe["bool"] is True
    assert safe["arr"] == [1, 2]

    with pytest.raises(TypeError, match="DataFrames"):
        make_json_safe(pd.DataFrame({"a": [1]}))

    with pytest.raises(ValueError, match="max_loaded_tables"):
        EDAExecutionConfig(max_loaded_tables=0)
    assert EDAExecutionConfig().include_conditional_candidates is False
    assert EDAExecutionConfig(include_conditional_candidates=True).include_conditional_candidates


def test_agent_run_eda_wraps_missing_plan_as_analytics_agent_error(tmp_path):
    from test_prepared_data_reader import _write_valid_run

    manager, run, _ = _write_valid_run(tmp_path)
    agent = AnalyticsAgent(output_root=manager.output_root)
    with pytest.raises(AnalyticsAgentError, match="analysis_plan.json"):
        agent.run_eda(run_directory=run)
