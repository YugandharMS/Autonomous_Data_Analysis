"""Synthetic tests for Phase 2 schema, artifact writer, and AnalyticsAgent integration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.analytics_agent import AnalyticsAgent, AnalyticsAgentError
from tools.analytics_artifact_writer import (
    AnalyticsArtifactWriterError,
    write_analysis_plan,
)


def test_create_analysis_plan_persists_registers_and_preserves_manifest(tmp_path):
    from test_prepared_data_reader import _write_valid_run

    manager, run, _ = _write_valid_run(tmp_path)
    marker = run / "keep_me.txt"
    marker.write_text("intact", encoding="utf-8")

    agent = AnalyticsAgent(output_root=manager.output_root)
    preflight_result = agent.run(run_directory=run)
    assert preflight_result["status"] == "ready"

    plan_result = agent.create_analysis_plan(run_directory=run)
    plan_path = run / "agent_2" / "analysis_plan.json"
    assert Path(plan_result["artifacts"]["analysis_plan"]) == plan_path
    assert plan_path.is_file()
    assert plan_result["preflight_reused"] is True
    assert marker.read_text(encoding="utf-8") == "intact"

    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["artifacts"]["profiling_report"]["path"] == "profiling_report.json"
    assert manifest["artifacts"]["prepared_profile"]["path"] == "prepared_profile.json"
    assert manifest["artifacts"]["prepared_data"]["path"] == "prepared_data_manifest.json"
    assert manifest["artifacts"]["analytics_preflight"]["path"] == "agent_2/analytics_preflight.json"
    assert manifest["artifacts"]["analysis_plan"]["path"] == "agent_2/analysis_plan.json"

    first_bytes = plan_path.read_text(encoding="utf-8")
    second_result = agent.create_analysis_plan(run_directory=run)
    second_bytes = plan_path.read_text(encoding="utf-8")
    assert first_bytes == second_bytes
    assert second_result["run_id"] == "run_synthetic"


def test_create_analysis_plan_rejects_unknown_selected_table(tmp_path):
    from test_prepared_data_reader import _write_valid_run

    manager, run, _ = _write_valid_run(tmp_path)
    agent = AnalyticsAgent(output_root=manager.output_root)
    with pytest.raises(AnalyticsAgentError, match="unknown logical table"):
        agent.create_analysis_plan(run_directory=run, selected_tables=["nonexistent"])


def test_write_analysis_plan_rejects_run_id_mismatch_and_recovers_after_failure(
    tmp_path,
    monkeypatch,
):
    from test_prepared_data_reader import _write_valid_run

    manager, run, _ = _write_valid_run(tmp_path)
    agent = AnalyticsAgent(output_root=manager.output_root)
    result = agent.create_analysis_plan(run_directory=run)
    plan = result["analysis_plan"]

    mismatched = plan.model_copy(update={"run_id": "other_run"})
    with pytest.raises(AnalyticsArtifactWriterError, match="run ID"):
        write_analysis_plan(
            run_directory=run,
            file_manager=manager,
            analysis_plan=mismatched,
        )

    original_write_json = manager.write_json

    def fail_manifest(run_dir, path, data, **kwargs):
        if path == "run_manifest.json":
            raise OSError("simulated registration failure")
        return original_write_json(run_dir, path, data, **kwargs)

    monkeypatch.setattr(manager, "write_json", fail_manifest)
    with pytest.raises(AnalyticsArtifactWriterError, match="registration failed"):
        write_analysis_plan(
            run_directory=run,
            file_manager=manager,
            analysis_plan=plan,
        )

    monkeypatch.setattr(manager, "write_json", original_write_json)
    recovered = write_analysis_plan(
        run_directory=run,
        file_manager=manager,
        analysis_plan=plan,
    )
    assert Path(recovered["analysis_plan"]).is_file()
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["artifacts"]["analysis_plan"]["path"] == "agent_2/analysis_plan.json"
