"""Synthetic tests for the Phase 1 AnalyticsAgent foundation."""

from pathlib import Path
import json

from agents.analytics_agent import AnalyticsAgent


def test_agent_preflight_without_selection_does_not_require_llm_artifacts(tmp_path):
    from test_prepared_data_reader import _write_valid_run

    manager, run, _ = _write_valid_run(tmp_path)
    agent = AnalyticsAgent(output_root=manager.output_root)
    result = agent.run(run_directory=run)

    assert result["status"] == "ready"
    assert result["run_id"] == "run_synthetic"
    assert result["loaded_tables"] == {}
    assert result["preflight"].requested_tables == []
    assert Path(result["artifacts"]["analytics_preflight"]).is_file()
    assert not (run / "interpretation.json").exists()


def test_agent_uses_actual_manifest_profiling_reference(tmp_path):
    from test_prepared_data_reader import _write_valid_run

    manager, run, manifest = _write_valid_run(tmp_path)
    (run / "raw_profile.json").write_text(
        (run / "profiling_report.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    manifest["source_profile_reference"] = "raw_profile.json"
    manager.write_json(run, "prepared_data_manifest.json", manifest, overwrite=True)
    run_manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    run_manifest["artifacts"]["profiling_report"]["path"] = "raw_profile.json"
    manager.write_json(run, "run_manifest.json", run_manifest, overwrite=True)

    agent = AnalyticsAgent(output_root=manager.output_root)
    result = agent.run(run_directory=run)

    assert result["preflight"].input_artifacts.profiling_report == "raw_profile.json"
