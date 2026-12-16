"""Focused tests for deterministic report assembly."""

from copy import deepcopy

import pandas as pd
import pytest
from pydantic import ValidationError

from schemas.profiling_schema import ProfilingReport, SCHEMA_VERSION
from tools.profiler import profile_tables
from tools.quality_engine import evaluate
from tools.relationship_engine import infer_relationships
from tools.report_builder import build_profiling_report


def base_inputs(profiles=None, relationships=None, quality=None, **optional):
    profiles = profiles or {"table_count": 1, "tables": [profile_tables({"orders": pd.DataFrame({"id": [1, 2], "amount": [2.5, 4.0]})})["tables"][0]]}
    return {
        "run_id": "run-1",
        "agent_metadata": {"agent_name": "Agent 1", "agent_version": "1.0"},
        "input_manifest": {"sources": [{"filename": "orders.csv", "extension": ".csv", "format": "csv", "path": "C:/private/orders.csv"}]},
        "profile_result": profiles,
        "relationship_result": relationships or {"relationship_count": 0, "relationships": []},
        "quality_result": quality or {"finding_count": 0, "severity_counts": {"info": 0, "warning": 0, "error": 0}, "findings": []},
        "provenance": {"created_at": "2026-10-20T00:00:00Z", "tool_versions": {"profiler": "1.2"}},
        **optional,
    }


def test_actual_tool_outputs_build_valid_report_and_manifest_is_private():
    tables = {"parents": pd.DataFrame({"id": range(1, 8)}), "children": pd.DataFrame({"id": range(1, 8), "parent_id": range(1, 8)})}
    profiles = profile_tables(tables)
    rels = infer_relationships(tables, profiles)
    quality = evaluate(profiles, rels["relationships"])
    report = build_profiling_report(**base_inputs(profiles, rels, quality))
    assert isinstance(report, ProfilingReport)
    assert report.schema_version == SCHEMA_VERSION
    assert report.dataset.table_count == 2
    assert report.dataset.total_rows == 14
    parent_table = next(table for table in report.tables if table.table_id == "parents")
    parent_keys = parent_table.candidate_keys or []
    assert any(
        key.column_ids == ["parents::column::0"]
        and key.evidence["key_type"] == "single"
        for key in parent_keys
    )
    assert all("path" not in source.model_dump() for source in report.input.sources)


def test_column_mapping_duplicate_labels_and_stable_ids():
    frame = pd.DataFrame([[1, "a"], [2, "b"]], columns=["x", "x"])
    profiles = profile_tables({"t": frame})
    report = build_profiling_report(**base_inputs(profiles))
    cols = report.tables[0].columns
    assert [c.column_id for c in cols] == ["t::column::0", "t::column::1"]
    assert [c.source_name for c in cols] == ["x", "x"]
    assert build_profiling_report(**base_inputs(profiles)).model_dump() == report.model_dump()


def test_duplicate_relationship_columns_reject_ambiguous_source_name():
    profiles = profile_tables({"p": pd.DataFrame([[1, 2]], columns=["id", "id"]), "c": pd.DataFrame({"fk": [1]})})
    rels = {"relationship_count": 1, "relationships": [{"parent_table": "p", "parent_columns": ["id"], "child_table": "c", "child_columns": ["fk"], "relationship_type": "one_to_many", "confidence": .9, "evidence": {"kept": True}, "measurement": {"coverage": 1}}]}
    with pytest.raises(ValueError, match="ambiguous"):
        build_profiling_report(**base_inputs(profiles, rels))


def test_relationship_resolves_to_stable_column_ids_and_preserves_measurement():
    profiles = profile_tables({"p": pd.DataFrame({"id": range(1, 8)}), "c": pd.DataFrame({"fk": range(1, 8)})})
    rel = {"parent_table": "p", "parent_columns": ["id"], "child_table": "c", "child_columns": ["fk"], "relationship_type": "one_to_many", "confidence": .91, "confidence_level": "high", "evidence": {"overlap": 7}, "measurement": {"child_coverage": 1.0}}
    report = build_profiling_report(**base_inputs(profiles, {"relationship_count": 1, "relationships": [rel]}))
    assert report.relationships[0].parent_columns == ["p::column::0"]
    assert report.relationships[0].measurement["child_coverage"] == 1.0


def test_finding_ids_are_qualified_globally_and_original_is_preserved():
    profiles = profile_tables({"a": pd.DataFrame({"x": [None]}), "b": pd.DataFrame({"x": [None]})})
    quality = {"finding_count": 2, "severity_counts": {"info": 0, "warning": 0, "error": 2}, "findings": [
        {"finding_id": "same", "severity": "error", "table_id": "a", "columns": [], "message": "A", "evidence": {}, "rule_version": "q1"},
        {"finding_id": "same", "severity": "error", "table_id": "b", "columns": [], "message": "B", "evidence": {}, "rule_version": "q1"},
    ]}
    report = build_profiling_report(**base_inputs(profiles, quality=quality))
    ids = [f.finding_id for t in report.tables for f in t.quality_findings]
    assert len(set(ids)) == 2
    assert report.tables[1].quality_findings[0].evidence["report_builder"]["original_finding_id"] == "same"


def test_generated_finding_id_avoids_all_original_id_collisions():
    profiles = profile_tables({"a": pd.DataFrame({"x": [1]}), "b": pd.DataFrame({"x": [1]})})
    ids = ["dup", "dup", "dup::b::2"]
    findings = [
        {"finding_id": ids[0], "severity": "warning", "table_id": "a", "columns": [], "message": "first", "rule_version": "q"},
        {"finding_id": ids[1], "severity": "warning", "table_id": "b", "columns": [], "message": "second", "rule_version": "q"},
        {"finding_id": ids[2], "severity": "warning", "table_id": "b", "columns": [], "message": "original collision target", "rule_version": "q"},
    ]
    quality = {"finding_count": 3, "severity_counts": {"info": 0, "warning": 3, "error": 0}, "findings": findings}
    report = build_profiling_report(**base_inputs(profiles, quality=quality))
    emitted = [f for table in report.tables for f in table.quality_findings]
    emitted_ids = [f.finding_id for f in emitted]
    assert len(emitted_ids) == len(set(emitted_ids))
    qualified = next(f for f in emitted if f.message == "second")
    assert qualified.finding_id == "dup::b::2::2"
    assert qualified.evidence["report_builder"]["original_finding_id"] == "dup"
    assert "dup::b::2" in emitted_ids


def test_existing_report_builder_evidence_is_not_overwritten():
    profiles = profile_tables({"a": pd.DataFrame({"x": [1]}), "b": pd.DataFrame({"x": [1]})})
    quality = {"finding_count": 2, "severity_counts": {"info": 0, "warning": 2, "error": 0}, "findings": [
        {"finding_id": "f", "severity": "warning", "table_id": "a", "columns": [], "message": "first", "rule_version": "q"},
        {"finding_id": "f", "severity": "warning", "table_id": "b", "columns": [], "message": "second", "rule_version": "q", "evidence": {"report_builder": {"original_finding_id": "pre-existing"}}},
    ]}
    report = build_profiling_report(**base_inputs(profiles, quality=quality))
    second = next(f for t in report.tables for f in t.quality_findings if f.message == "second")
    assert second.evidence["report_builder"]["original_finding_id"] == "pre-existing"
    assert second.evidence["report_builder"]["qualified_source_finding_id"] == "f"


def _duplicate_finding_args(evidence):
    profiles = profile_tables({"a": pd.DataFrame({"x": [1]}), "b": pd.DataFrame({"x": [1]})})
    quality = {"finding_count": 2, "severity_counts": {"info": 0, "warning": 2, "error": 0}, "findings": [
        {"finding_id": "duplicate", "severity": "warning", "table_id": "a", "columns": [], "message": "first", "rule_version": "q"},
        {"finding_id": "duplicate", "severity": "warning", "table_id": "b", "columns": [], "message": "qualified", "rule_version": "q", "evidence": evidence},
    ]}
    return base_inputs(profiles, quality=quality)


def test_conflicting_finding_id_metadata_is_rejected_without_mutation():
    evidence = {"source": "kept", "report_builder": {
        "original_finding_id": "incorrect-original",
        "qualified_source_finding_id": "incorrect-qualified",
        "other": "untouched",
    }}
    original = deepcopy(evidence)
    args = _duplicate_finding_args(evidence)
    with pytest.raises(ValueError, match="both conflict|conflicting.*original_finding_id"):
        build_profiling_report(**args)
    assert evidence == original


def test_conflicting_original_metadata_uses_available_alternate_key():
    evidence = {"source": "kept", "report_builder": {
        "original_finding_id": "pre-existing", "other": "untouched",
    }}
    original = deepcopy(evidence)
    report = build_profiling_report(**_duplicate_finding_args(evidence))
    qualified = next(f for t in report.tables for f in t.quality_findings if f.message == "qualified")
    assert qualified.evidence["report_builder"] == {
        "original_finding_id": "pre-existing",
        "qualified_source_finding_id": "duplicate",
        "other": "untouched",
    }
    assert evidence == original


def test_correct_existing_original_finding_metadata_is_preserved():
    evidence = {"source": "kept", "report_builder": {
        "original_finding_id": "duplicate", "other": "untouched",
    }}
    original = deepcopy(evidence)
    report = build_profiling_report(**_duplicate_finding_args(evidence))
    qualified = next(f for t in report.tables for f in t.quality_findings if f.message == "qualified")
    assert qualified.evidence["report_builder"] == original["report_builder"]
    assert evidence == original


@pytest.mark.parametrize("bad_count", [True, -1, 1.0, "1"])
def test_profile_table_count_requires_nonnegative_integer(bad_count):
    args = base_inputs()
    args["profile_result"]["table_count"] = bad_count
    with pytest.raises(ValueError, match="table_count"):
        build_profiling_report(**args)


@pytest.mark.parametrize("bad_count", [True, -1, 1.0, "1"])
def test_relationship_count_requires_nonnegative_integer(bad_count):
    profiles = profile_tables({"p": pd.DataFrame({"id": [1]}), "c": pd.DataFrame({"fk": [1]})})
    relationship = {"parent_table": "p", "parent_columns": ["id"], "child_table": "c", "child_columns": ["fk"], "relationship_type": "one_to_many", "confidence": 0.9}
    rels = {"relationship_count": bad_count, "relationships": [relationship]}
    with pytest.raises(ValueError, match="relationship_count"):
        build_profiling_report(**base_inputs(profiles, rels))


@pytest.mark.parametrize("bad_count", [True, -1, 1.0, "1"])
def test_optional_relationship_collection_count_is_strict(bad_count):
    profiles = profile_tables({"p": pd.DataFrame({"id": [1]}), "c": pd.DataFrame({"fk": [1]})})
    relationship = {"parent_table": "p", "parent_columns": ["id"], "child_table": "c", "child_columns": ["fk"], "relationship_type": "one_to_many", "confidence": 0.9}
    rels = {"relationship_count": 0, "relationships": [], "review_candidate_count": bad_count, "review_candidates": [relationship]}
    with pytest.raises(ValueError, match="review_candidate_count"):
        build_profiling_report(**base_inputs(profiles, rels))


def test_valid_and_mismatched_declared_collection_counts():
    args = base_inputs()
    args["profile_result"]["table_count"] = 1
    assert build_profiling_report(**args).dataset.table_count == 1
    args["profile_result"]["table_count"] = 0
    with pytest.raises(ValueError, match="does not match collection length"):
        build_profiling_report(**args)


@pytest.mark.parametrize("bad", ["", "  ", None])
def test_run_id_validation(bad):
    args = base_inputs()
    args["run_id"] = bad
    with pytest.raises((TypeError, ValueError)):
        build_profiling_report(**args)


def test_profile_and_manifest_count_mismatches_rejected():
    args = base_inputs()
    args["profile_result"]["table_count"] = 8
    with pytest.raises(ValueError, match="table_count"):
        build_profiling_report(**args)
    args = base_inputs()
    args["input_manifest"]["source_count"] = 2
    with pytest.raises(ValidationError, match="source_count"):
        build_profiling_report(**args)


def test_quality_counts_and_unknown_tables_rejected():
    args = base_inputs(quality={"finding_count": 0, "severity_counts": {"info": 0, "warning": 0, "error": 1}, "findings": []})
    with pytest.raises(ValidationError):
        build_profiling_report(**args)
    quality = {"finding_count": 1, "severity_counts": {"info": 0, "warning": 1, "error": 0}, "findings": [{"finding_id": "f", "severity": "warning", "table_id": "missing", "columns": [], "message": "m", "rule_version": "q"}]}
    with pytest.raises(ValueError, match="unknown table"):
        build_profiling_report(**base_inputs(quality=quality))


def test_cleaning_attaches_metadata_without_dataframes_and_inputs_unchanged():
    cleaned = {"cleaned_tables": {"secret": pd.DataFrame({"x": [1]})}, "transformation_log": [], "summary": {"table_count": 1, "transformations_applied": 0, "transformations_skipped": 0, "values_changed": 0, "rows_removed": 0, "columns_renamed": 0}, "config": {}, "cleaning_rule_version": "cleaning_rules_1.0"}
    before = deepcopy({k: v for k, v in cleaned.items() if k != "cleaned_tables"})
    report = build_profiling_report(**base_inputs(cleaning_result=cleaned))
    assert report.preprocessing.applied_cleaning.summary.table_count == 1
    assert "cleaned_tables" not in report.preprocessing.applied_cleaning.model_dump()
    assert {k: v for k, v in cleaned.items() if k != "cleaned_tables"} == before


def test_invalid_optional_reference_and_json_round_trip():
    args = base_inputs(preprocessing={"recommendations": [{"recommendation_id": "r", "table_id": "ghost", "columns": [], "operation": "trim", "rationale": "why"}]})
    with pytest.raises(ValueError, match="unknown table"):
        build_profiling_report(**args)
    report = build_profiling_report(**base_inputs())
    restored = ProfilingReport.model_validate_json(report.model_dump_json())
    assert restored == report


def test_zero_tables_supported_with_empty_engine_results():
    profiles = {"table_count": 0, "tables": []}
    quality = {"finding_count": 0, "severity_counts": {"info": 0, "warning": 0, "error": 0}, "findings": []}
    report = build_profiling_report(**base_inputs(profiles, quality=quality))
    assert report.dataset.model_dump() == {"table_count": 0, "total_rows": 0, "total_columns": 0, "relationship_count": 0}
