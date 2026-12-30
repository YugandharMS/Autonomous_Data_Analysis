"""Synthetic integration tests for Phase 2 Component 5: analysis planner."""

from __future__ import annotations

import pytest

from analytics.analysis_planner import AnalysisPlanningError, build_analysis_plan
from schemas.analytics_schema import AnalyticsInputReferences
from schemas.prepared_data_schema import PreparedColumnSchema, PreparedTableManifest


def _make_inputs() -> tuple[AnalyticsInputReferences, dict[str, PreparedTableManifest], dict]:
    refs = AnalyticsInputReferences(
        profiling_report="profiling_report.json",
        prepared_profile="prepared_profile.json",
        prepared_data_manifest="prepared_data_manifest.json",
        run_manifest="run_manifest.json",
    )
    parent_manifest = PreparedTableManifest(
        logical_table_name="accounts",
        path="prepared_data/table_0001.parquet",
        format="parquet",
        row_count=50,
        column_count=2,
        file_size_bytes=200,
        sha256="d" * 64,
        schema=[
            PreparedColumnSchema(position=0, name="acct_id", pandas_dtype="int64", arrow_type="int64", null_count=0, has_nulls=False, semantic_type="identifier"),
            PreparedColumnSchema(position=1, name="tier_lbl", pandas_dtype="str", arrow_type="large_string", null_count=0, has_nulls=False, semantic_type="categorical"),
        ],
    )
    child_manifest = PreparedTableManifest(
        logical_table_name="entries",
        path="prepared_data/table_0002.parquet",
        format="parquet",
        row_count=150,
        column_count=4,
        file_size_bytes=400,
        sha256="e" * 64,
        schema=[
            PreparedColumnSchema(position=0, name="entry_id", pandas_dtype="str", arrow_type="large_string", null_count=0, has_nulls=False, semantic_type="identifier"),
            PreparedColumnSchema(position=1, name="acct_id", pandas_dtype="int64", arrow_type="int64", null_count=0, has_nulls=False, semantic_type="identifier"),
            PreparedColumnSchema(position=2, name="val_1", pandas_dtype="float64", arrow_type="double", null_count=0, has_nulls=False, semantic_type="numerical_measure"),
            PreparedColumnSchema(position=3, name="event_dt", pandas_dtype="datetime64[ns]", arrow_type="timestamp[ns]", null_count=0, has_nulls=False, semantic_type="datetime"),
        ],
    )
    prepared_profile = {
        "profile_version": "1.0",
        "run_id": "run_plan_test",
        "table_count": 2,
        "tables": [
            {
                "table_name": "accounts",
                "row_count": 50,
                "column_count": 2,
                "duplicate_row_count": 0,
                "duplicate_row_percentage": 0.0,
                "candidate_keys": [{"column_positions": [0], "confidence": 1.0, "evidence": {"exact_verification": True, "uniqueness_ratio": 1.0, "completeness_ratio": 1.0}}],
                "near_unique_candidates": [],
                "candidate_key_analysis": {"status": "complete"},
                "columns": [
                    {"name": "acct_id", "position": 0, "logical_type": "numeric", "semantic_type": "identifier", "unique_count": 50, "uniqueness_ratio": 1.0},
                    {"name": "tier_lbl", "position": 1, "logical_type": "categorical", "unique_count": 3, "uniqueness_ratio": 0.06, "low_cardinality": True},
                ],
            },
            {
                "table_name": "entries",
                "row_count": 150,
                "column_count": 4,
                "duplicate_row_count": 0,
                "duplicate_row_percentage": 0.0,
                "candidate_keys": [{"column_positions": [0], "confidence": 1.0, "evidence": {"exact_verification": True, "uniqueness_ratio": 1.0, "completeness_ratio": 1.0}}],
                "near_unique_candidates": [],
                "candidate_key_analysis": {"status": "complete"},
                "columns": [
                    {"name": "entry_id", "position": 0, "logical_type": "categorical", "semantic_type": "identifier", "unique_count": 150, "uniqueness_ratio": 1.0},
                    {"name": "acct_id", "position": 1, "logical_type": "numeric", "semantic_type": "identifier", "unique_count": 50, "uniqueness_ratio": 0.3333},
                    {"name": "val_1", "position": 2, "logical_type": "numeric", "semantic_type": "numerical_measure", "unique_count": 120, "uniqueness_ratio": 0.8},
                    {"name": "event_dt", "position": 3, "logical_type": "datetime", "semantic_type": "datetime", "unique_count": 40, "uniqueness_ratio": 0.2667, "invalid_datetime_count": 0},
                ],
            },
        ],
        "relationships": [
            {
                "parent_table": "accounts",
                "parent_columns": ["acct_id"],
                "child_table": "entries",
                "child_columns": ["acct_id"],
                "relationship_type": "one_to_many",
                "confidence": 0.98,
                "confidence_level": "high",
                "evidence": {
                    "parent_candidate_key": True,
                    "parent_uniqueness": 1.0,
                    "child_uniqueness": 0.3333,
                    "parent_identifier_evidence": {"missing_ratio": 0.0},
                    "child_identifier_evidence": {"missing_ratio": 0.0},
                },
                "measurement": {
                    "child_coverage": 1.0,
                    "parent_coverage": 1.0,
                    "overlap_count": 50,
                    "measurement_mode": "exact",
                },
            }
        ],
    }
    return refs, {"accounts": parent_manifest, "entries": child_manifest}, prepared_profile


def test_multi_table_plan_is_complete_and_deterministic():
    refs, manifests, prepared = _make_inputs()
    first = build_analysis_plan(
        run_id="run_plan_test",
        agent_name="AnalyticsAgent",
        agent_version="1.0",
        input_artifacts=refs,
        table_manifests=manifests,
        prepared_profile=prepared,
    )
    second = build_analysis_plan(
        run_id="run_plan_test",
        agent_name="AnalyticsAgent",
        agent_version="1.0",
        input_artifacts=refs,
        table_manifests=manifests,
        prepared_profile=prepared,
    )
    assert first.model_dump(mode="json") == second.model_dump(mode="json")
    assert first.planning_scope.selection_mode == "all_available"
    assert first.planning_scope.planned_tables == ["accounts", "entries"]
    assert first.relationship_plan.recommended_count == 1
    assert first.analysis_plan.eligible_count > 0
    assert first.dataset_overview["data_loading_mode"] == "metadata_only"


def test_explicit_table_selection_marks_cross_scope_relationship_unassessed():
    refs, manifests, prepared = _make_inputs()
    plan = build_analysis_plan(
        run_id="run_plan_test",
        agent_name="AnalyticsAgent",
        agent_version="1.0",
        input_artifacts=refs,
        table_manifests=manifests,
        prepared_profile=prepared,
        selected_tables=["entries"],
    )
    assert plan.planning_scope.selection_mode == "explicit_selection"
    assert plan.planning_scope.planned_tables == ["entries"]
    assert plan.planning_scope.excluded_tables == ["accounts"]
    assert plan.relationship_plan.unassessed_count == 1
    assert plan.relationship_plan.relationships[0].out_of_scope_tables == ["accounts"]


def test_unknown_or_duplicate_table_selection_raises():
    refs, manifests, prepared = _make_inputs()
    with pytest.raises(AnalysisPlanningError, match="Unknown table"):
        build_analysis_plan(
            run_id="run_plan_test",
            agent_name="AnalyticsAgent",
            agent_version="1.0",
            input_artifacts=refs,
            table_manifests=manifests,
            prepared_profile=prepared,
            selected_tables=["missing_table"],
        )
    with pytest.raises(AnalysisPlanningError, match="duplicate"):
        build_analysis_plan(
            run_id="run_plan_test",
            agent_name="AnalyticsAgent",
            agent_version="1.0",
            input_artifacts=refs,
            table_manifests=manifests,
            prepared_profile=prepared,
            selected_tables=["entries", "entries"],
        )
