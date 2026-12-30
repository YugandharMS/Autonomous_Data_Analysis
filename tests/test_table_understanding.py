"""Synthetic unit tests for Phase 2 Component 1: table understanding and grain."""

from __future__ import annotations

from analytics.table_understanding import understand_table
from schemas.prepared_data_schema import PreparedColumnSchema, PreparedTableManifest
from schemas.profiling_schema import (
    CandidateKey,
    CategoricalStatistics,
    ColumnProfile,
    NullStatistics,
    TableProfile,
    UniquenessStatistics,
)


def _manifest_table(
    table_name: str,
    columns: list[tuple[str, str, str, int, str | None]],
    *,
    row_count: int = 100,
) -> PreparedTableManifest:
    schema = [
        PreparedColumnSchema(
            position=position,
            name=name,
            original_name=name,
            pandas_dtype=pandas_dtype,
            arrow_type=arrow_type,
            null_count=null_count,
            has_nulls=null_count > 0,
            semantic_type=semantic_type,
            source_column_id=f"{table_name}::column::{position}",
        )
        for position, (name, pandas_dtype, arrow_type, null_count, semantic_type) in enumerate(columns)
    ]
    return PreparedTableManifest(
        logical_table_name=table_name,
        path="prepared_data/table_0001.parquet",
        format="parquet",
        row_count=row_count,
        column_count=len(schema),
        file_size_bytes=256,
        sha256="a" * 64,
        schema=schema,
        source_reference=f"{table_name}.csv",
    )


def _single_key_entry(pos: int, *, exact: bool = True) -> dict:
    return {
        "column_positions": [pos],
        "confidence": 1.0,
        "evidence": {
            "key_type": "single",
            "classification": "confirmed_candidate_key",
            "uniqueness_ratio": 1.0,
            "completeness_ratio": 1.0,
            "exact_verification": exact,
        },
    }


def _composite_key_entry(positions: list[int]) -> dict:
    return {
        "column_positions": positions,
        "confidence": 1.0,
        "evidence": {
            "key_type": "composite",
            "classification": "confirmed_composite_candidate_key",
            "uniqueness_ratio": 1.0,
            "completeness_ratio": 1.0,
            "exact_verification": True,
        },
    }


def test_single_table_with_one_candidate_key_never_confirms_semantic_grain():
    manifest = _manifest_table(
        "entities",
        [
            ("entity_key", "str", "large_string", 0, "identifier"),
            ("metric_a", "float64", "double", 0, "numerical_measure"),
        ],
    )
    prepared_profile = {
        "table_name": "entities",
        "row_count": 100,
        "column_count": 2,
        "duplicate_row_count": 0,
        "duplicate_row_percentage": 0.0,
        "candidate_keys": [_single_key_entry(0)],
        "near_unique_candidates": [],
        "candidate_key_analysis": {"status": "complete"},
        "columns": [
            {"name": "entity_key", "position": 0, "logical_type": "categorical", "unique_count": 100, "uniqueness_ratio": 1.0},
            {"name": "metric_a", "position": 1, "logical_type": "numeric", "unique_count": 90, "uniqueness_ratio": 0.9},
        ],
        "warnings": [],
    }
    result = understand_table(
        table_name="entities",
        manifest_table=manifest,
        prepared_table_profile=prepared_profile,
    )
    assert result.grain.status == "supported_structural"
    assert result.grain.semantic_grain_confirmed is False
    assert len(result.grain.structural_identity_keys) == 1
    assert result.grain.structural_identity_keys[0].column_names == ["entity_key"]
    assert result.grain.structural_identity_keys[0].key_type == "single"
    assert result.grain.confidence == 0.90
    assert result.grain.confidence_level == "high"
    assert any("does not prove the business meaning" in w for w in result.grain.warnings)


def test_table_with_multiple_candidate_keys_preserves_all_keys():
    manifest = _manifest_table(
        "items",
        [
            ("alpha_id", "str", "large_string", 0, "identifier"),
            ("beta_code", "str", "large_string", 0, "code"),
            ("value_x", "float64", "double", 0, "numerical_measure"),
        ],
    )
    prepared_profile = {
        "table_name": "items",
        "row_count": 100,
        "column_count": 3,
        "duplicate_row_count": 0,
        "duplicate_row_percentage": 0.0,
        "candidate_keys": [_single_key_entry(0), _single_key_entry(1)],
        "near_unique_candidates": [],
        "candidate_key_analysis": {"status": "complete"},
        "columns": [
            {"name": "alpha_id", "position": 0, "logical_type": "categorical", "unique_count": 100, "uniqueness_ratio": 1.0},
            {"name": "beta_code", "position": 1, "logical_type": "categorical", "unique_count": 100, "uniqueness_ratio": 1.0},
            {"name": "value_x", "position": 2, "logical_type": "numeric", "unique_count": 80, "uniqueness_ratio": 0.8},
        ],
        "warnings": [],
    }
    result = understand_table(
        table_name="items",
        manifest_table=manifest,
        prepared_table_profile=prepared_profile,
        relationship_references=["rel_0001"],
    )
    assert len(result.candidate_keys) == 2
    assert [k.column_names[0] for k in result.candidate_keys] == ["alpha_id", "beta_code"]
    assert result.relationship_references == ["rel_0001"]
    assert any("Multiple candidate keys" in w for w in result.grain.warnings)


def test_composite_candidate_key_is_captured():
    manifest = _manifest_table(
        "line_entries",
        [
            ("group_ref", "str", "large_string", 0, "identifier"),
            ("seq_pos", "int64", "int64", 0, "numerical_measure"),
            ("reading", "float64", "double", 0, "numerical_measure"),
        ],
    )
    prepared_profile = {
        "table_name": "line_entries",
        "row_count": 100,
        "column_count": 3,
        "duplicate_row_count": 0,
        "duplicate_row_percentage": 0.0,
        "candidate_keys": [_composite_key_entry([0, 1])],
        "near_unique_candidates": [],
        "candidate_key_analysis": {"status": "complete"},
        "columns": [
            {"name": "group_ref", "position": 0, "logical_type": "categorical", "unique_count": 20, "uniqueness_ratio": 0.2},
            {"name": "seq_pos", "position": 1, "logical_type": "numeric", "unique_count": 5, "uniqueness_ratio": 0.05},
            {"name": "reading", "position": 2, "logical_type": "numeric", "unique_count": 90, "uniqueness_ratio": 0.9},
        ],
        "warnings": [],
    }
    result = understand_table(
        table_name="line_entries",
        manifest_table=manifest,
        prepared_table_profile=prepared_profile,
    )
    assert result.grain.status == "supported_structural"
    assert result.grain.structural_identity_keys[0].key_type == "composite"
    assert result.grain.structural_identity_keys[0].column_names == ["group_ref", "seq_pos"]
    assert result.grain.semantic_grain_confirmed is False


def test_no_candidate_key_yields_unknown_grain():
    manifest = _manifest_table(
        "events",
        [
            ("bucket", "str", "large_string", 0, "categorical"),
            ("measure_a", "float64", "double", 0, "numerical_measure"),
        ],
    )
    prepared_profile = {
        "table_name": "events",
        "row_count": 100,
        "column_count": 2,
        "duplicate_row_count": 10,
        "duplicate_row_percentage": 10.0,
        "candidate_keys": [],
        "near_unique_candidates": [],
        "candidate_key_analysis": {"status": "complete"},
        "columns": [
            {"name": "bucket", "position": 0, "logical_type": "categorical", "unique_count": 4, "uniqueness_ratio": 0.04},
            {"name": "measure_a", "position": 1, "logical_type": "numeric", "unique_count": 20, "uniqueness_ratio": 0.2},
        ],
        "warnings": [],
    }
    result = understand_table(
        table_name="events",
        manifest_table=manifest,
        prepared_table_profile=prepared_profile,
    )
    assert result.grain.status == "unknown"
    assert result.grain.confidence is None
    assert result.grain.confidence_level == "unknown"
    assert result.readiness == "ready_with_warnings"


def test_near_unique_candidate_yields_tentative_grain():
    manifest = _manifest_table(
        "logs",
        [("ref_token", "str", "large_string", 0, "identifier")],
        row_count=100,
    )
    prepared_profile = {
        "table_name": "logs",
        "row_count": 100,
        "column_count": 1,
        "duplicate_row_count": 2,
        "duplicate_row_percentage": 2.0,
        "candidate_keys": [],
        "near_unique_candidates": [
            {
                "column_positions": [0],
                "confidence": None,
                "evidence": {
                    "key_type": "single",
                    "uniqueness_ratio": 0.99,
                    "completeness_ratio": 1.0,
                    "exact_verification": True,
                },
            }
        ],
        "candidate_key_analysis": {"status": "complete"},
        "columns": [{"name": "ref_token", "position": 0, "logical_type": "categorical", "unique_count": 99, "uniqueness_ratio": 0.99}],
    }
    result = understand_table(
        table_name="logs",
        manifest_table=manifest,
        prepared_table_profile=prepared_profile,
    )
    assert result.grain.status == "tentative"
    assert result.grain.structural_identity_keys == []
    assert result.grain.confidence_level == "low"
    assert result.grain.semantic_grain_confirmed is False


def test_missing_optional_metadata_and_original_key_not_promoted():
    manifest = _manifest_table(
        "records",
        [("rec_id", "str", "large_string", 0, "identifier")],
        row_count=5,
    )
    minimal_prepared = {
        "table_name": "records",
        "row_count": 5,
        "column_count": 1,
        "columns": [{"name": "rec_id", "position": 0}],
    }
    original = TableProfile(
        table_id="records",
        source_name="records",
        row_count=5,
        column_count=1,
        columns=[
            ColumnProfile(
                column_id="records::column::0",
                source_name="rec_id",
                position=0,
                physical_type="str",
                semantic_type="identifier",
                nulls=NullStatistics(missing_count=0, missing_percentage=0.0),
                uniqueness=UniquenessStatistics(unique_count=5, uniqueness_ratio=1.0),
                categorical=CategoricalStatistics(count=5, missing_count=0, unique_count=5),
            )
        ],
        candidate_keys=[CandidateKey(column_ids=["records::column::0"], confidence=1.0)],
    )
    result = understand_table(
        table_name="records",
        manifest_table=manifest,
        prepared_table_profile=minimal_prepared,
        original_table_profile=original,
    )
    assert result.grain.status == "unknown"
    assert "candidate_keys" in result.unavailable_metadata
    assert "prepared_column_statistics" in result.unavailable_metadata
    assert result.readiness == "limited"
    assert any("not promoted as verified prepared keys" in note for note in result.provenance_notes)


def test_empty_table_is_marked_empty_with_unknown_grain():
    manifest = _manifest_table(
        "empty_tbl",
        [("col_a", "float64", "double", 0, "numerical_measure")],
        row_count=0,
    )
    result = understand_table(
        table_name="empty_tbl",
        manifest_table=manifest,
        prepared_table_profile={"table_name": "empty_tbl", "row_count": 0, "column_count": 1, "columns": []},
    )
    assert result.readiness == "empty"
    assert result.grain.status == "unknown"
