"""Synthetic unit tests for Phase 2 Component 3: relationship assessor."""

from __future__ import annotations

from analytics.relationship_assessor import assess_relationships
from schemas.prepared_data_schema import PreparedColumnSchema, PreparedTableManifest


def _manifest(table_name: str, col_names: list[str]) -> PreparedTableManifest:
    schema = [
        PreparedColumnSchema(
            position=idx,
            name=name,
            original_name=name,
            pandas_dtype="str",
            arrow_type="large_string",
            null_count=0,
            has_nulls=False,
            semantic_type="identifier",
        )
        for idx, name in enumerate(col_names)
    ]
    return PreparedTableManifest(
        logical_table_name=table_name,
        path=f"prepared_data/{table_name}.parquet",
        format="parquet",
        row_count=50,
        column_count=len(schema),
        file_size_bytes=128,
        sha256="c" * 64,
        schema=schema,
    )


def _rel(
    parent_table: str,
    parent_cols: list[str],
    child_table: str,
    child_cols: list[str],
    rel_type: str = "one_to_many",
    confidence: float = 0.96,
    parent_candidate_key: bool | None = True,
    parent_uniqueness: float | None = 1.0,
    child_uniqueness: float | None = 0.5,
    child_coverage: float | None = 1.0,
    measurement_mode: str | None = "exact",
    parent_missing_ratio: float = 0.0,
    child_missing_ratio: float = 0.0,
) -> dict:
    return {
        "parent_table": parent_table,
        "parent_columns": parent_cols,
        "child_table": child_table,
        "child_columns": child_cols,
        "relationship_type": rel_type,
        "confidence": confidence,
        "confidence_level": "high" if confidence >= 0.85 else "low",
        "evidence": {
            "parent_candidate_key": parent_candidate_key,
            "parent_uniqueness": parent_uniqueness,
            "child_uniqueness": child_uniqueness,
            "parent_identifier_evidence": {"missing_ratio": parent_missing_ratio},
            "child_identifier_evidence": {"missing_ratio": child_missing_ratio},
        },
        "measurement": {
            "child_coverage": child_coverage,
            "parent_coverage": 0.95,
            "overlap_count": 40,
            "measurement_mode": measurement_mode,
        },
    }


def test_valid_one_to_many_notes_parent_measure_duplication_risk():
    manifests = {
        "parent_t": _manifest("parent_t", ["pk_a"]),
        "child_t": _manifest("child_t", ["fk_a"]),
    }
    summary = assess_relationships(
        relationship_records=[_rel("parent_t", ["pk_a"], "child_t", ["fk_a"], rel_type="one_to_many")],
        source_artifact="prepared_profile",
        all_table_manifests=manifests,
        planned_tables=["parent_t", "child_t"],
    )
    assert summary.recommended_count == 1
    rel = summary.relationships[0]
    assert rel.assessment_status == "recommended"
    assert rel.row_multiplication_risk == "moderate"
    assert any("duplicated" in risk for risk in rel.aggregation_risks)


def test_valid_one_to_one_preserves_grain():
    manifests = {
        "t1": _manifest("t1", ["k1"]),
        "t2": _manifest("t2", ["k1"]),
    }
    summary = assess_relationships(
        relationship_records=[
            _rel("t1", ["k1"], "t2", ["k1"], rel_type="one_to_one", child_uniqueness=1.0)
        ],
        source_artifact="prepared_profile",
        all_table_manifests=manifests,
        planned_tables=["t1", "t2"],
    )
    rel = summary.relationships[0]
    assert rel.assessment_status == "recommended"
    assert rel.row_multiplication_risk == "none"


def test_many_to_many_and_invalid_references_are_unsafe():
    manifests = {
        "a": _manifest("a", ["k"]),
        "b": _manifest("b", ["k"]),
    }
    summary = assess_relationships(
        relationship_records=[
            _rel("a", ["k"], "b", ["k"], rel_type="many_to_many"),
            _rel("a", ["missing_col"], "b", ["k"]),
            _rel("ghost", ["k"], "b", ["k"]),
        ],
        source_artifact="prepared_profile",
        all_table_manifests=manifests,
        planned_tables=["a", "b"],
    )
    assert summary.unsafe_count == 3
    by_parent = {(r.parent_table, tuple(r.parent_columns)): r for r in summary.relationships}
    assert by_parent[("a", ("k",))].row_multiplication_risk == "high"
    assert by_parent[("a", ("missing_col",))].references_valid is False
    assert by_parent[("ghost", ("k",))].in_planning_scope is False


def test_missing_parent_key_nulls_and_approximate_mode_downgrade_join_safety():
    manifests = {
        "p": _manifest("p", ["pk"]),
        "c1": _manifest("c1", ["fk"]),
        "c2": _manifest("c2", ["fk"]),
        "c3": _manifest("c3", ["fk"]),
    }
    summary = assess_relationships(
        relationship_records=[
            _rel("p", ["pk"], "c1", ["fk"], parent_candidate_key=False, parent_uniqueness=0.95),
            _rel("p", ["pk"], "c2", ["fk"], child_missing_ratio=0.15),
            _rel("p", ["pk"], "c3", ["fk"], measurement_mode="sampled"),
        ],
        source_artifact="prepared_profile",
        all_table_manifests=manifests,
        planned_tables=["p", "c1", "c2", "c3"],
    )
    assert summary.conditional_count == 3
    assert summary.recommended_count == 0


def test_uncertain_cardinality_and_out_of_scope_table_are_unassessed():
    manifests = {
        "in_scope": _manifest("in_scope", ["k"]),
        "other_in": _manifest("other_in", ["k"]),
        "excluded_t": _manifest("excluded_t", ["k"]),
    }
    summary = assess_relationships(
        relationship_records=[
            _rel("in_scope", ["k"], "other_in", ["k"], rel_type="unknown"),
            _rel("in_scope", ["k"], "excluded_t", ["k"], rel_type="one_to_many"),
        ],
        source_artifact="prepared_profile",
        all_table_manifests=manifests,
        planned_tables=["in_scope", "other_in"],
    )
    assert summary.unassessed_count == 2
    out_rel = next(r for r in summary.relationships if r.child_table == "excluded_t")
    assert out_rel.in_planning_scope is False
    assert out_rel.out_of_scope_tables == ["excluded_t"]
    assert out_rel.references_valid is True


def test_mismatched_composite_column_lengths_are_marked_unsafe():
    manifests = {
        "p": _manifest("p", ["k1", "k2"]),
        "c": _manifest("c", ["k1"]),
    }
    summary = assess_relationships(
        relationship_records=[_rel("p", ["k1", "k2"], "c", ["k1"])],
        source_artifact="prepared_profile",
        all_table_manifests=manifests,
        planned_tables=["p", "c"],
    )
    assert summary.unsafe_count == 1
    assert summary.relationships[0].references_valid is False


# ---------------------------------------------------------------------------
# Phase 2.1 Issue 2: Conservative one-to-one relationship validation
# ---------------------------------------------------------------------------


def test_one_to_one_missing_child_uniqueness_is_not_recommended():
    manifests = {
        "p": _manifest("p", ["k"]),
        "c": _manifest("c", ["k"]),
    }
    summary = assess_relationships(
        relationship_records=[
            _rel(
                "p",
                ["k"],
                "c",
                ["k"],
                rel_type="one_to_one",
                parent_uniqueness=1.0,
                child_uniqueness=None,
                child_coverage=1.0,
            )
        ],
        source_artifact="prepared_profile",
        all_table_manifests=manifests,
        planned_tables=["p", "c"],
    )
    rel = summary.relationships[0]
    assert rel.assessment_status == "conditional"
    assert rel.assessment_status != "recommended"
    assert "child-side uniqueness evidence is unavailable" in rel.rationale.lower()
    assert "cannot be confirmed as one-to-one" in rel.rationale.lower()
    assert any("not verified" in item.lower() for item in rel.grain_implications)


def test_one_to_one_child_duplicates_is_not_verified_one_to_one():
    manifests = {
        "p": _manifest("p", ["k"]),
        "c": _manifest("c", ["k"]),
    }
    summary = assess_relationships(
        relationship_records=[
            _rel(
                "p",
                ["k"],
                "c",
                ["k"],
                rel_type="one_to_one",
                parent_uniqueness=1.0,
                child_uniqueness=0.75,
            )
        ],
        source_artifact="prepared_profile",
        all_table_manifests=manifests,
        planned_tables=["p", "c"],
    )
    rel = summary.relationships[0]
    assert rel.assessment_status == "conditional"
    assert rel.row_multiplication_risk == "moderate"
    assert "repeated child keys" in rel.rationale.lower()
    assert any("not verified" in item.lower() for item in rel.grain_implications)


def test_one_to_one_missing_parent_uniqueness_is_not_recommended():
    manifests = {
        "p": _manifest("p", ["k"]),
        "c": _manifest("c", ["k"]),
    }
    summary = assess_relationships(
        relationship_records=[
            _rel(
                "p",
                ["k"],
                "c",
                ["k"],
                rel_type="one_to_one",
                parent_candidate_key=None,
                parent_uniqueness=None,
                child_uniqueness=1.0,
            )
        ],
        source_artifact="prepared_profile",
        all_table_manifests=manifests,
        planned_tables=["p", "c"],
    )
    rel = summary.relationships[0]
    assert rel.assessment_status == "conditional"
    assert "parent-side uniqueness evidence is unavailable" in rel.rationale.lower()
    assert "cannot be confirmed as one-to-one" in rel.rationale.lower()


def test_one_to_one_both_uniqueness_values_unavailable_is_unassessed():
    manifests = {
        "p": _manifest("p", ["k"]),
        "c": _manifest("c", ["k"]),
    }
    summary = assess_relationships(
        relationship_records=[
            _rel(
                "p",
                ["k"],
                "c",
                ["k"],
                rel_type="one_to_one",
                parent_candidate_key=None,
                parent_uniqueness=None,
                child_uniqueness=None,
            )
        ],
        source_artifact="prepared_profile",
        all_table_manifests=manifests,
        planned_tables=["p", "c"],
    )
    rel = summary.relationships[0]
    assert rel.assessment_status == "unassessed"
    assert rel.row_multiplication_risk == "unknown"
    assert "cannot be confirmed as one-to-one" in rel.rationale.lower()


def test_one_to_one_approximate_measurement_is_conditional():
    manifests = {
        "p": _manifest("p", ["k"]),
        "c": _manifest("c", ["k"]),
    }
    summary = assess_relationships(
        relationship_records=[
            _rel(
                "p",
                ["k"],
                "c",
                ["k"],
                rel_type="one_to_one",
                parent_uniqueness=1.0,
                child_uniqueness=1.0,
                measurement_mode="approximate",
            )
        ],
        source_artifact="prepared_profile",
        all_table_manifests=manifests,
        planned_tables=["p", "c"],
    )
    rel = summary.relationships[0]
    assert rel.assessment_status == "conditional"
    assert "non-exact measurement mode (approximate)" in rel.rationale.lower()
    assert any("not verified" in item.lower() for item in rel.grain_implications)


def test_composite_one_to_one_evaluates_tuple_uniqueness_holistically():
    manifests = {
        "p": _manifest("p", ["k1", "k2"]),
        "c": _manifest("c", ["k1", "k2"]),
    }
    summary = assess_relationships(
        relationship_records=[
            _rel(
                "p",
                ["k1", "k2"],
                "c",
                ["k1", "k2"],
                rel_type="one_to_one",
                parent_uniqueness=1.0,
                child_uniqueness=None,
            )
        ],
        source_artifact="prepared_profile",
        all_table_manifests=manifests,
        planned_tables=["p", "c"],
    )
    rel = summary.relationships[0]
    assert rel.relationship_kind == "composite"
    assert rel.assessment_status == "conditional"
    assert any("composite key tuple as a whole" in ev.lower() for ev in rel.supporting_evidence)


def test_one_to_one_missing_measurement_mode_none_is_not_recommended():
    manifests = {
        "p": _manifest("p", ["k"]),
        "c": _manifest("c", ["k"]),
    }
    summary = assess_relationships(
        relationship_records=[
            _rel(
                "p",
                ["k"],
                "c",
                ["k"],
                rel_type="one_to_one",
                parent_uniqueness=1.0,
                child_uniqueness=1.0,
                measurement_mode=None,
            )
        ],
        source_artifact="prepared_profile",
        all_table_manifests=manifests,
        planned_tables=["p", "c"],
    )
    rel = summary.relationships[0]
    assert rel.assessment_status == "conditional"
    assert rel.row_multiplication_risk == "unknown"
    assert "measurement mode is unavailable" in rel.rationale.lower()
    assert "cannot be confirmed as one-to-one" in rel.rationale.lower()
    assert any("not verified" in item.lower() for item in rel.grain_implications)


def test_one_to_one_omitted_measurement_mode_field_is_not_recommended():
    manifests = {
        "p": _manifest("p", ["k"]),
        "c": _manifest("c", ["k"]),
    }
    record = _rel(
        "p",
        ["k"],
        "c",
        ["k"],
        rel_type="one_to_one",
        parent_uniqueness=1.0,
        child_uniqueness=1.0,
        measurement_mode="exact",
    )
    record["measurement"].pop("measurement_mode")
    summary = assess_relationships(
        relationship_records=[record],
        source_artifact="prepared_profile",
        all_table_manifests=manifests,
        planned_tables=["p", "c"],
    )
    rel = summary.relationships[0]
    assert rel.assessment_status == "conditional"
    assert "measurement_mode" in rel.missing_evidence
    assert "measurement mode is unavailable" in rel.rationale.lower()
    assert any("not verified" in item.lower() for item in rel.grain_implications)


def test_one_to_one_sampled_measurement_mode_is_conditional():
    manifests = {
        "p": _manifest("p", ["k"]),
        "c": _manifest("c", ["k"]),
    }
    summary = assess_relationships(
        relationship_records=[
            _rel(
                "p",
                ["k"],
                "c",
                ["k"],
                rel_type="one_to_one",
                parent_uniqueness=1.0,
                child_uniqueness=1.0,
                measurement_mode="sampled",
            )
        ],
        source_artifact="prepared_profile",
        all_table_manifests=manifests,
        planned_tables=["p", "c"],
    )
    rel = summary.relationships[0]
    assert rel.assessment_status == "conditional"
    assert "non-exact measurement mode (sampled)" in rel.rationale.lower()


def test_one_to_many_exact_with_repeating_child_remains_recommended():
    manifests = {
        "p": _manifest("p", ["k"]),
        "c": _manifest("c", ["k"]),
    }
    summary = assess_relationships(
        relationship_records=[
            _rel(
                "p",
                ["k"],
                "c",
                ["k"],
                rel_type="one_to_many",
                parent_uniqueness=1.0,
                child_uniqueness=0.4,
                measurement_mode="exact",
            )
        ],
        source_artifact="prepared_profile",
        all_table_manifests=manifests,
        planned_tables=["p", "c"],
    )
    rel = summary.relationships[0]
    assert rel.assessment_status == "recommended"
    assert rel.row_multiplication_risk == "moderate"
    assert any("duplicated" in risk.lower() for risk in rel.aggregation_risks)
