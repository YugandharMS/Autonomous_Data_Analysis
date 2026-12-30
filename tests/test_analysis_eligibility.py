"""Synthetic unit tests for Phase 2 Component 4: analysis-eligibility engine."""

from __future__ import annotations

from analytics.analysis_eligibility import (
    AnalysisEligibilityConfig,
    assess_analysis_eligibility,
)
from schemas.analysis_plan_schema import (
    CandidateKeySummary,
    ColumnRoleAssessment,
    GrainAssessment,
    RelationshipPlanSummary,
    TableAnalysisPlan,
    TableUnderstanding,
)


def _col(
    table_name: str,
    name: str,
    position: int,
    roles: list[str],
    *,
    physical_type: str = "float64",
    confidence: float = 0.88,
    confidence_level: str = "high",
    classification_status: str = "assigned",
    missing_percentage: float = 0.0,
    unique_count: int = 10,
    constant: bool = False,
    invalid_datetime_count: int = 0,
) -> ColumnRoleAssessment:
    return ColumnRoleAssessment(
        table_name=table_name,
        column_name=name,
        position=position,
        physical_type=physical_type,
        primary_role=roles[0],  # type: ignore[arg-type]
        roles=roles,  # type: ignore[arg-type]
        classification_status=classification_status,  # type: ignore[arg-type]
        confidence=confidence,
        confidence_level=confidence_level,  # type: ignore[arg-type]
        missing_percentage=missing_percentage,
        unique_count=unique_count,
        constant=constant,
        invalid_datetime_count=invalid_datetime_count,
    )


def _table_plan(
    table_name: str,
    columns: list[ColumnRoleAssessment],
    *,
    row_count: int = 200,
    grain_status: str = "supported_structural",
) -> TableAnalysisPlan:
    keys = (
        [
            CandidateKeySummary(
                column_names=[columns[0].column_name],
                column_positions=[0],
                key_type="single",
                classification="confirmed_candidate_key",
                confidence=1.0,
                exact_verification=True,
            )
        ]
        if grain_status == "supported_structural" and columns
        else []
    )
    understanding = TableUnderstanding(
        table_name=table_name,
        row_count=row_count,
        column_count=len(columns),
        ordered_columns=[c.column_name for c in columns],
        readiness="ready" if row_count > 0 else "empty",
        candidate_keys=keys,
        grain=GrainAssessment(
            status=grain_status,  # type: ignore[arg-type]
            structural_identity_keys=keys,
            confidence=0.9 if keys else None,
            confidence_level="high" if keys else "unknown",
        ),
    )
    return TableAnalysisPlan(
        table_name=table_name,
        understanding=understanding,
        column_roles=columns,
        suitable_measures=[c.column_name for c in columns if "measure" in c.roles],
        suitable_dimensions=[c.column_name for c in columns if "dimension" in c.roles],
        identifier_columns=[c.column_name for c in columns if "identifier" in c.roles],
        temporal_columns=[c.column_name for c in columns if "temporal" in c.roles],
        status_columns=[c.column_name for c in columns if "status" in c.roles],
        text_columns=[c.column_name for c in columns if "text" in c.roles],
        geographic_columns=[c.column_name for c in columns if "geographic" in c.roles],
        unknown_columns=[c.column_name for c in columns if "unknown" in c.roles],
    )


def _empty_rels() -> RelationshipPlanSummary:
    return RelationshipPlanSummary(
        total_evaluated=0,
        recommended_count=0,
        conditional_count=0,
        unsafe_count=0,
        unassessed_count=0,
        relationships=[],
    )


def test_full_table_identifies_all_eligible_families_without_inventing_kpis():
    table = _table_plan(
        "observations",
        [
            _col("observations", "obs_key", 0, ["identifier"], physical_type="int64", unique_count=200),
            _col("observations", "metric_x", 1, ["measure"], unique_count=180),
            _col("observations", "metric_y", 2, ["measure"], unique_count=170),
            _col("observations", "group_lbl", 3, ["dimension"], physical_type="str", unique_count=6),
            _col("observations", "event_ts", 4, ["temporal", "dimension"], physical_type="datetime64[ns]", unique_count=50),
            _col("observations", "comment_txt", 5, ["text"], physical_type="str", unique_count=190),
            _col("observations", "region_name", 6, ["geographic", "dimension"], physical_type="str", unique_count=10, confidence=0.65, confidence_level="medium"),
        ],
    )
    summary = assess_analysis_eligibility(tables=[table], relationship_plan=_empty_rels())
    by_family: dict[str, list] = {}
    for cand in summary.candidates:
        by_family.setdefault(cand.analysis_family, []).append(cand)

    assert any(c.eligibility_status == "eligible" for c in by_family["numerical_distribution"])
    assert any(c.eligibility_status == "eligible" for c in by_family["categorical_frequency"])
    assert any(c.eligibility_status == "eligible" for c in by_family["grouped_measure_comparison"])
    assert any(c.eligibility_status == "eligible" for c in by_family["temporal_trend"])
    assert any(c.eligibility_status == "eligible" for c in by_family["text_exploration"])
    assert any(c.eligibility_status == "eligible" for c in by_family["ranking_candidate"])
    assert any(c.eligibility_status == "eligible" for c in by_family["anomaly_candidate"])
    assert any(c.eligibility_status == "eligible" for c in by_family["kpi_discovery_candidate"])

    # Correlation includes ONLY the two measures, never the integer identifier.
    corr = by_family["correlation"][0]
    assert corr.eligibility_status == "eligible"
    assert corr.required_columns["observations"] == ["metric_x", "metric_y"]
    assert "obs_key" not in corr.required_columns["observations"]

    # Geographic medium confidence requires validation -> conditional.
    assert by_family["geographic_analysis"][0].eligibility_status == "conditional"

    # Execution owner boundaries match architecture.
    assert by_family["numerical_distribution"][0].execution_owner == "phase_3"
    assert by_family["kpi_discovery_candidate"][0].execution_owner == "phase_5"
    assert by_family["temporal_trend"][0].execution_owner == "phase_6"
    assert by_family["ranking_candidate"][0].execution_owner == "phase_6"
    assert by_family["anomaly_candidate"][0].execution_owner == "phase_6"


def test_missing_temporal_and_single_measure_mark_families_ineligible():
    table = _table_plan(
        "compact",
        [
            _col("compact", "id_val", 0, ["identifier"], physical_type="int64", unique_count=200),
            _col("compact", "only_num", 1, ["measure"], unique_count=150),
        ],
    )
    summary = assess_analysis_eligibility(tables=[table], relationship_plan=_empty_rels())
    statuses = {c.analysis_family: c.eligibility_status for c in summary.candidates}
    assert statuses["temporal_trend"] == "ineligible"
    assert statuses["correlation"] == "ineligible"
    assert statuses["grouped_measure_comparison"] == "ineligible"
    assert statuses["ranking_candidate"] == "ineligible"
    assert statuses["text_exploration"] == "ineligible"
    assert statuses["geographic_analysis"] == "ineligible"
    assert statuses["numerical_distribution"] == "eligible"


def test_high_cardinality_dimension_and_missingness_mark_conditional():
    table = _table_plan(
        "noisy",
        [
            _col("noisy", "pk", 0, ["identifier"], physical_type="str", unique_count=200),
            _col("noisy", "num_a", 1, ["measure"], missing_percentage=45.0, unique_count=100),
            _col("noisy", "many_cats", 2, ["dimension"], physical_type="str", unique_count=120),
        ],
    )
    summary = assess_analysis_eligibility(tables=[table], relationship_plan=_empty_rels())
    dist = next(c for c in summary.candidates if c.analysis_family == "numerical_distribution")
    cat = next(c for c in summary.candidates if c.analysis_family == "categorical_frequency")
    assert dist.eligibility_status == "conditional"
    assert any("missingness" in lim for lim in dist.limitations)
    assert cat.eligibility_status == "conditional"
    assert any("high cardinality" in lim for lim in cat.limitations)


def test_candidate_generation_is_bounded_and_recorded():
    cols = [_col("wide", "pk", 0, ["identifier"], physical_type="str", unique_count=200)]
    cols.extend(_col("wide", f"m_{i}", i, ["measure"], unique_count=100) for i in range(1, 10))
    table = _table_plan("wide", cols)
    cfg = AnalysisEligibilityConfig(
        max_numeric_distribution_per_table=3,
        max_correlation_columns_per_candidate=4,
    )
    summary = assess_analysis_eligibility(
        tables=[table],
        relationship_plan=_empty_rels(),
        config=cfg,
    )
    dist_count = sum(1 for c in summary.candidates if c.analysis_family == "numerical_distribution")
    assert dist_count == 3
    assert "numerical_distribution:wide" in summary.bounded_families
    assert "correlation:wide" in summary.bounded_families
