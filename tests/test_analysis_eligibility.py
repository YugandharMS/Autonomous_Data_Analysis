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
    geographic_kind: str | None = None,
    geographic_range_valid: bool | None = None,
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
        geographic_kind=geographic_kind,  # type: ignore[arg-type]
        geographic_range_valid=geographic_range_valid,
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


# ---------------------------------------------------------------------------
# Phase 2.1 Issue 1: Collision-resistant deterministic candidate identifiers
# ---------------------------------------------------------------------------


def _simple_table(table_name: str) -> TableAnalysisPlan:
    return _table_plan(
        table_name,
        [
            _col(table_name, "pk", 0, ["identifier"], physical_type="str", unique_count=200),
            _col(table_name, "amount_a", 1, ["measure"], unique_count=150),
            _col(table_name, "amount_b", 2, ["measure"], unique_count=140),
            _col(table_name, "group_c", 3, ["dimension"], physical_type="str", unique_count=5),
        ],
    )


def test_candidate_ids_do_not_collide_for_hyphen_and_underscore_tables():
    t1 = _simple_table("sales-data")
    t2 = _simple_table("sales_data")
    summary = assess_analysis_eligibility(tables=[t1, t2], relationship_plan=_empty_rels())

    ids = [c.candidate_id for c in summary.candidates]
    assert len(ids) == len(set(ids))
    t1_cands = [c for c in summary.candidates if c.table_scope == ["sales-data"]]
    t2_cands = [c for c in summary.candidates if c.table_scope == ["sales_data"]]
    assert t1_cands and t2_cands
    assert {c.candidate_id for c in t1_cands}.isdisjoint({c.candidate_id for c in t2_cands})


def test_candidate_ids_do_not_collide_for_space_and_underscore_tables():
    t1 = _simple_table("sales data")
    t2 = _simple_table("sales_data")
    summary = assess_analysis_eligibility(tables=[t1, t2], relationship_plan=_empty_rels())

    ids = [c.candidate_id for c in summary.candidates]
    assert len(ids) == len(set(ids))
    assert summary.total_candidates == len(ids)


def test_multiple_candidates_same_table_receive_distinct_ids():
    table = _simple_table("metrics_tbl")
    summary = assess_analysis_eligibility(tables=[table], relationship_plan=_empty_rels())
    ids = [c.candidate_id for c in summary.candidates]
    assert len(ids) == len(set(ids))
    dist_ids = [c.candidate_id for c in summary.candidates if c.analysis_family == "numerical_distribution"]
    assert len(dist_ids) == 2
    assert len(set(dist_ids)) == 2


def test_candidate_ids_are_deterministic_across_repeated_calls():
    tables = [_simple_table("sales-data"), _simple_table("sales data"), _simple_table("sales_data")]
    first = assess_analysis_eligibility(tables=tables, relationship_plan=_empty_rels())
    second = assess_analysis_eligibility(tables=list(reversed(tables)), relationship_plan=_empty_rels())

    assert [c.candidate_id for c in first.candidates] == [c.candidate_id for c in second.candidates]
    assert first.model_dump(mode="json") == second.model_dump(mode="json")


def test_candidate_ids_handle_unicode_and_special_table_names():
    tables = [
        _simple_table("données-été 2026"),
        _simple_table("données_été_2026"),
        _simple_table("売上データ-A"),
        _simple_table("売上データ_A"),
    ]
    summary = assess_analysis_eligibility(tables=tables, relationship_plan=_empty_rels())
    ids = [c.candidate_id for c in summary.candidates]
    assert len(ids) == len(set(ids))
    assert all(isinstance(cid, str) and cid for cid in ids)


# ---------------------------------------------------------------------------
# Phase 2.1 Issue 3: Correct geographic analysis eligibility
# ---------------------------------------------------------------------------


def test_latitude_without_longitude_is_ineligible_for_coordinate_analysis():
    table = _table_plan(
        "lat_only",
        [
            _col("lat_only", "pk", 0, ["identifier"], physical_type="str", unique_count=200),
            _col(
                "lat_only",
                "latitude",
                1,
                ["geographic"],
                confidence=0.80,
                confidence_level="high",
                geographic_kind="latitude",
                geographic_range_valid=True,
            ),
            _col("lat_only", "transaction_amount", 2, ["measure"], unique_count=150),
        ],
    )
    summary = assess_analysis_eligibility(tables=[table], relationship_plan=_empty_rels())
    geo_cands = [c for c in summary.candidates if c.analysis_family == "geographic_analysis"]
    assert len(geo_cands) == 1
    assert geo_cands[0].eligibility_status == "ineligible"
    assert geo_cands[0].geographic_mode == "coordinate_pair"
    assert any("no longitude" in r.lower() for r in geo_cands[0].invalidation_reasons)


def test_longitude_without_latitude_is_ineligible_for_coordinate_analysis():
    table = _table_plan(
        "lon_only",
        [
            _col("lon_only", "pk", 0, ["identifier"], physical_type="str", unique_count=200),
            _col(
                "lon_only",
                "longitude",
                1,
                ["geographic"],
                confidence=0.80,
                confidence_level="high",
                geographic_kind="longitude",
                geographic_range_valid=True,
            ),
            _col("lon_only", "transaction_amount", 2, ["measure"], unique_count=150),
        ],
    )
    summary = assess_analysis_eligibility(tables=[table], relationship_plan=_empty_rels())
    geo_cands = [c for c in summary.candidates if c.analysis_family == "geographic_analysis"]
    assert len(geo_cands) == 1
    assert geo_cands[0].eligibility_status == "ineligible"
    assert geo_cands[0].geographic_mode == "coordinate_pair"
    assert any("no latitude" in r.lower() for r in geo_cands[0].invalidation_reasons)


def test_valid_coordinate_pair_produces_eligible_coordinate_candidate():
    table = _table_plan(
        "sites",
        [
            _col("sites", "pk", 0, ["identifier"], physical_type="str", unique_count=200),
            _col(
                "sites",
                "latitude",
                1,
                ["geographic"],
                confidence=0.80,
                confidence_level="high",
                geographic_kind="latitude",
                geographic_range_valid=True,
            ),
            _col(
                "sites",
                "longitude",
                2,
                ["geographic"],
                confidence=0.80,
                confidence_level="high",
                geographic_kind="longitude",
                geographic_range_valid=True,
            ),
            _col("sites", "reading", 3, ["measure"], unique_count=160),
        ],
    )
    summary = assess_analysis_eligibility(tables=[table], relationship_plan=_empty_rels())
    geo_cands = [c for c in summary.candidates if c.analysis_family == "geographic_analysis"]
    assert len(geo_cands) == 1
    cand = geo_cands[0]
    assert cand.geographic_mode == "coordinate_pair"
    assert cand.eligibility_status == "eligible"
    assert "latitude" in cand.required_columns["sites"]
    assert "longitude" in cand.required_columns["sites"]


def test_invalid_latitude_range_makes_coordinate_candidate_ineligible():
    table = _table_plan(
        "bad_lat",
        [
            _col("bad_lat", "pk", 0, ["identifier"], physical_type="str", unique_count=200),
            _col(
                "bad_lat",
                "latitude",
                1,
                ["geographic"],
                confidence=0.50,
                confidence_level="low",
                classification_status="ambiguous",
                geographic_kind="latitude",
                geographic_range_valid=False,
            ),
            _col(
                "bad_lat",
                "longitude",
                2,
                ["geographic"],
                confidence=0.80,
                confidence_level="high",
                geographic_kind="longitude",
                geographic_range_valid=True,
            ),
        ],
    )
    summary = assess_analysis_eligibility(tables=[table], relationship_plan=_empty_rels())
    geo_cands = [c for c in summary.candidates if c.analysis_family == "geographic_analysis"]
    assert len(geo_cands) == 1
    assert geo_cands[0].eligibility_status == "ineligible"
    assert geo_cands[0].geographic_mode == "coordinate_pair"
    assert any("latitude" in r.lower() and "[-90, 90]" in r for r in geo_cands[0].invalidation_reasons)


def test_invalid_longitude_range_makes_coordinate_candidate_ineligible():
    table = _table_plan(
        "bad_lon",
        [
            _col("bad_lon", "pk", 0, ["identifier"], physical_type="str", unique_count=200),
            _col(
                "bad_lon",
                "latitude",
                1,
                ["geographic"],
                confidence=0.80,
                confidence_level="high",
                geographic_kind="latitude",
                geographic_range_valid=True,
            ),
            _col(
                "bad_lon",
                "longitude",
                2,
                ["geographic"],
                confidence=0.50,
                confidence_level="low",
                classification_status="ambiguous",
                geographic_kind="longitude",
                geographic_range_valid=False,
            ),
        ],
    )
    summary = assess_analysis_eligibility(tables=[table], relationship_plan=_empty_rels())
    geo_cands = [c for c in summary.candidates if c.analysis_family == "geographic_analysis"]
    assert len(geo_cands) == 1
    assert geo_cands[0].eligibility_status == "ineligible"
    assert geo_cands[0].geographic_mode == "coordinate_pair"
    assert any("longitude" in r.lower() and "[-180, 180]" in r for r in geo_cands[0].invalidation_reasons)


def test_place_based_geographic_dimension_is_conditional_without_external_validation():
    table = _table_plan(
        "locations",
        [
            _col("locations", "pk", 0, ["identifier"], physical_type="str", unique_count=200),
            _col(
                "locations",
                "city",
                1,
                ["geographic", "dimension"],
                physical_type="str",
                confidence=0.80,
                confidence_level="high",
                geographic_kind="place_dimension",
            ),
            _col("locations", "metric", 2, ["measure"], unique_count=150),
        ],
    )
    summary = assess_analysis_eligibility(tables=[table], relationship_plan=_empty_rels())
    geo_cands = [c for c in summary.candidates if c.analysis_family == "geographic_analysis"]
    assert len(geo_cands) == 1
    cand = geo_cands[0]
    assert cand.geographic_mode == "place_based"
    assert cand.eligibility_status == "conditional"
    assert any("external geographic reference validation" in lim.lower() for lim in cand.limitations)


def test_ordinary_category_does_not_become_geographic_analysis():
    table = _table_plan(
        "catalog",
        [
            _col("catalog", "pk", 0, ["identifier"], physical_type="str", unique_count=200),
            _col("catalog", "product_category", 1, ["dimension"], physical_type="str", unique_count=12),
            _col("catalog", "unit_measure", 2, ["measure"], unique_count=120),
        ],
    )
    summary = assess_analysis_eligibility(tables=[table], relationship_plan=_empty_rels())
    geo_cands = [c for c in summary.candidates if c.analysis_family == "geographic_analysis"]
    assert len(geo_cands) == 1
    assert geo_cands[0].eligibility_status == "ineligible"
    assert geo_cands[0].geographic_mode is None


def test_no_cross_table_coordinate_pairing():
    table_a = _table_plan(
        "table_a",
        [
            _col("table_a", "pk", 0, ["identifier"], physical_type="str", unique_count=200),
            _col(
                "table_a",
                "latitude",
                1,
                ["geographic"],
                confidence=0.80,
                confidence_level="high",
                geographic_kind="latitude",
                geographic_range_valid=True,
            ),
        ],
    )
    table_b = _table_plan(
        "table_b",
        [
            _col("table_b", "pk", 0, ["identifier"], physical_type="str", unique_count=200),
            _col(
                "table_b",
                "longitude",
                1,
                ["geographic"],
                confidence=0.80,
                confidence_level="high",
                geographic_kind="longitude",
                geographic_range_valid=True,
            ),
        ],
    )
    summary = assess_analysis_eligibility(tables=[table_a, table_b], relationship_plan=_empty_rels())
    geo_cands = [c for c in summary.candidates if c.analysis_family == "geographic_analysis"]
    assert len(geo_cands) == 2
    assert all(c.eligibility_status == "ineligible" for c in geo_cands)
    assert all(len(c.table_scope) == 1 for c in geo_cands)


def test_geographic_eligibility_is_deterministic():
    table = _table_plan(
        "geo_det",
        [
            _col("geo_det", "pk", 0, ["identifier"], physical_type="str", unique_count=200),
            _col(
                "geo_det",
                "latitude",
                1,
                ["geographic"],
                confidence=0.80,
                confidence_level="high",
                geographic_kind="latitude",
                geographic_range_valid=True,
            ),
            _col(
                "geo_det",
                "longitude",
                2,
                ["geographic"],
                confidence=0.80,
                confidence_level="high",
                geographic_kind="longitude",
                geographic_range_valid=True,
            ),
            _col(
                "geo_det",
                "country",
                3,
                ["geographic", "dimension"],
                physical_type="str",
                confidence=0.65,
                confidence_level="medium",
                geographic_kind="place_dimension",
            ),
            _col("geo_det", "value_num", 4, ["measure"], unique_count=150),
        ],
    )
    first = assess_analysis_eligibility(tables=[table], relationship_plan=_empty_rels())
    second = assess_analysis_eligibility(tables=[table], relationship_plan=_empty_rels())
    assert first.model_dump(mode="json") == second.model_dump(mode="json")
