"""Component 4: Deterministic analysis-eligibility engine.

Identifies eligible, conditional, and ineligible analytical operations from
table understandings, column-role classifications, and relationship assessments
without executing any statistical or business calculations.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from schemas.analysis_plan_schema import (
    AnalysisCandidate,
    AnalysisCandidatesSummary,
    AnalysisFamily,
    AnalysisPriority,
    ColumnRoleAssessment,
    EligibilityStatus,
    RelationshipPlanSummary,
    TableAnalysisPlan,
)


@dataclass(frozen=True)
class AnalysisEligibilityConfig:
    """Bounded, deterministic limits for candidate generation per table."""

    max_numeric_distribution_per_table: int = 25
    max_categorical_frequency_per_table: int = 25
    max_grouped_comparisons_per_table: int = 20
    max_temporal_trends_per_table: int = 15
    max_correlation_columns_per_candidate: int = 15
    max_text_exploration_per_table: int = 10
    max_geographic_per_table: int = 10
    max_ranking_candidates_per_table: int = 15
    max_anomaly_candidates_per_table: int = 15
    max_kpi_candidates_per_table: int = 10
    high_cardinality_dimension_threshold: int = 50
    high_missing_percentage_threshold: float = 30.0

    def __post_init__(self) -> None:
        int_fields = (
            "max_numeric_distribution_per_table",
            "max_categorical_frequency_per_table",
            "max_grouped_comparisons_per_table",
            "max_temporal_trends_per_table",
            "max_correlation_columns_per_candidate",
            "max_text_exploration_per_table",
            "max_geographic_per_table",
            "max_ranking_candidates_per_table",
            "max_anomaly_candidates_per_table",
            "max_kpi_candidates_per_table",
            "high_cardinality_dimension_threshold",
        )
        for field_name in int_fields:
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field_name} must be a positive integer")
        if (
            isinstance(self.high_missing_percentage_threshold, bool)
            or not isinstance(self.high_missing_percentage_threshold, (int, float))
            or not 0.0 < float(self.high_missing_percentage_threshold) <= 100.0
        ):
            raise ValueError("high_missing_percentage_threshold must be in (0.0, 100.0]")


_FAMILY_OWNERS: dict[AnalysisFamily, str] = {
    "numerical_distribution": "phase_3",
    "categorical_frequency": "phase_3",
    "grouped_measure_comparison": "phase_3",
    "correlation": "phase_3",
    "kpi_discovery_candidate": "phase_5",
    "temporal_trend": "phase_6",
    "ranking_candidate": "phase_6",
    "anomaly_candidate": "phase_6",
    "text_exploration": "future_text_analysis",
    "geographic_analysis": "future_geographic_analysis",
}

_PRIORITY_RANK: dict[AnalysisPriority, int] = {"high": 0, "medium": 1, "low": 2}
_STATUS_RANK: dict[EligibilityStatus, int] = {"eligible": 0, "conditional": 1, "ineligible": 2}


def _column_rank(col: ColumnRoleAssessment) -> tuple[float, float, int, str]:
    conf = col.confidence if col.confidence is not None else 0.0
    missing = col.missing_percentage if col.missing_percentage is not None else 100.0
    return (-conf, missing, col.position, col.column_name)


def _table_slug(table_name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in table_name.lower()).strip("_")
    return cleaned or "table"


def _make_ineligible(
    *,
    candidate_id: str,
    family: AnalysisFamily,
    table_name: str,
    reason: str,
    prerequisites: Sequence[str] = (),
    warnings: Sequence[str] = (),
) -> AnalysisCandidate:
    return AnalysisCandidate(
        candidate_id=candidate_id,
        analysis_family=family,
        table_scope=[table_name],
        required_columns={},
        eligibility_status="ineligible",
        execution_owner=_FAMILY_OWNERS[family],
        execution_priority="low",
        rationale=f"{family} is ineligible for table '{table_name}'.",
        supporting_evidence=[],
        prerequisites=list(prerequisites),
        limitations=[],
        warnings=list(warnings),
        invalidation_reasons=[reason],
    )


def _evaluate_column_conditions(
    col: ColumnRoleAssessment,
    config: AnalysisEligibilityConfig,
) -> tuple[list[str], list[str]]:
    limitations: list[str] = []
    warnings: list[str] = []
    if col.classification_status == "ambiguous":
        limitations.append(f"Column '{col.column_name}' has an ambiguous analytical role classification.")
    if col.confidence_level == "low":
        limitations.append(f"Column '{col.column_name}' has low role-classification confidence.")
    if col.missing_percentage is not None and col.missing_percentage >= config.high_missing_percentage_threshold:
        limitations.append(
            f"Column '{col.column_name}' has high missingness ({col.missing_percentage:.2f}%)."
        )
    elif col.missing_percentage is not None and col.missing_percentage > 0.0:
        warnings.append(
            f"Column '{col.column_name}' has {col.missing_percentage:.2f}% missing values."
        )
    if col.constant is True:
        limitations.append(f"Column '{col.column_name}' is constant (single distinct non-null value).")
    return limitations, warnings


def _dimension_conditions(
    dim: ColumnRoleAssessment,
    config: AnalysisEligibilityConfig,
) -> tuple[list[str], list[str]]:
    limitations, warnings = _evaluate_column_conditions(dim, config)
    if dim.unique_count is not None and dim.unique_count > config.high_cardinality_dimension_threshold:
        limitations.append(
            f"Dimension '{dim.column_name}' has high cardinality ({dim.unique_count} distinct values > "
            f"{config.high_cardinality_dimension_threshold})."
        )
    elif dim.unique_count is None:
        warnings.append(f"Cardinality metadata is unavailable for dimension '{dim.column_name}'.")
    return limitations, warnings


def assess_analysis_eligibility(
    *,
    tables: Sequence[TableAnalysisPlan],
    relationship_plan: RelationshipPlanSummary,
    config: AnalysisEligibilityConfig | None = None,
) -> AnalysisCandidatesSummary:
    """Determine eligible, conditional, and ineligible analytical operations."""
    cfg = config or AnalysisEligibilityConfig()
    candidates: list[AnalysisCandidate] = []
    bounded_families: list[str] = []

    rel_warnings_by_table: dict[str, list[str]] = {}
    for rel in relationship_plan.relationships:
        if rel.in_planning_scope and rel.row_multiplication_risk in {"moderate", "high"}:
            msg = (
                f"Relationship '{rel.relationship_id}' ({rel.parent_table} -> {rel.child_table}) "
                f"carries {rel.row_multiplication_risk} row-multiplication risk."
            )
            rel_warnings_by_table.setdefault(rel.parent_table, []).append(msg)
            rel_warnings_by_table.setdefault(rel.child_table, []).append(msg)

    for table in sorted(tables, key=lambda item: item.table_name):
        tname = table.table_name
        slug = _table_slug(tname)
        role_map = {col.column_name: col for col in table.column_roles}
        grain_unknown = table.understanding.grain.status != "supported_structural"
        rel_warnings = sorted(set(rel_warnings_by_table.get(tname, [])))

        if table.understanding.row_count == 0 or table.understanding.column_count == 0:
            for family in _FAMILY_OWNERS:
                candidates.append(
                    _make_ineligible(
                        candidate_id=f"cand_{family}_{slug}_000",
                        family=family,
                        table_name=tname,
                        reason="Prepared table has zero rows or zero columns.",
                    )
                )
            continue

        measures = sorted(
            (role_map[name] for name in table.suitable_measures if "identifier" not in role_map[name].roles),
            key=_column_rank,
        )
        # Keep grouping dimensions clean: prefer non-coordinate categorical/status/temporal dimensions.
        grouping_dims = sorted(
            (
                role_map[name]
                for name in table.suitable_dimensions
                if role_map[name].constant is not True
            ),
            key=_column_rank,
        )
        categorical_dims = sorted(
            (
                role_map[name]
                for name in dict.fromkeys([*table.suitable_dimensions, *table.status_columns])
                if "temporal" not in role_map[name].roles or role_map[name].primary_role in {"dimension", "status"}
            ),
            key=_column_rank,
        )
        temporals = sorted((role_map[name] for name in table.temporal_columns), key=_column_rank)
        texts = sorted((role_map[name] for name in table.text_columns), key=_column_rank)
        geos = sorted((role_map[name] for name in table.geographic_columns), key=_column_rank)

        # 1. Numerical distribution analysis (Phase 3)
        if not measures:
            candidates.append(
                _make_ineligible(
                    candidate_id=f"cand_numerical_distribution_{slug}_000",
                    family="numerical_distribution",
                    table_name=tname,
                    reason="No non-identifier numerical measure columns were identified.",
                    prerequisites=["At least one suitable numerical measure column."],
                )
            )
        else:
            selected_measures = measures[: cfg.max_numeric_distribution_per_table]
            if len(measures) > len(selected_measures):
                bounded_families.append(f"numerical_distribution:{tname}")
            for idx, col in enumerate(selected_measures, start=1):
                limitations, warnings = _evaluate_column_conditions(col, cfg)
                if col.constant is True:
                    candidates.append(
                        _make_ineligible(
                            candidate_id=f"cand_numerical_distribution_{slug}_{idx:03d}",
                            family="numerical_distribution",
                            table_name=tname,
                            reason=f"Column '{col.column_name}' is constant and has no distribution variation.",
                        )
                    )
                    continue
                status: EligibilityStatus = "conditional" if limitations else "eligible"
                priority: AnalysisPriority = "high" if status == "eligible" and col.confidence_level == "high" else "medium"
                candidates.append(
                    AnalysisCandidate(
                        candidate_id=f"cand_numerical_distribution_{slug}_{idx:03d}",
                        analysis_family="numerical_distribution",
                        table_scope=[tname],
                        required_columns={tname: [col.column_name]},
                        eligibility_status=status,
                        execution_owner=_FAMILY_OWNERS["numerical_distribution"],
                        execution_priority=priority,
                        rationale=(
                            f"Measure column '{col.column_name}' supports univariate numerical distribution profiling in Phase 3."
                        ),
                        supporting_evidence=list(col.supporting_evidence[:3]),
                        prerequisites=["Read prepared Parquet column via PreparedDataReader."],
                        limitations=limitations,
                        warnings=warnings,
                        invalidation_reasons=[],
                    )
                )

        # 2. Categorical frequency analysis (Phase 3)
        if not categorical_dims:
            candidates.append(
                _make_ineligible(
                    candidate_id=f"cand_categorical_frequency_{slug}_000",
                    family="categorical_frequency",
                    table_name=tname,
                    reason="No suitable categorical dimension or status columns were identified.",
                    prerequisites=["At least one suitable categorical dimension or status column."],
                )
            )
        else:
            selected_dims = categorical_dims[: cfg.max_categorical_frequency_per_table]
            if len(categorical_dims) > len(selected_dims):
                bounded_families.append(f"categorical_frequency:{tname}")
            for idx, col in enumerate(selected_dims, start=1):
                limitations, warnings = _dimension_conditions(col, cfg)
                status = "conditional" if limitations else "eligible"
                priority = "high" if status == "eligible" and col.confidence_level == "high" else "medium"
                candidates.append(
                    AnalysisCandidate(
                        candidate_id=f"cand_categorical_frequency_{slug}_{idx:03d}",
                        analysis_family="categorical_frequency",
                        table_scope=[tname],
                        required_columns={tname: [col.column_name]},
                        eligibility_status=status,
                        execution_owner=_FAMILY_OWNERS["categorical_frequency"],
                        execution_priority=priority,
                        rationale=(
                            f"Dimension/status column '{col.column_name}' supports frequency analysis in Phase 3."
                        ),
                        supporting_evidence=list(col.supporting_evidence[:3]),
                        prerequisites=["Read prepared Parquet column via PreparedDataReader."],
                        limitations=limitations,
                        warnings=warnings,
                        invalidation_reasons=[],
                    )
                )

        # 3. Grouped measure comparison (Phase 3)
        if not measures or not grouping_dims:
            reasons = []
            if not measures:
                reasons.append("no suitable numerical measures")
            if not grouping_dims:
                reasons.append("no suitable grouping dimensions")
            candidates.append(
                _make_ineligible(
                    candidate_id=f"cand_grouped_measure_comparison_{slug}_000",
                    family="grouped_measure_comparison",
                    table_name=tname,
                    reason=f"Cannot perform grouped measure comparison: {', '.join(reasons)}.",
                    prerequisites=["At least one suitable measure and one suitable dimension in the same table."],
                )
            )
        else:
            # Prefer non-temporal categorical/status dims first, keep bounded deterministically.
            non_temp_dims = [d for d in grouping_dims if "temporal" not in d.roles] or grouping_dims
            limit = cfg.max_grouped_comparisons_per_table
            emitted = 0
            total_possible = len(measures) * len(non_temp_dims)
            for meas in measures:
                if emitted >= limit:
                    break
                for dim in non_temp_dims:
                    if emitted >= limit:
                        break
                    if meas.column_name == dim.column_name:
                        continue
                    emitted += 1
                    m_lim, m_warn = _evaluate_column_conditions(meas, cfg)
                    d_lim, d_warn = _dimension_conditions(dim, cfg)
                    limitations = [*m_lim, *d_lim]
                    if grain_unknown:
                        limitations.append(
                            f"Table grain for '{tname}' is {table.understanding.grain.status}; grouped totals require grain verification."
                        )
                    warnings = [*m_warn, *d_warn, *rel_warnings[:2]]
                    status = "conditional" if limitations else "eligible"
                    priority = "high" if status == "eligible" else "medium"
                    candidates.append(
                        AnalysisCandidate(
                            candidate_id=f"cand_grouped_measure_comparison_{slug}_{emitted:03d}",
                            analysis_family="grouped_measure_comparison",
                            table_scope=[tname],
                            required_columns={tname: [meas.column_name, dim.column_name]},
                            eligibility_status=status,
                            execution_owner=_FAMILY_OWNERS["grouped_measure_comparison"],
                            execution_priority=priority,
                            rationale=(
                                f"Measure '{meas.column_name}' can be compared across dimension '{dim.column_name}' within '{tname}'."
                            ),
                            supporting_evidence=[
                                f"Measure role confidence: {meas.confidence_level}.",
                                f"Dimension role confidence: {dim.confidence_level}.",
                            ],
                            prerequisites=["Confirm appropriate aggregation rule for measure at table grain."],
                            limitations=list(dict.fromkeys(limitations)),
                            warnings=list(dict.fromkeys(warnings)),
                            invalidation_reasons=[],
                        )
                    )
            if emitted == 0:
                candidates.append(
                    _make_ineligible(
                        candidate_id=f"cand_grouped_measure_comparison_{slug}_000",
                        family="grouped_measure_comparison",
                        table_name=tname,
                        reason="No distinct measure-dimension column pair was available for grouped comparison.",
                        prerequisites=["At least one measure and a different grouping dimension in the same table."],
                    )
                )
            elif total_possible > limit:
                bounded_families.append(f"grouped_measure_comparison:{tname}")

        # 4. Temporal trend analysis (Phase 6)
        if not temporals or not measures:
            missing = []
            if not temporals:
                missing.append("no confirmed temporal column")
            if not measures:
                missing.append("no suitable numerical measure")
            candidates.append(
                _make_ineligible(
                    candidate_id=f"cand_temporal_trend_{slug}_000",
                    family="temporal_trend",
                    table_name=tname,
                    reason=f"Cannot perform temporal trend analysis: {', '.join(missing)}.",
                    prerequisites=["At least one valid temporal column and one numerical measure."],
                )
            )
        else:
            limit = cfg.max_temporal_trends_per_table
            emitted = 0
            total_possible = len(temporals) * len(measures)
            for temp_col in temporals:
                if emitted >= limit:
                    break
                for meas in measures:
                    if emitted >= limit:
                        break
                    emitted += 1
                    t_lim, t_warn = _evaluate_column_conditions(temp_col, cfg)
                    m_lim, m_warn = _evaluate_column_conditions(meas, cfg)
                    limitations = [*t_lim, *m_lim]
                    if temp_col.invalid_datetime_count is not None and temp_col.invalid_datetime_count > 0:
                        limitations.append(
                            f"Temporal column '{temp_col.column_name}' has {temp_col.invalid_datetime_count} invalid datetime value(s)."
                        )
                    if temp_col.confidence_level in {"medium", "low"}:
                        limitations.append(
                            f"Temporal column '{temp_col.column_name}' relies on non-native or tentative evidence."
                        )
                    status = "conditional" if limitations else "eligible"
                    priority = "high" if status == "eligible" else "medium"
                    candidates.append(
                        AnalysisCandidate(
                            candidate_id=f"cand_temporal_trend_{slug}_{emitted:03d}",
                            analysis_family="temporal_trend",
                            table_scope=[tname],
                            required_columns={tname: [temp_col.column_name, meas.column_name]},
                            eligibility_status=status,
                            execution_owner=_FAMILY_OWNERS["temporal_trend"],
                            execution_priority=priority,
                            rationale=(
                                f"Temporal column '{temp_col.column_name}' paired with measure '{meas.column_name}' supports trend analysis in Phase 6."
                            ),
                            supporting_evidence=[
                                f"Temporal physical/Arrow type: {temp_col.arrow_type or temp_col.physical_type}.",
                                f"Measure role confidence: {meas.confidence_level}.",
                            ],
                            prerequisites=["Verify time-span coverage and chosen aggregation granularity before trend reporting."],
                            limitations=list(dict.fromkeys(limitations)),
                            warnings=list(dict.fromkeys([*t_warn, *m_warn])),
                            invalidation_reasons=[],
                        )
                    )
            if total_possible > limit:
                bounded_families.append(f"temporal_trend:{tname}")

        # 5. Correlation analysis (Phase 3) — grouped bounded candidate set (avoids O(N^2) explosion)
        corr_measures = [m for m in measures if m.constant is not True]
        if len(corr_measures) < 2:
            candidates.append(
                _make_ineligible(
                    candidate_id=f"cand_correlation_{slug}_000",
                    family="correlation",
                    table_name=tname,
                    reason=(
                        f"Requires at least 2 non-constant, non-identifier numerical measures; found {len(corr_measures)}."
                    ),
                    prerequisites=["At least two suitable numerical measures excluding identifiers and codes."],
                )
            )
        else:
            selected_corr = corr_measures[: cfg.max_correlation_columns_per_candidate]
            if len(corr_measures) > len(selected_corr):
                bounded_families.append(f"correlation:{tname}")
            limitations = []
            warnings = []
            for col in selected_corr:
                c_lim, c_warn = _evaluate_column_conditions(col, cfg)
                limitations.extend(c_lim)
                warnings.extend(c_warn)
            if table.understanding.row_count < 10:
                limitations.append(
                    f"Low row count ({table.understanding.row_count}) reduces statistical reliability of correlations."
                )
            status = "conditional" if limitations else "eligible"
            candidates.append(
                AnalysisCandidate(
                    candidate_id=f"cand_correlation_{slug}_001",
                    analysis_family="correlation",
                    table_scope=[tname],
                    required_columns={tname: [col.column_name for col in selected_corr]},
                    eligibility_status=status,
                    execution_owner=_FAMILY_OWNERS["correlation"],
                    execution_priority="medium",
                    rationale=(
                        f"{len(selected_corr)} non-identifier measure column(s) qualify for pairwise correlation screening; "
                        "eligibility does not imply a meaningful relationship."
                    ),
                    supporting_evidence=[
                        "Identifiers, codes, and constant columns are excluded from correlation candidates."
                    ],
                    prerequisites=["Handle missing values and check distributions before interpreting correlation coefficients."],
                    limitations=list(dict.fromkeys(limitations)),
                    warnings=list(dict.fromkeys(warnings)),
                    invalidation_reasons=[],
                )
            )

        # 6. Text exploration (future capability)
        if not texts:
            candidates.append(
                _make_ineligible(
                    candidate_id=f"cand_text_exploration_{slug}_000",
                    family="text_exploration",
                    table_name=tname,
                    reason="No free-text columns were confirmed by prepared semantic profiling.",
                    prerequisites=["At least one column classified as text."],
                )
            )
        else:
            selected_texts = texts[: cfg.max_text_exploration_per_table]
            if len(texts) > len(selected_texts):
                bounded_families.append(f"text_exploration:{tname}")
            for idx, col in enumerate(selected_texts, start=1):
                limitations, warnings = _evaluate_column_conditions(col, cfg)
                status = "conditional" if limitations else "eligible"
                candidates.append(
                    AnalysisCandidate(
                        candidate_id=f"cand_text_exploration_{slug}_{idx:03d}",
                        analysis_family="text_exploration",
                        table_scope=[tname],
                        required_columns={tname: [col.column_name]},
                        eligibility_status=status,
                        execution_owner=_FAMILY_OWNERS["text_exploration"],
                        execution_priority="low",
                        rationale=(
                            f"Text column '{col.column_name}' supports future descriptive text exploration "
                            "(no sentiment, NLP, or embedding pipeline is scheduled in Phase 2)."
                        ),
                        supporting_evidence=list(col.supporting_evidence[:3]),
                        prerequisites=["Use a dedicated future text-profiling capability."],
                        limitations=limitations,
                        warnings=warnings,
                        invalidation_reasons=[],
                    )
                )

        # 7. Geographic analysis (future capability)
        if not geos:
            candidates.append(
                _make_ineligible(
                    candidate_id=f"cand_geographic_analysis_{slug}_000",
                    family="geographic_analysis",
                    table_name=tname,
                    reason="No columns had defensible geographic evidence.",
                    prerequisites=["Verified coordinate pair or reference-validated geographic column."],
                )
            )
        else:
            selected_geos = geos[: cfg.max_geographic_per_table]
            if len(geos) > len(selected_geos):
                bounded_families.append(f"geographic_analysis:{tname}")
            for idx, col in enumerate(selected_geos, start=1):
                limitations, warnings = _evaluate_column_conditions(col, cfg)
                if col.confidence_level != "high":
                    limitations.append(
                        f"Geographic role for '{col.column_name}' requires external reference validation."
                    )
                req_cols = [col.column_name]
                if measures and col.primary_role == "geographic":
                    req_cols.append(measures[0].column_name)
                status = "conditional" if limitations else "eligible"
                candidates.append(
                    AnalysisCandidate(
                        candidate_id=f"cand_geographic_analysis_{slug}_{idx:03d}",
                        analysis_family="geographic_analysis",
                        table_scope=[tname],
                        required_columns={tname: list(dict.fromkeys(req_cols))},
                        eligibility_status=status,
                        execution_owner=_FAMILY_OWNERS["geographic_analysis"],
                        execution_priority="low",
                        rationale=(
                            f"Column '{col.column_name}' is a geographic candidate for future spatial analysis."
                        ),
                        supporting_evidence=list(col.supporting_evidence[:3]),
                        prerequisites=["Validate location values against an external geographic reference dataset."],
                        limitations=list(dict.fromkeys(limitations)),
                        warnings=list(dict.fromkeys(warnings)),
                        invalidation_reasons=[],
                    )
                )

        # 8. Ranking analysis candidates (Phase 6)
        if not measures or not grouping_dims:
            candidates.append(
                _make_ineligible(
                    candidate_id=f"cand_ranking_candidate_{slug}_000",
                    family="ranking_candidate",
                    table_name=tname,
                    reason="Requires at least one suitable measure and one suitable categorical dimension.",
                    prerequisites=["At least one suitable measure and one suitable dimension in the same table."],
                )
            )
        else:
            non_temp_dims = [d for d in grouping_dims if "temporal" not in d.roles] or grouping_dims
            limit = cfg.max_ranking_candidates_per_table
            emitted = 0
            total_possible = len(measures) * len(non_temp_dims)
            for meas in measures:
                if emitted >= limit:
                    break
                for dim in non_temp_dims:
                    if emitted >= limit:
                        break
                    if meas.column_name == dim.column_name:
                        continue
                    emitted += 1
                    m_lim, m_warn = _evaluate_column_conditions(meas, cfg)
                    d_lim, d_warn = _dimension_conditions(dim, cfg)
                    limitations = [*m_lim, *d_lim]
                    if grain_unknown:
                        limitations.append(
                            f"Table grain for '{tname}' is {table.understanding.grain.status}; verify aggregation semantics before ranking."
                        )
                    status = "conditional" if limitations else "eligible"
                    candidates.append(
                        AnalysisCandidate(
                            candidate_id=f"cand_ranking_candidate_{slug}_{emitted:03d}",
                            analysis_family="ranking_candidate",
                            table_scope=[tname],
                            required_columns={tname: [meas.column_name, dim.column_name]},
                            eligibility_status=status,
                            execution_owner=_FAMILY_OWNERS["ranking_candidate"],
                            execution_priority="medium",
                            rationale=(
                                f"Measure '{meas.column_name}' grouped by '{dim.column_name}' is eligible for future ranking analysis in Phase 6."
                            ),
                            supporting_evidence=[
                                f"Measure confidence: {meas.confidence_level}.",
                                f"Dimension confidence: {dim.confidence_level}.",
                            ],
                            prerequisites=["Confirm additive or non-additive aggregation rule prior to ranking."],
                            limitations=list(dict.fromkeys(limitations)),
                            warnings=list(dict.fromkeys([*m_warn, *d_warn])),
                            invalidation_reasons=[],
                        )
                    )
            if emitted == 0:
                candidates.append(
                    _make_ineligible(
                        candidate_id=f"cand_ranking_candidate_{slug}_000",
                        family="ranking_candidate",
                        table_name=tname,
                        reason="No distinct measure-dimension column pair was available for ranking.",
                        prerequisites=["At least one measure and a different grouping dimension in the same table."],
                    )
                )
            elif total_possible > limit:
                bounded_families.append(f"ranking_candidate:{tname}")

        # 9. Basic anomaly-analysis candidates (Phase 6)
        anomaly_measures = [m for m in measures if m.constant is not True]
        if not anomaly_measures:
            candidates.append(
                _make_ineligible(
                    candidate_id=f"cand_anomaly_candidate_{slug}_000",
                    family="anomaly_candidate",
                    table_name=tname,
                    reason="No non-constant numerical measure columns are available for anomaly screening.",
                    prerequisites=["At least one variable non-identifier numerical measure column."],
                )
            )
        else:
            selected_anom = anomaly_measures[: cfg.max_anomaly_candidates_per_table]
            if len(anomaly_measures) > len(selected_anom):
                bounded_families.append(f"anomaly_candidate:{tname}")
            for idx, col in enumerate(selected_anom, start=1):
                limitations, warnings = _evaluate_column_conditions(col, cfg)
                if table.understanding.row_count < 20:
                    limitations.append(
                        f"Row count ({table.understanding.row_count}) is small for statistical anomaly screening."
                    )
                status = "conditional" if limitations else "eligible"
                candidates.append(
                    AnalysisCandidate(
                        candidate_id=f"cand_anomaly_candidate_{slug}_{idx:03d}",
                        analysis_family="anomaly_candidate",
                        table_scope=[tname],
                        required_columns={tname: [col.column_name]},
                        eligibility_status=status,
                        execution_owner=_FAMILY_OWNERS["anomaly_candidate"],
                        execution_priority="medium",
                        rationale=(
                            f"Measure column '{col.column_name}' is a candidate for future anomaly detection in Phase 6."
                        ),
                        supporting_evidence=list(col.supporting_evidence[:3]),
                        prerequisites=["Inspect distribution shape before selecting anomaly thresholds."],
                        limitations=list(dict.fromkeys(limitations)),
                        warnings=list(dict.fromkeys(warnings)),
                        invalidation_reasons=[],
                    )
                )

        # 10. KPI discovery candidates (Phase 5) — NO invented KPI names or formulas!
        if not measures:
            candidates.append(
                _make_ineligible(
                    candidate_id=f"cand_kpi_discovery_candidate_{slug}_000",
                    family="kpi_discovery_candidate",
                    table_name=tname,
                    reason="No suitable numerical measure columns were identified to ground KPI discovery.",
                    prerequisites=["At least one suitable non-identifier numerical measure column."],
                )
            )
        else:
            selected_kpi_measures = measures[: cfg.max_kpi_candidates_per_table]
            if len(measures) > len(selected_kpi_measures):
                bounded_families.append(f"kpi_discovery_candidate:{tname}")
            top_dims = [d.column_name for d in grouping_dims[:5] if d.column_name != selected_kpi_measures[0].column_name]
            for idx, meas in enumerate(selected_kpi_measures, start=1):
                m_lim, m_warn = _evaluate_column_conditions(meas, cfg)
                limitations = list(m_lim)
                if grain_unknown:
                    limitations.append(
                        f"Table grain for '{tname}' is {table.understanding.grain.status}; KPI aggregation must verify row identity to prevent double-counting."
                    )
                warnings = [*m_warn, *rel_warnings[:2]]
                req_cols = [meas.column_name, *[d for d in top_dims if d != meas.column_name]]
                status = "conditional" if limitations else "eligible"
                candidates.append(
                    AnalysisCandidate(
                        candidate_id=f"cand_kpi_discovery_candidate_{slug}_{idx:03d}",
                        analysis_family="kpi_discovery_candidate",
                        table_scope=[tname],
                        required_columns={tname: req_cols},
                        eligibility_status=status,
                        execution_owner=_FAMILY_OWNERS["kpi_discovery_candidate"],
                        execution_priority="medium" if status == "conditional" else "high",
                        rationale=(
                            f"Measure '{meas.column_name}' is structurally eligible as an input candidate for Phase 5 KPI discovery; "
                            "no business metric name or formula is assumed in Phase 2."
                        ),
                        supporting_evidence=[
                            f"Table grain status: {table.understanding.grain.status}.",
                            f"Measure role confidence: {meas.confidence_level}.",
                        ],
                        prerequisites=["Confirm business definition, units, and aggregation grain in Phase 5."],
                        limitations=list(dict.fromkeys(limitations)),
                        warnings=list(dict.fromkeys(warnings)),
                        invalidation_reasons=[],
                    )
                )

    candidates.sort(
        key=lambda cand: (
            _STATUS_RANK[cand.eligibility_status],
            _PRIORITY_RANK[cand.execution_priority],
            cand.execution_owner,
            cand.analysis_family,
            tuple(cand.table_scope),
            cand.candidate_id,
        )
    )
    counts = {"eligible": 0, "conditional": 0, "ineligible": 0}
    for cand in candidates:
        counts[cand.eligibility_status] += 1

    return AnalysisCandidatesSummary(
        total_candidates=len(candidates),
        eligible_count=counts["eligible"],
        conditional_count=counts["conditional"],
        ineligible_count=counts["ineligible"],
        bounded_families=sorted(set(bounded_families)),
        candidates=candidates,
    )
