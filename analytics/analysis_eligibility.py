"""Component 4: Deterministic analysis-eligibility engine.

Identifies eligible, conditional, and ineligible analytical operations from
table understandings, column-role classifications, and relationship assessments
without executing any statistical or business calculations.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from schemas.analysis_plan_schema import (
    AnalysisCandidate,
    AnalysisCandidatesSummary,
    AnalysisFamily,
    AnalysisPriority,
    ColumnRoleAssessment,
    EligibilityStatus,
    GeographicAnalysisMode,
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
    """Return a readable ASCII alphanumeric slug for human-friendly IDs."""
    chars: list[str] = []
    last_sep = False
    for ch in table_name.lower():
        if ch.isascii() and ch.isalnum():
            chars.append(ch)
            last_sep = False
        elif not last_sep:
            chars.append("_")
            last_sep = True
    cleaned = "".join(chars).strip("_")
    return cleaned or "table"


def _candidate_id(
    family: AnalysisFamily,
    table_name: str,
    *,
    columns: Sequence[str] = (),
    qualifier: str = "candidate",
) -> str:
    """Build a deterministic, collision-resistant candidate ID using SHA-256."""
    slug = _table_slug(table_name)
    table_digest = hashlib.sha256(table_name.encode("utf-8")).hexdigest()[:16]
    identity_payload = json.dumps(
        {
            "family": family,
            "table": table_name,
            "columns": sorted(columns),
            "qualifier": qualifier,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    item_digest = hashlib.sha256(identity_payload.encode("utf-8")).hexdigest()[:16]
    return f"cand__{family}__{slug}__{table_digest}__{item_digest}"


_LAT_SUFFIX_RE = re.compile(r"^(?P<stem>.+?)[_\W]+(?:lat|latitude)$", re.IGNORECASE)
_LON_SUFFIX_RE = re.compile(r"^(?P<stem>.+?)[_\W]+(?:lon|lng|long|longitude)$", re.IGNORECASE)
_BARE_LAT_RE = re.compile(r"^(?:lat|latitude)$", re.IGNORECASE)
_BARE_LON_RE = re.compile(r"^(?:lon|lng|long|longitude)$", re.IGNORECASE)


def _normalize_stem(raw_stem: str) -> str:
    return re.sub(r"[_\W]+", "_", raw_stem.strip().lower()).strip("_")


def _coordinate_stem(column_name: str, kind: Literal["latitude", "longitude"]) -> str | None:
    """Extract normalized location stem from a coordinate column name, if unambiguous."""
    stripped = column_name.strip()
    if kind == "latitude":
        if _BARE_LAT_RE.fullmatch(stripped):
            return ""
        match = _LAT_SUFFIX_RE.fullmatch(stripped)
    else:
        if _BARE_LON_RE.fullmatch(stripped):
            return ""
        match = _LON_SUFFIX_RE.fullmatch(stripped)
    if match is None:
        return None
    normalized = _normalize_stem(match.group("stem"))
    return normalized if normalized else None


def _match_coordinate_pairs(
    lat_cols: Sequence[ColumnRoleAssessment],
    lon_cols: Sequence[ColumnRoleAssessment],
) -> tuple[
    list[tuple[ColumnRoleAssessment, ColumnRoleAssessment]],
    list[ColumnRoleAssessment],
    list[ColumnRoleAssessment],
    list[ColumnRoleAssessment],
    list[ColumnRoleAssessment],
]:
    """Deterministically pair same-table latitude/longitude columns without positional guessing."""
    if len(lat_cols) == 1 and len(lon_cols) == 1:
        return [(lat_cols[0], lon_cols[0])], [], [], [], []

    lat_by_stem: dict[str, list[ColumnRoleAssessment]] = {}
    for col in sorted(lat_cols, key=lambda c: c.column_name):
        stem = _coordinate_stem(col.column_name, "latitude")
        if stem is not None:
            lat_by_stem.setdefault(stem, []).append(col)

    lon_by_stem: dict[str, list[ColumnRoleAssessment]] = {}
    for col in sorted(lon_cols, key=lambda c: c.column_name):
        stem = _coordinate_stem(col.column_name, "longitude")
        if stem is not None:
            lon_by_stem.setdefault(stem, []).append(col)

    paired: list[tuple[ColumnRoleAssessment, ColumnRoleAssessment]] = []
    ambiguous_lat: list[ColumnRoleAssessment] = []
    ambiguous_lon: list[ColumnRoleAssessment] = []
    matched_lat_names: set[str] = set()
    matched_lon_names: set[str] = set()

    common_stems = sorted(set(lat_by_stem) & set(lon_by_stem))
    for stem in common_stems:
        lats = lat_by_stem[stem]
        lons = lon_by_stem[stem]
        if len(lats) == 1 and len(lons) == 1:
            paired.append((lats[0], lons[0]))
            matched_lat_names.add(lats[0].column_name)
            matched_lon_names.add(lons[0].column_name)
        else:
            ambiguous_lat.extend(lats)
            ambiguous_lon.extend(lons)
            matched_lat_names.update(c.column_name for c in lats)
            matched_lon_names.update(c.column_name for c in lons)

    remaining_lat = sorted(
        (c for c in lat_cols if c.column_name not in matched_lat_names),
        key=lambda c: c.column_name,
    )
    remaining_lon = sorted(
        (c for c in lon_cols if c.column_name not in matched_lon_names),
        key=lambda c: c.column_name,
    )

    unmatched_lat: list[ColumnRoleAssessment] = []
    unmatched_lon: list[ColumnRoleAssessment] = []
    if remaining_lat and remaining_lon:
        # Never pair unresolved multiple coordinates by sorted list position.
        ambiguous_lat.extend(remaining_lat)
        ambiguous_lon.extend(remaining_lon)
    else:
        unmatched_lat = remaining_lat
        unmatched_lon = remaining_lon

    paired.sort(key=lambda pair: (pair[0].column_name, pair[1].column_name))
    ambiguous_lat.sort(key=lambda c: c.column_name)
    ambiguous_lon.sort(key=lambda c: c.column_name)
    return paired, unmatched_lat, unmatched_lon, ambiguous_lat, ambiguous_lon


def _make_ineligible(
    *,
    candidate_id: str,
    family: AnalysisFamily,
    table_name: str,
    reason: str,
    required_columns: dict[str, list[str]] | None = None,
    prerequisites: Sequence[str] = (),
    warnings: Sequence[str] = (),
    geographic_mode: GeographicAnalysisMode | None = None,
) -> AnalysisCandidate:
    return AnalysisCandidate(
        candidate_id=candidate_id,
        analysis_family=family,
        table_scope=[table_name],
        required_columns=required_columns if required_columns is not None else {},
        eligibility_status="ineligible",
        execution_owner=_FAMILY_OWNERS[family],
        execution_priority="low",
        rationale=f"{family} is ineligible for table '{table_name}'.",
        supporting_evidence=[],
        prerequisites=list(prerequisites),
        limitations=[],
        warnings=list(warnings),
        invalidation_reasons=[reason],
        geographic_mode=geographic_mode,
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
        role_map = {col.column_name: col for col in table.column_roles}
        grain_unknown = table.understanding.grain.status != "supported_structural"
        rel_warnings = sorted(set(rel_warnings_by_table.get(tname, [])))

        if table.understanding.row_count == 0 or table.understanding.column_count == 0:
            for family in _FAMILY_OWNERS:
                candidates.append(
                    _make_ineligible(
                        candidate_id=_candidate_id(family, tname, qualifier="empty_table"),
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
                    candidate_id=_candidate_id("numerical_distribution", tname, qualifier="ineligible"),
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
            for col in selected_measures:
                limitations, warnings = _evaluate_column_conditions(col, cfg)
                if col.constant is True:
                    candidates.append(
                        _make_ineligible(
                            candidate_id=_candidate_id(
                                "numerical_distribution",
                                tname,
                                columns=(col.column_name,),
                                qualifier="ineligible_constant",
                            ),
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
                        candidate_id=_candidate_id(
                            "numerical_distribution",
                            tname,
                            columns=(col.column_name,),
                        ),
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
                    candidate_id=_candidate_id("categorical_frequency", tname, qualifier="ineligible"),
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
            for col in selected_dims:
                limitations, warnings = _dimension_conditions(col, cfg)
                status = "conditional" if limitations else "eligible"
                priority = "high" if status == "eligible" and col.confidence_level == "high" else "medium"
                candidates.append(
                    AnalysisCandidate(
                        candidate_id=_candidate_id(
                            "categorical_frequency",
                            tname,
                            columns=(col.column_name,),
                        ),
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
                    candidate_id=_candidate_id("grouped_measure_comparison", tname, qualifier="ineligible"),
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
                            candidate_id=_candidate_id(
                                "grouped_measure_comparison",
                                tname,
                                columns=(meas.column_name, dim.column_name),
                            ),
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
                        candidate_id=_candidate_id("grouped_measure_comparison", tname, qualifier="ineligible_pair"),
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
                    candidate_id=_candidate_id("temporal_trend", tname, qualifier="ineligible"),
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
                            candidate_id=_candidate_id(
                                "temporal_trend",
                                tname,
                                columns=(temp_col.column_name, meas.column_name),
                            ),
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
                    candidate_id=_candidate_id("correlation", tname, qualifier="ineligible"),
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
            corr_col_names = [col.column_name for col in selected_corr]
            candidates.append(
                AnalysisCandidate(
                    candidate_id=_candidate_id(
                        "correlation",
                        tname,
                        columns=corr_col_names,
                    ),
                    analysis_family="correlation",
                    table_scope=[tname],
                    required_columns={tname: corr_col_names},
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
                    candidate_id=_candidate_id("text_exploration", tname, qualifier="ineligible"),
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
            for col in selected_texts:
                limitations, warnings = _evaluate_column_conditions(col, cfg)
                status = "conditional" if limitations else "eligible"
                candidates.append(
                    AnalysisCandidate(
                        candidate_id=_candidate_id(
                            "text_exploration",
                            tname,
                            columns=(col.column_name,),
                        ),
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
        # Keep coordinate-based pairs strictly distinct from place-based dimensions
        # and evaluate coordinate pairing strictly within the same table.
        if not geos:
            candidates.append(
                _make_ineligible(
                    candidate_id=_candidate_id("geographic_analysis", tname, qualifier="ineligible"),
                    family="geographic_analysis",
                    table_name=tname,
                    reason="No columns had defensible geographic evidence.",
                    prerequisites=["Valid same-table latitude/longitude coordinate pair or geographic place dimension."],
                )
            )
        else:
            lat_cols = [col for col in geos if col.geographic_kind == "latitude"]
            lon_cols = [col for col in geos if col.geographic_kind == "longitude"]
            place_cols = [
                col for col in geos
                if col.geographic_kind not in {"latitude", "longitude"}
            ]
            geo_emitted = 0
            geo_limit = cfg.max_geographic_per_table

            # 7a. Coordinate-based geographic candidates (within the same table only).
            if lat_cols and not lon_cols:
                candidates.append(
                    _make_ineligible(
                        candidate_id=_candidate_id(
                            "geographic_analysis",
                            tname,
                            columns=tuple(c.column_name for c in lat_cols),
                            qualifier="coordinate_missing_longitude",
                        ),
                        family="geographic_analysis",
                        table_name=tname,
                        required_columns={tname: [c.column_name for c in lat_cols]},
                        reason=(
                            f"Latitude column(s) ({', '.join(c.column_name for c in lat_cols)}) present in '{tname}', "
                            "but no longitude column was identified in the same table."
                        ),
                        prerequisites=["Matching latitude and longitude columns within the same prepared table."],
                        geographic_mode="coordinate_pair",
                    )
                )
            elif lon_cols and not lat_cols:
                candidates.append(
                    _make_ineligible(
                        candidate_id=_candidate_id(
                            "geographic_analysis",
                            tname,
                            columns=tuple(c.column_name for c in lon_cols),
                            qualifier="coordinate_missing_latitude",
                        ),
                        family="geographic_analysis",
                        table_name=tname,
                        required_columns={tname: [c.column_name for c in lon_cols]},
                        reason=(
                            f"Longitude column(s) ({', '.join(c.column_name for c in lon_cols)}) present in '{tname}', "
                            "but no latitude column was identified in the same table."
                        ),
                        prerequisites=["Matching latitude and longitude columns within the same prepared table."],
                        geographic_mode="coordinate_pair",
                    )
                )
            elif lat_cols and lon_cols:
                # Match ALL pairs deterministically before applying candidate bounds.
                paired_coords, unmatched_lat, unmatched_lon, ambiguous_lat, ambiguous_lon = (
                    _match_coordinate_pairs(lat_cols, lon_cols)
                )
                if len(paired_coords) > geo_limit:
                    bounded_families.append(f"geographic_analysis:{tname}")
                for lat, lon in paired_coords[:geo_limit]:
                    geo_emitted += 1
                    pair_cols = [lat.column_name, lon.column_name]
                    invalid_reasons: list[str] = []
                    if lat.geographic_range_valid is False:
                        invalid_reasons.append(
                            f"Latitude column '{lat.column_name}' has values outside valid range [-90, 90]."
                        )
                    if lon.geographic_range_valid is False:
                        invalid_reasons.append(
                            f"Longitude column '{lon.column_name}' has values outside valid range [-180, 180]."
                        )
                    if invalid_reasons:
                        candidates.append(
                            AnalysisCandidate(
                                candidate_id=_candidate_id(
                                    "geographic_analysis",
                                    tname,
                                    columns=tuple(pair_cols),
                                    qualifier="coordinate_invalid_range",
                                ),
                                analysis_family="geographic_analysis",
                                table_scope=[tname],
                                required_columns={tname: pair_cols},
                                eligibility_status="ineligible",
                                execution_owner=_FAMILY_OWNERS["geographic_analysis"],
                                execution_priority="low",
                                rationale=(
                                    f"Coordinate pair ({lat.column_name}, {lon.column_name}) in '{tname}' "
                                    "failed coordinate-range validation."
                                ),
                                supporting_evidence=[],
                                prerequisites=["Valid latitude values in [-90, 90] and longitude values in [-180, 180]."],
                                limitations=[],
                                warnings=[],
                                invalidation_reasons=invalid_reasons,
                                geographic_mode="coordinate_pair",
                            )
                        )
                        continue

                    lat_lim, lat_warn = _evaluate_column_conditions(lat, cfg)
                    lon_lim, lon_warn = _evaluate_column_conditions(lon, cfg)
                    limitations = [*lat_lim, *lon_lim]
                    if lat.geographic_range_valid is None:
                        limitations.append(
                            f"Latitude column '{lat.column_name}' range could not be verified within [-90, 90] from metadata."
                        )
                    if lon.geographic_range_valid is None:
                        limitations.append(
                            f"Longitude column '{lon.column_name}' range could not be verified within [-180, 180] from metadata."
                        )
                    req_cols = list(pair_cols)
                    if measures:
                        req_cols.append(measures[0].column_name)
                    else:
                        limitations.append(
                            "No suitable numerical measure is available; coordinate analysis is limited to spatial point plotting."
                        )
                    status = "conditional" if limitations else "eligible"
                    candidates.append(
                        AnalysisCandidate(
                            candidate_id=_candidate_id(
                                "geographic_analysis",
                                tname,
                                columns=tuple(req_cols),
                                qualifier="coordinate_pair",
                            ),
                            analysis_family="geographic_analysis",
                            table_scope=[tname],
                            required_columns={tname: req_cols},
                            eligibility_status=status,
                            execution_owner=_FAMILY_OWNERS["geographic_analysis"],
                            execution_priority="medium" if status == "eligible" else "low",
                            rationale=(
                                f"Same-table coordinate pair ({lat.column_name}, {lon.column_name}) in '{tname}' "
                                "supports coordinate-based spatial analysis."
                            ),
                            supporting_evidence=list(
                                dict.fromkeys([*lat.supporting_evidence[:2], *lon.supporting_evidence[:2]])
                            ),
                            prerequisites=["Verify coordinate reference system (e.g., WGS84) before spatial plotting or distance analysis."],
                            limitations=list(dict.fromkeys(limitations)),
                            warnings=list(dict.fromkeys([*lat_warn, *lon_warn])),
                            invalidation_reasons=[],
                            geographic_mode="coordinate_pair",
                        )
                    )

                if ambiguous_lat or ambiguous_lon:
                    amb_cols = sorted(
                        {*(c.column_name for c in ambiguous_lat), *(c.column_name for c in ambiguous_lon)}
                    )
                    candidates.append(
                        _make_ineligible(
                            candidate_id=_candidate_id(
                                "geographic_analysis",
                                tname,
                                columns=tuple(amb_cols),
                                qualifier="coordinate_ambiguous_pairing",
                            ),
                            family="geographic_analysis",
                            table_name=tname,
                            required_columns={tname: amb_cols},
                            reason=(
                                f"Coordinate pairing is ambiguous in '{tname}' for columns "
                                f"({', '.join(amb_cols)}); multiple latitude/longitude columns could not "
                                "be matched unambiguously by semantic stem."
                            ),
                            prerequisites=["Use matching location-name stems (e.g., pickup_lat and pickup_lon) to disambiguate coordinate pairs."],
                            geographic_mode="coordinate_pair",
                        )
                    )

                if unmatched_lat:
                    um_lat_cols = [c.column_name for c in unmatched_lat]
                    candidates.append(
                        _make_ineligible(
                            candidate_id=_candidate_id(
                                "geographic_analysis",
                                tname,
                                columns=tuple(um_lat_cols),
                                qualifier="coordinate_missing_longitude",
                            ),
                            family="geographic_analysis",
                            table_name=tname,
                            required_columns={tname: um_lat_cols},
                            reason=(
                                f"Unmatched latitude column(s) ({', '.join(um_lat_cols)}) in '{tname}' "
                                "have no matching longitude column in the same table."
                            ),
                            prerequisites=["Matching latitude and longitude columns within the same prepared table."],
                            geographic_mode="coordinate_pair",
                        )
                    )

                if unmatched_lon:
                    um_lon_cols = [c.column_name for c in unmatched_lon]
                    candidates.append(
                        _make_ineligible(
                            candidate_id=_candidate_id(
                                "geographic_analysis",
                                tname,
                                columns=tuple(um_lon_cols),
                                qualifier="coordinate_missing_latitude",
                            ),
                            family="geographic_analysis",
                            table_name=tname,
                            required_columns={tname: um_lon_cols},
                            reason=(
                                f"Unmatched longitude column(s) ({', '.join(um_lon_cols)}) in '{tname}' "
                                "have no matching latitude column in the same table."
                            ),
                            prerequisites=["Matching latitude and longitude columns within the same prepared table."],
                            geographic_mode="coordinate_pair",
                        )
                    )

            # 7b. Place-based geographic dimensions (always record lack of external reference validation).
            remaining_geo = max(0, geo_limit - geo_emitted)
            if len(place_cols) > remaining_geo:
                bounded_families.append(f"geographic_analysis:{tname}")
            for col in place_cols[:remaining_geo]:
                limitations, warnings = _evaluate_column_conditions(col, cfg)
                limitations.append(
                    f"External geographic reference validation/geocoding is unavailable for place-based column '{col.column_name}'."
                )
                req_cols = [col.column_name]
                if measures:
                    req_cols.append(measures[0].column_name)
                else:
                    limitations.append(
                        "No suitable numerical measure is available; place-based analysis is limited to spatial counts."
                    )
                candidates.append(
                    AnalysisCandidate(
                        candidate_id=_candidate_id(
                            "geographic_analysis",
                            tname,
                            columns=tuple(req_cols),
                            qualifier="place_based",
                        ),
                        analysis_family="geographic_analysis",
                        table_scope=[tname],
                        required_columns={tname: list(dict.fromkeys(req_cols))},
                        eligibility_status="conditional",
                        execution_owner=_FAMILY_OWNERS["geographic_analysis"],
                        execution_priority="low",
                        rationale=(
                            f"Column '{col.column_name}' is a place-based geographic dimension candidate for future spatial analysis."
                        ),
                        supporting_evidence=list(col.supporting_evidence[:3]),
                        prerequisites=["Validate location values against an external geographic reference dataset."],
                        limitations=list(dict.fromkeys(limitations)),
                        warnings=list(dict.fromkeys(warnings)),
                        invalidation_reasons=[],
                        geographic_mode="place_based",
                    )
                )

        # 8. Ranking analysis candidates (Phase 6)
        if not measures or not grouping_dims:
            candidates.append(
                _make_ineligible(
                    candidate_id=_candidate_id("ranking_candidate", tname, qualifier="ineligible"),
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
                            candidate_id=_candidate_id(
                                "ranking_candidate",
                                tname,
                                columns=(meas.column_name, dim.column_name),
                            ),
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
                        candidate_id=_candidate_id("ranking_candidate", tname, qualifier="ineligible_pair"),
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
                    candidate_id=_candidate_id("anomaly_candidate", tname, qualifier="ineligible"),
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
            for col in selected_anom:
                limitations, warnings = _evaluate_column_conditions(col, cfg)
                if table.understanding.row_count < 20:
                    limitations.append(
                        f"Row count ({table.understanding.row_count}) is small for statistical anomaly screening."
                    )
                status = "conditional" if limitations else "eligible"
                candidates.append(
                    AnalysisCandidate(
                        candidate_id=_candidate_id(
                            "anomaly_candidate",
                            tname,
                            columns=(col.column_name,),
                        ),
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
                    candidate_id=_candidate_id("kpi_discovery_candidate", tname, qualifier="ineligible"),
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
            for meas in selected_kpi_measures:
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
                        candidate_id=_candidate_id(
                            "kpi_discovery_candidate",
                            tname,
                            columns=req_cols,
                        ),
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
