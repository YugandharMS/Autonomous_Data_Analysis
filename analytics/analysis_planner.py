"""Component 5: Deterministic analysis planning engine orchestrating Phase 2."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any, Literal

from analytics.analysis_eligibility import (
    AnalysisEligibilityConfig,
    assess_analysis_eligibility,
)
from analytics.column_role_classifier import classify_table_columns
from analytics.relationship_assessor import (
    assess_relationships,
    extract_relationship_records,
    relationship_endpoint_columns,
)
from analytics.table_understanding import understand_table
from schemas.analysis_plan_schema import (
    ANALYSIS_PLAN_SCHEMA_VERSION,
    AnalysisPlanReport,
    PlanStatus,
    PlanWarning,
    PlanningScope,
    TableAnalysisPlan,
)
from schemas.analytics_schema import AnalyticsInputReferences
from schemas.prepared_data_schema import PreparedTableManifest
from schemas.profiling_schema import ProfilingReport, TableProfile


class AnalysisPlanningError(RuntimeError):
    """Raised when Phase 2 planning inputs or scope selection are invalid."""


def _validate_selection(
    *,
    available_tables: Sequence[str],
    selected_tables: Sequence[str] | None,
) -> PlanningScope:
    sorted_available = sorted(available_tables)
    available_set = set(sorted_available)
    if selected_tables is None:
        return PlanningScope(
            selection_mode="all_available",
            available_tables=sorted_available,
            planned_tables=list(sorted_available),
            excluded_tables=[],
        )
    if isinstance(selected_tables, (str, bytes)) or not isinstance(selected_tables, Sequence):
        raise AnalysisPlanningError("selected_tables must be a sequence of table names or None")
    names = list(selected_tables)
    if not names:
        raise AnalysisPlanningError("selected_tables must not be empty when explicitly supplied")
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise AnalysisPlanningError("selected_tables entries must be non-empty strings")
    if len(names) != len(set(names)):
        raise AnalysisPlanningError("selected_tables must not contain duplicate table names")
    unknown = [name for name in names if name not in available_set]
    if unknown:
        raise AnalysisPlanningError(f"Unknown table requested for planning: '{unknown[0]}'")
    planned = sorted(names)
    excluded = sorted(available_set - set(planned))
    return PlanningScope(
        selection_mode="explicit_selection",
        available_tables=sorted_available,
        planned_tables=planned,
        excluded_tables=excluded,
    )


def _index_prepared_tables(prepared_profile: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    raw_tables = prepared_profile.get("tables")
    if not isinstance(raw_tables, Sequence) or isinstance(raw_tables, (str, bytes)):
        return {}
    indexed: dict[str, Mapping[str, Any]] = {}
    for entry in raw_tables:
        if isinstance(entry, Mapping) and isinstance(entry.get("table_name"), str) and entry["table_name"]:
            indexed[entry["table_name"]] = entry
    return indexed


def _index_original_tables(profiling_report: ProfilingReport | None) -> dict[str, TableProfile]:
    if profiling_report is None:
        return {}
    return {table.table_id: table for table in profiling_report.tables}


def _collect_warnings_and_limitations(
    *,
    scope: PlanningScope,
    tables: Sequence[TableAnalysisPlan],
    relationship_plan: Any,
    analysis_plan: Any,
    relationship_source: Literal["prepared_profile", "profiling_report"],
) -> tuple[list[PlanWarning], list[str]]:
    warnings: list[PlanWarning] = []
    limitations: list[str] = []

    if scope.selection_mode == "explicit_selection" and scope.excluded_tables:
        limitations.append(
            f"Planning was restricted to {len(scope.planned_tables)} of {len(scope.available_tables)} "
            f"available table(s); excluded: {', '.join(scope.excluded_tables)}."
        )
        warnings.append(
            PlanWarning(
                code="explicit_table_scope",
                severity="info",
                scope="dataset",
                message=(
                    f"Explicit selection excluded {len(scope.excluded_tables)} table(s) from Phase 2 planning."
                ),
            )
        )

    if relationship_source == "profiling_report":
        limitations.append(
            "prepared_profile.json did not contain relationships; original profiling_report.json "
            "relationships were used as supplementary reference."
        )

    for table in tables:
        tname = table.table_name
        if table.understanding.grain.status == "unknown":
            limitations.append(f"Table '{tname}': grain could not be inferred from available metadata.")
            warnings.append(
                PlanWarning(
                    code="grain_unknown",
                    severity="warning",
                    scope="table",
                    table_name=tname,
                    message=f"Grain status is 'unknown' for table '{tname}'.",
                )
            )
        elif table.understanding.grain.status == "tentative":
            limitations.append(
                f"Table '{tname}': grain is tentative (near-unique key only, no confirmed candidate key)."
            )
            warnings.append(
                PlanWarning(
                    code="grain_tentative",
                    severity="warning",
                    scope="table",
                    table_name=tname,
                    message=f"Grain status is 'tentative' for table '{tname}'.",
                )
            )

        if table.understanding.unavailable_metadata:
            warnings.append(
                PlanWarning(
                    code="unavailable_table_metadata",
                    severity="warning",
                    scope="table",
                    table_name=tname,
                    message=(
                        f"Unavailable metadata for table '{tname}': "
                        + ", ".join(table.understanding.unavailable_metadata)
                    ),
                )
            )

        if not table.suitable_measures:
            limitations.append(f"Table '{tname}': no suitable numerical measures were identified.")
            warnings.append(
                PlanWarning(
                    code="no_suitable_measures",
                    severity="warning",
                    scope="table",
                    table_name=tname,
                    message=f"Table '{tname}' contains no suitable numerical measures.",
                )
            )

        if not table.temporal_columns:
            limitations.append(f"Table '{tname}': no confirmed temporal columns available for trend analysis.")

        for col in table.column_roles:
            if col.classification_status == "ambiguous":
                limitations.append(
                    f"Column '{tname}.{col.column_name}': analytical role is ambiguous ({', '.join(col.roles)})."
                )
                warnings.append(
                    PlanWarning(
                        code="ambiguous_column_role",
                        severity="warning",
                        scope="column",
                        table_name=tname,
                        column_name=col.column_name,
                        message=f"Column '{col.column_name}' has ambiguous role classification ({', '.join(col.roles)}).",
                    )
                )
            elif col.classification_status == "unknown":
                warnings.append(
                    PlanWarning(
                        code="unknown_column_role",
                        severity="warning",
                        scope="column",
                        table_name=tname,
                        column_name=col.column_name,
                        message=f"Column '{col.column_name}' could not be assigned an analytical role.",
                    )
                )

    for rel in relationship_plan.relationships:
        if rel.assessment_status == "unsafe":
            limitations.append(
                f"Relationship '{rel.relationship_id}' ({rel.parent_table} -> {rel.child_table}) is unsafe: {rel.rationale}"
            )
            warnings.append(
                PlanWarning(
                    code="unsafe_relationship",
                    severity="error" if not rel.references_valid else "warning",
                    scope="relationship",
                    relationship_id=rel.relationship_id,
                    message=rel.rationale,
                )
            )
        elif rel.assessment_status == "conditional":
            warnings.append(
                PlanWarning(
                    code="conditional_relationship",
                    severity="warning",
                    scope="relationship",
                    relationship_id=rel.relationship_id,
                    message=rel.rationale,
                )
            )
        elif rel.assessment_status == "unassessed":
            limitations.append(
                f"Relationship '{rel.relationship_id}' ({rel.parent_table} -> {rel.child_table}) is unassessed."
            )
            warnings.append(
                PlanWarning(
                    code="unassessed_relationship",
                    severity="warning",
                    scope="relationship",
                    relationship_id=rel.relationship_id,
                    message=rel.rationale,
                )
            )
        elif rel.row_multiplication_risk == "moderate":
            limitations.append(
                f"Relationship '{rel.relationship_id}' ({rel.parent_table} -> {rel.child_table}) "
                "can duplicate parent-level measures at child grain."
            )

    if analysis_plan.bounded_families:
        limitations.append(
            "Candidate generation was deterministically bounded for: "
            + ", ".join(analysis_plan.bounded_families)
        )
        warnings.append(
            PlanWarning(
                code="bounded_candidate_generation",
                severity="info",
                scope="dataset",
                message=(
                    "One or more analysis families exceeded per-table candidate bounds: "
                    + ", ".join(analysis_plan.bounded_families)
                ),
            )
        )

    warnings.sort(
        key=lambda item: (
            item.severity,
            item.scope,
            item.table_name or "",
            item.column_name or "",
            item.relationship_id or "",
            item.code,
            item.message,
        )
    )
    return warnings, list(dict.fromkeys(limitations))


def _determine_planning_status(
    *,
    tables: Sequence[TableAnalysisPlan],
    warnings: Sequence[PlanWarning],
    analysis_eligible_or_conditional: int,
) -> PlanStatus:
    if not tables:
        return "limited"
    if all(table.understanding.readiness in {"empty", "limited"} for table in tables):
        return "limited"
    if analysis_eligible_or_conditional == 0:
        return "limited"
    if any(warning.severity in {"warning", "error"} for warning in warnings):
        return "ready_with_limitations"
    return "ready"


def build_analysis_plan(
    *,
    run_id: str,
    agent_name: str,
    agent_version: str,
    input_artifacts: AnalyticsInputReferences,
    table_manifests: Mapping[str, PreparedTableManifest],
    prepared_profile: Mapping[str, Any],
    profiling_report: ProfilingReport | None = None,
    selected_tables: Sequence[str] | None = None,
    eligibility_config: AnalysisEligibilityConfig | None = None,
    bounded_samples: Mapping[str, Mapping[str, Sequence[Any]]] | None = None,
    data_loading_mode: str = "metadata_only",
) -> AnalysisPlanReport:
    """Assemble and validate a complete deterministic Phase 2 AnalysisPlanReport."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise AnalysisPlanningError("run_id must be a non-empty string")
    if not isinstance(table_manifests, Mapping):
        raise AnalysisPlanningError("table_manifests must be a mapping")
    if not isinstance(prepared_profile, Mapping):
        raise AnalysisPlanningError("prepared_profile must be a mapping")

    active_eligibility_config = eligibility_config or AnalysisEligibilityConfig()
    scope = _validate_selection(
        available_tables=list(table_manifests.keys()),
        selected_tables=selected_tables,
    )

    prepared_by_table = _index_prepared_tables(prepared_profile)
    original_by_table = _index_original_tables(profiling_report)
    rel_records, rel_source = extract_relationship_records(
        prepared_profile=prepared_profile,
        profiling_report=profiling_report,
    )
    rel_ids_by_table, rel_keys_by_table = relationship_endpoint_columns(rel_records)

    table_plans: list[TableAnalysisPlan] = []
    for table_name in scope.planned_tables:
        manifest_table = table_manifests[table_name]
        prepared_table = prepared_by_table.get(table_name)
        original_table = original_by_table.get(table_name)
        understanding = understand_table(
            table_name=table_name,
            manifest_table=manifest_table,
            prepared_table_profile=prepared_table,
            original_table_profile=original_table,
            relationship_references=rel_ids_by_table.get(table_name, ()),
        )
        column_roles = classify_table_columns(
            table_understanding=understanding,
            manifest_table=manifest_table,
            prepared_table_profile=prepared_table,
            original_table_profile=original_table,
            relationship_key_columns=rel_keys_by_table.get(table_name, ()),
            bounded_samples=(
                bounded_samples.get(table_name) if bounded_samples is not None else None
            ),
        )

        suitable_measures = [c.column_name for c in column_roles if "measure" in c.roles]
        suitable_dimensions = [c.column_name for c in column_roles if "dimension" in c.roles]
        identifier_columns = [c.column_name for c in column_roles if "identifier" in c.roles]
        temporal_columns = [c.column_name for c in column_roles if "temporal" in c.roles]
        status_columns = [c.column_name for c in column_roles if "status" in c.roles]
        text_columns = [c.column_name for c in column_roles if "text" in c.roles]
        geographic_columns = [c.column_name for c in column_roles if "geographic" in c.roles]
        unknown_columns = [c.column_name for c in column_roles if "unknown" in c.roles]

        table_warnings = list(
            dict.fromkeys(
                [
                    *understanding.quality_warnings,
                    *understanding.grain.warnings,
                    *(
                        f"{col.column_name}: {warning}"
                        for col in column_roles
                        for warning in col.warnings
                    ),
                ]
            )
        )

        table_plans.append(
            TableAnalysisPlan(
                table_name=table_name,
                understanding=understanding,
                column_roles=column_roles,
                suitable_measures=suitable_measures,
                suitable_dimensions=suitable_dimensions,
                identifier_columns=identifier_columns,
                temporal_columns=temporal_columns,
                status_columns=status_columns,
                text_columns=text_columns,
                geographic_columns=geographic_columns,
                unknown_columns=unknown_columns,
                table_warnings=table_warnings,
            )
        )

    relationship_plan = assess_relationships(
        relationship_records=rel_records,
        source_artifact=rel_source,
        all_table_manifests=table_manifests,
        planned_tables=scope.planned_tables,
    )

    analysis_plan = assess_analysis_eligibility(
        tables=table_plans,
        relationship_plan=relationship_plan,
        config=active_eligibility_config,
    )

    warnings, limitations = _collect_warnings_and_limitations(
        scope=scope,
        tables=table_plans,
        relationship_plan=relationship_plan,
        analysis_plan=analysis_plan,
        relationship_source=rel_source,
    )
    planning_status = _determine_planning_status(
        tables=table_plans,
        warnings=warnings,
        analysis_eligible_or_conditional=(
            analysis_plan.eligible_count + analysis_plan.conditional_count
        ),
    )

    dataset_overview: dict[str, object] = {
        "available_table_count": len(scope.available_tables),
        "planned_table_count": len(scope.planned_tables),
        "total_planned_rows": sum(table.understanding.row_count for table in table_plans),
        "total_planned_columns": sum(table.understanding.column_count for table in table_plans),
        "total_relationships_evaluated": relationship_plan.total_evaluated,
        "relationship_source_artifact": rel_source,
        "prepared_schema_authoritative": True,
        "data_loading_mode": data_loading_mode,
        "bounded_inspection_enabled": bounded_samples is not None,
        "deterministic_output": True,
    }

    return AnalysisPlanReport(
        schema_version=ANALYSIS_PLAN_SCHEMA_VERSION,
        run_id=run_id,
        agent_name=agent_name,
        agent_version=agent_version,
        planning_status=planning_status,
        input_artifacts=input_artifacts,
        planning_scope=scope,
        dataset_overview=dataset_overview,
        tables=table_plans,
        relationship_plan=relationship_plan,
        analysis_plan=analysis_plan,
        limitations=limitations,
        warnings=warnings,
        planning_config=asdict(active_eligibility_config),
    )
