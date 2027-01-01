"""Component 3: Analytical relationship assessment and join-safety evaluation.

Agent 1 owns relationship discovery. This module validates existing relationship
references and evaluates join safety, row-multiplication risk, and aggregation
consequences without executing joins or recomputing overlaps.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from schemas.analysis_plan_schema import (
    JoinSafetyStatus,
    RelationshipAssessment,
    RelationshipPlanSummary,
    RowMultiplicationRisk,
)
from schemas.prepared_data_schema import PreparedTableManifest
from schemas.profiling_schema import ProfilingReport


def _safe_ratio(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
        return None
    return numeric


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _resolve_report_column_name(
    profiling_report: ProfilingReport,
    table_name: str,
    column_ref: str,
) -> str:
    table = next((item for item in profiling_report.tables if item.table_id == table_name), None)
    if table is None:
        return column_ref
    for col in table.columns:
        if col.column_id == column_ref:
            return col.source_name
    return column_ref


def extract_relationship_records(
    *,
    prepared_profile: Mapping[str, Any],
    profiling_report: ProfilingReport | None = None,
) -> tuple[list[dict[str, Any]], Literal["prepared_profile", "profiling_report"]]:
    """Return raw relationship records preferring authoritative prepared_profile.json."""
    if "relationships" in prepared_profile and isinstance(prepared_profile.get("relationships"), Sequence) and not isinstance(prepared_profile.get("relationships"), (str, bytes)):
        records = [
            dict(item)
            for item in prepared_profile["relationships"]
            if isinstance(item, Mapping)
        ]
        return records, "prepared_profile"

    if profiling_report is not None:
        records = []
        for rel in profiling_report.relationships:
            payload = rel.model_dump(mode="json")
            payload["parent_columns"] = [
                _resolve_report_column_name(profiling_report, rel.parent_table, col)
                for col in rel.parent_columns
            ]
            payload["child_columns"] = [
                _resolve_report_column_name(profiling_report, rel.child_table, col)
                for col in rel.child_columns
            ]
            records.append(payload)
        return records, "profiling_report"

    return [], "prepared_profile"


def _canonical_sort_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    parent_cols = record.get("parent_columns")
    child_cols = record.get("child_columns")
    pcols = tuple(str(c) for c in parent_cols) if isinstance(parent_cols, Sequence) and not isinstance(parent_cols, (str, bytes)) else ()
    ccols = tuple(str(c) for c in child_cols) if isinstance(child_cols, Sequence) and not isinstance(child_cols, (str, bytes)) else ()
    return (
        str(record.get("parent_table", "")),
        pcols,
        str(record.get("child_table", "")),
        ccols,
        str(record.get("relationship_type", "")),
    )


def relationship_endpoint_columns(
    records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Return deterministic maps of relationship IDs and key columns per table."""
    sorted_records = sorted(records, key=_canonical_sort_key)
    rel_ids_by_table: dict[str, set[str]] = {}
    key_cols_by_table: dict[str, set[str]] = {}
    for index, record in enumerate(sorted_records, start=1):
        rel_id = f"rel_{index:04d}"
        for table_key, cols_key in (("parent_table", "parent_columns"), ("child_table", "child_columns")):
            table_name = record.get(table_key)
            if not isinstance(table_name, str) or not table_name:
                continue
            rel_ids_by_table.setdefault(table_name, set()).add(rel_id)
            cols = record.get(cols_key)
            if isinstance(cols, Sequence) and not isinstance(cols, (str, bytes)):
                for col in cols:
                    if isinstance(col, str) and col:
                        key_cols_by_table.setdefault(table_name, set()).add(col)
    return (
        {name: sorted(ids) for name, ids in rel_ids_by_table.items()},
        {name: sorted(cols) for name, cols in key_cols_by_table.items()},
    )


def assess_relationships(
    *,
    relationship_records: Sequence[Mapping[str, Any]],
    source_artifact: Literal["prepared_profile", "profiling_report"],
    all_table_manifests: Mapping[str, PreparedTableManifest],
    planned_tables: Sequence[str],
) -> RelationshipPlanSummary:
    """Assess join safety and aggregation risks for all existing Agent 1 relationships."""
    planned_set = set(planned_tables)
    schema_cols_by_table = {
        name: {column.name for column in manifest.column_schema}
        for name, manifest in all_table_manifests.items()
    }

    sorted_records = sorted(relationship_records, key=_canonical_sort_key)
    assessments: list[RelationshipAssessment] = []

    for index, record in enumerate(sorted_records, start=1):
        relationship_id = f"rel_{index:04d}"
        parent_table = str(record.get("parent_table", "")).strip()
        child_table = str(record.get("child_table", "")).strip()
        raw_pcols = record.get("parent_columns")
        raw_ccols = record.get("child_columns")
        parent_columns = (
            [str(col) for col in raw_pcols if isinstance(col, str) and col.strip()]
            if isinstance(raw_pcols, Sequence) and not isinstance(raw_pcols, (str, bytes))
            else []
        )
        child_columns = (
            [str(col) for col in raw_ccols if isinstance(col, str) and col.strip()]
            if isinstance(raw_ccols, Sequence) and not isinstance(raw_ccols, (str, bytes))
            else []
        )

        # Skip truly empty structural records safely with an explicit unsafe entry.
        if not parent_table or not child_table or not parent_columns or not child_columns:
            assessments.append(
                RelationshipAssessment(
                    relationship_id=relationship_id,
                    source_artifact=source_artifact,
                    parent_table=parent_table or "<missing>",
                    parent_columns=parent_columns or ["<missing>"],
                    child_table=child_table or "<missing>",
                    child_columns=child_columns or ["<missing>"],
                    relationship_type=None,
                    relationship_kind="single",
                    in_planning_scope=True,
                    out_of_scope_tables=[],
                    assessment_status="unsafe",
                    references_valid=False,
                    row_multiplication_risk="unknown",
                    grain_implications=["Relationship metadata is incomplete; join behavior cannot be reasoned about safely."],
                    aggregation_risks=["Do not use this relationship for downstream joins or aggregations."],
                    supporting_evidence=[],
                    missing_evidence=["parent/child table or column references"],
                    rationale="Relationship record is missing required table or column endpoint references.",
                )
            )
            continue

        relationship_kind: Literal["single", "composite"] = (
            "single" if max(len(parent_columns), len(child_columns)) == 1 else "composite"
        )
        length_mismatch = len(parent_columns) != len(child_columns)
        if length_mismatch:
            assessments.append(
                RelationshipAssessment(
                    relationship_id=relationship_id,
                    source_artifact=source_artifact,
                    parent_table=parent_table,
                    parent_columns=parent_columns,
                    child_table=child_table,
                    child_columns=child_columns,
                    relationship_type=str(record.get("relationship_type")) if record.get("relationship_type") else None,
                    relationship_kind=relationship_kind,
                    in_planning_scope=True,
                    out_of_scope_tables=[],
                    assessment_status="unsafe",
                    references_valid=False,
                    row_multiplication_risk="unknown",
                    grain_implications=["Mismatched composite key column lengths prevent a valid join definition."],
                    aggregation_risks=["Do not execute joins with mismatched column mappings."],
                    supporting_evidence=[],
                    missing_evidence=["matching parent_columns and child_columns lengths"],
                    rationale="Parent and child column lists have different lengths.",
                )
            )
            continue

        raw_type = record.get("relationship_type")
        relationship_type = str(raw_type) if isinstance(raw_type, str) and raw_type.strip() else "unknown"
        agent1_confidence = _safe_ratio(record.get("confidence"))
        raw_conf_level = record.get("confidence_level")
        agent1_confidence_level = str(raw_conf_level) if isinstance(raw_conf_level, str) and raw_conf_level else None

        evidence = record.get("evidence") if isinstance(record.get("evidence"), Mapping) else {}
        measurement = record.get("measurement") if isinstance(record.get("measurement"), Mapping) else {}

        parent_candidate_key = (
            evidence.get("parent_candidate_key")
            if isinstance(evidence.get("parent_candidate_key"), bool)
            else None
        )
        parent_uniqueness = _safe_ratio(evidence.get("parent_uniqueness"))
        child_uniqueness = _safe_ratio(evidence.get("child_uniqueness"))
        child_coverage = _safe_ratio(measurement.get("child_coverage"))
        parent_coverage = _safe_ratio(measurement.get("parent_coverage"))
        overlap_count = _safe_int(measurement.get("overlap_count"))
        measurement_mode = (
            str(measurement.get("measurement_mode")).strip()
            if isinstance(measurement.get("measurement_mode"), str) and measurement.get("measurement_mode").strip()
            else None
        )
        parent_id_ev = evidence.get("parent_identifier_evidence") if isinstance(evidence.get("parent_identifier_evidence"), Mapping) else {}
        child_id_ev = evidence.get("child_identifier_evidence") if isinstance(evidence.get("child_identifier_evidence"), Mapping) else {}
        parent_missing_ratio = _safe_ratio(parent_id_ev.get("missing_ratio"))
        child_missing_ratio = _safe_ratio(child_id_ev.get("missing_ratio"))
        parent_soft_nulls = measurement.get("parent_soft_nulls") if isinstance(measurement.get("parent_soft_nulls"), Mapping) else {}
        child_soft_nulls = measurement.get("child_soft_nulls") if isinstance(measurement.get("child_soft_nulls"), Mapping) else {}

        # Validate references against authoritative prepared manifest schemas.
        invalid_reasons: list[str] = []
        if parent_table not in all_table_manifests:
            invalid_reasons.append(f"parent table '{parent_table}' does not exist in prepared manifest")
        else:
            for col in parent_columns:
                if col not in schema_cols_by_table[parent_table]:
                    invalid_reasons.append(
                        f"parent column '{col}' does not exist in prepared schema for '{parent_table}'"
                    )
        if child_table not in all_table_manifests:
            invalid_reasons.append(f"child table '{child_table}' does not exist in prepared manifest")
        else:
            for col in child_columns:
                if col not in schema_cols_by_table[child_table]:
                    invalid_reasons.append(
                        f"child column '{col}' does not exist in prepared schema for '{child_table}'"
                    )

        references_valid = not invalid_reasons

        # Check planning scope
        out_of_scope_tables = sorted(
            {
                name for name in (parent_table, child_table)
                if name not in planned_set
            }
        )
        in_planning_scope = not out_of_scope_tables

        supporting_evidence: list[str] = []
        missing_evidence: list[str] = []
        grain_implications: list[str] = []
        aggregation_risks: list[str] = []

        if source_artifact == "profiling_report":
            supporting_evidence.append(
                "Relationship record originated from original profiling_report.json (prepared_profile.json omitted relationships)."
            )

        if not in_planning_scope:
            missing_evidence.append(
                f"Table(s) outside current planning scope: {', '.join(out_of_scope_tables)}."
            )
            if not references_valid:
                missing_evidence.extend(invalid_reasons)
            grain_implications.append(
                "Cross-scope relationship cannot be evaluated for join grain within the selected table scope."
            )
            aggregation_risks.append(
                "Include all referenced endpoint tables in planning scope before relying on this relationship."
            )
            assessments.append(
                RelationshipAssessment(
                    relationship_id=relationship_id,
                    source_artifact=source_artifact,
                    parent_table=parent_table,
                    parent_columns=parent_columns,
                    child_table=child_table,
                    child_columns=child_columns,
                    relationship_type=relationship_type,
                    relationship_kind=relationship_kind,
                    agent1_confidence=agent1_confidence,
                    agent1_confidence_level=agent1_confidence_level,
                    child_coverage=child_coverage,
                    parent_coverage=parent_coverage,
                    parent_uniqueness=parent_uniqueness,
                    child_uniqueness=child_uniqueness,
                    overlap_count=overlap_count,
                    measurement_mode=measurement_mode,
                    parent_candidate_key=parent_candidate_key,
                    in_planning_scope=False,
                    out_of_scope_tables=out_of_scope_tables,
                    assessment_status="unassessed" if references_valid else "unsafe",
                    references_valid=references_valid,
                    row_multiplication_risk="unknown",
                    grain_implications=grain_implications,
                    aggregation_risks=aggregation_risks,
                    supporting_evidence=supporting_evidence,
                    missing_evidence=missing_evidence,
                    rationale=(
                        f"Relationship references out-of-scope table(s) ({', '.join(out_of_scope_tables)}) "
                        + ("and remains unassessed." if references_valid else f"with invalid references: {'; '.join(invalid_reasons)}.")
                    ),
                )
            )
            continue

        if not references_valid:
            assessments.append(
                RelationshipAssessment(
                    relationship_id=relationship_id,
                    source_artifact=source_artifact,
                    parent_table=parent_table,
                    parent_columns=parent_columns,
                    child_table=child_table,
                    child_columns=child_columns,
                    relationship_type=relationship_type,
                    relationship_kind=relationship_kind,
                    agent1_confidence=agent1_confidence,
                    agent1_confidence_level=agent1_confidence_level,
                    child_coverage=child_coverage,
                    parent_coverage=parent_coverage,
                    parent_uniqueness=parent_uniqueness,
                    child_uniqueness=child_uniqueness,
                    overlap_count=overlap_count,
                    measurement_mode=measurement_mode,
                    parent_candidate_key=parent_candidate_key,
                    in_planning_scope=True,
                    out_of_scope_tables=[],
                    assessment_status="unsafe",
                    references_valid=False,
                    row_multiplication_risk="unknown",
                    grain_implications=["Invalid table or column references prevent safe join resolution."],
                    aggregation_risks=["Do not join on dangling or mismatched prepared schema references."],
                    supporting_evidence=supporting_evidence,
                    missing_evidence=invalid_reasons,
                    rationale=f"Relationship reference validation failed: {'; '.join(invalid_reasons)}.",
                )
            )
            continue

        # Collect available evidence and explicitly track missing evidence.
        if parent_candidate_key is True:
            supporting_evidence.append("Agent 1 confirmed parent column(s) form a candidate key.")
        elif parent_candidate_key is False:
            supporting_evidence.append("Agent 1 did not confirm parent column(s) as a candidate key.")
        else:
            missing_evidence.append("parent_candidate_key")

        if parent_uniqueness is not None:
            supporting_evidence.append(f"Parent uniqueness ratio: {parent_uniqueness:.4f}.")
        else:
            missing_evidence.append("parent_uniqueness")

        if child_uniqueness is not None:
            supporting_evidence.append(f"Child uniqueness ratio: {child_uniqueness:.4f}.")
        else:
            missing_evidence.append("child_uniqueness")

        if child_coverage is not None:
            supporting_evidence.append(f"Child coverage ratio: {child_coverage:.4f}.")
        else:
            missing_evidence.append("child_coverage")

        if measurement_mode is not None:
            supporting_evidence.append(f"Relationship measurement mode: {measurement_mode}.")
        else:
            missing_evidence.append("measurement_mode")

        if agent1_confidence is not None:
            supporting_evidence.append(f"Agent 1 confidence: {agent1_confidence:.4f}.")
        else:
            missing_evidence.append("confidence")

        # Determine join-safety status and risk conservatively.
        status: JoinSafetyStatus = "recommended"
        risk: RowMultiplicationRisk = "none"
        caveats: list[str] = []

        if relationship_kind == "composite":
            supporting_evidence.append(
                "Composite relationship uniqueness is evaluated on the composite key tuple as a whole."
            )

        if relationship_type == "many_to_many":
            status = "unsafe"
            risk = "high"
            grain_implications.append(
                "Many-to-many join changes row grain on both sides and can produce Cartesian expansion."
            )
            aggregation_risks.append(
                "Summing or counting measures across a many-to-many join risks severe double-counting."
            )
            caveats.append("many-to-many cardinality")
        elif relationship_type not in {"one_to_one", "one_to_many"}:
            status = "unassessed"
            risk = "unknown"
            grain_implications.append(
                "Cardinality is unknown or unspecified; join grain impact cannot be confirmed."
            )
            aggregation_risks.append(
                "Do not assume safe aggregation behavior until cardinality is established."
            )
            caveats.append("uncertain cardinality")
        elif relationship_type == "one_to_many":
            risk = "moderate"
            grain_implications.append(
                f"Joining '{parent_table}' to '{child_table}' yields child-table grain ('{child_table}')."
            )
            aggregation_risks.append(
                f"Parent-level measures from '{parent_table}' will be duplicated across matching child rows when aggregated at child grain."
            )
        elif relationship_type == "one_to_one":
            # Both endpoints must be separately verified unique before claiming grain preservation.
            if parent_uniqueness is None and child_uniqueness is None:
                status = "unassessed"
                risk = "unknown"
                caveats.append("both parent-side and child-side uniqueness evidence are unavailable")
            else:
                if parent_uniqueness is None:
                    status = "conditional"
                    risk = "unknown"
                    caveats.append("parent-side uniqueness evidence is unavailable")
                if child_uniqueness is None:
                    status = "conditional"
                    if risk == "none":
                        risk = "unknown"
                    caveats.append("child-side uniqueness evidence is unavailable")

        # Parent-key reliability checks
        if parent_candidate_key is False and status != "unsafe":
            if parent_uniqueness is not None and parent_uniqueness < 0.90:
                status = "unsafe"
                risk = "high"
                caveats.append("low parent uniqueness without candidate key")
                aggregation_risks.append(
                    f"Non-unique parent key in '{parent_table}' causes row multiplication during joins."
                )
            elif status == "recommended":
                status = "conditional"
                if risk == "none":
                    risk = "moderate"
                caveats.append("parent key not confirmed as candidate key")
                aggregation_risks.append(
                    f"Verify '{parent_table}' key uniqueness before aggregating measures across this join."
                )

        if parent_uniqueness is not None and parent_uniqueness < 1.0:
            if parent_uniqueness < 0.90:
                status = "unsafe"
                risk = "high"
                caveats.append(f"parent uniqueness {parent_uniqueness:.4f} < 0.90")
            elif status in {"recommended", "unassessed"}:
                status = "conditional"
                if risk == "none":
                    risk = "moderate"
                caveats.append(f"parent uniqueness {parent_uniqueness:.4f} < 1.0")
            else:
                caveats.append(f"parent uniqueness {parent_uniqueness:.4f} < 1.0")
            aggregation_risks.append(
                f"Duplicate parent key values in '{parent_table}' can multiply child rows."
            )

        if relationship_type == "one_to_one" and child_uniqueness is not None and child_uniqueness < 1.0:
            if status in {"recommended", "unassessed"}:
                status = "conditional"
            if risk != "high":
                risk = "moderate"
            caveats.append(f"child-side uniqueness {child_uniqueness:.4f} < 1.0 (repeated child keys present)")
            aggregation_risks.append(
                f"Repeated child keys in '{child_table}' conflict with strict one-to-one assumption."
            )

        # Measurement mode & coverage checks
        if measurement_mode is not None and measurement_mode != "exact":
            if status == "recommended":
                status = "conditional"
            caveats.append(f"non-exact measurement mode ({measurement_mode})")
            aggregation_risks.append(
                "Approximate relationship measurement cannot guarantee exact key uniqueness or coverage."
            )
        elif relationship_type == "one_to_one" and measurement_mode is None:
            if status == "recommended":
                status = "conditional"
            if risk == "none":
                risk = "unknown"
            caveats.append(
                "measurement mode is unavailable; exact uniqueness measurement is not established"
            )
            aggregation_risks.append(
                "Missing measurement mode prevents confirming whether one-to-one uniqueness evidence is exact or approximate."
            )

        if child_coverage is not None and child_coverage < 0.95:
            if status == "recommended":
                status = "conditional"
            caveats.append(f"child coverage {child_coverage:.4f} < 0.95")
            aggregation_risks.append(
                "Unmatched child rows will be dropped by inner joins or produce nulls in left joins."
            )

        # Null / soft-null uncertainty
        if parent_missing_ratio is not None and parent_missing_ratio > 0.0:
            if status == "recommended":
                status = "conditional"
            caveats.append("nulls present in parent key")
            aggregation_risks.append("Null parent key values do not match reliably in standard equi-joins.")
        if child_missing_ratio is not None and child_missing_ratio > 0.0:
            if status == "recommended":
                status = "conditional"
            caveats.append("nulls present in child key")
            aggregation_risks.append("Null child key values become unmatched rows in inner joins.")
        if parent_soft_nulls.get("detected") is True or child_soft_nulls.get("detected") is True:
            if status == "recommended":
                status = "conditional"
            caveats.append("sentinel/soft-null values detected")
            aggregation_risks.append("Soft-null sentinel keys may spuriously match unrelated rows.")

        # Confidence checks
        if agent1_confidence is not None:
            if agent1_confidence < 0.50:
                status = "unsafe"
                caveats.append(f"low Agent 1 confidence ({agent1_confidence:.4f})")
            elif agent1_confidence < 0.72 and status == "recommended":
                status = "conditional"
                caveats.append(f"moderate/low Agent 1 confidence ({agent1_confidence:.4f})")

        # Insufficient core evidence
        if parent_candidate_key is None and parent_uniqueness is None and child_coverage is None:
            if status not in {"unsafe", "unassessed"}:
                status = "unassessed"
                risk = "unknown"
                caveats.append("core uniqueness and coverage evidence unavailable")
        elif missing_evidence and status == "recommended":
            if "parent_uniqueness" in missing_evidence and "parent_candidate_key" in missing_evidence:
                status = "conditional"
                caveats.append("missing parent uniqueness/key confirmation")
            if "child_coverage" in missing_evidence:
                status = "conditional"
                caveats.append("missing child coverage measurement")

        # Populate one-to-one grain implications honestly based on final verified status.
        if relationship_type == "one_to_one":
            if status == "recommended":
                grain_implications.append(
                    f"Verified one-to-one join preserves row grain between '{parent_table}' and '{child_table}'."
                )
                aggregation_risks.append(
                    "No fan-out expected because parent and child uniqueness are exactly verified."
                )
            else:
                grain_implications.append(
                    f"One-to-one grain preservation between '{parent_table}' and '{child_table}' "
                    "is not verified because required uniqueness or measurement assumptions are unmet."
                )
                aggregation_risks.append(
                    "Do not assume fan-out-free aggregation until both endpoints are verified unique with exact measurement."
                )

        if status == "recommended":
            rationale = (
                f"Relationship '{parent_table}({', '.join(parent_columns)}) -> "
                f"{child_table}({', '.join(child_columns)})' ({relationship_type}) is supported by "
                "validated schema references, key uniqueness, and strong coverage. "
                + (
                    "Respect child-table grain to avoid duplicating parent measures."
                    if relationship_type == "one_to_many"
                    else "Row grain is preserved under exact one-to-one matching."
                )
            )
        elif status == "conditional":
            rationale = (
                f"Relationship is usable only conditionally due to: {', '.join(dict.fromkeys(caveats))}."
            )
            if relationship_type == "one_to_one":
                rationale += " The relationship cannot be confirmed as one-to-one."
        elif status == "unassessed":
            rationale = (
                f"Relationship could not be fully assessed due to: {', '.join(dict.fromkeys(caveats)) or 'insufficient evidence'}."
            )
            if relationship_type == "one_to_one":
                rationale += " The relationship cannot be confirmed as one-to-one."
        else:
            rationale = (
                f"Relationship is unsafe for automated analytical joins due to: {', '.join(dict.fromkeys(caveats)) or 'invalid evidence'}."
            )

        assessments.append(
            RelationshipAssessment(
                relationship_id=relationship_id,
                source_artifact=source_artifact,
                parent_table=parent_table,
                parent_columns=parent_columns,
                child_table=child_table,
                child_columns=child_columns,
                relationship_type=relationship_type,
                relationship_kind=relationship_kind,
                agent1_confidence=agent1_confidence,
                agent1_confidence_level=agent1_confidence_level,
                child_coverage=child_coverage,
                parent_coverage=parent_coverage,
                parent_uniqueness=parent_uniqueness,
                child_uniqueness=child_uniqueness,
                overlap_count=overlap_count,
                measurement_mode=measurement_mode,
                parent_candidate_key=parent_candidate_key,
                in_planning_scope=True,
                out_of_scope_tables=[],
                assessment_status=status,
                references_valid=True,
                row_multiplication_risk=risk,
                grain_implications=list(dict.fromkeys(grain_implications)),
                aggregation_risks=list(dict.fromkeys(aggregation_risks)),
                supporting_evidence=list(dict.fromkeys(supporting_evidence)),
                missing_evidence=list(dict.fromkeys(missing_evidence)),
                rationale=rationale,
            )
        )

    counts = {"recommended": 0, "conditional": 0, "unsafe": 0, "unassessed": 0}
    for item in assessments:
        counts[item.assessment_status] += 1

    return RelationshipPlanSummary(
        total_evaluated=len(assessments),
        recommended_count=counts["recommended"],
        conditional_count=counts["conditional"],
        unsafe_count=counts["unsafe"],
        unassessed_count=counts["unassessed"],
        relationships=assessments,
    )
