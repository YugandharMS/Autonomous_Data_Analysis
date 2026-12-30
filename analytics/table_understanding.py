"""Component 1: Table understanding and conservative grain identification."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from schemas.analysis_plan_schema import (
    CandidateKeySummary,
    GrainAssessment,
    TableReadiness,
    TableUnderstanding,
    confidence_band,
)
from schemas.prepared_data_schema import PreparedTableManifest
from schemas.profiling_schema import TableProfile


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _safe_ratio(value: Any, *, upper: float = 1.0) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > upper:
        return None
    return numeric


def _extract_key_summaries(
    raw_keys: Any,
    *,
    ordered_columns: Sequence[str],
    classification: str,
) -> list[CandidateKeySummary]:
    if not isinstance(raw_keys, Sequence) or isinstance(raw_keys, (str, bytes)):
        return []
    summaries: list[CandidateKeySummary] = []
    seen: set[tuple[int, ...]] = set()
    column_count = len(ordered_columns)
    for entry in raw_keys:
        if not isinstance(entry, Mapping):
            continue
        raw_positions = entry.get("column_positions")
        if not isinstance(raw_positions, Sequence) or isinstance(raw_positions, (str, bytes)):
            continue
        positions: list[int] = []
        valid = True
        for pos in raw_positions:
            if isinstance(pos, bool) or not isinstance(pos, int) or not 0 <= pos < column_count:
                valid = False
                break
            positions.append(pos)
        if not valid or not positions or len(positions) != len(set(positions)):
            continue
        canonical_positions = tuple(sorted(positions))
        if canonical_positions in seen:
            continue
        seen.add(canonical_positions)
        ordered_positions = list(canonical_positions)
        column_names = [ordered_columns[pos] for pos in ordered_positions]
        evidence = entry.get("evidence")
        evidence_map = evidence if isinstance(evidence, Mapping) else {}
        raw_confidence = _safe_ratio(entry.get("confidence"), upper=1.0)
        exact_verification = (
            evidence_map.get("exact_verification")
            if isinstance(evidence_map.get("exact_verification"), bool)
            else None
        )
        summaries.append(
            CandidateKeySummary(
                column_names=column_names,
                column_positions=ordered_positions,
                key_type="single" if len(ordered_positions) == 1 else "composite",
                classification=classification,  # type: ignore[arg-type]
                confidence=raw_confidence,
                exact_verification=exact_verification,
                uniqueness_ratio=_safe_ratio(evidence_map.get("uniqueness_ratio"), upper=1.0),
                completeness_ratio=_safe_ratio(evidence_map.get("completeness_ratio"), upper=1.0),
                evidence_source="prepared_profile",
            )
        )
    summaries.sort(key=lambda key: (len(key.column_positions), tuple(key.column_positions)))
    return summaries


def _assess_grain(
    *,
    row_count: int,
    candidate_keys: Sequence[CandidateKeySummary],
    near_unique_candidates: Sequence[CandidateKeySummary],
    has_candidate_key_metadata: bool,
    duplicate_row_count: int | None,
    relationship_references: Sequence[str],
) -> GrainAssessment:
    supporting: list[str] = []
    warnings: list[str] = []

    if row_count == 0:
        return GrainAssessment(
            status="unknown",
            structural_identity_keys=[],
            possible_grain_description=None,
            semantic_grain_confirmed=False,
            confidence=None,
            confidence_level="unknown",
            supporting_evidence=["Table contains zero rows in prepared manifest."],
            warnings=["Grain cannot be assessed for an empty table."],
        )

    if candidate_keys:
        single_keys = [key for key in candidate_keys if key.key_type == "single"]
        composite_keys = [key for key in candidate_keys if key.key_type == "composite"]
        all_exact = all(key.exact_verification is True for key in candidate_keys)
        confidence = 0.90 if all_exact else 0.75
        key_labels = ["(" + ", ".join(key.column_names) + ")" for key in candidate_keys]
        if len(candidate_keys) == 1:
            description = (
                f"Each row is structurally uniquely identified by {key_labels[0]}; "
                "semantic business grain is not confirmed from metadata alone."
            )
        else:
            description = (
                f"Each row is structurally uniquely identified by {len(candidate_keys)} "
                f"candidate keys ({', '.join(key_labels)}); semantic business grain is "
                "not confirmed from metadata alone."
            )
        if single_keys:
            supporting.append(
                f"{len(single_keys)} single-column confirmed candidate key(s) present in prepared profile."
            )
        if composite_keys:
            supporting.append(
                f"{len(composite_keys)} composite confirmed candidate key(s) present in prepared profile."
            )
        if all_exact:
            supporting.append("Prepared candidate keys report exact distinct/null verification.")
        else:
            warnings.append("Exact verification flag unavailable for one or more candidate keys.")
        if len(candidate_keys) > 1:
            warnings.append(
                "Multiple candidate keys exist; all keys are preserved without assuming one business identity."
            )
        if relationship_references:
            supporting.append(
                f"Table participates in {len(relationship_references)} recorded relationship reference(s)."
            )
        warnings.append(
            "Structural uniqueness establishes row identity only and does not prove the business meaning of one row."
        )
        return GrainAssessment(
            status="supported_structural",
            structural_identity_keys=list(candidate_keys),
            possible_grain_description=description,
            semantic_grain_confirmed=False,
            confidence=confidence,
            confidence_level=confidence_band(confidence),
            supporting_evidence=supporting,
            warnings=warnings,
        )

    if near_unique_candidates:
        confidence = 0.45
        key_labels = ["(" + ", ".join(key.column_names) + ")" for key in near_unique_candidates]
        supporting.append(
            f"{len(near_unique_candidates)} near-unique candidate(s) observed: {', '.join(key_labels)}."
        )
        if duplicate_row_count is not None and duplicate_row_count > 0:
            warnings.append(
                f"Table contains {duplicate_row_count} row(s) belonging to duplicate groups."
            )
        warnings.append(
            "No exact non-null candidate key was confirmed; row identity remains tentative."
        )
        return GrainAssessment(
            status="tentative",
            structural_identity_keys=[],
            possible_grain_description=(
                f"Near-unique column(s) {', '.join(key_labels)} suggest a tentative row identity, "
                "but duplicates or missingness prevent confirmation."
            ),
            semantic_grain_confirmed=False,
            confidence=confidence,
            confidence_level=confidence_band(confidence),
            supporting_evidence=supporting,
            warnings=warnings,
        )

    if not has_candidate_key_metadata:
        warnings.append("Candidate-key metadata is unavailable in prepared_profile.json.")
    else:
        supporting.append("Prepared candidate-key analysis reported no exact or near-unique keys.")
    if duplicate_row_count is not None and duplicate_row_count > 0:
        warnings.append(
            f"Table contains {duplicate_row_count} row(s) belonging to duplicate groups."
        )
    warnings.append("Table grain could not be inferred with sufficient structural evidence.")
    return GrainAssessment(
        status="unknown",
        structural_identity_keys=[],
        possible_grain_description=None,
        semantic_grain_confirmed=False,
        confidence=None,
        confidence_level="unknown",
        supporting_evidence=supporting,
        warnings=warnings,
    )


def _table_readiness(
    *,
    row_count: int,
    column_count: int,
    manifest_table: PreparedTableManifest,
    unavailable_metadata: Sequence[str],
    quality_warnings: Sequence[str],
    grain: GrainAssessment,
    duplicate_row_count: int | None,
) -> TableReadiness:
    if row_count == 0 or column_count == 0:
        return "empty"
    all_columns_null = all(column.null_count == row_count for column in manifest_table.column_schema)
    if all_columns_null:
        return "limited"
    if "prepared_column_statistics" in unavailable_metadata:
        return "limited"
    if (
        quality_warnings
        or unavailable_metadata
        or grain.status != "supported_structural"
        or (duplicate_row_count is not None and duplicate_row_count > 0)
    ):
        return "ready_with_warnings"
    return "ready"


def understand_table(
    *,
    table_name: str,
    manifest_table: PreparedTableManifest,
    prepared_table_profile: Mapping[str, Any] | None,
    original_table_profile: TableProfile | None = None,
    relationship_references: Sequence[str] = (),
) -> TableUnderstanding:
    """Build a domain-agnostic structural understanding of one prepared table."""
    ordered_columns = [column.name for column in manifest_table.column_schema]
    row_count = manifest_table.row_count
    column_count = manifest_table.column_count
    unavailable_metadata: list[str] = []
    quality_warnings: list[str] = []
    provenance_notes: list[str] = []

    profile = prepared_table_profile if isinstance(prepared_table_profile, Mapping) else None
    if profile is None:
        unavailable_metadata.append("prepared_table_profile")

    has_candidate_key_metadata = False
    candidate_keys: list[CandidateKeySummary] = []
    near_unique_candidates: list[CandidateKeySummary] = []
    candidate_key_analysis_status: str | None = None
    duplicate_row_count: int | None = None
    duplicate_row_percentage: float | None = None

    if profile is not None:
        if "candidate_keys" in profile:
            has_candidate_key_metadata = True
            candidate_keys = _extract_key_summaries(
                profile.get("candidate_keys"),
                ordered_columns=ordered_columns,
                classification="confirmed_candidate_key",
            )
        else:
            unavailable_metadata.append("candidate_keys")

        if "near_unique_candidates" in profile:
            near_unique_candidates = _extract_key_summaries(
                profile.get("near_unique_candidates"),
                ordered_columns=ordered_columns,
                classification="near_unique_candidate",
            )
        else:
            unavailable_metadata.append("near_unique_candidates")

        raw_ck_analysis = profile.get("candidate_key_analysis")
        if isinstance(raw_ck_analysis, Mapping) and isinstance(raw_ck_analysis.get("status"), str):
            candidate_key_analysis_status = raw_ck_analysis["status"]
            if candidate_key_analysis_status == "bounded":
                quality_warnings.append(
                    "Composite candidate-key analysis was bounded; additional composite keys may exist."
                )
        else:
            unavailable_metadata.append("candidate_key_analysis")

        duplicate_row_count = _safe_int(profile.get("duplicate_row_count"))
        duplicate_row_percentage = _safe_ratio(profile.get("duplicate_row_percentage"), upper=100.0)
        if duplicate_row_count is None:
            unavailable_metadata.append("duplicate_row_statistics")
        elif duplicate_row_count > 0:
            quality_warnings.append(
                f"Prepared table contains {duplicate_row_count} row(s) in duplicate groups."
            )

        raw_warnings = profile.get("warnings")
        if isinstance(raw_warnings, Sequence) and not isinstance(raw_warnings, (str, bytes)):
            for item in raw_warnings:
                if isinstance(item, str) and item.strip():
                    quality_warnings.append(item.strip())

        raw_columns = profile.get("columns")
        if not isinstance(raw_columns, Sequence) or isinstance(raw_columns, (str, bytes)) or not raw_columns:
            unavailable_metadata.append("prepared_column_statistics")
        else:
            has_any_stats = any(
                isinstance(col, Mapping) and (
                    "logical_type" in col or "uniqueness_ratio" in col or "unique_count" in col
                )
                for col in raw_columns
            )
            if not has_any_stats:
                unavailable_metadata.append("prepared_column_statistics")
    else:
        unavailable_metadata.extend(
            [
                "candidate_keys",
                "near_unique_candidates",
                "candidate_key_analysis",
                "duplicate_row_statistics",
                "prepared_column_statistics",
            ]
        )

    if any(column.null_count == row_count and row_count > 0 for column in manifest_table.column_schema):
        null_cols = [
            column.name for column in manifest_table.column_schema
            if column.null_count == row_count
        ]
        quality_warnings.append(
            f"Prepared table contains fully null column(s): {', '.join(null_cols)}."
        )

    if original_table_profile is not None:
        orig_names = [col.source_name for col in sorted(original_table_profile.columns, key=lambda c: c.position)]
        if orig_names != ordered_columns or original_table_profile.row_count != row_count:
            provenance_notes.append(
                "Prepared schema or row count differs from original profiling_report.json; "
                "prepared artifacts are treated as authoritative."
            )
        else:
            provenance_notes.append(
                "Prepared schema names and row count align with original profiling_report.json."
            )
            if not has_candidate_key_metadata and original_table_profile.candidate_keys:
                provenance_notes.append(
                    "Original profiling_report.json lists candidate key(s), but prepared_profile.json "
                    "omits candidate_keys; original keys are recorded for provenance only and not "
                    "promoted as verified prepared keys."
                )
        error_or_warn_findings = [
            finding for finding in original_table_profile.quality_findings
            if finding.severity in {"warning", "error"}
        ]
        if error_or_warn_findings:
            provenance_notes.append(
                f"Original profiling_report.json recorded {len(error_or_warn_findings)} "
                "warning/error quality finding(s) for this table."
            )
    else:
        unavailable_metadata.append("original_profiling_table_reference")

    sorted_rel_refs = sorted(set(relationship_references))
    grain = _assess_grain(
        row_count=row_count,
        candidate_keys=candidate_keys,
        near_unique_candidates=near_unique_candidates,
        has_candidate_key_metadata=has_candidate_key_metadata,
        duplicate_row_count=duplicate_row_count,
        relationship_references=sorted_rel_refs,
    )
    deduped_warnings = list(dict.fromkeys(quality_warnings))
    deduped_unavailable = list(dict.fromkeys(unavailable_metadata))
    deduped_provenance = list(dict.fromkeys(provenance_notes))
    readiness = _table_readiness(
        row_count=row_count,
        column_count=column_count,
        manifest_table=manifest_table,
        unavailable_metadata=deduped_unavailable,
        quality_warnings=deduped_warnings,
        grain=grain,
        duplicate_row_count=duplicate_row_count,
    )

    return TableUnderstanding(
        table_name=table_name,
        source_reference=manifest_table.source_reference,
        row_count=row_count,
        column_count=column_count,
        ordered_columns=ordered_columns,
        readiness=readiness,
        candidate_keys=candidate_keys,
        near_unique_candidates=near_unique_candidates,
        candidate_key_analysis_status=candidate_key_analysis_status,
        grain=grain,
        duplicate_row_count=duplicate_row_count,
        duplicate_row_percentage=duplicate_row_percentage,
        relationship_references=sorted_rel_refs,
        quality_warnings=deduped_warnings,
        unavailable_metadata=deduped_unavailable,
        provenance_notes=deduped_provenance,
    )
