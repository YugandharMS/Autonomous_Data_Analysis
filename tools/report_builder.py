"""Deterministic assembly of Agent 1 tool outputs into the public report."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from schemas.profiling_schema import (
    SCHEMA_VERSION, AgentMetadata, CategoricalStatistics, CleaningResult,
    DatasetSummary, DatetimeStatistics, DuplicateRowStatistics,
    InputManifest, InputSourceMetadata, LLMInterpretation, NumericStatistics,
    PreprocessingSummary, ProfilingReport, Provenance, QualityFinding,
    QualityResult, RelationshipCandidate, SourceFailure, TableProfile,
    UniquenessStatistics, NullStatistics,
)

REPORT_BUILDER_VERSION = "0.1.0"


def _mapping(value: Any, label: str, *, optional: bool = False) -> Mapping[str, Any] | None:
    if value is None and optional:
        return None
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping" + (" or None" if optional else ""))
    return value


def _sequence(value: Any, label: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{label} must be a sequence")
    return value


def _validate_collection_count(value: Mapping[str, Any], key: str, label: str, length: int) -> None:
    """Validate a declared collection count before comparing it to its length."""
    if key not in value:
        return
    count = value[key]
    if type(count) is not int:
        raise ValueError(f"{label}.{key} must be a non-negative integer (Boolean values are not valid counts)")
    if count < 0:
        raise ValueError(f"{label}.{key} must be non-negative; got {count}")
    if count != length:
        raise ValueError(f"{label}.{key} ({count}) does not match collection length ({length})")


def _manifest(value: Mapping[str, Any]) -> InputManifest:
    sources = value.get("sources", [])
    failures = value.get("failed_sources", [])
    _sequence(sources, "input_manifest.sources")
    _sequence(failures, "input_manifest.failed_sources")
    mapped_sources = []
    for i, item in enumerate(sources):
        if not isinstance(item, Mapping):
            raise TypeError(f"input_manifest.sources[{i}] must be a mapping")
        fmt = item.get("source_format", item.get("format"))
        if fmt is None:
            raise ValueError(f"input_manifest.sources[{i}] is missing format/source_format")
        mapped_sources.append({
            "filename": item.get("filename"), "extension": item.get("extension"),
            "source_format": fmt,
            "sheet_name": item.get("sheet_name"),
            "file_size_bytes": item.get("file_size_bytes"),
        })
    mapped_failures = []
    for i, item in enumerate(failures):
        if not isinstance(item, Mapping):
            raise TypeError(f"input_manifest.failed_sources[{i}] must be a mapping")
        mapped_failures.append({"filename": item.get("filename"), "reason": item.get("reason")})
    count = value.get("source_count", len(mapped_sources) + len(mapped_failures))
    return InputManifest.model_validate({"source_count": count, "sources": mapped_sources, "failed_sources": mapped_failures})


def _column_stats(column: Mapping[str, Any], table: str, pos: int) -> dict[str, Any]:
    stats = column.get("statistics", {})
    if not isinstance(stats, Mapping):
        raise TypeError(f"table '{table}' column at position {pos} statistics must be a mapping")
    logical = column.get("logical_type")
    result: dict[str, Any] = {}
    if logical == "numeric":
        result["numeric"] = NumericStatistics.model_validate(stats)
    elif logical == "datetime":
        payload = dict(stats)
        if "invalid_count" not in payload and "invalid_datetime_count" in column:
            payload["invalid_count"] = column["invalid_datetime_count"]
        result["datetime"] = DatetimeStatistics.model_validate(payload)
    elif logical in {"categorical", "text", "boolean", "unknown"}:
        result["categorical"] = CategoricalStatistics.model_validate(stats)
    # logical_type is the Profiler's only semantic classification. It is copied
    # as-is; semantic confidence is unavailable and is not manufactured.
    return result


def _candidate_keys(
    value: Any,
    table: str,
    columns: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]] | None:
    if value is None:
        return []
    records = _sequence(value, f"table '{table}' candidate_keys")
    keys: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        label = f"table '{table}' candidate_keys[{index}]"
        if not isinstance(record, Mapping):
            raise TypeError(f"{label} must be a mapping")
        positions = _sequence(
            record.get("column_positions", []),
            f"{label}.column_positions",
        )
        column_ids: list[str] = []
        for position in positions:
            if type(position) is not int or not 0 <= position < len(columns):
                raise ValueError(f"{label} contains an invalid column position")
            column_ids.append(str(columns[position]["column_id"]))
        evidence = record.get("evidence", {})
        if not isinstance(evidence, Mapping):
            raise TypeError(f"{label}.evidence must be a mapping")
        keys.append({
            "column_ids": column_ids,
            "confidence": record.get("confidence"),
            "evidence": dict(evidence),
        })
    return keys


def _tables(profile_result: Mapping[str, Any]) -> tuple[list[TableProfile], dict[str, TableProfile]]:
    if "tables" not in profile_result:
        raise ValueError("profile_result is missing 'tables'")
    records = _sequence(profile_result["tables"], "profile_result.tables")
    _validate_collection_count(profile_result, "table_count", "profile_result", len(records))
    result: list[TableProfile] = []
    by_name: dict[str, TableProfile] = {}
    for ti, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise TypeError(f"profile_result.tables[{ti}] must be a mapping")
        for key in ("table_name", "row_count", "column_count", "columns"):
            if key not in rec:
                raise ValueError(f"profile_result.tables[{ti}] is missing required field '{key}'")
        name = rec["table_name"]
        if not isinstance(name, str) or not name:
            raise ValueError(f"profile_result.tables[{ti}].table_name must be a non-empty string")
        if name in by_name:
            raise ValueError(f"duplicate canonical table ID/source name '{name}'")
        columns = _sequence(rec["columns"], f"table '{name}' columns")
        if rec["column_count"] != len(columns):
            raise ValueError(f"table '{name}' column_count does not match columns length")
        mapped_cols = []
        names: Counter[str] = Counter()
        for ci, col in enumerate(columns):
            if not isinstance(col, Mapping):
                raise TypeError(f"table '{name}' columns[{ci}] must be a mapping")
            for key in ("name", "position", "dtype", "missing_count", "unique_count"):
                if key not in col:
                    raise ValueError(f"table '{name}' columns[{ci}] is missing required field '{key}'")
            position = col["position"]
            label = "" if col["name"] is None else str(col["name"])
            names[label] += 1
            cid = f"{name}::column::{position}"
            mapped = {
                "column_id": cid, "source_name": label, "position": position,
                "physical_type": col["dtype"],
                "semantic_type": col.get("semantic_type", col.get("logical_type")),
                "semantic_confidence": None,
                "nulls": {"missing_count": col["missing_count"], "missing_percentage": col.get("missing_percentage")},
                "uniqueness": {"unique_count": col["unique_count"], "uniqueness_ratio": col.get("uniqueness_ratio"), "duplicated_non_null_count": col.get("duplicated_non_null_count")},
                **_column_stats(col, name, position),
            }
            mapped_cols.append(mapped)
        table = TableProfile.model_validate({
            "table_id": name, "source_name": name, "row_count": rec["row_count"],
            "column_count": rec["column_count"], "columns": mapped_cols,
            "duplicate_rows": {
                "duplicate_row_count": rec["duplicate_row_count"],
                "extra_duplicate_row_count": rec.get("extra_duplicate_row_count"),
                "duplicate_row_percentage": rec.get("duplicate_row_percentage"),
            } if "duplicate_row_count" in rec else None,
            "candidate_keys": _candidate_keys(
                rec.get("candidate_keys", []),
                name,
                mapped_cols,
            ),
            "near_unique_candidates": _candidate_keys(
                rec.get("near_unique_candidates", []),
                name,
                mapped_cols,
            ),
            "candidate_key_analysis": dict(rec.get("candidate_key_analysis", {})),
        })
        result.append(table)
        by_name[name] = table
    return result, by_name


def _resolve_column(table: TableProfile, source: Any, side: str) -> str:
    if not isinstance(source, str) or not source:
        raise ValueError(f"relationship {side} column reference must be a non-empty string")
    ids = {c.column_id for c in table.columns}
    if source in ids:
        return source
    matches = [c for c in table.columns if c.source_name == source]
    if not matches:
        raise ValueError(f"unknown {side} column '{source}' in table '{table.table_id}'")
    if len(matches) > 1:
        raise ValueError(f"ambiguous {side} column '{source}' in table '{table.table_id}'; use explicit column_id")
    return matches[0].column_id


def _relationships(value: Mapping[str, Any], tables: Mapping[str, TableProfile]) -> list[RelationshipCandidate]:
    if "relationships" not in value:
        raise ValueError("relationship_result is missing 'relationships'")
    records = _sequence(value["relationships"], "relationship_result.relationships")
    _validate_collection_count(value, "relationship_count", "relationship_result", len(records))
    # Optional collections with distinct candidate semantics can be represented
    # by the public model and are included. Review candidates are lower-confidence
    # candidates; associative-table summaries are not relationships and are excluded.
    extras = []
    for section, count_key in (("composite_relationships", "composite_relationship_count"), ("self_relationships", "self_relationship_count"), ("review_candidates", "review_candidate_count")):
        if section in value:
            section_records = _sequence(value[section], f"relationship_result.{section}")
            _validate_collection_count(value, count_key, "relationship_result", len(section_records))
            extras.extend(section_records)
    output: list[RelationshipCandidate] = []
    seen = set()
    for i, raw in enumerate([*records, *extras]):
        if not isinstance(raw, Mapping):
            raise TypeError(f"relationship record [{i}] must be a mapping")
        parent, child = raw.get("parent_table"), raw.get("child_table")
        if parent not in tables or child not in tables:
            raise ValueError(f"relationship [{i}] references unknown table(s): {parent!r} -> {child!r}")
        pcols = _sequence(raw.get("parent_columns"), f"relationship [{i}].parent_columns")
        ccols = _sequence(raw.get("child_columns"), f"relationship [{i}].child_columns")
        mapped = {
            "parent_table": parent,
            "parent_columns": [_resolve_column(tables[parent], col, "parent") for col in pcols],
            "child_table": child,
            "child_columns": [_resolve_column(tables[child], col, "child") for col in ccols],
            "relationship_type": raw.get("relationship_type"), "confidence": raw.get("confidence"),
            "confidence_level": raw.get("confidence_level"), "evidence": raw.get("evidence", {}),
            "measurement": raw.get("measurement", {}),
        }
        model = RelationshipCandidate.model_validate(mapped)
        ident = (model.parent_table, tuple(model.parent_columns), model.child_table, tuple(model.child_columns), model.relationship_type)
        if ident not in seen:
            seen.add(ident)
            output.append(model)
    return output


def _finding_records(value: Mapping[str, Any], tables: list[TableProfile], table_by_id: Mapping[str, TableProfile]) -> tuple[list[TableProfile], list[QualityFinding]]:
    validated = QualityResult.model_validate(value)
    occurrences: Counter[str] = Counter()
    original_ids = {finding.finding_id for finding in validated.findings}
    assigned_ids: set[str] = set()
    table_findings: dict[str, list[dict[str, Any]]] = {t.table_id: [] for t in tables}
    cross: list[dict[str, Any]] = []
    col_refs: dict[tuple[str, str], list[str]] = {}
    for i, f in enumerate(validated.findings):
        owner = f.table_id
        if owner is not None and owner not in table_by_id:
            raise ValueError(f"quality finding [{i}] references unknown table '{owner}'")
        occurrences[f.finding_id] += 1
        if occurrences[f.finding_id] == 1:
            public_id = f.finding_id
        else:
            base_id = f"{f.finding_id}::{owner or 'dataset'}::{occurrences[f.finding_id]}"
            public_id = base_id
            collision_suffix = 2
            while public_id in original_ids or public_id in assigned_ids:
                public_id = f"{base_id}::{collision_suffix}"
                collision_suffix += 1
        if public_id in assigned_ids:
            raise ValueError(f"could not assign a unique public finding ID for source finding '{f.finding_id}'")
        assigned_ids.add(public_id)
        evidence = dict(f.evidence)
        if public_id != f.finding_id:
            metadata = evidence.get("report_builder", {})
            if not isinstance(metadata, Mapping):
                raise ValueError(f"quality finding [{i}] evidence.report_builder must be a mapping")
            metadata = dict(metadata)
            original_key = "original_finding_id"
            if original_key not in metadata:
                metadata[original_key] = f.finding_id
            elif metadata[original_key] != f.finding_id:
                alternate_key = "qualified_source_finding_id"
                if alternate_key in metadata and metadata[alternate_key] != f.finding_id:
                    raise ValueError(
                        f"quality finding [{i}] '{f.finding_id}' has conflicting "
                        "evidence.report_builder.original_finding_id and "
                        "evidence.report_builder.qualified_source_finding_id; "
                        "the source finding ID cannot be preserved without overwriting metadata"
                    )
                metadata[alternate_key] = f.finding_id
            evidence["report_builder"] = metadata
        resolved_columns: list[str] = []
        ambiguous = False
        if owner is not None:
            t = table_by_id[owner]
            for col in f.columns:
                matches = [c for c in t.columns if c.source_name == col]
                if not matches and col not in {c.column_id for c in t.columns}:
                    raise ValueError(f"quality finding '{f.finding_id}' references unknown column '{col}' in table '{owner}'")
                if len(matches) > 1:
                    ambiguous = True
                elif matches:
                    resolved_columns.append(matches[0].column_id)
                else:
                    resolved_columns.append(col)
        mapped = {"finding_id": public_id, "severity": f.severity, "table_id": owner,
                  "columns": list(f.columns), "message": f.message, "evidence": evidence,
                  "recommended_action": f.recommended_action, "rule_version": f.rule_version}
        if owner is None:
            cross.append(mapped)
        else:
            table_findings[owner].append(mapped)
            if not ambiguous:
                for cid in dict.fromkeys(resolved_columns):
                    col_refs[(owner, cid)] = [*col_refs.get((owner, cid), []), public_id]
    rebuilt = []
    for t in tables:
        payload = t.model_dump()
        payload["quality_findings"] = table_findings[t.table_id]
        for col in payload["columns"]:
            col["quality_findings"] = list(dict.fromkeys(col_refs.get((t.table_id, col["column_id"]), [])))
        rebuilt.append(TableProfile.model_validate(payload))
    return rebuilt, [QualityFinding.model_validate(item) for item in cross]


def _cleaning(value: Mapping[str, Any]) -> CleaningResult:
    return CleaningResult.model_validate({k: value[k] for k in ("transformation_log", "summary", "config", "cleaning_rule_version") if k in value})


def _normalize_recommendations(value: Mapping[str, Any], tables: Mapping[str, TableProfile]) -> dict[str, Any]:
    payload = dict(value)
    recommendations = _sequence(payload.get("recommendations", []), "preprocessing.recommendations")
    normalized = []
    for i, rec in enumerate(recommendations):
        if not isinstance(rec, Mapping):
            raise TypeError(f"preprocessing.recommendations[{i}] must be a mapping")
        item = dict(rec)
        tid = item.get("table_id")
        if tid is not None:
            if tid not in tables:
                raise ValueError(f"preprocessing.recommendations[{i}] references unknown table '{tid}'")
            item["columns"] = [_resolve_column(tables[tid], c, "preprocessing") for c in item.get("columns", [])]
        normalized.append(item)
    payload["recommendations"] = normalized
    return payload


def build_profiling_report(
    *, run_id: str, agent_metadata: Mapping[str, Any], input_manifest: Mapping[str, Any],
    profile_result: Mapping[str, Any], relationship_result: Mapping[str, Any],
    quality_result: Mapping[str, Any], provenance: Mapping[str, Any],
    cleaning_result: Mapping[str, Any] | None = None,
    preprocessing: Mapping[str, Any] | None = None,
    llm_interpretation: Mapping[str, Any] | None = None,
) -> ProfilingReport:
    """Assemble deterministic tool outputs and validate the public report."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty, non-whitespace string")
    agent_metadata = _mapping(agent_metadata, "agent_metadata")  # type: ignore[assignment]
    input_manifest = _mapping(input_manifest, "input_manifest")  # type: ignore[assignment]
    profile_result = _mapping(profile_result, "profile_result")  # type: ignore[assignment]
    relationship_result = _mapping(relationship_result, "relationship_result")  # type: ignore[assignment]
    quality_result = _mapping(quality_result, "quality_result")  # type: ignore[assignment]
    provenance = _mapping(provenance, "provenance")  # type: ignore[assignment]
    cleaning_result = _mapping(cleaning_result, "cleaning_result", optional=True)
    preprocessing = _mapping(preprocessing, "preprocessing", optional=True)
    llm_interpretation = _mapping(llm_interpretation, "llm_interpretation", optional=True)
    agent = AgentMetadata.model_validate(agent_metadata)
    manifest = _manifest(input_manifest)
    tables, by_id = _tables(profile_result)
    relationships = _relationships(relationship_result, by_id)
    validated_quality = QualityResult.model_validate(quality_result)
    tables, cross_findings = _finding_records(quality_result, tables, by_id)
    cleaning = _cleaning(cleaning_result) if cleaning_result is not None else None
    prep_payload = _normalize_recommendations(preprocessing, by_id) if preprocessing is not None else None
    if prep_payload is not None and "applied_cleaning" in prep_payload and cleaning is not None:
        embedded = CleaningResult.model_validate(prep_payload["applied_cleaning"])
        if embedded != cleaning:
            raise ValueError("preprocessing.applied_cleaning conflicts with cleaning_result")
    if cleaning is not None:
        if prep_payload is None:
            prep_payload = {"recommendations": [], "applied_cleaning": cleaning.model_dump()}
        else:
            prep_payload.setdefault("applied_cleaning", cleaning.model_dump())
    prep = PreprocessingSummary.model_validate(prep_payload) if prep_payload is not None else None
    llm = LLMInterpretation.model_validate(llm_interpretation) if llm_interpretation is not None else None
    if llm is not None:
        source_id_counts = Counter(f.finding_id for f in validated_quality.findings)
        ambiguous_priorities = [fid for fid in llm.priority_findings if source_id_counts[fid] > 1]
        if ambiguous_priorities:
            raise ValueError(f"llm_interpretation.priority_findings contains ambiguous original finding IDs: {ambiguous_priorities}")
    prov_payload = dict(provenance)
    versions = prov_payload.get("tool_versions", {})
    if not isinstance(versions, Mapping):
        raise TypeError("provenance.tool_versions must be a mapping")
    versions = dict(versions)
    existing = versions.get("report_builder")
    if existing is not None and existing != REPORT_BUILDER_VERSION:
        raise ValueError(f"provenance.tool_versions['report_builder'] conflicts with running version {REPORT_BUILDER_VERSION}")
    versions["report_builder"] = REPORT_BUILDER_VERSION
    prov_payload["tool_versions"] = versions
    prov = Provenance.model_validate(prov_payload)
    dataset = DatasetSummary(
        table_count=len(tables), total_rows=sum(t.row_count for t in tables),
        total_columns=sum(t.column_count for t in tables), relationship_count=len(relationships),
    )
    return ProfilingReport.model_validate({
        "schema_version": SCHEMA_VERSION, "run_id": run_id, "agent": agent,
        "input": manifest, "dataset": dataset, "tables": tables,
        "relationships": relationships, "cross_table_findings": cross_findings,
        "preprocessing": prep, "llm_interpretation": llm, "provenance": prov,
    })
