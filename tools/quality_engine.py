"""Deterministic quality findings for Agent 1."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
import re
from typing import Any, Literal, Mapping, Sequence


Severity = Literal["info", "warning", "error"]


@dataclass(frozen=True)
class QualityConfig:
    missing_info_threshold: float = 0.0
    missing_warning_threshold: float = 0.05
    missing_error_threshold: float = 0.20
    duplicate_info_threshold: float = 0.01
    duplicate_warning_threshold: float = 0.05
    duplicate_error_threshold: float = 0.20
    invalid_datetime_info_threshold: float = 0.0
    invalid_datetime_warning_threshold: float = 0.05
    invalid_datetime_error_threshold: float = 0.20
    infinite_value_warning_threshold: float = 0.0
    infinite_value_error_threshold: float = 0.20
    relationship_warning_threshold: float = 0.95
    relationship_error_threshold: float = 0.80
    parent_uniqueness_warning_threshold: float = 0.80
    parent_uniqueness_error_threshold: float = 0.50
    missingness_enabled: bool = True

    def __post_init__(self) -> None:
        threshold_names = [
            field.name for field in fields(self)
            if field.name != "missingness_enabled"
        ]
        if not isinstance(self.missingness_enabled, bool):
            raise ValueError("missingness_enabled must be a boolean")
        for name in threshold_names:
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        orderings = (
            ("missing_info_threshold", "missing_warning_threshold", "missing_error_threshold"),
            ("duplicate_info_threshold", "duplicate_warning_threshold", "duplicate_error_threshold"),
            (
                "invalid_datetime_info_threshold",
                "invalid_datetime_warning_threshold",
                "invalid_datetime_error_threshold",
            ),
            ("infinite_value_warning_threshold", "infinite_value_error_threshold"),
            ("relationship_error_threshold", "relationship_warning_threshold"),
            ("parent_uniqueness_error_threshold", "parent_uniqueness_warning_threshold"),
        )
        for names in orderings:
            values = [getattr(self, name) for name in names]
            if values != sorted(values):
                raise ValueError(f"{' <= '.join(names)} must be non-decreasing")


def _build_quality_finding(
    *,
    finding_id: str,
    severity: Severity,
    table_id: str | None = None,
    columns: Sequence[str] = (),
    message: str,
    evidence: Mapping[str, Any] | None = None,
    recommended_action: str | None = None,
    rule_version: str = "quality_rules_1.0",
) -> dict[str, Any]:
    """Build one deterministic, JSON-ready quality finding."""
    return {
        "finding_id": str(finding_id),
        "severity": severity,
        "table_id": str(table_id) if table_id is not None else None,
        "columns": [str(column) for column in columns],
        "message": str(message),
        "evidence": dict(evidence) if evidence is not None else {},
        "recommended_action": (
            str(recommended_action) if recommended_action is not None else None
        ),
        "rule_version": str(rule_version),
    }


_SEVERITY_RANK = {"error": 0, "warning": 1, "info": 2}
_IDENTIFIER_TOKEN_RE = re.compile(r"(?:^|[_\W])(id|identifier|key|code)(?:$|[_\W])", re.IGNORECASE)


def _json_value(value: Any) -> Any:
    """Convert common profiler scalar values to JSON-safe Python values."""
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        try:
            return _json_value(value.item())
        except (ValueError, TypeError):
            pass
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return str(value)


def _threshold_severity(
    rate: float,
    info: float,
    warning: float,
    error: float,
) -> Severity | None:
    if rate >= error:
        return "error"
    if rate >= warning:
        return "warning"
    if rate >= info:
        return "info"
    return None


def _table_profiles(profiles: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    if not isinstance(profiles, Mapping):
        raise ValueError("profiles must be a mapping returned by profile_tables")
    tables = profiles.get("tables")
    if tables is None:
        raise ValueError("profiles must contain a 'tables' sequence")
    if not isinstance(tables, Sequence) or isinstance(tables, (str, bytes)):
        raise ValueError("profiles['tables'] must be a sequence")
    result: list[Mapping[str, Any]] = []
    for index, table in enumerate(tables):
        if not isinstance(table, Mapping):
            raise ValueError(f"profile at index {index} must be a mapping")
        if "table_name" not in table or "row_count" not in table or "column_count" not in table:
            raise ValueError(f"profile at index {index} is missing required table metadata")
        columns = table.get("columns", [])
        if not isinstance(columns, Sequence) or isinstance(columns, (str, bytes)):
            raise ValueError(f"profile '{table['table_name']}' columns must be a sequence")
        result.append(table)
    return sorted(result, key=lambda table: str(table["table_name"]))


def _relationship_records(relationships: Sequence[Mapping[str, Any]]) -> Sequence[Mapping[str, Any]]:
    if isinstance(relationships, Mapping):
        relationships = relationships.get("relationships", [])
    if not isinstance(relationships, Sequence) or isinstance(relationships, (str, bytes)):
        raise ValueError("relationships must be a sequence or relationship-engine result mapping")
    if not all(isinstance(item, Mapping) for item in relationships):
        raise ValueError("each relationship must be a mapping")
    return relationships


def evaluate(
    profiles: Mapping[str, Any],
    relationships: Sequence[Mapping[str, Any]],
    config: QualityConfig | None = None,
) -> dict[str, Any]:
    """Evaluate deterministic quality rules over profiler and relationship facts."""
    quality_config = QualityConfig() if config is None else config
    if not isinstance(quality_config, QualityConfig):
        raise ValueError("config must be a QualityConfig or None")
    table_profiles = _table_profiles(profiles)
    relationship_records = _relationship_records(relationships)
    findings: list[dict[str, Any]] = []

    def add(**kwargs: Any) -> None:
        findings.append(_build_quality_finding(**kwargs))

    for table in table_profiles:
        table_id = str(table["table_name"])
        row_count = table["row_count"]
        column_count = table["column_count"]
        if not isinstance(row_count, int) or isinstance(row_count, bool) or row_count < 0:
            raise ValueError(f"profile '{table_id}' has invalid row_count")
        if not isinstance(column_count, int) or isinstance(column_count, bool) or column_count < 0:
            raise ValueError(f"profile '{table_id}' has invalid column_count")
        if row_count == 0:
            add(finding_id="table_zero_rows", severity="error", table_id=table_id, columns=[],
                message=f"Table '{table_id}' contains no rows.",
                evidence={"row_count": 0, "column_count": column_count},
                recommended_action="Provide or verify the source data before downstream analysis.")
        if column_count == 0:
            add(finding_id="table_zero_columns", severity="error", table_id=table_id, columns=[],
                message=f"Table '{table_id}' contains no columns.",
                evidence={"row_count": row_count, "column_count": 0},
                recommended_action="Verify the source schema before downstream analysis.")
        if table.get("has_duplicate_column_names"):
            add(finding_id="duplicate_column_names", severity="warning", table_id=table_id, columns=[],
                message=f"Table '{table_id}' contains duplicate column names.",
                evidence={"duplicate_column_names": _json_value(table.get("duplicate_column_names", [])),
                          "duplicate_column_label_count": _json_value(table.get("duplicate_column_label_count", 0))},
                recommended_action="Resolve ambiguous column names before downstream modeling or reporting.")
        if row_count == 0 or column_count == 0:
            continue
        duplicate_rate = table.get("duplicate_row_percentage")
        if duplicate_rate is not None:
            rate = float(duplicate_rate) / 100
            severity = _threshold_severity(rate, quality_config.duplicate_info_threshold,
                                           quality_config.duplicate_warning_threshold,
                                           quality_config.duplicate_error_threshold)
            if severity is not None:
                add(finding_id="duplicate_rows", severity=severity, table_id=table_id, columns=[],
                    message=f"Table '{table_id}' contains duplicate rows.",
                    evidence={"duplicate_row_count": _json_value(table.get("duplicate_row_count", 0)),
                              "extra_duplicate_row_count": _json_value(table.get("extra_duplicate_row_count", 0)),
                              "duplicate_row_percentage": _json_value(duplicate_rate), "row_count": row_count},
                    recommended_action="Investigate duplicate records before downstream analysis.")
        for column in sorted(table.get("columns", []), key=lambda item: (str(item.get("name", "")), int(item.get("position", 0)))):
            name = str(column.get("name", ""))
            missing_count = column.get("missing_count")
            if missing_count is None:
                continue
            missing_count = int(missing_count)
            missing_rate = missing_count / row_count
            if not quality_config.missingness_enabled:
                pass
            elif missing_count == row_count:
                add(finding_id="column_all_null", severity="error", table_id=table_id, columns=[name],
                    message=f"Column '{name}' is entirely null.",
                    evidence={"row_count": row_count, "missing_count": missing_count, "missing_rate": 1.0},
                    recommended_action="Investigate whether the column is required; otherwise exclude it through an explicit preprocessing policy.")
            elif missing_count > 0:
                severity = _threshold_severity(missing_rate, quality_config.missing_info_threshold,
                                               quality_config.missing_warning_threshold,
                                               quality_config.missing_error_threshold)
                if severity is not None:
                    add(finding_id="missing_rate_high", severity=severity, table_id=table_id, columns=[name],
                        message=f"Column '{name}' contains {missing_rate:.1%} missing values.",
                        evidence={"missing_count": missing_count, "missing_rate": missing_rate, "row_count": row_count},
                        recommended_action="Investigate source completeness before downstream analysis.")
                if missing_rate >= quality_config.missing_warning_threshold and _IDENTIFIER_TOKEN_RE.search(name):
                    id_severity: Severity = "error" if missing_rate >= quality_config.missing_error_threshold else "warning"
                    add(finding_id="identifier_missing_values", severity=id_severity, table_id=table_id, columns=[name],
                        message=f"Identifier-like column '{name}' contains {missing_rate:.1%} missing values.",
                        evidence={"column_name": name, "missing_count": missing_count, "missing_rate": missing_rate,
                                  "identifier_token_evidence": _IDENTIFIER_TOKEN_RE.findall(name.lower())},
                        recommended_action="Investigate identifier completeness before relationship or modeling work.")
            if column.get("constant") is True:
                add(finding_id="constant_column", severity="warning", table_id=table_id, columns=[name],
                    message=f"Column '{name}' contains a constant value.",
                    evidence={"unique_count": _json_value(column.get("unique_count")),
                              "non_null_count": row_count - missing_count, "constant": True},
                    recommended_action="Review whether the column provides analytical value before downstream analysis.")
            if column.get("logical_type") == "datetime":
                invalid_count = column.get("invalid_datetime_count")
                if invalid_count is not None and int(invalid_count) > 0:
                    non_null_count = row_count - missing_count
                    if non_null_count:
                        invalid_rate = int(invalid_count) / non_null_count
                        severity = _threshold_severity(invalid_rate, quality_config.invalid_datetime_info_threshold,
                                                       quality_config.invalid_datetime_warning_threshold,
                                                       quality_config.invalid_datetime_error_threshold)
                        if severity is not None:
                            add(finding_id="invalid_datetime_values", severity=severity, table_id=table_id, columns=[name],
                                message=f"Column '{name}' contains invalid datetime values.",
                                evidence={"invalid_datetime_count": int(invalid_count), "invalid_datetime_rate": invalid_rate,
                                          "missing_count": missing_count, "non_null_count": non_null_count},
                                recommended_action="Investigate invalid datetime values before time-based analysis.")
            statistics = column.get("statistics")
            if column.get("logical_type") == "numeric" and isinstance(statistics, Mapping):
                infinite_count = statistics.get("infinite_count")
                non_null_count = statistics.get("count")
                if infinite_count is not None and non_null_count:
                    infinite_count = int(infinite_count)
                    if infinite_count > 0:
                        infinite_rate = infinite_count / int(non_null_count)
                        if infinite_rate >= quality_config.infinite_value_error_threshold:
                            severity: Severity | None = "error"
                        elif infinite_rate >= quality_config.infinite_value_warning_threshold:
                            severity = "warning"
                        else:
                            severity = None
                        if severity is not None:
                            add(finding_id="infinite_numeric_values", severity=severity, table_id=table_id, columns=[name],
                                message=f"Column '{name}' contains infinite numeric values.",
                                evidence={"infinite_count": infinite_count, "infinite_rate": infinite_rate,
                                          "non_null_count": int(non_null_count)},
                                recommended_action="Investigate infinite numeric values before downstream analysis.")

    for relationship in relationship_records:
        parent_table = str(relationship.get("parent_table", ""))
        child_table = str(relationship.get("child_table", ""))
        parent_columns = [str(value) for value in relationship.get("parent_columns", [])]
        child_columns = [str(value) for value in relationship.get("child_columns", [])]
        measurement = relationship.get("measurement")
        evidence = relationship.get("evidence")
        if not isinstance(measurement, Mapping):
            measurement = {}
        if not isinstance(evidence, Mapping):
            evidence = {}
        child_coverage = measurement.get("child_coverage")
        if child_coverage is not None and float(child_coverage) < quality_config.relationship_warning_threshold:
            coverage = float(child_coverage)
            severity: Severity = "error" if coverage < quality_config.relationship_error_threshold else "warning"
            add(finding_id="relationship_partial_child_coverage", severity=severity, table_id=child_table,
                columns=child_columns,
                message=f"The inferred relationship {parent_table}.{'.'.join(parent_columns)} -> {child_table}.{'.'.join(child_columns)} has {coverage:.1%} child coverage.",
                evidence={"parent_table": parent_table, "parent_columns": parent_columns, "child_table": child_table,
                          "child_columns": child_columns, "child_coverage": coverage, "unmatched_fraction": 1.0 - coverage},
                recommended_action="Investigate unmatched child references before relying on this relationship for downstream modeling.")
        parent_uniqueness = evidence.get("parent_uniqueness")
        if parent_uniqueness is not None and float(parent_uniqueness) < quality_config.parent_uniqueness_warning_threshold:
            uniqueness = float(parent_uniqueness)
            severity = "error" if uniqueness < quality_config.parent_uniqueness_error_threshold else "warning"
            add(finding_id="relationship_parent_key_not_unique", severity=severity, table_id=parent_table,
                columns=parent_columns,
                message=f"The inferred parent key {parent_table}.{'.'.join(parent_columns)} is only {uniqueness:.1%} unique.",
                evidence={"parent_table": parent_table, "parent_columns": parent_columns,
                          "parent_uniqueness": uniqueness,
                          "configured_warning_threshold": quality_config.parent_uniqueness_warning_threshold,
                          "configured_error_threshold": quality_config.parent_uniqueness_error_threshold},
                recommended_action="Investigate whether the referenced parent columns uniquely identify parent records before semantic modeling.")
        for side, key in (("parent", "parent_soft_nulls"), ("child", "child_soft_nulls")):
            sentinel = measurement.get(key)
            if isinstance(sentinel, Mapping) and sentinel.get("detected") is True:
                add(finding_id="relationship_sentinel_values", severity="warning",
                    table_id=parent_table if side == "parent" else child_table,
                    columns=parent_columns if side == "parent" else child_columns,
                    message=f"The inferred relationship contains {side}-side sentinel values.",
                    evidence={"side": side, "values": _json_value(sentinel.get("values", [])),
                              "count": _json_value(sentinel.get("count", 0)),
                              "share": _json_value(sentinel.get("share", 0.0))},
                    recommended_action="Investigate sentinel values before relying on this relationship for downstream modeling.")

    unique_findings: dict[tuple[Any, ...], dict[str, Any]] = {}
    for finding in findings:
        identity = (finding["finding_id"], finding["table_id"], tuple(finding["columns"]),
                    repr(finding["evidence"]))
        unique_findings[identity] = finding
    findings = sorted(unique_findings.values(), key=lambda finding: (
        _SEVERITY_RANK[finding["severity"]], str(finding["table_id"] or ""),
        tuple(finding["columns"]), finding["finding_id"], repr(finding["evidence"])))
    severity_counts = {severity: sum(item["severity"] == severity for item in findings)
                       for severity in ("error", "warning", "info")}
    return {"finding_count": len(findings), "severity_counts": severity_counts, "findings": findings}