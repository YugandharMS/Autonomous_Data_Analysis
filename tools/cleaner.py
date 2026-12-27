"""Deterministic, explicitly configured cleaning for Agent 1."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import re
import unicodedata
from typing import Any, Mapping

import pandas as pd


@dataclass(frozen=True)
class CleaningConfig:
    """Conservative transformations, all disabled by default."""

    trim_string_whitespace: bool = False
    convert_empty_strings_to_missing: bool = False
    normalize_column_names: bool = False
    parse_datetime_columns: bool = False
    drop_exact_duplicate_rows: bool = False

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not isinstance(value, bool):
                raise ValueError(f"{field.name} must be a boolean")


@dataclass(frozen=True)
class PreparedDataConfig:
    """Explicit immutable policy for prepared-data persistence."""

    trim_string_whitespace: bool = True
    convert_empty_strings_to_missing: bool = True
    parse_datetime_columns: bool = True
    normalize_column_names: bool = False
    drop_exact_duplicate_rows: bool = False
    export_prepared_csv: bool = False

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not isinstance(value, bool):
                raise ValueError(f"{field.name} must be a boolean")

    def legacy_cleaning_config(self) -> "CleaningConfig":
        return CleaningConfig(
            trim_string_whitespace=self.trim_string_whitespace,
            convert_empty_strings_to_missing=self.convert_empty_strings_to_missing,
            parse_datetime_columns=self.parse_datetime_columns,
            normalize_column_names=self.normalize_column_names,
            drop_exact_duplicate_rows=self.drop_exact_duplicate_rows,
        )


_EVENT_FIELDS = {
    "event_id", "table_name", "operation", "status", "column_position",
    "original_column_name", "result_column_name", "affected_cells",
    "affected_rows", "rows_before", "rows_after", "reason_code", "details",
}
_DATETIME_NAME = re.compile(r"(?:^|[_\W])(?:date|datetime|timestamp|time)(?:$|[_\W])|_at$", re.IGNORECASE)
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DATETIME = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:[.,]\d{1,9})?)?"
    r"(?:Z|[+-]\d{2}:?\d{2})?$"
)


def _safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _safe(item) for key, item in value.items()}
    if hasattr(value, "item"):
        try:
            return _safe(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


def _missing(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    try:
        result = pd.isna(value)
        return bool(result) if not hasattr(result, "__len__") else False
    except (TypeError, ValueError):
        return False


def _same(left: Any, right: Any) -> bool:
    if _missing(left) and _missing(right):
        return True
    if _missing(left) or _missing(right):
        return False
    try:
        result = left == right
        return bool(result) if not hasattr(result, "__len__") else False
    except (TypeError, ValueError):
        return left is right


def _replace_position(frame: pd.DataFrame, position: int, values: list[Any]) -> None:
    series = pd.Series(values, index=frame.index)
    frame.isetitem(position, series)


def _event(
    event_id: int,
    table_name: str,
    operation: str,
    status: str,
    *,
    column_position: int | None = None,
    original_column_name: Any = None,
    result_column_name: Any = None,
    affected_cells: int = 0,
    affected_rows: int | None = None,
    rows_before: int | None = None,
    rows_after: int | None = None,
    reason_code: str | None = None,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "event_id": f"cleaning_{event_id:04d}",
        "table_name": table_name,
        "operation": operation,
        "status": status,
        "column_position": column_position,
        "original_column_name": _safe(original_column_name),
        "result_column_name": _safe(result_column_name),
        "affected_cells": int(affected_cells),
        "affected_rows": affected_rows,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "reason_code": reason_code,
        "details": dict(details or {}),
    }


def _set_column(
    frame: pd.DataFrame,
    position: int,
    values: list[Any],
    *,
    preserve_string_dtype: bool = False,
) -> None:
    if preserve_string_dtype and isinstance(frame.iloc[:, position].dtype, pd.StringDtype):
        series = pd.Series(
            values,
            index=frame.index,
            dtype=frame.iloc[:, position].dtype,
        )
        frame.isetitem(position, series)
        return
    _replace_position(frame, position, values)


def _datetime_candidate(label: Any) -> bool:
    return bool(_DATETIME_NAME.search(str(label)))


def _parse_datetime_values(values: list[Any]) -> tuple[list[Any] | None, str | None]:
    candidates = [value for value in values if not _missing(value)]
    if not candidates:
        return None, "all_values_missing"
    if any(not isinstance(value, str) for value in candidates):
        return None, "mixed_scalar_types"
    if any(not (_ISO_DATE.fullmatch(value) or _ISO_DATETIME.fullmatch(value)) for value in candidates):
        return None, "non_iso_format"
    parsed: list[pd.Timestamp] = []
    try:
        parsed = [pd.Timestamp(value) for value in candidates]
    except (TypeError, ValueError):
        return None, "invalid_datetime_value"
    aware = [value.tzinfo is not None for value in parsed]
    if any(aware) and not all(aware):
        return None, "inconsistent_timezone"
    if all(aware):
        timezone_names = {str(value.tzinfo) for value in parsed}
        if len(timezone_names) != 1:
            return None, "inconsistent_timezone"
    parsed_iter = iter(parsed)
    converted = [next(parsed_iter) if not _missing(value) else value for value in values]
    return converted, None


def _normalized_label(label: Any) -> str:
    text = unicodedata.normalize("NFKC", str(label)).strip().lower()
    text = re.sub(r"[^\w]+", "_", text, flags=re.UNICODE)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "column"


def _normalized_columns(columns: pd.Index) -> list[str]:
    bases = [_normalized_label(label) for label in columns]
    reserved = set(bases)
    used: set[str] = set()
    result: list[str] = []
    for base in bases:
        candidate = base
        suffix = 2
        while candidate in used or (candidate != base and candidate in reserved):
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        result.append(candidate)
    return result


def clean_tables(
    tables: Mapping[str, pd.DataFrame],
    config: CleaningConfig | PreparedDataConfig | None = None,
    semantic_profiles: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return independently copied tables and an auditable transformation log."""
    if not isinstance(tables, Mapping):
        raise TypeError("tables must be a mapping of table names to pandas DataFrames")
    if config is None:
        cleaning_config = CleaningConfig()
    elif isinstance(config, PreparedDataConfig):
        cleaning_config = config.legacy_cleaning_config()
    elif isinstance(config, CleaningConfig):
        cleaning_config = config
    else:
        raise TypeError("config must be a CleaningConfig, PreparedDataConfig, or None")
    for table_name, frame in tables.items():
        if not isinstance(table_name, str) or not table_name.strip():
            raise ValueError("table names must be non-empty strings")
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"table '{table_name}' must be a pandas DataFrame")

    cleaned = {name: frame.copy(deep=True) for name, frame in tables.items()}
    events: list[dict[str, Any]] = []
    next_event = 1

    def add(table_name: str, operation: str, status: str, **kwargs: Any) -> None:
        nonlocal next_event
        events.append(_event(next_event, table_name, operation, status, **kwargs))
        next_event += 1

    for table_name, frame in cleaned.items():
        if cleaning_config.trim_string_whitespace or cleaning_config.convert_empty_strings_to_missing:
            for position in range(frame.shape[1]):
                column = frame.iloc[:, position]
                if isinstance(column.dtype, pd.CategoricalDtype):
                    if cleaning_config.trim_string_whitespace:
                        add(table_name, "trim_string_whitespace", "skipped",
                            column_position=position, original_column_name=frame.columns[position],
                            reason_code="categorical_column_unsupported")
                    if cleaning_config.convert_empty_strings_to_missing:
                        add(table_name, "convert_empty_strings_to_missing", "skipped",
                            column_position=position, original_column_name=frame.columns[position],
                            reason_code="categorical_column_unsupported")
                    continue
                values = column.tolist()
                if cleaning_config.trim_string_whitespace:
                    trimmed = [value.strip() if isinstance(value, str) else value for value in values]
                    changed = sum(not _same(old, new) for old, new in zip(values, trimmed))
                    if changed:
                        _set_column(
                            frame,
                            position,
                            trimmed,
                            preserve_string_dtype=True,
                        )
                    add(table_name, "trim_string_whitespace", "applied" if changed else "no_change",
                        column_position=position, original_column_name=frame.columns[position],
                        result_column_name=frame.columns[position], affected_cells=changed)
                    values = trimmed
                if cleaning_config.convert_empty_strings_to_missing:
                    converted = [pd.NA if isinstance(value, str) and not value.strip() else value for value in values]
                    changed = sum(not _same(old, new) for old, new in zip(values, converted))
                    if changed:
                        _set_column(
                            frame,
                            position,
                            converted,
                            preserve_string_dtype=True,
                        )
                    add(table_name, "convert_empty_strings_to_missing", "applied" if changed else "no_change",
                        column_position=position, original_column_name=frame.columns[position],
                        result_column_name=frame.columns[position], affected_cells=changed)

        if cleaning_config.parse_datetime_columns:
            profile_columns: dict[int, Mapping[str, Any]] = {}
            if isinstance(semantic_profiles, Mapping):
                profile_tables = semantic_profiles.get("tables", []) if isinstance(semantic_profiles, Mapping) else []
                if isinstance(profile_tables, list):
                    profile = next(
                        (
                            item for item in profile_tables
                            if isinstance(item, Mapping)
                            and str(item.get("table_name")) == table_name
                        ),
                        None,
                    )
                    if profile is not None:
                        for item in profile.get("columns", []):
                            if isinstance(item, Mapping) and isinstance(item.get("position"), int):
                                profile_columns[int(item["position"])] = item
            for position in range(frame.shape[1]):
                label = frame.columns[position]
                column = frame.iloc[:, position]
                semantic = profile_columns.get(position, {}).get("semantic_type")
                candidate = _datetime_candidate(label) or semantic == "datetime"
                if pd.api.types.is_datetime64_any_dtype(column.dtype) or not candidate:
                    continue
                values = column.tolist()
                converted, reason = _parse_datetime_values(values)
                if converted is None:
                    add(table_name, "parse_datetime_columns", "skipped",
                        column_position=position, original_column_name=label,
                        reason_code=reason or "datetime_parse_skipped")
                    continue
                changed = sum(not _same(old, new) for old, new in zip(values, converted))
                if changed:
                    _set_column(frame, position, converted)
                add(table_name, "parse_datetime_columns", "applied" if changed else "no_change",
                    column_position=position, original_column_name=label,
                    result_column_name=label, affected_cells=changed)

        if cleaning_config.normalize_column_names:
            if isinstance(frame.columns, pd.MultiIndex):
                raise ValueError(f"table '{table_name}' column normalization requires single-level columns")
            normalized = _normalized_columns(frame.columns)
            for position, (original, result) in enumerate(zip(frame.columns, normalized)):
                if original != result:
                    add(table_name, "normalize_column_names", "applied",
                        column_position=position, original_column_name=original,
                        result_column_name=result, affected_cells=0,
                        details={"rename": True})
            frame.columns = pd.Index(normalized)

        if cleaning_config.drop_exact_duplicate_rows:
            before = len(frame)
            try:
                duplicate_mask = frame.duplicated(keep="first")
            except (TypeError, ValueError):
                add(table_name, "drop_exact_duplicate_rows", "skipped",
                    rows_before=before, rows_after=before,
                    reason_code="duplicate_comparison_unsupported")
            else:
                removed = int(duplicate_mask.sum())
                frame = frame.loc[~duplicate_mask].copy()
                cleaned[table_name] = frame
                add(table_name, "drop_exact_duplicate_rows", "applied" if removed else "no_change",
                    affected_rows=removed, rows_before=before, rows_after=len(frame),
                    reason_code=None)

    operation_order = {
        "trim_string_whitespace": 0,
        "convert_empty_strings_to_missing": 1,
        "parse_datetime_columns": 2,
        "normalize_column_names": 3,
        "drop_exact_duplicate_rows": 4,
    }
    table_order = {table_name: position for position, table_name in enumerate(cleaned)}
    events.sort(key=lambda event: (
        operation_order[event["operation"]],
        table_order[event["table_name"]],
        event["column_position"] if event["column_position"] is not None else -1,
    ))
    for event_id, event in enumerate(events, start=1):
        event["event_id"] = f"cleaning_{event_id:04d}"

    summary = {
        "table_count": len(cleaned),
        "transformations_applied": sum(event["status"] == "applied" for event in events),
        "transformations_skipped": sum(event["status"] == "skipped" for event in events),
        "values_changed": sum(event["affected_cells"] for event in events),
        "rows_removed": sum(event["affected_rows"] or 0 for event in events if event["operation"] == "drop_exact_duplicate_rows"),
        "columns_renamed": sum(event["operation"] == "normalize_column_names" and event["status"] == "applied" for event in events),
    }
    return {
        "cleaned_tables": cleaned,
        "transformation_log": events,
        "summary": summary,
        "config": asdict(cleaning_config),
        "cleaning_rule_version": "cleaning_rules_1.0",
    }
