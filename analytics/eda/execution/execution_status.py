"""Execution configuration, status helpers, deterministic IDs, and JSON safety."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from schemas.eda_schema import (
    EDAErrorInfo,
    EDAExecutionMode,
    EDAExecutionRecord,
    EDAExecutionStatus,
    EDAProvenance,
    EDATaskSpec,
)


class EDAFailureError(RuntimeError):
    """Raised when a run-level EDA foundation check or persistence step fails."""

    def __init__(self, stage: str, message: str, *, cause: Exception | None = None) -> None:
        super().__init__(f"{stage} failed: {message}")
        self.stage = stage
        if cause is not None:
            self.__cause__ = cause


@dataclass(frozen=True)
class EDAExecutionConfig:
    """Execution and bounded Phase 3.2 descriptive-analysis controls."""

    enabled: bool = True
    continue_on_task_error: bool = True
    verify_checksum: bool = True
    record_execution_metadata: bool = True
    record_unsupported_as_skipped: bool = True
    max_loaded_tables: int = 1
    include_conditional_candidates: bool = False
    persist_diagnostics: bool = False
    quantile_interpolation: str = "linear"
    variance_ddof: int = 1
    minimum_rows_for_skewness: int = 3
    minimum_rows_for_kurtosis: int = 4
    maximum_tied_modes: int = 5
    top_n_categories: int = 10
    rare_category_max_count: int = 5
    rare_category_max_percentage: float = 1.0
    maximum_cardinality_for_entropy: int = 10000
    maximum_rare_categories: int = 100
    maximum_missingness_pattern_rows: int = 10000
    maximum_missingness_pattern_columns: int = 20
    maximum_pairwise_missingness_columns: int = 50
    maximum_missingness_patterns: int = 20
    row_completeness_chunk_size: int = 10000
    histogram_bins: int = 20
    maximum_histogram_bins: int = 100
    skewness_threshold: float = 0.5

    def __post_init__(self) -> None:
        bool_fields = (
            "enabled",
            "continue_on_task_error",
            "verify_checksum",
            "record_execution_metadata",
            "record_unsupported_as_skipped",
            "include_conditional_candidates",
            "persist_diagnostics",
        )
        for field_name in bool_fields:
            if not isinstance(getattr(self, field_name), bool):
                raise ValueError(f"{field_name} must be a boolean")
        if (
            isinstance(self.max_loaded_tables, bool)
            or not isinstance(self.max_loaded_tables, int)
            or self.max_loaded_tables < 1
        ):
            raise ValueError("max_loaded_tables must be a positive integer")
        if self.quantile_interpolation not in {"linear", "lower", "higher", "midpoint", "nearest"}:
            raise ValueError("quantile_interpolation must be a supported pandas interpolation method")
        integer_limits = (
            "minimum_rows_for_skewness",
            "minimum_rows_for_kurtosis",
            "maximum_tied_modes",
            "top_n_categories",
            "maximum_cardinality_for_entropy",
            "maximum_rare_categories",
            "maximum_missingness_pattern_rows",
            "maximum_missingness_pattern_columns",
            "maximum_pairwise_missingness_columns",
            "maximum_missingness_patterns",
            "row_completeness_chunk_size",
            "histogram_bins",
            "maximum_histogram_bins",
        )
        for field_name in integer_limits:
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field_name} must be a positive integer")
        maximums = {
            "minimum_rows_for_skewness": 1000000,
            "minimum_rows_for_kurtosis": 1000000,
            "maximum_tied_modes": 100,
            "top_n_categories": 100,
            "maximum_cardinality_for_entropy": 1000000,
            "maximum_rare_categories": 1000,
            "maximum_missingness_pattern_rows": 1000000,
            "maximum_missingness_pattern_columns": 64,
            "maximum_pairwise_missingness_columns": 200,
            "maximum_missingness_patterns": 1000,
            "row_completeness_chunk_size": 100000,
            "histogram_bins": 1000,
            "maximum_histogram_bins": 1000,
        }
        for field_name, maximum in maximums.items():
            if getattr(self, field_name) > maximum:
                raise ValueError(f"{field_name} must not exceed {maximum}")
        if isinstance(self.variance_ddof, bool) or not isinstance(self.variance_ddof, int) or self.variance_ddof < 0:
            raise ValueError("variance_ddof must be a non-negative integer")
        if self.histogram_bins > self.maximum_histogram_bins:
            raise ValueError("histogram_bins must not exceed maximum_histogram_bins")
        for field_name in ("rare_category_max_percentage", "skewness_threshold"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{field_name} must be finite")
        if not 0.0 <= self.rare_category_max_percentage <= 100.0:
            raise ValueError("rare_category_max_percentage must be within [0, 100]")
        if self.skewness_threshold < 0.0:
            raise ValueError("skewness_threshold must be non-negative")
        if (
            isinstance(self.rare_category_max_count, bool)
            or not isinstance(self.rare_category_max_count, int)
            or self.rare_category_max_count < 0
        ):
            raise ValueError("rare_category_max_count must be a non-negative integer")


def sanitize_error_message(exc: Exception, *, max_length: int = 300) -> str:
    """Return a concise single-line error message suitable for persisted artifacts."""
    raw = str(exc).strip() or type(exc).__name__
    first_line = raw.splitlines()[0].strip() or type(exc).__name__
    if len(first_line) > max_length:
        return first_line[: max_length - 3] + "..."
    return first_line


def make_json_safe(value: Any) -> Any:
    """Convert common Python, NumPy, pandas, and Path values into strict JSON values."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return value.isoformat()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, np.ndarray):
        return [make_json_safe(item) for item in value.tolist()]
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return {str(key): make_json_safe(val) for key, val in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        if isinstance(value, set):
            items.sort(key=lambda item: str(item))
        return [make_json_safe(item) for item in items]
    if isinstance(value, pd.DataFrame) or isinstance(value, pd.Series):
        raise TypeError("DataFrames and Series must not be serialized into EDA JSON artifacts")
    return str(value)


def build_task_id(
    *,
    run_id: str,
    source_candidate_id: str,
    analysis_family: str,
    table_scope: Sequence[str],
    required_columns: Mapping[str, Sequence[str]],
) -> str:
    """Generate a deterministic, collision-resistant SHA-256 task identifier."""
    canonical = json.dumps(
        {
            "run_id": run_id,
            "source_candidate_id": source_candidate_id,
            "analysis_family": analysis_family,
            "table_scope": sorted(table_scope),
            "required_columns": {
                table: sorted(cols)
                for table, cols in sorted(required_columns.items(), key=lambda item: item[0])
            },
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"eda_task__{analysis_family}__{digest}"


def build_execution_record(
    *,
    task: EDATaskSpec,
    status: EDAExecutionStatus,
    run_id: str,
    prepared_data_manifest_ref: str,
    prepared_file_references: Mapping[str, str],
    result_payload: Mapping[str, object] | None = None,
    skip_reason: str | None = None,
    error: EDAErrorInfo | None = None,
    warnings: Sequence[str] = (),
    limitations: Sequence[str] = (),
    duration_ms: float | None = None,
    execution_mode: EDAExecutionMode = "not_executed",
    algorithm_id: str | None = None,
    algorithm_version: str | None = None,
) -> EDAExecutionRecord:
    """Construct a validated EDAExecutionRecord with consistent provenance."""
    safe_payload = make_json_safe(dict(result_payload)) if result_payload is not None else None
    safe_params = make_json_safe(task.parameters)
    target_table = task.table_scope[0] if len(task.table_scope) == 1 else None
    provenance = EDAProvenance(
        run_id=run_id,
        source_candidate_id=task.source_candidate_id,
        prepared_data_manifest=prepared_data_manifest_ref,
        prepared_file_references=dict(sorted(prepared_file_references.items())),
        algorithm_id=algorithm_id,
        algorithm_version=algorithm_version,
        execution_mode=execution_mode,
        parameters=safe_params if isinstance(safe_params, dict) else {},
    )
    return EDAExecutionRecord(
        task_id=task.task_id,
        source_candidate_id=task.source_candidate_id,
        analysis_family=task.analysis_family,
        target_table=target_table,
        target_tables=list(task.table_scope),
        target_columns={
            table: list(cols)
            for table, cols in sorted(task.required_columns.items())
        },
        status=status,
        result_payload=safe_payload,
        skip_reason=skip_reason,
        error=error,
        warnings=list(dict.fromkeys(warnings)),
        limitations=list(dict.fromkeys(limitations)),
        duration_ms=duration_ms,
        execution_mode=execution_mode,
        provenance=provenance,
    )
