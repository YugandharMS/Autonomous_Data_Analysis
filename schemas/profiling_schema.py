"""
Pydantic schemas for Agent 1 — Ingestion & Data Profiling.

This module defines the versioned data contracts for Agent 1's
profiling reports and associated metadata.

Responsibilities:
- Validate profiling artifact structures.
- Define reusable models for tables, columns, relationships,
  quality findings, cleaning metadata, and the complete report.
- Enforce required fields, types, and applicable constraints.
- Support reliable serialization for downstream agents.

This module must not:
- Load CSV files.
- Calculate profiling statistics.
- Modify DataFrames or perform cleaning.
- Discover relationships.
- Call an LLM.
- Write artifacts to disk.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import (
    BaseModel,
    Field,
    StrictInt,
    field_validator,
    model_validator,
)


# ---------------------------------------------------------------------------
# Group A: Version and agent metadata
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0"
"""Single source of truth for the public profiling-schema version."""


class AgentMetadata(BaseModel):
    """Identifying information for the profiling agent."""

    model_config = {"extra": "forbid"}

    agent_name: str = Field(
        ..., min_length=1, description="Name of the profiling agent."
    )
    agent_version: str = Field(
        ..., min_length=1, description="Implementation version of the agent."
    )


# ---------------------------------------------------------------------------
# Group B: Input source metadata and manifest
# ---------------------------------------------------------------------------


class InputSourceMetadata(BaseModel):
    """Metadata for a single discovered input source file."""

    model_config = {"extra": "forbid"}

    filename: str = Field(..., min_length=1, description="Source file name.")
    extension: str = Field(..., min_length=1, description="File extension including dot.")
    source_format: str = Field(
        ..., min_length=1, description="Logical format, e.g. 'csv' or 'excel'."
    )
    sheet_name: Optional[str] = Field(
        default=None, description="Sheet name for Excel sources."
    )
    file_size_bytes: Optional[StrictInt] = Field(
        default=None, ge=0, description="File size in bytes."
    )


class SourceFailure(BaseModel):
    """A source that failed to load."""

    model_config = {"extra": "forbid"}

    filename: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)


class InputManifest(BaseModel):
    """Manifest of all input sources for a profiling run."""

    model_config = {"extra": "forbid"}

    source_count: StrictInt = Field(..., ge=0, description="Number of source entries.")
    sources: List[InputSourceMetadata] = Field(
        default_factory=list, description="Discovered source descriptions."
    )
    failed_sources: List[SourceFailure] = Field(
        default_factory=list, description="Sources that could not be loaded."
    )

    @model_validator(mode="after")
    def _validate_source_count(self) -> "InputManifest":
        total = len(self.sources) + len(self.failed_sources)
        if self.source_count != total:
            raise ValueError(
                f"source_count ({self.source_count}) must equal "
                f"len(sources) + len(failed_sources) ({total})"
            )
        return self


# ---------------------------------------------------------------------------
# Group C: Null, uniqueness, and duplicate statistics
# ---------------------------------------------------------------------------

def _validate_finite_float(value: Optional[float], field_name: str) -> Optional[float]:
    """Reject NaN and infinity for a finite-only float field."""
    if value is not None and not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value}")
    return value


# ISO-8601 pattern covering common formats (with optional fractional seconds
# and timezone offset or Z). This intentionally rejects clearly malformed
# strings while remaining permissive enough for real-world ISO-8601 variants.
_ISO8601_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}"           # date part
    r"[T ]\d{2}:\d{2}:\d{2}"        # time part
    r"(?:\.\d+)?"                    # optional fractional seconds
    r"(?:Z|[+-]\d{2}:\d{2})$"       # timezone (required)
)


class NullStatistics(BaseModel):
    """Missing-value counts and rates for a column."""

    model_config = {"extra": "forbid"}

    missing_count: StrictInt = Field(..., ge=0)
    missing_percentage: Optional[float] = Field(default=None, ge=0.0, le=100.0)

    @field_validator("missing_percentage", mode="before")
    @classmethod
    def _finite_missing_pct(cls, v: Any) -> Any:
        return _validate_finite_float(v, "missing_percentage") if isinstance(v, (int, float)) or v is None else v


class UniquenessStatistics(BaseModel):
    """Distinct-value counts and uniqueness rate for a column."""

    model_config = {"extra": "forbid"}

    unique_count: StrictInt = Field(..., ge=0)
    uniqueness_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    duplicated_non_null_count: Optional[StrictInt] = Field(default=None, ge=0)

    @field_validator("uniqueness_ratio", mode="before")
    @classmethod
    def _finite_uniqueness(cls, v: Any) -> Any:
        return _validate_finite_float(v, "uniqueness_ratio") if isinstance(v, (int, float)) or v is None else v


class DuplicateRowStatistics(BaseModel):
    """Duplicate-row information for a table."""

    model_config = {"extra": "forbid"}

    duplicate_row_count: StrictInt = Field(..., ge=0)
    extra_duplicate_row_count: Optional[StrictInt] = Field(default=None, ge=0)
    duplicate_row_percentage: Optional[float] = Field(default=None, ge=0.0, le=100.0)

    @field_validator("duplicate_row_percentage", mode="before")
    @classmethod
    def _finite_dup_pct(cls, v: Any) -> Any:
        return _validate_finite_float(v, "duplicate_row_percentage") if isinstance(v, (int, float)) or v is None else v


# ---------------------------------------------------------------------------
# Group D: Numeric, categorical, and datetime statistics
# ---------------------------------------------------------------------------


class NumericStatistics(BaseModel):
    """Statistics for a numeric column."""

    model_config = {"extra": "forbid"}

    count: StrictInt = Field(..., ge=0)
    missing_count: StrictInt = Field(..., ge=0)
    finite_count: StrictInt = Field(..., ge=0)
    infinite_count: StrictInt = Field(..., ge=0)
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    mean: Optional[float] = None
    median: Optional[float] = None
    standard_deviation: Optional[float] = None
    variance: Optional[float] = None
    quantiles: Optional[Dict[str, Optional[float]]] = None

    @field_validator(
        "minimum", "maximum", "mean", "median",
        "standard_deviation", "variance",
        mode="before",
    )
    @classmethod
    def _reject_non_finite(cls, v: Any) -> Any:
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError(f"Non-finite numeric statistic: {v}")
        return v


class TopValue(BaseModel):
    """A single top-value entry in categorical statistics."""

    model_config = {"extra": "forbid"}

    value: Any = None
    count: StrictInt = Field(..., ge=0)
    percentage: Optional[float] = Field(default=None, ge=0.0, le=100.0)


class CategoricalStatistics(BaseModel):
    """Statistics for a categorical or text column."""

    model_config = {"extra": "forbid"}

    count: StrictInt = Field(..., ge=0)
    missing_count: StrictInt = Field(..., ge=0)
    unique_count: Optional[StrictInt] = Field(default=None, ge=0)
    distinct_non_null_count: Optional[StrictInt] = Field(default=None, ge=0)
    cardinality: Optional[StrictInt] = Field(default=None, ge=0)
    top_values: List[TopValue] = Field(default_factory=list)


class DatetimeStatistics(BaseModel):
    """Statistics for a datetime column."""

    model_config = {"extra": "forbid"}

    count: StrictInt = Field(..., ge=0)
    missing_count: StrictInt = Field(..., ge=0)
    invalid_count: StrictInt = Field(..., ge=0)
    minimum: Optional[str] = None
    maximum: Optional[str] = None
    temporal_range_seconds: Optional[float] = None

    @field_validator("temporal_range_seconds", mode="before")
    @classmethod
    def _finite_range(cls, v: Any) -> Any:
        return _validate_finite_float(v, "temporal_range_seconds") if isinstance(v, (int, float)) or v is None else v


# ---------------------------------------------------------------------------
# Group E: Column profile
# ---------------------------------------------------------------------------


class ColumnProfile(BaseModel):
    """Public profiling contract for a single column."""

    model_config = {"extra": "forbid"}

    column_id: str = Field(..., min_length=1, description="Stable internal column identifier.")
    source_name: str = Field(..., description="Original column name. May be empty for unnamed columns.")
    position: StrictInt = Field(..., ge=0, description="Zero-based column position.")
    physical_type: str = Field(..., min_length=1, description="Physical/storage dtype.")
    semantic_type: Optional[str] = Field(
        default=None, description="Semantic classification when available."
    )
    semantic_confidence: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Confidence of semantic classification."
    )
    nulls: NullStatistics
    uniqueness: UniquenessStatistics
    numeric: Optional[NumericStatistics] = None
    categorical: Optional[CategoricalStatistics] = None
    datetime: Optional[DatetimeStatistics] = None
    quality_findings: List[str] = Field(
        default_factory=list,
        description="Finding IDs relevant to this column.",
    )

    @field_validator("semantic_confidence", mode="before")
    @classmethod
    def _finite_confidence(cls, v: Any) -> Any:
        return _validate_finite_float(v, "semantic_confidence") if isinstance(v, (int, float)) or v is None else v


# ---------------------------------------------------------------------------
# Group F: Candidate key and duplicate profile
# ---------------------------------------------------------------------------


class CandidateKey(BaseModel):
    """A candidate key identified for a table."""

    model_config = {"extra": "forbid"}

    column_ids: List[str] = Field(..., min_length=1, description="Column IDs forming the key.")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    evidence: Optional[Dict[str, Any]] = None

    @field_validator("column_ids", mode="before")
    @classmethod
    def _non_empty_ids(cls, v: Any) -> Any:
        if isinstance(v, list) and any(not s for s in v):
            raise ValueError("All column IDs must be non-empty strings.")
        return v


# ---------------------------------------------------------------------------
# Group G: Quality finding and Quality Engine result
# ---------------------------------------------------------------------------


class QualityFinding(BaseModel):
    """A single quality finding, compatible with the Quality Engine output."""

    model_config = {"extra": "forbid"}

    finding_id: str = Field(..., min_length=1)
    severity: Literal["info", "warning", "error"]
    table_id: Optional[str] = None
    columns: List[str] = Field(default_factory=list)
    message: str = Field(..., min_length=1)
    evidence: Dict[str, Any] = Field(default_factory=dict)
    recommended_action: Optional[str] = None
    rule_version: str = Field(..., min_length=1)


class QualityResult(BaseModel):
    """Aggregated result from the Quality Engine."""

    model_config = {"extra": "forbid"}

    finding_count: StrictInt = Field(..., ge=0)
    severity_counts: Dict[str, StrictInt] = Field(
        ...,
        description="Counts keyed by severity level.",
    )
    findings: List[QualityFinding] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_counts(self) -> "QualityResult":
        if self.finding_count != len(self.findings):
            raise ValueError(
                f"finding_count ({self.finding_count}) does not match "
                f"len(findings) ({len(self.findings)})"
            )
        for sev in ("info", "warning", "error"):
            if sev not in self.severity_counts:
                raise ValueError(f"severity_counts must include '{sev}'")
            if self.severity_counts[sev] < 0:
                raise ValueError(f"severity_counts['{sev}'] must be non-negative")
        actual: Dict[str, int] = {"info": 0, "warning": 0, "error": 0}
        for finding in self.findings:
            actual[finding.severity] += 1
        for sev in ("info", "warning", "error"):
            if self.severity_counts[sev] != actual[sev]:
                raise ValueError(
                    f"severity_counts['{sev}'] is {self.severity_counts[sev]}, "
                    f"but actual count is {actual[sev]}"
                )
        return self


# ---------------------------------------------------------------------------
# Group H: Relationship candidate
# ---------------------------------------------------------------------------


class RelationshipCandidate(BaseModel):
    """An inferred table relationship."""

    model_config = {"extra": "forbid"}

    parent_table: str = Field(..., min_length=1)
    parent_columns: List[str] = Field(..., min_length=1)
    child_table: str = Field(..., min_length=1)
    child_columns: List[str] = Field(..., min_length=1)
    relationship_type: Literal["one_to_one", "one_to_many"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    confidence_level: Optional[str] = Field(
        default=None,
        description="Qualitative confidence band, e.g. high/medium/low.",
    )
    evidence: Dict[str, Any] = Field(default_factory=dict)
    measurement: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("confidence", mode="before")
    @classmethod
    def _finite_conf(cls, v: Any) -> Any:
        return _validate_finite_float(v, "confidence") if isinstance(v, (int, float)) or v is None else v

    @field_validator("parent_columns", "child_columns", mode="before")
    @classmethod
    def _non_empty_col_refs(cls, v: Any) -> Any:
        if isinstance(v, list) and any(not str(s).strip() for s in v):
            raise ValueError("Column references must be non-empty strings.")
        return v

    @model_validator(mode="after")
    def _validate_column_mapping_length(self) -> "RelationshipCandidate":
        if len(self.parent_columns) != len(self.child_columns):
            raise ValueError(
                f"parent_columns length ({len(self.parent_columns)}) must equal "
                f"child_columns length ({len(self.child_columns)})"
            )
        return self


# ---------------------------------------------------------------------------
# Group I: Table profile
# ---------------------------------------------------------------------------


class TableProfile(BaseModel):
    """Public profiling contract for a single table."""

    model_config = {"extra": "forbid"}

    table_id: str = Field(..., min_length=1, description="Stable internal table identifier.")
    source_name: str = Field(..., description="Original table/sheet name.")
    row_count: StrictInt = Field(..., ge=0)
    column_count: StrictInt = Field(..., ge=0)
    columns: List[ColumnProfile] = Field(default_factory=list)
    duplicate_rows: Optional[DuplicateRowStatistics] = None
    candidate_keys: Optional[List[CandidateKey]] = Field(default_factory=list)
    near_unique_candidates: Optional[List[CandidateKey]] = Field(default_factory=list)
    candidate_key_analysis: Dict[str, Any] = Field(default_factory=dict)
    quality_findings: List[QualityFinding] = Field(
        default_factory=list,
        description="Full quality findings scoped to this table.",
    )

    @model_validator(mode="after")
    def _validate_column_count(self) -> "TableProfile":
        if self.column_count != len(self.columns):
            raise ValueError(
                f"column_count ({self.column_count}) does not match "
                f"len(columns) ({len(self.columns)})"
            )
        return self

    @model_validator(mode="after")
    def _validate_column_ids_unique(self) -> "TableProfile":
        ids = [col.column_id for col in self.columns]
        if len(ids) != len(set(ids)):
            raise ValueError("Column IDs must be unique within a table.")
        return self

    @model_validator(mode="after")
    def _validate_positions(self) -> "TableProfile":
        if self.column_count == 0:
            return self
        positions = [col.position for col in self.columns]
        if len(positions) != len(set(positions)):
            raise ValueError("Column positions must be unique within a table.")
        if sorted(positions) != list(range(self.column_count)):
            raise ValueError(
                f"Column positions must cover the zero-based range "
                f"[0, {self.column_count}). Got {sorted(positions)}."
            )
        return self

    @model_validator(mode="after")
    def _validate_candidate_key_refs(self) -> "TableProfile":
        col_ids = {c.column_id for c in self.columns}
        for key_group_name, keys in (
            ("candidate_keys", self.candidate_keys or []),
            ("near_unique_candidates", self.near_unique_candidates or []),
        ):
            for idx, key in enumerate(keys):
                for cid in key.column_ids:
                    if cid not in col_ids:
                        raise ValueError(
                            f"{key_group_name}[{idx}] references unknown "
                            f"column_id '{cid}' in table '{self.table_id}'"
                        )
        return self

    @model_validator(mode="after")
    def _validate_column_finding_refs(self) -> "TableProfile":
        """Column-level finding IDs must reference table-level findings."""
        table_finding_ids = {f.finding_id for f in self.quality_findings}
        for col in self.columns:
            for fid in col.quality_findings:
                if fid not in table_finding_ids:
                    raise ValueError(
                        f"Column '{col.column_id}' references finding_id "
                        f"'{fid}' which is not in the table's quality_findings."
                    )
        return self

    @model_validator(mode="after")
    def _validate_table_finding_table_ids(self) -> "TableProfile":
        """Table-level findings must reference this table or be null."""
        for idx, finding in enumerate(self.quality_findings):
            if finding.table_id is not None and finding.table_id != self.table_id:
                raise ValueError(
                    f"quality_findings[{idx}] has table_id '{finding.table_id}' "
                    f"but belongs to table '{self.table_id}'"
                )
        return self


# ---------------------------------------------------------------------------
# Group J: Cleaning transformation models
# ---------------------------------------------------------------------------


class CleaningTransformationEvent(BaseModel):
    """A single cleaning transformation event."""

    model_config = {"extra": "forbid"}

    event_id: str = Field(..., min_length=1)
    table_name: str = Field(..., min_length=1)
    operation: str = Field(..., min_length=1)
    status: Literal["applied", "no_change", "skipped"]
    column_position: Optional[StrictInt] = Field(default=None, ge=0)
    original_column_name: Optional[str] = None
    result_column_name: Optional[str] = None
    affected_cells: StrictInt = Field(default=0, ge=0)
    affected_rows: Optional[StrictInt] = Field(default=None, ge=0)
    rows_before: Optional[StrictInt] = Field(default=None, ge=0)
    rows_after: Optional[StrictInt] = Field(default=None, ge=0)
    reason_code: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_event_semantics(self) -> "CleaningTransformationEvent":
        # -- Non-applied events must not claim changes -----------------------
        if self.status in ("no_change", "skipped"):
            if self.affected_cells != 0:
                raise ValueError(
                    f"A '{self.status}' event must have affected_cells=0, "
                    f"got {self.affected_cells}"
                )
            if self.affected_rows is not None and self.affected_rows != 0:
                raise ValueError(
                    f"A '{self.status}' event must have affected_rows=0 "
                    f"when supplied, got {self.affected_rows}"
                )
            if (self.rows_before is not None and self.rows_after is not None
                    and self.rows_before != self.rows_after):
                raise ValueError(
                    f"A '{self.status}' event must have equal rows_before "
                    f"and rows_after, got {self.rows_before} vs {self.rows_after}"
                )

        # -- General: rows_after cannot exceed rows_before -------------------
        if self.rows_before is not None and self.rows_after is not None:
            if self.rows_after > self.rows_before:
                raise ValueError(
                    f"rows_after ({self.rows_after}) cannot exceed "
                    f"rows_before ({self.rows_before})"
                )

        # -- Applied duplicate-removal: affected_rows consistency ------------
        if (self.status == "applied"
                and self.operation == "drop_exact_duplicate_rows"
                and self.affected_rows is not None
                and self.rows_before is not None
                and self.rows_after is not None):
            expected = self.rows_before - self.rows_after
            if self.affected_rows != expected:
                raise ValueError(
                    f"For applied drop_exact_duplicate_rows, affected_rows "
                    f"({self.affected_rows}) must equal rows_before - rows_after "
                    f"({expected})"
                )

        return self


class CleaningSummary(BaseModel):
    """Summary counts for the cleaning pass."""

    model_config = {"extra": "forbid"}

    table_count: StrictInt = Field(..., ge=0)
    transformations_applied: StrictInt = Field(..., ge=0)
    transformations_skipped: StrictInt = Field(..., ge=0)
    values_changed: StrictInt = Field(..., ge=0)
    rows_removed: StrictInt = Field(..., ge=0)
    columns_renamed: StrictInt = Field(..., ge=0)


class CleaningResult(BaseModel):
    """Serializable cleaning metadata (excludes actual DataFrames)."""

    model_config = {"extra": "forbid"}

    transformation_log: List[CleaningTransformationEvent] = Field(default_factory=list)
    summary: CleaningSummary
    config: Dict[str, Any] = Field(default_factory=dict)
    cleaning_rule_version: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_summary_consistency(self) -> "CleaningResult":
        applied = sum(1 for e in self.transformation_log if e.status == "applied")
        skipped = sum(1 for e in self.transformation_log if e.status == "skipped")
        if self.summary.transformations_applied != applied:
            raise ValueError(
                f"summary.transformations_applied ({self.summary.transformations_applied}) "
                f"does not match log count ({applied})"
            )
        if self.summary.transformations_skipped != skipped:
            raise ValueError(
                f"summary.transformations_skipped ({self.summary.transformations_skipped}) "
                f"does not match log count ({skipped})"
            )
        # values_changed = sum of affected_cells across ALL events
        # (matches Cleaning Engine: line 324 sums all events unconditionally)
        expected_values_changed = sum(
            e.affected_cells for e in self.transformation_log
        )
        if self.summary.values_changed != expected_values_changed:
            raise ValueError(
                f"summary.values_changed ({self.summary.values_changed}) does not match "
                f"sum of affected_cells across all events ({expected_values_changed})"
            )
        # rows_removed = sum of (affected_rows or 0) for
        # drop_exact_duplicate_rows events (all statuses)
        # (matches Cleaning Engine: line 325)
        expected_rows_removed = sum(
            (e.affected_rows or 0)
            for e in self.transformation_log
            if e.operation == "drop_exact_duplicate_rows"
        )
        if self.summary.rows_removed != expected_rows_removed:
            raise ValueError(
                f"summary.rows_removed ({self.summary.rows_removed}) does not match "
                f"derived row-removal count ({expected_rows_removed})"
            )
        # columns_renamed = count of applied normalize_column_names events
        # (matches Cleaning Engine: line 326)
        expected_columns_renamed = sum(
            1 for e in self.transformation_log
            if e.status == "applied" and e.operation == "normalize_column_names"
        )
        if self.summary.columns_renamed != expected_columns_renamed:
            raise ValueError(
                f"summary.columns_renamed ({self.summary.columns_renamed}) does not match "
                f"number of applied normalize_column_names events ({expected_columns_renamed})"
            )
        return self


# ---------------------------------------------------------------------------
# Group K: Preprocessing summary
# ---------------------------------------------------------------------------


class PreprocessingRecommendation(BaseModel):
    """A single preprocessing recommendation."""

    model_config = {"extra": "forbid"}

    recommendation_id: str = Field(..., min_length=1)
    table_id: Optional[str] = None
    columns: List[str] = Field(default_factory=list)
    operation: str = Field(..., min_length=1)
    rationale: str = Field(..., min_length=1)
    evidence: Dict[str, Any] = Field(default_factory=dict)


class PreprocessingSummary(BaseModel):
    """Preprocessing recommendations and applied transformations."""

    model_config = {"extra": "forbid"}

    recommendations: List[PreprocessingRecommendation] = Field(default_factory=list)
    applied_cleaning: Optional[CleaningResult] = None


# ---------------------------------------------------------------------------
# Group L: Dataset summary
# ---------------------------------------------------------------------------


class DatasetSummary(BaseModel):
    """Dataset-level aggregate facts."""

    model_config = {"extra": "forbid"}

    table_count: StrictInt = Field(..., ge=0)
    total_rows: StrictInt = Field(..., ge=0)
    total_columns: Optional[StrictInt] = Field(default=None, ge=0)
    relationship_count: Optional[StrictInt] = Field(default=None, ge=0)


# ---------------------------------------------------------------------------
# Group M: LLM interpretation
# ---------------------------------------------------------------------------


class LLMInterpretation(BaseModel):
    """Optional LLM-generated interpretation of profiling results."""

    model_config = {"extra": "forbid"}

    summary: Optional[str] = None
    priority_findings: List[str] = Field(
        default_factory=list,
        description="Finding IDs the LLM considers highest priority.",
    )
    analytical_guidance: Optional[str] = None
    additional_notes: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Group N: Provenance
# ---------------------------------------------------------------------------


class Provenance(BaseModel):
    """Metadata for reproducibility of a profiling run."""

    model_config = {"extra": "forbid"}

    created_at: str = Field(
        ...,
        min_length=1,
        description="ISO-8601 creation timestamp with timezone.",
    )
    tool_versions: Dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of tool/library names to version strings.",
    )

    @field_validator("created_at", mode="after")
    @classmethod
    def _validate_iso8601(cls, v: str) -> str:
        if not _ISO8601_RE.match(v):
            raise ValueError(
                f"created_at must be a valid ISO-8601 timestamp with timezone, got '{v}'"
            )
        # Parse to catch impossible dates (e.g. 2026-02-30)
        # Try common formats
        parsed = False
        for fmt in (
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%S.%fZ",
            "%Y-%m-%dT%H:%M:%S.%f%z",
        ):
            try:
                datetime.strptime(v, fmt)
                parsed = True
                break
            except ValueError:
                continue
        if not parsed:
            raise ValueError(
                f"created_at could not be parsed as a valid date: '{v}'"
            )
        return v


# ---------------------------------------------------------------------------
# Group O: Complete ProfilingReport
# ---------------------------------------------------------------------------


class ProfilingReport(BaseModel):
    """Top-level versioned artifact for Agent 1 profiling output."""

    model_config = {"extra": "forbid"}

    schema_version: str = Field(..., min_length=1)
    run_id: str = Field(..., min_length=1)
    agent: AgentMetadata
    input: InputManifest
    dataset: DatasetSummary
    tables: List[TableProfile] = Field(default_factory=list)
    relationships: List[RelationshipCandidate] = Field(default_factory=list)
    cross_table_findings: List[QualityFinding] = Field(default_factory=list)
    preprocessing: Optional[PreprocessingSummary] = None
    llm_interpretation: Optional[LLMInterpretation] = None
    provenance: Provenance

    # -- Schema version gate -------------------------------------------------

    @field_validator("schema_version", mode="after")
    @classmethod
    def _check_schema_version(cls, v: str) -> str:
        if v != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version '{v}'; expected '{SCHEMA_VERSION}'"
            )
        return v

    # -- Dataset / table count agreement ------------------------------------

    @model_validator(mode="after")
    def _validate_table_count(self) -> "ProfilingReport":
        if self.dataset.table_count != len(self.tables):
            raise ValueError(
                f"dataset.table_count ({self.dataset.table_count}) "
                f"does not match len(tables) ({len(self.tables)})"
            )
        return self

    @model_validator(mode="after")
    def _validate_total_rows(self) -> "ProfilingReport":
        expected = sum(t.row_count for t in self.tables)
        if self.dataset.total_rows != expected:
            raise ValueError(
                f"dataset.total_rows ({self.dataset.total_rows}) does not match "
                f"sum of table row counts ({expected})"
            )
        return self

    @model_validator(mode="after")
    def _validate_total_columns(self) -> "ProfilingReport":
        if self.dataset.total_columns is not None:
            expected = sum(t.column_count for t in self.tables)
            if self.dataset.total_columns != expected:
                raise ValueError(
                    f"dataset.total_columns ({self.dataset.total_columns}) "
                    f"does not match sum of table column counts ({expected})"
                )
        return self

    @model_validator(mode="after")
    def _validate_relationship_count(self) -> "ProfilingReport":
        if self.dataset.relationship_count is not None:
            if self.dataset.relationship_count != len(self.relationships):
                raise ValueError(
                    f"dataset.relationship_count ({self.dataset.relationship_count}) "
                    f"does not match len(relationships) ({len(self.relationships)})"
                )
        return self

    # -- Unique table IDs ---------------------------------------------------

    @model_validator(mode="after")
    def _validate_unique_table_ids(self) -> "ProfilingReport":
        ids = [t.table_id for t in self.tables]
        if len(ids) != len(set(ids)):
            raise ValueError("Table IDs must be unique within the report.")
        return self

    # -- Unique finding IDs -------------------------------------------------

    @model_validator(mode="after")
    def _validate_unique_finding_ids(self) -> "ProfilingReport":
        """All finding IDs across the report must be globally unique."""
        all_ids: list[str] = []
        for table in self.tables:
            for f in table.quality_findings:
                all_ids.append(f.finding_id)
        for f in self.cross_table_findings:
            all_ids.append(f.finding_id)
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("Finding IDs must be unique across the entire report.")
        return self

    # -- Relationship reference integrity -----------------------------------

    @model_validator(mode="after")
    def _validate_relationship_references(self) -> "ProfilingReport":
        table_ids = {t.table_id for t in self.tables}
        column_ids_by_table: Dict[str, set] = {
            t.table_id: {c.column_id for c in t.columns} for t in self.tables
        }
        source_names_by_table: Dict[str, Dict[str, int]] = {}
        for t in self.tables:
            counts: Dict[str, int] = {}
            for c in t.columns:
                counts[c.source_name] = counts.get(c.source_name, 0) + 1
            source_names_by_table[t.table_id] = counts

        for idx, rel in enumerate(self.relationships):
            if rel.parent_table not in table_ids:
                raise ValueError(
                    f"Relationship [{idx}] references unknown parent_table "
                    f"'{rel.parent_table}'"
                )
            if rel.child_table not in table_ids:
                raise ValueError(
                    f"Relationship [{idx}] references unknown child_table "
                    f"'{rel.child_table}'"
                )
            # Resolve column references: prefer column_id; allow
            # unambiguous source_name as fallback; reject ambiguous names
            for role, table_key, cols in [
                ("parent", rel.parent_table, rel.parent_columns),
                ("child", rel.child_table, rel.child_columns),
            ]:
                cids = column_ids_by_table.get(table_key, set())
                snames = source_names_by_table.get(table_key, {})
                for col in cols:
                    if col in cids:
                        continue
                    count = snames.get(col, 0)
                    if count == 0:
                        raise ValueError(
                            f"Relationship [{idx}] references unknown {role} column "
                            f"'{col}' in table '{table_key}'"
                        )
                    if count > 1:
                        raise ValueError(
                            f"Relationship [{idx}] references ambiguous {role} "
                            f"source_name '{col}' in table '{table_key}' "
                            f"(appears {count} times). Use column_id instead."
                        )
        return self

    # -- Cross-table finding reference integrity ----------------------------

    @model_validator(mode="after")
    def _validate_cross_table_finding_refs(self) -> "ProfilingReport":
        table_ids = {t.table_id for t in self.tables}
        for idx, finding in enumerate(self.cross_table_findings):
            if finding.table_id is not None and finding.table_id not in table_ids:
                raise ValueError(
                    f"cross_table_findings[{idx}] references unknown "
                    f"table_id '{finding.table_id}'"
                )
        return self

    # -- LLM priority finding references ------------------------------------

    @model_validator(mode="after")
    def _validate_llm_priority_finding_refs(self) -> "ProfilingReport":
        if self.llm_interpretation is None:
            return self
        if not self.llm_interpretation.priority_findings:
            return self
        all_finding_ids: set[str] = set()
        for table in self.tables:
            for f in table.quality_findings:
                all_finding_ids.add(f.finding_id)
        for f in self.cross_table_findings:
            all_finding_ids.add(f.finding_id)
        for fid in self.llm_interpretation.priority_findings:
            if fid not in all_finding_ids:
                raise ValueError(
                    f"llm_interpretation.priority_findings references unknown "
                    f"finding_id '{fid}'"
                )
        return self

    # -- Preprocessing recommendation references ---------------------------

    @model_validator(mode="after")
    def _validate_preprocessing_refs(self) -> "ProfilingReport":
        if self.preprocessing is None:
            return self
        table_ids = {t.table_id for t in self.tables}
        column_ids_by_table: Dict[str, set] = {
            t.table_id: {c.column_id for c in t.columns} for t in self.tables
        }
        for idx, rec in enumerate(self.preprocessing.recommendations):
            if rec.table_id is not None and rec.table_id not in table_ids:
                raise ValueError(
                    f"preprocessing.recommendations[{idx}] references unknown "
                    f"table_id '{rec.table_id}'"
                )
            if rec.table_id is not None and rec.columns:
                valid_cols = column_ids_by_table.get(rec.table_id, set())
                for col in rec.columns:
                    if col not in valid_cols:
                        raise ValueError(
                            f"preprocessing.recommendations[{idx}] references "
                            f"unknown column '{col}' in table '{rec.table_id}'"
                        )
        return self
