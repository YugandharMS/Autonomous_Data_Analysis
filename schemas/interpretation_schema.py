"""Pydantic contracts for LLM interpretation of an Agent 1 profiling report."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


INTERPRETATION_SCHEMA_VERSION = "1.0"

_MAX_SHORT_TEXT = 512
_MAX_LONG_TEXT = 2_000
_MAX_ID_LENGTH = 256
_MAX_LIST_ITEMS = 100
_ISO8601_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$"
)


def _bounded_text(value: Any, name: str, maximum: int) -> Any:
    if isinstance(value, str) and len(value) > maximum:
        raise ValueError(f"{name} must be at most {maximum} characters")
    return value


def _bounded_list(value: Any, name: str) -> Any:
    if isinstance(value, list) and len(value) > _MAX_LIST_ITEMS:
        raise ValueError(f"{name} must contain at most {_MAX_LIST_ITEMS} items")
    return value


class EvidenceReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reference_type: Literal[
        "finding",
        "table",
        "column",
        "relationship",
        "candidate_key",
        "preprocessing_recommendation",
        "aggregate",
    ]
    reference_id: str | None = Field(default=None, max_length=_MAX_ID_LENGTH)
    table_id: str | None = Field(default=None, max_length=_MAX_ID_LENGTH)
    column_ids: list[str] = Field(default_factory=list, max_length=_MAX_LIST_ITEMS)
    evidence_fields: list[str] = Field(default_factory=list, max_length=_MAX_LIST_ITEMS)
    detail: str | None = Field(default=None, max_length=_MAX_LONG_TEXT)

    @field_validator("reference_id", "table_id", "detail", mode="before")
    @classmethod
    def _validate_evidence_text(cls, value: Any, info: Any) -> Any:
        maximum = _MAX_ID_LENGTH if info.field_name != "detail" else _MAX_LONG_TEXT
        return _bounded_text(value, info.field_name, maximum)

    @field_validator("column_ids", "evidence_fields", mode="before")
    @classmethod
    def _validate_evidence_lists(cls, value: Any, info: Any) -> Any:
        return _bounded_list(value, info.field_name)


class InterpretationMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    interpretation_version: str = Field(
        default=INTERPRETATION_SCHEMA_VERSION,
        min_length=1,
        max_length=64,
    )
    status: Literal["completed"] = "completed"
    generated_at: str | None = Field(default=None, min_length=1, max_length=64)
    provider: str = Field(..., min_length=1, max_length=128)
    model: str = Field(..., min_length=1, max_length=128)
    context_version: str = Field(..., min_length=1, max_length=64)
    request_id: str | None = Field(default=None, max_length=_MAX_ID_LENGTH)

    @field_validator("interpretation_version")
    @classmethod
    def _check_interpretation_version(cls, value: str) -> str:
        if value != INTERPRETATION_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported interpretation_version '{value}'; "
                f"expected '{INTERPRETATION_SCHEMA_VERSION}'"
            )
        return value

    @field_validator("generated_at")
    @classmethod
    def _check_generated_at(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not _ISO8601_RE.fullmatch(value):
            raise ValueError("generated_at must be a valid ISO-8601 timestamp")
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        return value


class SourceFormatOverview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: str | None = Field(default=None, max_length=64)
    sheet_name: str | None = Field(default=None, max_length=_MAX_SHORT_TEXT)


class DatasetOverview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    table_count: int = Field(..., ge=0)
    total_rows: int = Field(..., ge=0)
    total_columns: int | None = Field(default=None, ge=0)
    source_formats: list[SourceFormatOverview] = Field(
        default_factory=list, max_length=_MAX_LIST_ITEMS
    )
    structural_observations: list[str] = Field(
        default_factory=list, max_length=_MAX_LIST_ITEMS
    )

    @field_validator("structural_observations", mode="before")
    @classmethod
    def _bounded_observations(cls, value: Any) -> Any:
        return _bounded_list(value, "structural_observations")


class DataQualityFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding_id: str | None = Field(default=None, max_length=_MAX_ID_LENGTH)
    severity: Literal["info", "warning", "error"]
    explanation: str = Field(..., min_length=1, max_length=_MAX_LONG_TEXT)
    table_id: str | None = Field(default=None, max_length=_MAX_ID_LENGTH)
    column_ids: list[str] = Field(default_factory=list, max_length=_MAX_LIST_ITEMS)
    supporting_evidence: list[EvidenceReference] = Field(
        default_factory=list, max_length=_MAX_LIST_ITEMS
    )
    potential_impact: str = Field(..., min_length=1, max_length=_MAX_LONG_TEXT)
    recommended_action: str = Field(..., min_length=1, max_length=_MAX_LONG_TEXT)

    @field_validator("column_ids", mode="before")
    @classmethod
    def _bounded_quality_columns(cls, value: Any) -> Any:
        return _bounded_list(value, "column_ids")


class ColumnInsight(BaseModel):
    model_config = ConfigDict(extra="forbid")

    table_id: str = Field(..., min_length=1, max_length=_MAX_ID_LENGTH)
    column_id: str = Field(..., min_length=1, max_length=_MAX_ID_LENGTH)
    column_name: str | None = Field(default=None, max_length=_MAX_SHORT_TEXT)
    observed_facts: list[str] = Field(
        default_factory=list, max_length=_MAX_LIST_ITEMS
    )
    interpretation: str = Field(..., min_length=1, max_length=_MAX_LONG_TEXT)
    why_it_matters: str = Field(..., min_length=1, max_length=_MAX_LONG_TEXT)
    recommended_action: str | None = Field(default=None, max_length=_MAX_LONG_TEXT)
    supporting_evidence: list[EvidenceReference] = Field(
        default_factory=list, max_length=_MAX_LIST_ITEMS
    )


class DetectedRelationship(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parent_table_id: str = Field(..., min_length=1, max_length=_MAX_ID_LENGTH)
    parent_column_ids: list[str] = Field(..., min_length=1, max_length=_MAX_LIST_ITEMS)
    child_table_id: str = Field(..., min_length=1, max_length=_MAX_ID_LENGTH)
    child_column_ids: list[str] = Field(..., min_length=1, max_length=_MAX_LIST_ITEMS)
    relationship_type: Literal["one_to_one", "one_to_many"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    confidence_level: str | None = Field(default=None, max_length=64)
    evidence: list[EvidenceReference] = Field(
        default_factory=list, max_length=_MAX_LIST_ITEMS
    )
    practical_interpretation: str = Field(..., min_length=1, max_length=_MAX_LONG_TEXT)

    @field_validator("confidence", mode="before")
    @classmethod
    def _finite_confidence(cls, value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("confidence must be finite")
        return value


class CandidateKeyInsight(BaseModel):
    model_config = ConfigDict(extra="forbid")

    table_id: str = Field(..., min_length=1, max_length=_MAX_ID_LENGTH)
    column_ids: list[str] = Field(..., min_length=1, max_length=_MAX_LIST_ITEMS)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence: list[EvidenceReference] = Field(
        default_factory=list, max_length=_MAX_LIST_ITEMS
    )
    practical_interpretation: str = Field(..., min_length=1, max_length=_MAX_LONG_TEXT)

    @field_validator("confidence", mode="before")
    @classmethod
    def _finite_key_confidence(cls, value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("confidence must be finite")
        return value


class RelationshipAndKeyInsights(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relationships: list[DetectedRelationship] = Field(
        default_factory=list, max_length=_MAX_LIST_ITEMS
    )
    candidate_keys: list[CandidateKeyInsight] = Field(
        default_factory=list, max_length=_MAX_LIST_ITEMS
    )


class PriorityRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recommendation_id: str | None = Field(default=None, max_length=_MAX_ID_LENGTH)
    priority: Literal["critical", "high", "medium", "low"]
    title: str = Field(..., min_length=1, max_length=_MAX_SHORT_TEXT)
    explanation: str = Field(..., min_length=1, max_length=_MAX_LONG_TEXT)
    reason: str = Field(..., min_length=1, max_length=_MAX_LONG_TEXT)
    table_ids: list[str] = Field(default_factory=list, max_length=_MAX_LIST_ITEMS)
    column_ids: list[str] = Field(default_factory=list, max_length=_MAX_LIST_ITEMS)
    finding_ids: list[str] = Field(default_factory=list, max_length=_MAX_LIST_ITEMS)
    supporting_evidence: list[EvidenceReference] = Field(
        default_factory=list, max_length=_MAX_LIST_ITEMS
    )

    @field_validator(
        "table_ids", "column_ids", "finding_ids", mode="before"
    )
    @classmethod
    def _bounded_recommendation_ids(cls, value: Any, info: Any) -> Any:
        return _bounded_list(value, info.field_name)


class Limitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limitation: str = Field(..., min_length=1, max_length=_MAX_LONG_TEXT)
    category: Literal[
        "profiling_scope",
        "sampling",
        "approximation",
        "missing_information",
        "metadata_uncertainty",
    ]
    missing_information: str | None = Field(default=None, max_length=_MAX_LONG_TEXT)


class InterpretationContent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    executive_summary: str = Field(..., min_length=1, max_length=_MAX_LONG_TEXT)
    dataset_overview: DatasetOverview
    data_quality_assessment: list[DataQualityFinding] = Field(
        default_factory=list, max_length=_MAX_LIST_ITEMS
    )
    column_insights: list[ColumnInsight] = Field(
        default_factory=list, max_length=_MAX_LIST_ITEMS
    )
    relationship_and_key_insights: RelationshipAndKeyInsights
    priority_recommendations: list[PriorityRecommendation] = Field(
        default_factory=list, max_length=_MAX_LIST_ITEMS
    )
    limitations: list[Limitation] = Field(
        default_factory=list, max_length=_MAX_LIST_ITEMS
    )
    next_steps: list[str] = Field(
        default_factory=list, max_length=_MAX_LIST_ITEMS
    )

    @field_validator("next_steps", mode="before")
    @classmethod
    def _bounded_next_steps(cls, value: Any) -> Any:
        return _bounded_list(value, "next_steps")


class InterpretationOutput(InterpretationContent):
    metadata: InterpretationMetadata


class InterpretationArtifactMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = Field(..., min_length=1, max_length=128)
    model: str = Field(..., min_length=1, max_length=256)
    status: Literal["completed"] = "completed"
    created_at: datetime
    context_version: str = Field(..., min_length=1, max_length=64)
    request_id: str | None = Field(default=None, max_length=_MAX_ID_LENGTH)

    @field_validator("created_at")
    @classmethod
    def _require_timezone_aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must include a timezone")
        return value


class InterpretationText(BaseModel):
    model_config = ConfigDict(extra="forbid")

    executive_summary: str = Field(..., min_length=1, max_length=20_000)
    key_observations: list[str] = Field(default_factory=list, max_length=20)
    recommendations: list[str] = Field(default_factory=list, max_length=20)
    limitations: list[str] = Field(default_factory=list, max_length=20)

    @field_validator(
        "executive_summary",
        "key_observations",
        "recommendations",
        "limitations",
        mode="before",
    )
    @classmethod
    def _reject_blank_interpretation_text(cls, value: Any, info: Any) -> Any:
        if info.field_name == "executive_summary":
            if isinstance(value, str) and not value.strip():
                raise ValueError("executive_summary must not be blank")
            return value
        if isinstance(value, list):
            for item in value:
                if isinstance(item, str) and not item.strip():
                    raise ValueError(f"{info.field_name} items must not be blank")
                if isinstance(item, str) and len(item) > 2_000:
                    raise ValueError(
                        f"{info.field_name} items must be at most 2000 characters"
                    )
        return value


class InterpretationArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    metadata: InterpretationArtifactMetadata
    interpretation: InterpretationText


InterpretationSchema = InterpretationOutput
LLMInterpretationOutput = InterpretationOutput
