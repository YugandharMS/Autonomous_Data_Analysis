"""Phase 2 analytical planning and dataset-understanding Pydantic contracts.

These models represent the validated output saved to ``agent_2/analysis_plan.json``.
They intentionally omit wall-clock timestamps so repeated planning runs over the
same validated Agent 1 artifacts and configuration produce identical JSON output.
"""

from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, StrictInt, field_validator, model_validator

from schemas.analytics_schema import AnalyticsInputReferences


ANALYSIS_PLAN_SCHEMA_VERSION = "1.0"

GrainStatus = Literal["supported_structural", "tentative", "unknown"]
TableReadiness = Literal["ready", "ready_with_warnings", "limited", "empty"]
AnalyticalRole = Literal[
    "identifier",
    "measure",
    "dimension",
    "temporal",
    "text",
    "status",
    "geographic",
    "unknown",
]
RoleClassificationStatus = Literal["assigned", "ambiguous", "unknown"]
JoinSafetyStatus = Literal["recommended", "conditional", "unsafe", "unassessed"]
RowMultiplicationRisk = Literal["none", "low", "moderate", "high", "unknown"]
AnalysisFamily = Literal[
    "numerical_distribution",
    "categorical_frequency",
    "grouped_measure_comparison",
    "temporal_trend",
    "correlation",
    "text_exploration",
    "geographic_analysis",
    "ranking_candidate",
    "anomaly_candidate",
    "kpi_discovery_candidate",
]
EligibilityStatus = Literal["eligible", "conditional", "ineligible"]
AnalysisPriority = Literal["high", "medium", "low"]
PlanStatus = Literal["ready", "ready_with_limitations", "limited"]
WarningSeverity = Literal["info", "warning", "error"]
ConfidenceBand = Literal["high", "medium", "low", "unknown"]
GeographicKind = Literal[
    "latitude",
    "longitude",
    "place_dimension",
    "postal_code",
    "unspecified",
]
GeographicAnalysisMode = Literal["coordinate_pair", "place_based"]
EvidenceSource = Literal[
    "prepared_profile",
    "prepared_manifest",
    "profiling_report",
    "relationship_metadata",
    "column_name_hint",
    "bounded_value_sample",
]


def _validate_finite_float(value: Optional[float], field_name: str) -> Optional[float]:
    if value is not None and not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value}")
    return value


def confidence_band(score: Optional[float]) -> ConfidenceBand:
    """Map a documented rule-based confidence score in [0.0, 1.0] to a band."""
    if score is None:
        return "unknown"
    if not math.isfinite(score) or score < 0.0 or score > 1.0:
        raise ValueError(f"confidence score must be finite and within [0.0, 1.0], got {score}")
    if score >= 0.80:
        return "high"
    if score >= 0.55:
        return "medium"
    if score > 0.0:
        return "low"
    return "unknown"


class PlanWarning(BaseModel):
    """Structured warning or limitation emitted during analytical planning."""

    model_config = {"extra": "forbid"}

    code: str = Field(..., min_length=1)
    severity: WarningSeverity
    scope: Literal["dataset", "table", "column", "relationship", "candidate"]
    message: str = Field(..., min_length=1)
    table_name: Optional[str] = None
    column_name: Optional[str] = None
    relationship_id: Optional[str] = None
    candidate_id: Optional[str] = None


class CandidateKeySummary(BaseModel):
    """Prepared-schema summary of one confirmed or near-unique candidate key."""

    model_config = {"extra": "forbid"}

    column_names: List[str] = Field(..., min_length=1)
    column_positions: List[StrictInt] = Field(..., min_length=1)
    key_type: Literal["single", "composite"]
    classification: Literal["confirmed_candidate_key", "near_unique_candidate"]
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    exact_verification: Optional[bool] = None
    uniqueness_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    completeness_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    evidence_source: EvidenceSource = "prepared_profile"

    @field_validator("confidence", "uniqueness_ratio", "completeness_ratio", mode="before")
    @classmethod
    def _finite_metrics(cls, value: object, info: object) -> object:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return _validate_finite_float(float(value), getattr(info, "field_name", "value"))
        return value

    @model_validator(mode="after")
    def _validate_key_consistency(self) -> "CandidateKeySummary":
        if len(self.column_names) != len(self.column_positions):
            raise ValueError("column_names and column_positions must have the same length")
        if len(self.column_names) != len(set(self.column_names)):
            raise ValueError("column_names must be unique within a candidate key")
        if len(self.column_positions) != len(set(self.column_positions)):
            raise ValueError("column_positions must be unique within a candidate key")
        if any(position < 0 for position in self.column_positions):
            raise ValueError("column_positions must be non-negative")
        expected_type = "single" if len(self.column_names) == 1 else "composite"
        if self.key_type != expected_type:
            raise ValueError(f"key_type must be '{expected_type}' for {len(self.column_names)} column(s)")
        return self


class GrainAssessment(BaseModel):
    """Conservative assessment of structural row identity versus semantic grain."""

    model_config = {"extra": "forbid"}

    status: GrainStatus
    structural_identity_keys: List[CandidateKeySummary] = Field(default_factory=list)
    possible_grain_description: Optional[str] = None
    semantic_grain_confirmed: bool = False
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confidence_level: ConfidenceBand = "unknown"
    supporting_evidence: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)

    @field_validator("confidence", mode="before")
    @classmethod
    def _finite_confidence(cls, value: object) -> object:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return _validate_finite_float(float(value), "confidence")
        return value

    @model_validator(mode="after")
    def _validate_grain_consistency(self) -> "GrainAssessment":
        if self.status == "supported_structural" and not self.structural_identity_keys:
            raise ValueError("supported_structural grain requires at least one structural identity key")
        if self.status == "unknown" and self.semantic_grain_confirmed:
            raise ValueError("semantic_grain_confirmed cannot be true when grain status is unknown")
        if self.confidence is None and self.confidence_level != "unknown":
            raise ValueError("confidence_level must be 'unknown' when confidence is None")
        if self.confidence is not None and self.confidence_level == "unknown":
            raise ValueError("confidence_level must reflect numeric confidence when provided")
        return self


class TableUnderstanding(BaseModel):
    """Structural overview and analytical readiness for one prepared table."""

    model_config = {"extra": "forbid"}

    table_name: str = Field(..., min_length=1)
    source_reference: Optional[str] = None
    row_count: StrictInt = Field(..., ge=0)
    column_count: StrictInt = Field(..., ge=0)
    ordered_columns: List[str] = Field(default_factory=list)
    readiness: TableReadiness
    candidate_keys: List[CandidateKeySummary] = Field(default_factory=list)
    near_unique_candidates: List[CandidateKeySummary] = Field(default_factory=list)
    candidate_key_analysis_status: Optional[str] = None
    grain: GrainAssessment
    duplicate_row_count: Optional[StrictInt] = Field(default=None, ge=0)
    duplicate_row_percentage: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    relationship_references: List[str] = Field(default_factory=list)
    quality_warnings: List[str] = Field(default_factory=list)
    unavailable_metadata: List[str] = Field(default_factory=list)
    provenance_notes: List[str] = Field(default_factory=list)

    @field_validator("duplicate_row_percentage", mode="before")
    @classmethod
    def _finite_dup_pct(cls, value: object) -> object:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return _validate_finite_float(float(value), "duplicate_row_percentage")
        return value

    @model_validator(mode="after")
    def _validate_columns_and_keys(self) -> "TableUnderstanding":
        if len(self.ordered_columns) != self.column_count:
            raise ValueError("ordered_columns length must equal column_count")
        if len(self.ordered_columns) != len(set(self.ordered_columns)):
            raise ValueError("ordered_columns must contain unique column names")
        valid_columns = set(self.ordered_columns)
        for key in [*self.candidate_keys, *self.near_unique_candidates, *self.grain.structural_identity_keys]:
            missing = [col for col in key.column_names if col not in valid_columns]
            if missing:
                raise ValueError(
                    f"candidate key for table '{self.table_name}' references unknown column '{missing[0]}'"
                )
        return self


class ColumnRoleAssessment(BaseModel):
    """Evidence-based multi-role analytical classification for one prepared column."""

    model_config = {"extra": "forbid"}

    table_name: str = Field(..., min_length=1)
    column_name: str = Field(..., min_length=1)
    position: StrictInt = Field(..., ge=0)
    physical_type: str = Field(..., min_length=1)
    arrow_type: Optional[str] = None
    logical_type: Optional[str] = None
    semantic_type: Optional[str] = None
    primary_role: AnalyticalRole
    roles: List[AnalyticalRole] = Field(..., min_length=1)
    excluded_roles: List[AnalyticalRole] = Field(default_factory=list)
    classification_status: RoleClassificationStatus
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confidence_level: ConfidenceBand = "unknown"
    evidence_sources: List[EvidenceSource] = Field(default_factory=list)
    supporting_evidence: List[str] = Field(default_factory=list)
    exclusion_reasons: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    is_candidate_key_member: bool = False
    is_relationship_key_member: bool = False
    null_count: Optional[StrictInt] = Field(default=None, ge=0)
    missing_percentage: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    unique_count: Optional[StrictInt] = Field(default=None, ge=0)
    uniqueness_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    constant: Optional[bool] = None
    low_cardinality: Optional[bool] = None
    invalid_datetime_count: Optional[StrictInt] = Field(default=None, ge=0)
    geographic_kind: Optional[GeographicKind] = None
    geographic_range_valid: Optional[bool] = None

    @field_validator("confidence", "missing_percentage", "uniqueness_ratio", mode="before")
    @classmethod
    def _finite_metrics(cls, value: object, info: object) -> object:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return _validate_finite_float(float(value), getattr(info, "field_name", "value"))
        return value

    @model_validator(mode="after")
    def _validate_roles(self) -> "ColumnRoleAssessment":
        if len(self.roles) != len(set(self.roles)):
            raise ValueError("roles must not contain duplicates")
        if self.primary_role not in self.roles:
            raise ValueError("primary_role must be present in roles")
        if "unknown" in self.roles and self.roles != ["unknown"]:
            raise ValueError("'unknown' cannot be combined with other assigned roles")
        if "unknown" in self.roles and self.classification_status != "unknown":
            raise ValueError("classification_status must be 'unknown' when role is 'unknown'")
        if "unknown" not in self.roles and self.classification_status == "unknown":
            raise ValueError("classification_status cannot be 'unknown' when concrete roles are assigned")
        if len(self.excluded_roles) != len(set(self.excluded_roles)):
            raise ValueError("excluded_roles must not contain duplicates")
        overlap = set(self.roles) & set(self.excluded_roles)
        if overlap:
            raise ValueError(f"roles and excluded_roles must be disjoint: {sorted(overlap)}")
        if self.confidence is None and self.confidence_level != "unknown":
            raise ValueError("confidence_level must be 'unknown' when confidence is None")
        if self.confidence is not None and self.confidence_level == "unknown":
            raise ValueError("confidence_level must reflect numeric confidence when provided")
        if self.geographic_kind is not None and "geographic" not in self.roles:
            raise ValueError("geographic_kind requires 'geographic' in roles")
        if self.geographic_range_valid is not None and self.geographic_kind not in {"latitude", "longitude"}:
            raise ValueError("geographic_range_valid applies only to latitude or longitude columns")
        return self


class RelationshipAssessment(BaseModel):
    """Analytical join-safety and aggregation-risk assessment of one relationship."""

    model_config = {"extra": "forbid"}

    relationship_id: str = Field(..., min_length=1)
    source_artifact: Literal["prepared_profile", "profiling_report"]
    parent_table: str = Field(..., min_length=1)
    parent_columns: List[str] = Field(..., min_length=1)
    child_table: str = Field(..., min_length=1)
    child_columns: List[str] = Field(..., min_length=1)
    relationship_direction: Literal["parent_to_child"] = "parent_to_child"
    relationship_type: Optional[str] = None
    relationship_kind: Literal["single", "composite"]
    agent1_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    agent1_confidence_level: Optional[str] = None
    child_coverage: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    parent_coverage: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    parent_uniqueness: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    child_uniqueness: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    overlap_count: Optional[StrictInt] = Field(default=None, ge=0)
    measurement_mode: Optional[str] = None
    parent_candidate_key: Optional[bool] = None
    in_planning_scope: bool = True
    out_of_scope_tables: List[str] = Field(default_factory=list)
    assessment_status: JoinSafetyStatus
    references_valid: bool
    row_multiplication_risk: RowMultiplicationRisk
    grain_implications: List[str] = Field(default_factory=list)
    aggregation_risks: List[str] = Field(default_factory=list)
    supporting_evidence: List[str] = Field(default_factory=list)
    missing_evidence: List[str] = Field(default_factory=list)
    rationale: str = Field(..., min_length=1)

    @field_validator(
        "agent1_confidence",
        "child_coverage",
        "parent_coverage",
        "parent_uniqueness",
        "child_uniqueness",
        mode="before",
    )
    @classmethod
    def _finite_ratios(cls, value: object, info: object) -> object:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return _validate_finite_float(float(value), getattr(info, "field_name", "value"))
        return value

    @model_validator(mode="after")
    def _validate_relationship_consistency(self) -> "RelationshipAssessment":
        if self.references_valid and len(self.parent_columns) != len(self.child_columns):
            raise ValueError("parent_columns and child_columns must have equal length")
        if len(self.parent_columns) == len(self.child_columns):
            expected_kind = "single" if len(self.parent_columns) == 1 else "composite"
            if self.relationship_kind != expected_kind:
                raise ValueError(f"relationship_kind must be '{expected_kind}'")
        if not self.in_planning_scope:
            if not self.out_of_scope_tables:
                raise ValueError("out_of_scope_tables must be non-empty when in_planning_scope is false")
            if self.assessment_status == "recommended":
                raise ValueError("out-of-scope relationship cannot be marked recommended")
        elif self.out_of_scope_tables:
            raise ValueError("out_of_scope_tables must be empty when in_planning_scope is true")
        if not self.references_valid and self.assessment_status == "recommended":
            raise ValueError("relationship with invalid references cannot be marked recommended")
        return self


class AnalysisCandidate(BaseModel):
    """One eligible, conditional, or ineligible analytical operation candidate."""

    model_config = {"extra": "forbid"}

    candidate_id: str = Field(..., min_length=1)
    analysis_family: AnalysisFamily
    table_scope: List[str] = Field(..., min_length=1)
    required_columns: Dict[str, List[str]] = Field(default_factory=dict)
    eligibility_status: EligibilityStatus
    execution_owner: str = Field(..., min_length=1)
    execution_priority: AnalysisPriority
    rationale: str = Field(..., min_length=1)
    supporting_evidence: List[str] = Field(default_factory=list)
    prerequisites: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    invalidation_reasons: List[str] = Field(default_factory=list)
    geographic_mode: Optional[GeographicAnalysisMode] = None

    @model_validator(mode="after")
    def _validate_candidate(self) -> "AnalysisCandidate":
        if len(self.table_scope) != len(set(self.table_scope)):
            raise ValueError("table_scope must not contain duplicates")
        scope_set = set(self.table_scope)
        for table_name, columns in self.required_columns.items():
            if table_name not in scope_set:
                raise ValueError(
                    f"required_columns references table '{table_name}' outside candidate table_scope"
                )
            if len(columns) != len(set(columns)):
                raise ValueError(
                    f"required_columns['{table_name}'] must not contain duplicate column names"
                )
        if self.eligibility_status == "ineligible" and not self.invalidation_reasons:
            raise ValueError("ineligible analysis candidate must supply invalidation_reasons")
        if self.eligibility_status == "eligible" and self.invalidation_reasons:
            raise ValueError("eligible analysis candidate must not contain invalidation_reasons")
        if self.geographic_mode is not None and self.analysis_family != "geographic_analysis":
            raise ValueError("geographic_mode is valid only for geographic_analysis candidates")
        return self


class TableAnalysisPlan(BaseModel):
    """Per-table Phase 2 understanding and role summary."""

    model_config = {"extra": "forbid"}

    table_name: str = Field(..., min_length=1)
    understanding: TableUnderstanding
    column_roles: List[ColumnRoleAssessment] = Field(default_factory=list)
    suitable_measures: List[str] = Field(default_factory=list)
    suitable_dimensions: List[str] = Field(default_factory=list)
    identifier_columns: List[str] = Field(default_factory=list)
    temporal_columns: List[str] = Field(default_factory=list)
    status_columns: List[str] = Field(default_factory=list)
    text_columns: List[str] = Field(default_factory=list)
    geographic_columns: List[str] = Field(default_factory=list)
    unknown_columns: List[str] = Field(default_factory=list)
    table_warnings: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_table_plan(self) -> "TableAnalysisPlan":
        if self.table_name != self.understanding.table_name:
            raise ValueError("table_name must match understanding.table_name")
        if len(self.column_roles) != self.understanding.column_count:
            raise ValueError("column_roles length must match understanding.column_count")
        by_name: Dict[str, ColumnRoleAssessment] = {}
        for assessment in self.column_roles:
            if assessment.table_name != self.table_name:
                raise ValueError(
                    f"column role for '{assessment.column_name}' belongs to '{assessment.table_name}', "
                    f"expected '{self.table_name}'"
                )
            if assessment.column_name in by_name:
                raise ValueError(f"duplicate column role assessment for '{assessment.column_name}'")
            by_name[assessment.column_name] = assessment
        if set(by_name) != set(self.understanding.ordered_columns):
            raise ValueError("column_roles must cover exactly the table's ordered_columns")

        role_buckets: List[tuple[str, AnalyticalRole, List[str]]] = [
            ("suitable_measures", "measure", self.suitable_measures),
            ("suitable_dimensions", "dimension", self.suitable_dimensions),
            ("identifier_columns", "identifier", self.identifier_columns),
            ("temporal_columns", "temporal", self.temporal_columns),
            ("status_columns", "status", self.status_columns),
            ("text_columns", "text", self.text_columns),
            ("geographic_columns", "geographic", self.geographic_columns),
            ("unknown_columns", "unknown", self.unknown_columns),
        ]
        for bucket_name, required_role, names in role_buckets:
            if len(names) != len(set(names)):
                raise ValueError(f"{bucket_name} must not contain duplicates")
            for name in names:
                if name not in by_name:
                    raise ValueError(f"{bucket_name} references unknown column '{name}' in '{self.table_name}'")
                if required_role not in by_name[name].roles:
                    raise ValueError(
                        f"{bucket_name} lists column '{name}', which does not have role '{required_role}'"
                    )
        return self


class RelationshipPlanSummary(BaseModel):
    """Dataset-level rollup of relationship join-safety assessments."""

    model_config = {"extra": "forbid"}

    total_evaluated: StrictInt = Field(..., ge=0)
    recommended_count: StrictInt = Field(..., ge=0)
    conditional_count: StrictInt = Field(..., ge=0)
    unsafe_count: StrictInt = Field(..., ge=0)
    unassessed_count: StrictInt = Field(..., ge=0)
    relationships: List[RelationshipAssessment] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_counts(self) -> "RelationshipPlanSummary":
        ids = [rel.relationship_id for rel in self.relationships]
        if len(ids) != len(set(ids)):
            raise ValueError("relationship_id values must be unique")
        if self.total_evaluated != len(self.relationships):
            raise ValueError("total_evaluated must equal len(relationships)")
        expected = {
            "recommended": 0,
            "conditional": 0,
            "unsafe": 0,
            "unassessed": 0,
        }
        for rel in self.relationships:
            expected[rel.assessment_status] += 1
        if self.recommended_count != expected["recommended"]:
            raise ValueError("recommended_count does not match relationships")
        if self.conditional_count != expected["conditional"]:
            raise ValueError("conditional_count does not match relationships")
        if self.unsafe_count != expected["unsafe"]:
            raise ValueError("unsafe_count does not match relationships")
        if self.unassessed_count != expected["unassessed"]:
            raise ValueError("unassessed_count does not match relationships")
        return self


class AnalysisCandidatesSummary(BaseModel):
    """Rollup of eligible, conditional, and ineligible analysis candidates."""

    model_config = {"extra": "forbid"}

    total_candidates: StrictInt = Field(..., ge=0)
    eligible_count: StrictInt = Field(..., ge=0)
    conditional_count: StrictInt = Field(..., ge=0)
    ineligible_count: StrictInt = Field(..., ge=0)
    bounded_families: List[str] = Field(default_factory=list)
    candidates: List[AnalysisCandidate] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_counts(self) -> "AnalysisCandidatesSummary":
        ids = [cand.candidate_id for cand in self.candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("candidate_id values must be unique")
        if self.total_candidates != len(self.candidates):
            raise ValueError("total_candidates must equal len(candidates)")
        expected = {"eligible": 0, "conditional": 0, "ineligible": 0}
        for cand in self.candidates:
            expected[cand.eligibility_status] += 1
        if self.eligible_count != expected["eligible"]:
            raise ValueError("eligible_count does not match candidates")
        if self.conditional_count != expected["conditional"]:
            raise ValueError("conditional_count does not match candidates")
        if self.ineligible_count != expected["ineligible"]:
            raise ValueError("ineligible_count does not match candidates")
        return self


class PlanningScope(BaseModel):
    """Records available versus explicitly planned tables for this run."""

    model_config = {"extra": "forbid"}

    selection_mode: Literal["all_available", "explicit_selection"]
    available_tables: List[str] = Field(default_factory=list)
    planned_tables: List[str] = Field(default_factory=list)
    excluded_tables: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_scope(self) -> "PlanningScope":
        for label, values in (
            ("available_tables", self.available_tables),
            ("planned_tables", self.planned_tables),
            ("excluded_tables", self.excluded_tables),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"{label} must not contain duplicates")
        avail_set = set(self.available_tables)
        planned_set = set(self.planned_tables)
        excluded_set = set(self.excluded_tables)
        if planned_set & excluded_set:
            raise ValueError("planned_tables and excluded_tables must be disjoint")
        if planned_set | excluded_set != avail_set:
            raise ValueError("planned_tables union excluded_tables must equal available_tables")
        if self.selection_mode == "all_available" and self.excluded_tables:
            raise ValueError("selection_mode='all_available' cannot exclude available tables")
        return self


class AnalysisPlanReport(BaseModel):
    """Top-level Phase 2 artifact persisted as ``agent_2/analysis_plan.json``."""

    model_config = {"extra": "forbid"}

    schema_version: Literal["1.0"] = ANALYSIS_PLAN_SCHEMA_VERSION
    run_id: str = Field(..., min_length=1)
    agent_name: str = Field(..., min_length=1)
    agent_version: str = Field(..., min_length=1)
    planning_status: PlanStatus
    input_artifacts: AnalyticsInputReferences
    planning_scope: PlanningScope
    dataset_overview: Dict[str, object] = Field(default_factory=dict)
    tables: List[TableAnalysisPlan] = Field(default_factory=list)
    relationship_plan: RelationshipPlanSummary
    analysis_plan: AnalysisCandidatesSummary
    limitations: List[str] = Field(default_factory=list)
    warnings: List[PlanWarning] = Field(default_factory=list)
    planning_config: Dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_cross_references(self) -> "AnalysisPlanReport":
        table_names = [table.table_name for table in self.tables]
        if len(table_names) != len(set(table_names)):
            raise ValueError("tables must contain unique table_name values")
        planned_set = set(self.planning_scope.planned_tables)
        if set(table_names) != planned_set:
            raise ValueError("tables must match planning_scope.planned_tables exactly")

        columns_by_table = {
            table.table_name: set(table.understanding.ordered_columns)
            for table in self.tables
        }

        for rel in self.relationship_plan.relationships:
            if rel.in_planning_scope and rel.references_valid:
                if rel.parent_table not in planned_set or rel.child_table not in planned_set:
                    raise ValueError(
                        f"in-scope relationship '{rel.relationship_id}' references a table outside planned_tables"
                    )
                for col in rel.parent_columns:
                    if col not in columns_by_table[rel.parent_table]:
                        raise ValueError(
                            f"relationship '{rel.relationship_id}' references unknown parent column '{col}' "
                            f"in table '{rel.parent_table}'"
                        )
                for col in rel.child_columns:
                    if col not in columns_by_table[rel.child_table]:
                        raise ValueError(
                            f"relationship '{rel.relationship_id}' references unknown child column '{col}' "
                            f"in table '{rel.child_table}'"
                        )

        for candidate in self.analysis_plan.candidates:
            for table_name in candidate.table_scope:
                if table_name not in planned_set:
                    raise ValueError(
                        f"candidate '{candidate.candidate_id}' references table '{table_name}' "
                        "outside planning_scope.planned_tables"
                    )
            for table_name, columns in candidate.required_columns.items():
                valid_cols = columns_by_table[table_name]
                missing = [col for col in columns if col not in valid_cols]
                if missing:
                    raise ValueError(
                        f"candidate '{candidate.candidate_id}' references unknown column '{missing[0]}' "
                        f"in table '{table_name}'"
                    )
        return self
