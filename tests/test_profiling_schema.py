"""Comprehensive tests for schemas.profiling_schema."""
from __future__ import annotations
import copy, json, math
from typing import Any, Dict, List
import pytest
from pydantic import ValidationError
from schemas.profiling_schema import (
    SCHEMA_VERSION, AgentMetadata, InputSourceMetadata, SourceFailure,
    InputManifest, NullStatistics, UniquenessStatistics, DuplicateRowStatistics,
    NumericStatistics, TopValue, CategoricalStatistics, DatetimeStatistics,
    ColumnProfile, CandidateKey, QualityFinding, QualityResult,
    RelationshipCandidate, TableProfile, CleaningTransformationEvent,
    CleaningSummary, CleaningResult, PreprocessingRecommendation,
    PreprocessingSummary, DatasetSummary, LLMInterpretation, Provenance,
    ProfilingReport,
)

# ── Fixtures ──────────────────────────────────────────────────────────────

def _agent() -> Dict[str, Any]:
    return {"agent_name": "ProfilingAgent", "agent_version": "0.1.0"}

def _source() -> Dict[str, Any]:
    return {"filename": "data.csv", "extension": ".csv", "source_format": "csv"}

def _manifest(n: int = 1) -> Dict[str, Any]:
    return {"source_count": n, "sources": [_source() for _ in range(n)]}

def _nulls(mc: int = 5, mp: float = 10.0) -> Dict[str, Any]:
    return {"missing_count": mc, "missing_percentage": mp}

def _uniq(uc: int = 90, ur: float = 0.9) -> Dict[str, Any]:
    return {"unique_count": uc, "uniqueness_ratio": ur, "duplicated_non_null_count": 10}

def _dup_rows(dc: int = 4, edc: int = 2, dp: float = 4.0) -> Dict[str, Any]:
    return {"duplicate_row_count": dc, "extra_duplicate_row_count": edc, "duplicate_row_percentage": dp}

def _numeric() -> Dict[str, Any]:
    return {"count": 95, "missing_count": 5, "finite_count": 93, "infinite_count": 2,
            "minimum": 0.0, "maximum": 100.0, "mean": 50.0, "median": 49.0,
            "standard_deviation": 20.0, "variance": 400.0,
            "quantiles": {"0.25": 25.0, "0.5": 49.0, "0.75": 75.0}}

def _categorical() -> Dict[str, Any]:
    return {"count": 95, "missing_count": 5, "unique_count": 10,
            "distinct_non_null_count": 10, "cardinality": 10,
            "top_values": [{"value": "a", "count": 30, "percentage": 31.6}]}

def _datetime() -> Dict[str, Any]:
    return {"count": 95, "missing_count": 5, "invalid_count": 0,
            "minimum": "2020-01-01T00:00:00", "maximum": "2023-12-31T00:00:00",
            "temporal_range_seconds": 126230400.0}

def _col(cid: str = "col_0", sn: str = "amount", pos: int = 0,
         pt: str = "float64", num: bool = True) -> Dict[str, Any]:
    d: Dict[str, Any] = {"column_id": cid, "source_name": sn, "position": pos,
         "physical_type": pt, "nulls": _nulls(), "uniqueness": _uniq()}
    if num:
        d["numeric"] = _numeric()
    return d

def _table(tid: str = "t1", sn: str = "orders", rc: int = 100,
           cc: int = 1, cols: List[Dict] | None = None) -> Dict[str, Any]:
    if cols is None:
        cols = [_col()] if cc > 0 else []
    return {"table_id": tid, "source_name": sn, "row_count": rc,
            "column_count": len(cols), "columns": cols, "duplicate_rows": _dup_rows()}

def _finding(fid: str = "f1", sev: str = "warning", tid: str | None = "t1") -> Dict[str, Any]:
    return {"finding_id": fid, "severity": sev, "table_id": tid,
            "columns": ["amount"], "message": "High missing rate.",
            "evidence": {"rate": 0.5}, "recommended_action": "Investigate.",
            "rule_version": "quality_rules_1.0"}

def _relationship(pt: str = "t1", pc: List[str] | None = None,
                  ct: str = "t2", cc_: List[str] | None = None) -> Dict[str, Any]:
    return {"parent_table": pt, "parent_columns": pc or ["col_0"],
            "child_table": ct, "child_columns": cc_ or ["col_1"],
            "relationship_type": "one_to_many", "confidence": 0.85,
            "confidence_level": "high", "evidence": {}, "measurement": {}}

def _cleaning_event(eid: str = "cleaning_0001", op: str = "trim_string_whitespace",
                    status: str = "applied", cells: int = 5) -> Dict[str, Any]:
    return {"event_id": eid, "table_name": "orders", "operation": op,
            "status": status, "column_position": 0, "original_column_name": "name",
            "result_column_name": "name", "affected_cells": cells, "affected_rows": None,
            "rows_before": None, "rows_after": None, "reason_code": None, "details": {}}

def _cleaning_summary(ta: int = 1, ts: int = 0, vc: int = 5,
                      rr: int = 0, cr: int = 0) -> Dict[str, Any]:
    return {"table_count": 1, "transformations_applied": ta,
            "transformations_skipped": ts, "values_changed": vc,
            "rows_removed": rr, "columns_renamed": cr}

def _provenance() -> Dict[str, Any]:
    return {"created_at": "2026-10-17T00:00:00Z", "tool_versions": {"pandas": "3.0.0"}}

def _dataset(tc: int = 2, tr: int = 200, tcol: int = 2, relc: int = 1) -> Dict[str, Any]:
    return {"table_count": tc, "total_rows": tr, "total_columns": tcol, "relationship_count": relc}

def _full_report() -> Dict[str, Any]:
    t1 = _table("t1", "orders", 100, 1, [_col("col_0", "amount", 0)])
    t2 = _table("t2", "items", 100, 1, [_col("col_1", "price", 0)])
    return {"schema_version": SCHEMA_VERSION, "run_id": "run-001",
            "agent": _agent(), "input": _manifest(),
            "dataset": _dataset(2, 200, 2, 1),
            "tables": [t1, t2],
            "relationships": [_relationship("t1", ["col_0"], "t2", ["col_1"])],
            "cross_table_findings": [], "provenance": _provenance()}

# ── A. Valid model construction ───────────────────────────────────────────

class TestValidConstruction:
    def test_agent_metadata(self):
        m = AgentMetadata(**_agent())
        assert m.agent_name == "ProfilingAgent"

    def test_input_source(self):
        s = InputSourceMetadata(**_source())
        assert s.filename == "data.csv"

    def test_manifest(self):
        m = InputManifest(**_manifest(2))
        assert m.source_count == 2

    def test_null_stats(self):
        assert NullStatistics(**_nulls()).missing_count == 5

    def test_uniqueness_stats(self):
        assert UniquenessStatistics(**_uniq()).unique_count == 90

    def test_dup_row_stats(self):
        assert DuplicateRowStatistics(**_dup_rows()).duplicate_row_count == 4

    def test_numeric_stats(self):
        assert NumericStatistics(**_numeric()).mean == 50.0

    def test_categorical_stats(self):
        assert CategoricalStatistics(**_categorical()).cardinality == 10

    def test_datetime_stats(self):
        assert DatetimeStatistics(**_datetime()).count == 95

    def test_column_profile(self):
        c = ColumnProfile(**_col())
        assert c.column_id == "col_0"

    def test_candidate_key(self):
        k = CandidateKey(column_ids=["col_0"], confidence=0.99)
        assert k.confidence == 0.99

    def test_quality_finding(self):
        f = QualityFinding(**_finding())
        assert f.severity == "warning"

    def test_quality_result(self):
        r = QualityResult(finding_count=1, severity_counts={"info": 0, "warning": 1, "error": 0},
                          findings=[QualityFinding(**_finding())])
        assert r.finding_count == 1

    def test_relationship(self):
        r = RelationshipCandidate(**_relationship())
        assert r.confidence == 0.85

    def test_table_profile(self):
        t = TableProfile(**_table())
        assert t.row_count == 100

    def test_table_profile_with_findings(self):
        """Table-level quality findings are full QualityFinding objects."""
        f = _finding("f1", "warning", "t1")
        t = _table("t1", "orders", 100, 1, [_col("col_0", "amount", 0)])
        t["quality_findings"] = [f]
        tp = TableProfile(**t)
        assert tp.quality_findings[0].finding_id == "f1"
        assert tp.quality_findings[0].severity == "warning"

    def test_cleaning_event(self):
        e = CleaningTransformationEvent(**_cleaning_event())
        assert e.status == "applied"

    def test_cleaning_summary(self):
        s = CleaningSummary(**_cleaning_summary())
        assert s.values_changed == 5

    def test_cleaning_result(self):
        r = CleaningResult(transformation_log=[CleaningTransformationEvent(**_cleaning_event())],
                           summary=CleaningSummary(**_cleaning_summary()),
                           cleaning_rule_version="cleaning_rules_1.0")
        assert r.cleaning_rule_version == "cleaning_rules_1.0"

    def test_preprocessing_summary(self):
        p = PreprocessingSummary()
        assert p.recommendations == []

    def test_dataset_summary(self):
        d = DatasetSummary(**_dataset())
        assert d.table_count == 2

    def test_llm_interpretation(self):
        i = LLMInterpretation(summary="Good data.")
        assert i.summary == "Good data."

    def test_provenance(self):
        p = Provenance(**_provenance())
        assert p.created_at == "2026-10-17T00:00:00Z"

    def test_complete_report(self):
        r = ProfilingReport(**_full_report())
        assert r.schema_version == SCHEMA_VERSION

# ── B. Required-field tests ───────────────────────────────────────────────

class TestRequiredFields:
    @pytest.mark.parametrize("field", ["schema_version", "run_id", "agent", "input", "dataset", "provenance"])
    def test_report_missing_top_level(self, field):
        data = _full_report()
        del data[field]
        with pytest.raises(ValidationError):
            ProfilingReport(**data)

    def test_table_missing_table_id(self):
        d = _table(); del d["table_id"]
        with pytest.raises(ValidationError): TableProfile(**d)

    def test_column_missing_column_id(self):
        d = _col(); del d["column_id"]
        with pytest.raises(ValidationError): ColumnProfile(**d)

    def test_finding_missing_id(self):
        d = _finding(); del d["finding_id"]
        with pytest.raises(ValidationError): QualityFinding(**d)

    def test_finding_missing_severity(self):
        d = _finding(); del d["severity"]
        with pytest.raises(ValidationError): QualityFinding(**d)

    def test_relationship_missing_parent(self):
        d = _relationship(); del d["parent_table"]
        with pytest.raises(ValidationError): RelationshipCandidate(**d)

    def test_event_missing_operation(self):
        d = _cleaning_event(); del d["operation"]
        with pytest.raises(ValidationError): CleaningTransformationEvent(**d)

    def test_event_missing_status(self):
        d = _cleaning_event(); del d["status"]
        with pytest.raises(ValidationError): CleaningTransformationEvent(**d)

    def test_table_missing_row_count(self):
        d = _table(); del d["row_count"]
        with pytest.raises(ValidationError): TableProfile(**d)

# ── C. Type and range validation ──────────────────────────────────────────

class TestTypeAndRange:
    def test_negative_row_count(self):
        d = _table(); d["row_count"] = -1
        with pytest.raises(ValidationError): TableProfile(**d)

    def test_negative_column_count(self):
        d = _table(); d["column_count"] = -1
        with pytest.raises(ValidationError): TableProfile(**d)

    def test_negative_dup_count(self):
        with pytest.raises(ValidationError): DuplicateRowStatistics(duplicate_row_count=-1)

    def test_negative_position(self):
        d = _col(); d["position"] = -1
        with pytest.raises(ValidationError): ColumnProfile(**d)

    def test_rate_below_zero(self):
        with pytest.raises(ValidationError): NullStatistics(missing_count=0, missing_percentage=-0.1)

    def test_rate_above_100(self):
        with pytest.raises(ValidationError): NullStatistics(missing_count=0, missing_percentage=100.1)

    def test_confidence_below_zero(self):
        d = _relationship(); d["confidence"] = -0.1
        with pytest.raises(ValidationError): RelationshipCandidate(**d)

    def test_confidence_above_one(self):
        d = _relationship(); d["confidence"] = 1.1
        with pytest.raises(ValidationError): RelationshipCandidate(**d)

    def test_empty_table_id(self):
        d = _table(); d["table_id"] = ""
        with pytest.raises(ValidationError): TableProfile(**d)

    def test_empty_column_id(self):
        d = _col(); d["column_id"] = ""
        with pytest.raises(ValidationError): ColumnProfile(**d)

    def test_empty_finding_message(self):
        d = _finding(); d["message"] = ""
        with pytest.raises(ValidationError): QualityFinding(**d)

    def test_invalid_severity(self):
        d = _finding(); d["severity"] = "critical"
        with pytest.raises(ValidationError): QualityFinding(**d)

    def test_invalid_status(self):
        d = _cleaning_event(); d["status"] = "failed"
        with pytest.raises(ValidationError): CleaningTransformationEvent(**d)

    def test_unsupported_schema_version(self):
        d = _full_report(); d["schema_version"] = "2.0"
        with pytest.raises(ValidationError): ProfilingReport(**d)

    def test_nan_numeric_mean(self):
        d = _numeric(); d["mean"] = float("nan")
        with pytest.raises(ValidationError): NumericStatistics(**d)

    def test_inf_numeric_max(self):
        d = _numeric(); d["maximum"] = float("inf")
        with pytest.raises(ValidationError): NumericStatistics(**d)

    def test_nan_confidence(self):
        d = _relationship(); d["confidence"] = float("nan")
        with pytest.raises(ValidationError): RelationshipCandidate(**d)

    def test_uniqueness_ratio_above_one(self):
        with pytest.raises(ValidationError):
            UniquenessStatistics(unique_count=10, uniqueness_ratio=1.1)

    def test_invalid_relationship_type(self):
        d = _relationship(); d["relationship_type"] = "many_to_many"
        with pytest.raises(ValidationError): RelationshipCandidate(**d)

# ── C2. Strict integer validation (§1) ───────────────────────────────────

class TestStrictIntValidation:
    """Booleans must be rejected for all integer count/size/position fields."""

    def test_boolean_rejected_for_row_count(self):
        d = _table(); d["row_count"] = True
        with pytest.raises(ValidationError): TableProfile(**d)

    def test_boolean_rejected_for_column_count(self):
        d = _table(); d["column_count"] = False
        with pytest.raises(ValidationError): TableProfile(**d)

    def test_boolean_rejected_for_source_count(self):
        with pytest.raises(ValidationError):
            InputManifest(source_count=True, sources=[InputSourceMetadata(**_source())])

    def test_boolean_rejected_for_missing_count(self):
        with pytest.raises(ValidationError):
            NullStatistics(missing_count=True)

    def test_boolean_rejected_for_position(self):
        d = _col(); d["position"] = False
        with pytest.raises(ValidationError): ColumnProfile(**d)

    def test_boolean_rejected_for_duplicate_row_count(self):
        with pytest.raises(ValidationError):
            DuplicateRowStatistics(duplicate_row_count=True)

    def test_boolean_rejected_for_numeric_count(self):
        d = _numeric(); d["count"] = True
        with pytest.raises(ValidationError): NumericStatistics(**d)

    def test_boolean_rejected_for_file_size(self):
        d = _source(); d["file_size_bytes"] = True
        with pytest.raises(ValidationError): InputSourceMetadata(**d)

    def test_boolean_rejected_for_severity_count(self):
        with pytest.raises(ValidationError):
            QualityResult(finding_count=0,
                          severity_counts={"info": False, "warning": 0, "error": 0},
                          findings=[])

    def test_boolean_rejected_for_affected_cells(self):
        d = _cleaning_event(); d["affected_cells"] = True
        with pytest.raises(ValidationError): CleaningTransformationEvent(**d)

    def test_boolean_rejected_for_table_count_dataset(self):
        with pytest.raises(ValidationError):
            DatasetSummary(table_count=True, total_rows=0)

    def test_boolean_rejected_for_summary_transformations_applied(self):
        with pytest.raises(ValidationError):
            CleaningSummary(table_count=1, transformations_applied=True,
                            transformations_skipped=0, values_changed=0,
                            rows_removed=0, columns_renamed=0)

    def test_boolean_rejected_for_finding_count(self):
        with pytest.raises(ValidationError):
            QualityResult(finding_count=False,
                          severity_counts={"info": 0, "warning": 0, "error": 0},
                          findings=[])

    def test_real_integer_still_accepted(self):
        """Legitimate integer values must still work."""
        assert NullStatistics(missing_count=0).missing_count == 0
        assert NullStatistics(missing_count=42).missing_count == 42

# ── D. Statistical consistency ────────────────────────────────────────────

class TestStatisticalConsistency:
    def test_column_count_mismatch(self):
        d = _table(); d["column_count"] = 5
        with pytest.raises(ValidationError): TableProfile(**d)

    def test_quality_finding_count_mismatch(self):
        with pytest.raises(ValidationError):
            QualityResult(finding_count=2,
                          severity_counts={"info": 0, "warning": 1, "error": 0},
                          findings=[QualityFinding(**_finding())])

    def test_severity_total_mismatch(self):
        with pytest.raises(ValidationError):
            QualityResult(finding_count=1,
                          severity_counts={"info": 1, "warning": 0, "error": 0},
                          findings=[QualityFinding(**_finding())])

    def test_empty_findings_valid(self):
        r = QualityResult(finding_count=0,
                          severity_counts={"info": 0, "warning": 0, "error": 0},
                          findings=[])
        assert r.finding_count == 0

    def test_empty_table_no_division_error(self):
        t = TableProfile(table_id="t", source_name="empty", row_count=0,
                          column_count=0, columns=[])
        assert t.row_count == 0

    def test_dataset_total_rows_mismatch(self):
        d = _full_report(); d["dataset"]["total_rows"] = 999
        with pytest.raises(ValidationError): ProfilingReport(**d)

    def test_dataset_table_count_mismatch(self):
        d = _full_report(); d["dataset"]["table_count"] = 5
        with pytest.raises(ValidationError): ProfilingReport(**d)

    def test_dataset_total_columns_mismatch(self):
        d = _full_report(); d["dataset"]["total_columns"] = 999
        with pytest.raises(ValidationError): ProfilingReport(**d)

    def test_dataset_relationship_count_mismatch(self):
        d = _full_report(); d["dataset"]["relationship_count"] = 5
        with pytest.raises(ValidationError): ProfilingReport(**d)

# ── E. Input-manifest consistency ─────────────────────────────────────────

class TestManifestConsistency:
    def test_source_count_matches(self):
        m = InputManifest(**_manifest(3))
        assert m.source_count == 3

    def test_source_count_mismatch(self):
        d = _manifest(2); d["source_count"] = 1
        with pytest.raises(ValidationError): InputManifest(**d)

    def test_empty_sources_valid(self):
        m = InputManifest(source_count=0, sources=[])
        assert m.source_count == 0

    def test_failed_source_counted(self):
        m = InputManifest(source_count=2,
                          sources=[InputSourceMetadata(**_source())],
                          failed_sources=[SourceFailure(filename="bad.csv", reason="corrupt")])
        assert m.source_count == 2

    def test_negative_file_size(self):
        d = _source(); d["file_size_bytes"] = -1
        with pytest.raises(ValidationError): InputSourceMetadata(**d)

    def test_optional_sheet_name(self):
        s = InputSourceMetadata(**_source())
        assert s.sheet_name is None

# ── F. Relationship tests ────────────────────────────────────────────────

class TestRelationships:
    def test_one_to_one(self):
        d = _relationship(); d["relationship_type"] = "one_to_one"
        r = RelationshipCandidate(**d)
        assert r.relationship_type == "one_to_one"

    def test_one_to_many(self):
        r = RelationshipCandidate(**_relationship())
        assert r.relationship_type == "one_to_many"

    def test_composite_mapping(self):
        r = RelationshipCandidate(**_relationship("t1", ["a", "b"], "t2", ["c", "d"]))
        assert len(r.parent_columns) == 2

    def test_mismatched_mapping_length(self):
        with pytest.raises(ValidationError):
            RelationshipCandidate(**_relationship("t1", ["a", "b"], "t2", ["c"]))

    def test_empty_parent_table(self):
        d = _relationship(); d["parent_table"] = ""
        with pytest.raises(ValidationError): RelationshipCandidate(**d)

    def test_empty_parent_column(self):
        d = _relationship(); d["parent_columns"] = [""]
        with pytest.raises(ValidationError): RelationshipCandidate(**d)

    def test_confidence_zero(self):
        d = _relationship(); d["confidence"] = 0.0
        r = RelationshipCandidate(**d)
        assert r.confidence == 0.0

    def test_confidence_one(self):
        d = _relationship(); d["confidence"] = 1.0
        r = RelationshipCandidate(**d)
        assert r.confidence == 1.0

    def test_dangling_parent_table_in_report(self):
        d = _full_report()
        d["relationships"][0]["parent_table"] = "nonexistent"
        with pytest.raises(ValidationError): ProfilingReport(**d)

    def test_dangling_child_column_in_report(self):
        d = _full_report()
        d["relationships"][0]["child_columns"] = ["nonexistent"]
        with pytest.raises(ValidationError): ProfilingReport(**d)

    def test_optional_evidence(self):
        r = RelationshipCandidate(**_relationship())
        assert r.evidence == {}

    def test_ambiguous_source_name_rejected(self):
        """When duplicate source_names exist, relationship refs must use column_id."""
        cols = [_col("c0", "value", 0), _col("c1", "value", 1, num=False)]
        t1 = _table("t1", "orders", 100, 2, cols)
        t2 = _table("t2", "items", 100, 1, [_col("col_1", "price", 0)])
        d = _full_report()
        d["tables"] = [t1, t2]
        d["dataset"] = _dataset(2, 200, 3, 1)
        d["relationships"] = [_relationship("t1", ["value"], "t2", ["col_1"])]
        with pytest.raises(ValidationError, match="ambiguous"):
            ProfilingReport(**d)

    def test_unambiguous_source_name_accepted(self):
        """Unique source_name is accepted as fallback."""
        d = _full_report()
        d["relationships"][0]["parent_columns"] = ["amount"]
        d["relationships"][0]["child_columns"] = ["price"]
        r = ProfilingReport(**d)
        assert len(r.relationships) == 1

# ── G. Quality Engine compatibility ──────────────────────────────────────

class TestQualityCompatibility:
    @pytest.mark.parametrize("sev", ["info", "warning", "error"])
    def test_valid_severity(self, sev):
        d = _finding(); d["severity"] = sev
        f = QualityFinding(**d)
        assert f.severity == sev

    def test_null_table_id(self):
        d = _finding(); d["table_id"] = None
        f = QualityFinding(**d)
        assert f.table_id is None

    def test_structured_evidence(self):
        d = _finding(); d["evidence"] = {"rate": 0.5, "details": {"a": 1}}
        f = QualityFinding(**d)
        assert f.evidence["rate"] == 0.5

    def test_optional_recommended_action(self):
        d = _finding(); d["recommended_action"] = None
        f = QualityFinding(**d)
        assert f.recommended_action is None

    def test_severity_missing_key(self):
        with pytest.raises(ValidationError):
            QualityResult(finding_count=0,
                          severity_counts={"info": 0, "warning": 0},
                          findings=[])

    def test_negative_severity_count(self):
        with pytest.raises(ValidationError):
            QualityResult(finding_count=0,
                          severity_counts={"info": 0, "warning": 0, "error": -1},
                          findings=[])

# ── H. Cleaning metadata compatibility ───────────────────────────────────

class TestCleaningMetadata:
    def test_applied_event(self):
        e = CleaningTransformationEvent(**_cleaning_event())
        assert e.status == "applied"

    def test_no_change_event(self):
        d = _cleaning_event(status="no_change", cells=0)
        e = CleaningTransformationEvent(**d)
        assert e.status == "no_change"

    def test_skipped_event_with_reason(self):
        d = _cleaning_event(status="skipped", cells=0)
        d["reason_code"] = "categorical_column_unsupported"
        e = CleaningTransformationEvent(**d)
        assert e.reason_code == "categorical_column_unsupported"

    def test_before_after_rows(self):
        d = _cleaning_event()
        d["rows_before"] = 100; d["rows_after"] = 95; d["affected_rows"] = 5
        e = CleaningTransformationEvent(**d)
        assert e.rows_before == 100

    def test_rows_after_exceeds_before(self):
        d = _cleaning_event(); d["rows_before"] = 10; d["rows_after"] = 15
        with pytest.raises(ValidationError): CleaningTransformationEvent(**d)

    def test_negative_affected_cells(self):
        d = _cleaning_event(); d["affected_cells"] = -1
        with pytest.raises(ValidationError): CleaningTransformationEvent(**d)

    def test_invalid_status(self):
        d = _cleaning_event(); d["status"] = "error"
        with pytest.raises(ValidationError): CleaningTransformationEvent(**d)

    def test_summary_applied_mismatch(self):
        events = [CleaningTransformationEvent(**_cleaning_event())]
        with pytest.raises(ValidationError):
            CleaningResult(transformation_log=events,
                           summary=CleaningSummary(**_cleaning_summary(ta=5)),
                           cleaning_rule_version="cleaning_rules_1.0")

    def test_zero_events(self):
        r = CleaningResult(transformation_log=[],
                           summary=CleaningSummary(**_cleaning_summary(ta=0, vc=0)),
                           cleaning_rule_version="cleaning_rules_1.0")
        assert len(r.transformation_log) == 0

    def test_event_details_serializable(self):
        d = _cleaning_event(); d["details"] = {"rename": True, "from": "A", "to": "a"}
        e = CleaningTransformationEvent(**d)
        json.dumps(e.model_dump())

    def test_cleaning_rule_version_preserved(self):
        r = CleaningResult(transformation_log=[CleaningTransformationEvent(**_cleaning_event())],
                           summary=CleaningSummary(**_cleaning_summary()),
                           cleaning_rule_version="cleaning_rules_1.0")
        assert r.cleaning_rule_version == "cleaning_rules_1.0"

    def test_nullable_column_name(self):
        d = _cleaning_event(); d["original_column_name"] = None
        e = CleaningTransformationEvent(**d)
        assert e.original_column_name is None

# ── H2. Cleaning-summary consistency (§5) ────────────────────────────────

class TestCleaningSummaryConsistency:
    """Verify derived summary fields match transformation log."""

    def test_values_changed_mismatch(self):
        events = [CleaningTransformationEvent(**_cleaning_event(cells=10))]
        with pytest.raises(ValidationError, match="values_changed"):
            CleaningResult(transformation_log=events,
                           summary=CleaningSummary(**_cleaning_summary(ta=1, vc=999)),
                           cleaning_rule_version="r1")

    def test_values_changed_correct(self):
        e1 = _cleaning_event("e1", cells=3)
        e2 = _cleaning_event("e2", cells=7)
        events = [CleaningTransformationEvent(**e1), CleaningTransformationEvent(**e2)]
        r = CleaningResult(transformation_log=events,
                           summary=CleaningSummary(**_cleaning_summary(ta=2, vc=10)),
                           cleaning_rule_version="r1")
        assert r.summary.values_changed == 10

    def test_values_changed_includes_all_events(self):
        """Cleaner sums affected_cells across ALL events, not just applied."""
        e_applied = _cleaning_event("e1", cells=5)
        e_nochange = _cleaning_event("e2", status="no_change", cells=0)
        e_skipped = _cleaning_event("e3", status="skipped", cells=0)
        events = [
            CleaningTransformationEvent(**e_applied),
            CleaningTransformationEvent(**e_nochange),
            CleaningTransformationEvent(**e_skipped),
        ]
        r = CleaningResult(transformation_log=events,
                           summary=CleaningSummary(**_cleaning_summary(ta=1, ts=1, vc=5)),
                           cleaning_rule_version="r1")
        assert r.summary.values_changed == 5

    def test_rows_removed_drop_exact_duplicate_rows_mismatch(self):
        ev = _cleaning_event("e1", op="drop_exact_duplicate_rows", cells=0)
        ev["affected_rows"] = 5; ev["rows_before"] = 100; ev["rows_after"] = 95
        events = [CleaningTransformationEvent(**ev)]
        with pytest.raises(ValidationError, match="rows_removed"):
            CleaningResult(transformation_log=events,
                           summary=CleaningSummary(**_cleaning_summary(ta=1, vc=0, rr=999)),
                           cleaning_rule_version="r1")

    def test_rows_removed_drop_exact_duplicate_rows_correct(self):
        ev = _cleaning_event("e1", op="drop_exact_duplicate_rows", cells=0)
        ev["affected_rows"] = 5; ev["rows_before"] = 100; ev["rows_after"] = 95
        events = [CleaningTransformationEvent(**ev)]
        r = CleaningResult(transformation_log=events,
                           summary=CleaningSummary(**_cleaning_summary(ta=1, vc=0, rr=5)),
                           cleaning_rule_version="r1")
        assert r.summary.rows_removed == 5

    def test_rows_removed_no_change_duplicate_event(self):
        """A no_change drop_exact_duplicate_rows event contributes 0."""
        ev = _cleaning_event("e1", op="drop_exact_duplicate_rows", cells=0)
        ev["status"] = "no_change"; ev["affected_rows"] = 0
        ev["rows_before"] = 100; ev["rows_after"] = 100
        events = [CleaningTransformationEvent(**ev)]
        r = CleaningResult(transformation_log=events,
                           summary=CleaningSummary(**_cleaning_summary(ta=0, vc=0, rr=0)),
                           cleaning_rule_version="r1")
        assert r.summary.rows_removed == 0

    def test_columns_renamed_normalize_column_names_mismatch(self):
        ev = _cleaning_event("e1", op="normalize_column_names", cells=0)
        ev["details"] = {"rename": True}
        events = [CleaningTransformationEvent(**ev)]
        with pytest.raises(ValidationError, match="columns_renamed"):
            CleaningResult(transformation_log=events,
                           summary=CleaningSummary(**_cleaning_summary(ta=1, vc=0, cr=5)),
                           cleaning_rule_version="r1")

    def test_columns_renamed_normalize_column_names_correct(self):
        ev = _cleaning_event("e1", op="normalize_column_names", cells=0)
        ev["details"] = {"rename": True}
        events = [CleaningTransformationEvent(**ev)]
        r = CleaningResult(transformation_log=events,
                           summary=CleaningSummary(**_cleaning_summary(ta=1, vc=0, cr=1)),
                           cleaning_rule_version="r1")
        assert r.summary.columns_renamed == 1

    def test_skipped_events_not_counted_as_applied(self):
        ev = _cleaning_event("e1", status="skipped", cells=0)
        events = [CleaningTransformationEvent(**ev)]
        r = CleaningResult(transformation_log=events,
                           summary=CleaningSummary(**_cleaning_summary(ta=0, ts=1, vc=0)),
                           cleaning_rule_version="r1")
        assert r.summary.transformations_applied == 0
        assert r.summary.transformations_skipped == 1

    def test_no_change_events_not_counted_as_applied(self):
        ev = _cleaning_event("e1", status="no_change", cells=0)
        events = [CleaningTransformationEvent(**ev)]
        r = CleaningResult(transformation_log=events,
                           summary=CleaningSummary(**_cleaning_summary(ta=0, vc=0)),
                           cleaning_rule_version="r1")
        assert r.summary.transformations_applied == 0

# ── H3. Event semantic validation ────────────────────────────────────────

class TestEventSemanticValidation:
    """Non-applied events must not claim changes; applied dup-removal must be self-consistent."""

    def test_no_change_nonzero_affected_cells_rejected(self):
        d = _cleaning_event("e1", status="no_change", cells=5)
        with pytest.raises(ValidationError, match="affected_cells"):
            CleaningTransformationEvent(**d)

    def test_skipped_nonzero_affected_cells_rejected(self):
        d = _cleaning_event("e1", status="skipped", cells=3)
        with pytest.raises(ValidationError, match="affected_cells"):
            CleaningTransformationEvent(**d)

    def test_no_change_nonzero_affected_rows_rejected(self):
        d = _cleaning_event("e1", status="no_change", cells=0)
        d["affected_rows"] = 5
        with pytest.raises(ValidationError, match="affected_rows"):
            CleaningTransformationEvent(**d)

    def test_skipped_nonzero_affected_rows_rejected(self):
        d = _cleaning_event("e1", status="skipped", cells=0)
        d["affected_rows"] = 1
        with pytest.raises(ValidationError, match="affected_rows"):
            CleaningTransformationEvent(**d)

    def test_no_change_unequal_rows_rejected(self):
        d = _cleaning_event("e1", status="no_change", cells=0)
        d["rows_before"] = 100; d["rows_after"] = 90
        with pytest.raises(ValidationError, match="equal"):
            CleaningTransformationEvent(**d)

    def test_skipped_unequal_rows_rejected(self):
        d = _cleaning_event("e1", status="skipped", cells=0)
        d["rows_before"] = 50; d["rows_after"] = 40
        with pytest.raises(ValidationError, match="equal"):
            CleaningTransformationEvent(**d)

    def test_no_change_zero_everything_valid(self):
        d = _cleaning_event("e1", status="no_change", cells=0)
        d["affected_rows"] = 0; d["rows_before"] = 100; d["rows_after"] = 100
        e = CleaningTransformationEvent(**d)
        assert e.affected_cells == 0

    def test_applied_dup_removal_affected_rows_mismatch(self):
        d = _cleaning_event("e1", op="drop_exact_duplicate_rows", cells=0)
        d["affected_rows"] = 10; d["rows_before"] = 100; d["rows_after"] = 95
        with pytest.raises(ValidationError, match="affected_rows"):
            CleaningTransformationEvent(**d)

    def test_applied_dup_removal_affected_rows_consistent(self):
        d = _cleaning_event("e1", op="drop_exact_duplicate_rows", cells=0)
        d["affected_rows"] = 5; d["rows_before"] = 100; d["rows_after"] = 95
        e = CleaningTransformationEvent(**d)
        assert e.affected_rows == 5

# ── I. Table and column reference integrity ──────────────────────────────

class TestReferenceIntegrity:
    def test_valid_report_passes(self):
        r = ProfilingReport(**_full_report())
        assert len(r.tables) == 2

    def test_duplicate_table_id(self):
        d = _full_report()
        d["tables"][1]["table_id"] = "t1"
        with pytest.raises(ValidationError): ProfilingReport(**d)

    def test_duplicate_column_id(self):
        cols = [_col("col_0", "a", 0), _col("col_0", "b", 1)]
        t = {"table_id": "t", "source_name": "s", "row_count": 10,
             "column_count": 2, "columns": cols}
        with pytest.raises(ValidationError): TableProfile(**t)

    def test_finding_references_invalid_table(self):
        d = _full_report()
        d["cross_table_findings"] = [_finding("f1", "info", "nonexistent")]
        with pytest.raises(ValidationError): ProfilingReport(**d)

    def test_finding_null_table_ref_allowed(self):
        d = _full_report()
        f = _finding("f1", "info", None)
        d["cross_table_findings"] = [f]
        r = ProfilingReport(**d)
        assert r.cross_table_findings[0].table_id is None

    def test_relationship_unknown_child_table(self):
        d = _full_report()
        d["relationships"][0]["child_table"] = "missing_table"
        with pytest.raises(ValidationError): ProfilingReport(**d)

    def test_relationship_unknown_parent_column(self):
        d = _full_report()
        d["relationships"][0]["parent_columns"] = ["missing_col"]
        with pytest.raises(ValidationError): ProfilingReport(**d)

    def test_source_name_reference_works(self):
        """Column references can use source_name."""
        d = _full_report()
        d["relationships"][0]["parent_columns"] = ["amount"]
        d["relationships"][0]["child_columns"] = ["price"]
        r = ProfilingReport(**d)
        assert len(r.relationships) == 1

    def test_candidate_key_unknown_column(self):
        t = _table("t1", "s", 100, 1, [_col("col_0", "a", 0)])
        t["candidate_keys"] = [{"column_ids": ["nonexistent"]}]
        with pytest.raises(ValidationError): TableProfile(**t)

    def test_candidate_key_valid(self):
        t = _table("t1", "s", 100, 1, [_col("col_0", "a", 0)])
        t["candidate_keys"] = [{"column_ids": ["col_0"], "confidence": 0.99}]
        tp = TableProfile(**t)
        assert tp.candidate_keys[0].confidence == 0.99

    def test_column_finding_ref_dangling_empty_table_findings(self):
        """Column references f1, but table has NO findings at all."""
        col = _col("col_0", "amount", 0)
        col["quality_findings"] = ["f1"]
        t = _table("t1", "orders", 100, 1, [col])
        # No quality_findings at table level → column ref is dangling
        with pytest.raises(ValidationError): TableProfile(**t)

    def test_column_finding_ref_dangling_wrong_id(self):
        """Column references f99, but table only has f1."""
        col = _col("col_0", "amount", 0)
        col["quality_findings"] = ["f99"]
        t = _table("t1", "orders", 100, 1, [col])
        t["quality_findings"] = [_finding("f1", "warning", "t1")]
        with pytest.raises(ValidationError): TableProfile(**t)

    def test_column_finding_ref_valid(self):
        col = _col("col_0", "amount", 0)
        col["quality_findings"] = ["f1"]
        t = _table("t1", "orders", 100, 1, [col])
        t["quality_findings"] = [_finding("f1", "warning", "t1")]
        tp = TableProfile(**t)
        assert tp.columns[0].quality_findings == ["f1"]

    def test_table_finding_wrong_table_id(self):
        """Table-level finding must reference the owning table or be null."""
        t = _table("t1", "orders", 100, 1, [_col("col_0", "amount", 0)])
        t["quality_findings"] = [_finding("f1", "warning", "wrong_table")]
        with pytest.raises(ValidationError): TableProfile(**t)

    def test_table_finding_null_table_id_allowed(self):
        t = _table("t1", "orders", 100, 1, [_col("col_0", "amount", 0)])
        t["quality_findings"] = [_finding("f1", "warning", None)]
        tp = TableProfile(**t)
        assert tp.quality_findings[0].table_id is None

    def test_unique_finding_ids_across_report(self):
        """Finding IDs must be globally unique across table and cross-table findings."""
        d = _full_report()
        d["tables"][0]["quality_findings"] = [_finding("dup_id", "info", "t1")]
        d["cross_table_findings"] = [_finding("dup_id", "warning", "t2")]
        with pytest.raises(ValidationError, match="unique"):
            ProfilingReport(**d)

# ── I2. LLM and preprocessing reference integrity (§3) ──────────────────

class TestExtendedReferenceIntegrity:
    def test_llm_priority_finding_valid(self):
        d = _full_report()
        d["tables"][0]["quality_findings"] = [_finding("f1", "info", "t1")]
        d["llm_interpretation"] = {"priority_findings": ["f1"]}
        r = ProfilingReport(**d)
        assert r.llm_interpretation.priority_findings == ["f1"]

    def test_llm_priority_finding_dangling(self):
        d = _full_report()
        d["llm_interpretation"] = {"priority_findings": ["nonexistent"]}
        with pytest.raises(ValidationError, match="finding_id"):
            ProfilingReport(**d)

    def test_llm_empty_priority_findings_valid(self):
        d = _full_report()
        d["llm_interpretation"] = {"priority_findings": []}
        r = ProfilingReport(**d)
        assert r.llm_interpretation.priority_findings == []

    def test_preprocessing_recommendation_valid(self):
        d = _full_report()
        d["preprocessing"] = {"recommendations": [
            {"recommendation_id": "r1", "table_id": "t1", "columns": ["col_0"],
             "operation": "drop", "rationale": "Constant.", "evidence": {}}
        ]}
        r = ProfilingReport(**d)
        assert len(r.preprocessing.recommendations) == 1

    def test_preprocessing_recommendation_bad_table(self):
        d = _full_report()
        d["preprocessing"] = {"recommendations": [
            {"recommendation_id": "r1", "table_id": "nonexistent", "columns": [],
             "operation": "drop", "rationale": "Constant.", "evidence": {}}
        ]}
        with pytest.raises(ValidationError, match="table_id"):
            ProfilingReport(**d)

    def test_preprocessing_recommendation_bad_column(self):
        d = _full_report()
        d["preprocessing"] = {"recommendations": [
            {"recommendation_id": "r1", "table_id": "t1", "columns": ["nonexistent"],
             "operation": "drop", "rationale": "Constant.", "evidence": {}}
        ]}
        with pytest.raises(ValidationError, match="column"):
            ProfilingReport(**d)

    def test_preprocessing_recommendation_no_table_id(self):
        """Recommendations without table_id are dataset-level and skip column checks."""
        d = _full_report()
        d["preprocessing"] = {"recommendations": [
            {"recommendation_id": "r1", "columns": ["anything"],
             "operation": "drop", "rationale": "Dataset-level.", "evidence": {}}
        ]}
        r = ProfilingReport(**d)
        assert r.preprocessing.recommendations[0].table_id is None

# ── J. Optional-field and empty-dataset tests ────────────────────────────

class TestOptionalAndEmpty:
    def test_no_relationships(self):
        d = _full_report(); d["relationships"] = []
        d["dataset"]["relationship_count"] = 0
        r = ProfilingReport(**d)
        assert r.relationships == []

    def test_no_cross_table_findings(self):
        r = ProfilingReport(**_full_report())
        assert r.cross_table_findings == []

    def test_no_llm_interpretation(self):
        r = ProfilingReport(**_full_report())
        assert r.llm_interpretation is None

    def test_no_preprocessing(self):
        r = ProfilingReport(**_full_report())
        assert r.preprocessing is None

    def test_no_candidate_keys(self):
        t = TableProfile(**_table())
        assert t.candidate_keys is None

    def test_optional_numeric_stats(self):
        c = ColumnProfile(**_col("c1", "name", 0, "object", num=False))
        assert c.numeric is None

    def test_empty_recommendations(self):
        p = PreprocessingSummary(recommendations=[])
        assert p.recommendations == []

    def test_empty_table(self):
        t = TableProfile(table_id="t", source_name="empty",
                          row_count=0, column_count=0, columns=[])
        assert t.row_count == 0

    def test_zero_column_table_no_profiles(self):
        t = TableProfile(table_id="t", source_name="schema",
                          row_count=10, column_count=0, columns=[])
        assert t.column_count == 0

    def test_report_with_empty_table(self):
        d = _full_report()
        d["tables"] = [TableProfile(table_id="t", source_name="e",
                                     row_count=0, column_count=0, columns=[]).model_dump()]
        d["dataset"] = {"table_count": 1, "total_rows": 0, "total_columns": 0, "relationship_count": 0}
        d["relationships"] = []
        r = ProfilingReport(**d)
        assert r.tables[0].row_count == 0

# ── K. Provenance timestamp validation (§4) ──────────────────────────────

class TestProvenanceTimestamp:
    @pytest.mark.parametrize("ts", [
        "2026-10-17T00:00:00Z",
        "2026-10-17T12:30:45Z",
        "2026-10-17T12:30:45+05:30",
        "2026-10-17T12:30:45-08:00",
        "2026-10-17T12:30:45.123Z",
        "2026-10-17T12:30:45.123456+00:00",
    ])
    def test_valid_timestamps(self, ts):
        p = Provenance(created_at=ts)
        assert p.created_at == ts

    def test_rejects_no_timezone(self):
        with pytest.raises(ValidationError):
            Provenance(created_at="2026-10-17T00:00:00")

    def test_rejects_date_only(self):
        with pytest.raises(ValidationError):
            Provenance(created_at="2026-10-17")

    def test_rejects_garbage(self):
        with pytest.raises(ValidationError):
            Provenance(created_at="not-a-date")

    def test_rejects_empty(self):
        with pytest.raises(ValidationError):
            Provenance(created_at="")

    def test_rejects_impossible_date(self):
        with pytest.raises(ValidationError):
            Provenance(created_at="2026-02-30T00:00:00Z")

    def test_rejects_impossible_month(self):
        with pytest.raises(ValidationError):
            Provenance(created_at="2026-13-01T00:00:00Z")

# ── L. JSON round-trip tests ─────────────────────────────────────────────

class TestJSONRoundTrip:
    def test_full_report_round_trip(self):
        original = ProfilingReport(**_full_report())
        json_str = original.model_dump_json()
        recovered = ProfilingReport.model_validate_json(json_str)
        assert original.schema_version == recovered.schema_version
        assert original.run_id == recovered.run_id
        assert len(original.tables) == len(recovered.tables)
        assert len(original.relationships) == len(recovered.relationships)

    def test_preserved_nesting(self):
        original = ProfilingReport(**_full_report())
        d = json.loads(original.model_dump_json())
        assert d["tables"][0]["columns"][0]["nulls"]["missing_count"] == 5

    def test_preserved_schema_version(self):
        original = ProfilingReport(**_full_report())
        d = json.loads(original.model_dump_json())
        assert d["schema_version"] == SCHEMA_VERSION

    def test_preserved_relationship_evidence(self):
        data = _full_report()
        data["relationships"][0]["evidence"] = {"name_similarity": 0.95}
        original = ProfilingReport(**data)
        d = json.loads(original.model_dump_json())
        assert d["relationships"][0]["evidence"]["name_similarity"] == 0.95

    def test_preserved_cross_table_findings(self):
        data = _full_report()
        data["cross_table_findings"] = [_finding("f1", "info", "t1")]
        original = ProfilingReport(**data)
        d = json.loads(original.model_dump_json())
        assert d["cross_table_findings"][0]["finding_id"] == "f1"

    def test_preserved_table_level_findings(self):
        """Table-level QualityFinding objects survive round-trip."""
        data = _full_report()
        data["tables"][0]["quality_findings"] = [_finding("tf1", "warning", "t1")]
        original = ProfilingReport(**data)
        d = json.loads(original.model_dump_json())
        tf = d["tables"][0]["quality_findings"][0]
        assert tf["finding_id"] == "tf1"
        assert tf["severity"] == "warning"
        assert tf["message"] == "High missing rate."
        # Verify round-trip back to model
        recovered = ProfilingReport.model_validate_json(original.model_dump_json())
        assert recovered.tables[0].quality_findings[0].finding_id == "tf1"

    def test_preserved_cleaning_metadata(self):
        data = _full_report()
        cr = CleaningResult(
            transformation_log=[CleaningTransformationEvent(**_cleaning_event())],
            summary=CleaningSummary(**_cleaning_summary()),
            cleaning_rule_version="cleaning_rules_1.0"
        )
        data["preprocessing"] = {"recommendations": [], "applied_cleaning": cr.model_dump()}
        original = ProfilingReport(**data)
        d = json.loads(original.model_dump_json())
        assert d["preprocessing"]["applied_cleaning"]["cleaning_rule_version"] == "cleaning_rules_1.0"

    def test_serialization_rejects_nan(self):
        d = _numeric(); d["mean"] = float("nan")
        with pytest.raises(ValidationError): NumericStatistics(**d)

# ── M. Immutability and purity tests ─────────────────────────────────────

class TestImmutabilityAndPurity:
    def test_validation_does_not_mutate_payload(self):
        data = _full_report()
        original = copy.deepcopy(data)
        ProfilingReport(**data)
        assert data == original

    def test_failed_validation_does_not_mutate(self):
        data = _full_report()
        data["dataset"]["total_rows"] = 999
        original = copy.deepcopy(data)
        with pytest.raises(ValidationError): ProfilingReport(**data)
        assert data == original

    def test_nested_dict_not_mutated(self):
        finding_data = _finding()
        original = copy.deepcopy(finding_data)
        QualityFinding(**finding_data)
        assert finding_data == original

    def test_nested_list_not_mutated(self):
        data = _full_report()
        tables_before = copy.deepcopy(data["tables"])
        ProfilingReport(**data)
        assert data["tables"] == tables_before

    def test_no_file_created(self):
        """Validation must not create any file."""
        import os, tempfile
        before = set(os.listdir(tempfile.gettempdir()))
        ProfilingReport(**_full_report())
        after = set(os.listdir(tempfile.gettempdir()))
        new_files = after - before
        assert not any("profiling" in f.lower() for f in new_files)

# ── N. Column position validation (§6) ───────────────────────────────────

class TestColumnPositionValidation:
    def test_positions_must_be_unique(self):
        cols = [_col("c0", "a", 0), _col("c1", "b", 0)]
        with pytest.raises(ValidationError, match="unique"):
            TableProfile(table_id="t", source_name="s", row_count=10,
                          column_count=2, columns=cols)

    def test_positions_must_cover_range(self):
        cols = [_col("c0", "a", 0), _col("c1", "b", 2)]
        with pytest.raises(ValidationError, match="range"):
            TableProfile(table_id="t", source_name="s", row_count=10,
                          column_count=2, columns=cols)

    def test_valid_positions(self):
        cols = [_col("c0", "a", 0), _col("c1", "b", 1)]
        t = TableProfile(table_id="t", source_name="s", row_count=10,
                          column_count=2, columns=cols)
        assert t.columns[0].position == 0
        assert t.columns[1].position == 1

    def test_position_exceeding_column_count(self):
        col = _col("c0", "x", 5)
        with pytest.raises(ValidationError):
            TableProfile(table_id="t", source_name="s", row_count=10,
                          column_count=1, columns=[col])

    def test_empty_table_no_position_error(self):
        t = TableProfile(table_id="t", source_name="s", row_count=0,
                          column_count=0, columns=[])
        assert t.column_count == 0

# ── O. Extra edge cases ─────────────────────────────────────────────────

class TestEdgeCases:
    def test_duplicate_source_names_allowed(self):
        """Original source column names may repeat with distinct IDs and positions."""
        cols = [_col("c0", "value", 0), _col("c1", "value", 1, num=False)]
        cols[1]["categorical"] = _categorical()
        t = TableProfile(table_id="t", source_name="data", row_count=100,
                          column_count=2, columns=cols)
        assert t.columns[0].source_name == t.columns[1].source_name

    def test_multiple_tables_from_one_source(self):
        m = InputManifest(source_count=1, sources=[
            InputSourceMetadata(filename="book.xlsx", extension=".xlsx",
                                source_format="excel", sheet_name="Sheet1")])
        assert m.source_count == 1

    def test_categorical_column_no_numeric(self):
        c = ColumnProfile(**_col("c0", "status", 0, "object", num=False))
        assert c.numeric is None
        assert c.categorical is None

    def test_extra_fields_rejected(self):
        d = _finding(); d["extra_field"] = "not allowed"
        with pytest.raises(ValidationError): QualityFinding(**d)

    def test_llm_interpretation_with_data(self):
        i = LLMInterpretation(summary="Good data.", priority_findings=["f1"],
                               analytical_guidance="Focus on missing values.",
                               additional_notes={"key": "val"})
        assert i.priority_findings == ["f1"]

    def test_provenance_tool_versions(self):
        p = Provenance(created_at="2026-01-01T00:00:00Z",
                       tool_versions={"pandas": "3.0.0", "numpy": "2.0.0"})
        assert "pandas" in p.tool_versions

    def test_candidate_key_empty_id(self):
        with pytest.raises(ValidationError):
            CandidateKey(column_ids=[""])

    def test_preprocessing_with_recommendation(self):
        rec = PreprocessingRecommendation(
            recommendation_id="r1", table_id="t1", columns=["col_0"],
            operation="drop_column", rationale="Constant column.",
            evidence={"unique_count": 1})
        ps = PreprocessingSummary(recommendations=[rec])
        assert len(ps.recommendations) == 1
