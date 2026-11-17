import copy
import json

import pandas as pd
import pytest

from tools.profiler import profile_tables
from tools.quality_engine import QualityConfig, evaluate
from tools.relationship_engine import infer_relationships


def profile(table_name="orders", **overrides):
    table = {
        "table_name": table_name,
        "row_count": 100,
        "column_count": 1,
        "columns": [{
            "name": "value",
            "position": 0,
            "missing_count": 0,
            "logical_type": "categorical",
            "constant": False,
            "unique_count": 10,
            "statistics": {},
        }],
    }
    table.update(overrides)
    return {"table_count": 1, "tables": [table]}


def findings(result, finding_id):
    return [item for item in result["findings"] if item["finding_id"] == finding_id]


@pytest.mark.parametrize(("rate", "expected"), [
    (0.01, "info"), (0.05, "warning"), (0.20, "error"),
])
def test_missingness_threshold_boundaries(rate, expected):
    result = evaluate(profile(columns=[{
        "name": "value", "position": 0, "missing_count": int(rate * 100),
        "logical_type": "categorical", "constant": False, "unique_count": 10,
        "statistics": {},
    }]), [])
    assert findings(result, "missing_rate_high")[0]["severity"] == expected


def test_empty_and_zero_column_tables():
    result = evaluate({"tables": [
        {"table_name": "empty", "row_count": 0, "column_count": 2, "columns": []},
        {"table_name": "schema", "row_count": 4, "column_count": 0, "columns": []},
    ]}, [])
    assert {item["finding_id"] for item in result["findings"]} == {
        "table_zero_rows", "table_zero_columns",
    }


def test_column_rules_and_duplicate_names():
    result = evaluate(profile(
        has_duplicate_column_names=True,
        duplicate_column_names=["value"],
        duplicate_column_label_count=1,
        columns=[{
            "name": "customer_id", "position": 0, "missing_count": 60,
            "logical_type": "categorical", "constant": True, "unique_count": 1,
            "statistics": {},
        }],
    ), [])
    ids = [item["finding_id"] for item in result["findings"]]
    assert "duplicate_column_names" in ids
    assert "column_all_null" not in ids
    assert "identifier_missing_values" in ids
    assert "constant_column" in ids


def test_datetime_infinite_and_duplicate_rows():
    result = evaluate(profile(
        duplicate_row_count=4, extra_duplicate_row_count=2,
        duplicate_row_percentage=4.0,
        columns=[
            {"name": "date", "position": 0, "missing_count": 1,
             "logical_type": "datetime", "constant": False, "unique_count": 90,
             "invalid_datetime_count": 2, "statistics": {}},
            {"name": "amount", "position": 1, "missing_count": 0,
             "logical_type": "numeric", "constant": False, "unique_count": 90,
             "statistics": {"count": 100, "infinite_count": 1}},
        ],
    ), [])
    assert {"invalid_datetime_values", "infinite_numeric_values", "duplicate_rows"} <= {
        item["finding_id"] for item in result["findings"]
    }


def test_relationship_rules_and_sentinels():
    relationship = {
        "parent_table": "customers", "parent_columns": ["id"],
        "child_table": "orders", "child_columns": ["customer_id"],
        "evidence": {"parent_uniqueness": 0.4},
        "measurement": {
            "child_coverage": 0.7,
            "parent_soft_nulls": {"detected": True, "values": [0], "count": 2, "share": 0.1},
        },
    }
    result = evaluate({"tables": []}, [relationship])
    assert {item["finding_id"] for item in result["findings"]} == {
        "relationship_partial_child_coverage",
        "relationship_parent_key_not_unique",
        "relationship_sentinel_values",
    }


def test_determinism_json_and_immutability():
    profiles = profile(duplicate_row_percentage=25.0)
    relationships = []
    before = copy.deepcopy(profiles)
    first = evaluate(profiles, relationships)
    second = evaluate(profiles, relationships)
    assert first == second
    json.dumps(first)
    assert profiles == before


def test_optional_fields_and_empty_inputs():
    assert evaluate({"tables": []}, []) == {
        "finding_count": 0, "severity_counts": {"error": 0, "warning": 0, "info": 0},
        "findings": [],
    }
    assert evaluate(profile(columns=[{"name": "value"}]), [])["finding_count"] == 0


def test_configuration_validation():
    with pytest.raises(ValueError, match="between 0 and 1"):
        QualityConfig(missing_info_threshold=2)
    with pytest.raises(ValueError, match="non-decreasing"):
        QualityConfig(missing_info_threshold=0.8, missing_warning_threshold=0.2)


@pytest.mark.parametrize(("rate", "expected"), [
    (0.0, None), (0.01, "info"), (0.04, "info"),
    (0.05, "warning"), (0.19, "warning"), (0.20, "error"), (0.25, "error"),
])
def test_explicit_missingness_policy_boundaries(rate, expected):
    result = evaluate(profile(columns=[{
        "name": "value", "position": 0, "missing_count": int(rate * 100),
        "logical_type": "categorical", "constant": False, "unique_count": 10,
        "statistics": {},
    }]), [])
    missing_findings = findings(result, "missing_rate_high")
    assert (missing_findings[0]["severity"] if missing_findings else None) == expected


def test_missingness_can_be_disabled_without_removing_profiled_statistics():
    profiles = profile(columns=[{
        "name": "value", "position": 0, "missing_count": 20,
        "logical_type": "categorical", "constant": False, "unique_count": 10,
        "statistics": {},
    }])
    result = evaluate(profiles, [], QualityConfig(missingness_enabled=False))

    assert not findings(result, "missing_rate_high")
    assert profiles["tables"][0]["columns"][0]["missing_count"] == 20


def test_custom_missingness_thresholds_override_defaults():
    config = QualityConfig(
        missing_info_threshold=0.10,
        missing_warning_threshold=0.20,
        missing_error_threshold=0.30,
    )
    result = evaluate(profile(columns=[{
        "name": "value", "position": 0, "missing_count": 15,
        "logical_type": "categorical", "constant": False, "unique_count": 10,
        "statistics": {},
    }]), [], config)

    assert findings(result, "missing_rate_high")[0]["severity"] == "info"


def test_actual_profiler_output():
    profiles = profile_tables({"orders": pd.DataFrame({
        "customer_id": [1, None, 1], "amount": [1.0, 2.0, 2.0],
    })})
    result = evaluate(profiles, [])
    assert result["finding_count"] >= 1
    assert all(set(item) == {
        "finding_id", "severity", "table_id", "columns", "message",
        "evidence", "recommended_action", "rule_version",
    } for item in result["findings"])


@pytest.mark.parametrize(("rate", "expected"), [
    (0.05, None),
    (0.10, "warning"),
    (0.15, "warning"),
    (0.20, "error"),
])
def test_infinite_value_threshold_boundaries(rate, expected):
    result = evaluate(profile(columns=[{
        "name": "amount", "position": 0, "missing_count": 0,
        "logical_type": "numeric", "constant": False, "unique_count": 90,
        "statistics": {"count": 100, "infinite_count": int(rate * 100)},
    }]), [], QualityConfig(
        infinite_value_warning_threshold=0.10,
        infinite_value_error_threshold=0.20,
    ))
    infinite_findings = findings(result, "infinite_numeric_values")
    assert (infinite_findings[0]["severity"] if infinite_findings else None) == expected


@pytest.mark.parametrize(("rate", "expected"), [
    (0.10, "info"), (0.20, "warning"), (0.30, "error"),
])
def test_invalid_datetime_threshold_boundaries(rate, expected):
    result = evaluate(profile(columns=[{
        "name": "created_at", "position": 0, "missing_count": 0,
        "logical_type": "datetime", "constant": False, "unique_count": 90,
        "invalid_datetime_count": int(rate * 100), "statistics": {},
    }]), [], QualityConfig(
        invalid_datetime_info_threshold=0.10,
        invalid_datetime_warning_threshold=0.20,
        invalid_datetime_error_threshold=0.30,
    ))
    assert findings(result, "invalid_datetime_values")[0]["severity"] == expected


def test_threshold_ordering_validation():
    with pytest.raises(ValueError, match="invalid_datetime_info_threshold"):
        QualityConfig(invalid_datetime_info_threshold=0.3, invalid_datetime_warning_threshold=0.2)
    with pytest.raises(ValueError, match="infinite_value_warning_threshold"):
        QualityConfig(infinite_value_warning_threshold=0.3, infinite_value_error_threshold=0.2)


@pytest.mark.parametrize(("rate", "expected"), [
    (0.01, "info"), (0.05, "warning"), (0.20, "error"),
])
def test_duplicate_row_threshold_boundaries(rate, expected):
    result = evaluate(profile(duplicate_row_percentage=rate * 100), [])
    assert findings(result, "duplicate_rows")[0]["severity"] == expected


@pytest.mark.parametrize(("coverage", "expected"), [
    (0.95, None), (0.80, "warning"), (0.79, "error"),
])
def test_relationship_child_coverage_boundaries(coverage, expected):
    result = evaluate({"tables": []}, [{
        "parent_table": "customers", "parent_columns": ["id"],
        "child_table": "orders", "child_columns": ["customer_id"],
        "measurement": {"child_coverage": coverage},
    }])
    coverage_findings = findings(result, "relationship_partial_child_coverage")
    assert (coverage_findings[0]["severity"] if coverage_findings else None) == expected


@pytest.mark.parametrize(("uniqueness", "expected"), [
    (0.80, None), (0.50, "warning"), (0.49, "error"),
])
def test_parent_uniqueness_boundaries(uniqueness, expected):
    result = evaluate({"tables": []}, [{
        "parent_table": "customers", "parent_columns": ["id"],
        "child_table": "orders", "child_columns": ["customer_id"],
        "evidence": {"parent_uniqueness": uniqueness},
    }])
    uniqueness_findings = findings(result, "relationship_parent_key_not_unique")
    assert (uniqueness_findings[0]["severity"] if uniqueness_findings else None) == expected


def test_all_null_column_has_only_specific_missingness_finding():
    result = evaluate(profile(columns=[{
        "name": "unused", "position": 0, "missing_count": 100,
        "logical_type": "categorical", "constant": False, "unique_count": 0,
        "statistics": {},
    }]), [])
    assert len(findings(result, "column_all_null")) == 1
    assert not findings(result, "missing_rate_high")


def test_integrated_parent_child_quality_evaluation():
    tables = {
        "customers": pd.DataFrame({"customer_id": list(range(1, 11))}),
        "orders": pd.DataFrame({"customer_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 99]}),
    }
    profiles = profile_tables(tables)
    relationships = infer_relationships(tables, profiles)
    result = evaluate(profiles, relationships)
    assert relationships["relationship_count"] >= 1
    assert result["finding_count"] >= 1
    assert any(item["finding_id"] == "relationship_partial_child_coverage"
               for item in result["findings"])