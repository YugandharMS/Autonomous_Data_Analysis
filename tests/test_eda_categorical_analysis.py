"""Focused tests for type-preserving categorical descriptive analysis."""

import math

import pandas as pd

from analytics.eda.descriptive.categorical_analysis import analyze_categorical_column


def test_frequencies_percentages_concentration_and_entropy_are_deterministic():
    result = analyze_categorical_column(pd.Series(["a", "a", "b", "b"]))

    assert result["counts"]["unique_category_count"] == 2
    assert result["frequencies"][0] == {
        "type": "str",
        "value": "a",
        "count": 2,
        "percentage": 50.0,
    }
    assert result["concentration"]["top_1_percentage"] == 50.0
    assert result["concentration"]["top_3_percentage"] == 100.0
    assert result["entropy"]["shannon_entropy_bits"] == 1.0
    assert result["entropy"]["normalized_entropy"] == 1.0


def test_integer_string_and_boolean_categories_remain_distinct_and_ties_are_stable():
    source = pd.Series([1, "1", True, 1, None, "a", "a"], dtype=object)
    result = analyze_categorical_column(source, top_n_categories=10)

    assert result["counts"]["unique_category_count"] == 4
    assert result["frequencies"][0]["type"] == "int"
    assert result["frequencies"][0]["value"] == 1
    assert result["frequencies"][1]["type"] == "str"
    assert result["frequencies"][1]["value"] == "a"
    assert result["frequencies"][2]["type"] == "bool"
    assert result["counts"]["missing_count"] == 1


def test_top_n_rare_thresholds_and_high_cardinality_entropy_limit():
    source = pd.Series(["common"] * 100 + ["rare"] * 5 + ["tiny"])
    result = analyze_categorical_column(
        source,
        top_n_categories=1,
        rare_category_max_count=5,
        rare_category_max_percentage=1.0,
    )
    assert len(result["frequencies"]) == 1
    assert result["frequencies"][0]["value"] == "common"
    assert [item["value"] for item in result["rare_categories"]] == ["tiny"]

    high_cardinality = analyze_categorical_column(
        pd.Series([f"category-{i}" for i in range(5)]),
        maximum_cardinality_for_entropy=2,
    )
    assert high_cardinality["entropy"]["shannon_entropy_bits"] is None
    assert "exceeds configured limit" in high_cardinality["entropy"]["reason_unavailable"]


def test_boolean_single_category_and_all_missing_columns():
    booleans = analyze_categorical_column(pd.Series([True, False, True]))
    assert booleans["counts"]["unique_category_count"] == 2
    assert booleans["frequencies"][0]["value"] is True

    single = analyze_categorical_column(pd.Series(["only", "only"]))
    assert single["entropy"]["shannon_entropy_bits"] == 0.0
    assert single["entropy"]["normalized_entropy"] is None

    empty = analyze_categorical_column(pd.Series([None, None], dtype=object))
    assert empty["counts"]["unique_category_count"] == 0
    assert empty["entropy"]["shannon_entropy_bits"] is None
