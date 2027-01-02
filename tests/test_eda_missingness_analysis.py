"""Focused tests for missingness and row completeness analysis."""

import pandas as pd

from analytics.eda.descriptive.missingness_analysis import analyze_missingness


def test_column_row_pattern_and_pairwise_metrics_use_selected_scope():
    source = pd.DataFrame(
        {"a": [1, None, None, 4], "b": [None, None, 3, 4], "c": ["x", "y", "z", "w"]}
    )
    before = source.copy(deep=True)
    result = analyze_missingness(source, columns=["a", "b"], row_completeness_chunk_size=1)

    assert result["column_missingness"][0]["missing_count"] == 2
    assert result["column_missingness"][0]["missing_percentage"] == 50.0
    assert result["row_completeness"]["fully_complete_rows"] == 1
    assert result["row_completeness"]["rows_with_at_least_one_missing"] == 3
    assert result["row_completeness"]["average_row_completeness_percentage"] == 50.0
    assert result["row_completeness"]["rows_by_missing_column_count"] == [
        {"missing_column_count": 0, "row_count": 1},
        {"missing_column_count": 1, "row_count": 2},
        {"missing_column_count": 2, "row_count": 1},
    ]
    assert result["pairwise_missingness"][0]["both_missing_count"] == 1
    assert result["pairwise_missingness"][0]["both_missing_percentage"] == 25.0
    assert any(pattern["missing_columns"] == ["a", "b"] for pattern in result["patterns"])
    assert result["warnings"][0].startswith("Observed missingness")
    pd.testing.assert_frame_equal(source, before)


def test_pattern_and_pairwise_limits_skip_only_the_bounded_details():
    frame = pd.DataFrame({f"c{i}": [None, i] for i in range(3)})
    result = analyze_missingness(
        frame,
        maximum_missingness_pattern_columns=2,
        maximum_pairwise_missingness_columns=2,
    )

    assert result["column_missingness"]
    assert result["row_completeness"]["total_rows"] == 2
    assert result["patterns"] == []
    assert result["patterns_skipped_reason"]
    assert result["pairwise_missingness"] == []
    assert result["pairwise_skipped_reason"]


def test_zero_rows_all_null_and_empty_selected_scope():
    empty = analyze_missingness(pd.DataFrame({"a": pd.Series(dtype="float64")}))
    assert empty["counts"]["total_rows"] == 0
    assert empty["column_missingness"][0]["missing_percentage"] is None

    all_null = analyze_missingness(pd.DataFrame({"a": [None, None]}))
    assert all_null["column_missingness"][0]["missing_count"] == 2
    assert all_null["row_completeness"]["fully_complete_rows"] == 0

    no_columns = analyze_missingness(pd.DataFrame({"a": [1, 2]}), columns=[])
    assert no_columns["row_completeness"]["fully_complete_rows"] == 2
    assert no_columns["row_completeness"]["average_row_completeness_percentage"] == 100.0
