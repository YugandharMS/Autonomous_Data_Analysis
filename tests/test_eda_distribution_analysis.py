"""Focused tests for deterministic numeric histograms and shape heuristics."""

import pandas as pd

from analytics.eda.descriptive.distribution_analysis import analyze_distribution


def test_histogram_bins_reconcile_and_symmetric_shape_is_heuristic():
    result = analyze_distribution(pd.Series([0.0, 1.0, 2.0, 3.0]), histogram_bins=2)

    assert result["status"] == "success"
    assert result["bin_count"] == 2
    assert [item["count"] for item in result["histogram"]] == [2, 2]
    assert sum(item["count"] for item in result["histogram"]) == 4
    assert sum(item["percentage"] for item in result["histogram"]) == 100.0
    assert result["histogram"][0]["lower"] == 0.0
    assert result["histogram"][-1]["upper"] == 3.0
    assert result["shape"]["classification"] == "approximately_symmetric"
    assert result["shape"]["heuristic"] is True
    assert "normal" not in str(result["shape"]).lower()


def test_constant_empty_skewed_and_bin_limit_cases():
    constant = analyze_distribution(pd.Series([5.0, 5.0, 5.0]))
    assert constant["bin_count"] == 1
    assert constant["histogram"][0]["count"] == 3
    assert constant["histogram"][0]["lower"] == constant["histogram"][0]["upper"] == 5.0
    assert constant["shape"]["classification"] == "constant_or_degenerate"

    empty = analyze_distribution(pd.Series([None, None], dtype="Float64"))
    assert empty["status"] == "skipped"
    assert empty["histogram"] == []

    right_skewed = analyze_distribution(pd.Series([0.0, 0.0, 0.0, 1.0, 10.0]))
    assert right_skewed["shape"]["classification"] == "right_skewed"

    try:
        analyze_distribution(pd.Series([1.0]), histogram_bins=2, maximum_histogram_bins=1)
    except ValueError as exc:
        assert "maximum_histogram_bins" in str(exc)
    else:
        raise AssertionError("Invalid histogram limits must be rejected")


def test_histogram_handles_subnormal_finite_ranges():
    result = analyze_distribution(pd.Series([0.0, 1e-320, 2e-320]), histogram_bins=2)

    assert result["status"] == "success"
    assert sum(item["count"] for item in result["histogram"]) == 3
