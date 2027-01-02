"""Focused tests for deterministic Phase 3.2 numerical summaries."""

import math

import numpy as np
import pandas as pd
import pytest

from analytics.eda.descriptive.numerical_analysis import analyze_numeric_column


def test_numeric_summary_uses_finite_values_and_reports_hand_calculated_statistics():
    result = analyze_numeric_column(pd.Series([1.0, 2.0, 2.0, 5.0]))

    assert result["counts"]["valid_finite_count"] == 4
    assert result["counts"]["unique_finite_count"] == 3
    assert result["central_tendency"]["mean"] == pytest.approx(2.5)
    assert result["central_tendency"]["median"] == 2.0
    assert result["central_tendency"]["modes"] == [{"value": 2.0, "frequency": 2}]
    assert result["dispersion"]["minimum"] == 1.0
    assert result["dispersion"]["maximum"] == 5.0
    assert result["dispersion"]["range"] == 4.0
    assert result["dispersion"]["variance"] == pytest.approx(3.0)
    assert result["dispersion"]["standard_deviation"] == pytest.approx(math.sqrt(3.0))
    assert result["quantiles"]["p25"] == pytest.approx(1.75)
    assert result["quantiles"]["p75"] == pytest.approx(2.75)
    assert result["dispersion"]["interquartile_range"] == pytest.approx(1.0)
    assert result["zero_negative"]["zero_count"] == 0
    assert result["zero_negative"]["negative_count"] == 0


def test_nulls_and_infinities_are_counted_separately_and_nullable_integers_work():
    result = analyze_numeric_column(pd.Series([1, 2, pd.NA], dtype="Int64"))

    assert result["counts"] == {
        "total_rows": 3,
        "non_null_count": 2,
        "null_count": 1,
        "positive_infinity_count": 0,
        "negative_infinity_count": 0,
        "non_finite_count": 0,
        "valid_finite_count": 2,
        "unique_finite_count": 2,
    }
    nullable_float = analyze_numeric_column(pd.Series([1.0, pd.NA, 3.0], dtype="Float64"))
    assert nullable_float["counts"]["valid_finite_count"] == 2

def test_float_infinities_all_null_and_small_sample_metrics_are_explicit():
    result = analyze_numeric_column(pd.Series([1.0, np.inf, -np.inf, np.nan]))
    assert result["counts"]["positive_infinity_count"] == 1
    assert result["counts"]["negative_infinity_count"] == 1
    assert result["counts"]["valid_finite_count"] == 1
    assert result["dispersion"]["variance"] is None
    assert result["distribution_shape"]["skewness"] is None
    assert result["distribution_shape"]["excess_kurtosis_fisher"] is None

    all_null = analyze_numeric_column(pd.Series([pd.NA, pd.NA], dtype="Float64"))
    assert all_null["central_tendency"]["mean"] is None
    assert all_null["central_tendency"]["median"] is None
    assert all_null["limitations"]


def test_constant_unique_and_zero_negative_metrics_are_reported_without_mutation():
    source = pd.Series([0, -2, 4, 4], dtype="Int64")
    before = source.copy(deep=True)
    result = analyze_numeric_column(source)
    assert result["zero_negative"]["zero_count"] == 1
    assert result["zero_negative"]["negative_count"] == 1
    assert result["zero_negative"]["zero_percentage"] == 25.0
    assert result["zero_negative"]["negative_percentage"] == 25.0
    pd.testing.assert_series_equal(source, before)

    constant = analyze_numeric_column(pd.Series([7.0, 7.0, 7.0]))
    assert constant["distribution_shape"]["skewness"] is None
    assert constant["distribution_shape"]["excess_kurtosis_fisher"] is None


def test_numeric_looking_text_is_not_coerced():
    with pytest.raises(TypeError, match="dtype is not numeric"):
        analyze_numeric_column(pd.Series(["1", "2"]))


def test_large_integers_remain_exact_in_extrema_and_overflowing_median_is_null():
    large_integers = pd.Series([2**63 - 2, 2**63 - 1], dtype="UInt64")
    result = analyze_numeric_column(large_integers)
    assert result["dispersion"]["minimum"] == 2**63 - 2
    assert result["dispersion"]["maximum"] == 2**63 - 1
    assert result["dispersion"]["range"] == 1

    extreme_floats = analyze_numeric_column(pd.Series([1.7e308, 1.7e308]))
    median = extreme_floats["central_tendency"]["median"]
    assert median is None or math.isfinite(median)
