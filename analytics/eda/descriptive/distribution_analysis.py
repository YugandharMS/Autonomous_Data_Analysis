"""Deterministic equal-width histograms and descriptive shape classification."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .numerical_analysis import calculate_numeric_summary


def analyze_distribution(
    series: pd.Series,
    *,
    histogram_bins: int = 20,
    maximum_histogram_bins: int = 100,
    skewness_threshold: float = 0.5,
    numeric_summary: dict[str, Any] | None = None,
    quantile_interpolation: str = "linear",
    variance_ddof: int = 1,
    minimum_rows_for_skewness: int = 3,
    minimum_rows_for_kurtosis: int = 4,
    maximum_tied_modes: int = 5,
) -> dict[str, Any]:
    """Produce a finite-value histogram and non-inferential shape description."""
    if not 1 <= histogram_bins <= maximum_histogram_bins:
        raise ValueError("histogram_bins must be positive and no greater than maximum_histogram_bins")
    if maximum_histogram_bins > 1000:
        raise ValueError("maximum_histogram_bins must not exceed 1000")
    if not math.isfinite(skewness_threshold) or skewness_threshold < 0:
        raise ValueError("skewness_threshold must be finite and non-negative")
    if (
        not pd.api.types.is_numeric_dtype(series.dtype)
        or pd.api.types.is_bool_dtype(series.dtype)
        or pd.api.types.is_complex_dtype(series.dtype)
    ):
        raise TypeError("column dtype is not numeric")

    non_null = series.dropna()
    values = non_null.to_numpy(dtype=np.float64, na_value=np.nan)
    finite = values[np.isfinite(values)]
    summary = numeric_summary or calculate_numeric_summary(
        series,
        quantile_interpolation=quantile_interpolation,
        variance_ddof=variance_ddof,
        minimum_rows_for_skewness=minimum_rows_for_skewness,
        minimum_rows_for_kurtosis=minimum_rows_for_kurtosis,
        maximum_tied_modes=maximum_tied_modes,
    )
    if finite.size == 0:
        return {
            "status": "skipped",
            "reason": "No finite, non-null numeric observations are available for a histogram.",
            "valid_observation_count": 0,
            "histogram": [],
            "shape": {"classification": "not_assessed", "skewness": None},
            "tails": _tail_summary(summary),
            "configuration": {"histogram_bins": histogram_bins, "skewness_threshold": skewness_threshold},
        }

    lower = float(finite.min())
    upper = float(finite.max())
    if lower == upper:
        bins = [{"lower": lower, "upper": upper, "count": int(finite.size), "percentage": 100.0}]
        bin_count = 1
    else:
        scale = max(abs(lower), abs(upper))
        counts, scaled_edges = np.histogram(finite / scale, bins=histogram_bins)
        edges = scaled_edges * scale
        bins = [
            {
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "count": int(counts[index]),
                "percentage": float(counts[index] / finite.size * 100.0),
            }
            for index in range(len(counts))
        ]
        bin_count = len(counts)
    if sum(item["count"] for item in bins) != int(finite.size):
        raise ValueError("histogram counts do not reconcile with finite observations")

    skewness = summary["distribution_shape"]["skewness"]
    if lower == upper:
        classification = "constant_or_degenerate"
    elif skewness is None:
        classification = "insufficient_data"
    elif skewness < -skewness_threshold:
        classification = "left_skewed"
    elif skewness > skewness_threshold:
        classification = "right_skewed"
    else:
        classification = "approximately_symmetric"

    return {
        "status": "success",
        "valid_observation_count": int(finite.size),
        "histogram_method": "equal_width_fixed_count",
        "bin_count": bin_count,
        "histogram": bins,
        "shape": {
            "classification": classification,
            "skewness": skewness,
            "threshold": skewness_threshold,
            "heuristic": True,
            "limitations": ["Shape labels are descriptive heuristics, not statistical tests."],
        },
        "tails": _tail_summary(summary),
        "configuration": {
            "histogram_bins": histogram_bins,
            "maximum_histogram_bins": maximum_histogram_bins,
            "skewness_threshold": skewness_threshold,
            "included_observations": "finite_non_null_values",
            "quantile_interpolation": quantile_interpolation,
            "variance_ddof": variance_ddof,
            "minimum_rows_for_skewness": minimum_rows_for_skewness,
            "minimum_rows_for_kurtosis": minimum_rows_for_kurtosis,
        },
    }


def _tail_summary(summary: dict[str, Any]) -> dict[str, Any]:
    dispersion = summary["dispersion"]
    quantiles = summary["quantiles"]
    return {
        "minimum": dispersion["minimum"],
        "p01": quantiles["p01"],
        "p05": quantiles["p05"],
        "p95": quantiles["p95"],
        "p99": quantiles["p99"],
        "maximum": dispersion["maximum"],
    }
