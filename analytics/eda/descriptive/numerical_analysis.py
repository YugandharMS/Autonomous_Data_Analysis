"""Exact numerical descriptive statistics over finite numeric observations."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


_QUANTILES = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)


def _finite_numeric_values(series: pd.Series) -> tuple[pd.Series, int, int]:
    if (
        not pd.api.types.is_numeric_dtype(series.dtype)
        or pd.api.types.is_bool_dtype(series.dtype)
        or pd.api.types.is_complex_dtype(series.dtype)
    ):
        raise TypeError("column dtype is not numeric")
    values = series.dropna()
    numeric = values.to_numpy(dtype=np.float64, na_value=np.nan)
    finite_mask = np.isfinite(numeric)
    finite = values.iloc[np.flatnonzero(finite_mask)]
    positive_infinity = int(np.isposinf(numeric).sum())
    negative_infinity = int(np.isneginf(numeric).sum())
    return finite, positive_infinity, negative_infinity


def _finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def calculate_numeric_summary(
    series: pd.Series,
    *,
    quantile_interpolation: str = "linear",
    variance_ddof: int = 1,
    minimum_rows_for_skewness: int = 3,
    minimum_rows_for_kurtosis: int = 4,
    maximum_tied_modes: int = 5,
) -> dict[str, Any]:
    """Return bounded statistics and explicit limitations for one numeric column."""
    if quantile_interpolation not in {"linear", "lower", "higher", "midpoint", "nearest"}:
        raise ValueError("unsupported quantile interpolation method")
    if variance_ddof < 0:
        raise ValueError("variance_ddof must be non-negative")
    if min(minimum_rows_for_skewness, minimum_rows_for_kurtosis, maximum_tied_modes) < 1:
        raise ValueError("sample and mode limits must be positive")

    finite, positive_infinity, negative_infinity = _finite_numeric_values(series)
    count = len(finite)
    finite_values = finite.to_numpy(dtype=np.float64, na_value=np.nan)
    unique_count = int(finite.nunique(dropna=True))
    null_count = int(series.isna().sum())
    non_null_count = len(series) - null_count
    valid_count = count
    non_finite_count = positive_infinity + negative_infinity
    if null_count + non_finite_count + valid_count != len(series):
        raise ValueError("numeric observation counts do not reconcile with total rows")
    limitations: list[str] = []

    central: dict[str, Any] = {
        "mean": None,
        "mean_reason": None,
        "median": None,
        "median_reason": None,
        "modes": [],
        "mode_reason": None,
    }
    dispersion: dict[str, Any] = {
        "variance": None,
        "standard_deviation": None,
        "variance_ddof": variance_ddof,
        "minimum": None,
        "maximum": None,
        "range": None,
        "q1": None,
        "q3": None,
        "interquartile_range": None,
        "coefficient_of_variation": None,
        "coefficient_of_variation_reason": None,
    }
    quantiles: dict[str, Any] = {
        f"p{int(q * 100):02d}": None for q in _QUANTILES
    }
    shape: dict[str, Any] = {
        "skewness": None,
        "skewness_reason": None,
        "excess_kurtosis_fisher": None,
        "kurtosis_reason": None,
    }
    zeros = int(np.count_nonzero(finite_values == 0))
    negatives = int(np.count_nonzero(finite_values < 0))

    if count == 0:
        limitations.append("No finite, non-null numeric observations are available.")
    else:
        minimum_scalar = finite.min()
        maximum_scalar = finite.max()
        minimum = minimum_scalar.item() if isinstance(minimum_scalar, np.generic) else minimum_scalar
        maximum = maximum_scalar.item() if isinstance(maximum_scalar, np.generic) else maximum_scalar
        mean = float(np.mean(finite_values))
        median = float(np.median(finite_values))
        central.update(
            mean=_finite_or_none(mean),
            mean_reason=None if math.isfinite(mean) else "Mean is unavailable because its floating-point result overflowed.",
            median=_finite_or_none(median),
            median_reason=(
                None
                if math.isfinite(median)
                else "Median is unavailable because its floating-point result overflowed."
            ),
        )
        if pd.api.types.is_integer_dtype(finite.dtype):
            range_value = int(maximum) - int(minimum)
        else:
            range_value = float(maximum) - float(minimum)
        dispersion.update(
            minimum=minimum,
            maximum=maximum,
            range=range_value if isinstance(range_value, int) else _finite_or_none(range_value),
        )
        if isinstance(range_value, float) and not math.isfinite(range_value):
            limitations.append("Range is unavailable because its floating-point result overflowed.")
        raw_quantiles = finite.quantile(list(_QUANTILES), interpolation=quantile_interpolation)
        for q, value in zip(_QUANTILES, raw_quantiles.tolist()):
            quantiles[f"p{int(q * 100):02d}"] = _finite_or_none(float(value))
        if any(value is None for value in quantiles.values()):
            limitations.append("One or more quantiles are unavailable because their floating-point result overflowed.")
        dispersion.update(
            q1=quantiles["p25"],
            q3=quantiles["p75"],
            interquartile_range=(
                _finite_or_none(quantiles["p75"] - quantiles["p25"])
                if quantiles["p75"] is not None and quantiles["p25"] is not None
                else None
            ),
        )

        if count > variance_ddof:
            variance = float(np.var(finite_values, ddof=variance_ddof))
            dispersion["variance"] = _finite_or_none(variance)
            dispersion["standard_deviation"] = (
                _finite_or_none(math.sqrt(variance)) if math.isfinite(variance) and variance >= 0 else None
            )
            if not math.isfinite(variance):
                limitations.append("Variance is unavailable because its floating-point result overflowed.")
        else:
            limitations.append(
                f"Variance and standard deviation require more than {variance_ddof} finite observation(s)."
            )

        if minimum < 0:
            dispersion["coefficient_of_variation_reason"] = (
                "Coefficient of variation is not reported for negative measurements."
            )
        else:
            dispersion["coefficient_of_variation_reason"] = (
                "Measurement scale is not established as ratio-scale; coefficient of variation is omitted."
            )

        frequencies = finite.value_counts(dropna=True, sort=False)
        highest_frequency = int(frequencies.max())
        if unique_count == count:
            central["mode_reason"] = "All finite observations are unique; no meaningful mode is reported."
        else:
            tied = frequencies[frequencies == highest_frequency].index.tolist()
            tied.sort(key=lambda value: (type(value).__name__, repr(value)))
            central["modes"] = [
                {"value": value.item() if isinstance(value, np.generic) else value, "frequency": highest_frequency}
                for value in tied[:maximum_tied_modes]
            ]
            if len(tied) > maximum_tied_modes:
                limitations.append(
                    f"Mode ties were limited to {maximum_tied_modes} of {len(tied)} values."
                )

        if count >= minimum_rows_for_skewness and unique_count > 1:
            skewness = float(finite.skew())
            shape["skewness"] = skewness if math.isfinite(skewness) else None
        else:
            shape["skewness_reason"] = (
                "Skewness requires the configured minimum sample size and a non-constant column."
            )
        if count >= minimum_rows_for_kurtosis and unique_count > 1:
            kurtosis = float(finite.kurt())
            shape["excess_kurtosis_fisher"] = kurtosis if math.isfinite(kurtosis) else None
        else:
            shape["kurtosis_reason"] = (
                "Fisher excess kurtosis requires the configured minimum sample size and a non-constant column."
            )

    return {
        "counts": {
            "total_rows": int(len(series)),
            "non_null_count": int(non_null_count),
            "null_count": int(null_count),
            "positive_infinity_count": positive_infinity,
            "negative_infinity_count": negative_infinity,
            "non_finite_count": non_finite_count,
            "valid_finite_count": valid_count,
            "unique_finite_count": unique_count,
        },
        "central_tendency": central,
        "dispersion": dispersion,
        "quantiles": quantiles,
        "zero_negative": {
            "zero_count": zeros,
            "zero_percentage": (zeros / count * 100.0) if count else None,
            "negative_count": negatives,
            "negative_percentage": (negatives / count * 100.0) if count else None,
            "denominator": "valid_finite_count",
        },
        "distribution_shape": shape,
        "provenance": {
            "quantile_interpolation": quantile_interpolation,
            "variance_ddof": variance_ddof,
            "skewness_minimum_rows": minimum_rows_for_skewness,
            "kurtosis_minimum_rows": minimum_rows_for_kurtosis,
            "maximum_tied_modes": maximum_tied_modes,
            "skewness_method": "pandas adjusted Fisher-Pearson sample skewness",
            "kurtosis_method": "pandas unbiased Fisher excess kurtosis",
            "numeric_calculation_population": "finite_non_null_values",
        },
        "limitations": limitations,
    }


def analyze_numeric_column(series: pd.Series, **config: Any) -> dict[str, Any]:
    """Public convenience entry point for one numerical summary."""
    return calculate_numeric_summary(series, **config)
