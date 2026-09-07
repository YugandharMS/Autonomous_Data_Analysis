"""Deterministic, JSON-ready statistics for Pandas Series objects."""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd


def _json_value(value: Any) -> Any:
	if value is None or value is pd.NA:
		return None
	if isinstance(value, (pd.Timestamp, pd.Timedelta)):
		return value.isoformat()
	if isinstance(value, np.generic):
		value = value.item()
	if isinstance(value, float) and not math.isfinite(value):
		return None
	if isinstance(value, (str, int, float, bool)):
		return value
	return str(value)


def _missing_count(series: pd.Series) -> int:
	return int(series.isna().sum())


def numeric_quantiles(series: pd.Series, quantiles: Iterable[float] = (0.25, 0.5, 0.75)) -> dict[str, float | None]:
	"""Return requested finite numeric quantiles, keyed by quantile level."""
	levels = [float(level) for level in quantiles]
	if any(not 0 <= level <= 1 for level in levels):
		raise ValueError("Quantile levels must be between 0 and 1")
	values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
	if values.empty:
		return {str(level): None for level in levels}
	result = values.quantile(levels)
	return {str(level): _json_value(result.loc[level]) for level in levels}


def numeric_statistics(series: pd.Series, *, quantiles: Iterable[float] = (0.25, 0.5, 0.75)) -> dict[str, Any]:
	"""Calculate statistics for a numeric Series without mutating it.

	The caller is responsible for establishing that the Series is numeric.
	``count`` includes non-null numeric values; infinite values are reported
	separately and excluded from finite descriptive statistics.
	"""
	if not pd.api.types.is_numeric_dtype(series):
		raise TypeError("numeric_statistics expects a numeric pandas Series")
	numeric = series.copy()
	non_null = numeric.notna()
	infinite = np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).sum()
	finite = numeric.replace([np.inf, -np.inf], np.nan).dropna()
	result: dict[str, Any] = {
		"count": int(non_null.sum()),
		"missing_count": _missing_count(series),
		"finite_count": int(finite.size),
		"infinite_count": int(infinite),
		"minimum": None,
		"maximum": None,
		"mean": None,
		"median": None,
		"standard_deviation": None,
		"variance": None,
		"quantiles": numeric_quantiles(numeric, quantiles),
	}
	if not finite.empty:
		result.update(
			minimum=_json_value(finite.min()),
			maximum=_json_value(finite.max()),
			mean=_json_value(finite.mean()),
			median=_json_value(finite.median()),
		)
		if len(finite) > 1:
			result["standard_deviation"] = _json_value(finite.std())
			result["variance"] = _json_value(finite.var())
	return result


def categorical_statistics(series: pd.Series, *, top_k: int = 10) -> dict[str, Any]:
	"""Calculate cardinality and deterministic frequency information."""
	if top_k < 0:
		raise ValueError("top_k must be non-negative")
	non_null = series.dropna()
	counts = non_null.value_counts(dropna=False)
	ordered_counts = sorted(
		counts.items(),
		key=lambda item: (-int(item[1]), str(item[0]), repr(item[0])),
	)
	total = int(non_null.size)
	top_values = [
		{"value": _json_value(value), "count": int(count), "percentage": (count / total * 100) if total else None}
		for value, count in ordered_counts[:top_k]
	]
	distinct = int(non_null.nunique(dropna=True))
	return {
		"count": total,
		"missing_count": _missing_count(series),
		"unique_count": distinct,
		"distinct_non_null_count": distinct,
		"cardinality": distinct,
		"top_values": top_values,
	}


def datetime_statistics(
	series: pd.Series,
	*,
	missing_count: int | None = None,
	invalid_count: int = 0,
) -> dict[str, Any]:
	"""Calculate range information for an interpreted datetime Series.

	When parsing was required, ``missing_count`` and ``invalid_count`` let the
	caller preserve the distinction between absent and unparseable values.
	"""
	if invalid_count < 0 or (missing_count is not None and missing_count < 0):
		raise ValueError("Datetime missing and invalid counts cannot be negative")
	datetimes = pd.to_datetime(series, errors="coerce")
	valid = datetimes.dropna()
	minimum = valid.min() if not valid.empty else None
	maximum = valid.max() if not valid.empty else None
	temporal_range = (maximum - minimum).total_seconds() if minimum is not None and maximum is not None else None
	actual_missing_count = int(datetimes.isna().sum()) if missing_count is None else int(missing_count)
	return {
		"count": int(datetimes.notna().sum()),
		"missing_count": actual_missing_count,
		"invalid_count": int(invalid_count),
		"minimum": _json_value(minimum),
		"maximum": _json_value(maximum),
		"temporal_range_seconds": temporal_range,
	}


def describe_series(
	series: pd.Series,
	logical_type: str,
	*,
	top_k: int = 10,
	missing_count: int | None = None,
	invalid_count: int = 0,
) -> dict[str, Any]:
	"""Dispatch to the appropriate statistics function for a logical type."""
	if logical_type == "numeric":
		return numeric_statistics(series)
	if logical_type == "datetime":
		return datetime_statistics(series, missing_count=missing_count, invalid_count=invalid_count)
	if logical_type in {"boolean", "categorical", "text", "unknown"}:
		return categorical_statistics(series, top_k=top_k)
	raise ValueError(f"Unsupported logical type: {logical_type}")

