"""Deterministic table and column profiling built on :mod:`tools.statistics`."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations, islice
from typing import Any

import numpy as np
import pandas as pd

from .statistics import describe_series


@dataclass(frozen=True)
class CandidateKeyConfig:
	"""Bounded controls for exact composite candidate-key discovery."""

	max_composite_columns: int = 12
	max_composite_candidates: int = 64

	def __post_init__(self) -> None:
		if (
			isinstance(self.max_composite_columns, bool)
			or not isinstance(self.max_composite_columns, int)
			or self.max_composite_columns < 0
		):
			raise ValueError("max_composite_columns must be a non-negative integer")
		if (
			isinstance(self.max_composite_candidates, bool)
			or not isinstance(self.max_composite_candidates, int)
			or self.max_composite_candidates < 0
		):
			raise ValueError("max_composite_candidates must be a non-negative integer")


_CANDIDATE_KEY_COMPONENT_RE = re.compile(
	r"(?:^|[_\W])(id|uuid|identifier|key|code|number|no|ref|reference|sku)(?:$|[_\W])",
	re.IGNORECASE,
)


def _candidate_keys(
	dataframe: pd.DataFrame,
	columns: list[dict[str, Any]],
	config: CandidateKeyConfig,
) -> list[dict[str, Any]]:
	"""Find exact non-null single and bounded two-column candidate keys."""
	row_count = len(dataframe)
	if row_count == 0:
		return []

	keys: list[dict[str, Any]] = []
	single_key_positions: set[int] = set()
	for column in columns:
		position = column["position"]
		null_count = column["missing_count"]
		unique_count = column["unique_count"]
		if null_count == 0 and unique_count == row_count:
			single_key_positions.add(position)
			keys.append({
				"column_positions": [position],
				"confidence": 1.0,
				"evidence": {
					"key_type": "single",
					"uniqueness_ratio": 1.0,
					"null_count": 0,
					"duplicate_count": 0,
					"row_count": row_count,
					"detection_method": "exact_non_null_uniqueness",
				},
			})

	if config.max_composite_candidates == 0:
		return keys

	component_positions = [
		column["position"]
		for column in columns
		if column["position"] not in single_key_positions
		and column["missing_count"] == 0
		and column["unique_count"] > 1
		and (
			column["semantic_type"] in {"identifier", "code"}
			or bool(_CANDIDATE_KEY_COMPONENT_RE.search(str(column["name"])))
		)
	]
	component_positions = component_positions[: config.max_composite_columns]
	pairs = islice(
		combinations(component_positions, 2),
		config.max_composite_candidates,
	)
	for positions in pairs:
		selected = dataframe.iloc[:, list(positions)]
		if selected.isna().to_numpy().any():
			continue
		duplicate_count = int(selected.duplicated(keep="first").sum())
		if duplicate_count:
			continue
		keys.append({
			"column_positions": list(positions),
			"confidence": 1.0,
			"evidence": {
				"key_type": "composite",
				"uniqueness_ratio": 1.0,
				"null_count": 0,
				"duplicate_count": 0,
				"row_count": row_count,
				"detection_method": "exact_composite_uniqueness",
			},
		})
	return keys


def _looks_like_datetime(series: pd.Series) -> bool:
	non_null = series.dropna()
	if non_null.empty or not pd.api.types.is_string_dtype(series):
		return False
	sample = non_null.astype(str).head(100)
	date_shape = r"^\s*(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}-\d{1,2}-\d{1,2}T)"
	if sample.str.match(date_shape, case=False).mean() < 0.6:
		return False
	parsed = pd.to_datetime(sample, errors="coerce")
	return bool(parsed.notna().mean() >= 0.75)


def _looks_like_numeric(series: pd.Series) -> bool:
	"""Recognize numeric strings while avoiding common zero-padded identifiers."""
	non_null = series.dropna()
	if non_null.empty or not pd.api.types.is_string_dtype(series):
		return False
	values = non_null.astype(str).str.strip()
	converted = pd.to_numeric(values, errors="coerce")
	if converted.notna().mean() < 0.9:
		return False
	integer_like = values.str.fullmatch(r"[+-]?\d+").all()
	if integer_like and values.str.match(r"[+-]?0\d+").any():
		return False
	return True


def infer_logical_type(series: pd.Series) -> str:
	"""Infer a conservative, domain-independent logical type for a Series."""
	dtype = series.dtype
	if pd.api.types.is_bool_dtype(dtype):
		return "boolean"
	if pd.api.types.is_datetime64_any_dtype(dtype):
		return "datetime"
	if pd.api.types.is_numeric_dtype(dtype):
		return "numeric"
	if _looks_like_datetime(series):
		return "datetime"
	if _looks_like_numeric(series):
		return "numeric"
	if pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype) or pd.api.types.is_categorical_dtype(dtype):
		values = series.dropna().astype(str)
		if not values.empty and (values.str.len().max() > 100 or values.str.len().mean() > 50):
			return "text"
		return "categorical"
	return "unknown"


_IDENTIFIER_NAME_RE = re.compile(r"(?:^|[_\W])(id|uuid|identifier|key)(?:$|[_\W])", re.IGNORECASE)
_CODE_NAME_RE = re.compile(
	r"(?:^|[_\W])(code|zip|zipcode|postal|postcode)(?:$|[_\W])", re.IGNORECASE
)
_MEASURE_NAME_RE = re.compile(
	r"(?:^|[_\W])(price|revenue|amount|total|quantity|qty|weight|score|rating|value|count)(?:$|[_\W])",
	re.IGNORECASE,
)


def infer_semantic_type(
	column_name: Any,
	series: pd.Series,
	logical_type: str,
	uniqueness_ratio: float | None,
) -> str:
	"""Classify analytical meaning conservatively without changing physical dtype."""
	name = str(column_name)
	non_null = series.dropna()
	name_is_identifier = bool(_IDENTIFIER_NAME_RE.search(name))
	name_is_code = bool(_CODE_NAME_RE.search(name))
	name_is_measure = bool(_MEASURE_NAME_RE.search(name))
	high_uniqueness = uniqueness_ratio is not None and uniqueness_ratio >= 0.8
	is_integer_like = (
		pd.api.types.is_integer_dtype(series)
		or (
			not non_null.empty
			and pd.to_numeric(non_null.astype(str).str.strip(), errors="coerce").notna().all()
			and non_null.astype(str).str.fullmatch(r"[+-]?\d+").all()
		)
	)

	if name_is_code and is_integer_like and not name_is_measure:
		return "code"
	if name_is_identifier and not name_is_measure:
		return "identifier"
	if logical_type == "numeric":
		return "numerical_measure"
	if logical_type in {"categorical", "text"} and name_is_identifier and high_uniqueness:
		return "identifier"
	return logical_type


def _json_value(value: Any) -> Any:
	if value is None or value is pd.NA:
		return None
	if isinstance(value, np.generic):
		value = value.item()
	if isinstance(value, (pd.Timestamp, pd.Timedelta)):
		return value.isoformat()
	if isinstance(value, float) and not math.isfinite(value):
		return None
	if isinstance(value, (str, int, float, bool)):
		return value
	return str(value)


def _profile_column(column_name: Any, position: int, series: pd.Series) -> dict[str, Any]:
	logical_type = infer_logical_type(series)
	non_null = series.dropna()
	non_null_count = int(non_null.size)
	unique_count = int(non_null.nunique(dropna=True))
	uniqueness_ratio = unique_count / non_null_count if non_null_count else None
	missing_count = int(series.isna().sum())
	semantic_type = infer_semantic_type(column_name, series, logical_type, uniqueness_ratio)
	if logical_type == "datetime":
		profile_series = pd.to_datetime(series, errors="coerce")
	elif logical_type == "numeric" and not pd.api.types.is_numeric_dtype(series):
		profile_series = pd.to_numeric(series, errors="coerce")
	else:
		profile_series = series
	if logical_type == "datetime":
		invalid_count = int(non_null_count - profile_series.notna().sum())
	else:
		invalid_count = 0
	identifier_evidence = {
		"uniqueness_ratio": uniqueness_ratio,
		"missing_ratio": missing_count / len(series) if len(series) else None,
		"non_null_values_are_unique": bool(unique_count == non_null_count and non_null_count > 0),
		"has_repeated_values": bool(unique_count < non_null_count),
	}
	low_cardinality = unique_count <= 10 and unique_count < non_null_count if non_null_count else False
	return {
		"name": _json_value(column_name),
		"position": position,
		"dtype": str(series.dtype),
		"logical_type": logical_type,
		"semantic_type": semantic_type,
		"nullable": bool(series.isna().any()),
		"missing_count": missing_count,
		"missing_percentage": (missing_count / len(series) * 100) if len(series) else None,
		"unique_count": unique_count,
		"uniqueness_ratio": uniqueness_ratio,
		"duplicated_non_null_count": non_null_count - unique_count,
		"role_hints": [logical_type],
		"identifier_evidence": identifier_evidence,
		"constant": bool(unique_count <= 1 and non_null_count > 0),
		"low_cardinality": low_cardinality,
		"invalid_datetime_count": invalid_count,
		"statistics": describe_series(
			profile_series,
			logical_type,
			missing_count=missing_count if logical_type == "datetime" else None,
			invalid_count=invalid_count if logical_type == "datetime" else 0,
		),
	}


def profile_table(
	table_name: str,
	dataframe: pd.DataFrame,
	*,
	candidate_key_config: CandidateKeyConfig | None = None,
) -> dict[str, Any]:
	"""Return a JSON-ready deterministic profile without modifying ``dataframe``."""
	if not isinstance(dataframe, pd.DataFrame):
		raise TypeError("dataframe must be a pandas DataFrame")
	if candidate_key_config is not None and not isinstance(candidate_key_config, CandidateKeyConfig):
		raise TypeError("candidate_key_config must be a CandidateKeyConfig or None")
	active_key_config = candidate_key_config or CandidateKeyConfig()
	row_count, column_count = dataframe.shape
	duplicate_row_count = int(dataframe.duplicated(keep=False).sum()) if row_count else 0
	extra_duplicate_row_count = int(dataframe.duplicated(keep="first").sum()) if row_count else 0
	column_counts = pd.Series(dataframe.columns).value_counts()
	duplicate_column_names = sorted(
		[_json_value(name) for name, count in column_counts.items() if count > 1],
		key=lambda value: str(value),
	)
	columns = [_profile_column(name, index, dataframe.iloc[:, index]) for index, name in enumerate(dataframe.columns)]
	missing_count = int(dataframe.isna().sum().sum())
	warnings: list[str] = []
	if row_count == 0:
		warnings.append("table_has_zero_rows")
	if column_count == 0:
		warnings.append("table_has_zero_columns")
	if any(column["constant"] for column in columns):
		warnings.append("contains_constant_columns")
	return {
		"table_name": str(table_name),
		"row_count": row_count,
		"column_count": column_count,
		"duplicate_row_count": duplicate_row_count,
		"duplicate_row_count_definition": "rows belonging to duplicate groups, including the first occurrence",
		"extra_duplicate_row_count": extra_duplicate_row_count,
		"duplicate_row_percentage": duplicate_row_count / row_count * 100 if row_count else None,
		"has_duplicate_column_names": bool(duplicate_column_names),
		"duplicate_column_names": duplicate_column_names,
		"duplicate_column_label_count": len(duplicate_column_names),
		"missing_value_count": missing_count,
		"missing_value_percentage": missing_count / (row_count * column_count) * 100 if row_count and column_count else None,
		"columns": columns,
		"candidate_keys": _candidate_keys(dataframe, columns, active_key_config),
		"warnings": warnings,
	}


def _table_records(tables: Any) -> list[tuple[str, pd.DataFrame, dict[str, Any] | None]]:
	if isinstance(tables, Mapping) and "tables" in tables and isinstance(tables["tables"], Mapping):
		source = dict(tables.get("source", {}))
		return [(str(name), frame, source) for name, frame in tables["tables"].items()]
	if isinstance(tables, Mapping):
		return [(str(name), frame, None) for name, frame in tables.items()]
	raise TypeError("tables must be a mapping of names to DataFrames or a loaded source record")


def profile_tables(
	tables: Mapping[str, pd.DataFrame] | Mapping[str, Any],
	*,
	candidate_key_config: CandidateKeyConfig | None = None,
) -> dict[str, Any]:
	"""Profile multiple tables while preserving loaded source metadata."""
	profiles: list[dict[str, Any]] = []
	for table_name, dataframe, source in _table_records(tables):
		if not isinstance(dataframe, pd.DataFrame):
			raise TypeError(f"Table '{table_name}' is not a pandas DataFrame")
		profile = profile_table(
			table_name,
			dataframe,
			candidate_key_config=candidate_key_config,
		)
		if source is not None:
			profile["source"] = source
		profiles.append(profile)
	return {"table_count": len(profiles), "tables": profiles}
