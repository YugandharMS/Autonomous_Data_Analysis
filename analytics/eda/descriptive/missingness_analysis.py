"""Exact bounded missingness, completeness, pattern, and pairwise metrics."""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from typing import Any, Sequence

import pandas as pd


def analyze_missingness(
    dataframe: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    maximum_missingness_pattern_rows: int = 10000,
    maximum_missingness_pattern_columns: int = 20,
    maximum_pairwise_missingness_columns: int = 50,
    maximum_missingness_patterns: int = 20,
    row_completeness_chunk_size: int = 10000,
) -> dict[str, Any]:
    """Describe missingness in the approved column scope without changing data."""
    limits = (
        maximum_missingness_pattern_rows,
        maximum_missingness_pattern_columns,
        maximum_pairwise_missingness_columns,
        maximum_missingness_patterns,
        row_completeness_chunk_size,
    )
    if min(limits) < 1:
        raise ValueError("missingness limits must be positive")
    if (
        maximum_missingness_pattern_rows > 100000
        or maximum_missingness_pattern_columns > 64
        or maximum_pairwise_missingness_columns > 200
        or maximum_missingness_patterns > 1000
        or row_completeness_chunk_size > 100000
    ):
        raise ValueError("missingness limits exceed their safe upper bound")
    selected = list(dataframe.columns if columns is None else columns)
    if len(selected) != len(set(selected)) or any(name not in dataframe.columns for name in selected):
        raise ValueError("missingness columns must be unique existing DataFrame columns")
    row_count = len(dataframe)
    column_count = len(selected)
    column_results = []
    for name in selected:
        missing_count = int(dataframe[name].isna().sum())
        if not 0 <= missing_count <= row_count:
            raise ValueError(f"missing count for column '{name}' is outside valid bounds")
        missing_pct = missing_count / row_count * 100.0 if row_count else None
        column_results.append(
            {
                "column": name,
                "total_rows": row_count,
                "missing_count": missing_count,
                "non_missing_count": row_count - missing_count,
                "missing_percentage": missing_pct,
                "completeness_percentage": 100.0 - missing_pct if missing_pct is not None else None,
            }
        )

    complete_count = 0
    rows_with_missing = 0
    completeness_sum = 0
    min_completeness: int | None = None
    max_completeness: int | None = None
    missing_count_distribution: dict[int, int] = {}
    column_chunk_size = 256
    for start in range(0, row_count, row_completeness_chunk_size):
        row_end = min(start + row_completeness_chunk_size, row_count)
        missing_per_row = pd.Series(0, index=range(start, row_end), dtype="int64")
        for column_start in range(0, column_count, column_chunk_size):
            column_names = selected[column_start : column_start + column_chunk_size]
            mask = dataframe.loc[:, column_names].iloc[start:row_end].isna()
            missing_per_row += mask.sum(axis=1).to_numpy()
        chunk_size = len(missing_per_row)
        complete_count += int((missing_per_row == 0).sum())
        rows_with_missing += int((missing_per_row > 0).sum())
        completeness = column_count - missing_per_row
        completeness_sum += int(completeness.sum())
        if chunk_size:
            current_min = int(completeness.min())
            current_max = int(completeness.max())
            min_completeness = current_min if min_completeness is None else min(min_completeness, current_min)
            max_completeness = current_max if max_completeness is None else max(max_completeness, current_max)
        for missing_count, count in missing_per_row.value_counts().items():
            missing_count_distribution[int(missing_count)] = (
                missing_count_distribution.get(int(missing_count), 0) + int(count)
            )

    row_completeness = {
        "total_rows": row_count,
        "selected_column_count": column_count,
        "fully_complete_rows": complete_count,
        "rows_with_at_least_one_missing": rows_with_missing,
        "average_row_completeness_percentage": (
            completeness_sum / (row_count * column_count) * 100.0
            if row_count and column_count else (100.0 if row_count and not column_count else None)
        ),
        "minimum_complete_columns": min_completeness,
        "maximum_complete_columns": max_completeness,
        "minimum_row_completeness_percentage": (
            min_completeness / column_count * 100.0 if min_completeness is not None and column_count else None
        ),
        "maximum_row_completeness_percentage": (
            max_completeness / column_count * 100.0 if max_completeness is not None and column_count else None
        ),
        "rows_by_missing_column_count": [
            {"missing_column_count": key, "row_count": missing_count_distribution[key]}
            for key in sorted(missing_count_distribution)
        ],
    }
    if complete_count + rows_with_missing != row_count:
        raise ValueError("row completeness counts do not reconcile with total rows")
    if sum(missing_count_distribution.values()) != row_count:
        raise ValueError("row completeness distribution does not reconcile with total rows")

    warnings: list[str] = [
        "Observed missingness patterns do not establish MCAR, MAR, or MNAR mechanisms."
    ]
    patterns: list[dict[str, Any]] = []
    if row_count <= maximum_missingness_pattern_rows and column_count <= maximum_missingness_pattern_columns:
        pattern_counts: dict[tuple[str, ...], int] = {}
        for start in range(0, row_count, row_completeness_chunk_size):
            block = dataframe.loc[:, selected].iloc[start : start + row_completeness_chunk_size].isna()
            for row in block.itertuples(index=False, name=None):
                pattern = tuple(name for name, missing in zip(selected, row) if bool(missing))
                pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1
        ranked_patterns = sorted(pattern_counts.items(), key=lambda item: (-item[1], item[0]))
        for missing_columns, count in ranked_patterns[:maximum_missingness_patterns]:
            identity = hashlib.sha256(
                json.dumps(missing_columns, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            ).hexdigest()[:16]
            patterns.append(
                {
                    "pattern_id": f"missing_pattern_{identity}",
                    "missing_columns": list(missing_columns),
                    "count": count,
                    "percentage": count / row_count * 100.0 if row_count else None,
                }
            )
    else:
        warnings.append(
            "Detailed exact pattern analysis skipped because row or column limits were exceeded."
        )

    pairwise: list[dict[str, Any]] = []
    pairwise_reason = None
    if column_count > maximum_pairwise_missingness_columns:
        pairwise_reason = (
            f"Pairwise missingness skipped because {column_count} columns exceed configured limit "
            f"{maximum_pairwise_missingness_columns}."
        )
        warnings.append(pairwise_reason)
    else:
        for left, right in combinations(selected, 2):
            both_missing = int((dataframe[left].isna() & dataframe[right].isna()).sum())
            pairwise.append(
                {
                    "left_column": left,
                    "right_column": right,
                    "both_missing_count": both_missing,
                    "both_missing_percentage": both_missing / row_count * 100.0 if row_count else None,
                    "percentage_denominator": "total_rows",
                }
            )

    return {
        "counts": {"total_rows": row_count, "selected_column_count": column_count},
        "column_missingness": column_results,
        "row_completeness": row_completeness,
        "patterns": patterns,
        "patterns_skipped_reason": (
            None if row_count <= maximum_missingness_pattern_rows
            and column_count <= maximum_missingness_pattern_columns
            else "Configured exact pattern-analysis limits were exceeded."
        ),
        "pairwise_missingness": pairwise,
        "pairwise_skipped_reason": pairwise_reason,
        "configuration": {
            "maximum_missingness_pattern_rows": maximum_missingness_pattern_rows,
            "maximum_missingness_pattern_columns": maximum_missingness_pattern_columns,
            "maximum_pairwise_missingness_columns": maximum_pairwise_missingness_columns,
            "maximum_missingness_patterns": maximum_missingness_patterns,
            "row_completeness_chunk_size": row_completeness_chunk_size,
        },
        "warnings": warnings,
        "limitations": ["Missingness descriptions do not identify the underlying missing-data mechanism."],
    }
