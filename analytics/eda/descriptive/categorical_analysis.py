"""Bounded deterministic categorical frequencies and concentration statistics."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd


def _scalar(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _missing(value: Any) -> bool:
    result = pd.isna(value)
    return bool(result) if isinstance(result, (bool, np.bool_)) else False


def _typed_category(value: Any) -> dict[str, Any]:
    value = _scalar(value)
    kind = type(value).__name__
    if isinstance(value, float) and not math.isfinite(value):
        serialized: Any = repr(value)
    elif value is None or isinstance(value, (str, int, float, bool)):
        serialized = value
    else:
        serialized = str(value)
    return {"type": kind, "value": serialized}


def _category_key(value: Any) -> tuple[str, str]:
    typed = _typed_category(value)
    return typed["type"], json.dumps(typed["value"], ensure_ascii=False, sort_keys=True)


def analyze_categorical_column(
    series: pd.Series,
    *,
    top_n_categories: int = 10,
    rare_category_max_count: int = 5,
    rare_category_max_percentage: float = 1.0,
    maximum_cardinality_for_entropy: int = 10000,
    maximum_rare_categories: int = 100,
) -> dict[str, Any]:
    """Calculate type-preserving frequency statistics with bounded category output."""
    if min(top_n_categories, maximum_cardinality_for_entropy, maximum_rare_categories) < 1:
        raise ValueError("categorical output and cardinality limits must be positive")
    if top_n_categories > 100 or maximum_rare_categories > 1000 or maximum_cardinality_for_entropy > 1000000:
        raise ValueError("categorical limits exceed their safe upper bound")
    if rare_category_max_count < 0:
        raise ValueError("rare_category_max_count must be non-negative")
    if not 0.0 <= rare_category_max_percentage <= 100.0:
        raise ValueError("rare_category_max_percentage must be within [0, 100]")

    counts: dict[tuple[str, str], int] = {}
    values: dict[tuple[str, str], dict[str, Any]] = {}
    for raw in series.array:
        if _missing(raw):
            continue
        key = _category_key(raw)
        counts[key] = counts.get(key, 0) + 1
        values[key] = _typed_category(raw)

    non_null = sum(counts.values())
    if non_null + int(series.isna().sum()) != len(series):
        raise ValueError("categorical counts do not reconcile with the source column")
    ordered = sorted(counts, key=lambda key: (-counts[key], key[0], key[1]))
    unique = len(counts)
    frequencies = [
        {
            **values[key],
            "count": counts[key],
            "percentage": counts[key] / non_null * 100.0 if non_null else None,
        }
        for key in ordered[:top_n_categories]
    ]
    rare = [
        {
            **values[key],
            "count": counts[key],
            "percentage": counts[key] / non_null * 100.0 if non_null else None,
        }
        for key in ordered
        if non_null
        and counts[key] <= rare_category_max_count
        and counts[key] / non_null * 100.0 <= rare_category_max_percentage
    ]
    entropy: float | None = None
    normalized_entropy: float | None = None
    entropy_reason: str | None = None
    if unique > maximum_cardinality_for_entropy:
        entropy_reason = (
            f"Entropy skipped because cardinality {unique} exceeds configured limit "
            f"{maximum_cardinality_for_entropy}."
        )
    elif unique == 0:
        entropy_reason = "Entropy is unavailable because there are no non-missing categories."
    else:
        probabilities = [count / non_null for count in counts.values()]
        entropy = -sum(p * math.log2(p) for p in probabilities if p > 0.0)
        if entropy < -1e-12:
            raise ValueError("Shannon entropy must be non-negative")
        entropy = max(entropy, 0.0)
        if unique > 1:
            normalized_entropy = entropy / math.log2(unique)
            if normalized_entropy > 1.0 + 1e-12:
                raise ValueError("normalized entropy exceeds its theoretical upper bound")
            normalized_entropy = min(normalized_entropy, 1.0)
        else:
            entropy_reason = "Normalized entropy is undefined for a single category."

    top_shares = {
        f"top_{limit}_percentage": (
            sum(counts[key] for key in ordered[:limit]) / non_null * 100.0
            if non_null else None
        )
        for limit in (1, 3, 5)
    }
    return {
        "counts": {
            "total_rows": int(len(series)),
            "non_null_count": int(non_null),
            "missing_count": int(series.isna().sum()),
            "unique_category_count": unique,
        },
        "cardinality": {
            "unique_category_count": unique,
            "unique_to_non_null_ratio": unique / non_null if non_null else None,
        },
        "frequencies": frequencies,
        "frequency_output_count": len(frequencies),
        "frequencies_truncated": unique > top_n_categories,
        "dominant_categories": frequencies[:3],
        "rare_categories": rare[:maximum_rare_categories],
        "rare_categories_truncated": len(rare) > maximum_rare_categories,
        "concentration": top_shares,
        "entropy": {
            "shannon_entropy_bits": entropy,
            "normalized_entropy": normalized_entropy,
            "reason_unavailable": entropy_reason,
        },
        "configuration": {
            "top_n_categories": top_n_categories,
            "rare_category_max_count": rare_category_max_count,
            "rare_category_max_percentage": rare_category_max_percentage,
            "maximum_cardinality_for_entropy": maximum_cardinality_for_entropy,
            "maximum_rare_categories": maximum_rare_categories,
        },
        "limitations": [entropy_reason] if entropy_reason else [],
    }
