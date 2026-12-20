"""Conservative, deterministic inference of key-based table relationships."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import hashlib
import heapq
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RelationshipConfig:
    """Thresholds and weights used by :func:`infer_relationships`.

    The defaults favor precision over recall. Values are deliberately exposed
    in one immutable object so callers can tune behavior without changing the
    inference algorithm.
    """

    minimum_score: float = 0.68
    high_confidence: float = 0.85
    medium_confidence: float = 0.72
    minimum_reportable_score: float = 0.72
    minimum_likely_child_coverage: float = 0.80
    minimum_confirmed_child_coverage: float = 0.99
    minimum_distinct_values: int = 2
    minimum_key_cardinality: int = 5
    minimum_overlap_count: int = 2
    maximum_exact_distinct_values: int = 1_000_000
    target_sample_distinct_values: int = 20_000
    minimum_parent_uniqueness: float = 0.80
    minimum_name_similarity: float = 0.50
    weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "name_similarity": 0.15,
            "type_compatibility": 0.15,
            "parent_uniqueness": 0.20,
            "child_cardinality": 0.10,
            "child_coverage": 0.30,
            "parent_coverage": 0.10,
        }
    )
    enable_composite_relationships: bool = False
    max_composite_key_columns: int = 2
    minimum_composite_column_similarity: float = 0.50
    minimum_composite_group_similarity: float = 0.50
    enable_self_referential_relationships: bool = False
    enable_identifier_like_text_relationships: bool = False
    enable_numeric_text_bridging: bool = False
    enable_sentinel_detection: bool = True
    sentinel_frequency_share_threshold: float = 0.25
    enable_associative_table_detection: bool = False
    enable_review_candidates: bool = False
    enable_candidate_blocking: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.enable_composite_relationships, bool):
            raise ValueError("enable_composite_relationships must be a boolean")
        if not isinstance(self.enable_self_referential_relationships, bool):
            raise ValueError("enable_self_referential_relationships must be a boolean")
        if not isinstance(self.enable_identifier_like_text_relationships, bool):
            raise ValueError("enable_identifier_like_text_relationships must be a boolean")
        if not isinstance(self.enable_numeric_text_bridging, bool):
            raise ValueError("enable_numeric_text_bridging must be a boolean")
        if not isinstance(self.enable_sentinel_detection, bool):
            raise ValueError("enable_sentinel_detection must be a boolean")
        if not isinstance(self.enable_associative_table_detection, bool):
            raise ValueError("enable_associative_table_detection must be a boolean")
        if not isinstance(self.enable_review_candidates, bool):
            raise ValueError("enable_review_candidates must be a boolean")
        if not isinstance(self.enable_candidate_blocking, bool):
            raise ValueError("enable_candidate_blocking must be a boolean")
        if not 0 <= self.minimum_score <= 1:
            raise ValueError("minimum_score must be between 0 and 1")
        if not 0 <= self.medium_confidence <= self.high_confidence <= 1:
            raise ValueError("confidence bands must be ordered between 0 and 1")
        if self.minimum_distinct_values < 1 or self.minimum_key_cardinality < 1 or self.minimum_overlap_count < 1:
            raise ValueError("distinct and overlap thresholds must be positive")
        if self.maximum_exact_distinct_values < 1:
            raise ValueError("maximum_exact_distinct_values must be positive")
        if self.target_sample_distinct_values < 1:
            raise ValueError("target_sample_distinct_values must be positive")
        if not 0 <= self.minimum_parent_uniqueness <= 1:
            raise ValueError("minimum_parent_uniqueness must be between 0 and 1")
        if not 0 <= self.minimum_name_similarity <= 1:
            raise ValueError("minimum_name_similarity must be between 0 and 1")
        if not 0 < self.sentinel_frequency_share_threshold <= 1:
            raise ValueError("sentinel_frequency_share_threshold must be between 0 and 1")
        if not 0 <= self.minimum_reportable_score <= 1:
            raise ValueError("minimum_reportable_score must be between 0 and 1")
        if not (
            0
            <= self.minimum_likely_child_coverage
            <= self.minimum_confirmed_child_coverage
            <= 1
        ):
            raise ValueError(
                "child coverage thresholds must be ordered between 0 and 1"
            )
        required = {
            "name_similarity",
            "type_compatibility",
            "parent_uniqueness",
            "child_cardinality",
            "child_coverage",
            "parent_coverage",
        }
        if set(self.weights) != required or any(weight < 0 for weight in self.weights.values()):
            raise ValueError("weights must contain exactly the configured evidence dimensions")
        if sum(self.weights.values()) <= 0:
            raise ValueError("at least one relationship weight is required")
        if self.max_composite_key_columns != 2:
            raise ValueError("max_composite_key_columns currently supports only 2")
        if not 0 <= self.minimum_composite_column_similarity <= 1:
            raise ValueError("minimum_composite_column_similarity must be between 0 and 1")
        if not 0 <= self.minimum_composite_group_similarity <= 1:
            raise ValueError("minimum_composite_group_similarity must be between 0 and 1")


@dataclass(frozen=True)
class _ColumnCandidate:
    table_name: str
    column_name: Any
    position: int
    logical_type: str
    row_count: int
    missing_count: int
    missing_percentage: float | None
    unique_count: int
    uniqueness_ratio: float | None
    identifier_evidence: Mapping[str, Any]
    statistics: Mapping[str, Any]


@dataclass(frozen=True)
class _CompositeCandidate:
    parent_columns: tuple[_ColumnCandidate, _ColumnCandidate]
    child_columns: tuple[_ColumnCandidate, _ColumnCandidate]
    name_similarity: float
    type_compatibility: float


@dataclass(frozen=True)
class _CompositeGroup:
    table_name: str
    columns: tuple[_ColumnCandidate, _ColumnCandidate]


@dataclass(frozen=True)
class _ValueMeasurement:
    """Bounded-memory value evidence collected for one column.

    ``mode`` records how this particular column was measured:

    - ``"exact"``: ``exact_values`` holds every distinct non-null comparison
      key observed in the column (the profiled ``unique_count`` was at or
      below ``maximum_exact_distinct_values``, so a full scan is safe).
    - ``"approximate"``: the column exceeded ``maximum_exact_distinct_values``.
      No full distinct-value set is ever built; only a bounded deterministic
      hash sample (``hashed_values``) is kept.

    ``hashed_values`` is populated for *both* modes whenever the current
    inference run contains at least one approximate-mode column, because an
    exact-mode column may still need to be compared against an
    approximate-mode column. To keep that comparison consistent, the
    exact-mode column's values are hashed and filtered with the exact same
    common bounded top-N hash selection used for approximate comparisons.
    When no approximate-mode column exists anywhere in the run,
    ``hashed_values`` is left empty and simply unused, avoiding wasted
    hashing work for the common case.

    ``sample_size`` and ``sampling_fraction`` describe the evidence actually
    available for approximate-mode columns; for exact-mode columns they are
    trivially the full distinct count and ``1.0``.
    """

    mode: str  # "exact" or "approximate"
    distinct_count: int
    non_null_count: int
    exact_values: frozenset[Any] | None
    hashed_values: frozenset[int]
    sample_size: int
    sampling_fraction: float
    distinct_count_estimate: bool = False
    soft_null_values: tuple[Any, ...] = ()
    soft_null_count: int = 0
    soft_null_share: float = 0.0
    soft_null_detection_applied: bool = False
    duplicate_counts: Mapping[Any, int] = field(default_factory=dict)
    sampled_value_counts: Mapping[int, int] = field(default_factory=dict)


_IDENTIFIER_WORDS = {"id", "identifier", "key", "code"}
_TEXT_IDENTIFIER_WORDS = {
    "id",
    "identifier",
    "key",
    "code",
    "uuid",
    "sku",
    "ref",
    "reference",
    "no",
    "number",
    "token",
    "serial",
    "email",
}
_HIERARCHICAL_REFERENCE_WORDS = {
    "ancestor",
    "manager",
    "parent",
    "predecessor",
    "successor",
    "supervisor",
}
_TEXT_TYPES = {"text"}
_INTEGER_TEXT_RE = re.compile(r"^[+-]?\d+$")
_TEXT_SENTINEL_VALUES = {"", "n/a", "na", "none", "unknown"}
_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# 128-bit BLAKE2b digest. Large enough that accidental collisions are
# negligible for any realistic dataset cardinality, while remaining a fixed,
# bounded amount of memory per sampled value.
_HASH_DIGEST_BYTES = 16
_HASH_SPACE = 1 << (_HASH_DIGEST_BYTES * 8)
_WILSON_Z_95 = 1.959963985  # two-sided 95% Wilson score interval
_CONFIDENCE_SCORE_PRECISION = 1e-6


def normalize_column_name(name: Any) -> str:
    """Return a deterministic, domain-independent comparison form for a label."""
    value = str(name).strip().casefold()
    tokens = [token for token in re.split(r"[^a-z0-9]+", value) if token]
    return "_".join(tokens)


def _name_similarity(left: Any, right: Any) -> float:
    left_normalized = normalize_column_name(left)
    right_normalized = normalize_column_name(right)
    if not left_normalized or not right_normalized:
        return 0.0
    if left_normalized == right_normalized:
        return 1.0
    left_tokens = set(left_normalized.split("_"))
    right_tokens = set(right_normalized.split("_"))
    token_similarity = len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
    sequence_similarity = SequenceMatcher(None, left_normalized, right_normalized).ratio()
    return max(token_similarity, sequence_similarity)


def _type_compatibility(
    left: _ColumnCandidate,
    right: _ColumnCandidate,
    config: RelationshipConfig | None = None,
    *,
    text_cache: Mapping[tuple[str, int], bool] | None = None,
    numeric_text_cache: Mapping[tuple[str, int], bool] | None = None,
) -> float:
    left_type = left.logical_type
    right_type = right.logical_type
    if {left_type, right_type} == {"numeric", "text"}:
        if config is not None and config.enable_numeric_text_bridging:
            text_column = left if left_type in _TEXT_TYPES else right
            if numeric_text_cache is not None and numeric_text_cache.get(
                (text_column.table_name, text_column.position), False
            ):
                return 0.75
        return 0.0
    if left_type in _TEXT_TYPES or right_type in _TEXT_TYPES:
        if config is not None and config.enable_identifier_like_text_relationships:
            left_text = left_type in _TEXT_TYPES and bool(text_cache.get((left.table_name, left.position), False)) if text_cache is not None else False
            right_text = right_type in _TEXT_TYPES and bool(text_cache.get((right.table_name, right.position), False)) if text_cache is not None else False
            if left_type in _TEXT_TYPES and right_type in _TEXT_TYPES and left_text and right_text:
                return 1.0
        return 0.0
    if left_type == right_type:
        return 1.0
    if {left_type, right_type} <= {"numeric", "categorical"}:
        return 0.75
    return 0.0


def _has_identifier_name(column: _ColumnCandidate) -> bool:
    """Return True if the column name contains identifier-like tokens."""
    normalized = normalize_column_name(column.column_name)
    tokens = set(normalized.split("_"))
    return bool(tokens & _IDENTIFIER_WORDS)


def _has_hierarchical_reference_name(column: _ColumnCandidate) -> bool:
    """Return whether a column has a conservative generic hierarchy signal."""
    tokens = set(normalize_column_name(column.column_name).split("_"))
    return bool(tokens & _HIERARCHICAL_REFERENCE_WORDS)


def _is_eligible(column: _ColumnCandidate, config: RelationshipConfig) -> bool:
    if column.logical_type in _TEXT_TYPES:
        return False
    if column.unique_count < config.minimum_distinct_values:
        return False
    if column.uniqueness_ratio is None:
        return False
    return column.row_count > 0 and column.unique_count > 0


def _is_identifier_like_text(
    column: _ColumnCandidate,
    text_cache: Mapping[tuple[str, int], bool] | None,
) -> bool:
    if text_cache is None:
        return False
    return bool(text_cache.get((column.table_name, column.position), False))


def _is_relationship_eligible(
    column: _ColumnCandidate,
    config: RelationshipConfig,
    text_cache: Mapping[tuple[str, int], bool] | None = None,
) -> bool:
    if _is_eligible(column, config):
        return True
    if not config.enable_identifier_like_text_relationships:
        return False
    if column.logical_type not in _TEXT_TYPES:
        return False
    return _is_identifier_like_text(column, text_cache)


def _text_identifier_shape_score(value: str) -> float:
    if not value:
        return 0.0
    if _UUID_RE.fullmatch(value):
        return 1.5
    if _EMAIL_RE.fullmatch(value):
        return 1.0
    if re.fullmatch(r"[A-Z]{1,10}[-_][A-Z0-9]{1,}", value):
        return 0.9
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{2,31}", value):
        if re.search(r"\d", value) and re.search(r"[A-Za-z]", value) and not any(ch.isspace() for ch in value):
            return 0.7
    return 0.0


def _text_natural_language_score(value: str) -> float:
    if not value:
        return 0.0
    words = re.findall(r"\b[\w'-]+\b", value)
    score = 0.0
    if len(words) >= 3:
        score += 1.0
    if any(marker in value for marker in (".", "!", "?")):
        score += 0.75
    if sum(ch.isspace() for ch in value) >= 2:
        score += 0.5
    if len(value) > 40 and len(words) >= 2:
        score += 0.5
    return min(score, 2.5)


def _classify_identifier_like_text(column: _ColumnCandidate, series: pd.Series) -> bool:
    """Classify a text column as identifier-like using bounded, deterministic evidence."""
    if column.logical_type not in _TEXT_TYPES:
        return False
    if column.row_count == 0 or column.unique_count < 2:
        return False
    sample_values: list[str] = []
    total = len(series)
    if total == 0:
        return False
    step = max(1, total // 256)
    for position in range(0, total, step):
        value = series.iloc[position]
        if value is None or value is pd.NA:
            continue
        text = str(value).strip()
        if not text:
            continue
        sample_values.append(text)
        if len(sample_values) >= 256:
            break
    if not sample_values:
        return False
    normalized_name = normalize_column_name(column.column_name)
    name_tokens = set(normalized_name.split("_")) if normalized_name else set()
    name_signal = bool(name_tokens & _TEXT_IDENTIFIER_WORDS)
    sample_distinct = len({text.casefold() for text in sample_values})
    uniqueness_ratio = sample_distinct / len(sample_values)
    shape_score = sum(_text_identifier_shape_score(text) for text in sample_values) / len(sample_values)
    natural_language_score = sum(_text_natural_language_score(text) for text in sample_values) / len(sample_values)
    if natural_language_score >= 0.8 and shape_score < 0.5 and not name_signal:
        return False
    if sample_distinct <= 10 and uniqueness_ratio <= 0.5 and shape_score < 0.4 and not name_signal:
        return False
    if name_signal and shape_score < 0.25 and uniqueness_ratio < 0.85:
        return False
    if shape_score >= 0.5 and uniqueness_ratio >= 0.5 and natural_language_score < 0.8:
        return True
    if name_signal and (shape_score >= 0.15 or uniqueness_ratio >= 0.8):
        return True
    if not name_signal and shape_score >= 0.7 and uniqueness_ratio >= 0.5:
        return True
    return False


def _classify_numeric_text_bridge(column: _ColumnCandidate, series: pd.Series) -> bool:
    """Allow numeric/text bridging only for strongly identifier-like integer text."""
    if column.logical_type not in _TEXT_TYPES or column.row_count == 0 or column.unique_count < 2:
        return False
    sample_values: list[Any] = []
    total = len(series)
    step = max(1, total // 256)
    for position in range(0, total, step):
        value = series.iloc[position]
        if _numeric_text_bridge_key(value) is not None or (value is not None and value is not pd.NA):
            sample_values.append(value)
        if len(sample_values) >= 256:
            break
    if not sample_values:
        return False
    integer_like_count = sum(_numeric_text_bridge_key(value) is not None for value in sample_values)
    integer_like_ratio = integer_like_count / len(sample_values)
    if integer_like_ratio < 0.95:
        return False
    return _has_identifier_name(column)


def _profile_records(profiles: Any) -> list[Mapping[str, Any]]:
    if isinstance(profiles, Mapping) and isinstance(profiles.get("tables"), Sequence):
        return [record for record in profiles["tables"] if isinstance(record, Mapping)]
    if isinstance(profiles, Mapping):
        return [record for record in profiles.values() if isinstance(record, Mapping)]
    if isinstance(profiles, Sequence) and not isinstance(profiles, (str, bytes)):
        return [record for record in profiles if isinstance(record, Mapping)]
    raise TypeError("profiles must be a profile_tables result or a collection of table profiles")


def _build_inventory(profiles: Any) -> list[_ColumnCandidate]:
    inventory: list[_ColumnCandidate] = []
    for profile in _profile_records(profiles):
        table_name = str(profile.get("table_name", ""))
        if not table_name:
            raise ValueError("Each table profile must contain a non-empty table_name")
        row_count = int(profile.get("row_count", 0))
        for position, column in enumerate(profile.get("columns", [])):
            if not isinstance(column, Mapping) or "name" not in column:
                raise ValueError(f"Table profile '{table_name}' contains an invalid column profile")
            inventory.append(
                _ColumnCandidate(
                    table_name=table_name,
                    column_name=column["name"],
                    position=int(column.get("position", position)),
                    logical_type=str(column.get("logical_type", "unknown")),
                    row_count=row_count,
                    missing_count=int(column.get("missing_count", 0)),
                    missing_percentage=column.get("missing_percentage"),
                    unique_count=int(column.get("unique_count", 0)),
                    uniqueness_ratio=column.get("uniqueness_ratio"),
                    identifier_evidence=column.get("identifier_evidence", {}),
                    statistics=column.get("statistics", {}),
                )
            )
    return sorted(inventory, key=lambda item: (item.table_name, item.position, str(item.column_name)))


def _comparison_key(value: Any) -> Any | None:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return None
    if isinstance(value, (np.integer, np.floating)):
        return ("number", value.item())
    if isinstance(value, (int, float, bool, str)):
        if isinstance(value, str):
            return ("text", value.strip().casefold())
        return ("number", value)
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return (type(value).__name__, value.isoformat())
    try:
        return (type(value).__name__, json.dumps(value, sort_keys=True, default=str))
    except (TypeError, ValueError):
        return (type(value).__name__, repr(value))


def _numeric_text_bridge_key(value: Any) -> tuple[str, int] | None:
    """Return an integer bridge key without changing ordinary comparison semantics."""
    if value is None or value is pd.NA or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (np.integer, int)):
        return ("bridge_integer", int(value))
    if isinstance(value, (np.floating, float)):
        numeric_value = float(value)
        if not math.isfinite(numeric_value) or not numeric_value.is_integer():
            return None
        return ("bridge_integer", int(numeric_value))
    if isinstance(value, str):
        text = value.strip()
        if _INTEGER_TEXT_RE.fullmatch(text) is None:
            return None
        return ("bridge_integer", int(text))
    return None


def _sentinel_candidate_key(value: Any, column: _ColumnCandidate) -> Any | None:
    """Return a known sentinel label only for identifier-like columns."""
    if not _has_identifier_name(column) or value is None or value is pd.NA:
        return None
    if column.logical_type == "numeric":
        if isinstance(value, (bool, np.bool_)):
            return None
        if isinstance(value, (np.integer, int)):
            numeric_value = int(value)
        elif isinstance(value, (np.floating, float)) and math.isfinite(float(value)) and float(value).is_integer():
            numeric_value = int(value)
        else:
            return None
        return numeric_value if numeric_value in {0, -1, 9999} else None
    if column.logical_type in _TEXT_TYPES:
        normalized = str(value).strip().casefold()
        if normalized in _TEXT_SENTINEL_VALUES:
            return normalized
    return None


def _sentinel_detection(
    column: _ColumnCandidate,
    sentinel_counts: Mapping[Any, int],
    non_sentinel_distinct_count: int,
    non_sentinel_count: int,
    raw_non_null_count: int,
    config: RelationshipConfig,
) -> tuple[tuple[Any, ...], int, float]:
    if not config.enable_sentinel_detection or raw_non_null_count == 0:
        return (), 0, 0.0
    candidate_count = sum(sentinel_counts.values())
    share = candidate_count / raw_non_null_count
    remaining_uniqueness = (
        non_sentinel_distinct_count / non_sentinel_count if non_sentinel_count else 0.0
    )
    if (
        candidate_count == 0
        or share < config.sentinel_frequency_share_threshold
        or non_sentinel_distinct_count < 2
        or remaining_uniqueness < 0.5
    ):
        return (), 0, 0.0
    values = tuple(sorted(sentinel_counts, key=lambda value: (type(value).__name__, str(value))))
    return values, candidate_count, share


def _stable_hash(key: Any) -> int:
    """Return a deterministic, process-stable 128-bit hash of a comparison key.

    Python's built-in ``hash()`` is deliberately randomized per-process for
    strings (hash randomization), so it cannot be used for sampling that must
    be reproducible across runs and processes. BLAKE2b is a standard
    deterministic digest: the same ``key`` (already normalized by
    ``_comparison_key``) always produces the same integer here, everywhere.
    """
    hash_key = key
    # Pandas promotes nullable integer columns to floats, so values such as
    # 7 and 7.0 must share a hash because their comparison keys are equal.
    if isinstance(key, tuple) and len(key) == 2 and key[0] == "number":
        numeric_value = key[1]
        if isinstance(numeric_value, bool):
            hash_key = ("number", int(numeric_value))
        elif isinstance(numeric_value, (int, float, np.integer, np.floating)):
            numeric_float = float(numeric_value)
            if numeric_float == 0 or numeric_float.is_integer():
                hash_key = ("number", str(int(numeric_float)))
            else:
                hash_key = ("number", repr(numeric_float))
    blob = repr(hash_key).encode("utf-8", "surrogatepass")
    digest = hashlib.blake2b(blob, digest_size=_HASH_DIGEST_BYTES).digest()
    return int.from_bytes(digest, "big")


def _wilson_lower_bound(successes: float, trials: float, z: float = _WILSON_Z_95) -> float:
    """Conservative lower bound of a binomial proportion (Wilson score interval).

    Used to turn a sampled overlap proportion into a defensible *lower*
    bound on coverage, so approximate evidence never scores as more certain
    than an equivalent exact measurement. Returns ``0.0`` for zero trials
    rather than dividing by zero.
    """
    if trials <= 0:
        return 0.0
    successes = min(max(successes, 0), trials)
    p_hat = successes / trials
    z2 = z * z
    denominator = 1.0 + z2 / trials
    center = p_hat + z2 / (2 * trials)
    margin = z * math.sqrt((p_hat * (1 - p_hat) / trials) + (z2 / (4 * trials * trials)))
    lower = (center - margin) / denominator
    return max(0.0, min(1.0, lower))


def _weighted_wilson_lower_bound(
    matched_weight: int,
    total_weight: int,
    weights: Iterable[int],
) -> float:
    """Conservative interval using the effective size of a weighted value sample."""
    weight_values = list(weights)
    squared_weight_sum = sum(weight * weight for weight in weight_values)
    if total_weight <= 0 or squared_weight_sum <= 0:
        return 0.0
    effective_sample_size = total_weight * total_weight / squared_weight_sum
    estimated_matches = effective_sample_size * matched_weight / total_weight
    return _wilson_lower_bound(estimated_matches, effective_sample_size)


def _sampled_hash_frequencies(
    values: Iterable[Any],
    duplicate_counts: Mapping[Any, int],
    limit: int,
) -> tuple[frozenset[int], dict[int, int]]:
    """Return bounded value-hash samples and their exact row frequencies."""
    selected = _bounded_hash_selection(values, limit)
    frequencies: dict[int, int] = {}
    for value in values:
        hashed_value = _stable_hash(value)
        if hashed_value in selected:
            frequencies[hashed_value] = (
                frequencies.get(hashed_value, 0)
                + duplicate_counts.get(value, 1)
            )
    return selected, frequencies


def _build_exact_measurement(
    column: _ColumnCandidate,
    series: pd.Series,
    target_sample_distinct_values: int,
    needs_hashed_values: bool,
    config: RelationshipConfig,
) -> _ValueMeasurement:
    """Fully scan a column and collect its exact distinct comparison keys.

    Used when the profiled ``unique_count`` is at or below
    ``maximum_exact_distinct_values`` — this is the original exact-mode
    behavior, unchanged. ``hashed_values`` is only computed when some other
    column in the run is approximate-mode (``needs_hashed_values``), since it
    is otherwise never consulted.
    """
    values: set[Any] = set()
    duplicate_counts: dict[Any, int] = {}
    non_null_count = 0
    sentinel_counts: dict[Any, int] = {}
    sentinel_comparison_keys: dict[Any, Any] = {}
    for value in series:
        key = _comparison_key(value)
        if key is None:
            continue
        non_null_count += 1
        sentinel_key = _sentinel_candidate_key(value, column)
        if sentinel_key is None:
            if key in values:
                duplicate_counts[key] = duplicate_counts.get(key, 1) + 1
            else:
                values.add(key)
        else:
            sentinel_counts[sentinel_key] = sentinel_counts.get(sentinel_key, 0) + 1
            sentinel_comparison_keys[sentinel_key] = key
    soft_null_values, soft_null_count, soft_null_share = _sentinel_detection(
        column,
        sentinel_counts,
        len(values),
        non_null_count - sum(sentinel_counts.values()),
        non_null_count,
        config,
    )
    if not soft_null_values:
        values.update(sentinel_comparison_keys.values())
        for sentinel_key, comparison_key in sentinel_comparison_keys.items():
            count = sentinel_counts[sentinel_key]
            if count > 1:
                duplicate_counts[comparison_key] = count
            elif count == 1:
                duplicate_counts.pop(comparison_key, None)
    else:
        excluded_sentinel_keys = {
            sentinel_comparison_keys[sentinel_key]
            for sentinel_key in soft_null_values
        }
        for key in excluded_sentinel_keys:
            duplicate_counts.pop(key, None)
    exact_values = frozenset(values)
    if needs_hashed_values:
        hashed_values, sampled_value_counts = _sampled_hash_frequencies(
            exact_values,
            duplicate_counts,
            target_sample_distinct_values,
        )
    else:
        hashed_values = frozenset()
        sampled_value_counts = {}
    return _ValueMeasurement(
        mode="exact",
        distinct_count=len(exact_values),
        non_null_count=non_null_count,
        exact_values=exact_values,
        hashed_values=hashed_values,
        sample_size=len(exact_values),
        sampling_fraction=1.0,
        soft_null_values=soft_null_values,
        soft_null_count=soft_null_count,
        soft_null_share=soft_null_share,
        soft_null_detection_applied=bool(soft_null_values),
        duplicate_counts=duplicate_counts,
        sampled_value_counts=sampled_value_counts,
    )


def _build_approximate_measurement(
    column: _ColumnCandidate,
    series: pd.Series,
    profiled_distinct_count: int,
    target_sample_distinct_values: int,
    config: RelationshipConfig,
) -> _ValueMeasurement:
    """Scan a very large column once and keep only a bounded hash sample.

    No unbounded Python set of raw values is ever built: a value's
    comparison key is hashed with a stable 128-bit digest and only the
    target number of smallest hashes is retained. This is deterministic
    hash-ranked evidence, not a prefix and not a row-level random sample.
    """
    hashed: list[tuple[int, int]] = []
    non_null_count = 0
    sentinel_counts: dict[Any, int] = {}
    sentinel_comparison_keys: dict[Any, Any] = {}
    for value in series:
        key = _comparison_key(value)
        if key is None:
            continue
        non_null_count += 1
        sentinel_key = _sentinel_candidate_key(value, column)
        if sentinel_key is None:
            _push_bounded_hash(hashed, _stable_hash(key), target_sample_distinct_values)
        else:
            sentinel_counts[sentinel_key] = sentinel_counts.get(sentinel_key, 0) + 1
            sentinel_comparison_keys[sentinel_key] = key
    soft_null_values, soft_null_count, soft_null_share = _sentinel_detection(
        column,
        sentinel_counts,
        max(profiled_distinct_count - len(sentinel_counts), 0),
        non_null_count - sum(sentinel_counts.values()),
        non_null_count,
        config,
    )
    if not soft_null_values:
        for key in sentinel_comparison_keys.values():
            _push_bounded_hash(hashed, _stable_hash(key), target_sample_distinct_values)
    hashed_values = frozenset(value for _, value in hashed)
    sampled_value_counts: dict[int, int] = {}
    if hashed_values:
        for value in series:
            key = _comparison_key(value)
            if key is None:
                continue
            sentinel_key = _sentinel_candidate_key(value, column)
            if soft_null_values and sentinel_key in soft_null_values:
                continue
            hashed_key = _stable_hash(key)
            if hashed_key in hashed_values:
                sampled_value_counts[hashed_key] = (
                    sampled_value_counts.get(hashed_key, 0) + 1
                )
    effective_distinct_count = max(profiled_distinct_count - len(soft_null_values), 0)
    sampling_fraction = min(1.0, target_sample_distinct_values / max(effective_distinct_count, 1))
    return _ValueMeasurement(
        mode="approximate",
        distinct_count=effective_distinct_count,
        non_null_count=non_null_count,
        exact_values=None,
        hashed_values=hashed_values,
        sample_size=len(hashed_values),
        sampling_fraction=sampling_fraction,
        soft_null_values=soft_null_values,
        soft_null_count=soft_null_count,
        soft_null_share=soft_null_share,
        soft_null_detection_applied=bool(soft_null_values),
        sampled_value_counts=sampled_value_counts,
    )


def _build_exact_bridge_measurement(
    column: _ColumnCandidate,
    series: pd.Series,
    target_sample_distinct_values: int,
    needs_hashed_values: bool,
    config: RelationshipConfig,
) -> _ValueMeasurement:
    values: set[Any] = set()
    duplicate_counts: dict[Any, int] = {}
    non_null_count = 0
    sentinel_counts: dict[Any, int] = {}
    sentinel_keys: dict[Any, Any] = {}
    for value in series:
        key = _numeric_text_bridge_key(value)
        if key is None:
            continue
        non_null_count += 1
        sentinel_key = _sentinel_candidate_key(value, column)
        if sentinel_key is None:
            if key in values:
                duplicate_counts[key] = duplicate_counts.get(key, 1) + 1
            else:
                values.add(key)
        else:
            sentinel_counts[sentinel_key] = sentinel_counts.get(sentinel_key, 0) + 1
            sentinel_keys[sentinel_key] = key
    soft_null_values, soft_null_count, soft_null_share = _sentinel_detection(
        column,
        sentinel_counts,
        len(values),
        non_null_count - sum(sentinel_counts.values()),
        non_null_count,
        config,
    )
    if not soft_null_values:
        values.update(sentinel_keys.values())
        for sentinel_key, comparison_key in sentinel_keys.items():
            count = sentinel_counts[sentinel_key]
            if count > 1:
                duplicate_counts[comparison_key] = count
            elif count == 1:
                duplicate_counts.pop(comparison_key, None)
    else:
        excluded_sentinel_keys = {
            sentinel_keys[sentinel_key]
            for sentinel_key in soft_null_values
        }
        for key in excluded_sentinel_keys:
            duplicate_counts.pop(key, None)
    exact_values = frozenset(values)
    if needs_hashed_values:
        hashed_values, sampled_value_counts = _sampled_hash_frequencies(
            exact_values,
            duplicate_counts,
            target_sample_distinct_values,
        )
    else:
        hashed_values = frozenset()
        sampled_value_counts = {}
    return _ValueMeasurement(
        mode="exact",
        distinct_count=len(exact_values),
        non_null_count=non_null_count,
        exact_values=exact_values,
        hashed_values=hashed_values,
        sample_size=len(exact_values),
        sampling_fraction=1.0,
        soft_null_values=soft_null_values,
        soft_null_count=soft_null_count,
        soft_null_share=soft_null_share,
        soft_null_detection_applied=bool(soft_null_values),
        duplicate_counts=duplicate_counts,
        sampled_value_counts=sampled_value_counts,
    )


def _build_approximate_bridge_measurement(
    column: _ColumnCandidate,
    series: pd.Series,
    profiled_distinct_count: int,
    target_sample_distinct_values: int,
    config: RelationshipConfig,
) -> _ValueMeasurement:
    hashed: list[tuple[int, int]] = []
    non_null_count = 0
    sentinel_counts: dict[Any, int] = {}
    sentinel_keys: dict[Any, Any] = {}
    for value in series:
        key = _numeric_text_bridge_key(value)
        if key is None:
            continue
        non_null_count += 1
        sentinel_key = _sentinel_candidate_key(value, column)
        if sentinel_key is None:
            _push_bounded_hash(hashed, _stable_hash(key), target_sample_distinct_values)
        else:
            sentinel_counts[sentinel_key] = sentinel_counts.get(sentinel_key, 0) + 1
            sentinel_keys[sentinel_key] = key
    soft_null_values, soft_null_count, soft_null_share = _sentinel_detection(
        column,
        sentinel_counts,
        max(profiled_distinct_count - len(sentinel_counts), 0),
        non_null_count - sum(sentinel_counts.values()),
        non_null_count,
        config,
    )
    if not soft_null_values:
        for key in sentinel_keys.values():
            _push_bounded_hash(hashed, _stable_hash(key), target_sample_distinct_values)
    hashed_values = frozenset(value for _, value in hashed)
    sampled_value_counts: dict[int, int] = {}
    if hashed_values:
        for value in series:
            key = _numeric_text_bridge_key(value)
            if key is None:
                continue
            sentinel_key = _sentinel_candidate_key(value, column)
            if soft_null_values and sentinel_key in soft_null_values:
                continue
            hashed_key = _stable_hash(key)
            if hashed_key in hashed_values:
                sampled_value_counts[hashed_key] = (
                    sampled_value_counts.get(hashed_key, 0) + 1
                )
    effective_distinct_count = max(profiled_distinct_count - len(soft_null_values), 0)
    sampling_fraction = min(1.0, target_sample_distinct_values / max(effective_distinct_count, 1))
    return _ValueMeasurement(
        mode="approximate",
        distinct_count=effective_distinct_count,
        non_null_count=non_null_count,
        exact_values=None,
        hashed_values=hashed_values,
        sample_size=len(hashed_values),
        sampling_fraction=sampling_fraction,
        soft_null_values=soft_null_values,
        soft_null_count=soft_null_count,
        soft_null_share=soft_null_share,
        soft_null_detection_applied=bool(soft_null_values),
        sampled_value_counts=sampled_value_counts,
    )


def _push_bounded_hash(heap: list[tuple[int, int]], hashed_key: int, limit: int) -> None:
    """Keep only the ``limit`` smallest hashes using O(limit) storage."""
    entry = (-hashed_key, hashed_key)
    if len(heap) < limit:
        heapq.heappush(heap, entry)
    elif hashed_key < -heap[0][0]:
        heapq.heapreplace(heap, entry)


def _bounded_hash_selection(keys: Iterable[Any], limit: int) -> frozenset[int]:
    """Select the N smallest stable hashes without retaining all candidates."""
    heap: list[tuple[int, int]] = []
    for key in keys:
        _push_bounded_hash(heap, _stable_hash(key), limit)
    return frozenset(value for _, value in heap)


def _composite_key(values: Sequence[Any]) -> tuple[Any, ...] | None:
    """Build a tuple comparison key, rejecting rows with any invalid part."""
    keys = tuple(_comparison_key(value) for value in values)
    if any(key is None for key in keys):
        return None
    return keys


def _kmv_distinct_estimate(hashes: frozenset[int], minimum: int) -> int:
    """Estimate cardinality from the largest retained KMV hash."""
    if not hashes:
        return 0
    if len(hashes) == 1:
        return max(minimum, 1)
    rank = max(hashes) / _HASH_SPACE
    if rank <= 0:
        return max(minimum, len(hashes))
    estimate = round((len(hashes) - 1) / rank)
    return max(minimum, len(hashes), estimate)


def _build_composite_measurement(
    dataframe: pd.DataFrame,
    positions: tuple[int, int],
    config: RelationshipConfig,
    needs_hashed_values: bool,
) -> _ValueMeasurement:
    """Measure a two-column tuple key with exact or bounded evidence."""
    exact_values: set[Any] = set()
    duplicate_counts: dict[Any, int] = {}
    hashed_heap: list[tuple[int, int]] = []
    non_null_count = 0
    approximate = False
    for row in dataframe.iloc[:, list(positions)].itertuples(index=False, name=None):
        key = _composite_key(row)
        if key is None:
            continue
        non_null_count += 1
        if not approximate:
            if key in exact_values:
                duplicate_counts[key] = duplicate_counts.get(key, 1) + 1
            else:
                exact_values.add(key)
            if len(exact_values) > config.maximum_exact_distinct_values:
                approximate = True
                exact_values.clear()
                duplicate_counts.clear()
        hashed_key = _stable_hash(key)
        _push_bounded_hash(hashed_heap, hashed_key, config.target_sample_distinct_values)

    hashed_values = frozenset(value for _, value in hashed_heap)
    if approximate:
        distinct_count = _kmv_distinct_estimate(hashed_values, len(hashed_values))
        sampling_fraction = min(1.0, config.target_sample_distinct_values / max(distinct_count, 1))
        sampled_value_counts: dict[int, int] = {}
        if hashed_values:
            for row in dataframe.iloc[:, list(positions)].itertuples(
                index=False,
                name=None,
            ):
                key = _composite_key(row)
                if key is None:
                    continue
                hashed_key = _stable_hash(key)
                if hashed_key in hashed_values:
                    sampled_value_counts[hashed_key] = (
                        sampled_value_counts.get(hashed_key, 0) + 1
                    )
        return _ValueMeasurement(
            mode="approximate",
            distinct_count=distinct_count,
            non_null_count=non_null_count,
            exact_values=None,
            hashed_values=hashed_values,
            sample_size=len(hashed_values),
            sampling_fraction=sampling_fraction,
            distinct_count_estimate=True,
            sampled_value_counts=sampled_value_counts,
        )

    exact = frozenset(exact_values)
    if needs_hashed_values:
        hashed_values, sampled_value_counts = _sampled_hash_frequencies(
            exact,
            duplicate_counts,
            config.target_sample_distinct_values,
        )
    else:
        hashed_values = frozenset()
        sampled_value_counts = {}
    return _ValueMeasurement(
        mode="exact",
        distinct_count=len(exact),
        non_null_count=non_null_count,
        exact_values=exact,
        hashed_values=hashed_values,
        sample_size=len(exact),
        sampling_fraction=1.0,
        duplicate_counts=duplicate_counts,
        sampled_value_counts=sampled_value_counts,
    )


def _prebuild_approximate_cache(
    columns: Sequence[_ColumnCandidate],
    tables: Mapping[str, pd.DataFrame],
    config: RelationshipConfig,
) -> dict[tuple[str, int], _ValueMeasurement]:
    """Build one shared bounded hash representation for an inference run.

    Each column is scanned once into its own bounded local top-N heap. Pair
    measurement derives the shared top-N universe from the two cached local
    heaps, so unrelated columns cannot affect overlap evidence.
    """
    cache: dict[tuple[str, int], _ValueMeasurement] = {}
    for column in columns:
        series = tables[column.table_name].iloc[:, column.position]
        if column.unique_count > config.maximum_exact_distinct_values:
            measurement = _build_approximate_measurement(
                column,
                series,
                column.unique_count,
                config.target_sample_distinct_values,
                config,
            )
        else:
            measurement = _build_exact_measurement(
                column,
                series,
                config.target_sample_distinct_values,
                True,
                config,
            )
        cache[(column.table_name, column.position)] = measurement

    return cache


def _composite_candidates(
    inventory: Sequence[_ColumnCandidate],
    config: RelationshipConfig,
) -> list[_CompositeCandidate]:
    """Build blocked, two-edge mappings between distinct tables."""
    eligible = [column for column in inventory if _is_eligible(column, config)]
    by_table: dict[str, list[_ColumnCandidate]] = {}
    for column in eligible:
        by_table.setdefault(column.table_name, []).append(column)
    candidates: dict[tuple[str, tuple[int, int], str, tuple[int, int]], _CompositeCandidate] = {}
    table_names = sorted(by_table)
    for table_index, left_table in enumerate(table_names):
        for right_table in table_names[table_index + 1 :]:
            edges: list[tuple[_ColumnCandidate, _ColumnCandidate, float, float]] = []
            for left in by_table[left_table]:
                for right in by_table[right_table]:
                    type_score = _type_compatibility(left, right)
                    name_score = _name_similarity(left.column_name, right.column_name)
                    if type_score == 0:
                        continue
                    if name_score < config.minimum_composite_column_similarity and not (
                        _has_identifier_name(left) or _has_identifier_name(right)
                    ):
                        continue
                    edges.append((left, right, name_score, type_score))
            for first_index, first in enumerate(edges):
                for second in edges[first_index + 1 :]:
                    left_columns = (first[0], second[0])
                    right_columns = (first[1], second[1])
                    if len({column.position for column in left_columns}) != 2:
                        continue
                    if len({column.position for column in right_columns}) != 2:
                        continue
                    name_similarity = (first[2] + second[2]) / 2
                    if name_similarity < config.minimum_composite_group_similarity:
                        continue
                    ordered = sorted(
                        zip(left_columns, right_columns),
                        key=lambda pair: (pair[0].position, pair[1].position),
                    )
                    ordered_left = tuple(pair[0] for pair in ordered)
                    ordered_right = tuple(pair[1] for pair in ordered)
                    signature = (
                        left_table,
                        tuple(column.position for column in ordered_left),
                        right_table,
                        tuple(column.position for column in ordered_right),
                    )
                    candidates[signature] = _CompositeCandidate(
                        parent_columns=(ordered_left[0], ordered_left[1]),
                        child_columns=(ordered_right[0], ordered_right[1]),
                        name_similarity=name_similarity,
                        type_compatibility=(first[3] + second[3]) / 2,
                    )
    return sorted(
        candidates.values(),
        key=lambda candidate: (
            candidate.parent_columns[0].table_name,
            tuple(column.position for column in candidate.parent_columns),
            candidate.child_columns[0].table_name,
            tuple(column.position for column in candidate.child_columns),
        ),
    )


def _composite_group_score(
    group: _CompositeGroup,
    measurement: _ValueMeasurement,
) -> tuple[Any, ...]:
    identifier_count = sum(_has_identifier_name(column) for column in group.columns)
    affinity_count = sum(_table_column_affinity(column) for column in group.columns)
    uniqueness = measurement.distinct_count / measurement.non_null_count if measurement.non_null_count else 0.0
    return (
        identifier_count,
        affinity_count,
        uniqueness,
        measurement.distinct_count,
        -measurement.non_null_count + measurement.distinct_count,
        group.table_name,
    )


def _choose_composite_direction(
    left: _CompositeGroup,
    right: _CompositeGroup,
    left_measurement: _ValueMeasurement,
    right_measurement: _ValueMeasurement,
) -> tuple[_CompositeGroup, _CompositeGroup, _ValueMeasurement, _ValueMeasurement]:
    if _composite_group_score(left, left_measurement) >= _composite_group_score(right, right_measurement):
        return left, right, left_measurement, right_measurement
    return right, left, right_measurement, left_measurement


def _is_shared_composite_domain(
    parent: _CompositeGroup,
    child: _CompositeGroup,
    measurement: Mapping[str, Any],
    name_similarity: float,
) -> bool:
    parent_uniqueness = measurement.get("parent_uniqueness", 0.0)
    child_uniqueness = measurement.get("child_uniqueness", 0.0)
    if max(parent_uniqueness, child_uniqueness) >= 0.5:
        return False
    if any(_has_identifier_name(column) for column in (*parent.columns, *child.columns)):
        return False
    max_distinct = max(measurement["parent_distinct_count"], measurement["child_distinct_count"])
    minimum_distinct = min(measurement["parent_distinct_count"], measurement["child_distinct_count"])
    overlap_ratio = measurement["overlap_count"] / minimum_distinct if minimum_distinct else 0.0
    return max_distinct <= 50 and overlap_ratio >= 0.5 and name_similarity < 0.95


def _composite_relationship_type(
    parent_measurement: _ValueMeasurement,
    child_measurement: _ValueMeasurement,
) -> str:
    parent_uniqueness = (
        parent_measurement.distinct_count / parent_measurement.non_null_count
        if parent_measurement.non_null_count
        else 0.0
    )
    child_uniqueness = (
        child_measurement.distinct_count / child_measurement.non_null_count
        if child_measurement.non_null_count
        else 0.0
    )
    if parent_uniqueness >= 0.98 and child_uniqueness >= 0.98:
        return "one_to_one"
    return "one_to_many"


def _evaluate_composite_candidate(
    candidate: _CompositeCandidate,
    tables: Mapping[str, pd.DataFrame],
    config: RelationshipConfig,
    measurement_cache: dict[tuple[str, tuple[int, int]], _ValueMeasurement],
) -> dict[str, Any] | None:
    groups = (
        _CompositeGroup(candidate.parent_columns[0].table_name, candidate.parent_columns),
        _CompositeGroup(candidate.child_columns[0].table_name, candidate.child_columns),
    )
    measurements: list[_ValueMeasurement] = []
    for group in groups:
        key = (group.table_name, tuple(column.position for column in group.columns))
        if key not in measurement_cache:
            measurement_cache[key] = _build_composite_measurement(
                tables[group.table_name],
                key[1],
                config,
                needs_hashed_values=True,
            )
        measurements.append(measurement_cache[key])
    parent, child, parent_values, child_values = _choose_composite_direction(
        groups[0], groups[1], measurements[0], measurements[1]
    )
    measurement = _measurement(parent_values, child_values, config)
    measurement["distinct_count_estimate"] = (
        parent_values.distinct_count_estimate or child_values.distinct_count_estimate
    )
    measurement["parent_distinct_count_estimate"] = parent_values.distinct_count_estimate
    measurement["child_distinct_count_estimate"] = child_values.distinct_count_estimate
    if measurement["overlap_count"] < config.minimum_overlap_count:
        return None
    parent_uniqueness = (
        parent_values.distinct_count / parent_values.non_null_count if parent_values.non_null_count else 0.0
    )
    child_uniqueness = (
        child_values.distinct_count / child_values.non_null_count if child_values.non_null_count else 0.0
    )
    parent_row_count = len(tables[parent.table_name])
    parent_candidate_key = (
        parent_values.mode == "exact"
        and parent_values.non_null_count == parent_row_count
        and parent_values.distinct_count == parent_row_count
    )
    measurement["parent_uniqueness"] = max(0.0, min(1.0, parent_uniqueness))
    measurement["child_uniqueness"] = max(0.0, min(1.0, child_uniqueness))
    if _is_shared_composite_domain(parent, child, measurement, candidate.name_similarity):
        return None
    child_cardinality = min(
        1.0,
        child_values.distinct_count / parent_values.distinct_count if parent_values.distinct_count else 0.0,
    )
    score_parts = {
        "name_similarity": candidate.name_similarity,
        "type_compatibility": candidate.type_compatibility,
        "parent_uniqueness": measurement["parent_uniqueness"],
        "child_cardinality": child_cardinality,
        "child_coverage": measurement["child_coverage"],
        "parent_coverage": measurement["parent_coverage"],
    }
    confidence = sum(config.weights[name] * value for name, value in score_parts.items()) / sum(config.weights.values())
    if confidence < config.minimum_score:
        return None
    exact_measurement = measurement["measurement_mode"] == "exact"
    if (
        not parent_candidate_key
        or candidate.name_similarity < config.minimum_composite_group_similarity
        or measurement["child_coverage"] < config.minimum_likely_child_coverage
    ):
        confidence = min(
            confidence,
            max(
                0.0,
                config.medium_confidence - _CONFIDENCE_SCORE_PRECISION,
            ),
        )
        confidence_level = "low"
        classification = "possible"
    elif (
        not exact_measurement
        or measurement["child_coverage"]
        < config.minimum_confirmed_child_coverage
    ):
        confidence = min(
            confidence,
            max(
                0.0,
                config.high_confidence - _CONFIDENCE_SCORE_PRECISION,
            ),
        )
        confidence_level = _confidence_level(confidence, config)
        classification = "possible" if confidence_level == "low" else "likely"
    else:
        confidence_level = _confidence_level(confidence, config)
        classification = {
            "high": "confirmed",
            "medium": "likely",
            "low": "possible",
        }[confidence_level]
    original_pairs = list(zip(candidate.parent_columns, candidate.child_columns))
    if parent.table_name == candidate.parent_columns[0].table_name:
        ordered_pairs = original_pairs
    else:
        ordered_pairs = [(child_column, parent_column) for parent_column, child_column in original_pairs]
    ordered_pairs.sort(key=lambda pair: pair[0].position)
    return {
        "parent_table": parent.table_name,
        "parent_columns": [_output_value(parent_column.column_name) for parent_column, _ in ordered_pairs],
        "child_table": child.table_name,
        "child_columns": [_output_value(child_column.column_name) for _, child_column in ordered_pairs],
        "relationship_type": _composite_relationship_type(parent_values, child_values),
        "relationship_kind": "composite",
        "confidence": round(float(confidence), 6),
        "confidence_level": confidence_level,
        "evidence": {
            "classification": classification,
            "composite_name_similarity": round(candidate.name_similarity, 6),
            "composite_type_compatibility": round(candidate.type_compatibility, 6),
            "parent_candidate_key": parent_candidate_key,
            "parent_uniqueness": measurement["parent_uniqueness"],
            "child_uniqueness": measurement["child_uniqueness"],
            "column_mapping": [
                {
                    "parent_column": _output_value(parent_column.column_name),
                    "child_column": _output_value(child_column.column_name),
                    "name_similarity": round(_name_similarity(parent_column.column_name, child_column.column_name), 6),
                    "type_compatibility": _type_compatibility(parent_column, child_column),
                }
                for parent_column, child_column in ordered_pairs
            ],
            "score_components": {name: round(value, 6) for name, value in score_parts.items()},
        },
        "measurement": measurement,
    }


def _infer_composite_relationships(
    inventory: Sequence[_ColumnCandidate],
    tables: Mapping[str, pd.DataFrame],
    config: RelationshipConfig,
) -> list[dict[str, Any]]:
    candidates = _composite_candidates(inventory, config)
    cache: dict[tuple[str, tuple[int, int]], _ValueMeasurement] = {}
    relationships = [
        relationship
        for candidate in candidates
        if (relationship := _evaluate_composite_candidate(candidate, tables, config, cache)) is not None
    ]
    relationships.sort(
        key=lambda relationship: (
            relationship["parent_table"],
            tuple(relationship["parent_columns"]),
            relationship["child_table"],
            tuple(relationship["child_columns"]),
        )
    )
    return relationships


def _get_or_build_measurement(
    column: _ColumnCandidate,
    tables: Mapping[str, pd.DataFrame],
    config: RelationshipConfig,
    target_sample_distinct_values: int,
    needs_hashed_values: bool,
    cache: dict[tuple[str, int], _ValueMeasurement],
) -> _ValueMeasurement:
    """Build (or reuse) the bounded value measurement for one column.

    The cache is keyed by ``(table_name, position)`` and lives only for the
    duration of a single ``infer_relationships`` call (the caller creates a
    fresh dict per call and discards it afterward), so a column visited by
    several candidate pairs is scanned only once.
    """
    cache_key = (column.table_name, column.position)
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    series = tables[column.table_name].iloc[:, column.position]
    if column.unique_count > config.maximum_exact_distinct_values:
        measurement = _build_approximate_measurement(
            column,
            series,
            column.unique_count,
            target_sample_distinct_values,
            config,
        )
    else:
        measurement = _build_exact_measurement(
            column,
            series,
            target_sample_distinct_values,
            needs_hashed_values,
            config,
        )
    cache[cache_key] = measurement
    return measurement


def _get_or_build_bridge_measurement(
    column: _ColumnCandidate,
    tables: Mapping[str, pd.DataFrame],
    config: RelationshipConfig,
    needs_hashed_values: bool,
    cache: dict[tuple[str, int], _ValueMeasurement],
) -> _ValueMeasurement:
    cache_key = (column.table_name, column.position)
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    series = tables[column.table_name].iloc[:, column.position]
    if column.unique_count > config.maximum_exact_distinct_values:
        measurement = _build_approximate_bridge_measurement(
            column,
            series,
            column.unique_count,
            config.target_sample_distinct_values,
            config,
        )
    else:
        measurement = _build_exact_bridge_measurement(
            column,
            series,
            config.target_sample_distinct_values,
            needs_hashed_values,
            config,
        )
    cache[cache_key] = measurement
    return measurement


def _maximum_possible_relationship_score(
    left: _ColumnCandidate,
    right: _ColumnCandidate,
    name_score: float,
    type_score: float,
    config: RelationshipConfig,
) -> float:
    """Return a metadata-only upper bound for the final relationship score."""
    score_upper_bound = {
        "name_similarity": name_score,
        "type_compatibility": type_score,
        "parent_uniqueness": max(left.uniqueness_ratio or 0.0, right.uniqueness_ratio or 0.0),
        "child_cardinality": 1.0,
        "child_coverage": 1.0,
        "parent_coverage": 1.0,
    }
    total_weight = sum(config.weights.values())
    return sum(config.weights[name] * value for name, value in score_upper_bound.items()) / total_weight


def _candidate_block_keys(
    column: _ColumnCandidate,
    config: RelationshipConfig,
    text_cache: Mapping[tuple[str, int], bool] | None,
    numeric_text_cache: Mapping[tuple[str, int], bool] | None,
) -> tuple[tuple[str, str], ...]:
    """Return conservative metadata-only blocks for one scalar column."""
    normalized_name = normalize_column_name(column.column_name)
    tokens = tuple(
        sorted(
            token
            for token in normalized_name.split("_")
            if token and token not in _IDENTIFIER_WORDS and len(token) >= 3
        )
    )
    blocks: set[tuple[str, str]] = set()
    if tokens:
        blocks.update(("token", token) for token in tokens)

    identifier_like = _has_identifier_name(column)
    text_identifier_like = bool(
        text_cache and text_cache.get((column.table_name, column.position), False)
    )
    bridge_text_like = bool(
        numeric_text_cache
        and numeric_text_cache.get((column.table_name, column.position), False)
    )
    if identifier_like or text_identifier_like or bridge_text_like:
        blocks.add(("identifier", "key"))

    # Retain a conservative fallback for key-shaped metadata whose names do
    # not share an entity token. This is metadata-only and never requires a
    # value scan or a uniqueness threshold to enter the index.
    if column.unique_count >= config.minimum_distinct_values and (
        identifier_like
        or text_identifier_like
        or bridge_text_like
        or bool(column.identifier_evidence.get("non_null_values_are_unique", False))
    ):
        blocks.add(("cardinality", column.logical_type))

    return tuple(sorted(blocks))


def _blocked_candidate_pairs(
    eligible: Sequence[_ColumnCandidate],
    config: RelationshipConfig,
    text_cache: Mapping[tuple[str, int], bool] | None,
    numeric_text_cache: Mapping[tuple[str, int], bool] | None,
) -> list[tuple[_ColumnCandidate, _ColumnCandidate]]:
    """Generate a deterministic union of cross-table pairs from metadata blocks."""
    block_index: dict[tuple[str, str], list[_ColumnCandidate]] = {}
    for column in eligible:
        for block in _candidate_block_keys(column, config, text_cache, numeric_text_cache):
            block_index.setdefault(block, []).append(column)

    pair_index: dict[tuple[tuple[str, int], tuple[str, int]], tuple[_ColumnCandidate, _ColumnCandidate]] = {}
    for block in sorted(block_index):
        columns = sorted(block_index[block], key=lambda item: (item.table_name, item.position, str(item.column_name)))
        for index, left in enumerate(columns):
            for right in columns[index + 1 :]:
                if left.table_name == right.table_name:
                    continue
                ordered = sorted(
                    (left, right),
                    key=lambda item: (item.table_name, item.position, str(item.column_name)),
                )
                pair_key = (
                    (ordered[0].table_name, ordered[0].position),
                    (ordered[1].table_name, ordered[1].position),
                )
                pair_index[pair_key] = (ordered[0], ordered[1])
    return [pair_index[key] for key in sorted(pair_index)]


def _candidate_pairs(
    inventory: list[_ColumnCandidate],
    config: RelationshipConfig,
    text_cache: Mapping[tuple[str, int], bool] | None = None,
    numeric_text_cache: Mapping[tuple[str, int], bool] | None = None,
) -> list[tuple[_ColumnCandidate, _ColumnCandidate, float, float]]:
    pairs: list[tuple[_ColumnCandidate, _ColumnCandidate, float, float]] = []
    eligible = [
        column
        for column in inventory
        if _is_relationship_eligible(column, config, text_cache)
        or bool(numeric_text_cache and numeric_text_cache.get((column.table_name, column.position), False))
    ]
    if config.enable_candidate_blocking:
        possible_pairs = _blocked_candidate_pairs(eligible, config, text_cache, numeric_text_cache)
    else:
        possible_pairs = [
            (left, right)
            for index, left in enumerate(eligible)
            for right in eligible[index + 1 :]
            if left.table_name != right.table_name
        ]
    for left, right in possible_pairs:
            type_score = _type_compatibility(
                left,
                right,
                config=config,
                text_cache=text_cache,
                numeric_text_cache=numeric_text_cache,
            )
            if type_score == 0:
                continue
            name_score = _name_similarity(left.column_name, right.column_name)
            if {left.logical_type, right.logical_type} == {"numeric", "text"}:
                if name_score < config.minimum_name_similarity or not (
                    _has_identifier_name(left) and _has_identifier_name(right)
                ):
                    continue
            if _maximum_possible_relationship_score(left, right, name_score, type_score, config) < config.minimum_score:
                continue
            combined_distinct = max(left.unique_count, right.unique_count)
            max_row_count = max(left.row_count, right.row_count)
            if combined_distinct < config.minimum_key_cardinality and max_row_count < config.minimum_key_cardinality:
                continue
            pairs.append((left, right, name_score, type_score))
    return pairs


def _self_referential_candidates(
    inventory: Sequence[_ColumnCandidate],
    config: RelationshipConfig,
    text_cache: Mapping[tuple[str, int], bool] | None = None,
) -> list[tuple[_ColumnCandidate, _ColumnCandidate, float, float]]:
    """Generate one conservative unordered candidate per same-table pair."""
    by_table: dict[str, list[_ColumnCandidate]] = {}
    for column in inventory:
        if _is_relationship_eligible(column, config, text_cache):
            by_table.setdefault(column.table_name, []).append(column)

    candidates: list[tuple[_ColumnCandidate, _ColumnCandidate, float, float]] = []
    for table_name in sorted(by_table):
        columns = sorted(by_table[table_name], key=lambda column: (column.position, str(column.column_name)))
        for index, left in enumerate(columns):
            for right in columns[index + 1 :]:
                type_score = _type_compatibility(left, right, config=config, text_cache=text_cache)
                if type_score == 0:
                    continue
                name_score = _name_similarity(left.column_name, right.column_name)
                key_like = _has_identifier_name(left) or _has_identifier_name(right)
                strong_parent_evidence = max(left.uniqueness_ratio or 0.0, right.uniqueness_ratio or 0.0) >= config.minimum_parent_uniqueness
                useful_name_evidence = name_score >= config.minimum_name_similarity
                if not key_like and not (strong_parent_evidence and useful_name_evidence):
                    continue
                if not _passes_self_reference_semantic_gate(left, right, name_score, config):
                    continue
                candidates.append((left, right, name_score, type_score))
    return candidates


def _passes_self_reference_semantic_gate(
    left: _ColumnCandidate,
    right: _ColumnCandidate,
    name_score: float,
    config: RelationshipConfig,
) -> bool:
    """Reject same-table overlap that lacks a plausible reference role."""
    likely_parent, likely_child = (
        (left, right)
        if _direction_score(left) >= _direction_score(right)
        else (right, left)
    )
    parent_uniqueness = likely_parent.uniqueness_ratio or 0.0
    child_uniqueness = likely_child.uniqueness_ratio or 0.0
    child_is_low_cardinality = child_uniqueness < 0.5
    both_are_low_cardinality = parent_uniqueness < 0.5 and child_uniqueness < 0.5
    hierarchy_name = _has_hierarchical_reference_name(likely_child)

    if both_are_low_cardinality:
        return hierarchy_name
    if child_is_low_cardinality and not hierarchy_name:
        return False
    if not hierarchy_name and name_score < config.minimum_name_similarity:
        return False
    return True


def _infer_self_referential_relationships(
    inventory: Sequence[_ColumnCandidate],
    tables: Mapping[str, pd.DataFrame],
    config: RelationshipConfig,
    measurement_cache: dict[tuple[str, int], _ValueMeasurement],
    text_cache: Mapping[tuple[str, int], bool] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate isolated same-table candidates using the unary evidence path."""
    relationships: list[dict[str, Any]] = []
    for left, right, name_score, type_score in _self_referential_candidates(inventory, config, text_cache):
        relationship = _evaluate_pair(
            left,
            right,
            name_score,
            type_score,
            tables,
            config,
            config.target_sample_distinct_values,
            any(
                column.unique_count > config.maximum_exact_distinct_values
                for column in inventory
                if _is_eligible(column, config)
            ),
            measurement_cache,
        )
        if relationship is not None and relationship["confidence_level"] != "low":
            relationship["relationship_kind"] = "self_referential"
            relationships.append(relationship)
    relationships.sort(
        key=lambda relationship: (
            relationship["parent_table"],
            tuple(str(column) for column in relationship["parent_columns"]),
            tuple(str(column) for column in relationship["child_columns"]),
        )
    )
    return relationships


def _table_column_affinity(column: _ColumnCandidate) -> bool:
    """Return True if the column's entity tokens also appear in its table name.

    For example, ``customer_id`` in table ``olist_customers_dataset`` matches
    because "customer" (singular stem from the column name) is contained in
    the table name.  This is evidence that the table *defines* the entity
    referenced by the column, making it the parent side.

    The match intentionally uses substring containment on the table name so
    that plural forms, prefixes, and dataset suffixes do not defeat it.
    """
    col_normalized = normalize_column_name(column.column_name)
    col_tokens = set(col_normalized.split("_")) - _IDENTIFIER_WORDS
    if not col_tokens:
        return False
    table_normalized = normalize_column_name(column.table_name)
    # Check if any non-identifier token from the column name appears as a
    # substring of the table name.  Substring matching handles plurals
    # (e.g. "customer" ⊂ "customers") without needing a stemmer.
    for token in col_tokens:
        if len(token) >= 3 and token in table_normalized:
            return True
    return False


def _direction_score(column: _ColumnCandidate) -> tuple:
    """Build an ordered tuple of evidence for parent candidacy.

    The order of elements encodes the priority of evidence:
    1. Identifier naming evidence (strongest semantic signal)
    2. Table-column name affinity (entity definition signal)
    3. Profiler-confirmed all-values-unique flag
    4. Uniqueness ratio
    5. Unique count (proxy for key cardinality)
    6. Fewer missing values preferred
    7. Deterministic tie-breaking on table/column name
    """
    has_id_name = _has_identifier_name(column)
    table_affinity = _table_column_affinity(column)
    all_unique = bool(column.identifier_evidence.get("non_null_values_are_unique", False))
    complete_candidate_key = (
        column.row_count > 0
        and column.missing_count == 0
        and column.unique_count == column.row_count
        and all_unique
    )
    uniqueness = column.uniqueness_ratio or 0.0
    return (
        complete_candidate_key,
        has_id_name,
        table_affinity,
        all_unique,
        uniqueness,
        column.unique_count,
        -column.missing_count,
        str(column.table_name),
        str(column.column_name),
    )


def _choose_direction(left: _ColumnCandidate, right: _ColumnCandidate) -> tuple[_ColumnCandidate, _ColumnCandidate]:
    left_score = _direction_score(left)
    right_score = _direction_score(right)
    if left_score >= right_score:
        return left, right
    return right, left


def _entity_tokens(name: Any) -> set[str]:
    tokens = set(normalize_column_name(name).split("_"))
    return tokens - _IDENTIFIER_WORDS - {
        "number",
        "no",
        "ref",
        "reference",
        "sku",
    }


def _entity_token_forms(token: str) -> set[str]:
    """Return exact and conservative common plural forms for one token."""
    forms = {token}
    if len(token) > 4 and token.endswith("ies"):
        forms.add(f"{token[:-3]}y")
    elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        forms.add(token[:-1])
    return forms


def _entity_token_matches_table(token: str, table_name: str) -> bool:
    table_tokens = set(normalize_column_name(table_name).split("_"))
    if token in table_tokens:
        return True
    token_forms = _entity_token_forms(token)
    table_forms = set().union(*(_entity_token_forms(item) for item in table_tokens))
    return bool(token_forms & table_forms)


def _relationship_name_evidence(
    parent: _ColumnCandidate,
    child: _ColumnCandidate,
) -> tuple[bool, bool, bool]:
    """Return name support, entity conflict, and strong directional support."""
    parent_normalized = normalize_column_name(parent.column_name)
    child_normalized = normalize_column_name(child.column_name)
    parent_name_tokens = set(parent_normalized.split("_"))
    parent_entities = _entity_tokens(parent.column_name)
    child_entities = _entity_tokens(child.column_name)
    shared_entity = any(
        _entity_token_forms(parent_token) & _entity_token_forms(child_token)
        for parent_token in parent_entities
        for child_token in child_entities
    )
    parent_column_matches_parent_table = any(
        _entity_token_matches_table(token, parent.table_name)
        for token in parent_entities
    )
    parent_has_identifier_name = bool(parent_name_tokens & _TEXT_IDENTIFIER_WORDS)
    child_points_to_parent = any(
        _entity_token_matches_table(token, parent.table_name)
        for token in child_entities
    )
    same_identifier_name = (
        parent_normalized == child_normalized and parent_has_identifier_name
    )
    strong_name_support = parent_has_identifier_name and (
        child_points_to_parent
        or (
            parent_column_matches_parent_table
            and (
                shared_entity
                or _has_hierarchical_reference_name(child)
            )
        )
    )
    name_supported = strong_name_support or same_identifier_name
    entity_mismatch = bool(
        parent_entities
        and child_entities
        and not shared_entity
        and not child_points_to_parent
    )
    return name_supported, entity_mismatch, strong_name_support


def _is_complete_candidate_key(column: _ColumnCandidate) -> bool:
    return bool(
        column.row_count > 0
        and column.missing_count == 0
        and column.unique_count == column.row_count
        and column.identifier_evidence.get("non_null_values_are_unique", False)
    )


def _choose_relationship_direction(
    left: _ColumnCandidate,
    right: _ColumnCandidate,
) -> tuple[_ColumnCandidate, _ColumnCandidate]:
    """Prefer a complete parent key and name-supported foreign-key direction."""
    left_key = _is_complete_candidate_key(left)
    right_key = _is_complete_candidate_key(right)
    if left_key != right_key:
        return (left, right) if left_key else (right, left)
    if left_key and right_key:
        left_support, _, _ = _relationship_name_evidence(left, right)
        right_support, _, _ = _relationship_name_evidence(right, left)
        if left_support != right_support:
            return (left, right) if left_support else (right, left)
        left_table_entities = _entity_tokens(left.table_name)
        right_table_entities = _entity_tokens(right.table_name)
        if left_table_entities < right_table_entities:
            return left, right
        if right_table_entities < left_table_entities:
            return right, left
    return _choose_direction(left, right)


def _coverage(overlap_count: int, distinct_count: int) -> float:
    return overlap_count / distinct_count if distinct_count else 0.0


def _soft_null_audit(measurement: _ValueMeasurement) -> dict[str, Any]:
    return {
        "detected": measurement.soft_null_detection_applied,
        "values": list(measurement.soft_null_values),
        "count": measurement.soft_null_count,
        "share": measurement.soft_null_share,
        "excluded_from_measurement": measurement.soft_null_detection_applied,
    }


def _confidence_level(score: float, config: RelationshipConfig) -> str:
    if score >= config.high_confidence:
        return "high"
    if score >= config.medium_confidence:
        return "medium"
    return "low"


def _output_value(value: Any) -> str:
    """Convert a column label to a plain JSON-compatible display value."""
    if isinstance(value, np.generic):
        return str(value.item())
    return str(value)


def _measurement(
    parent_values: _ValueMeasurement,
    child_values: _ValueMeasurement,
    config: RelationshipConfig,
) -> dict[str, Any]:
    if parent_values.mode == "exact" and child_values.mode == "exact":
        parent_exact_values = parent_values.exact_values
        child_exact_values = child_values.exact_values
        if parent_exact_values is None or child_exact_values is None:
            raise RuntimeError("Exact measurements must contain exact distinct values")
        matched_values = parent_exact_values & child_exact_values
        overlap_count = len(matched_values)
        parent_distinct_count = parent_values.distinct_count
        child_distinct_count = child_values.distinct_count
        matching_child_count = sum(
            child_values.duplicate_counts.get(value, 1)
            for value in matched_values
        )
        child_effective_non_null_count = (
            child_values.non_null_count - child_values.soft_null_count
        )
        child_coverage = (
            matching_child_count / child_effective_non_null_count
            if child_effective_non_null_count
            else 0.0
        )
        result = {
            "overlap_count": overlap_count,
            "parent_distinct_count": parent_distinct_count,
            "child_distinct_count": child_distinct_count,
            "child_coverage": child_coverage,
            "child_distinct_coverage": _coverage(
                overlap_count,
                child_distinct_count,
            ),
            "parent_coverage": _coverage(overlap_count, parent_distinct_count),
            "measurement_mode": "exact",
            "measurement_note": "exact distinct-value comparison",
            "coverage_definition": "matched non-null child rows / non-null child rows",
            "child_non_null_count": child_values.non_null_count,
            "parent_non_null_count": parent_values.non_null_count,
            "matching_non_null_child_count": matching_child_count,
            "child_effective_non_null_count": child_effective_non_null_count,
            "minimum_overlap_count": config.minimum_overlap_count,
        }
        result.update(
            parent_effective_non_null_count=parent_values.non_null_count - parent_values.soft_null_count,
            parent_soft_nulls=_soft_null_audit(parent_values),
            child_soft_nulls=_soft_null_audit(child_values),
        )
        return result

    # Use a common hash cutoff, not a bottom-N union. The union is dominated
    # by the larger domain and can leave only overlapping child values in the
    # denominator, falsely making child coverage approach 100%.
    if parent_values.hashed_values and child_values.hashed_values:
        common_cutoff = min(
            max(parent_values.hashed_values),
            max(child_values.hashed_values),
        )
        parent_hashes = frozenset(
            value
            for value in parent_values.hashed_values
            if value <= common_cutoff
        )
        child_hashes = frozenset(
            value
            for value in child_values.hashed_values
            if value <= common_cutoff
        )
    else:
        parent_hashes = frozenset()
        child_hashes = frozenset()
    sampled_overlap = len(parent_hashes & child_hashes)
    sampled_parent_count = len(parent_hashes)
    sampled_child_count = len(child_hashes)

    matched_hashes = parent_hashes & child_hashes
    sampled_child_weights = [
        child_values.sampled_value_counts.get(value, 1)
        for value in child_hashes
    ]
    sampled_parent_weights = [
        parent_values.sampled_value_counts.get(value, 1)
        for value in parent_hashes
    ]
    sampled_child_rows = sum(sampled_child_weights)
    sampled_parent_rows = sum(sampled_parent_weights)
    matching_child_rows = sum(
        child_values.sampled_value_counts.get(value, 1)
        for value in matched_hashes
    )
    matching_parent_rows = sum(
        parent_values.sampled_value_counts.get(value, 1)
        for value in matched_hashes
    )
    child_coverage_estimate = (
        matching_child_rows / sampled_child_rows if sampled_child_rows else 0.0
    )
    parent_coverage_estimate = (
        matching_parent_rows / sampled_parent_rows if sampled_parent_rows else 0.0
    )
    child_coverage_lower = _weighted_wilson_lower_bound(
        matching_child_rows,
        sampled_child_rows,
        sampled_child_weights,
    )
    parent_coverage_lower = _weighted_wilson_lower_bound(
        matching_parent_rows,
        sampled_parent_rows,
        sampled_parent_weights,
    )
    child_distinct_coverage_lower = _wilson_lower_bound(
        sampled_overlap,
        sampled_child_count,
    )
    parent_distinct_coverage_lower = _wilson_lower_bound(
        sampled_overlap,
        sampled_parent_count,
    )
    sampling_fraction = min(
        (
            sampled_parent_count / parent_values.distinct_count
            if parent_values.distinct_count
            else 0.0
        ),
        (
            sampled_child_count / child_values.distinct_count
            if child_values.distinct_count
            else 0.0
        ),
    )

    result = {
        "overlap_count": sampled_overlap,
        "parent_distinct_count": parent_values.distinct_count,
        "child_distinct_count": child_values.distinct_count,
        "child_coverage": child_coverage_lower,
        "parent_coverage": parent_coverage_lower,
        "child_distinct_coverage": child_distinct_coverage_lower,
        "parent_distinct_coverage": parent_distinct_coverage_lower,
        "measurement_mode": "approximate",
        "measurement_note": (
            "bounded deterministic hash-ranked distinct-value sample with row-frequency "
            "weighting; coverage is an estimate, not an exact measurement"
        ),
        "coverage_definition": "matched non-null child rows / non-null child rows",
        "child_non_null_count": child_values.non_null_count,
        "parent_non_null_count": parent_values.non_null_count,
        "matching_non_null_child_count_estimate": matching_child_rows,
        "sampled_child_row_count": sampled_child_rows,
        "sampled_parent_row_count": sampled_parent_rows,
        "minimum_overlap_count": config.minimum_overlap_count,
        "sampled_parent_count": sampled_parent_count,
        "sampled_child_count": sampled_child_count,
        "overlap_estimate_count": sampled_overlap,
        "sampling_fraction": sampling_fraction,
        "child_coverage_estimate": child_coverage_estimate,
        "parent_coverage_estimate": parent_coverage_estimate,
        "child_effective_non_null_count": (
            child_values.non_null_count - child_values.soft_null_count
        ),
        "distinct_count_estimate": parent_values.distinct_count_estimate
        or child_values.distinct_count_estimate,
    }
    result.update(
        parent_effective_non_null_count=parent_values.non_null_count - parent_values.soft_null_count,
        child_effective_non_null_count=child_values.non_null_count - child_values.soft_null_count,
        parent_soft_nulls=_soft_null_audit(parent_values),
        child_soft_nulls=_soft_null_audit(child_values),
    )
    return result


def _relationship_type(parent: _ColumnCandidate, child: _ColumnCandidate) -> str:
    """Determine the observed cardinality of the relationship.

    A relationship is reported as one_to_one only when the child side exhibits
    near-perfect uniqueness *and* is flagged by the profiler as having all
    non-null values unique.  A high uniqueness ratio alone in a snapshot is
    not sufficient — the profiler's ``non_null_values_are_unique`` flag must
    also confirm it, avoiding spurious one_to_one labels on snapshots where
    a structurally one_to_many relationship happens to have no repeats.
    """
    child_uniqueness = child.uniqueness_ratio or 0.0
    child_all_unique = bool(child.identifier_evidence.get("non_null_values_are_unique", False))
    parent_all_unique = bool(parent.identifier_evidence.get("non_null_values_are_unique", False))
    # If the child side has high uniqueness and is confirmed unique, AND the
    # parent side is also confirmed unique, AND neither side has identifier-name
    # evidence that would suggest a key/foreign-key structure, report as
    # one_to_one.  If either side has identifier naming (e.g. "customer_id"),
    # the semantic expectation is that the named-entity table is the parent —
    # and the relationship is structurally one_to_many even if the *snapshot*
    # happens to look one_to_one.
    if child_uniqueness >= 0.98 and child_all_unique and parent_all_unique:
        # Both sides are perfectly unique.  If both (or neither) have
        # identifier-like names the snapshot genuinely looks 1:1.  But if only
        # one side carries an identifier name, the relationship is semantically
        # parent→child and should be reported as one_to_many even though the
        # snapshot has no repeats.
        parent_has_id = _has_identifier_name(parent)
        child_has_id = _has_identifier_name(child)
        if parent_has_id == child_has_id:
            # Symmetric — either both are identifier-named or neither is.
            # Report the observed cardinality honestly.
            return "one_to_one"
        # Asymmetric identifier naming ⇒ semantic parent→child structure.
        return "one_to_many"
    return "one_to_many"


def _is_shared_domain(
    parent: _ColumnCandidate,
    child: _ColumnCandidate,
    name_score: float,
    measurement: dict[str, Any],
) -> bool:
    """Detect shared low-cardinality domains that are not genuine key relationships.

    A shared domain is characterised by both sides having very low uniqueness
    ratios (many repeated values relative to row count), a small pool of
    distinct values, high overlap between those pools, and an absence of
    identifier-like naming.  Genuine small lookup tables or categorical foreign
    keys typically have at least one side with high uniqueness or identifier
    naming, so they are not caught by this guard.
    """
    parent_uniqueness = parent.uniqueness_ratio or 0.0
    child_uniqueness = child.uniqueness_ratio or 0.0
    parent_distinct = measurement.get("parent_distinct_count", parent.unique_count)
    child_distinct = measurement.get("child_distinct_count", child.unique_count)
    overlap_count = measurement.get("overlap_count", 0)

    # Categorical and boolean columns can still be shared domains when their
    # distinct pools are small and heavily overlapping, even above 0.5
    # uniqueness. Numeric and identifier-like relationships remain exempt.
    domain_types = {"categorical", "boolean"}
    if max(parent_uniqueness, child_uniqueness) >= 0.5 and not (
        parent.logical_type in domain_types and child.logical_type in domain_types
    ):
        return False

    # If either column has identifier-like naming, treat as a real key.
    if _has_identifier_name(parent) or _has_identifier_name(child):
        return False

    # If the parent has profiler-confirmed all-unique non-null values, keep it.
    if parent.identifier_evidence.get("non_null_values_are_unique", False):
        return False

    # Both sides have very low uniqueness.  Now check whether the distinct
    # pools are small and highly overlapping — the hallmark of a shared
    # categorical domain (e.g. state codes, status labels).
    max_distinct = max(parent_distinct, child_distinct)
    min_distinct = min(parent_distinct, child_distinct)

    # Overlap ratio relative to the smaller pool.
    overlap_ratio = overlap_count / min_distinct if min_distinct else 0.0

    # Both sides are low-cardinality with high overlap and poor name match
    # for keys — flag as shared domain.
    if max_distinct <= 50 and overlap_ratio >= 0.5:
        # Additional check: if the column names are very similar (≥ 0.95) it
        # *could* be a legitimate FK despite low cardinality, so let it pass.
        if name_score < 0.95:
            return True

    return False


def _is_shared_text_domain(
    parent: _ColumnCandidate,
    child: _ColumnCandidate,
    name_score: float,
    measurement: dict[str, Any],
) -> bool:
    """Reject obvious shared categorical text domains without affecting real keys."""
    if parent.logical_type not in _TEXT_TYPES or child.logical_type not in _TEXT_TYPES:
        return False
    parent_uniqueness = parent.uniqueness_ratio or 0.0
    child_uniqueness = child.uniqueness_ratio or 0.0
    if max(parent_uniqueness, child_uniqueness) >= 0.5:
        return False
    parent_distinct = measurement.get("parent_distinct_count", parent.unique_count)
    child_distinct = measurement.get("child_distinct_count", child.unique_count)
    overlap_count = measurement.get("overlap_count", 0)
    max_distinct = max(parent_distinct, child_distinct)
    min_distinct = min(parent_distinct, child_distinct)
    if min_distinct <= 0:
        return False
    overlap_ratio = overlap_count / min_distinct if min_distinct else 0.0
    if max_distinct > 20 or overlap_ratio < 0.5:
        return False
    if name_score >= 0.95:
        return False
    if _has_identifier_name(parent) or _has_identifier_name(child):
        return False
    return True


def _evaluate_pair(
    left: _ColumnCandidate,
    right: _ColumnCandidate,
    name_score: float,
    type_score: float,
    tables: Mapping[str, pd.DataFrame],
    config: RelationshipConfig,
    target_sample_distinct_values: int,
    needs_hashed_values: bool,
    measurement_cache: dict[tuple[str, int], _ValueMeasurement],
    bridge_measurement_cache: dict[tuple[str, int], _ValueMeasurement] | None = None,
    bridge_needs_hashed_values: bool = False,
) -> dict[str, Any] | None:
    parent, child = _choose_relationship_direction(left, right)
    bridge_used = config.enable_numeric_text_bridging and {parent.logical_type, child.logical_type} == {"numeric", "text"}
    if bridge_used:
        if bridge_measurement_cache is None:
            bridge_measurement_cache = {}
        parent_values = _get_or_build_bridge_measurement(
            parent, tables, config, bridge_needs_hashed_values, bridge_measurement_cache
        )
        child_values = _get_or_build_bridge_measurement(
            child, tables, config, bridge_needs_hashed_values, bridge_measurement_cache
        )
    else:
        parent_values = _get_or_build_measurement(
            parent,
            tables,
            config,
            target_sample_distinct_values,
            needs_hashed_values,
            measurement_cache,
        )
        child_values = _get_or_build_measurement(
            child,
            tables,
            config,
            target_sample_distinct_values,
            needs_hashed_values,
            measurement_cache,
        )
    measurement = _measurement(parent_values, child_values, config)
    if bridge_used:
        measurement["numeric_text_bridge"] = True
        measurement["measurement_note"] = (
            "integer-only numeric/text bridge comparison; leading-zero variants are normalized"
        )
    if measurement["overlap_count"] < config.minimum_overlap_count:
        return None

    # --- Shared-domain guard ------------------------------------------------
    if _is_shared_domain(parent, child, name_score, measurement):
        return None
    if _is_shared_text_domain(parent, child, name_score, measurement):
        return None

    child_coverage = measurement["child_coverage"]
    parent_coverage = measurement["parent_coverage"]
    parent_uniqueness = parent.uniqueness_ratio or 0.0
    parent_candidate_key = _is_complete_candidate_key(parent)
    (
        name_supported,
        entity_name_mismatch,
        strong_name_support,
    ) = _relationship_name_evidence(
        parent,
        child,
    )
    child_cardinality = min(1.0, (child.unique_count / parent.unique_count) if parent.unique_count else 0.0)
    score_parts = {
        "name_similarity": name_score,
        "type_compatibility": type_score,
        "parent_uniqueness": parent_uniqueness,
        "child_cardinality": child_cardinality,
        "child_coverage": child_coverage,
        "parent_coverage": parent_coverage,
    }
    total_weight = sum(config.weights.values())
    confidence = sum(config.weights[name] * value for name, value in score_parts.items()) / total_weight
    if confidence < config.minimum_score:
        return None
    exact_measurement = measurement["measurement_mode"] == "exact"
    if (
        not parent_candidate_key
        or not name_supported
        or child_coverage < config.minimum_likely_child_coverage
    ):
        confidence = min(
            confidence,
            max(
                0.0,
                config.medium_confidence - _CONFIDENCE_SCORE_PRECISION,
            ),
        )
        confidence_level = "low"
        classification = "possible"
    elif (
        not strong_name_support
        or not exact_measurement
        or child_coverage < config.minimum_confirmed_child_coverage
    ):
        confidence = min(
            confidence,
            max(
                0.0,
                config.high_confidence - _CONFIDENCE_SCORE_PRECISION,
            ),
        )
        confidence_level = _confidence_level(confidence, config)
        if confidence_level == "low":
            classification = "possible"
        else:
            confidence_level = "medium"
            classification = "likely"
    else:
        confidence_level = _confidence_level(confidence, config)
        classification = {
            "high": "confirmed",
            "medium": "likely",
            "low": "possible",
        }[confidence_level]
    return {
        "parent_table": parent.table_name,
        "parent_columns": [_output_value(parent.column_name)],
        "child_table": child.table_name,
        "child_columns": [_output_value(child.column_name)],
        "relationship_type": _relationship_type(parent, child),
        "confidence": round(float(confidence), 6),
        "confidence_level": confidence_level,
        "evidence": {
            "classification": classification,
            "name_similarity": round(name_score, 6),
            "type_compatibility": round(type_score, 6),
            "numeric_text_bridge": bridge_used,
            "naming_compatibility": name_supported,
            "strong_naming_compatibility": strong_name_support,
            "entity_name_mismatch": entity_name_mismatch,
            "parent_candidate_key": parent_candidate_key,
            "parent_uniqueness": parent_uniqueness,
            "child_uniqueness": child.uniqueness_ratio,
            "parent_identifier_evidence": dict(parent.identifier_evidence),
            "child_identifier_evidence": dict(child.identifier_evidence),
            "score_components": {name: round(value, 6) for name, value in score_parts.items()},
        },
        "measurement": measurement,
    }


def _coerce_config(config: RelationshipConfig | Mapping[str, Any] | None) -> RelationshipConfig:
    if config is None:
        return RelationshipConfig()
    if isinstance(config, RelationshipConfig):
        return config
    if not isinstance(config, Mapping):
        raise TypeError("config must be a RelationshipConfig, mapping, or None")
    allowed = {field_name for field_name in RelationshipConfig.__dataclass_fields__}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown relationship configuration fields: {sorted(unknown)}")
    return RelationshipConfig(**dict(config))


def _build_identifier_like_text_cache(
    inventory: Sequence[_ColumnCandidate],
    tables: Mapping[str, pd.DataFrame],
    config: RelationshipConfig,
) -> dict[tuple[str, int], bool]:
    cache: dict[tuple[str, int], bool] = {}
    if not config.enable_identifier_like_text_relationships:
        return cache
    for column in inventory:
        if column.logical_type not in _TEXT_TYPES:
            continue
        if column.table_name not in tables:
            continue
        dataframe = tables[column.table_name]
        if not isinstance(dataframe, pd.DataFrame):
            continue
        series = dataframe.iloc[:, column.position]
        cache[(column.table_name, column.position)] = _classify_identifier_like_text(column, series)
    return cache


def _build_numeric_text_bridge_cache(
    inventory: Sequence[_ColumnCandidate],
    tables: Mapping[str, pd.DataFrame],
    config: RelationshipConfig,
) -> dict[tuple[str, int], bool]:
    cache: dict[tuple[str, int], bool] = {}
    if not config.enable_numeric_text_bridging:
        return cache
    for column in inventory:
        if column.logical_type not in _TEXT_TYPES or column.table_name not in tables:
            continue
        dataframe = tables[column.table_name]
        if isinstance(dataframe, pd.DataFrame):
            cache[(column.table_name, column.position)] = _classify_numeric_text_bridge(
                column, dataframe.iloc[:, column.position]
            )
    return cache


def _detect_associative_tables(
    relationships: Sequence[Mapping[str, Any]],
    inventory: Sequence[_ColumnCandidate],
) -> list[dict[str, Any]]:
    """Classify lightweight two-parent junction structures from accepted edges."""
    columns_by_table: dict[str, set[str]] = {}
    for column in inventory:
        columns_by_table.setdefault(column.table_name, set()).add(_output_value(column.column_name))

    grouped: dict[str, list[Mapping[str, Any]]] = {}
    seen: set[tuple[str, str, str, str]] = set()
    for relationship in relationships:
        if relationship.get("relationship_type") != "one_to_many":
            continue
        if relationship.get("confidence_level") != "high":
            continue
        parent_table = relationship.get("parent_table")
        child_table = relationship.get("child_table")
        parent_columns = relationship.get("parent_columns")
        child_columns = relationship.get("child_columns")
        if not isinstance(parent_table, str) or not isinstance(child_table, str):
            continue
        if parent_table == child_table:
            continue
        if not isinstance(parent_columns, list) or not isinstance(child_columns, list):
            continue
        if len(parent_columns) != 1 or len(child_columns) != 1:
            continue
        identity = (parent_table, str(parent_columns[0]), child_table, str(child_columns[0]))
        if identity in seen:
            continue
        seen.add(identity)
        grouped.setdefault(child_table, []).append(relationship)

    detected: list[dict[str, Any]] = []
    for child_table in sorted(grouped):
        candidates = sorted(
            grouped[child_table],
            key=lambda relationship: (
                str(relationship["child_columns"][0]),
                str(relationship["parent_table"]),
                str(relationship["parent_columns"][0]),
            ),
        )
        parent_tables = {str(relationship["parent_table"]) for relationship in candidates}
        if len(candidates) != 2 or len(parent_tables) != 2:
            continue
        foreign_key_columns = [str(relationship["child_columns"][0]) for relationship in candidates]
        if len(set(foreign_key_columns)) != 2:
            continue
        table_columns = columns_by_table.get(child_table, set())
        non_fk_columns = table_columns - set(foreign_key_columns)
        if len(non_fk_columns) > 2:
            continue
        detected.append(
            {
                "table": child_table,
                "is_associative_table": True,
                "foreign_key_columns": foreign_key_columns,
                "parent_tables": sorted(parent_tables),
                "relationship_group": "many_to_many",
            }
        )
    return detected


def infer_relationships(
    tables: Mapping[str, pd.DataFrame],
    profiles: Any,
    config: RelationshipConfig | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Infer conservative single-column relationships between loaded tables.

    ``profiles`` may be the dictionary returned by ``profile_tables`` or a
    compatible collection of table profiles. DataFrames are read by position
    and never modified. Relationships are emitted only when metadata and exact
    or explicitly sampled value evidence meet the configured thresholds.
    """
    if not isinstance(tables, Mapping):
        raise TypeError("tables must be a mapping of table names to DataFrames")
    for table_name, dataframe in tables.items():
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(f"Table '{table_name}' is not a pandas DataFrame")
    relationship_config = _coerce_config(config)
    if not tables:
        return {"relationship_count": 0, "relationships": []}

    inventory = _build_inventory(profiles)
    known_tables = {str(name) for name in tables}
    if any(column.table_name not in known_tables for column in inventory):
        raise ValueError("Profiles contain a table not present in tables")
    text_cache = _build_identifier_like_text_cache(inventory, tables, relationship_config)
    numeric_text_cache = _build_numeric_text_bridge_cache(inventory, tables, relationship_config)
    candidates = _candidate_pairs(inventory, relationship_config, text_cache, numeric_text_cache)

    # Decide once per run whether any eligible column needs the common bounded
    # hash-ranked representation. The same target-N rule is then used for
    # every approximate column and for exact columns in mixed comparisons.
    eligible_columns = [column for column in inventory if _is_relationship_eligible(column, relationship_config, text_cache)]
    needs_hashed_values = any(
        column.unique_count > relationship_config.maximum_exact_distinct_values
        for column in eligible_columns
    )

    # Value measurements are cached only for the lifetime of this call so a
    # column visited by multiple candidate pairs is scanned once. When any
    # approximate column exists, prebuild a common bounded hash selection so
    # subset relationships remain comparable across both sides.
    measurement_cache: dict[tuple[str, int], _ValueMeasurement]
    if needs_hashed_values:
        measurement_cache = _prebuild_approximate_cache(eligible_columns, tables, relationship_config)
    else:
        measurement_cache = {}
    bridge_columns = [
        column
        for column in inventory
        if _is_relationship_eligible(column, relationship_config, text_cache)
        or bool(numeric_text_cache.get((column.table_name, column.position), False))
    ]
    bridge_needs_hashed_values = any(
        column.unique_count > relationship_config.maximum_exact_distinct_values
        for column in bridge_columns
    )
    bridge_measurement_cache: dict[tuple[str, int], _ValueMeasurement] = {}

    relationships: list[dict[str, Any]] = []
    review_candidates: list[dict[str, Any]] = []
    for left, right, name_score, type_score in candidates:
        relationship = _evaluate_pair(
            left,
            right,
            name_score,
            type_score,
            tables,
            relationship_config,
            relationship_config.target_sample_distinct_values,
            needs_hashed_values,
            measurement_cache,
            bridge_measurement_cache,
            bridge_needs_hashed_values,
        )
        if relationship is not None:
            # Only include relationships that meet the reportable threshold.
            # Candidates between minimum_score and minimum_reportable_score
            # are valid detections but not strong enough for the main output.
            if relationship["confidence_level"] != "low":
                relationships.append(relationship)
            elif relationship_config.enable_review_candidates:
                review_candidates.append(relationship)
    relationships.sort(
        key=lambda relationship: (
            relationship["parent_table"],
            tuple(str(column) for column in relationship["parent_columns"]),
            relationship["child_table"],
            tuple(str(column) for column in relationship["child_columns"]),
        )
    )
    if relationship_config.enable_review_candidates:
        review_candidates.sort(
            key=lambda relationship: (
                relationship["parent_table"],
                tuple(str(column) for column in relationship["parent_columns"]),
                relationship["child_table"],
                tuple(str(column) for column in relationship["child_columns"]),
            )
        )
    result: dict[str, Any] = {
        "relationship_count": len(relationships),
        "relationships": relationships,
    }
    if relationship_config.enable_review_candidates:
        result.update(
            review_candidate_count=len(review_candidates),
            review_candidates=review_candidates,
        )
    if relationship_config.enable_associative_table_detection:
        associative_tables = _detect_associative_tables(relationships, inventory)
        result.update(
            associative_table_count=len(associative_tables),
            associative_tables=associative_tables,
        )
    if relationship_config.enable_composite_relationships:
        composite_relationships = _infer_composite_relationships(inventory, tables, relationship_config)
        result.update(
            composite_relationship_count=len(composite_relationships),
            composite_relationships=composite_relationships,
        )
    if relationship_config.enable_self_referential_relationships:
        self_relationships = _infer_self_referential_relationships(
            inventory,
            tables,
            relationship_config,
            measurement_cache,
            text_cache,
        )
        result.update(
            self_relationship_count=len(self_relationships),
            self_relationships=self_relationships,
        )
    if relationship_config.enable_composite_relationships or relationship_config.enable_self_referential_relationships:
        result["total_relationship_count"] = (
            len(relationships)
            + len(result.get("composite_relationships", []))
            + len(result.get("self_relationships", []))
        )
    return result