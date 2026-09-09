"""Conservative, deterministic inference of key-based table relationships."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import json
import math
import re
from collections.abc import Mapping, Sequence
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
    minimum_distinct_values: int = 2
    minimum_key_cardinality: int = 5
    minimum_overlap_count: int = 2
    maximum_exact_distinct_values: int = 1_000_000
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

    def __post_init__(self) -> None:
        if not 0 <= self.minimum_score <= 1:
            raise ValueError("minimum_score must be between 0 and 1")
        if not 0 <= self.medium_confidence <= self.high_confidence <= 1:
            raise ValueError("confidence bands must be ordered between 0 and 1")
        if self.minimum_distinct_values < 1 or self.minimum_key_cardinality < 1 or self.minimum_overlap_count < 1:
            raise ValueError("distinct and overlap thresholds must be positive")
        if self.maximum_exact_distinct_values < self.minimum_distinct_values:
            raise ValueError("maximum_exact_distinct_values is too small")
        if not 0 <= self.minimum_parent_uniqueness <= 1:
            raise ValueError("minimum_parent_uniqueness must be between 0 and 1")
        if not 0 <= self.minimum_name_similarity <= 1:
            raise ValueError("minimum_name_similarity must be between 0 and 1")
        if not 0 <= self.minimum_reportable_score <= 1:
            raise ValueError("minimum_reportable_score must be between 0 and 1")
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
class _DistinctValues:
    values: frozenset[Any]
    non_null_count: int
    sampled: bool


_IDENTIFIER_WORDS = {"id", "identifier", "key", "code"}
_TEXT_TYPES = {"text"}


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


def _type_compatibility(left: _ColumnCandidate, right: _ColumnCandidate) -> float:
    left_type = left.logical_type
    right_type = right.logical_type
    if left_type in _TEXT_TYPES or right_type in _TEXT_TYPES:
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


def _is_eligible(column: _ColumnCandidate, config: RelationshipConfig) -> bool:
    if column.logical_type in _TEXT_TYPES:
        return False
    if column.unique_count < config.minimum_distinct_values:
        return False
    if column.uniqueness_ratio is None:
        return False
    return column.row_count > 0 and column.unique_count > 0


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


def _distinct_values(series: pd.Series, limit: int) -> _DistinctValues:
    """Collect a bounded deterministic prefix of comparison values.

    The returned ``sampled`` flag means the distinct set was truncated at the
    configured limit; it is not a statistically representative sample.
    """
    values: set[Any] = set()
    non_null_count = 0
    sampled = False
    for value in series:
        key = _comparison_key(value)
        if key is None:
            continue
        non_null_count += 1
        if len(values) < limit:
            values.add(key)
        else:
            sampled = True
    return _DistinctValues(frozenset(values), non_null_count, sampled)


def _candidate_pairs(inventory: list[_ColumnCandidate], config: RelationshipConfig) -> list[tuple[_ColumnCandidate, _ColumnCandidate, float, float]]:
    pairs: list[tuple[_ColumnCandidate, _ColumnCandidate, float, float]] = []
    eligible = [column for column in inventory if _is_eligible(column, config)]
    for index, left in enumerate(eligible):
        for right in eligible[index + 1 :]:
            if left.table_name == right.table_name:
                continue
            type_score = _type_compatibility(left, right)
            if type_score == 0:
                continue
            name_score = _name_similarity(left.column_name, right.column_name)
            left_unique = left.uniqueness_ratio or 0.0
            right_unique = right.uniqueness_ratio or 0.0
            if max(left_unique, right_unique) < config.minimum_parent_uniqueness and name_score < config.minimum_name_similarity:
                continue
            # Use the combined distinct count across both sides for cardinality
            # gating.  This prevents rejecting valid pairs where one side has
            # duplicate keys that reduce its individual unique_count below the
            # threshold while the joint pool of values is still large enough.
            combined_distinct = max(left.unique_count, right.unique_count)
            # Also consider that the rows themselves may be enough even when
            # duplicates push unique_count below minimum_key_cardinality.
            max_row_count = max(left.row_count, right.row_count)
            if combined_distinct < config.minimum_key_cardinality and max_row_count < config.minimum_key_cardinality:
                continue
            pairs.append((left, right, name_score, type_score))
    return pairs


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
    uniqueness = column.uniqueness_ratio or 0.0
    return (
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


def _coverage(overlap_count: int, distinct_count: int) -> float:
    return overlap_count / distinct_count if distinct_count else 0.0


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


def _measurement(parent_values: _DistinctValues, child_values: _DistinctValues, config: RelationshipConfig) -> dict[str, Any]:
    overlap_count = len(parent_values.values & child_values.values)
    child_distinct_count = len(child_values.values)
    parent_distinct_count = len(parent_values.values)
    return {
        "overlap_count": overlap_count,
        "parent_distinct_count": parent_distinct_count,
        "child_distinct_count": child_distinct_count,
        "child_coverage": _coverage(overlap_count, child_distinct_count),
        "parent_coverage": _coverage(overlap_count, parent_distinct_count),
        "measurement_mode": "sampled" if parent_values.sampled or child_values.sampled else "exact",
        "measurement_note": (
            "bounded deterministic truncation; not representative sampling"
            if parent_values.sampled or child_values.sampled
            else "exact distinct-value comparison"
        ),
        "child_non_null_count": child_values.non_null_count,
        "parent_non_null_count": parent_values.non_null_count,
        "minimum_overlap_count": config.minimum_overlap_count,
    }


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

    # If either side has high uniqueness, this is a genuine key.
    if max(parent_uniqueness, child_uniqueness) >= 0.5:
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


def _evaluate_pair(
    left: _ColumnCandidate,
    right: _ColumnCandidate,
    name_score: float,
    type_score: float,
    tables: Mapping[str, pd.DataFrame],
    config: RelationshipConfig,
) -> dict[str, Any] | None:
    parent, child = _choose_direction(left, right)
    parent_frame = tables[parent.table_name]
    child_frame = tables[child.table_name]
    parent_series = parent_frame.iloc[:, parent.position]
    child_series = child_frame.iloc[:, child.position]
    parent_values = _distinct_values(parent_series, config.maximum_exact_distinct_values)
    child_values = _distinct_values(child_series, config.maximum_exact_distinct_values)
    measurement = _measurement(parent_values, child_values, config)
    if measurement["overlap_count"] < config.minimum_overlap_count:
        return None

    # --- Shared-domain guard ------------------------------------------------
    if _is_shared_domain(parent, child, name_score, measurement):
        return None

    child_coverage = measurement["child_coverage"]
    parent_coverage = measurement["parent_coverage"]
    parent_uniqueness = parent.uniqueness_ratio or 0.0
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
    return {
        "parent_table": parent.table_name,
        "parent_columns": [_output_value(parent.column_name)],
        "child_table": child.table_name,
        "child_columns": [_output_value(child.column_name)],
        "relationship_type": _relationship_type(parent, child),
        "confidence": round(float(confidence), 6),
        "confidence_level": _confidence_level(confidence, config),
        "evidence": {
            "name_similarity": round(name_score, 6),
            "type_compatibility": round(type_score, 6),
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
    candidates = _candidate_pairs(inventory, relationship_config)
    relationships: list[dict[str, Any]] = []
    for left, right, name_score, type_score in candidates:
        relationship = _evaluate_pair(left, right, name_score, type_score, tables, relationship_config)
        if relationship is not None:
            # Only include relationships that meet the reportable threshold.
            # Candidates between minimum_score and minimum_reportable_score
            # are valid detections but not strong enough for the main output.
            if relationship["confidence_level"] != "low":
                relationships.append(relationship)
    relationships.sort(
        key=lambda relationship: (
            relationship["parent_table"],
            tuple(str(column) for column in relationship["parent_columns"]),
            relationship["child_table"],
            tuple(str(column) for column in relationship["child_columns"]),
        )
    )
    return {"relationship_count": len(relationships), "relationships": relationships}
