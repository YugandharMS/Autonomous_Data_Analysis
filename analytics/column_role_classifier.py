"""Component 2: Metadata-first, domain-agnostic analytical column-role classifier.

Confidence scores are rule-based, deterministic, and bounded to [0.0, 1.0]:
- Strong structural/physical/type evidence contributes 0.70-0.95.
- Combined moderate statistical + weak structural evidence contributes 0.55-0.79.
- Weak or conflicting evidence contributes 0.35-0.54 and marks the column ambiguous.
- Columns lacking sufficient evidence return role ``unknown`` with ``confidence=None``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from schemas.analysis_plan_schema import (
    AnalyticalRole,
    ColumnRoleAssessment,
    EvidenceSource,
    GeographicKind,
    RoleClassificationStatus,
    TableUnderstanding,
    confidence_band,
)
from schemas.prepared_data_schema import PreparedColumnSchema, PreparedTableManifest
from schemas.profiling_schema import ColumnProfile, TableProfile


# Domain-agnostic structural naming tokens (used ONLY as supplementary hints).
_IDENTIFIER_TOKEN_RE = re.compile(
    r"(?:^|[_\W])(id|uuid|guid|identifier|key|ref|reference|code|sku|token|hash|acct|account|num|no)(?:$|[_\W])",
    re.IGNORECASE,
)
_CODE_TOKEN_RE = re.compile(
    r"(?:^|[_\W])(code|zip|zipcode|postal|postcode|iso|sku)(?:$|[_\W])",
    re.IGNORECASE,
)
_STATUS_TOKEN_RE = re.compile(
    r"(?:^|[_\W])(status|state|stage|phase|flag|outcome|result|active|enabled|approved|verified|tier|level|grade)(?:$|[_\W])",
    re.IGNORECASE,
)
_TEMPORAL_TOKEN_RE = re.compile(
    r"(?:^|[_\W])(date|time|timestamp|datetime|ts|created|updated|year|month|day|quarter|week)(?:$|[_\W])",
    re.IGNORECASE,
)
_GEO_COORD_LAT_RE = re.compile(r"(?:^|[_\W])(lat|latitude)(?:$|[_\W])", re.IGNORECASE)
_GEO_COORD_LON_RE = re.compile(r"(?:^|[_\W])(lon|lng|longitude)(?:$|[_\W])", re.IGNORECASE)
_GEO_POSTAL_RE = re.compile(r"(?:^|[_\W])(zip|zipcode|postal|postcode)(?:$|[_\W])", re.IGNORECASE)
_GEO_PLACE_RE = re.compile(
    r"(?:^|[_\W])(country|province|region|city|town|county|district|municipality|territory|locality)(?:$|[_\W])",
    re.IGNORECASE,
)
_GEO_STATE_RE = re.compile(r"(?:^|[_\W])(state)(?:$|[_\W])", re.IGNORECASE)
_ROLE_ORDER: dict[AnalyticalRole, int] = {
    "identifier": 0,
    "temporal": 1,
    "measure": 2,
    "geographic": 3,
    "status": 4,
    "text": 5,
    "dimension": 6,
    "unknown": 7,
}
_ISO_DATE_PREFIX_RE = re.compile(
    r"^\s*(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}-\d{1,2}-\d{1,2}T)"
)
_ZERO_PADDED_INT_RE = re.compile(r"^[+-]?0\d+$")
_ROLE_THRESHOLD = 0.50


def _clamp_score(value: float) -> float:
    return round(max(0.0, min(1.0, value)), 4)


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _safe_float(value: Any, *, low: float | None = None, high: float | None = None) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    if low is not None and numeric < low:
        return None
    if high is not None and numeric > high:
        return None
    return numeric


def _is_integer_type(physical_type: str, arrow_type: str) -> bool:
    tokens = f"{physical_type} {arrow_type}".lower()
    if "bool" in tokens or "float" in tokens or "double" in tokens or "decimal" in tokens:
        return False
    return bool(re.search(r"\b(?:u?int(?:8|16|32|64)?)\b", tokens))


def _is_float_type(physical_type: str, arrow_type: str) -> bool:
    tokens = f"{physical_type} {arrow_type}".lower()
    return bool(re.search(r"\b(?:float(?:16|32|64)?|double|decimal\d*)\b", tokens))


def _is_datetime_type(physical_type: str, arrow_type: str) -> bool:
    tokens = f"{physical_type} {arrow_type}".lower()
    return any(marker in tokens for marker in ("datetime", "timestamp", "date32", "date64"))


def _is_boolean_type(physical_type: str, arrow_type: str) -> bool:
    tokens = f"{physical_type} {arrow_type}".lower()
    return "bool" in tokens


def _is_string_type(physical_type: str, arrow_type: str) -> bool:
    tokens = f"{physical_type} {arrow_type}".lower()
    return any(marker in tokens for marker in ("string", "utf8", "str", "object", "category"))


def _inspect_bounded_sample(values: Sequence[Any]) -> dict[str, Any]:
    """Summarize deterministic non-null bounded sample values without modifying data."""
    str_values = [str(v).strip() for v in values if v is not None and str(v).strip() != ""]
    if not str_values:
        return {"count": 0}
    count = len(str_values)
    lengths = [len(v) for v in str_values]
    zero_padded_share = sum(1 for v in str_values if _ZERO_PADDED_INT_RE.fullmatch(v)) / count
    date_shape_share = sum(1 for v in str_values if _ISO_DATE_PREFIX_RE.match(v)) / count
    date_parse_share = 0.0
    if date_shape_share >= 0.60:
        parsed = pd.to_datetime(pd.Series(str_values), errors="coerce")
        date_parse_share = float(parsed.notna().mean())
    iso_country_share = sum(1 for v in str_values if len(v) in (2, 3) and v.isalpha() and v.isupper()) / count
    return {
        "count": count,
        "mean_length": sum(lengths) / count,
        "max_length": max(lengths),
        "zero_padded_share": zero_padded_share,
        "date_shape_share": date_shape_share,
        "date_parse_share": date_parse_share,
        "iso_country_share": iso_country_share,
    }


def _extract_numeric_bounds(prepared_col: Mapping[str, Any] | None) -> tuple[float | None, float | None]:
    if not prepared_col:
        return None, None
    stats = prepared_col.get("statistics")
    if not isinstance(stats, Mapping):
        return None, None
    return _safe_float(stats.get("minimum")), _safe_float(stats.get("maximum"))


def _classify_single_column(
    *,
    table_name: str,
    row_count: int,
    manifest_col: PreparedColumnSchema,
    prepared_col: Mapping[str, Any] | None,
    original_col: ColumnProfile | None,
    is_single_candidate_key: bool,
    is_composite_candidate_key: bool,
    is_near_unique_key: bool,
    is_relationship_key: bool,
    bounded_sample: Sequence[Any] | None,
) -> ColumnRoleAssessment:
    name = manifest_col.name
    position = manifest_col.position
    arrow_type = manifest_col.arrow_type
    physical_type = manifest_col.pandas_dtype
    null_count = manifest_col.null_count
    non_null_count = max(0, row_count - null_count)

    evidence_sources: list[EvidenceSource] = ["prepared_manifest"]
    supporting: list[str] = []
    exclusion_reasons: list[str] = []
    warnings: list[str] = []

    if prepared_col is not None:
        evidence_sources.append("prepared_profile")

    logical_type = (
        str(prepared_col["logical_type"])
        if prepared_col and isinstance(prepared_col.get("logical_type"), str)
        else None
    )
    semantic_type = (
        str(prepared_col["semantic_type"])
        if prepared_col and isinstance(prepared_col.get("semantic_type"), str)
        else manifest_col.semantic_type
    )
    missing_percentage = (
        _safe_float(prepared_col.get("missing_percentage"), low=0.0, high=100.0)
        if prepared_col
        else None
    )
    if missing_percentage is None and row_count > 0:
        missing_percentage = round(null_count / row_count * 100.0, 4)

    unique_count = _safe_int(prepared_col.get("unique_count")) if prepared_col else None
    uniqueness_ratio = (
        _safe_float(prepared_col.get("uniqueness_ratio"), low=0.0, high=1.0)
        if prepared_col
        else None
    )
    constant = (
        prepared_col.get("constant")
        if prepared_col and isinstance(prepared_col.get("constant"), bool)
        else None
    )
    low_cardinality = (
        prepared_col.get("low_cardinality")
        if prepared_col and isinstance(prepared_col.get("low_cardinality"), bool)
        else None
    )
    invalid_datetime_count = (
        _safe_int(prepared_col.get("invalid_datetime_count"))
        if prepared_col
        else None
    )
    if unique_count is None and original_col is not None and original_col.source_name == name:
        warnings.append(
            "Prepared uniqueness statistics unavailable; original profiling_report.json values "
            "were not promoted because the prepared table may differ."
        )

    is_integer = _is_integer_type(physical_type, arrow_type)
    is_float = _is_float_type(physical_type, arrow_type)
    is_numeric = is_integer or is_float or logical_type == "numeric"
    is_datetime = _is_datetime_type(physical_type, arrow_type)
    is_boolean = _is_boolean_type(physical_type, arrow_type) or logical_type == "boolean"
    is_string = _is_string_type(physical_type, arrow_type)

    sample_summary = _inspect_bounded_sample(bounded_sample) if bounded_sample is not None else {"count": 0}
    if sample_summary["count"] > 0:
        evidence_sources.append("bounded_value_sample")
        supporting.append(
            f"Bounded deterministic value sample inspected ({sample_summary['count']} non-null values)."
        )

    if row_count == 0 or non_null_count == 0:
        return ColumnRoleAssessment(
            table_name=table_name,
            column_name=name,
            position=position,
            physical_type=physical_type,
            arrow_type=arrow_type,
            logical_type=logical_type,
            semantic_type=semantic_type,
            primary_role="unknown",
            roles=["unknown"],
            excluded_roles=[],
            classification_status="unknown",
            confidence=None,
            confidence_level="unknown",
            evidence_sources=list(dict.fromkeys(evidence_sources)),
            supporting_evidence=["Column has zero non-null values in prepared table."],
            exclusion_reasons=[],
            warnings=["Role cannot be determined without non-null observations."],
            is_candidate_key_member=is_single_candidate_key or is_composite_candidate_key,
            is_relationship_key_member=is_relationship_key,
            null_count=null_count,
            missing_percentage=missing_percentage,
            unique_count=unique_count,
            uniqueness_ratio=uniqueness_ratio,
            constant=constant,
            low_cardinality=low_cardinality,
            invalid_datetime_count=invalid_datetime_count,
        )

    if constant is True or (unique_count == 1 and non_null_count > 0):
        warnings.append("Column contains only a single distinct non-null value (constant).")

    name_is_id = bool(_IDENTIFIER_TOKEN_RE.search(name))
    name_is_code = bool(_CODE_TOKEN_RE.search(name))
    name_is_status = bool(_STATUS_TOKEN_RE.search(name))
    name_is_temporal = bool(_TEMPORAL_TOKEN_RE.search(name))
    name_is_lat = bool(_GEO_COORD_LAT_RE.search(name))
    name_is_lon = bool(_GEO_COORD_LON_RE.search(name))
    name_is_postal = bool(_GEO_POSTAL_RE.search(name))
    name_is_geo_place = bool(_GEO_PLACE_RE.search(name))
    name_is_geo_state = bool(_GEO_STATE_RE.search(name))
    used_name_hint = False

    scores: dict[AnalyticalRole, float] = {}
    excluded: set[AnalyticalRole] = set()

    # --- 1. Identifier ---
    id_score = 0.0
    if is_single_candidate_key:
        id_score += 0.50
        supporting.append("Column is a confirmed single-column candidate key in prepared profile.")
    elif is_composite_candidate_key:
        id_score += 0.30
        supporting.append("Column participates in a confirmed composite candidate key.")
    elif is_near_unique_key:
        id_score += 0.25
        supporting.append("Column is a near-unique key candidate in prepared profile.")

    if is_relationship_key:
        id_score += 0.35
        evidence_sources.append("relationship_metadata")
        supporting.append("Column participates in a recorded table relationship.")

    if semantic_type in {"identifier", "code"}:
        id_score += 0.30
        supporting.append(f"Agent 1 semantic_type is '{semantic_type}'.")

    if sample_summary["count"] > 0 and sample_summary["zero_padded_share"] >= 0.20 and is_string:
        id_score += 0.30
        supporting.append("Bounded sample shows zero-padded code/identifier formatting.")

    if name_is_id or name_is_code or name_is_postal:
        id_score += 0.20
        used_name_hint = True
        supporting.append("Column name contains a domain-agnostic identifier/code token (supplementary hint).")

    if (
        not is_float
        and not is_datetime
        and not is_boolean
        and uniqueness_ratio is not None
        and uniqueness_ratio >= 0.98
        and non_null_count >= 10
        and (name_is_id or name_is_code or name_is_postal or is_single_candidate_key or is_relationship_key)
    ):
        id_score += 0.20
        supporting.append(
            f"High non-null uniqueness ({uniqueness_ratio:.4f}) corroborates identifier evidence."
        )

    if name_is_postal and (is_integer or is_string):
        id_score = max(id_score, 0.70)
        supporting.append("Postal-style token on integer/string column indicates code-like identifier.")

    if id_score >= _ROLE_THRESHOLD:
        scores["identifier"] = _clamp_score(id_score)

    strong_identifier = (
        is_single_candidate_key
        or is_relationship_key
        or semantic_type in {"identifier", "code"}
        or name_is_postal
        or (id_score >= 0.65 and not is_float)
    )

    # --- 2. Temporal ---
    temporal_score = 0.0
    if is_datetime:
        temporal_score = 0.95
        supporting.append(f"Prepared physical/Arrow type is temporal ({arrow_type}).")
    elif logical_type == "datetime" or semantic_type == "datetime":
        temporal_score = 0.85
        supporting.append("Prepared profile identifies column as datetime.")
        if invalid_datetime_count is not None and invalid_datetime_count > 0:
            temporal_score -= 0.15
            warnings.append(
                f"Prepared datetime column has {invalid_datetime_count} unparseable/invalid value(s)."
            )
    elif sample_summary["count"] > 0 and sample_summary["date_parse_share"] >= 0.80:
        temporal_score = 0.70
        supporting.append("Bounded sample values predominantly parse as valid dates/timestamps.")
    elif name_is_temporal and not is_float:
        used_name_hint = True
        temporal_score = 0.30
        warnings.append(
            "Column name suggests temporal meaning, but prepared type/metadata does not confirm datetime."
        )

    if temporal_score >= _ROLE_THRESHOLD:
        scores["temporal"] = _clamp_score(temporal_score)

    # --- 3. Text ---
    text_score = 0.0
    if logical_type == "text" or semantic_type == "text":
        text_score = 0.85
        supporting.append("Prepared profile classifies column as free/long text.")
    elif (
        is_string
        and sample_summary["count"] > 0
        and (sample_summary["max_length"] > 100 or sample_summary["mean_length"] > 50)
    ):
        text_score = 0.75
        supporting.append("Bounded sample string lengths indicate long/free-text content.")
    if text_score >= _ROLE_THRESHOLD:
        scores["text"] = _clamp_score(text_score)

    # --- 4. Geographic ---
    geo_score = 0.0
    geographic_kind: GeographicKind | None = None
    geographic_range_valid: bool | None = None
    num_min, num_max = _extract_numeric_bounds(prepared_col)
    if (name_is_lat or name_is_lon) and is_numeric:
        used_name_hint = True
        geographic_kind = "latitude" if name_is_lat else "longitude"
        coord_label = "Latitude" if name_is_lat else "Longitude"
        min_bound, max_bound = (-90.0, 90.0) if name_is_lat else (-180.0, 180.0)
        if num_min is not None and num_max is not None:
            if min_bound <= num_min and num_max <= max_bound:
                geo_score = 0.80
                geographic_range_valid = True
                supporting.append(
                    f"Numeric column range [{num_min}, {num_max}] is within valid {coord_label.lower()} bounds [{min_bound}, {max_bound}]."
                )
            else:
                geo_score = 0.50
                geographic_range_valid = False
                warnings.append(
                    f"{coord_label} column range [{num_min}, {num_max}] falls outside valid bounds [{min_bound}, {max_bound}]."
                )
        else:
            geo_score = 0.55
            geographic_range_valid = None
            warnings.append(
                f"{coord_label}-like column name found without verified numeric range bounds."
            )
    elif name_is_postal and (is_integer or is_string):
        used_name_hint = True
        geographic_kind = "postal_code"
        geo_score = 0.65
        supporting.append("Postal/zip code token on code-like column indicates geographic candidate.")
        warnings.append("Geographic meaning requires reference validation against postal/region boundaries.")
    elif name_is_geo_place and (is_string or logical_type == "categorical"):
        used_name_hint = True
        geographic_kind = "place_dimension"
        geo_score = 0.65
        supporting.append("Categorical/string column matches structural geographic place hint.")
        if sample_summary["count"] > 0 and sample_summary["iso_country_share"] >= 0.80:
            geo_score = 0.80
            supporting.append("Bounded sample values match 2- or 3-letter uppercase ISO-like codes.")
        else:
            warnings.append("Geographic classification relies on naming hint; external reference validation recommended.")
    elif name_is_geo_state and not name_is_status and is_string and unique_count is not None and 2 <= unique_count <= 100:
        used_name_hint = True
        geographic_kind = "place_dimension"
        geo_score = 0.50
        warnings.append("Column name 'state' can represent either geographic region or workflow status.")

    if geo_score >= _ROLE_THRESHOLD:
        scores["geographic"] = _clamp_score(geo_score)
    else:
        geographic_kind = None
        geographic_range_valid = None

    # --- 5. Status ---
    status_score = 0.0
    is_low_card_for_status = unique_count is not None and 1 <= unique_count <= 15
    if name_is_status and (is_boolean or is_string or logical_type == "categorical" or (is_integer and is_low_card_for_status)):
        used_name_hint = True
        status_score = 0.72 if is_low_card_for_status else 0.52
        supporting.append("Column combines status/flag naming hint with low-cardinality categorical/boolean evidence.")
        if unique_count is None:
            warnings.append("Cardinality unavailable; status classification is tentative.")
    elif is_boolean:
        status_score = 0.60
        supporting.append("Boolean column represents a binary state/flag.")
    elif name_is_geo_state and is_string and unique_count is not None and 1 <= unique_count <= 15:
        used_name_hint = True
        status_score = 0.50
        supporting.append("Low-cardinality 'state' column may represent status/workflow state.")

    if status_score >= _ROLE_THRESHOLD:
        scores["status"] = _clamp_score(status_score)

    # --- 6. Measure vs Encoded Category / Numeric Identifier ---
    numeric_encoded_category = False
    if is_integer and not is_boolean and not strong_identifier and "temporal" not in scores:
        if (
            low_cardinality is True
            and unique_count is not None
            and 2 <= unique_count <= 10
            and non_null_count > unique_count
            and (name_is_status or name_is_code or semantic_type == "code")
        ):
            numeric_encoded_category = True
            excluded.add("measure")
            exclusion_reasons.append(
                "Low-cardinality integer column with code/status evidence appears to be an encoded category rather than a continuous measure."
            )
        elif (
            low_cardinality is True
            and unique_count is not None
            and 2 <= unique_count <= 10
            and non_null_count >= 25
            and uniqueness_ratio is not None
            and uniqueness_ratio <= 0.15
        ):
            numeric_encoded_category = True
            warnings.append(
                "Low-cardinality integer column may represent encoded categories or discrete counts; confirm before aggregation."
            )

    if is_numeric and not is_boolean:
        if strong_identifier and not (name_is_lat or name_is_lon):
            excluded.add("measure")
            exclusion_reasons.append(
                "Numeric column is excluded from measure role due to identifier/code/key evidence."
            )
        elif name_is_postal:
            excluded.add("measure")
            exclusion_reasons.append(
                "Postal/zip code column is not a meaningful additive or continuous numerical measure."
            )
        elif geographic_kind in {"latitude", "longitude"} and geographic_range_valid is not False:
            excluded.add("measure")
            exclusion_reasons.append(
                f"Geographic coordinate column ({geographic_kind}) is excluded from ordinary numerical measures."
            )
        elif "temporal" in scores:
            excluded.add("measure")
            exclusion_reasons.append("Temporal column is excluded from measure role.")
        elif numeric_encoded_category and "measure" in excluded:
            pass
        elif constant is True:
            excluded.add("measure")
            exclusion_reasons.append("Constant column has no variation for numerical measure analysis.")
        else:
            if is_float:
                if geographic_kind in {"latitude", "longitude"} and geographic_range_valid is False:
                    measure_score = 0.55
                    warnings.append(
                        f"Column name suggests {geographic_kind}, but numeric bounds fall outside valid coordinate range."
                    )
                else:
                    measure_score = 0.88
                    supporting.append(f"Prepared physical type '{arrow_type}' indicates continuous numeric data.")
            elif is_integer:
                if (
                    uniqueness_ratio is not None
                    and uniqueness_ratio == 1.0
                    and non_null_count >= 20
                    and not is_single_candidate_key
                    and not is_relationship_key
                    and not name_is_id
                    and not name_is_code
                ):
                    measure_score = 0.55
                    warnings.append(
                        "Integer column has 100% uniqueness without identifier metadata; verify it is not an unlabeled sequential ID."
                    )
                elif numeric_encoded_category:
                    measure_score = 0.52
                else:
                    measure_score = 0.78
                    supporting.append(
                        f"Prepared integer type '{arrow_type}' without strong identifier/code exclusion evidence."
                    )
            else:
                measure_score = 0.72
                supporting.append("Prepared profile classifies column as logical numeric without identifier exclusion.")
            if measure_score >= _ROLE_THRESHOLD:
                scores["measure"] = _clamp_score(measure_score)
    elif "identifier" in scores or "text" in scores or "temporal" in scores:
        if "measure" not in excluded:
            excluded.add("measure")
            exclusion_reasons.append(
                f"Non-numeric column ({physical_type}) is excluded from measure role."
            )

    # --- 7. Dimension ---
    is_high_card_single_id = (
        is_single_candidate_key
        and unique_count is not None
        and row_count > 10
        and unique_count == row_count
    )
    dim_score = 0.0
    if is_high_card_single_id:
        excluded.add("dimension")
        exclusion_reasons.append(
            "Single-column candidate key uniquely identifies every row and is excluded as a grouping dimension."
        )
    else:
        if "temporal" in scores:
            dim_score = max(dim_score, 0.75)
            supporting.append("Temporal column can also serve as a grouping dimension across time periods.")
        if "status" in scores:
            dim_score = max(dim_score, 0.75)
            supporting.append("Status/boolean column can serve as a categorical grouping dimension.")
        if "geographic" in scores and not (name_is_lat or name_is_lon):
            dim_score = max(dim_score, 0.70)
            supporting.append("Non-coordinate geographic column can serve as a grouping dimension.")
        if (logical_type in {"categorical", "boolean"} or is_boolean) and "text" not in scores:
            if not (strong_identifier and uniqueness_ratio is not None and uniqueness_ratio >= 0.95 and non_null_count > 10):
                dim_score = max(dim_score, 0.80 if not is_boolean else 0.78)
                supporting.append(
                    f"Prepared profile indicates {logical_type or 'boolean'} column suitable for categorical grouping."
                )
        if numeric_encoded_category:
            dim_score = max(dim_score, 0.65)
            supporting.append("Low-cardinality integer column is a candidate grouping dimension.")
        if is_string and logical_type is None and "text" not in scores and "identifier" not in scores:
            dim_score = max(dim_score, 0.50)
            warnings.append("Logical type metadata unavailable for string column; dimension role is tentative.")
        if dim_score >= _ROLE_THRESHOLD:
            scores["dimension"] = _clamp_score(dim_score)

    if "text" in scores:
        if "dimension" in scores and scores["dimension"] < 0.70:
            scores.pop("dimension", None)
        excluded.add("temporal")
        exclusion_reasons.append("Free-text column is not classified as temporal without datetime evidence.")

    if used_name_hint:
        evidence_sources.append("column_name_hint")

    # Resolve final roles deterministically
    if not scores:
        return ColumnRoleAssessment(
            table_name=table_name,
            column_name=name,
            position=position,
            physical_type=physical_type,
            arrow_type=arrow_type,
            logical_type=logical_type,
            semantic_type=semantic_type,
            primary_role="unknown",
            roles=["unknown"],
            excluded_roles=sorted(excluded, key=lambda r: _ROLE_ORDER[r]),
            classification_status="unknown",
            confidence=None,
            confidence_level="unknown",
            evidence_sources=list(dict.fromkeys(evidence_sources)),
            supporting_evidence=list(dict.fromkeys(supporting)),
            exclusion_reasons=list(dict.fromkeys(exclusion_reasons)),
            warnings=list(dict.fromkeys([*warnings, "Insufficient evidence to assign a concrete analytical role."])),
            is_candidate_key_member=is_single_candidate_key or is_composite_candidate_key,
            is_relationship_key_member=is_relationship_key,
            null_count=null_count,
            missing_percentage=missing_percentage,
            unique_count=unique_count,
            uniqueness_ratio=uniqueness_ratio,
            constant=constant,
            low_cardinality=low_cardinality,
            invalid_datetime_count=invalid_datetime_count,
        )

    ordered_roles = sorted(
        scores.keys(),
        key=lambda role: (-scores[role], _ROLE_ORDER[role]),
    )
    primary_role = ordered_roles[0]
    primary_score = scores[primary_role]

    # Ensure disjointness between assigned and excluded roles.
    final_excluded = sorted(
        (role for role in excluded if role not in ordered_roles),
        key=lambda role: _ROLE_ORDER[role],
    )

    # Mark ambiguous when top score is low/borderline or conflicting signals exist.
    ambiguous = (
        primary_score < 0.60
        or (numeric_encoded_category and "measure" in ordered_roles and "dimension" in ordered_roles)
        or ("geographic" in ordered_roles and "status" in ordered_roles and name_is_geo_state)
        or (geographic_kind in {"latitude", "longitude"} and geographic_range_valid is not True)
        or (
            "identifier" in ordered_roles
            and is_integer
            and not is_single_candidate_key
            and not is_relationship_key
            and primary_score < 0.70
        )
    )
    status: RoleClassificationStatus = "ambiguous" if ambiguous else "assigned"

    return ColumnRoleAssessment(
        table_name=table_name,
        column_name=name,
        position=position,
        physical_type=physical_type,
        arrow_type=arrow_type,
        logical_type=logical_type,
        semantic_type=semantic_type,
        primary_role=primary_role,
        roles=ordered_roles,
        excluded_roles=final_excluded,
        classification_status=status,
        confidence=primary_score,
        confidence_level=confidence_band(primary_score),
        evidence_sources=list(dict.fromkeys(evidence_sources)),
        supporting_evidence=list(dict.fromkeys(supporting)),
        exclusion_reasons=list(dict.fromkeys(exclusion_reasons)),
        warnings=list(dict.fromkeys(warnings)),
        is_candidate_key_member=is_single_candidate_key or is_composite_candidate_key,
        is_relationship_key_member=is_relationship_key,
        null_count=null_count,
        missing_percentage=missing_percentage,
        unique_count=unique_count,
        uniqueness_ratio=uniqueness_ratio,
        constant=constant,
        low_cardinality=low_cardinality,
        invalid_datetime_count=invalid_datetime_count,
        geographic_kind=geographic_kind,
        geographic_range_valid=geographic_range_valid,
    )


def classify_table_columns(
    *,
    table_understanding: TableUnderstanding,
    manifest_table: PreparedTableManifest,
    prepared_table_profile: Mapping[str, Any] | None,
    original_table_profile: TableProfile | None = None,
    relationship_key_columns: Sequence[str] = (),
    bounded_samples: Mapping[str, Sequence[Any]] | None = None,
) -> list[ColumnRoleAssessment]:
    """Classify all prepared columns in one table using metadata-first rules."""
    single_keys = {
        key.column_names[0]
        for key in table_understanding.candidate_keys
        if key.key_type == "single"
    }
    composite_keys = {
        column_name
        for key in table_understanding.candidate_keys
        if key.key_type == "composite"
        for column_name in key.column_names
    }
    near_unique_keys = {
        column_name
        for key in table_understanding.near_unique_candidates
        for column_name in key.column_names
    }
    rel_keys = set(relationship_key_columns)

    prepared_cols_by_pos: dict[int, Mapping[str, Any]] = {}
    if isinstance(prepared_table_profile, Mapping):
        raw_columns = prepared_table_profile.get("columns")
        if isinstance(raw_columns, Sequence) and not isinstance(raw_columns, (str, bytes)):
            for col in raw_columns:
                if isinstance(col, Mapping) and isinstance(col.get("position"), int) and not isinstance(col.get("position"), bool):
                    prepared_cols_by_pos[col["position"]] = col

    original_cols_by_pos: dict[int, ColumnProfile] = {}
    if original_table_profile is not None:
        for col in original_table_profile.columns:
            original_cols_by_pos[col.position] = col

    assessments: list[ColumnRoleAssessment] = []
    for manifest_col in sorted(manifest_table.column_schema, key=lambda col: col.position):
        sample = bounded_samples.get(manifest_col.name) if bounded_samples is not None else None
        assessments.append(
            _classify_single_column(
                table_name=table_understanding.table_name,
                row_count=manifest_table.row_count,
                manifest_col=manifest_col,
                prepared_col=prepared_cols_by_pos.get(manifest_col.position),
                original_col=original_cols_by_pos.get(manifest_col.position),
                is_single_candidate_key=manifest_col.name in single_keys,
                is_composite_candidate_key=manifest_col.name in composite_keys,
                is_near_unique_key=manifest_col.name in near_unique_keys,
                is_relationship_key=manifest_col.name in rel_keys,
                bounded_sample=sample,
            )
        )
    return assessments
