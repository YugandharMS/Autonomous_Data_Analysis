"""Synthetic unit tests for Phase 2 Component 2: analytical column-role classifier."""

from __future__ import annotations

from analytics.column_role_classifier import classify_table_columns
from analytics.table_understanding import understand_table
from schemas.prepared_data_schema import PreparedColumnSchema, PreparedTableManifest


def _build_table(
    columns_spec: list[dict],
    *,
    table_name: str = "dataset",
    row_count: int = 100,
    single_key_positions: list[int] | None = None,
    rel_key_columns: list[str] = (),
    bounded_samples: dict[str, list] | None = None,
):
    manifest_cols = []
    profile_cols = []
    for pos, spec in enumerate(columns_spec):
        null_count = spec.get("null_count", 0)
        manifest_cols.append(
            PreparedColumnSchema(
                position=pos,
                name=spec["name"],
                original_name=spec["name"],
                pandas_dtype=spec["pandas_dtype"],
                arrow_type=spec["arrow_type"],
                null_count=null_count,
                has_nulls=null_count > 0,
                semantic_type=spec.get("semantic_type"),
                source_column_id=f"{table_name}::column::{pos}",
            )
        )
        pcol = {
            "name": spec["name"],
            "position": pos,
            "logical_type": spec.get("logical_type"),
            "semantic_type": spec.get("semantic_type"),
            "missing_percentage": spec.get("missing_percentage", (null_count / row_count * 100.0) if row_count else 0.0),
            "unique_count": spec.get("unique_count"),
            "uniqueness_ratio": spec.get("uniqueness_ratio"),
            "constant": spec.get("constant", False),
            "low_cardinality": spec.get("low_cardinality", False),
            "invalid_datetime_count": spec.get("invalid_datetime_count", 0),
        }
        if "statistics" in spec:
            pcol["statistics"] = spec["statistics"]
        profile_cols.append(pcol)

    manifest = PreparedTableManifest(
        logical_table_name=table_name,
        path="prepared_data/table_0001.parquet",
        format="parquet",
        row_count=row_count,
        column_count=len(manifest_cols),
        file_size_bytes=512,
        sha256="b" * 64,
        schema=manifest_cols,
        source_reference=f"{table_name}.csv",
    )
    prepared_profile = {
        "table_name": table_name,
        "row_count": row_count,
        "column_count": len(manifest_cols),
        "duplicate_row_count": 0,
        "duplicate_row_percentage": 0.0,
        "candidate_keys": [
            {
                "column_positions": [pos],
                "confidence": 1.0,
                "evidence": {"exact_verification": True, "uniqueness_ratio": 1.0, "completeness_ratio": 1.0},
            }
            for pos in (single_key_positions or [])
        ],
        "near_unique_candidates": [],
        "candidate_key_analysis": {"status": "complete"},
        "columns": profile_cols,
    }
    understanding = understand_table(
        table_name=table_name,
        manifest_table=manifest,
        prepared_table_profile=prepared_profile,
    )
    roles = classify_table_columns(
        table_understanding=understanding,
        manifest_table=manifest,
        prepared_table_profile=prepared_profile,
        relationship_key_columns=rel_key_columns,
        bounded_samples=bounded_samples,
    )
    return {r.column_name: r for r in roles}


def test_integer_identifier_is_excluded_from_measure():
    roles = _build_table(
        [
            {
                "name": "x_pk",
                "pandas_dtype": "int64",
                "arrow_type": "int64",
                "logical_type": "numeric",
                "semantic_type": "numerical_measure",
                "unique_count": 100,
                "uniqueness_ratio": 1.0,
            }
        ],
        single_key_positions=[0],
    )
    col = roles["x_pk"]
    assert "identifier" in col.roles
    assert "measure" not in col.roles
    assert "measure" in col.excluded_roles
    assert col.is_candidate_key_member is True
    assert col.classification_status == "assigned"


def test_unknown_domain_column_names_classify_by_evidence():
    roles = _build_table(
        [
            {
                "name": "alpha_99",
                "pandas_dtype": "float64",
                "arrow_type": "double",
                "logical_type": "numeric",
                "semantic_type": "numerical_measure",
                "unique_count": 88,
                "uniqueness_ratio": 0.88,
            },
            {
                "name": "omega_ref",
                "pandas_dtype": "str",
                "arrow_type": "large_string",
                "logical_type": "categorical",
                "semantic_type": "categorical",
                "unique_count": 100,
                "uniqueness_ratio": 1.0,
            },
            {
                "name": "zeta_grp",
                "pandas_dtype": "str",
                "arrow_type": "large_string",
                "logical_type": "categorical",
                "semantic_type": "categorical",
                "unique_count": 5,
                "uniqueness_ratio": 0.05,
                "low_cardinality": True,
            },
        ],
        rel_key_columns=["omega_ref"],
    )
    assert roles["alpha_99"].primary_role == "measure"
    assert roles["omega_ref"].primary_role == "identifier"
    assert "measure" not in roles["omega_ref"].roles
    assert roles["zeta_grp"].primary_role == "dimension"


def test_temporal_status_text_geographic_and_multirole_columns():
    roles = _build_table(
        [
            {
                "name": "recorded_at",
                "pandas_dtype": "datetime64[ns]",
                "arrow_type": "timestamp[ns]",
                "logical_type": "datetime",
                "semantic_type": "datetime",
                "unique_count": 90,
                "uniqueness_ratio": 0.9,
            },
            {
                "name": "workflow_status",
                "pandas_dtype": "str",
                "arrow_type": "large_string",
                "logical_type": "categorical",
                "semantic_type": "categorical",
                "unique_count": 4,
                "uniqueness_ratio": 0.04,
                "low_cardinality": True,
            },
            {
                "name": "notes_body",
                "pandas_dtype": "str",
                "arrow_type": "large_string",
                "logical_type": "text",
                "semantic_type": "text",
                "unique_count": 95,
                "uniqueness_ratio": 0.95,
            },
            {
                "name": "city",
                "pandas_dtype": "str",
                "arrow_type": "large_string",
                "logical_type": "categorical",
                "semantic_type": "categorical",
                "unique_count": 20,
                "uniqueness_ratio": 0.2,
            },
            {
                "name": "latitude",
                "pandas_dtype": "float64",
                "arrow_type": "double",
                "logical_type": "numeric",
                "semantic_type": "numerical_measure",
                "unique_count": 70,
                "uniqueness_ratio": 0.7,
                "statistics": {"minimum": -33.8, "maximum": 51.5},
            },
        ]
    )
    assert "temporal" in roles["recorded_at"].roles
    assert "dimension" in roles["recorded_at"].roles
    assert "status" in roles["workflow_status"].roles
    assert "dimension" in roles["workflow_status"].roles
    assert roles["notes_body"].primary_role == "text"
    assert "measure" not in roles["notes_body"].roles
    assert "geographic" in roles["city"].roles
    assert "dimension" in roles["city"].roles
    assert "geographic" in roles["latitude"].roles
    assert roles["latitude"].confidence_level == "high"


def test_ambiguous_encoded_integer_and_unknown_all_null_column():
    roles = _build_table(
        [
            {
                "name": "flag_code",
                "pandas_dtype": "int64",
                "arrow_type": "int64",
                "logical_type": "numeric",
                "semantic_type": "code",
                "unique_count": 3,
                "uniqueness_ratio": 0.03,
                "low_cardinality": True,
            },
            {
                "name": "empty_attr",
                "pandas_dtype": "object",
                "arrow_type": "null",
                "null_count": 100,
            },
            {
                "name": "mystery_bin",
                "pandas_dtype": "int64",
                "arrow_type": "int64",
                "logical_type": "numeric",
                "semantic_type": "numerical_measure",
                "unique_count": 4,
                "uniqueness_ratio": 0.04,
                "low_cardinality": True,
            },
        ]
    )
    assert "measure" not in roles["flag_code"].roles
    assert "measure" in roles["flag_code"].excluded_roles
    assert roles["empty_attr"].primary_role == "unknown"
    assert roles["empty_attr"].classification_status == "unknown"
    assert roles["empty_attr"].confidence is None
    assert roles["mystery_bin"].classification_status == "ambiguous"
    assert "dimension" in roles["mystery_bin"].roles


def test_bounded_sample_evidence_records_source_without_mutating_input():
    sample = ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05"]
    original_snapshot = list(sample)
    roles = _build_table(
        [
            {
                "name": "event_marker",
                "pandas_dtype": "str",
                "arrow_type": "large_string",
                "logical_type": "categorical",
                "unique_count": 50,
                "uniqueness_ratio": 0.5,
            }
        ],
        bounded_samples={"event_marker": sample},
    )
    assert "temporal" in roles["event_marker"].roles
    assert "bounded_value_sample" in roles["event_marker"].evidence_sources
    assert sample == original_snapshot


# ---------------------------------------------------------------------------
# Phase 2.1 Issue 3: Geographic coordinate classification regression tests
# ---------------------------------------------------------------------------


def test_latitude_coordinate_is_excluded_from_measure():
    roles = _build_table(
        [
            {
                "name": "latitude",
                "pandas_dtype": "float64",
                "arrow_type": "double",
                "logical_type": "numeric",
                "semantic_type": "numerical_measure",
                "unique_count": 75,
                "uniqueness_ratio": 0.75,
                "statistics": {"minimum": -34.0, "maximum": 48.9},
            }
        ]
    )
    col = roles["latitude"]
    assert col.primary_role == "geographic"
    assert col.geographic_kind == "latitude"
    assert col.geographic_range_valid is True
    assert "measure" not in col.roles
    assert "measure" in col.excluded_roles


def test_longitude_coordinate_is_excluded_from_measure():
    roles = _build_table(
        [
            {
                "name": "longitude",
                "pandas_dtype": "float64",
                "arrow_type": "double",
                "logical_type": "numeric",
                "semantic_type": "numerical_measure",
                "unique_count": 82,
                "uniqueness_ratio": 0.82,
                "statistics": {"minimum": -122.4, "maximum": 139.7},
            }
        ]
    )
    col = roles["longitude"]
    assert col.primary_role == "geographic"
    assert col.geographic_kind == "longitude"
    assert col.geographic_range_valid is True
    assert "measure" not in col.roles
    assert "measure" in col.excluded_roles


def test_ordinary_numeric_in_coordinate_range_is_not_geographic():
    roles = _build_table(
        [
            {
                "name": "ambient_temp_c",
                "pandas_dtype": "float64",
                "arrow_type": "double",
                "logical_type": "numeric",
                "semantic_type": "numerical_measure",
                "unique_count": 70,
                "uniqueness_ratio": 0.70,
                "statistics": {"minimum": -15.0, "maximum": 42.5},
            }
        ]
    )
    col = roles["ambient_temp_c"]
    assert col.primary_role == "measure"
    assert "geographic" not in col.roles
    assert col.geographic_kind is None


def test_out_of_range_latitude_marks_range_invalid_and_ambiguous():
    roles = _build_table(
        [
            {
                "name": "latitude",
                "pandas_dtype": "float64",
                "arrow_type": "double",
                "logical_type": "numeric",
                "semantic_type": "numerical_measure",
                "unique_count": 70,
                "uniqueness_ratio": 0.70,
                "statistics": {"minimum": -110.0, "maximum": 125.0},
            }
        ]
    )
    col = roles["latitude"]
    assert col.geographic_kind == "latitude"
    assert col.geographic_range_valid is False
    assert col.classification_status == "ambiguous"
