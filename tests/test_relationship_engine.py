"""Behavioral tests for the deterministic relationship inference engine."""

from __future__ import annotations

from pprint import pprint
from pathlib import Path
from typing import Any

import pandas as pd

from tools.data_loader import discover_sources, load_source
from tools.profiler import profile_tables
from tools.relationship_engine import RelationshipConfig, infer_relationships


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _infer(
    tables: dict[str, pd.DataFrame],
    config: RelationshipConfig | None = None,
) -> dict[str, Any]:
    profiles = profile_tables(tables)
    return infer_relationships(tables, profiles, config=config)


def _relationship_keys(result: dict[str, Any]) -> set[tuple[str, str, str, str]]:
    return {
        (
            relationship["parent_table"],
            relationship["parent_columns"][0],
            relationship["child_table"],
            relationship["child_columns"][0],
        )
        for relationship in result["relationships"]
    }


def test_olist_known_relationships() -> None:
    """The real Olist tables expose the expected strong key relationships."""
    input_directory = _project_root() / "data" / "input" / "olist"
    sources = discover_sources(input_directory)
    loaded_sources = [load_source(source) for source in sources]
    tables: dict[str, pd.DataFrame] = {}
    for loaded in loaded_sources:
        tables.update(loaded["tables"])

    result = _infer(tables)
    print("\n[relationship diagnostics: Olist]")
    print(f"relationship_count: {result['relationship_count']}")
    for relationship in result["relationships"]:
        print("relationship:")
        print(f"  parent_table: {relationship['parent_table']}")
        print(f"  parent_columns: {relationship['parent_columns']}")
        print(f"  child_table: {relationship['child_table']}")
        print(f"  child_columns: {relationship['child_columns']}")
        print(f"  relationship_type: {relationship['relationship_type']}")
        print(f"  confidence: {relationship['confidence']}")
        print(f"  confidence_level: {relationship['confidence_level']}")
        print("  evidence:")
        pprint(relationship["evidence"], indent=4, sort_dicts=False, width=120)
        print("  measurement:")
        pprint(relationship["measurement"], indent=4, sort_dicts=False, width=120)
    relationship_keys = _relationship_keys(result)
    expected = {
        ("olist_customers_dataset", "customer_id", "olist_orders_dataset", "customer_id"),
        ("olist_orders_dataset", "order_id", "olist_order_items_dataset", "order_id"),
        ("olist_products_dataset", "product_id", "olist_order_items_dataset", "product_id"),
        ("olist_sellers_dataset", "seller_id", "olist_order_items_dataset", "seller_id"),
    }
    assert expected <= relationship_keys
    assert result["relationship_count"] == len(result["relationships"])
    for relationship in result["relationships"]:
        assert 0 <= relationship["confidence"] <= 1
        assert relationship["confidence_level"] in {"high", "medium"}
        assert relationship["relationship_type"] in {"one_to_many", "one_to_one"}
        assert relationship["measurement"]["measurement_mode"] in {"exact", "sampled"}


def test_imdb_does_not_produce_relationships() -> None:
    """A single text table must not produce a relationship."""
    input_directory = _project_root() / "data" / "input" / "imdb"
    sources = discover_sources(input_directory)
    loaded = load_source(sources[0])
    tables = loaded["tables"]

    result = _infer(tables)
    assert result == {"relationship_count": 0, "relationships": []}


def test_exact_one_to_many_relationship() -> None:
    tables = {
        "parent": pd.DataFrame({"parent_id": [101, 102, 103, 104, 105]}),
        "child": pd.DataFrame({"parent_id": [101, 101, 102, 103, 104, 105]}),
    }

    result = _infer(tables)
    assert ("parent", "parent_id", "child", "parent_id") in _relationship_keys(result)
    relationship = result["relationships"][0]
    assert relationship["relationship_type"] == "one_to_many"
    assert relationship["measurement"]["child_coverage"] == 1.0
    assert relationship["measurement"]["parent_coverage"] == 1.0


def test_partial_overlap_is_measured_and_can_be_tuned() -> None:
    tables = {
        "parent": pd.DataFrame({"parent_id": [101, 102, 103, 104, 105]}),
        "child": pd.DataFrame({"parent_id": [101, 102, 103, 999, 999]}),
    }
    config = RelationshipConfig(minimum_score=0.5, medium_confidence=0.5)

    result = _infer(tables, config=config)
    assert result["relationship_count"] == 1
    measurement = result["relationships"][0]["measurement"]
    assert 0 < measurement["child_coverage"] < 1
    assert 0 < measurement["parent_coverage"] < 1


def test_null_child_values_are_excluded_from_key_coverage() -> None:
    tables = {
        "parent": pd.DataFrame({"parent_id": [101, 102, 103, 104, 105]}),
        "child": pd.DataFrame({"parent_id": [101, 102, None, 102, None]}),
    }

    result = _infer(tables)
    relationship = next(
        relationship
        for relationship in result["relationships"]
        if relationship["parent_table"] == "parent"
    )
    measurement = relationship["measurement"]
    assert measurement["child_non_null_count"] == 3
    assert measurement["child_coverage"] == 1.0


def test_duplicate_parent_values_reduce_confidence() -> None:
    clean_tables = {
        "parent": pd.DataFrame({"parent_id": [101, 102, 103, 104, 105]}),
        "child": pd.DataFrame({"parent_id": [101, 102, 103, 104, 105]}),
    }
    duplicate_tables = {
        "parent": pd.DataFrame({"parent_id": [101, 101, 102, 103, 104]}),
        "child": pd.DataFrame({"parent_id": [101, 102, 103, 104, 101]}),
    }

    clean_confidence = _infer(clean_tables)["relationships"][0]["confidence"]
    duplicate_result = _infer(duplicate_tables)
    print("\n[relationship diagnostics: duplicate parent]")
    pprint(duplicate_result, sort_dicts=False, width=120)
    duplicate_relationship = duplicate_result["relationships"][0]
    assert duplicate_relationship["parent_table"] == "parent"
    assert duplicate_relationship["confidence"] < clean_confidence
    assert duplicate_relationship["evidence"]["parent_uniqueness"] < 1.0


def test_shared_low_cardinality_domain_is_not_a_relationship() -> None:
    tables = {
        "first": pd.DataFrame({"status": ["A", "B", "C", "A", "B"]}),
        "second": pd.DataFrame({"category": ["A", "B", "C", "C", "A"]}),
    }

    result = _infer(tables)
    assert result["relationship_count"] == 0


def test_different_names_can_use_strong_value_evidence() -> None:
    tables = {
        "parent": pd.DataFrame({"source_code": [101, 102, 103, 104, 105]}),
        "child": pd.DataFrame({"external_code": [101, 101, 102, 103, 104, 105]}),
    }

    result = _infer(tables)
    assert ("parent", "source_code", "child", "external_code") in _relationship_keys(result)


def test_incompatible_types_are_rejected() -> None:
    tables = {
        "dates": pd.DataFrame({"event_date": pd.to_datetime(["2024-01-01"] * 5)}),
        "numbers": pd.DataFrame({"event_date": [1, 2, 3, 4, 5]}),
    }

    result = _infer(tables)
    assert result["relationship_count"] == 0


def test_inference_is_deterministic() -> None:
    tables = {
        "parent": pd.DataFrame({"parent_id": [101, 102, 103, 104, 105]}),
        "child": pd.DataFrame({"parent_id": [101, 101, 102, 103, 104, 105]}),
    }

    assert _infer(tables) == _infer(tables)


def test_inference_does_not_mutate_dataframes() -> None:
    tables = {
        "parent": pd.DataFrame({"parent_id": [101, 102, 103, 104, 105]}),
        "child": pd.DataFrame({"parent_id": [101, 101, 102, 103, 104, 105]}),
    }
    original = {name: frame.copy(deep=True) for name, frame in tables.items()}

    _infer(tables)

    for name, dataframe in tables.items():
        pd.testing.assert_frame_equal(dataframe, original[name])
