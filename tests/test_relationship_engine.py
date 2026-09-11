"""Behavioral tests for the deterministic relationship inference engine."""

from __future__ import annotations

import json
from pprint import pprint
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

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


def test_forced_approximate_mode_is_bounded_and_json_serializable() -> None:
    tables = {
        "parent": pd.DataFrame({"parent_id": range(2000)}),
        "child": pd.DataFrame({"parent_id": range(2000)}),
    }
    config = RelationshipConfig(
        maximum_exact_distinct_values=10,
        target_sample_distinct_values=200,
    )

    result = _infer(tables, config=config)
    relationship = result["relationships"][0]
    measurement = relationship["measurement"]

    assert measurement["measurement_mode"] == "approximate"
    assert measurement["sampled_parent_count"] <= config.target_sample_distinct_values
    assert measurement["sampled_child_count"] <= config.target_sample_distinct_values
    json.dumps(result)


def test_large_one_to_many_relationship_is_discovered_approximately() -> None:
    parent_ids = list(range(5000))
    child_ids = [value for value in parent_ids for _ in range(2)]
    tables = {
        "parent": pd.DataFrame({"parent_id": parent_ids}),
        "child": pd.DataFrame({"parent_id": child_ids}),
    }
    config = RelationshipConfig(
        maximum_exact_distinct_values=10,
        target_sample_distinct_values=1000,
    )

    result = _infer(tables, config=config)
    relationship = result["relationships"][0]
    measurement = relationship["measurement"]

    assert ("parent", "parent_id", "child", "parent_id") in _relationship_keys(result)
    assert relationship["relationship_type"] == "one_to_many"
    assert measurement["measurement_mode"] == "approximate"
    assert measurement["child_coverage"] > 0.75


def test_large_disjoint_columns_have_no_approximate_relationship() -> None:
    tables = {
        "first": pd.DataFrame({"first_id": range(5000)}),
        "second": pd.DataFrame({"second_id": range(10000, 15000)}),
    }
    config = RelationshipConfig(
        maximum_exact_distinct_values=10,
        target_sample_distinct_values=1000,
    )

    result = _infer(tables, config=config)

    assert result == {"relationship_count": 0, "relationships": []}


def test_unrelated_approximate_columns_do_not_destroy_pair_overlap() -> None:
    parent_ids = list(range(2000))
    tables = {
        "parent": pd.DataFrame({"parent_id": parent_ids}),
        "child": pd.DataFrame({"parent_id": parent_ids}),
        "unrelated": pd.DataFrame({"other_id": range(10000, 14000)}),
    }
    config = RelationshipConfig(
        maximum_exact_distinct_values=10,
        target_sample_distinct_values=200,
    )

    result = _infer(tables, config=config)

    assert ("parent", "parent_id", "child", "parent_id") in _relationship_keys(result)
    relationship = next(
        relationship
        for relationship in result["relationships"]
        if relationship["parent_table"] == "parent"
        and relationship["child_table"] == "child"
    )
    assert relationship["measurement"]["measurement_mode"] == "approximate"
    assert relationship["measurement"]["sampled_parent_count"] <= config.target_sample_distinct_values
    assert relationship["measurement"]["sampled_child_count"] <= config.target_sample_distinct_values


def test_large_partial_overlap_has_reasonable_approximate_coverage() -> None:
    parent_ids = list(range(5000))
    child_ids = list(range(3000)) + list(range(10000, 12000))
    tables = {
        "parent": pd.DataFrame({"parent_id": parent_ids}),
        "child": pd.DataFrame({"parent_id": child_ids}),
    }
    config = RelationshipConfig(
        maximum_exact_distinct_values=10,
        target_sample_distinct_values=1000,
        minimum_score=0.5,
        medium_confidence=0.5,
    )

    result = _infer(tables, config=config)
    relationship = result["relationships"][0]
    measurement = relationship["measurement"]

    assert measurement["measurement_mode"] == "approximate"
    assert measurement["child_coverage"] == pytest.approx(0.6, abs=0.15)
    assert measurement["child_coverage_estimate"] == pytest.approx(0.6, abs=0.15)


def test_approximate_measurement_is_deterministic() -> None:
    tables = {
        "parent": pd.DataFrame({"parent_id": range(4000)}),
        "child": pd.DataFrame({"parent_id": [value for value in range(4000) for _ in range(2)]}),
    }
    config = RelationshipConfig(
        maximum_exact_distinct_values=10,
        target_sample_distinct_values=500,
    )

    assert _infer(tables, config=config) == _infer(tables, config=config)


def test_approximate_mode_excludes_null_child_values() -> None:
    tables = {
        "parent": pd.DataFrame({"parent_id": range(2000)}),
        "child": pd.DataFrame({"parent_id": list(range(1000)) + [None] * 1000}),
    }
    config = RelationshipConfig(
        maximum_exact_distinct_values=10,
        target_sample_distinct_values=300,
    )

    result = _infer(tables, config=config)
    relationship = result["relationships"][0]
    measurement = relationship["measurement"]

    assert measurement["measurement_mode"] == "approximate"
    assert measurement["child_non_null_count"] == 1000
    assert measurement["child_coverage"] > 0.75


def _load_olist_tables() -> dict[str, pd.DataFrame]:
    input_directory = _project_root() / "data" / "input" / "olist"
    tables: dict[str, pd.DataFrame] = {}
    for source in discover_sources(input_directory):
        tables.update(load_source(source)["tables"])
    return tables


def test_olist_relationships_remain_discoverable_in_approximate_mode() -> None:
    tables = _load_olist_tables()
    config = RelationshipConfig(
        maximum_exact_distinct_values=10,
        target_sample_distinct_values=10_000,
    )

    result = _infer(tables, config=config)
    relationship_keys = _relationship_keys(result)
    expected = {
        ("olist_customers_dataset", "customer_id", "olist_orders_dataset", "customer_id"),
        ("olist_orders_dataset", "order_id", "olist_order_items_dataset", "order_id"),
        ("olist_products_dataset", "product_id", "olist_order_items_dataset", "product_id"),
        ("olist_sellers_dataset", "seller_id", "olist_order_items_dataset", "seller_id"),
    }

    assert expected <= relationship_keys
    assert all(
        relationship["measurement"]["measurement_mode"] == "approximate"
        for relationship in result["relationships"]
    )


def test_imdb_remains_without_relationships_in_approximate_mode() -> None:
    input_directory = _project_root() / "data" / "input" / "imdb"
    loaded = load_source(discover_sources(input_directory)[0])
    config = RelationshipConfig(
        minimum_distinct_values=2,
        maximum_exact_distinct_values=1,
        target_sample_distinct_values=500,
    )

    result = _infer(loaded["tables"], config=config)

    assert result == {"relationship_count": 0, "relationships": []}
