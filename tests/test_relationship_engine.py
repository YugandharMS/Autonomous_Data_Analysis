"""Behavioral tests for the deterministic relationship inference engine."""

from __future__ import annotations

import copy
import json
from pprint import pprint
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import tools.relationship_engine as relationship_engine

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


def _infer_with_logical_type_overrides(
    tables: dict[str, pd.DataFrame],
    logical_type_overrides: dict[tuple[str, str], str],
    config: RelationshipConfig | None = None,
) -> dict[str, Any]:
    profiles = copy.deepcopy(profile_tables(tables))
    for profile in profiles.get("tables", []):
        table_name = profile.get("table_name")
        for column in profile.get("columns", []):
            override = logical_type_overrides.get((str(table_name), str(column.get("name"))))
            if override is None:
                continue
            column["logical_type"] = override
            column["role_hints"] = [override]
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


def _composite_relationship_keys(result: dict[str, Any]) -> set[tuple[str, tuple[str, ...], str, tuple[str, ...]]]:
    return {
        (
            relationship["parent_table"],
            tuple(relationship["parent_columns"]),
            relationship["child_table"],
            tuple(relationship["child_columns"]),
        )
        for relationship in result["composite_relationships"]
    }


def _self_relationship_keys(result: dict[str, Any]) -> set[tuple[str, str, str, str]]:
    return {
        (
            relationship["parent_table"],
            relationship["parent_columns"][0],
            relationship["child_table"],
            relationship["child_columns"][0],
        )
        for relationship in result["self_relationships"]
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
    assert relationship["confidence_level"] == "high"
    assert relationship["evidence"]["classification"] == "confirmed"
    assert relationship["evidence"]["parent_candidate_key"] is True
    assert relationship["measurement"]["child_coverage"] == 1.0
    assert relationship["measurement"]["parent_coverage"] == 1.0


def test_partial_overlap_is_measured_and_can_be_tuned() -> None:
    tables = {
        "parent": pd.DataFrame({"parent_id": [101, 102, 103, 104, 105]}),
        "child": pd.DataFrame({"parent_id": [101, 102, 103, 999, 999]}),
    }
    config = RelationshipConfig(
        minimum_score=0.5,
        medium_confidence=0.5,
        minimum_likely_child_coverage=0.5,
    )

    result = _infer(tables, config=config)
    assert result["relationship_count"] == 1
    measurement = result["relationships"][0]["measurement"]
    assert 0 < measurement["child_coverage"] < 1
    assert 0 < measurement["parent_coverage"] < 1
    assert result["relationships"][0]["evidence"]["classification"] == "likely"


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
    duplicate_result = _infer(
        duplicate_tables,
        config=RelationshipConfig(enable_review_candidates=True),
    )
    print("\n[relationship diagnostics: duplicate parent]")
    pprint(duplicate_result, sort_dicts=False, width=120)
    assert duplicate_result["relationship_count"] == 0
    duplicate_relationship = duplicate_result["review_candidates"][0]
    assert duplicate_relationship["evidence"]["classification"] == "possible"
    assert duplicate_relationship["evidence"]["parent_candidate_key"] is False
    assert duplicate_relationship["confidence"] < clean_confidence
    assert duplicate_relationship["evidence"]["parent_uniqueness"] < 1.0


def test_shared_low_cardinality_domain_is_not_a_relationship() -> None:
    tables = {
        "first": pd.DataFrame({"status": ["A", "B", "C", "A", "B"]}),
        "second": pd.DataFrame({"category": ["A", "B", "C", "C", "A"]}),
    }

    result = _infer(tables)
    assert result["relationship_count"] == 0


def test_different_names_are_not_confirmed_by_value_overlap_alone() -> None:
    tables = {
        "parent": pd.DataFrame({"source_code": [101, 102, 103, 104, 105]}),
        "child": pd.DataFrame({"external_code": [101, 101, 102, 103, 104, 105]}),
    }

    result = _infer(
        tables,
        config=RelationshipConfig(enable_review_candidates=True),
    )
    assert result["relationships"] == []
    assert result["review_candidates"][0]["evidence"]["classification"] == "possible"
    assert result["review_candidates"][0]["evidence"]["naming_compatibility"] is False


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
        minimum_likely_child_coverage=0.5,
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


def test_exact_composite_one_to_many() -> None:
    tables = {
        "parent": pd.DataFrame(
            {
                "country_code": ["IN", "IN", "US", "US", "UK"],
                "customer_number": [1, 2, 1, 2, 1],
            }
        ),
        "child": pd.DataFrame(
            {
                "country_code": ["IN", "IN", "IN", "US", "US", "UK"],
                "customer_number": [1, 1, 2, 1, 2, 1],
            }
        ),
    }
    result = _infer(tables, RelationshipConfig(enable_composite_relationships=True))

    key = ("parent", ("country_code", "customer_number"), "child", ("country_code", "customer_number"))
    assert key in _composite_relationship_keys(result)
    relationship = next(item for item in result["composite_relationships"] if item["parent_table"] == "parent")
    assert relationship["relationship_type"] == "one_to_many"
    assert relationship["measurement"]["measurement_mode"] == "exact"
    assert relationship["measurement"]["child_coverage"] == 1.0
    assert relationship["measurement"]["parent_coverage"] == 1.0


def test_composite_key_works_when_components_are_individually_non_unique() -> None:
    parent = [(region, number) for region in ("A", "B", "C") for number in (1, 2, 3)]
    child = parent + [("A", 1), ("B", 2)]
    tables = {
        "parent": pd.DataFrame(parent, columns=["region", "number"]),
        "child": pd.DataFrame(child, columns=["region", "number"]),
    }
    result = _infer(tables, RelationshipConfig(enable_composite_relationships=True))

    assert ("parent", ("region", "number"), "child", ("region", "number")) in _composite_relationship_keys(result)


def test_composite_one_to_one() -> None:
    rows = [("A", 1), ("A", 2), ("B", 1), ("B", 2), ("C", 1)]
    tables = {
        "parent": pd.DataFrame(rows, columns=["region", "number"]),
        "child": pd.DataFrame(rows, columns=["region", "number"]),
    }
    result = _infer(tables, RelationshipConfig(enable_composite_relationships=True))

    relationship = result["composite_relationships"][0]
    assert relationship["relationship_type"] == "one_to_one"


def test_partial_composite_overlap() -> None:
    parent = [(f"R{index // 10}", index) for index in range(100)]
    child = parent[:70] + [("ORPHAN", index) for index in range(30)]
    tables = {
        "parent": pd.DataFrame(parent, columns=["region", "number"]),
        "child": pd.DataFrame(child, columns=["region", "number"]),
    }
    result = _infer(
        tables,
        RelationshipConfig(
            enable_composite_relationships=True,
            minimum_score=0.5,
            medium_confidence=0.5,
            minimum_likely_child_coverage=0.5,
        ),
    )

    relationship = result["composite_relationships"][0]
    assert 0 < relationship["measurement"]["child_coverage"] < 1
    assert 0 < relationship["measurement"]["parent_coverage"] < 1


def test_composite_null_components_are_excluded() -> None:
    tables = {
        "parent": pd.DataFrame(
            {"country_code": ["A", "A", "B", "B"], "number": [1, 2, 1, 2]}
        ),
        "child": pd.DataFrame(
            {"country_code": ["A", "A", "B", None], "number": [1, None, 1, 2]}
        ),
    }
    result = _infer(tables, RelationshipConfig(enable_composite_relationships=True))

    relationship = result["composite_relationships"][0]
    assert relationship["measurement"]["child_non_null_count"] == 2
    assert relationship["measurement"]["child_coverage"] == 1.0


def test_large_composite_relationship_uses_bounded_approximate_measurement() -> None:
    parent = [(f"R{index % 100}", index) for index in range(2000)]
    child = parent + [(parent[index][0], parent[index][1]) for index in range(500)]
    tables = {
        "parent": pd.DataFrame(parent, columns=["region", "number"]),
        "child": pd.DataFrame(child, columns=["region", "number"]),
    }
    config = RelationshipConfig(
        enable_composite_relationships=True,
        maximum_exact_distinct_values=10,
        target_sample_distinct_values=200,
    )
    result = _infer(tables, config)

    relationship = result["composite_relationships"][0]
    measurement = relationship["measurement"]
    assert measurement["measurement_mode"] == "approximate"
    assert measurement["sampled_parent_count"] <= config.target_sample_distinct_values
    assert measurement["sampled_child_count"] <= config.target_sample_distinct_values
    assert 0 <= relationship["confidence"] <= 1
    json.dumps(result)


def test_composite_approximate_inference_is_deterministic() -> None:
    rows = [(f"R{index % 100}", index) for index in range(2000)]
    tables = {
        "parent": pd.DataFrame(rows, columns=["region", "number"]),
        "child": pd.DataFrame(rows, columns=["region", "number"]),
    }
    config = RelationshipConfig(
        enable_composite_relationships=True,
        maximum_exact_distinct_values=10,
        target_sample_distinct_values=200,
    )

    assert _infer(tables, config) == _infer(tables, config)


def test_disjoint_composite_values_are_rejected() -> None:
    tables = {
        "parent": pd.DataFrame(
            [("A", index) for index in range(20)], columns=["region", "number"]
        ),
        "child": pd.DataFrame(
            [("Z", index) for index in range(20)], columns=["region", "number"]
        ),
    }
    result = _infer(tables, RelationshipConfig(enable_composite_relationships=True))

    assert result["composite_relationship_count"] == 0


def test_unrelated_high_cardinality_table_does_not_break_composite_relationship() -> None:
    rows = [(f"R{index % 100}", index) for index in range(2000)]
    tables = {
        "parent": pd.DataFrame(rows, columns=["region", "number"]),
        "child": pd.DataFrame(rows, columns=["region", "number"]),
        "unrelated": pd.DataFrame(
            [(f"X{index % 100}", index + 10000) for index in range(3000)],
            columns=["region", "number"],
        ),
    }
    config = RelationshipConfig(
        enable_composite_relationships=True,
        maximum_exact_distinct_values=10,
        target_sample_distinct_values=200,
    )
    result = _infer(tables, config)

    assert ("parent", ("region", "number"), "child", ("region", "number")) in _composite_relationship_keys(result)


def test_reversed_child_column_order_preserves_mapping() -> None:
    tables = {
        "parent": pd.DataFrame(
            {"country_code": ["A", "A", "B", "B"], "customer_number": [1, 2, 1, 2]}
        ),
        "child": pd.DataFrame(
            {"customer_number": [1, 2, 1, 2], "country_code": ["A", "A", "B", "B"]}
        ),
    }
    result = _infer(tables, RelationshipConfig(enable_composite_relationships=True))

    assert (
        "parent",
        ("country_code", "customer_number"),
        "child",
        ("country_code", "customer_number"),
    ) in _composite_relationship_keys(result)


def test_low_cardinality_composite_domain_is_not_a_relationship() -> None:
    values = [(region, segment) for region in ("A", "B", "C") for segment in ("X", "Y", "Z")]
    tables = {
        "first": pd.DataFrame(values * 3, columns=["region", "segment"]),
        "second": pd.DataFrame(values * 3, columns=["region_name", "segment_label"]),
    }
    result = _infer(tables, RelationshipConfig(enable_composite_relationships=True))

    assert result["composite_relationship_count"] == 0


def test_composites_are_disabled_by_default() -> None:
    tables = {
        "parent": pd.DataFrame({"region": ["A", "B"], "number": [1, 1]}),
        "child": pd.DataFrame({"region": ["A", "B"], "number": [1, 1]}),
    }
    result = _infer(tables)

    assert set(result) == {"relationship_count", "relationships"}


def test_basic_employee_self_reference() -> None:
    tables = {
        "employees": pd.DataFrame(
            {
                "employee_id": [1, 2, 3, 4, 5],
                "manager_id": [None, 1, 1, 2, 2],
                "name": ["A", "B", "C", "D", "E"],
            }
        )
    }
    result = _infer(tables, RelationshipConfig(enable_self_referential_relationships=True))

    assert ("employees", "employee_id", "employees", "manager_id") in _self_relationship_keys(result)
    relationship = result["self_relationships"][0]
    assert relationship["relationship_kind"] == "self_referential"
    assert relationship["relationship_type"] == "one_to_many"


def test_category_self_reference_is_domain_independent() -> None:
    tables = {
        "categories": pd.DataFrame(
            {
                "category_id": [10, 20, 30, 40],
                "parent_category_id": [None, 10, 10, 20],
                "category_name": ["A", "B", "C", "D"],
            }
        )
    }
    result = _infer(tables, RelationshipConfig(enable_self_referential_relationships=True))

    assert ("categories", "category_id", "categories", "parent_category_id") in _self_relationship_keys(result)


@pytest.mark.parametrize(
    ("singular", "plural"),
    [
        ("employee", "employees"),
        ("category", "categories"),
        ("company", "companies"),
    ],
)
def test_entity_token_matches_common_plural_table_names(singular: str, plural: str) -> None:
    assert relationship_engine._entity_token_matches_table(singular, plural)
    assert relationship_engine._entity_token_matches_table(plural, singular)


def test_self_reference_repeated_child_values_and_nulls() -> None:
    tables = {
        "employees": pd.DataFrame(
            {"employee_id": [1, 2, 3, 4], "manager_id": [None, 1, 1, 2]}
        )
    }
    result = _infer(tables, RelationshipConfig(enable_self_referential_relationships=True))

    relationship = result["self_relationships"][0]
    assert relationship["parent_columns"] == ["employee_id"]
    assert relationship["child_columns"] == ["manager_id"]
    assert relationship["measurement"]["child_non_null_count"] == 3
    assert relationship["measurement"]["child_coverage"] == 1.0


def test_self_reference_never_pairs_a_column_with_itself() -> None:
    tables = {
        "employees": pd.DataFrame(
            {"employee_id": [1, 2, 3, 4], "manager_id": [None, 1, 1, 2]}
        )
    }
    result = _infer(tables, RelationshipConfig(enable_self_referential_relationships=True))

    assert all(
        relationship["parent_columns"] != relationship["child_columns"]
        for relationship in result["self_relationships"]
    )


def test_unrelated_overlapping_same_table_columns_are_rejected() -> None:
    tables = {
        "employees": pd.DataFrame(
            {
                "employee_id": [1, 2, 3, 4, 5],
                "department_code": [1, 2, 1, 2, 1],
                "office_code": [1, 2, 1, 2, 1],
            }
        )
    }
    result = _infer(tables, RelationshipConfig(enable_self_referential_relationships=True))

    assert result["self_relationship_count"] == 0


def test_low_cardinality_same_table_domain_is_rejected() -> None:
    tables = {
        "records": pd.DataFrame(
            {
                "status": ["A", "B", "C", "A", "B", "C"],
                "status_backup": ["A", "B", "C", "A", "B", "C"],
            }
        )
    }
    result = _infer(tables, RelationshipConfig(enable_self_referential_relationships=True))

    assert result["self_relationship_count"] == 0


def test_self_reference_with_weaker_identifier_names() -> None:
    tables = {
        "employees": pd.DataFrame(
            {
                "employee_number": [1, 2, 3, 4, 5],
                "supervisor_number": [None, 1, 1, 2, 2],
            }
        )
    }
    result = _infer(tables, RelationshipConfig(enable_self_referential_relationships=True))

    assert ("employees", "employee_number", "employees", "supervisor_number") in _self_relationship_keys(result)


def test_self_reference_is_deterministic_and_json_serializable() -> None:
    tables = {
        "employees": pd.DataFrame(
            {
                "employee_id": list(range(1000)),
                "manager_id": [None] + [index // 2 for index in range(1, 1000)],
            }
        )
    }
    config = RelationshipConfig(
        enable_self_referential_relationships=True,
        maximum_exact_distinct_values=10,
        target_sample_distinct_values=200,
    )

    first = _infer(tables, config)
    second = _infer(tables, config)
    assert first == second
    assert first["self_relationships"][0]["measurement"]["measurement_mode"] == "approximate"
    assert first["self_relationships"][0]["measurement"]["sampled_parent_count"] <= 200
    json.dumps(first)


def test_self_references_are_disabled_by_default() -> None:
    tables = {
        "employees": pd.DataFrame(
            {"employee_id": [1, 2, 3], "manager_id": [None, 1, 1]}
        )
    }
    result = _infer(tables)

    assert set(result) == {"relationship_count", "relationships"}


def test_self_references_can_be_explicitly_disabled() -> None:
    tables = {
        "employees": pd.DataFrame(
            {"employee_id": [1, 2, 3], "manager_id": [None, 1, 1]}
        )
    }
    result = _infer(tables, RelationshipConfig(enable_self_referential_relationships=False))

    assert set(result) == {"relationship_count", "relationships"}


def test_identifier_like_text_foreign_key_is_discovered() -> None:
    tables = {
        "customers": pd.DataFrame({"customer_code": ["CUST-001", "CUST-002", "CUST-003", "CUST-004", "CUST-005"]}),
        "orders": pd.DataFrame({"customer_code": ["CUST-001", "CUST-001", "CUST-002", "CUST-003", "CUST-005"]}),
    }
    result = _infer_with_logical_type_overrides(
        tables,
        {("customers", "customer_code"): "text", ("orders", "customer_code"): "text"},
        RelationshipConfig(enable_identifier_like_text_relationships=True),
    )

    assert ("customers", "customer_code", "orders", "customer_code") in _relationship_keys(result)
    relationship = result["relationships"][0]
    assert relationship["relationship_type"] in {"one_to_many", "one_to_one"}
    assert relationship["measurement"]["measurement_mode"] in {"exact", "approximate"}


def test_identifier_like_sku_code_relationship_is_discovered() -> None:
    tables = {
        "products": pd.DataFrame({"sku": ["SKU-10001", "SKU-10002", "SKU-10003", "SKU-10004", "SKU-10005"]}),
        "order_items": pd.DataFrame({"sku": ["SKU-10001", "SKU-10001", "SKU-10002", "SKU-10003", "SKU-10004", "SKU-10005"]}),
    }
    result = _infer_with_logical_type_overrides(
        tables,
        {("products", "sku"): "text", ("order_items", "sku"): "text"},
        RelationshipConfig(enable_identifier_like_text_relationships=True),
    )

    assert ("products", "sku", "order_items", "sku") in _relationship_keys(result)


def test_identifier_like_uuid_relationship_is_discovered() -> None:
    tables = {
        "users": pd.DataFrame({
            "registration_uuid": [
                "550e8400-e29b-41d4-a716-446655440000",
                "550e8400-e29b-41d4-a716-446655440001",
                "550e8400-e29b-41d4-a716-446655440002",
                "550e8400-e29b-41d4-a716-446655440003",
                "550e8400-e29b-41d4-a716-446655440004",
            ]
        }),
        "sessions": pd.DataFrame({
            "registration_uuid": [
                "550e8400-e29b-41d4-a716-446655440000",
                "550e8400-e29b-41d4-a716-446655440001",
                "550e8400-e29b-41d4-a716-446655440001",
                "550e8400-e29b-41d4-a716-446655440003",
                "550e8400-e29b-41d4-a716-446655440004",
            ]
        }),
    }
    result = _infer_with_logical_type_overrides(
        tables,
        {("users", "registration_uuid"): "text", ("sessions", "registration_uuid"): "text"},
        RelationshipConfig(enable_identifier_like_text_relationships=True),
    )

    assert ("users", "registration_uuid", "sessions", "registration_uuid") in _relationship_keys(result)


def test_free_form_description_text_does_not_become_a_relationship() -> None:
    tables = {
        "parent": pd.DataFrame({"description": ["This product arrived late.", "Excellent quality and fast delivery.", "The customer complained about the packaging.", "Large apartment near the city center.", "The order was processed quickly."]}),
        "child": pd.DataFrame({"description": ["This product arrived late.", "Large apartment near the city center.", "Excellent quality and fast delivery.", "The customer complained about the packaging.", "The order was processed quickly."]}),
    }
    result = _infer_with_logical_type_overrides(
        tables,
        {("parent", "description"): "text", ("child", "description"): "text"},
        RelationshipConfig(enable_identifier_like_text_relationships=True),
    )

    assert result == {"relationship_count": 0, "relationships": []}


def test_high_uniqueness_free_text_is_not_treated_as_identifier() -> None:
    tables = {
        "parent": pd.DataFrame({
            "review": [
                "Customer requested delivery after 5 PM.",
                "Packaging arrived damaged but product worked.",
                "Delivery was fast and packaging excellent.",
                "Customer requested a different color option.",
                "Product matched the description exactly.",
            ]
        }),
        "child": pd.DataFrame({
            "review": [
                "Customer requested delivery after 5 PM.",
                "Packaging arrived damaged but product worked.",
                "Delivery was fast and packaging excellent.",
                "Customer requested a different color option.",
                "Product matched the description exactly.",
            ]
        }),
    }
    result = _infer_with_logical_type_overrides(
        tables,
        {("parent", "review"): "text", ("child", "review"): "text"},
        RelationshipConfig(enable_identifier_like_text_relationships=True),
    )

    assert result == {"relationship_count": 0, "relationships": []}


def test_low_cardinality_text_domains_do_not_become_relationships() -> None:
    tables = {
        "departments": pd.DataFrame({"department_code": ["D1", "D2", "D3", "D1", "D2", "D3"]}),
        "offices": pd.DataFrame({"office_code": ["D1", "D2", "D3", "D1", "D2", "D3"]}),
    }
    result = _infer_with_logical_type_overrides(
        tables,
        {("departments", "department_code"): "text", ("offices", "office_code"): "text"},
        RelationshipConfig(enable_identifier_like_text_relationships=True),
    )

    assert result == {"relationship_count": 0, "relationships": []}


def test_numeric_text_bridging_does_not_happen() -> None:
    tables = {
        "parent": pd.DataFrame({"customer_id": [1, 2, 3, 4, 5]}),
        "child": pd.DataFrame({"customer_id": ["1", "2", "3", "4", "5"]}),
    }
    result = _infer_with_logical_type_overrides(
        tables,
        {("child", "customer_id"): "text"},
        RelationshipConfig(enable_identifier_like_text_relationships=True),
    )

    assert result == {"relationship_count": 0, "relationships": []}


def test_string_self_reference_is_discovered() -> None:
    tables = {
        "categories": pd.DataFrame(
            {
                "category_code": ["CAT-A", "CAT-B", "CAT-C", "CAT-D"],
                "parent_category_code": [None, "CAT-A", "CAT-A", "CAT-B"],
            }
        )
    }
    result = _infer_with_logical_type_overrides(
        tables,
        {("categories", "category_code"): "text", ("categories", "parent_category_code"): "text"},
        RelationshipConfig(
            enable_self_referential_relationships=True,
            enable_identifier_like_text_relationships=True,
        ),
    )

    assert ("categories", "category_code", "categories", "parent_category_code") in _self_relationship_keys(result)


def test_approximate_string_identifier_uses_bounded_sampling() -> None:
    parent_ids = [f"CUSTOMER-{index:06d}" for index in range(5000)]
    child_ids = [value for value in parent_ids for _ in range(2)]
    tables = {
        "parent": pd.DataFrame({"customer_code": parent_ids}),
        "child": pd.DataFrame({"customer_code": child_ids}),
    }
    config = RelationshipConfig(
        enable_identifier_like_text_relationships=True,
        maximum_exact_distinct_values=10,
        target_sample_distinct_values=500,
    )
    result = _infer_with_logical_type_overrides(
        tables,
        {("parent", "customer_code"): "text", ("child", "customer_code"): "text"},
        config,
    )

    relationship = result["relationships"][0]
    measurement = relationship["measurement"]
    assert measurement["measurement_mode"] == "approximate"
    assert measurement["sampled_parent_count"] <= config.target_sample_distinct_values
    assert measurement["sampled_child_count"] <= config.target_sample_distinct_values
    json.dumps(result)


def test_identifier_like_text_inference_is_deterministic() -> None:
    tables = {
        "customers": pd.DataFrame({"customer_code": ["CUST-001", "CUST-002", "CUST-003", "CUST-004", "CUST-005"]}),
        "orders": pd.DataFrame({"customer_code": ["CUST-001", "CUST-001", "CUST-002", "CUST-003", "CUST-005"]}),
    }
    config = RelationshipConfig(enable_identifier_like_text_relationships=True)
    logical_type_overrides = {
        ("customers", "customer_code"): "text",
        ("orders", "customer_code"): "text",
    }

    first = _infer_with_logical_type_overrides(tables, logical_type_overrides, config)
    second = _infer_with_logical_type_overrides(tables, logical_type_overrides, config)
    assert first == second


def test_identifier_like_text_relationships_are_disabled_by_default() -> None:
    tables = {
        "customers": pd.DataFrame({"customer_code": ["CUST-001", "CUST-002", "CUST-003", "CUST-004", "CUST-005"]}),
        "orders": pd.DataFrame({"customer_code": ["CUST-001", "CUST-001", "CUST-002", "CUST-003", "CUST-005"]}),
    }
    result = _infer_with_logical_type_overrides(
        tables,
        {("customers", "customer_code"): "text", ("orders", "customer_code"): "text"},
    )

    assert result == {"relationship_count": 0, "relationships": []}


def test_identifier_like_text_relationships_can_be_explicitly_disabled() -> None:
    tables = {
        "customers": pd.DataFrame({"customer_code": ["CUST-001", "CUST-002", "CUST-003", "CUST-004", "CUST-005"]}),
        "orders": pd.DataFrame({"customer_code": ["CUST-001", "CUST-001", "CUST-002", "CUST-003", "CUST-005"]}),
    }
    result = _infer_with_logical_type_overrides(
        tables,
        {("customers", "customer_code"): "text", ("orders", "customer_code"): "text"},
        RelationshipConfig(enable_identifier_like_text_relationships=False),
    )

    assert result == {"relationship_count": 0, "relationships": []}


def test_identifier_like_text_relationships_do_not_mutate_input_dataframes() -> None:
    tables = {
        "customers": pd.DataFrame({"customer_code": ["CUST-001", "CUST-002", "CUST-003"]}),
        "orders": pd.DataFrame({"customer_code": ["CUST-001", "CUST-002", "CUST-003"]}),
    }
    original = {name: frame.copy(deep=True) for name, frame in tables.items()}

    _infer_with_logical_type_overrides(
        tables,
        {("customers", "customer_code"): "text", ("orders", "customer_code"): "text"},
        RelationshipConfig(enable_identifier_like_text_relationships=True),
    )

    for name, dataframe in tables.items():
        pd.testing.assert_frame_equal(dataframe, original[name])


def _numeric_text_bridge_tables(child_values: list[str]) -> dict[str, pd.DataFrame]:
    return {
        "parent": pd.DataFrame({"customer_id": [1, 2, 3, 4, 5]}),
        "child": pd.DataFrame({"customer_id": child_values}),
    }


def _infer_numeric_text_bridge(
    tables: dict[str, pd.DataFrame],
    config: RelationshipConfig | None = None,
) -> dict[str, Any]:
    return _infer_with_logical_type_overrides(
        tables,
        {("child", "customer_id"): "text"},
        config,
    )


def test_numeric_text_bridge_matches_integer_strings() -> None:
    result = _infer_numeric_text_bridge(
        _numeric_text_bridge_tables(["1", "2", "3", "4", "5"]),
        RelationshipConfig(enable_numeric_text_bridging=True),
    )

    relationship = result["relationships"][0]
    assert ("parent", "customer_id", "child", "customer_id") in _relationship_keys(result)
    assert relationship["measurement"]["overlap_count"] == 5
    assert relationship["measurement"]["child_coverage"] == 1.0
    assert relationship["measurement"]["parent_coverage"] == 1.0
    assert relationship["measurement"]["numeric_text_bridge"] is True
    assert relationship["evidence"]["numeric_text_bridge"] is True


def test_numeric_text_bridge_matches_leading_zero_strings() -> None:
    result = _infer_numeric_text_bridge(
        _numeric_text_bridge_tables(["001", "002", "003", "004", "005"]),
        RelationshipConfig(enable_numeric_text_bridging=True),
    )

    assert ("parent", "customer_id", "child", "customer_id") in _relationship_keys(result)


def test_numeric_text_bridge_matches_mixed_zero_padding() -> None:
    result = _infer_numeric_text_bridge(
        _numeric_text_bridge_tables(["1", "02", "003", "0004", "5"]),
        RelationshipConfig(enable_numeric_text_bridging=True),
    )

    assert result["relationships"][0]["measurement"]["overlap_count"] == 5


def test_numeric_text_bridge_preserves_one_to_many_type() -> None:
    tables = {
        "parent": pd.DataFrame({"customer_id": [1, 2, 3, 4, 5]}),
        "child": pd.DataFrame({"customer_id": ["001", "001", "002", "003", "004", "005"]}),
    }
    result = _infer_numeric_text_bridge(tables, RelationshipConfig(enable_numeric_text_bridging=True))

    assert result["relationships"][0]["relationship_type"] == "one_to_many"


def test_numeric_text_bridge_is_disabled_by_default_and_explicitly() -> None:
    tables = _numeric_text_bridge_tables(["001", "002", "003", "004", "005"])

    assert _infer_numeric_text_bridge(tables) == {"relationship_count": 0, "relationships": []}
    assert _infer_numeric_text_bridge(
        tables,
        RelationshipConfig(enable_numeric_text_bridging=False),
    ) == {"relationship_count": 0, "relationships": []}


def test_numeric_text_bridge_rejects_unrelated_measure_and_text_values() -> None:
    tables = {
        "measurements": pd.DataFrame({"quantity": [1, 2, 3, 4, 5]}),
        "events": pd.DataFrame({"quantity_text": ["1", "2", "3", "4", "5"]}),
    }
    result = _infer_with_logical_type_overrides(
        tables,
        {("events", "quantity_text"): "text"},
        RelationshipConfig(enable_numeric_text_bridging=True),
    )

    assert result == {"relationship_count": 0, "relationships": []}


def test_numeric_text_bridge_rejects_non_integer_text() -> None:
    tables = {
        "parent": pd.DataFrame({"customer_id": [1, 2, 3, 4, 5]}),
        "child": pd.DataFrame({"customer_id": ["1.5", "2.5", "3.5", "4.5", "5.5"]}),
    }
    result = _infer_with_logical_type_overrides(
        tables,
        {("child", "customer_id"): "text"},
        RelationshipConfig(enable_numeric_text_bridging=True),
    )

    assert result == {"relationship_count": 0, "relationships": []}


def test_numeric_text_bridge_rejects_mixed_free_text() -> None:
    tables = {
        "parent": pd.DataFrame({"customer_id": [1, 2, 3, 4, 5]}),
        "child": pd.DataFrame({"customer_id": ["001", "002", "pending", "damaged", "005"]}),
    }
    result = _infer_with_logical_type_overrides(
        tables,
        {("child", "customer_id"): "text"},
        RelationshipConfig(enable_numeric_text_bridging=True),
    )

    assert result == {"relationship_count": 0, "relationships": []}


def test_numeric_text_bridge_uses_related_identifier_names() -> None:
    tables = {
        "customers": pd.DataFrame({"customer_code": [1, 2, 3, 4, 5]}),
        "orders": pd.DataFrame({"external_customer_code": ["001", "002", "003", "004", "005"]}),
    }
    result = _infer_with_logical_type_overrides(
        tables,
        {("orders", "external_customer_code"): "text"},
        RelationshipConfig(enable_numeric_text_bridging=True),
    )

    assert ("customers", "customer_code", "orders", "external_customer_code") in _relationship_keys(result)


def test_numeric_text_bridge_uses_bounded_approximate_measurement() -> None:
    parent_ids = list(range(5000))
    tables = {
        "parent": pd.DataFrame({"customer_id": parent_ids}),
        "child": pd.DataFrame({"customer_id": [f"{value:06d}" for value in parent_ids]}),
    }
    config = RelationshipConfig(
        enable_numeric_text_bridging=True,
        maximum_exact_distinct_values=10,
        target_sample_distinct_values=200,
    )
    first = _infer_with_logical_type_overrides(
        tables,
        {("child", "customer_id"): "text"},
        config,
    )
    second = _infer_with_logical_type_overrides(
        tables,
        {("child", "customer_id"): "text"},
        config,
    )

    relationship = first["relationships"][0]
    measurement = relationship["measurement"]
    assert first == second
    assert measurement["measurement_mode"] == "approximate"
    assert measurement["sampled_parent_count"] <= config.target_sample_distinct_values
    assert measurement["sampled_child_count"] <= config.target_sample_distinct_values
    assert measurement["numeric_text_bridge"] is True
    json.dumps(first)


def test_numeric_text_bridge_does_not_mutate_input_dataframes() -> None:
    tables = _numeric_text_bridge_tables(["001", "002", "003", "004", "005"])
    original = {name: frame.copy(deep=True) for name, frame in tables.items()}

    _infer_numeric_text_bridge(tables, RelationshipConfig(enable_numeric_text_bridging=True))

    for name, dataframe in tables.items():
        pd.testing.assert_frame_equal(dataframe, original[name])


def test_non_key_low_uniqueness_overlap_is_only_a_review_candidate() -> None:
    tables = {
        "customer_master": pd.DataFrame({"master_code": [1, 1, 2, 2, 3, 4, 5]}),
        "buyer_transactions": pd.DataFrame({"reference_key": [1, 1, 2, 2, 3, 4, 5]}),
    }
    original = {name: frame.copy(deep=True) for name, frame in tables.items()}
    config = RelationshipConfig(enable_review_candidates=True)

    first = _infer(tables, config)
    second = _infer(tables, config)

    assert first == second
    assert first["relationships"] == []
    assert first["review_candidate_count"] == 1
    relationship = first["review_candidates"][0]
    assert relationship["measurement"]["child_coverage"] == 1.0
    assert relationship["measurement"]["parent_coverage"] == 1.0
    assert relationship["evidence"]["classification"] == "possible"
    assert relationship["evidence"]["parent_candidate_key"] is False
    assert relationship["evidence"]["parent_uniqueness"] < config.minimum_parent_uniqueness
    assert relationship["evidence"]["name_similarity"] < config.minimum_name_similarity

    for name, dataframe in tables.items():
        pd.testing.assert_frame_equal(dataframe, original[name])


def test_candidate_gate_rejects_pair_below_maximum_possible_score() -> None:
    tables = {
        "aaaaaaaaaa": pd.DataFrame({"aaaaaaaaaa": [1] * 18 + [2, 2]}),
        "zzzzzzzzzz": pd.DataFrame({"zzzzzzzzzz": ["A"] * 18 + ["B", "B"]}),
    }
    result = _infer(tables)

    assert result == {"relationship_count": 0, "relationships": []}


def test_candidate_gate_allows_maximum_score_boundary() -> None:
    tables = {
        "customer_master": pd.DataFrame({"master_code": [1, 1, 2, 2, 3, 4, 5]}),
        "buyer_transactions": pd.DataFrame({"reference_key": [1, 1, 2, 2, 3, 4, 5]}),
    }
    profiles = profile_tables(tables)
    inventory = relationship_engine._build_inventory(profiles)
    left = next(column for column in inventory if column.table_name == "buyer_transactions")
    right = next(column for column in inventory if column.table_name == "customer_master")
    name_score = relationship_engine._name_similarity(left.column_name, right.column_name)
    type_score = relationship_engine._type_compatibility(left, right)
    upper_bound = relationship_engine._maximum_possible_relationship_score(
        left,
        right,
        name_score,
        type_score,
        RelationshipConfig(),
    )
    config = RelationshipConfig(minimum_score=upper_bound)

    candidates = relationship_engine._candidate_pairs(inventory, config)

    assert upper_bound == config.minimum_score
    assert any(candidate[0:2] == (left, right) for candidate in candidates)


def test_sentinel_child_fk_is_excluded_from_coverage_and_audited() -> None:
    tables = {
        "parent": pd.DataFrame({"parent_id": [1, 2, 3, 4, 5]}),
        "child": pd.DataFrame({"parent_id": [1, 2, 3, 4, 5, 0, 0, 0]}),
    }
    original = {name: frame.copy(deep=True) for name, frame in tables.items()}

    result = _infer(tables)
    relationship = result["relationships"][0]
    measurement = relationship["measurement"]

    assert measurement["child_soft_nulls"] == {
        "detected": True,
        "values": [0],
        "count": 3,
        "share": 0.375,
        "excluded_from_measurement": True,
    }
    assert measurement["child_non_null_count"] == 8
    assert measurement["child_effective_non_null_count"] == 5
    assert measurement["child_coverage"] == 1.0
    assert measurement["parent_coverage"] == 1.0
    json.dumps(result)
    for name, dataframe in tables.items():
        pd.testing.assert_frame_equal(dataframe, original[name])


def test_normal_zero_and_quantity_zero_are_not_automatically_sentinels() -> None:
    identifier_tables = {
        "parent": pd.DataFrame({"parent_id": [0, 1, 2, 3, 4]}),
        "child": pd.DataFrame({"parent_id": [0, 1, 2, 3, 4]}),
    }
    identifier_result = _infer(identifier_tables)
    assert identifier_result["relationships"][0]["measurement"]["parent_soft_nulls"]["detected"] is False
    assert identifier_result["relationships"][0]["measurement"]["child_soft_nulls"]["detected"] is False

    identifier_inventory = relationship_engine._build_inventory(profile_tables(identifier_tables))
    parent_id = next(column for column in identifier_inventory if column.column_name == "parent_id")
    quantity_tables = {"quantities": pd.DataFrame({"quantity": [0, 1, 2, 3, 4]})}
    quantity_inventory = relationship_engine._build_inventory(profile_tables(quantity_tables))
    quantity = quantity_inventory[0]
    assert relationship_engine._sentinel_candidate_key(0, parent_id) == 0
    assert relationship_engine._sentinel_candidate_key(0, quantity) is None


def test_text_placeholder_in_identifier_column_is_soft_null() -> None:
    tables = {
        "customers": pd.DataFrame({"customer_code": ["C001", "C002", "C003", "C004", "C005"]}),
        "orders": pd.DataFrame({"customer_code": ["C001", "C002", "N/A", "N/A", "C003", "N/A"]}),
    }
    result = _infer_with_logical_type_overrides(
        tables,
        {("customers", "customer_code"): "text", ("orders", "customer_code"): "text"},
        RelationshipConfig(enable_identifier_like_text_relationships=True),
    )
    measurement = result["relationships"][0]["measurement"]

    assert measurement["child_soft_nulls"]["values"] == ["n/a"]
    assert measurement["child_soft_nulls"]["count"] == 3
    assert measurement["child_coverage"] == 1.0


def test_unknown_categorical_value_is_not_a_sentinel_without_key_evidence() -> None:
    tables = {
        "first": pd.DataFrame({"status": ["A", "B", "UNKNOWN", "UNKNOWN", "UNKNOWN"]}),
        "second": pd.DataFrame({"category": ["A", "B", "UNKNOWN", "UNKNOWN", "UNKNOWN"]}),
    }
    result = _infer(tables)

    assert result == {"relationship_count": 0, "relationships": []}


def test_multiple_sentinels_are_deterministic() -> None:
    tables = {
        "parent": pd.DataFrame({"parent_id": [1, 2, 3, 4, 5]}),
        "child": pd.DataFrame({"parent_id": [1, 2, 3, 4, 5, 0, 0, -1, -1]}),
    }
    first = _infer(tables)
    second = _infer(tables)
    soft_nulls = first["relationships"][0]["measurement"]["child_soft_nulls"]

    assert first == second
    assert soft_nulls["values"] == [-1, 0]
    assert soft_nulls["count"] == 4


def test_approximate_measurement_excludes_sentinels_with_bounded_sampling() -> None:
    parent_ids = list(range(1, 5001))
    tables = {
        "parent": pd.DataFrame({"parent_id": parent_ids}),
        "child": pd.DataFrame({"parent_id": parent_ids + [0] * 2000}),
    }
    config = RelationshipConfig(maximum_exact_distinct_values=10, target_sample_distinct_values=200)
    result = _infer(tables, config)
    relationship = result["relationships"][0]
    measurement = relationship["measurement"]

    assert measurement["measurement_mode"] == "approximate"
    assert measurement["child_soft_nulls"]["values"] == [0]
    assert measurement["child_soft_nulls"]["count"] == 2000
    assert measurement["sampled_child_count"] <= config.target_sample_distinct_values
    json.dumps(result)


def test_numeric_text_bridge_does_not_match_text_placeholder() -> None:
    tables = {
        "parent": pd.DataFrame({"customer_id": [1, 2, 3, 4, 5]}),
        "child": pd.DataFrame({"customer_id": ["1", "2", "3", "4", "N/A", "N/A", "N/A"]}),
    }
    result = _infer_with_logical_type_overrides(
        tables,
        {("child", "customer_id"): "text"},
        RelationshipConfig(enable_numeric_text_bridging=True),
    )

    assert result == {"relationship_count": 0, "relationships": []}


def _junction_tables() -> dict[str, pd.DataFrame]:
    return {
        "students": pd.DataFrame({"student_id": [1, 2, 3, 4, 5]}),
        "courses": pd.DataFrame({"course_id": [10, 11, 12, 13, 14]}),
        "enrollments": pd.DataFrame(
            {
                "student_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
                "course_id": [10, 11, 10, 12, 11, 13, 12, 14, 13, 14],
            }
        ),
    }


def test_associative_table_detection_finds_classic_junction() -> None:
    result = _infer(
        _junction_tables(),
        RelationshipConfig(enable_associative_table_detection=True),
    )

    assert result["associative_table_count"] == 1
    assert result["associative_tables"] == [
        {
            "table": "enrollments",
            "is_associative_table": True,
            "foreign_key_columns": ["course_id", "student_id"],
            "parent_tables": ["courses", "students"],
            "relationship_group": "many_to_many",
        }
    ]
    enrollment_edges = [
        relationship
        for relationship in result["relationships"]
        if relationship["child_table"] == "enrollments"
    ]
    assert len(enrollment_edges) == 2
    assert all(relationship["relationship_type"] == "one_to_many" for relationship in enrollment_edges)
    assert all(relationship["confidence_level"] == "high" for relationship in enrollment_edges)
    json.dumps(result)


def test_associative_detection_is_opt_in() -> None:
    result = _infer(_junction_tables())

    assert "associative_table_count" not in result
    assert "associative_tables" not in result


def test_associative_detection_is_deterministic() -> None:
    config = RelationshipConfig(enable_associative_table_detection=True)

    assert _infer(_junction_tables(), config) == _infer(_junction_tables(), config)


def test_associative_detection_rejects_single_parent_edge() -> None:
    tables = _junction_tables()
    tables.pop("courses")
    tables["enrollments"] = tables["enrollments"][["student_id"]]

    result = _infer(tables, RelationshipConfig(enable_associative_table_detection=True))

    assert result["associative_table_count"] == 0
    assert result["associative_tables"] == []


def test_associative_detection_rejects_two_edges_to_same_parent() -> None:
    tables = {
        "users": pd.DataFrame({"user_id": [1, 2, 3, 4, 5]}),
        "audit": pd.DataFrame(
            {
                "created_by": [1, 2, 3, 4, 5, 1],
                "updated_by": [1, 1, 2, 3, 4, 5],
            }
        ),
    }
    result = _infer(tables, RelationshipConfig(enable_associative_table_detection=True))

    assert result["associative_table_count"] == 0


def test_associative_detection_rejects_payload_heavy_child_table() -> None:
    tables = _junction_tables()
    tables["enrollments"] = tables["enrollments"].assign(
        enrolled_on=list(range(10)),
        status=["active"] * 10,
        amount=list(range(10)),
    )

    result = _infer(tables, RelationshipConfig(enable_associative_table_detection=True))

    assert result["associative_table_count"] == 0


def _review_candidate_tables() -> dict[str, pd.DataFrame]:
    return {
        "customer_master": pd.DataFrame({"customer_id": [1, 2, 3, 4, 5]}),
        "orders": pd.DataFrame({"customer_id": [1, 2, 3, 999, 999]}),
    }


def _review_candidate_config(enabled: bool) -> RelationshipConfig:
    return RelationshipConfig(
        enable_review_candidates=enabled,
        medium_confidence=0.90,
        high_confidence=0.99,
    )


def test_low_confidence_candidate_is_surfaced_for_review() -> None:
    result = _infer(_review_candidate_tables(), _review_candidate_config(True))

    assert result["relationship_count"] == 0
    assert result["relationships"] == []
    assert result["review_candidate_count"] == 1
    assert len(result["review_candidates"]) == 1
    candidate = result["review_candidates"][0]
    assert candidate["confidence_level"] == "low"
    assert candidate["relationship_type"] == "one_to_many"
    assert "evidence" in candidate and "measurement" in candidate


def test_below_minimum_score_candidate_is_not_reviewed() -> None:
    tables = {
        "first": pd.DataFrame({"first_id": [1, 2, 3, 4, 5]}),
        "second": pd.DataFrame({"second_id": [10, 11, 12, 13, 14]}),
    }
    result = _infer(tables, RelationshipConfig(enable_review_candidates=True))

    assert result["relationship_count"] == 0
    assert result["relationships"] == []
    assert result["review_candidate_count"] == 0
    assert result["review_candidates"] == []


def test_review_mode_keeps_strong_relationships_primary() -> None:
    result = _infer(
        {
            "parent": pd.DataFrame({"parent_id": [1, 2, 3, 4, 5]}),
            "child": pd.DataFrame({"parent_id": [1, 1, 2, 3, 4, 5]}),
        },
        RelationshipConfig(enable_review_candidates=True),
    )

    assert result["relationship_count"] == 1
    assert len(result["relationships"]) == 1
    assert result["relationships"][0]["confidence_level"] in {"medium", "high"}
    assert result["review_candidate_count"] == 0
    assert result["review_candidates"] == []


def test_review_candidates_disabled_preserves_output_shape() -> None:
    result = _infer(_review_candidate_tables(), _review_candidate_config(False))

    assert "review_candidate_count" not in result
    assert "review_candidates" not in result
    assert result["relationship_count"] == 0
    assert result["relationships"] == []


def test_review_candidates_are_deterministic_json_serializable_and_immutable() -> None:
    tables = _review_candidate_tables()
    original = {name: frame.copy(deep=True) for name, frame in tables.items()}
    config = _review_candidate_config(True)

    first = _infer(tables, config)
    second = _infer(tables, config)

    assert first == second
    json.dumps(first)
    for name, dataframe in tables.items():
        pd.testing.assert_frame_equal(dataframe, original[name])


def test_candidate_blocking_reduces_wide_schema_pair_work() -> None:
    tables = {
        f"table_{table_index}": pd.DataFrame(
            {f"field{table_index}value{column_index}": list(range(5)) * 2 for column_index in range(8)}
        )
        for table_index in range(8)
    }
    inventory = relationship_engine._build_inventory(profile_tables(tables))
    config = RelationshipConfig(enable_candidate_blocking=True)
    eligible = [column for column in inventory if relationship_engine._is_eligible(column, config)]
    unblocked_count = sum(
        left.table_name != right.table_name
        for index, left in enumerate(eligible)
        for right in eligible[index + 1 :]
    )
    blocked_count = len(
        relationship_engine._blocked_candidate_pairs(eligible, config, {}, {})
    )

    assert blocked_count < unblocked_count


def test_candidate_blocking_disabled_matches_unblocked_reference() -> None:
    tables = {
        "parent": pd.DataFrame({"parent_id": [1, 2, 3, 4, 5]}),
        "child": pd.DataFrame({"parent_id": [1, 1, 2, 3, 4, 5]}),
        "other": pd.DataFrame({"source_code": [1, 2, 3, 4, 5]}),
    }
    reference = _infer(tables, RelationshipConfig(enable_candidate_blocking=False))
    optimized = _infer(tables, RelationshipConfig(enable_candidate_blocking=True))

    assert optimized == reference


def test_candidate_blocking_preserves_supported_relationship_families() -> None:
    numeric_tables = {
        "master": pd.DataFrame({"source_code": [101, 102, 103, 104, 105]}),
        "records": pd.DataFrame({"external_code": [101, 101, 102, 103, 104, 105]}),
    }
    assert _infer(numeric_tables, RelationshipConfig(enable_candidate_blocking=True)) == _infer(
        numeric_tables, RelationshipConfig(enable_candidate_blocking=False)
    )

    text_tables = {
        "customers": pd.DataFrame({"customer_code": ["C001", "C002", "C003", "C004", "C005"]}),
        "orders": pd.DataFrame({"customer_code": ["C001", "C001", "C002", "C003", "C005"]}),
    }
    text_config = RelationshipConfig(
        enable_candidate_blocking=True,
        enable_identifier_like_text_relationships=True,
    )
    text_reference = _infer_with_logical_type_overrides(
        text_tables,
        {("customers", "customer_code"): "text", ("orders", "customer_code"): "text"},
        RelationshipConfig(enable_candidate_blocking=False, enable_identifier_like_text_relationships=True),
    )
    text_optimized = _infer_with_logical_type_overrides(
        text_tables,
        {("customers", "customer_code"): "text", ("orders", "customer_code"): "text"},
        text_config,
    )
    assert text_optimized == text_reference

    bridge_tables = {
        "parent": pd.DataFrame({"customer_id": [1, 2, 3, 4, 5]}),
        "child": pd.DataFrame({"customer_id": ["001", "002", "003", "004", "005"]}),
    }
    bridge_reference = _infer_with_logical_type_overrides(
        bridge_tables,
        {("child", "customer_id"): "text"},
        RelationshipConfig(enable_candidate_blocking=False, enable_numeric_text_bridging=True),
    )
    bridge_optimized = _infer_with_logical_type_overrides(
        bridge_tables,
        {("child", "customer_id"): "text"},
        RelationshipConfig(enable_candidate_blocking=True, enable_numeric_text_bridging=True),
    )
    assert bridge_optimized == bridge_reference


def test_candidate_blocking_preserves_review_determinism_and_immutability() -> None:
    tables = {
        "customer_master": pd.DataFrame({"customer_id": [1, 2, 3, 4, 5]}),
        "orders": pd.DataFrame({"customer_id": [1, 2, 3, 999, 999]}),
    }
    original = {name: frame.copy(deep=True) for name, frame in tables.items()}
    config = RelationshipConfig(
        enable_candidate_blocking=True,
        enable_review_candidates=True,
        medium_confidence=0.90,
        high_confidence=0.99,
    )
    first = _infer(tables, config)
    second = _infer(tables, config)

    assert first == second
    assert first["review_candidate_count"] == 1
    json.dumps(first)
    for name, dataframe in tables.items():
        pd.testing.assert_frame_equal(dataframe, original[name])
