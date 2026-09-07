"""Foundation integration harness for Agent 1's implemented tools.

This test intentionally checks structural contracts rather than Olist-specific
business facts, so it can remain useful as the profiling implementation evolves.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from tools.data_loader import discover_sources, load_source
from tools.profiler import profile_tables


EXPECTED_SOURCE_FILENAMES = {
    "olist_customers_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
}


def _project_root() -> Path:
    """Return the repository root based on this test file's location."""
    return Path(__file__).resolve().parents[1]


def _load_discovered_sources(sources: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Load every discovered source through the production loader contract."""
    return [load_source(source) for source in sources]


def test_agent1_foundation_on_olist() -> None:
    """Exercise discovery, loading, multi-table profiling, and statistics output."""
    input_directory = _project_root() / "data" / "input" / "olist"
    assert input_directory.is_dir(), f"Expected Olist input directory: {input_directory}"

    sources = discover_sources(input_directory)
    discovered_filenames = {source["filename"] for source in sources}
    assert discovered_filenames == EXPECTED_SOURCE_FILENAMES
    assert all(source["format"] == "csv" for source in sources)

    loaded_sources = _load_discovered_sources(sources)
    assert len(loaded_sources) == len(EXPECTED_SOURCE_FILENAMES)

    tables: dict[str, pd.DataFrame] = {}
    source_names: list[str] = []
    for loaded in loaded_sources:
        metadata = loaded["source"]
        source_names.append(metadata["filename"])
        loaded_tables = loaded["tables"]
        assert isinstance(loaded_tables, dict)
        assert loaded_tables
        for table_name, dataframe in loaded_tables.items():
            assert isinstance(dataframe, pd.DataFrame)
            assert not dataframe.empty, f"Loaded table is empty: {table_name}"
            assert table_name not in tables, f"Duplicate loaded table name: {table_name}"
            tables[table_name] = dataframe

    assert set(source_names) == EXPECTED_SOURCE_FILENAMES
    assert len(tables) == len(EXPECTED_SOURCE_FILENAMES)

    profiles = profile_tables(tables)
    assert profiles["table_count"] == len(tables)
    assert len(profiles["tables"]) == len(tables)

    logical_types: Counter[str] = Counter()
    profiled_table_names: set[str] = set()
    for profile in profiles["tables"]:
        profiled_table_names.add(profile["table_name"])
        assert profile["table_name"] in tables
        assert profile["row_count"] > 0
        assert profile["column_count"] > 0
        assert isinstance(profile["columns"], list)
        assert len(profile["columns"]) == profile["column_count"]
        assert "duplicate_row_count" in profile
        assert "extra_duplicate_row_count" in profile
        assert "duplicate_row_percentage" in profile

        for column in profile["columns"]:
            assert "name" in column
            assert "position" in column
            assert "logical_type" in column
            assert "missing_count" in column
            assert "missing_percentage" in column
            assert "unique_count" in column
            assert "uniqueness_ratio" in column
            assert "identifier_evidence" in column
            assert "statistics" in column
            logical_types[column["logical_type"]] += 1

    assert profiled_table_names == set(tables)
    assert len(logical_types) > 1
    assert all(count > 0 for count in logical_types.values())

    print(f"Discovered sources: {', '.join(sorted(discovered_filenames))}")
    print(f"Loaded tables: {len(tables)} ({', '.join(sorted(tables))})")
    print(
        "Profiled tables: "
        + ", ".join(
            f"{profile['table_name']}={profile['row_count']}x{profile['column_count']}"
            for profile in sorted(profiles["tables"], key=lambda item: item["table_name"])
        )
    )
    print(f"Profiled columns: {sum(logical_types.values())}")
    print(f"Logical-type distribution: {dict(sorted(logical_types.items()))}")
