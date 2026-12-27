import copy
import json

import pandas as pd
import pytest

from tools.cleaner import CleaningConfig, PreparedDataConfig, clean_tables


def events(result, operation):
    return [event for event in result["transformation_log"] if event["operation"] == operation]


def test_empty_default_and_validation():
    result = clean_tables({})
    assert result["cleaned_tables"] == {}
    assert result["summary"] == {
        "table_count": 0, "transformations_applied": 0,
        "transformations_skipped": 0, "values_changed": 0,
        "rows_removed": 0, "columns_renamed": 0,
    }
    with pytest.raises(TypeError):
        clean_tables([])
    with pytest.raises(ValueError):
        clean_tables({"": pd.DataFrame()})
    with pytest.raises(TypeError):
        clean_tables({"x": []})
    with pytest.raises(TypeError):
        clean_tables({}, object())
    with pytest.raises(ValueError, match="must be a boolean"):
        CleaningConfig(trim_string_whitespace=1)


def test_whitespace_and_empty_string_order_and_counts():
    table = pd.DataFrame({"text": ["  a ", "  ", "", "NA", None], "number": [1, 2, 3, 4, 5]})
    original = table.copy(deep=True)
    result = clean_tables({"data": table}, CleaningConfig(
        trim_string_whitespace=True, convert_empty_strings_to_missing=True,
    ))
    cleaned = result["cleaned_tables"]["data"]
    assert cleaned.iloc[0, 0] == "a"
    assert pd.isna(cleaned.iloc[1, 0]) and pd.isna(cleaned.iloc[2, 0])
    assert cleaned.iloc[3, 0] == "NA"
    assert table.equals(original)
    assert result["summary"]["values_changed"] == 4


def test_nullable_and_mixed_columns_preserve_non_strings():
    table = pd.DataFrame({
        "mixed": pd.Series([" x ", 3, True, pd.NA], dtype="object"),
        "nullable": pd.Series([" y ", None, "  "], dtype="string"),
    })
    result = clean_tables({"t": table}, CleaningConfig(trim_string_whitespace=True))
    cleaned = result["cleaned_tables"]["t"]
    assert cleaned.iloc[0, 0] == "x"
    assert cleaned.iloc[1, 0] == 3 and cleaned.iloc[2, 0] is True
    assert cleaned.iloc[0, 1] == "y"
    assert cleaned.iloc[2, 1] == ""
    assert not pd.isna(cleaned.iloc[2, 1])
    assert isinstance(cleaned["nullable"].dtype, pd.StringDtype)
    assert result["summary"]["values_changed"] == 3

    converted = clean_tables(
        {"t": table},
        CleaningConfig(convert_empty_strings_to_missing=True),
    )["cleaned_tables"]["t"]
    assert isinstance(converted["nullable"].dtype, pd.StringDtype)
    assert pd.isna(converted.iloc[2, 1])


def test_datetime_is_strict_and_whole_column():
    valid = pd.DataFrame({"created_at": ["2024-01-01", "2024-02-03T12:30:00"]})
    result = clean_tables({"t": valid}, CleaningConfig(parse_datetime_columns=True))
    assert pd.api.types.is_datetime64_any_dtype(result["cleaned_tables"]["t"].iloc[:, 0])
    invalid = pd.DataFrame({"created_at": ["2024-01-01", "01/02/2024"]})
    result = clean_tables({"t": invalid}, CleaningConfig(parse_datetime_columns=True))
    assert result["cleaned_tables"]["t"].equals(invalid)
    assert events(result, "parse_datetime_columns")[0]["status"] == "skipped"


def test_name_normalization_collisions_and_multiindex():
    table = pd.DataFrame([[1, 2, 3, 4]], columns=[" A ", "a", "a-2", "a_2"])
    result = clean_tables({"t": table}, CleaningConfig(normalize_column_names=True))
    assert list(result["cleaned_tables"]["t"].columns) == ["a", "a_3", "a_2", "a_2_2"]
    assert result["summary"]["columns_renamed"] == 4
    multi = pd.DataFrame([[1]], columns=pd.MultiIndex.from_tuples([("a", "b")]))
    with pytest.raises(ValueError, match="single-level"):
        clean_tables({"t": multi}, CleaningConfig(normalize_column_names=True))
    unchanged = clean_tables({"t": multi})
    assert isinstance(unchanged["cleaned_tables"]["t"].columns, pd.MultiIndex)


def test_duplicate_rows_preserve_first_index_and_missing_values():
    table = pd.DataFrame({"id": [1, 1, 2, 2], "name": ["x", "x", None, None]}, index=[4, 7, 9, 12])
    result = clean_tables({"t": table}, CleaningConfig(drop_exact_duplicate_rows=True))
    cleaned = result["cleaned_tables"]["t"]
    assert list(cleaned.index) == [4, 9]
    assert result["summary"]["rows_removed"] == 2
    assert events(result, "drop_exact_duplicate_rows")[0]["rows_before"] == 4
    assert events(result, "drop_exact_duplicate_rows")[0]["rows_after"] == 2


def test_duplicate_rows_use_positions_when_index_labels_repeat():
    table = pd.DataFrame({"value": ["X", "X", "Y"]}, index=[4, 7, 7])
    result = clean_tables({"t": table}, CleaningConfig(drop_exact_duplicate_rows=True))
    cleaned = result["cleaned_tables"]["t"]
    assert cleaned["value"].tolist() == ["X", "Y"]
    assert cleaned.index.tolist() == [4, 7]


def test_combined_order_deduplicates_after_normalization():
    table = pd.DataFrame({"Name": [" x ", "x"], "Date At": ["2024-01-01", "2024-01-01"]})
    result = clean_tables({"t": table}, CleaningConfig(
        trim_string_whitespace=True, parse_datetime_columns=True,
        normalize_column_names=True, drop_exact_duplicate_rows=True,
    ))
    cleaned = result["cleaned_tables"]["t"]
    assert len(cleaned) == 1
    assert list(cleaned.columns) == ["name", "date_at"]
    assert [event["operation"] for event in result["transformation_log"]] == [
        "trim_string_whitespace", "trim_string_whitespace",
        "parse_datetime_columns", "normalize_column_names",
        "normalize_column_names", "drop_exact_duplicate_rows",
    ]


def test_prepared_data_default_policy_is_explicit_and_unchanged_snapshot_is_valid():
    table = pd.DataFrame({
        "order_id": ["001", "002"],
        "text": ["  padded  ", "plain"],
        "created_at": ["2024-01-01", "2024-01-02"],
    })
    original = table.copy(deep=True)
    config = PreparedDataConfig()
    result = clean_tables({"orders": table}, config)
    cleaned = result["cleaned_tables"]["orders"]

    assert cleaned["order_id"].tolist() == ["001", "002"]
    assert cleaned["text"].tolist() == ["padded", "plain"]
    assert pd.api.types.is_datetime64_any_dtype(cleaned["created_at"].dtype)
    assert list(cleaned.columns) == list(table.columns)
    assert table.equals(original)
    assert cleaned is not table
    assert result["config"]["normalize_column_names"] is False
    assert result["config"]["drop_exact_duplicate_rows"] is False


def test_determinism_independence_and_json_safe_log():
    table = pd.DataFrame({"text": [" a ", " a "]})
    snapshot = copy.deepcopy(table)
    config = CleaningConfig(trim_string_whitespace=True, drop_exact_duplicate_rows=True)
    first = clean_tables({"t": table}, config)
    second = clean_tables({"t": table}, config)
    assert first["transformation_log"] == second["transformation_log"]
    assert first["summary"] == second["summary"]
    assert first["cleaned_tables"]["t"].equals(second["cleaned_tables"]["t"])
    assert first["cleaned_tables"]["t"] is not table
    assert table.equals(snapshot)
    json.dumps({key: value for key, value in first.items() if key != "cleaned_tables"})
