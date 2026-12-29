"""Tests for safe run-scoped filesystem operations; intentionally not run here."""

import json
import os
from pathlib import Path

import pandas as pd
import pytest

import tools.file_manager as file_manager_module
from tools.file_manager import FileManager, FileManagerError


@pytest.fixture
def manager(tmp_path):
    return FileManager(tmp_path / "output")


@pytest.fixture
def run_dir(manager):
    return manager.create_run_directory("run_20261021_001")


def symlink_or_skip(link, target, *, target_is_directory=False):
    try:
        os.symlink(target, link, target_is_directory=target_is_directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation is unavailable on this platform: {exc}")


def test_constructor_default_custom_and_lazy_creation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    default = FileManager()
    expected = Path(file_manager_module.__file__).resolve().parent.parent / "data" / "output"
    assert default.output_root == expected
    custom = FileManager(tmp_path / "missing" / "output")
    assert custom.output_root.is_absolute()
    assert not custom.output_root.exists()
    assert not (tmp_path / "data" / "output").exists()


def test_output_root_created_on_demand_and_existing_contents_preserved(tmp_path):
    root = tmp_path / "new" / "output"
    root.mkdir(parents=True)
    (root / "keep.txt").write_text("keep", encoding="utf-8")
    fm = FileManager(root)
    run = fm.create_run_directory("run_a")
    assert run.is_absolute() and run.parent == root.resolve()
    assert (root / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert fm.create_run_directory("run_b") != run


def test_regular_file_output_root_is_rejected(tmp_path):
    root = tmp_path / "output-file"
    root.write_text("unchanged", encoding="utf-8")
    with pytest.raises(FileManagerError, match="output root"):
        FileManager(root).create_run_directory("run_a")
    assert root.read_text(encoding="utf-8") == "unchanged"


def test_duplicate_run_id_does_not_reuse_directory(manager):
    run = manager.create_run_directory("run_a")
    marker = run / "marker.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(FileManagerError, match="already exists"):
        manager.create_run_directory("run_a")
    assert marker.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("run_id", [
    "", "   ", ".", "..", "../outside", "a/b", "a\\b", "C:\\outside", "NUL", "con.txt",
    "run.", "run ", "run..x", "bad\x00id",
])
def test_invalid_run_ids_are_rejected_without_escape(manager, tmp_path, run_id):
    with pytest.raises((TypeError, ValueError)):
        manager.create_run_directory(run_id)
    assert not (tmp_path / "outside").exists()


def test_run_id_type_and_output_root_creation_error(tmp_path, monkeypatch):
    fm = FileManager(tmp_path / "output")
    with pytest.raises(TypeError):
        fm.create_run_directory(42)
    original = Path.mkdir

    def fail_root(path, *args, **kwargs):
        if path == fm.output_root:
            raise PermissionError("blocked")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail_root)
    with pytest.raises(FileManagerError, match="output root") as caught:
        fm.create_run_directory("run_a")
    assert isinstance(caught.value.__cause__, PermissionError)


def test_resolve_safe_nested_path_without_creating_parents(manager, run_dir):
    target = manager.resolve_run_path(run_dir, "cleaned_data/orders.csv")
    assert target == run_dir / "cleaned_data" / "orders.csv"
    assert target.is_absolute()
    assert not target.parent.exists()


@pytest.mark.parametrize("path", [
    "", "  ", ".", "../outside.txt", "a/../../outside.txt", r"..\\outside.txt",
    "/absolute.txt", r"C:\\absolute.txt", r"C:drive-relative.txt", r"\\server\share\x",
    "a/./b.txt", "bad\x00name",
])
def test_unsafe_artifact_paths_are_rejected(manager, run_dir, tmp_path, path):
    with pytest.raises((TypeError, ValueError)):
        manager.resolve_run_path(run_dir, path)
    assert not (tmp_path / "outside.txt").exists()


def test_run_directory_must_exist_and_be_direct_child(manager, tmp_path):
    manager.create_run_directory("valid")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    with pytest.raises(ValueError, match="direct child"):
        manager.resolve_run_path(outside, "file.txt")
    with pytest.raises(ValueError, match="already exist"):
        manager.resolve_run_path(manager.output_root / "missing", "file.txt")


def test_symlink_run_and_nested_components_are_rejected(manager, run_dir, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    run_link = manager.output_root / "link-run"
    symlink_or_skip(run_link, run_dir, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        manager.resolve_run_path(run_link, "x.txt")
    nested_link = run_dir / "nested"
    symlink_or_skip(nested_link, outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        manager.resolve_run_path(run_dir, "nested/escape.txt")
    assert not (outside / "escape.txt").exists()


def test_json_is_utf8_sorted_and_terminated(manager, run_dir):
    path = manager.write_json(run_dir, "nested/data.json", {"z": "café", "a": {"b": 1}})
    raw = path.read_bytes()
    assert raw.endswith(b"\n")
    assert b"caf\xc3\xa9" in raw
    assert raw.decode("utf-8").index('"a"') < raw.decode("utf-8").index('"z"')
    assert json.loads(raw) == {"a": {"b": 1}, "z": "café"}
    assert path.parent.is_dir()


@pytest.mark.parametrize("bad", [True, -1, 1.5, "2"])
def test_json_indent_validation(manager, run_dir, bad):
    with pytest.raises(ValueError, match="indent"):
        manager.write_json(run_dir, "data.json", {}, indent=bad)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), object()])
def test_json_rejects_nonstandard_or_unserializable_values(manager, run_dir, value):
    with pytest.raises(ValueError, match="JSON-serializable"):
        manager.write_json(run_dir, "data.json", {"value": value})
    assert not (run_dir / "data.json").exists()


def test_json_indent_none_and_overwrite_policy(manager, run_dir):
    path = manager.write_json(run_dir, "data.json", {"b": 2, "a": 1}, indent=None)
    assert path.read_text(encoding="utf-8") == '{"a": 1, "b": 2}\n'
    with pytest.raises(FileManagerError, match="overwrite is disabled"):
        manager.write_json(run_dir, "data.json", {"new": True})
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1, "b": 2}
    manager.write_json(run_dir, "data.json", {"new": True}, overwrite=True)
    assert json.loads(path.read_text(encoding="utf-8")) == {"new": True}


def test_json_destination_directory_and_symlink_are_rejected(manager, run_dir, tmp_path):
    (run_dir / "directory").mkdir()
    with pytest.raises(ValueError, match="directory"):
        manager.write_json(run_dir, "directory", {})
    outside = tmp_path / "outside.json"
    outside.write_text("safe", encoding="utf-8")
    symlink_or_skip(run_dir / "linked.json", outside)
    with pytest.raises(ValueError, match="symlink"):
        manager.write_json(run_dir, "linked.json", {"bad": True}, overwrite=True)
    assert outside.read_text(encoding="utf-8") == "safe"


def test_text_unicode_alternate_encoding_and_overwrite(manager, run_dir):
    path = manager.write_text(run_dir, "nested/message.txt", "hello — नमस्ते")
    assert path.read_text(encoding="utf-8") == "hello — नमस्ते"
    latin = manager.write_text(run_dir, "latin.txt", "café", encoding="latin-1")
    assert latin.read_bytes() == b"caf\xe9"
    with pytest.raises(FileManagerError):
        manager.write_text(run_dir, "latin.txt", "new")
    manager.write_text(run_dir, "latin.txt", "new", overwrite=True)
    assert latin.read_text(encoding="utf-8") == "new"


def test_text_invalid_types_encodings_and_unrepresentable_text(manager, run_dir):
    with pytest.raises(TypeError):
        manager.write_text(run_dir, "x.txt", 1)
    with pytest.raises(ValueError, match="encoding"):
        manager.write_text(run_dir, "x.txt", "text", encoding="no-such-codec")
    with pytest.raises(ValueError, match="encode"):
        manager.write_text(run_dir, "x.txt", "€", encoding="ascii")
    assert not (run_dir / "x.txt").exists()


def test_dataframe_csv_round_trip_no_index_and_input_unchanged(manager, run_dir):
    frame = pd.DataFrame({"unicode": ["café", "line\nbreak"], "quoted,field": ['a,"b"', None]})
    original = frame.copy(deep=True)
    path = manager.write_dataframe_csv(run_dir, "cleaned/orders.csv", frame)
    read_back = pd.read_csv(path)
    assert read_back.columns.tolist() == ["unicode", "quoted,field"]
    assert read_back.iloc[0, 0] == "café"
    assert read_back.iloc[1, 0] == "line\nbreak"
    assert pd.isna(read_back.iloc[1, 1])
    assert frame.equals(original)
    assert b"\r\n" not in path.read_bytes()


def test_dataframe_csv_empty_duplicate_columns_and_encoding(manager, run_dir):
    empty = manager.write_dataframe_csv(run_dir, "empty.csv", pd.DataFrame(columns=["a", "b"]))
    assert empty.read_text(encoding="utf-8").strip() == "a,b"
    no_columns = manager.write_dataframe_csv(run_dir, "no-columns.csv", pd.DataFrame())
    assert no_columns.exists()
    duplicated = pd.DataFrame([[1, 2]], columns=["x", "x"])
    path = manager.write_dataframe_csv(run_dir, "duplicate.csv", duplicated)
    assert pd.read_csv(path).iloc[0].tolist() == [1, 2]
    latin = manager.write_dataframe_csv(run_dir, "latin.csv", pd.DataFrame({"v": ["café"]}), encoding="latin-1")
    assert latin.read_bytes().endswith(b"caf\xe9\n")


def test_dataframe_parquet_round_trip_nullable_empty_and_no_index(manager, run_dir):
    frame = pd.DataFrame({
        "id": [1, 2],
        "active": [True, False],
        "created_at": [pd.Timestamp("2024-01-01T00:00:00Z"), pd.Timestamp("2024-01-02T00:00:00Z")],
        "name": ["a", None],
    }, index=[10, 20])
    frame["id"] = frame["id"].astype("Int64")
    frame["active"] = frame["active"].astype("boolean")
    frame["name"] = frame["name"].astype("string")
    path = manager.write_dataframe_parquet(run_dir, "prepared_data/table_0001.parquet", frame)
    read_back = pd.read_parquet(path, engine="pyarrow")

    assert read_back.index.tolist() == [0, 1]
    assert read_back.columns.tolist() == ["id", "active", "created_at", "name"]
    assert read_back["id"].dropna().tolist() == [1, 2]
    assert pd.isna(read_back.loc[1, "name"])

    empty = pd.DataFrame(columns=["id", "name"])
    empty["id"] = empty["id"].astype("Int64")
    empty["name"] = empty["name"].astype("string")
    empty_path = manager.write_dataframe_parquet(run_dir, "prepared_data/empty.parquet", empty)
    empty_back = pd.read_parquet(empty_path, engine="pyarrow")
    assert empty_back.shape == (0, 2)
    assert str(empty_back["id"].dtype) == "Int64"
    assert str(empty_back["name"].dtype) == "string"


def test_dataframe_parquet_converts_once_and_writes_arrow_table(manager, run_dir, monkeypatch):
    calls = {"from_pandas": 0, "write_table": 0}
    original_from_pandas = file_manager_module._table_from_pandas
    original_write_table = file_manager_module.pq.write_table

    def tracked_from_pandas(*args, **kwargs):
        calls["from_pandas"] += 1
        return original_from_pandas(*args, **kwargs)

    def tracked_write_table(*args, **kwargs):
        calls["write_table"] += 1
        return original_write_table(*args, **kwargs)

    monkeypatch.setattr(file_manager_module, "_table_from_pandas", tracked_from_pandas)
    monkeypatch.setattr(file_manager_module.pq, "write_table", tracked_write_table)
    path = manager.write_dataframe_parquet(
        run_dir,
        "prepared_data/single-conversion.parquet",
        pd.DataFrame({"v": [1, 2]}),
    )
    assert calls == {"from_pandas": 1, "write_table": 1}
    assert pd.read_parquet(path, engine="pyarrow").to_dict("list") == {"v": [1, 2]}


def test_dataframe_parquet_rejects_mixed_object_and_duplicate_names(manager, run_dir):
    mixed = pd.DataFrame({"value": pd.Series([1, "two"], dtype="object")})
    with pytest.raises(ValueError, match="mixed object column"):
        manager.write_dataframe_parquet(run_dir, "bad-mixed.parquet", mixed)
    duplicate = pd.DataFrame([[1, 2]], columns=["x", "x"])
    with pytest.raises(ValueError, match="unique"):
        manager.write_dataframe_parquet(run_dir, "bad-duplicate.parquet", duplicate)


def test_dataframe_csv_type_encoding_and_overwrite(manager, run_dir):
    with pytest.raises(TypeError, match="DataFrame"):
        manager.write_dataframe_csv(run_dir, "x.csv", [])
    with pytest.raises(ValueError, match="encoding"):
        manager.write_dataframe_csv(run_dir, "x.csv", pd.DataFrame({"v": [1]}), encoding="no-such-codec")
    path = manager.write_dataframe_csv(run_dir, "x.csv", pd.DataFrame({"v": [1]}))
    with pytest.raises(FileManagerError):
        manager.write_dataframe_csv(run_dir, "x.csv", pd.DataFrame({"v": [2]}))
    manager.write_dataframe_csv(run_dir, "x.csv", pd.DataFrame({"v": [2]}), overwrite=True)
    assert pd.read_csv(path).iloc[0, 0] == 2


def test_atomic_temp_write_failure_does_not_publish_or_damage_existing(manager, run_dir, monkeypatch):
    existing = run_dir / "artifact.txt"
    existing.write_text("original", encoding="utf-8")

    def failed_write(fd, payload):
        with os.fdopen(fd, "wb") as stream:
            stream.write(b"partial")
            stream.flush()
        raise OSError("injected write failure")

    monkeypatch.setattr(manager, "_write_bytes", failed_write)
    with pytest.raises(FileManagerError, match="publish artifact"):
        manager.write_text(run_dir, "artifact.txt", "replacement", overwrite=True)
    assert existing.read_text(encoding="utf-8") == "original"
    assert list(run_dir.glob("*.tmp")) == []


def test_atomic_publication_failure_preserves_destination_and_cleans_temp(manager, run_dir, monkeypatch):
    existing = run_dir / "artifact.json"
    existing.write_text("original", encoding="utf-8")

    def fail_replace(src, dst):
        raise OSError("injected replace failure")

    monkeypatch.setattr(file_manager_module.os, "replace", fail_replace)
    with pytest.raises(FileManagerError, match="publish artifact") as caught:
        manager.write_json(run_dir, "artifact.json", {"new": True}, overwrite=True)
    assert isinstance(caught.value.__cause__, OSError)
    assert existing.read_text(encoding="utf-8") == "original"
    assert list(run_dir.glob("*.tmp")) == []


def test_no_clobber_link_handles_destination_created_after_check(manager, run_dir, monkeypatch):
    target = run_dir / "appeared.txt"
    real_link = os.link

    def create_then_link(source, destination):
        Path(destination).write_text("racer", encoding="utf-8")
        return real_link(source, destination)

    monkeypatch.setattr(file_manager_module.os, "link", create_then_link)
    with pytest.raises(FileManagerError, match="already exists"):
        manager.write_text(run_dir, "appeared.txt", "ours")
    assert target.read_text(encoding="utf-8") == "racer"
    assert list(run_dir.glob("*.tmp")) == []


def test_no_clobber_link_failure_does_not_report_success(manager, run_dir, monkeypatch):
    def fail_link(source, destination):
        raise OSError("hard links unavailable")

    monkeypatch.setattr(file_manager_module.os, "link", fail_link)
    with pytest.raises(FileManagerError, match="publish artifact") as caught:
        manager.write_text(run_dir, "no-link.txt", "contents")
    assert isinstance(caught.value.__cause__, OSError)
    assert not (run_dir / "no-link.txt").exists()
    assert list(run_dir.glob("*.tmp")) == []
