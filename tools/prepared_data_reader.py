"""Safe read-only boundary for loading Agent 1 prepared data."""

from __future__ import annotations

import hashlib
import json
import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from pydantic import ValidationError

from schemas.prepared_data_schema import PreparedDataManifest, PreparedTableManifest
from schemas.profiling_schema import ProfilingReport
from tools.file_manager import FileManager


class PreparedDataReaderError(RuntimeError):
    """Raised when an Agent 1 prepared-data run fails input validation."""

    def __init__(self, stage: str, message: str, *, cause: Exception | None = None) -> None:
        super().__init__(f"{stage} failed: {message}")
        self.stage = stage
        if cause is not None:
            self.__cause__ = cause


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class PreparedDataReader:
    """Validate and selectively load tables from one Agent 1 run."""

    def __init__(
        self,
        run_directory: str | Path,
        *,
        output_root: str | Path | None = None,
        verify_checksum: bool = True,
        expected_run_id: str | None = None,
    ) -> None:
        if not isinstance(run_directory, (str, Path)):
            raise TypeError("run_directory must be a string or Path")
        if isinstance(verify_checksum, bool) is False:
            raise TypeError("verify_checksum must be a boolean")
        if expected_run_id is not None:
            if not isinstance(expected_run_id, str) or not expected_run_id.strip():
                raise ValueError("expected_run_id must be a non-empty string or None")

        project_root = Path(__file__).resolve().parents[1]
        resolved_output_root = project_root / "output" if output_root is None else output_root
        self.file_manager = FileManager(resolved_output_root)
        self.verify_checksum = verify_checksum
        self.expected_run_id = expected_run_id

        try:
            self.run_directory = self.file_manager._validated_run_directory(run_directory)
        except Exception as exc:
            raise PreparedDataReaderError(
                "Run directory validation",
                "run directory is missing, unsafe, or outside the configured output root",
                cause=exc,
            ) from exc

        self._manifest = self._load_manifest()
        self.run_id = self._manifest.run_id
        self._profiling_report = self._load_profiling_report()
        self._prepared_profile = self._load_prepared_profile()
        self._run_manifest = self._load_run_manifest()
        self._validate_artifact_consistency()
        self._validate_all_table_metadata()

    def _read_json_file(self, relative_path: str, stage: str) -> dict[str, Any]:
        try:
            path = self.file_manager.resolve_run_path(self.run_directory, relative_path)
        except Exception as exc:
            raise PreparedDataReaderError(stage, f"unsafe artifact path '{relative_path}'", cause=exc) from exc
        if not path.is_file():
            raise PreparedDataReaderError(stage, f"required artifact is missing: '{relative_path}'")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PreparedDataReaderError(stage, f"invalid JSON in '{relative_path}'", cause=exc) from exc
        except OSError as exc:
            raise PreparedDataReaderError(stage, f"artifact could not be read: '{relative_path}'", cause=exc) from exc
        if not isinstance(payload, dict):
            raise PreparedDataReaderError(stage, f"artifact must contain a JSON object: '{relative_path}'")
        return payload

    def _load_manifest(self) -> PreparedDataManifest:
        payload = self._read_json_file("prepared_data_manifest.json", "Prepared manifest validation")
        try:
            manifest = PreparedDataManifest.model_validate(payload)
        except ValidationError as exc:
            raise PreparedDataReaderError(
                "Prepared manifest validation",
                "prepared-data manifest is invalid",
                cause=exc,
            ) from exc
        if manifest.status != "completed":
            raise PreparedDataReaderError(
                "Prepared manifest validation",
                "prepared-data manifest status is not completed",
            )
        if manifest.manifest_version != "1.0":
            raise PreparedDataReaderError(
                "Prepared manifest validation",
                "unsupported manifest version",
            )
        if self.expected_run_id is not None and manifest.run_id != self.expected_run_id:
            raise PreparedDataReaderError(
                "Run ID validation",
                "prepared-data manifest run ID does not match the expected run ID",
            )
        return manifest

    def _load_profiling_report(self) -> ProfilingReport:
        reference = self._manifest.source_profile_reference
        payload = self._read_json_file(reference, "Original profiling report validation")
        try:
            report = ProfilingReport.model_validate(payload)
        except ValidationError as exc:
            raise PreparedDataReaderError(
                "Original profiling report validation",
                "original profiling report is invalid",
                cause=exc,
            ) from exc
        if report.run_id != self.run_id:
            raise PreparedDataReaderError(
                "Run ID validation",
                "original profiling report run ID does not match the prepared-data manifest",
            )
        return report

    def _load_prepared_profile(self) -> dict[str, Any]:
        profile = self._read_json_file("prepared_profile.json", "Prepared profile validation")
        if profile.get("run_id") != self.run_id:
            raise PreparedDataReaderError(
                "Run ID validation",
                "prepared profile run ID does not match the prepared-data manifest",
            )
        if not isinstance(profile.get("table_count"), int) or isinstance(profile["table_count"], bool):
            raise PreparedDataReaderError(
                "Prepared profile validation",
                "prepared profile table_count must be a non-negative integer",
            )
        if profile["table_count"] < 0:
            raise PreparedDataReaderError(
                "Prepared profile validation",
                "prepared profile table_count must be non-negative",
            )
        tables = profile.get("tables")
        if not isinstance(tables, list):
            raise PreparedDataReaderError(
                "Prepared profile validation",
                "prepared profile tables must be a list",
            )
        if profile["table_count"] != len(tables):
            raise PreparedDataReaderError(
                "Prepared profile validation",
                "prepared profile table_count does not match its table entries",
            )
        return profile

    def _load_run_manifest(self) -> dict[str, Any]:
        manifest = self._read_json_file("run_manifest.json", "Run manifest validation")
        if manifest.get("status") != "completed":
            raise PreparedDataReaderError(
                "Run manifest validation",
                "run manifest status is not completed",
            )
        if manifest.get("run_id") != self.run_id:
            raise PreparedDataReaderError(
                "Run ID validation",
                "run manifest run ID does not match the prepared-data manifest",
            )
        if not isinstance(manifest.get("artifacts"), dict):
            raise PreparedDataReaderError(
                "Run manifest validation",
                "run manifest artifacts must be a JSON object",
            )
        artifacts = manifest["artifacts"]

        required_artifacts = (
            "profiling_report",
            "prepared_profile",
            "prepared_data",
        )
        missing = [name for name in required_artifacts if name not in artifacts]
        if missing:
            raise PreparedDataReaderError(
                "Run manifest validation",
                f"run manifest is missing required artifact registration: {missing[0]}",
            )

        def registered_path(name: str) -> str:
            entry = artifacts[name]
            if not isinstance(entry, dict):
                raise PreparedDataReaderError(
                    "Run manifest validation",
                    f"run manifest artifact '{name}' must be a JSON object",
                )
            path = entry.get("path")
            if not isinstance(path, str) or not path:
                raise PreparedDataReaderError(
                    "Run manifest validation",
                    f"run manifest artifact '{name}' must contain a relative path",
                )
            try:
                resolved = self.file_manager.resolve_run_path(self.run_directory, path)
            except Exception as exc:
                raise PreparedDataReaderError(
                    "Run manifest validation",
                    f"run manifest artifact '{name}' has an unsafe path",
                    cause=exc,
                ) from exc
            if not resolved.is_file():
                raise PreparedDataReaderError(
                    "Run manifest validation",
                    f"run manifest artifact '{name}' is missing",
                )
            return path

        prepared_profile_entry = artifacts["prepared_profile"]
        prepared_profile_path = (
            prepared_profile_entry.get("path")
            if isinstance(prepared_profile_entry, dict)
            else None
        )
        if prepared_profile_path != "prepared_profile.json":
            raise PreparedDataReaderError(
                "Run manifest validation",
                "prepared-profile artifact reference does not point to prepared_profile.json",
            )
        registered_path("prepared_profile")
        prepared_data_entry = artifacts["prepared_data"]
        prepared_data_path = (
            prepared_data_entry.get("path")
            if isinstance(prepared_data_entry, dict)
            else None
        )
        if prepared_data_path != "prepared_data_manifest.json":
            raise PreparedDataReaderError(
                "Run manifest validation",
                "prepared-data artifact reference does not point to prepared_data_manifest.json",
            )
        registered_path("prepared_data")
        profiling_entry = artifacts["profiling_report"]
        profiling_path = (
            profiling_entry.get("path")
            if isinstance(profiling_entry, dict)
            else None
        )
        if profiling_path != self._manifest.source_profile_reference:
            raise PreparedDataReaderError(
                "Run manifest validation",
                "profiling-report artifact reference does not match source_profile_reference",
            )
        registered_path("profiling_report")
        return manifest

    def _validate_artifact_consistency(self) -> None:
        prepared_tables = self._prepared_profile["tables"]
        profile_names: list[str] = []
        for table in prepared_tables:
            if not isinstance(table, dict):
                raise PreparedDataReaderError(
                    "Prepared profile validation",
                    "each prepared profile table must be a JSON object",
                )
            name = table.get("table_name")
            if not isinstance(name, str) or not name:
                raise PreparedDataReaderError(
                    "Prepared profile validation",
                    "prepared profile table names must be non-empty strings",
                )
            profile_names.append(name)
        manifest_names = set(self._manifest.tables)
        if set(profile_names) != manifest_names or len(profile_names) != len(set(profile_names)):
            raise PreparedDataReaderError(
                "Prepared profile validation",
                "prepared profile logical table names do not match the prepared-data manifest",
            )

        for name, table_profile in zip(profile_names, prepared_tables):
            manifest_table = self._manifest.tables[name]
            row_count = table_profile.get("row_count")
            column_count = table_profile.get("column_count")
            if row_count != manifest_table.row_count:
                raise PreparedDataReaderError(
                    "Prepared profile validation",
                    f"prepared profile row count mismatch for table '{name}'",
                )
            if column_count != manifest_table.column_count:
                raise PreparedDataReaderError(
                    "Prepared profile validation",
                    f"prepared profile column count mismatch for table '{name}'",
                )
            columns = table_profile.get("columns")
            if not isinstance(columns, list):
                raise PreparedDataReaderError(
                    "Prepared profile validation",
                    f"prepared profile columns must be a list for table '{name}'",
                )
            if len(columns) != manifest_table.column_count:
                raise PreparedDataReaderError(
                    "Prepared profile validation",
                    f"prepared profile column count mismatch for table '{name}'",
                )
            if len(manifest_table.column_schema) != manifest_table.column_count:
                raise PreparedDataReaderError(
                    "Prepared manifest validation",
                    f"manifest column schema count mismatch for table '{name}'",
                )
            for position, profile_column in enumerate(columns):
                if not isinstance(profile_column, dict):
                    raise PreparedDataReaderError(
                        "Prepared profile validation",
                        f"prepared profile column must be a JSON object for table '{name}'",
                    )
                if profile_column.get("position") != position:
                    raise PreparedDataReaderError(
                        "Prepared profile validation",
                        f"prepared profile column position mismatch for table '{name}'",
                    )
                manifest_column = manifest_table.column_schema[position]
                if profile_column.get("name") != manifest_column.name:
                    raise PreparedDataReaderError(
                        "Prepared profile validation",
                        f"prepared profile column name mismatch for table '{name}'",
                    )

    def _resolve_table_file(self, table_name: str, table: PreparedTableManifest) -> Path:
        try:
            path = self.file_manager.resolve_run_path(self.run_directory, table.path)
        except Exception as exc:
            raise PreparedDataReaderError(
                "Table path validation",
                f"unsafe path for table '{table_name}'",
                cause=exc,
            ) from exc
        if not path.is_file():
            raise PreparedDataReaderError(
                "Table metadata validation",
                f"Parquet file is missing for table '{table_name}'",
            )
        return path

    def _validate_table_metadata(self, table_name: str, table: PreparedTableManifest) -> Path:
        path = self._resolve_table_file(table_name, table)
        actual_size = path.stat().st_size
        if actual_size != table.file_size_bytes:
            raise PreparedDataReaderError(
                "Table integrity validation",
                f"file-size mismatch for table '{table_name}'",
            )
        try:
            parquet_file = pq.ParquetFile(path)
            metadata = parquet_file.metadata
            arrow_schema = pq.read_schema(path)
        except Exception as exc:
            raise PreparedDataReaderError(
                "Parquet metadata validation",
                f"corrupt or unreadable Parquet footer for table '{table_name}'",
                cause=exc,
            ) from exc
        if int(metadata.num_rows) != table.row_count:
            raise PreparedDataReaderError(
                "Parquet metadata validation",
                f"row-count mismatch for table '{table_name}'",
            )
        if int(metadata.num_columns) != table.column_count:
            raise PreparedDataReaderError(
                "Parquet metadata validation",
                f"column-count mismatch for table '{table_name}'",
            )
        names = [arrow_schema.field(position).name for position in range(len(arrow_schema))]
        manifest_names = [column.name for column in table.column_schema]
        if names != manifest_names:
            raise PreparedDataReaderError(
                "Parquet metadata validation",
                f"column-name mismatch for table '{table_name}'",
            )
        for position, manifest_column in enumerate(table.column_schema):
            actual_type = str(arrow_schema.field(position).type)
            if manifest_column.arrow_type and actual_type != manifest_column.arrow_type:
                raise PreparedDataReaderError(
                    "Parquet metadata validation",
                    f"Arrow type mismatch for table '{table_name}', column position {position}",
                )
        return path

    def _validate_all_table_metadata(self) -> None:
        for name, table in self._manifest.tables.items():
            self._validate_table_metadata(name, table)

    def list_tables(self) -> list[str]:
        return list(self._manifest.tables)

    def get_profiling_report(self) -> ProfilingReport:
        """Return an independent copy of the validated original profiling report."""
        return self._profiling_report.model_copy(deep=True)

    def get_prepared_profile(self) -> dict[str, Any]:
        """Return an independent deep copy of the validated prepared-profile JSON."""
        return copy.deepcopy(self._prepared_profile)

    def get_source_profile_reference(self) -> str:
        """Return the manifest-authoritative original profiling-report path."""
        return self._manifest.source_profile_reference

    def get_table_metadata(self, logical_table_name: str) -> PreparedTableManifest:
        if not isinstance(logical_table_name, str) or not logical_table_name.strip():
            raise PreparedDataReaderError(
                "Table lookup",
                "logical table name must be a non-empty string",
            )
        try:
            return self._manifest.tables[logical_table_name]
        except KeyError as exc:
            raise PreparedDataReaderError(
                "Table lookup",
                f"unknown logical table '{logical_table_name}'",
                cause=exc,
            ) from exc

    def load_table(self, logical_table_name: str) -> pd.DataFrame:
        table = self.get_table_metadata(logical_table_name)
        path = self._validate_table_metadata(logical_table_name, table)
        if self.verify_checksum:
            actual_hash = _sha256_file(path)
            if actual_hash.lower() != table.sha256.lower():
                raise PreparedDataReaderError(
                    "Table integrity validation",
                    f"SHA-256 mismatch for table '{logical_table_name}'",
                )
        try:
            dataframe = pd.read_parquet(path, engine="pyarrow")
        except Exception as exc:
            raise PreparedDataReaderError(
                "Selected table loading",
                f"unable to read table '{logical_table_name}'",
                cause=exc,
            ) from exc
        if not isinstance(dataframe, pd.DataFrame):
            raise PreparedDataReaderError(
                "Loaded table validation",
                f"table '{logical_table_name}' did not load as a pandas DataFrame",
            )
        if dataframe.shape[0] != table.row_count or dataframe.shape[1] != table.column_count:
            raise PreparedDataReaderError(
                "Loaded table validation",
                f"row or column dimensions mismatch for table '{logical_table_name}'",
            )
        names = [str(name) for name in dataframe.columns]
        manifest_names = [column.name for column in table.column_schema]
        if names != manifest_names:
            raise PreparedDataReaderError(
                "Loaded table validation",
                f"ordered column names mismatch for table '{logical_table_name}'",
            )
        for position, manifest_column in enumerate(table.column_schema):
            null_count = int(dataframe.iloc[:, position].isna().sum())
            if null_count != manifest_column.null_count:
                raise PreparedDataReaderError(
                    "Loaded table validation",
                    f"null-count mismatch for table '{logical_table_name}', column position {position}",
                )
        return dataframe

    def load_tables(self, logical_table_names: Sequence[str]) -> dict[str, pd.DataFrame]:
        if isinstance(logical_table_names, (str, bytes)) or not isinstance(logical_table_names, Sequence):
            raise PreparedDataReaderError(
                "Table selection",
                "requested tables must be an explicit ordered sequence of names",
            )
        if any(not isinstance(name, str) or not name.strip() for name in logical_table_names):
            raise PreparedDataReaderError(
                "Table selection",
                "requested table names must be non-empty strings",
            )
        names = list(logical_table_names)
        if len(names) != len(set(names)):
            raise PreparedDataReaderError(
                "Table selection",
                "duplicate requested logical table names are not allowed",
            )
        unknown = [name for name in names if name not in self._manifest.tables]
        if unknown:
            raise PreparedDataReaderError(
                "Table lookup",
                f"unknown logical table '{unknown[0]}'",
            )
        return {name: self.load_table(name) for name in names}
