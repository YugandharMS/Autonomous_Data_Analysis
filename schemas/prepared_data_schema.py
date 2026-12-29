"""Pydantic contracts for the Agent 1 prepared-data handoff."""

from __future__ import annotations

import re
from pathlib import PurePosixPath, PureWindowsPath
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, StrictInt, model_validator


MANIFEST_SCHEMA_VERSION = "1.0"
_SAFE_RELATIVE_RE = re.compile(r"^[^/\\\\]+(?:/[^/\\\\]+)*$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def _validate_relative_artifact_path(value: str, label: str) -> None:
    if "\\" in value:
        raise ValueError(f"{label} must use POSIX '/' separators")
    if value.startswith("/") or PurePosixPath(value).is_absolute():
        raise ValueError(f"{label} must be relative")
    windows = PureWindowsPath(value)
    if windows.is_absolute() or windows.drive or windows.root:
        raise ValueError(f"{label} must not be Windows absolute or drive-qualified")
    components = value.split("/")
    if any(component in {"", ".", ".."} for component in components):
        raise ValueError(f"{label} contains an empty, dot, or traversal component")
    for component in components:
        if component.endswith((" ", ".")):
            raise ValueError(f"{label} components must not end with a space or dot")
        stem = component.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED:
            raise ValueError(f"{label} contains a Windows-reserved name")
    if not _SAFE_RELATIVE_RE.fullmatch(value):
        raise ValueError(f"{label} must be a safe relative POSIX path")


class PreparedTransformationReference(BaseModel):
    model_config = {"extra": "forbid"}

    event_id: str = Field(..., min_length=1)
    operation: str = Field(..., min_length=1)
    status: Literal["applied", "skipped", "no_change"]


class PreparedColumnSchema(BaseModel):
    model_config = {"extra": "forbid"}

    position: StrictInt = Field(..., ge=0)
    name: str = Field(..., description="Prepared column name.")
    original_name: Optional[str] = None
    pandas_dtype: str = Field(..., min_length=1)
    arrow_type: str = Field(..., min_length=1)
    null_count: StrictInt = Field(..., ge=0)
    has_nulls: bool
    semantic_type: Optional[str] = None
    source_column_id: Optional[str] = None
    conversion_applied: Optional[str] = None
    transformation_event_ids: List[str] = Field(default_factory=list)
    transformations_applied: List[PreparedTransformationReference] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_null_consistency(self) -> "PreparedColumnSchema":
        if self.has_nulls != (self.null_count > 0):
            raise ValueError("has_nulls must agree with whether null_count is greater than zero")
        if len(self.transformation_event_ids) != len(set(self.transformation_event_ids)):
            raise ValueError("transformation_event_ids must be unique")
        if any(ref.event_id == "" for ref in self.transformations_applied):
            raise ValueError("transformation event IDs must be non-empty")
        return self


class PreparedTableManifest(BaseModel):
    model_config = {"extra": "forbid", "populate_by_name": True}

    logical_table_name: str = Field(..., min_length=1)
    path: str = Field(..., min_length=1)
    format: Literal["parquet"] = "parquet"
    row_count: StrictInt = Field(..., ge=0)
    column_count: StrictInt = Field(..., ge=0)
    file_size_bytes: StrictInt = Field(..., ge=0)
    sha256: str = Field(..., min_length=64, max_length=64)
    column_schema: List[PreparedColumnSchema] = Field(
        default_factory=list,
        alias="schema",
    )
    source_reference: Optional[str] = None
    csv_path: Optional[str] = None

    @model_validator(mode="after")
    def _validate_relative_path(self) -> "PreparedTableManifest":
        for label, value in (("path", self.path), ("csv_path", self.csv_path)):
            if value is None:
                continue
            _validate_relative_artifact_path(value, label)
        if not _SHA256_RE.fullmatch(self.sha256):
            raise ValueError("sha256 must contain exactly 64 hexadecimal characters")
        if self.column_count != len(self.column_schema):
            raise ValueError("column_count must equal the ordered column schema length")
        positions = [column.position for column in self.column_schema]
        if positions != list(range(self.column_count)):
            raise ValueError("column schema positions must be ordered and contiguous")
        names = [column.name for column in self.column_schema]
        if len(names) != len(set(names)):
            raise ValueError("prepared column names must be unique")
        for column in self.column_schema:
            if column.null_count > self.row_count:
                raise ValueError("column null_count cannot exceed table row_count")
        return self


class PreparedDataManifest(BaseModel):
    model_config = {"extra": "forbid"}

    manifest_version: Literal["1.0"] = MANIFEST_SCHEMA_VERSION
    run_id: str = Field(..., min_length=1)
    status: Literal["completed"] = "completed"
    created_at: str = Field(..., min_length=1)
    storage_format: Literal["parquet"] = "parquet"
    compression: Literal["snappy"] = "snappy"
    source_profile_reference: str = Field(..., min_length=1)
    preparation_rule_version: str = Field(..., min_length=1)
    preparation_config: Dict[str, object] = Field(default_factory=dict)
    preparation_summary: Dict[str, object] = Field(default_factory=dict)
    tables: Dict[str, PreparedTableManifest] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_unique_table_mappings(self) -> "PreparedDataManifest":
        for logical_name, table in self.tables.items():
            if not logical_name or logical_name != table.logical_table_name:
                raise ValueError("table mapping key must equal logical_table_name")
        return self
