"""Pydantic contracts for the Agent 1 prepared-data handoff."""

from __future__ import annotations

import re
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, StrictInt, model_validator


MANIFEST_SCHEMA_VERSION = "1.0"
_SAFE_RELATIVE_RE = re.compile(r"^[^/\\\\]+(?:/[^/\\\\]+)*$")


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


class PreparedTableManifest(BaseModel):
    model_config = {"extra": "forbid"}

    logical_table_name: str = Field(..., min_length=1)
    path: str = Field(..., min_length=1)
    format: Literal["parquet"] = "parquet"
    row_count: StrictInt = Field(..., ge=0)
    column_count: StrictInt = Field(..., ge=0)
    file_size_bytes: StrictInt = Field(..., ge=0)
    sha256: str = Field(..., min_length=64, max_length=64)
    schema: List[PreparedColumnSchema] = Field(default_factory=list)
    source_reference: Optional[str] = None
    csv_path: Optional[str] = None

    @model_validator(mode="after")
    def _validate_relative_path(self) -> "PreparedTableManifest":
        for label, value in (("path", self.path), ("csv_path", self.csv_path)):
            if value is None:
                continue
            if not _SAFE_RELATIVE_RE.fullmatch(value):
                raise ValueError(f"{label} must be a safe relative POSIX path")
            if value.startswith("/") or ":" in value or ".." in value.split("/"):
                raise ValueError(f"{label} must not be absolute or traverse directories")
        if self.column_count != len(self.schema):
            raise ValueError("column_count must equal the ordered column schema length")
        positions = [column.position for column in self.schema]
        if positions != list(range(self.column_count)):
            raise ValueError("column schema positions must be ordered and contiguous")
        names = [column.name for column in self.schema]
        if len(names) != len(set(names)):
            raise ValueError("prepared column names must be unique")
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
