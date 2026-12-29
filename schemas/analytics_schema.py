"""Phase 1 analytics input and preflight contracts."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import PurePosixPath, PureWindowsPath
import re
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, StrictInt, field_validator, model_validator


ANALYTICS_SCHEMA_VERSION = "1.0"
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def _validate_relative_path(value: str, label: str) -> str:
    if "\\" in value:
        raise ValueError(f"{label} must use POSIX '/' separators")
    win = PureWindowsPath(value)
    posix = PurePosixPath(value)
    if posix.is_absolute() or win.is_absolute() or win.drive or win.root:
        raise ValueError(f"{label} must be relative")
    components = value.split("/")
    if any(component in {"", ".", ".."} for component in components):
        raise ValueError(f"{label} contains an empty, dot, or traversal component")
    for component in components:
        if component.endswith((" ", ".")):
            raise ValueError(f"{label} components must not end with a space or dot")
        if component.split(".", 1)[0].upper() in _WINDOWS_RESERVED:
            raise ValueError(f"{label} contains a Windows-reserved name")
    return value


class AnalyticsTableReference(BaseModel):
    model_config = {"extra": "forbid"}

    logical_table_name: str = Field(..., min_length=1)
    path: str = Field(..., min_length=1)
    storage_format: Literal["parquet"] = "parquet"
    row_count: StrictInt = Field(..., ge=0)
    column_count: StrictInt = Field(..., ge=0)
    file_size_bytes: StrictInt = Field(..., ge=0)
    validation_status: Literal["validated", "failed"] = "validated"
    sha256_verified: bool = False
    checksum: Optional[str] = None

    @field_validator("path")
    @classmethod
    def _safe_path(cls, value: str) -> str:
        return _validate_relative_path(value, "path")

    @field_validator("checksum")
    @classmethod
    def _safe_checksum(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not _SHA256_RE.fullmatch(value):
            raise ValueError("checksum must contain exactly 64 hexadecimal characters")
        return value

    @model_validator(mode="after")
    def _validate_checksum_consistency(self) -> "AnalyticsTableReference":
        if self.sha256_verified and self.checksum is None:
            raise ValueError("sha256_verified=true requires a valid checksum")
        if not self.sha256_verified and self.checksum is not None:
            raise ValueError("checksum must not be present when SHA-256 was not verified")
        return self


class AnalyticsInputReferences(BaseModel):
    model_config = {"extra": "forbid"}

    profiling_report: str = Field(..., min_length=1)
    prepared_profile: str = Field(..., min_length=1)
    prepared_data_manifest: str = Field(..., min_length=1)
    run_manifest: Optional[str] = None

    @field_validator(
        "profiling_report",
        "prepared_profile",
        "prepared_data_manifest",
        "run_manifest",
    )
    @classmethod
    def _safe_reference(cls, value: Optional[str]) -> Optional[str]:
        return _validate_relative_path(value, "artifact reference") if value is not None else None


class AnalyticsPreflightReport(BaseModel):
    """Ready-preflight totals sum available table row and column counts.

    These catalog totals are not deduplicated dataset-level row or column counts.
    """

    model_config = {"extra": "forbid"}

    schema_version: Literal["1.0"] = ANALYTICS_SCHEMA_VERSION
    run_id: str = Field(..., min_length=1)
    agent_name: str = Field(..., min_length=1)
    agent_version: str = Field(..., min_length=1)
    status: Literal["ready", "failed"]
    created_at: datetime
    input_artifacts: AnalyticsInputReferences
    available_tables: List[AnalyticsTableReference] = Field(default_factory=list)
    requested_tables: List[str] = Field(default_factory=list)
    loaded_tables: List[str] = Field(default_factory=list)
    total_available_tables: StrictInt = Field(..., ge=0)
    total_rows: StrictInt = Field(..., ge=0)
    total_columns: StrictInt = Field(..., ge=0)
    warnings: List[str] = Field(default_factory=list)
    validation_summary: Dict[str, object] = Field(default_factory=dict)


    @field_validator("created_at", mode="after")
    @classmethod
    def _utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("created_at must include a timezone")
        if value.utcoffset() != timedelta(0):
            raise ValueError("created_at must use UTC")
        return value

    @model_validator(mode="after")
    def _validate_catalog_and_selection(self) -> "AnalyticsPreflightReport":
        names = [item.logical_table_name for item in self.available_tables]
        if len(names) != len(set(names)):
            raise ValueError("available_tables must contain unique logical table names")
        if len(self.requested_tables) != len(set(self.requested_tables)):
            raise ValueError("requested_tables must not contain duplicates")
        if len(self.loaded_tables) != len(set(self.loaded_tables)):
            raise ValueError("loaded_tables must not contain duplicates")
        if not set(self.loaded_tables).issubset(set(self.requested_tables)):
            raise ValueError("loaded_tables must be a subset of requested_tables")
        if self.total_available_tables != len(self.available_tables):
            raise ValueError("total_available_tables must match available_tables")
        if sum(table.row_count for table in self.available_tables) != self.total_rows:
            raise ValueError("total_rows must equal the sum of available table row counts")
        if sum(table.column_count for table in self.available_tables) != self.total_columns:
            raise ValueError("total_columns must equal the sum of available table column counts")
        if self.status == "ready":
            available_names = set(names)
            missing_requested = [
                name for name in self.requested_tables
                if name not in available_names
            ]
            if missing_requested:
                raise ValueError(
                    f"ready preflight contains unknown requested table '{missing_requested[0]}'"
                )
            if self.loaded_tables != self.requested_tables:
                raise ValueError(
                    "loaded_tables must match requested_tables exactly in the same order"
                )
            failed_or_unvalidated = [
                table.logical_table_name
                for table in self.available_tables
                if table.validation_status != "validated"
            ]
            if failed_or_unvalidated:
                raise ValueError(
                    "ready preflight cannot contain failed or unvalidated table references"
                )
        return self