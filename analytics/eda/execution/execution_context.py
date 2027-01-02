"""Controlled read-only runtime context for Phase 3.1 EDA execution."""

from __future__ import annotations

import copy
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from schemas.analysis_plan_schema import AnalysisPlanReport, ColumnRoleAssessment
from schemas.analytics_schema import AnalyticsPreflightReport
from schemas.eda_schema import EDAArtifactReferences
from schemas.prepared_data_schema import PreparedTableManifest
from tools.prepared_data_reader import PreparedDataReader

from .execution_status import EDAExecutionConfig, EDAFailureError


class EDAExecutionContext:
    """Provides controlled metadata and bounded read-only table access for one run.

    This context holds no global state, never mutates upstream artifacts or loaded
    DataFrames, and delegates all Parquet loading exclusively to PreparedDataReader.
    """

    def __init__(
        self,
        *,
        run_id: str,
        run_directory: Path,
        reader: PreparedDataReader,
        analysis_plan: AnalysisPlanReport,
        preflight: AnalyticsPreflightReport | None,
        source_artifacts: EDAArtifactReferences,
        table_metadata: Mapping[str, PreparedTableManifest],
        column_metadata: Mapping[str, Mapping[str, ColumnRoleAssessment]],
        config: EDAExecutionConfig,
        started_at: datetime,
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        self.run_id = run_id
        self.run_directory = run_directory
        self._reader = reader
        self._analysis_plan = analysis_plan.model_copy(deep=True)
        self._preflight = preflight.model_copy(deep=True) if preflight is not None else None
        self.source_artifacts = source_artifacts.model_copy(deep=True)
        self._table_metadata: dict[str, PreparedTableManifest] = {
            name: meta.model_copy(deep=True)
            for name, meta in sorted(table_metadata.items())
        }
        self._table_column_names = {
            name: tuple(column.name for column in metadata.column_schema)
            for name, metadata in self._table_metadata.items()
        }
        self._table_column_name_sets = {
            name: set(names) for name, names in self._table_column_names.items()
        }
        self._column_metadata: dict[str, dict[str, ColumnRoleAssessment]] = {
            tname: {
                cname: role.model_copy(deep=True)
                for cname, role in sorted(cols.items())
            }
            for tname, cols in sorted(column_metadata.items())
        }
        self.config = config
        self.started_at = started_at
        self.provenance: dict[str, Any] = copy.deepcopy(dict(provenance or {}))

        # Bounded per-execution active cache (never global, FIFO evicted).
        self._active_tables: OrderedDict[str, pd.DataFrame] = OrderedDict()
        self._load_counts: dict[str, int] = {}
        self._table_load_errors: dict[str, Exception] = {}
        self._family_results: dict[str, list[dict[str, Any]]] = {}
        self._result_index: dict[tuple[str, str, str], dict[str, Any]] = {}

    @property
    def analysis_plan(self) -> AnalysisPlanReport:
        """Return an independent copy of the validated Phase 2 analysis plan."""
        return self._analysis_plan.model_copy(deep=True)

    @property
    def preflight(self) -> AnalyticsPreflightReport | None:
        """Return an independent copy of the optional Phase 1 preflight artifact."""
        return self._preflight.model_copy(deep=True) if self._preflight is not None else None

    @property
    def available_tables(self) -> list[str]:
        """Return deterministically sorted logical table names in scope."""
        return list(self._table_metadata.keys())

    @property
    def loaded_table_names(self) -> list[str]:
        """Return tables currently held in the bounded context cache."""
        return list(self._active_tables.keys())

    @property
    def load_counts(self) -> dict[str, int]:
        """Return per-table load count diagnostics for this execution."""
        return dict(sorted(self._load_counts.items()))

    def numeric_config(self) -> dict[str, object]:
        return {
            "quantile_interpolation": self.config.quantile_interpolation,
            "variance_ddof": self.config.variance_ddof,
            "minimum_rows_for_skewness": self.config.minimum_rows_for_skewness,
            "minimum_rows_for_kurtosis": self.config.minimum_rows_for_kurtosis,
            "maximum_tied_modes": self.config.maximum_tied_modes,
        }

    def categorical_config(self) -> dict[str, object]:
        return {
            "top_n_categories": self.config.top_n_categories,
            "rare_category_max_count": self.config.rare_category_max_count,
            "rare_category_max_percentage": self.config.rare_category_max_percentage,
            "maximum_cardinality_for_entropy": self.config.maximum_cardinality_for_entropy,
            "maximum_rare_categories": self.config.maximum_rare_categories,
        }

    def missingness_config(self) -> dict[str, object]:
        return {
            "maximum_missingness_pattern_rows": self.config.maximum_missingness_pattern_rows,
            "maximum_missingness_pattern_columns": self.config.maximum_missingness_pattern_columns,
            "maximum_pairwise_missingness_columns": self.config.maximum_pairwise_missingness_columns,
            "maximum_missingness_patterns": self.config.maximum_missingness_patterns,
            "row_completeness_chunk_size": self.config.row_completeness_chunk_size,
        }

    def distribution_config(self) -> dict[str, object]:
        return {
            "histogram_bins": self.config.histogram_bins,
            "maximum_histogram_bins": self.config.maximum_histogram_bins,
            "skewness_threshold": self.config.skewness_threshold,
        }

    def add_family_result(
        self,
        family: str,
        result: dict[str, Any],
        *,
        table: str,
        column: str | None,
    ) -> None:
        if family not in {"numerical_descriptive", "categorical_descriptive", "missingness", "distribution"}:
            raise ValueError(f"Unknown descriptive result family '{family}'.")
        key = (family, table, column or "")
        if key in self._result_index:
            raise ValueError(f"Duplicate result for {family} on table '{table}' column '{column}'.")
        self._result_index[key] = result
        self._family_results.setdefault(family, []).append(result)

    def get_cached_result(self, family: str, table: str, column: str) -> dict[str, Any] | None:
        record = self._result_index.get((family, table, column))
        if record is None:
            return None
        result = record.get("result")
        return result if isinstance(result, dict) else None

    def family_results(self) -> dict[str, list[dict[str, Any]]]:
        return {
            family: list(results)
            for family, results in sorted(self._family_results.items())
        }

    def get_table_metadata(self, table_name: str) -> PreparedTableManifest:
        if table_name not in self._table_metadata:
            raise EDAFailureError(
                "Table metadata lookup",
                f"table '{table_name}' is not in the validated EDA execution scope",
            )
        return self._table_metadata[table_name].model_copy(deep=True)

    def get_column_metadata(self, table_name: str, column_name: str) -> ColumnRoleAssessment:
        table_cols = self._column_metadata.get(table_name)
        if table_cols is None or column_name not in table_cols:
            raise EDAFailureError(
                "Column metadata lookup",
                f"column '{column_name}' in table '{table_name}' is not in the execution context",
            )
        return table_cols[column_name].model_copy(deep=True)

    def prepared_file_references(self, table_names: Sequence[str]) -> dict[str, str]:
        """Return relative Parquet file references for valid tables in ``table_names``."""
        return {
            name: self._table_metadata[name].path
            for name in sorted(set(table_names))
            if name in self._table_metadata
        }

    def validate_references(
        self,
        *,
        table_scope: Sequence[str],
        required_columns: Mapping[str, Sequence[str]],
    ) -> list[str]:
        """Validate task table and column references against authoritative metadata."""
        errors: list[str] = []
        if not table_scope:
            errors.append("Task table_scope is empty.")
            return errors
        scope_set = set(table_scope)
        for table_name in table_scope:
            if table_name not in self._table_metadata:
                errors.append(
                    f"Referenced table '{table_name}' is not available in the validated execution scope."
                )
        for table_name, columns in sorted(required_columns.items()):
            if table_name not in scope_set:
                errors.append(
                    f"required_columns references table '{table_name}' outside task table_scope."
                )
                continue
            meta = self._table_metadata.get(table_name)
            if meta is None:
                continue
            schema_names = self._table_column_name_sets[table_name]
            for column_name in columns:
                if column_name not in schema_names:
                    errors.append(
                        f"Referenced column '{column_name}' does not exist in prepared schema for table '{table_name}'."
                    )
        return errors

    def get_table(self, table_name: str) -> pd.DataFrame:
        """Load one prepared table via PreparedDataReader using a bounded local cache.

        Callers must treat the returned DataFrame as read-only and must not mutate
        values, dtypes, or column order in place.
        """
        if table_name not in self._table_metadata:
            raise EDAFailureError(
                "Prepared table access",
                f"requested table '{table_name}' is outside the validated execution scope",
            )
        if table_name in self._active_tables:
            self._active_tables.move_to_end(table_name)
            return self._active_tables[table_name]
        if table_name in self._table_load_errors:
            previous_error = self._table_load_errors[table_name]
            raise EDAFailureError(
                "Prepared table access",
                f"previous loading of table '{table_name}' failed",
                cause=previous_error,
            ) from previous_error

        while len(self._active_tables) >= self.config.max_loaded_tables:
            self._active_tables.popitem(last=False)

        try:
            dataframe = self._reader.load_table(table_name)
        except Exception as exc:
            self._table_load_errors[table_name] = exc
            raise
        expected_columns = self._table_column_names[table_name]
        if tuple(dataframe.columns) != expected_columns:
            raise EDAFailureError(
                "Prepared table validation",
                f"loaded table '{table_name}' columns do not match authoritative prepared-data metadata",
            )
        self._active_tables[table_name] = dataframe
        self._load_counts[table_name] = self._load_counts.get(table_name, 0) + 1
        return dataframe

    def release_table(self, table_name: str) -> None:
        """Release one table reference from the bounded context cache."""
        self._active_tables.pop(table_name, None)

    def release_all(self) -> None:
        """Release all loaded DataFrame references held by this context."""
        self._active_tables.clear()
