"""Adapters from normalized EDA tasks to the descriptive calculation functions."""

from __future__ import annotations

from typing import Any

import pandas as pd

from schemas.eda_schema import EDATaskSpec
from .categorical_analysis import analyze_categorical_column
from .distribution_analysis import analyze_distribution
from .missingness_analysis import analyze_missingness
from .numerical_analysis import analyze_numeric_column


FAMILY_ARTIFACTS = {
    "numerical_descriptive": "numerical_results",
    "categorical_descriptive": "categorical_results",
    "missingness": "missingness_results",
    "distribution": "distribution_results",
}


def _one_column(task: EDATaskSpec) -> tuple[str, str]:
    table = task.table_scope[0]
    columns = task.required_columns.get(table, [])
    if len(task.table_scope) != 1 or len(columns) != 1:
        raise ValueError("descriptive column tasks must reference exactly one table and one column")
    return table, columns[0]


def _result_id(task: EDATaskSpec) -> str:
    return f"eda_result__{task.task_id.removeprefix('eda_task__')}"


def _column_role_allows(context: Any, table: str, column: str, family: str) -> str | None:
    role = context.get_column_metadata(table, column)
    manifest = context.get_table_metadata(table)
    manifest_column = next(item for item in manifest.column_schema if item.name == column)
    roles = set(role.roles)
    dtype = f"{manifest_column.pandas_dtype} {manifest_column.arrow_type}".lower()
    numeric = any(token in dtype for token in ("int", "float", "double", "decimal")) and "bool" not in dtype
    if role.classification_status != "assigned":
        return f"Column role is {role.classification_status}; descriptive selection is conservative."
    if "identifier" in roles or role.is_candidate_key_member or role.is_relationship_key_member:
        return "Identifier or relationship-key columns are excluded from ordinary descriptive analysis."
    if family in {"numerical_descriptive", "distribution"} and "geographic" in roles:
        return "Geographic columns are reserved for later geographic analysis."
    if (
        family == "categorical_descriptive"
        and "geographic" in roles
        and role.geographic_kind in {"latitude", "longitude", "postal_code"}
    ):
        return "Geographic coordinates and postal identifiers are excluded from ordinary category frequencies."
    if "temporal" in roles:
        return "Datetime and temporal columns are reserved for Phase 3.4."
    if family in {"numerical_descriptive", "distribution"}:
        if "measure" not in roles or not numeric:
            return "Column is not both a Phase 2 measure and a prepared numeric dtype."
    elif family == "categorical_descriptive":
        if not roles.intersection({"dimension", "status"}):
            return "Column is not classified as a Phase 2 categorical dimension or status."
        if "text" in roles and role.primary_role != "dimension" and role.primary_role != "status":
            return "Free-text columns are excluded from ordinary category frequencies."
        if numeric and "status" not in roles and "dimension" not in roles:
            return "Numeric codes are not treated as categories without a Phase 2 categorical role."
    return None


def register_descriptive_handlers(dispatcher: Any) -> None:
    """Register the four in-scope deterministic Phase 3.2 handlers."""
    for family in FAMILY_ARTIFACTS:
        if dispatcher.is_supported(family):
            continue
        dispatcher.register(
            family,
            _make_handler(family),
            algorithm_id=f"phase_3_2_{family}",
            algorithm_version="1.0",
        )


def _make_handler(family: str):
    def handle(task: EDATaskSpec, context: Any):
        from analytics.eda.execution.analysis_dispatcher import HandlerResult

        if family == "missingness":
            if len(task.table_scope) != 1:
                raise ValueError("missingness tasks must reference exactly one table")
            table = task.table_scope[0]
            columns = task.required_columns.get(table, [])
            dataframe = context.get_table(table)
            payload = analyze_missingness(
                dataframe,
                columns=columns,
                **context.missingness_config(),
            )
            column = None
        else:
            table, column = _one_column(task)
            reason = _column_role_allows(context, table, column, family)
            if reason:
                return HandlerResult(status="skipped", skip_reason=reason)
            dataframe = context.get_table(table)
            if column not in dataframe.columns:
                raise ValueError(f"Column '{column}' is absent from the loaded prepared table '{table}'.")
            series = dataframe[column]
            if family == "numerical_descriptive":
                if (
                    not pd.api.types.is_numeric_dtype(series.dtype)
                    or pd.api.types.is_bool_dtype(series.dtype)
                    or pd.api.types.is_complex_dtype(series.dtype)
                ):
                    return HandlerResult(
                        status="skipped",
                        skip_reason="Loaded prepared column dtype is not a supported real numeric dtype.",
                    )
                payload = analyze_numeric_column(series, **context.numeric_config())
            elif family == "categorical_descriptive":
                payload = analyze_categorical_column(series, **context.categorical_config())
            else:
                if (
                    not pd.api.types.is_numeric_dtype(series.dtype)
                    or pd.api.types.is_bool_dtype(series.dtype)
                    or pd.api.types.is_complex_dtype(series.dtype)
                ):
                    return HandlerResult(
                        status="skipped",
                        skip_reason="Loaded prepared column dtype is not a supported real numeric dtype.",
                    )
                numerical = context.get_cached_result("numerical_descriptive", table, column)
                if numerical is None:
                    numerical = analyze_numeric_column(series, **context.numeric_config())
                payload = analyze_distribution(
                    series,
                    numeric_summary=numerical,
                    **context.distribution_config(),
                    quantile_interpolation=context.config.quantile_interpolation,
                    variance_ddof=context.config.variance_ddof,
                    minimum_rows_for_skewness=context.config.minimum_rows_for_skewness,
                    minimum_rows_for_kurtosis=context.config.minimum_rows_for_kurtosis,
                    maximum_tied_modes=context.config.maximum_tied_modes,
                )
                if payload["status"] == "skipped":
                    return HandlerResult(status="skipped", skip_reason=payload["reason"])

        result_id = _result_id(task)
        manifest = context.get_table_metadata(table)
        column_id = (
            next(
                (item.source_column_id for item in manifest.column_schema if item.name == column),
                None,
            )
            if column is not None
            else None
        )
        if family == "missingness":
            source_ids = {
                item.name: item.source_column_id
                for item in manifest.column_schema
                if item.name in task.required_columns.get(table, [])
            }
            for item in payload["column_missingness"]:
                item["column_id"] = source_ids.get(item["column"])
        context.add_family_result(
            family,
            {
                "run_id": context.run_id,
                "result_id": result_id,
                "task_id": task.task_id,
                "table": table,
                "column": column if family != "missingness" else None,
                "column_id": column_id,
                "analysis_family": family,
                "source_artifacts": {
                    "analysis_plan": context.source_artifacts.analysis_plan,
                    "prepared_data_manifest": context.source_artifacts.prepared_data_manifest,
                },
                "calculation_provenance": payload.get(
                    "provenance",
                    payload.get("configuration", {}),
                ),
                "result": payload,
                "warnings": payload.get("warnings", []),
                "limitations": payload.get("limitations", []),
            },
            table=table,
            column=column if family != "missingness" else None,
        )
        artifact_name = FAMILY_ARTIFACTS[family]
        return HandlerResult(
            result_payload={
                "result_id": result_id,
                "artifact": f"agent_2/eda/{artifact_name}.json",
            },
            execution_mode="exact",
            warnings=tuple(payload.get("warnings", [])),
            limitations=tuple(payload.get("limitations", [])),
        )

    return handle
