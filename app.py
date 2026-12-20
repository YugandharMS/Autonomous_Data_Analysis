"""Streamlit demonstration UI for the Agent 1 profiling and interpretation workflow."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

import streamlit as st

from app_helpers import (
    streamlit_status_for_stage,
    streamlit_status_for_workflow,
)
from config.llm_settings import load_llm_settings
from orchestration.agent1_workflow import Agent1InterpretationWorkflow


logger = logging.getLogger(__name__)


st.set_page_config(
    page_title="Agent 1 Data Profiling & Interpretation",
    layout="wide",
)
st.title("Agent 1: CSV Profiling and LLM Interpretation")
st.caption("Supported format: CSV (.csv). Upload one or more CSV files for data profiling and relationship discovery.")

with st.sidebar:
    st.header("Configuration")
    try:
        active_settings = load_llm_settings()
    except Exception as exc:
        st.error(f"LLM configuration error: {type(exc).__name__}")
    else:
        st.write(f"Provider: **{active_settings.provider}**")
        if active_settings.active_model:
            st.write(f"Model: `{active_settings.active_model}`")
        st.caption(
            f"Attempt timeout: {active_settings.timeout_seconds:g}s · "
            f"Total budget: {active_settings.total_request_timeout:g}s · "
            f"Retries: {active_settings.max_retries}"
        )
    st.caption("API keys and other secrets are never displayed.")

uploaded_files = st.file_uploader(
    "Upload CSV datasets",
    type=["csv"],
    accept_multiple_files=True,
    help="Only CSV (.csv) files are supported in this MVP. Excel and other formats are not processed.",
)

if uploaded_files:
    unsupported_uploads = [
        uploaded
        for uploaded in uploaded_files
        if Path(uploaded.name).suffix.lower() != ".csv"
    ]
    for uploaded in unsupported_uploads:
        st.error(
            f"Unsupported file '{uploaded.name}'. The MVP supports CSV (.csv) files only; "
            "Excel and other formats are not supported."
        )
    for uploaded in uploaded_files:
        st.write(f"{uploaded.name} ({uploaded.size:,} bytes)")

unsupported_selected = bool(
    uploaded_files
    and any(Path(uploaded.name).suffix.lower() != ".csv" for uploaded in uploaded_files)
)
run_button = st.button(
    "Run Agent 1 workflow",
    type="primary",
    disabled=not uploaded_files or unsupported_selected,
)

def _json_artifact(path: str | None) -> dict:
    if not path:
        return {}
    artifact_path = Path(path)
    if not artifact_path.is_file():
        return {}
    try:
        return json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


if run_button and uploaded_files:
    with tempfile.TemporaryDirectory(prefix="agent1_demo_") as temp_dir:
        upload_dir = Path(temp_dir)
        safe = True
        for uploaded in uploaded_files:
            filename = Path(uploaded.name).name
            target = upload_dir / filename
            try:
                target.write_bytes(uploaded.getbuffer())
            except OSError as exc:
                st.error(f"Could not save uploaded file '{filename}'.")
                safe = False
                break
        if safe:
            workflow = Agent1InterpretationWorkflow()

            stage_status = st.status(
                "Starting Agent 1 workflow",
                state="running",
                expanded=True,
            )

            def show_stage(stage: str, state: str) -> None:
                stage_status.write(f"{stage}: {state}")
                visual_state = streamlit_status_for_stage(state)
                if state not in {"running", "completed", "failed"}:
                    logger.warning(
                        "Agent 1 reported an unknown stage state",
                        extra={
                            "stage_name": stage,
                            "reported_state": state,
                        },
                    )
                    visual_state = "error"
                stage_status.update(
                    label=f"{stage}: {state}",
                    state=visual_state,
                )

            try:
                result = workflow.run(upload_dir, stage_callback=show_stage)
            except Exception as exc:
                logger.error(
                    "Agent 1 workflow escaped its error handling",
                    extra={"error_type": type(exc).__name__},
                )
                stage_status.update(
                    label=f"Workflow failed ({type(exc).__name__})",
                    state="error",
                )
                st.error(
                    "Agent 1 stopped unexpectedly. Successful profiling artifacts, "
                    "if already written, remain available in the output directory. "
                    "Sensitive exception details are available only in server diagnostics."
                )
                st.stop()

            stage_status.update(
                label=f"Workflow {result['status']}",
                state=streamlit_status_for_workflow(result["status"]),
            )

            status = result["status"]
            if status == "completed":
                st.success("Workflow completed")
            elif status == "partial_success":
                st.warning("Profiling completed; interpretation or persistence needs attention")
            else:
                st.error("Profiling workflow failed")

            provider_name = str(result["provider"] or "Not available")
            model_name = str(result["model"] or "Not available")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Profiling", result["profiling_status"].title())
            col2.metric("Interpretation", result["interpretation_status"].title())
            col3.metric("Provider", provider_name)
            col4.metric("Model", model_name)

            if result["error"]:
                error_type = result["error"]["type"]
                if error_type == "ProviderTimeoutError":
                    message = (
                        f"{provider_name} request exceeded the configured total time budget. "
                        "Profiling results have been preserved."
                    )
                elif error_type == "ProviderRateLimitError":
                    message = (
                        f"{provider_name} rate limit reached. Check the configured API quota "
                        "or retry later. Profiling results have been preserved."
                    )
                else:
                    message = result["error"]["message"]
                st.error(
                    f"{result['error']['stage'].replace('_', ' ').title()} "
                    f"({error_type}): {message}"
                )

            request_diagnostics = result.get("request_diagnostics")
            if not isinstance(request_diagnostics, dict) and result["artifacts"].get(
                "workflow_metadata"
            ):
                saved_metadata = _json_artifact(
                    result["artifacts"]["workflow_metadata"]
                )
                request_diagnostics = saved_metadata.get("request_diagnostics")
            if isinstance(request_diagnostics, dict):
                elapsed = request_diagnostics.get("elapsed_seconds")
                if isinstance(elapsed, (int, float)):
                    st.caption(f"Provider request elapsed: {elapsed:.3f}s")
                attempts = request_diagnostics.get("attempt_number")
                maximum_attempts = request_diagnostics.get("maximum_attempts")
                if isinstance(attempts, int) and isinstance(maximum_attempts, int):
                    st.caption(f"Provider attempts: {attempts}/{maximum_attempts}")

            report = result["report"]
            interpretation = result["interpretation"]
            if interpretation is not None:
                st.subheader("LLM interpretation")
                st.markdown(interpretation.interpretation.executive_summary)
            elif report is not None:
                st.subheader("Interpretation")
                st.info(
                    "Gemini did not return a validated interpretation paragraph. "
                    "The profile results remain available below."
                )
                st.markdown("**Deterministic profile summary (not LLM-generated):**")
                st.write(
                    f"Agent 1 profiled {report.dataset.table_count} table(s), "
                    f"{report.dataset.total_rows:,} total row(s), and "
                    f"{report.dataset.total_columns or 0} column(s), detecting "
                    f"{len(report.relationships)} relationship(s)."
                )
            if report is not None:
                st.subheader("Profiling overview")
                metric1, metric2, metric3, metric4 = st.columns(4)
                metric1.metric("Tables", report.dataset.table_count)
                metric2.metric("Rows", report.dataset.total_rows)
                metric3.metric("Columns", report.dataset.total_columns or 0)
                metric4.metric("Relationships", len(report.relationships))

                finding_count = (
                    len(report.cross_table_findings)
                    + sum(len(table.quality_findings) for table in report.tables)
                )
                recommendation_count = (
                    len(report.preprocessing.recommendations)
                    if report.preprocessing is not None
                    else 0
                )
                st.write(
                    f"Quality findings: **{finding_count}**  "
                    f"| Preprocessing recommendations: **{recommendation_count}**"
                )

                findings = [*report.cross_table_findings]
                for table in report.tables:
                    findings.extend(table.quality_findings)
                unique_findings = {
                    finding.finding_id: finding
                    for finding in findings
                }
                if unique_findings:
                    st.subheader("Important quality findings")
                    for finding in unique_findings.values():
                        st.markdown(
                            f"**{finding.severity.upper()}** — "
                            f"`{finding.finding_id}`: {finding.message}"
                        )
                else:
                    st.info("No quality findings were reported.")

            st.subheader("JSON artifacts")
            tabs = st.tabs([
                "Profiling report",
                "Interpretation context",
                "Interpretation",
                "Workflow metadata",
            ])
            artifact_paths = [
                result["artifacts"].get("profiling_report"),
                result["artifacts"].get("interpretation_context"),
                result["artifacts"].get("interpretation"),
                result["artifacts"].get("workflow_metadata"),
            ]
            artifact_names = [
                "profiling_report.json",
                "interpretation_context.json",
                "interpretation.json",
                "workflow_metadata.json",
            ]
            for tab, artifact_path, name in zip(tabs, artifact_paths, artifact_names):
                with tab:
                    if not artifact_path:
                        st.info(f"{name} is not available.")
                        continue
                    try:
                        artifact_text = Path(artifact_path).read_text(encoding="utf-8")
                    except OSError as exc:
                        logger.error(
                            "Agent 1 artifact could not be read",
                            extra={
                                "artifact_name": name,
                                "error_type": type(exc).__name__,
                            },
                        )
                        st.error(f"{name} could not be read from the output directory.")
                        continue
                    try:
                        artifact_payload = json.loads(artifact_text)
                    except json.JSONDecodeError:
                        logger.error(
                            "Agent 1 artifact contains invalid JSON",
                            extra={"artifact_name": name},
                        )
                        st.error(f"{name} contains invalid JSON.")
                        continue
                    st.json(artifact_payload)
                    st.download_button(
                        f"Download {name}",
                        data=artifact_text,
                        file_name=name,
                        mime="application/json",
                        key=name,
                    )
