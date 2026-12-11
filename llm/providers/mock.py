"""Deterministic mock provider with no external network behavior."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from llm.contracts import LLMRequest, LLMResponse, LLMTokenUsage
from llm.exceptions import InvalidProviderResponseError
from llm.providers.base import LLMProvider


class MockLLMProvider(LLMProvider):
    """A deterministic provider for configuration and integration tests."""

    def __init__(self) -> None:
        self._provider_identifier = "mock"
        self._model_identifier = "mock-model-v1"

    @property
    def provider_identifier(self) -> str:
        return self._provider_identifier

    @property
    def model_identifier(self) -> str:
        return self._model_identifier

    @property
    def provider_name(self) -> str:
        return self.provider_identifier

    @property
    def model_name(self) -> str:
        return self.model_identifier

    def generate(self, request: LLMRequest) -> LLMResponse:
        if not isinstance(request, LLMRequest):
            raise InvalidProviderResponseError("Mock provider requires an LLMRequest.")
        if not request.user_prompt.strip():
            raise InvalidProviderResponseError("The mock provider received an empty user prompt.")

        context = request.context
        dataset = context.get("dataset", {})
        quality = context.get("quality", {})
        relationships = context.get("relationships", [])
        preprocessing = context.get("preprocessing", {})

        def display_count(value: Any) -> str:
            if isinstance(value, int) and not isinstance(value, bool):
                return f"{value:,}"
            return "not provided"

        def display_label(value: Any) -> str:
            return value if isinstance(value, str) and value else "unidentified"

        table_count = display_count(
            dataset.get("table_count") if isinstance(dataset, Mapping) else None
        )
        total_rows = display_count(
            dataset.get("total_rows") if isinstance(dataset, Mapping) else None
        )
        total_columns = display_count(
            dataset.get("total_columns") if isinstance(dataset, Mapping) else None
        )
        finding_count = display_count(
            quality.get("finding_count") if isinstance(quality, Mapping) else None
        )
        findings = quality.get("findings", []) if isinstance(quality, Mapping) else []
        findings = [
            finding for finding in findings[:5] if isinstance(finding, Mapping)
        ] if isinstance(findings, list) else []
        relationships = (
            [item for item in relationships if isinstance(item, Mapping)]
            if isinstance(relationships, list)
            else []
        )
        recommendations = (
            preprocessing.get("recommendations", [])
            if isinstance(preprocessing, Mapping)
            else []
        )
        recommendations = [
            item for item in recommendations[:5] if isinstance(item, Mapping)
        ] if isinstance(recommendations, list) else []

        lines = [
            "## Executive Summary",
            (
                f"Agent 1's profiling context reports {table_count} table(s), "
                f"{total_rows} row(s), and {total_columns} column(s). "
                f"It records {finding_count} quality finding(s) and "
                f"{len(relationships)} relationship(s) in the supplied context."
            ),
            "",
            "## Important Findings",
        ]
        if findings:
            for finding in findings:
                description = display_label(finding.get("description"))
                severity = display_label(finding.get("severity"))
                location = display_label(finding.get("table_id"))
                columns = finding.get("column_ids")
                if isinstance(columns, list) and columns:
                    location += " / " + ", ".join(
                        display_label(column) for column in columns[:5]
                    )
                lines.append(f"- **{severity}** — {description} (at {location}).")
        else:
            lines.append("- No quality findings are included in this context.")

        lines.extend(["", "## Relationships and Dataset Structure"])
        if relationships:
            for relationship in relationships[:5]:
                parent = display_label(relationship.get("parent_table"))
                child = display_label(relationship.get("child_table"))
                parent_columns = relationship.get("parent_columns")
                child_columns = relationship.get("child_columns")
                parent_keys = (
                    ", ".join(display_label(item) for item in parent_columns[:5])
                    if isinstance(parent_columns, list) and parent_columns
                    else "columns not provided"
                )
                child_keys = (
                    ", ".join(display_label(item) for item in child_columns[:5])
                    if isinstance(child_columns, list) and child_columns
                    else "columns not provided"
                )
                relationship_type = display_label(
                    relationship.get("relationship_type")
                )
                lines.append(
                    f"- Agent 1 detected {relationship_type}: "
                    f"{parent} ({parent_keys}) -> {child} ({child_keys}). "
                    "This does not establish causation or business meaning."
                )
        else:
            lines.append("- No relationships are included in this context.")

        lines.extend(["", "## Potential Data-Quality Implications"])
        if findings:
            lines.extend(
                f"- {display_label(finding.get('description'))} may warrant review; "
                "the context does not establish its downstream impact."
                for finding in findings[:5]
            )
        else:
            lines.append(
                "- The supplied context does not provide enough evidence to assess "
                "specific data-quality implications."
            )

        lines.extend(["", "## Recommendations"])
        if recommendations:
            for recommendation in recommendations:
                operation = display_label(recommendation.get("operation"))
                rationale = display_label(recommendation.get("rationale"))
                table_id = recommendation.get("table_id")
                scope = (
                    f" for table {table_id}"
                    if isinstance(table_id, str) and table_id
                    else ""
                )
                lines.append(f"- Review **{operation}**{scope}: {rationale}.")
        else:
            lines.append(
                "- No preprocessing recommendations are included; additional actions "
                "require domain context."
            )

        lines.extend(["", "## Limitations and Next Steps"])
        truncation = context.get("truncation", {})
        truncated_sections = []
        if isinstance(truncation, Mapping):
            for section, details in truncation.items():
                if isinstance(details, Mapping) and details.get("truncated") is True:
                    truncated_sections.append(section)
        if truncated_sections:
            lines.append(
                "- The context indicates that some evidence was truncated in: "
                + ", ".join(sorted(truncated_sections))
                + "."
            )
        lines.append(
            "- Validate the reported findings against business rules before making "
            "operational decisions; the mock provider does not perform independent analysis."
        )
        text = "\n".join(lines)
        return LLMResponse(
            text=text,
            provider_identifier=self.provider_identifier,
            model_identifier=self.model_identifier,
            usage=LLMTokenUsage(
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
            ),
            metadata={
                "mock": True,
                "network_access": False,
            },
        )


MockProvider = MockLLMProvider