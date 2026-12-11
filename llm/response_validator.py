"""Parse and validate provider responses against interpretation evidence."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

from llm.contracts import LLMResponse
from llm.exceptions import (
    InterpretationSchemaValidationError,
    InvalidInterpretationResponseError,
    UnsupportedEvidenceReferenceError,
)
from schemas.interpretation_schema import (
    InterpretationArtifact,
    InterpretationArtifactMetadata,
    InterpretationContent,
    InterpretationMetadata,
    InterpretationOutput,
    InterpretationText,
)

MAX_INTERPRETATION_TEXT_LENGTH = 20_000


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.IGNORECASE | re.DOTALL)


def _extract_json(text: str) -> dict[str, Any]:
    candidate = text.strip()
    match = _FENCE_RE.match(candidate)
    if match:
        candidate = match.group(1).strip()
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise InvalidInterpretationResponseError(
            f"Provider returned invalid interpretation JSON: {exc.msg}"
        ) from exc
    if not isinstance(payload, dict):
        raise InvalidInterpretationResponseError(
            "Provider interpretation JSON must contain a top-level object."
        )
    return payload


def _context_references(context: Mapping[str, Any]) -> tuple[
    set[str], set[str], set[str], set[str], set[tuple[str, str]], set[str]
]:
    table_ids: set[str] = set()
    column_ids: set[str] = set()
    finding_ids: set[str] = set()
    recommendation_ids: set[str] = set()
    relationship_refs: set[tuple[str, str]] = set()
    candidate_key_refs: set[str] = set()

    for table in context.get("tables", []):
        if not isinstance(table, Mapping):
            continue
        table_id = table.get("table_id")
        if isinstance(table_id, str):
            table_ids.add(table_id)
        for column in table.get("columns", []):
            if isinstance(column, Mapping) and isinstance(column.get("column_id"), str):
                column_ids.add(column["column_id"])
        for key in table.get("candidate_keys", []):
            if isinstance(key, Mapping):
                ids = key.get("column_ids")
                if isinstance(ids, list):
                    candidate_key_refs.add("|".join(str(item) for item in ids))
    for finding in context.get("quality", {}).get("findings", []):
        if isinstance(finding, Mapping) and isinstance(finding.get("finding_id"), str):
            finding_ids.add(finding["finding_id"])
    for relationship in context.get("relationships", []):
        if not isinstance(relationship, Mapping):
            continue
        parent = relationship.get("parent_columns")
        child = relationship.get("child_columns")
        if isinstance(parent, list) and isinstance(child, list):
            relationship_refs.add(
                (
                    "|".join(str(item) for item in parent),
                    "|".join(str(item) for item in child),
                )
            )
    for recommendation in context.get("preprocessing", {}).get("recommendations", []):
        if isinstance(recommendation, Mapping):
            recommendation_id = recommendation.get("recommendation_id")
            if isinstance(recommendation_id, str):
                recommendation_ids.add(recommendation_id)
    return (
        table_ids,
        column_ids,
        finding_ids,
        recommendation_ids,
        relationship_refs,
        candidate_key_refs,
    )


def _validate_references(
    interpretation: InterpretationOutput,
    context: Mapping[str, Any],
) -> None:
    (
        table_ids,
        column_ids,
        finding_ids,
        recommendation_ids,
        relationship_refs,
        candidate_key_refs,
    ) = _context_references(context)

    def require_table(value: str | None, label: str) -> None:
        if value is not None and value not in table_ids:
            raise UnsupportedEvidenceReferenceError(
                f"{label} references unknown table_id '{value}'."
            )

    def require_columns(values: list[str], label: str) -> None:
        unknown = sorted(set(values) - column_ids)
        if unknown:
            raise UnsupportedEvidenceReferenceError(
                f"{label} references unknown column_id '{unknown[0]}'."
            )

    for finding in interpretation.data_quality_assessment:
        require_table(finding.table_id, "Data quality finding")
        require_columns(finding.column_ids, "Data quality finding")
        if finding.finding_id is not None and finding.finding_id not in finding_ids:
            raise UnsupportedEvidenceReferenceError(
                f"Data quality finding references unknown finding_id '{finding.finding_id}'."
            )
    for insight in interpretation.column_insights:
        require_table(insight.table_id, "Column insight")
        require_columns([insight.column_id], "Column insight")
    for relationship in interpretation.relationship_and_key_insights.relationships:
        require_table(relationship.parent_table_id, "Relationship")
        require_table(relationship.child_table_id, "Relationship")
        require_columns(
            relationship.parent_column_ids + relationship.child_column_ids,
            "Relationship",
        )
        ref = (
            "|".join(relationship.parent_column_ids),
            "|".join(relationship.child_column_ids),
        )
        if ref not in relationship_refs:
            raise UnsupportedEvidenceReferenceError(
                "Relationship insight does not match a relationship in the profiling context."
            )
    for key in interpretation.relationship_and_key_insights.candidate_keys:
        require_table(key.table_id, "Candidate key")
        require_columns(key.column_ids, "Candidate key")
        if "|".join(key.column_ids) not in candidate_key_refs:
            raise UnsupportedEvidenceReferenceError(
                "Candidate key insight does not match a candidate key in the profiling context."
            )
    for recommendation in interpretation.priority_recommendations:
        if (
            recommendation.recommendation_id is not None
            and recommendation.recommendation_id not in recommendation_ids
        ):
            raise UnsupportedEvidenceReferenceError(
                "Recommendation references an unknown preprocessing recommendation_id."
            )
        require_columns(recommendation.column_ids, "Recommendation")
        for table_id in recommendation.table_ids:
            require_table(table_id, "Recommendation")
        unknown_findings = sorted(set(recommendation.finding_ids) - finding_ids)
        if unknown_findings:
            raise UnsupportedEvidenceReferenceError(
                f"Recommendation references unknown finding_id '{unknown_findings[0]}'."
            )

    def validate_evidence(value: Any) -> None:
        if isinstance(value, Mapping):
            reference_type = value.get("reference_type")
            reference_id = value.get("reference_id")
            table_id = value.get("table_id")
            column_ids = value.get("column_ids")
            require_table(table_id, "Evidence reference")
            if isinstance(column_ids, list):
                require_columns([str(item) for item in column_ids], "Evidence reference")
            if reference_type == "finding" and isinstance(reference_id, str):
                if reference_id not in finding_ids:
                    raise UnsupportedEvidenceReferenceError(
                        f"Evidence references unknown finding_id '{reference_id}'."
                    )
            if reference_type == "table" and isinstance(reference_id, str):
                if reference_id not in table_ids:
                    raise UnsupportedEvidenceReferenceError(
                        f"Evidence references unknown table_id '{reference_id}'."
                    )
            if reference_type == "column" and isinstance(reference_id, str):
                if reference_id not in column_ids:
                    raise UnsupportedEvidenceReferenceError(
                        f"Evidence references unknown column_id '{reference_id}'."
                    )
            if reference_type == "preprocessing_recommendation" and isinstance(reference_id, str):
                if reference_id not in recommendation_ids:
                    raise UnsupportedEvidenceReferenceError(
                        f"Evidence references unknown recommendation_id '{reference_id}'."
                    )
            for child in value.values():
                validate_evidence(child)
        elif isinstance(value, list):
            for child in value:
                validate_evidence(child)

    validate_evidence(interpretation.model_dump(mode="json"))


def validate_interpretation_payload(
    payload: Mapping[str, Any] | str,
    context: Mapping[str, Any],
) -> InterpretationOutput:
    if not isinstance(context, Mapping):
        raise InvalidInterpretationResponseError(
            "Interpretation validation requires a structured context mapping."
        )
    if isinstance(payload, str):
        payload_mapping = _extract_json(payload)
    elif isinstance(payload, Mapping):
        payload_mapping = dict(payload)
    else:
        raise InvalidInterpretationResponseError(
            "Provider interpretation must be JSON text or a mapping."
        )
    try:
        interpretation = InterpretationOutput.model_validate(payload_mapping)
    except ValidationError as exc:
        raise InterpretationSchemaValidationError(
            f"Interpretation JSON failed schema validation: {exc}"
        ) from exc
    _validate_references(interpretation, context)
    return interpretation


def validate_text_response(
    response: LLMResponse,
    context: Mapping[str, Any],
) -> InterpretationArtifact:
    """Wrap validated Markdown text in the application-owned artifact contract."""
    if not isinstance(response, LLMResponse):
        raise InvalidInterpretationResponseError(
            "Provider response must be an LLMResponse."
        )
    if not isinstance(context, Mapping):
        raise InvalidInterpretationResponseError(
            "Interpretation validation requires a structured context mapping."
        )
    if not isinstance(response.text, str) or not response.text.strip():
        raise InvalidInterpretationResponseError(
            "Provider returned an empty interpretation."
        )
    if len(response.text) > MAX_INTERPRETATION_TEXT_LENGTH:
        raise InterpretationSchemaValidationError(
            "Provider interpretation exceeded the maximum allowed text length."
        )

    context_version = context.get("context_version")
    if not isinstance(context_version, str) or not context_version.strip():
        raise InvalidInterpretationResponseError(
            "Interpretation context is missing its version."
        )
    request_id = response.metadata.get("request_id")
    try:
        artifact = InterpretationArtifact(
            metadata=InterpretationArtifactMetadata(
                provider=response.provider_identifier,
                model=response.model_identifier,
                status="completed",
                created_at=datetime.now(timezone.utc),
                context_version=context_version,
                request_id=request_id if isinstance(request_id, str) else None,
            ),
            interpretation=InterpretationText(
                executive_summary=response.text,
            ),
        )
    except ValidationError as exc:
        raise InterpretationSchemaValidationError(
            "Application-generated interpretation metadata failed validation."
        ) from exc

    try:
        json.dumps(
            artifact.model_dump(mode="json"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise InterpretationSchemaValidationError(
            "Validated interpretation could not be serialized as JSON."
        ) from exc
    return artifact


def validate_provider_response(
    response: LLMResponse,
    context: Mapping[str, Any],
) -> InterpretationOutput:
    if not isinstance(response, LLMResponse):
        raise InvalidInterpretationResponseError(
            "Provider response must be an LLMResponse."
        )
    if not isinstance(context, Mapping):
        raise InvalidInterpretationResponseError(
            "Interpretation validation requires a structured context mapping."
        )
    payload_mapping = _extract_json(response.text)
    try:
        content = InterpretationContent.model_validate(payload_mapping)
    except ValidationError as exc:
        raise InterpretationSchemaValidationError(
            f"Interpretation JSON failed schema validation: {exc}"
        ) from exc

    context_version = context.get("context_version")
    if not isinstance(context_version, str) or not context_version.strip():
        raise InvalidInterpretationResponseError(
            "Interpretation context is missing its version."
        )
    provider_request_id = response.metadata.get("request_id")
    interpretation = InterpretationOutput(
        metadata=InterpretationMetadata(
            provider=response.provider_identifier,
            model=response.model_identifier,
            context_version=context_version,
            generated_at=(
                datetime.now(timezone.utc)
                .isoformat(timespec="seconds")
                .replace("+00:00", "Z")
            ),
            request_id=(
                provider_request_id
                if isinstance(provider_request_id, str)
                else None
            ),
        ),
        **content.model_dump(mode="python"),
    )
    _validate_references(interpretation, context)
    return interpretation


validate_interpretation_response = validate_provider_response