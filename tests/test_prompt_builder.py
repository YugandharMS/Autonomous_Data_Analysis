from __future__ import annotations

from llm.prompt_builder import (
    build_interpretation_request,
    build_system_instructions,
)


def test_system_prompt_sets_evidence_and_untrusted_data_boundaries() -> None:
    instructions = build_system_instructions()
    assert "Ground every factual statement" in instructions
    assert "untrusted data" in instructions
    assert "Never invent numbers" in instructions
    assert "Markdown, not JSON" in instructions
    assert "recalculating" in instructions
    for section in (
        "Executive Summary",
        "Important Findings",
        "Relationships and Dataset Structure",
        "Potential Data-Quality Implications",
        "Recommendations",
        "Limitations and Next Steps",
    ):
        assert section in instructions


def test_request_keeps_context_separate_and_does_not_request_json_schema() -> None:
    context = {
        "context_version": "1.0",
        "dataset": {"table_count": 1},
        "test_only_sensitive_value": "must-not-be-copied-into-instructions",
    }
    request = build_interpretation_request(context)
    assert request.context == context
    assert "table_count" not in (request.system_instructions or "")
    assert "must-not-be-copied-into-instructions" not in request.user_prompt
    assert "must-not-be-copied-into-instructions" not in (
        request.system_instructions or ""
    )
    assert request.system_instructions
    assert "JSON" in request.user_prompt
    assert request.response_format is None
    assert request.response_mime_type is None
